"""Batched companion to the original, frozen serial reference. No new dependencies."""

import fcntl
import gc
import inspect
import math
import os
import time
from collections import defaultdict
from dataclasses import dataclass

import engine
from shared import (
    HERE,
    LLMS,
    RUN,
    SEED,
    H,
    P,
    check,
    conn,
    dump,
    envs,
    family,
    fh,
    llpairs,
    pack,
    status,
    unpack,
    verify,
)


def integer(name, default):
    x = int(os.environ.get(name, default))
    check(x > 0, name + " must be positive")
    return x


def free_memory():
    import torch

    if not torch.cuda.is_available():
        return 64 * 2**30
    return (
        torch.cuda.mem_get_info(0)[0]
        + torch.cuda.memory_reserved(0)
        - torch.cuda.memory_allocated(0)
    )


def release():
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def left_pad(seqs, pad, device):
    import torch

    width = max(map(len, seqs))
    check(min(map(len, seqs)) > 0, "Empty input")
    x = torch.tensor(
        [[pad] * (width - len(v)) + list(v) for v in seqs], device=device, dtype=torch.long
    )
    lengths = torch.tensor([len(v) for v in seqs], device=device)
    mask = (torch.arange(width, device=device)[None, :] >= width - lengths[:, None]).long()
    return x, mask, lengths


def trim(tok, seq, budget):
    if tok.eos_token_id in seq:
        ids = seq[: seq.index(tok.eos_token_id)]
        stop = "eos"
    else:
        ids = seq
        stop = "limit" if len(seq) == budget else "other"
    return tok.decode(ids, skip_special_tokens=True).strip(), ids, stop


def generate_batch(model, tok, seqs, budget):
    """Same frozen token IDs and greedy arguments, ignoring left padding and stops after EOS."""
    import torch

    if len(seqs) == 1:
        return [engine.generate(model, tok, seqs[0], budget)]
    dev = model.get_input_embeddings().weight.device
    x, mask, _ = left_pad(seqs, tok.pad_token_id, dev)
    with torch.inference_mode():
        pred = model.generate(
            input_ids=x,
            attention_mask=mask,
            max_new_tokens=budget,
            num_beams=1,
            num_return_sequences=1,
            do_sample=False,
            use_cache=True,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
            return_dict_in_generate=False,
            output_scores=False,
        )
    rows = pred[:, x.shape[1] :].tolist()
    check(len(rows) == len(seqs), "Generation size mismatch")
    return [trim(tok, r, budget) for r in rows]


class UnsupportedCache(Exception):
    pass


def branch(kv, idx):
    # DynamicCache exposes this both on full attention and on the sliding-window layers.
    if hasattr(kv, "batch_select_indices"):
        kv.batch_select_indices(idx)
        return kv
    if isinstance(kv, tuple):
        return tuple(tuple(t.index_select(0, idx.to(t.device)) for t in layer) for layer in kv)
    raise UnsupportedCache(type(kv).__name__)


def lp_many(model, rows, chunk, pad):
    """Score nonempty tokenized continuations. Repeated prefixes are prefetched only once.
    Prefixes are left padded. Only trailing y positions are ignored, never actual pad-token IDs.
    """
    import torch

    if len(rows) == 1:
        return [engine.lp_kernel(model, *rows[0], chunk)]
    dev = model.get_input_embeddings().weight.device
    keep = engine.keep_arg(model)
    key = "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
    # Longest first so we can drop finished rows without permuting the retained examples.
    order = sorted(range(len(rows)), key=lambda i: -len(rows[i][1]))
    pmap = {}
    idx = []
    answers = []
    for i in order:
        x, y = rows[i]
        idx.append(pmap.setdefault(tuple(x), len(pmap)))
        answers.append(y)
    check(all(answers), "Empty targets must bypass the scorer")
    width = len(answers[0])
    ragged = len(set(map(len, pmap))) > 1
    with torch.inference_mode():
        x, pmask, lengths = left_pad(list(pmap), pad, dev)
        prefix_kwargs = {}
        if ragged:
            prefix_kwargs["attention_mask"] = pmask
            prefix_kwargs["position_ids"] = (pmask.cumsum(-1) - 1).clamp(min=0)
        out = model(input_ids=x, use_cache=True, **prefix_kwargs, **{keep: 1})
        kv = getattr(out, key, None)
        if kv is None:
            key = "past_key_values" if key == "cache" else "cache"
            kv = getattr(out, key, None)
        if kv is None:
            raise UnsupportedCache("no cache returned")
        index = torch.tensor(idx, device=dev)
        y = torch.tensor(
            [list(a) + [pad] * (width - len(a)) for a in answers], device=dev, dtype=torch.long
        )
        target = torch.tensor(
            [list(a) + [-100] * (width - len(a)) for a in answers], device=dev, dtype=torch.long
        )

        def score(z, t):
            # FP32 cross entropy and FP64 summation. No prompt-length by vocabulary matrix.
            check(z.shape[:2] == t.shape, f"Unexpected logits {z.shape} for {t.shape}")
            z = z.reshape(-1, z.size(-1)).float()
            loss = torch.nn.functional.cross_entropy(
                z, t.to(z.device).reshape(-1), ignore_index=-100, reduction="none"
            )
            return -loss.view(t.shape).double().sum(-1)

        total = score(
            out.logits[:, -1:].index_select(0, index.to(out.logits.device)), target[:, :1]
        )
        del out
        if width > 1 and len(pmap) != len(rows):
            kv = branch(kv, index)
        if ragged:
            lengths = lengths.index_select(0, index)
            mask = torch.cat((pmask.index_select(0, index), torch.ones_like(y)), dim=1)
        n = len(rows)
        for a in range(1, width, chunk):
            live = sum(len(ans) > a for ans in answers)
            if live < n and hasattr(kv, "batch_select_indices"):
                kv = branch(kv, torch.arange(live, device=dev))
                n = live
            b = min(a + chunk, width)
            kw = {}
            if ragged:
                kw["attention_mask"] = mask[:n, : x.shape[1] + b - 1]
                kw["position_ids"] = (
                    lengths[:n, None] + torch.arange(a - 1, b - 1, device=dev)[None, :]
                )
            out = model(
                input_ids=y[:n, a - 1 : b - 1].contiguous(),
                use_cache=True,
                **kw,
                **{key: kv, keep: b - a},
            )
            kv = getattr(out, key)
            total[:n] += score(out.logits, target[:n, a:b])
            del out
        values = [None] * len(order)
        for i, v in zip(order, total.tolist()):
            check(math.isfinite(v) and v <= 1e-5, "Invalid log likelihood")
            values[i] = float(v)
        return values


@dataclass
class Generation:
    uid: str
    x: list
    budget: int
    task: str

    @property
    def size(self):
        return len(self.x) + self.budget


@dataclass
class Score:
    k: str
    w: int
    src: str
    targets: list
    x: list
    y: list

    @property
    def size(self):
        return len(self.x) + len(self.y)


def prefix(row, ctx):
    x = unpack(row["ids"])
    check(len(x) == row["ninput"] and H(x) == row["tsha"], "Frozen prompt token mismatch")
    check(x and len(x) + row["budget"] <= ctx, "Prompt exceeds frozen context")
    return x


def generation_jobs(db, m, ctx):
    jobs = []
    sql = """select j.id,j.ids,j.ninput,j.tsha,j.budget,r.s from jobs j join records r using(k)
           left join pred p using(id) where j.m=? and p.id is null"""
    for j in db.execute(sql, (m,)):
        jobs.append(Generation(j["id"], prefix(j, ctx), j["budget"], family(j["s"])))
    # Tasks with similar answer lengths share a batch. Process short tasks before very long windows.
    jobs.sort(key=lambda t: (t.budget, t.task, len(t.x), t.uid))
    return jobs


def score_jobs(db, m, ctx):
    """Deduplicate by exact answer tokens *within* the same fixed input and window."""
    jobs = []
    completed = defaultdict(dict)
    for k, w, a, b, n, v in db.execute("select k,w,src,tgt,n,total from ll where m=?", (m,)):
        completed[k, w][a, b] = (n, v)
    copies = []
    for r in db.execute("select k,split,nwin from records order by k").fetchall():
        k = r["k"]
        wanted = llpairs(r["split"])
        for w in range(r["nwin"]):
            done = completed[k, w]
            check(set(done).issubset(wanted), "Unexpected score key")
            if len(wanted) == len(done):
                continue
            rows = {
                j["c"]: j
                for j in db.execute(
                    """select j.c,j.ids,j.ninput,j.tsha,j.budget,p.ids answer
               from jobs j join pred p using(id) where j.k=? and j.w=? and j.m=? and j.c like 'P%'""",
                    (k, w, m),
                )
            }
            check(set(rows) == set(P), "Missing response for likelihood")
            answers = {a: tuple(unpack(row["answer"])) for a, row in rows.items()}
            prefixes = {a: prefix(row, ctx) for a, row in rows.items()}
            cached = {}
            grouped = defaultdict(list)
            for a, b in wanted:
                y = answers[b]
                check(len(prefixes[a]) + len(y) <= ctx, "Scoring overflow")
                if (a, b) in done:
                    n, total = done[a, b]
                    check(
                        len(y) == n and (not n or (total is not None and math.isfinite(total))),
                        "Invalid existing LL",
                    )
                    cached[a, y] = total
                else:
                    grouped[a, y].append(b)
            for (a, y), tgts in grouped.items():
                if not y or (a, y) in cached:
                    copies.extend((m, k, w, a, b, len(y), cached.get((a, y)), 0.0) for b in tgts)
                else:
                    jobs.append(Score(k, w, a, tgts, prefixes[a], y))
    # Preserve adjacent tasks for each distinct prefix even if continuation lengths differ.
    jobs.sort(key=lambda t: (len(t.x) // 128, t.k, t.w, t.src, -len(t.y)))
    return jobs, copies


AUDIT_DDL = """
create table if not exists fast_sessions(
  sid integer primary key, m text, started_utc text, code_hash text, settings text, checks text);
create table if not exists fast_batches(
  bid integer primary key, sid integer references fast_sessions, phase text, batch_size integer,
  rows_written integer, n_prefills integer, padded_input integer, output_tokens integer,
  chunk integer, seconds real, peak_alloc_gib real);
create table if not exists fast_items(
  bid integer references fast_batches, item text);
"""


class Limits:
    def __init__(self, m, model, ctx):
        self.ctx = ctx
        cfg = getattr(model.config, "text_config", model.config)
        kv_heads = getattr(cfg, "num_key_value_heads", None) or cfg.num_attention_heads
        head_dim = getattr(cfg, "head_dim", None) or cfg.hidden_size // cfg.num_attention_heads
        self.kv_bytes = (
            2
            * model.get_input_embeddings().weight.element_size()
            * cfg.num_hidden_layers
            * kv_heads
            * head_dim
        )
        self.cap = {
            "gen": integer("FAST_GEN", 8 if m == LLMS[1] else 16),
            "ll": integer("FAST_LL", 12 if m == LLMS[1] else 16),
        }
        self.max_tokens = integer("FAST_TOKENS", 24576 if m == LLMS[1] else 40960)
        self.chunk = integer("FAST_CHUNK", 96)
        self.logit_tokens = integer("FAST_LOGITS", 384 if cfg.vocab_size >= 200000 else 640)
        self.oom = {}
        self.gpu_budget = free_memory()

    def size(self, phase, length):
        # Account for KV growth up to max_new_tokens and concurrent activation/attention buffers.
        mem = max(1, int(0.52 * (self.gpu_budget - 1.5 * 2**30) / self.kv_bytes))
        n = max(1, min(self.cap[phase], min(self.max_tokens, mem) // length))
        for (p, l), cap in self.oom.items():
            if phase == p and length >= l:
                n = min(n, cap)
        return n

    def choose(self, phase, tasks, i):
        first = tasks[i]
        n = 1
        mx = len(first.x)
        mn = mx
        new = first.size - mx
        while n < self.cap[phase] and i + n < len(tasks):
            t = tasks[i + n]
            if phase == "gen" and (t.budget != first.budget or t.task != first.task):
                break
            imax, imin = max(mx, len(t.x)), min(mn, len(t.x))
            out = max(new, t.size - len(t.x))
            if imax + out > self.ctx or n + 1 > self.size(phase, imax + out):
                break
            if imax - imin > max(128, imin // 4):
                break
            # Large, left-padded attention masks can consume quadratic memory.
            if imin < imax and imax > 4096 and (n + 1) * imax**2 > 160_000_000:
                break
            mx, mn, new = imax, imin, out
            n += 1
        return n

    def reduce(self, phase, tasks):
        length = max(len(t.x) for t in tasks) + max(t.size - len(t.x) for t in tasks)
        n = max(1, len(tasks) // 2)
        self.oom[phase, max(1, length * 3 // 4)] = n
        self.gpu_budget = free_memory()
        return n


def smoke(db, m, model, tok, cfg, limits, do_gen, do_ll):
    """Compare against serial calibration tokens only. These probes never write pred or ll."""
    import torch

    result = {}
    if not ((do_gen and limits.cap["gen"] > 1) or (do_ll and limits.cap["ll"] > 1)):
        return result
    sample = db.execute(
        """select j.id,j.k,j.c,j.budget,j.ninput,j.tsha,j.ids,p.ids ans,p.stop,p.origin
          from jobs j join records r using(k) left join pred p using(id)
          where j.m=? and j.w=0 and r.split='calibration' and j.c in ('P5','P6')
          order by j.ninput,j.id""",
        (m,),
    ).fetchall()
    if not sample:
        # Only needed for custom test fixtures without a calibration split.
        limits.cap = {"gen": 1, "ll": 1}
        return {"fallback": "no calibration data"}
    pairs = defaultdict(list)
    for j in sample:
        pairs[j["k"]].append(j)

    # P5 vs P6 on the same document. Avoid unrelated cross-document likelihood probes.
    def key(group):
        return (
            -sum(v["origin"] == "fresh" for v in group),
            max(v["ninput"] for v in group),
            group[0]["k"],
        )

    probes = sorted(min(pairs.values(), key=key), key=lambda j: j["c"])
    if len(probes) == 1:
        probes = probes * 2
    check(len(probes) == 2 and probes[0]["budget"] == probes[1]["budget"], "Probe mismatch")
    xs = [prefix(j, cfg["contexts"][m]) for j in probes]
    k = min(24, probes[0]["budget"])
    if do_gen and limits.cap["gen"] > 1:
        expected = []
        for j, x in zip(probes, xs):
            if j["origin"] != "fresh":
                _, ids, stop = engine.generate(model, tok, x, k)
            else:
                ids = unpack(j["ans"])
                stop = "limit" if len(ids) >= k else j["stop"]
                ids = ids[:k]
            expected.append((ids, stop))
        try:
            got = generate_batch(model, tok, xs, k)
            exact = [(v[1], v[2]) for v in got] == expected
            result["generation"] = {
                "max_steps": k,
                "job_ids": [j["id"] for j in probes],
                "same": exact,
            }
            if not exact:
                limits.cap["gen"] = 1
        except torch.cuda.OutOfMemoryError:
            result["generation"] = {"fallback": "probe OOM"}
            limits.cap["gen"] = 1
        release()
        print("[check] greedy", result["generation"], "generation cap", limits.cap["gen"])
    if do_ll and limits.cap["ll"] > 1:
        # Distinct and shared prefixes; different answer lengths exercise both cache paths.
        seqs = [unpack(j["ans"]) if j["ans"] is not None else [] for j in probes]
        ys = [(v or x[-16:])[: min(len(x), 67, probes[0]["budget"])] for v, x in zip(seqs, xs)]
        rows = [(xs[0], ys[0]), (xs[0], ys[1][:9]), (xs[1], ys[1])]
        rows = rows[: limits.cap["ll"]]
        ref = [engine.score_raw(model, x, y, 32) for x, y in rows]
        try:
            got = lp_many(
                model,
                rows,
                min(limits.chunk, limits.logit_tokens // len(rows) or 1),
                tok.pad_token_id,
            )
            err = max(abs(a - b) / len(y) for a, b, (_, y) in zip(ref, got, rows))
            result["likelihood"] = {"max_mean_error": err, "tolerance": 0.002, "n": len(rows)}
            if err > 0.002:
                limits.cap["ll"] = 1
        except (torch.cuda.OutOfMemoryError, UnsupportedCache, NotImplementedError) as e:
            result["likelihood"] = {"fallback": type(e).__name__}
            limits.cap["ll"] = 1
        release()
        print("[check] teacher forcing", result["likelihood"], "LL cap", limits.cap["ll"])
    return result


def record(db, sid, phase, batch_size, n, prefills, width, tokens, chunk, elapsed, peak, items):
    cur = db.execute(
        """insert into fast_batches
       (sid,phase,batch_size,rows_written,n_prefills,padded_input,output_tokens,chunk,seconds,peak_alloc_gib)
       values(?,?,?,?,?,?,?,?,?,?)""",
        (sid, phase, batch_size, n, prefills, width, tokens, chunk, elapsed, peak),
    )
    db.executemany("insert into fast_items values(?,?)", [(cur.lastrowid, i) for i in items])


def process(db, m, model, tok, limits, sid, phase, jobs, already, goal):
    import torch

    cuda = torch.cuda.is_available()
    started = time.monotonic()
    tlog = started
    i = 0
    count = already
    physical = 0
    tokens = 0
    calls = 0
    if not jobs:
        check(already == goal, "Missing jobs")
        return
    print(f"[{phase}] {m} resume {already}/{goal} pending unique {len(jobs)}")
    while i < len(jobs):
        n = limits.choose(phase, jobs, i)
        chunk_cap = limits.chunk
        while True:
            batch = jobs[i : i + n]
            width = max(len(t.x) for t in batch)
            chunk = min(chunk_cap, max(1, limits.logit_tokens // n)) if phase == "ll" else 0
            if cuda:
                torch.cuda.reset_peak_memory_stats()
            if calls == 0 or width > 6000 or time.monotonic() - tlog > 30:
                print(
                    f"[{phase}] {m} next={count + 1}/{goal} bs={n} padded_in={width} chunk={chunk}",
                    flush=True,
                )
            ts = time.monotonic()
            try:
                if phase == "gen":
                    values = generate_batch(model, tok, [t.x for t in batch], batch[0].budget)
                else:
                    values = lp_many(model, [(t.x, t.y) for t in batch], chunk, tok.pad_token_id)
                break
            except torch.cuda.OutOfMemoryError:
                if n == 1 and (phase == "gen" or chunk <= 1):
                    raise
                fallback = "oom"
            except (UnsupportedCache, NotImplementedError):
                if phase != "ll" or n == 1:
                    raise
                fallback = "cache"
            # Drop traceback references before reclaiming CUDA memory. No writes on failed attempts.
            release()
            if fallback == "cache":
                limits.cap["ll"] = 1
                chunk_cap = min(chunk_cap, 32)
                n = 1
            elif n > 1 and (phase == "gen" or width >= 4096 or chunk <= 16):
                n = limits.reduce(phase, batch)
                chunk_cap = limits.chunk
            else:
                chunk_cap = max(1, chunk // 2)
            print(f"[retry] {m} {phase} {fallback} bs={n} chunk_cap={chunk_cap}", flush=True)
        elapsed = time.monotonic() - ts
        if phase == "ll" and chunk_cap < limits.chunk:
            limits.chunk = chunk_cap
        peak = torch.cuda.max_memory_allocated() / 2**30 if cuda else 0
        check(len(values) == n, "Invalid batch length")
        with db:
            if phase == "gen":
                rows = [
                    (t.uid, raw, pack(y), stop, elapsed / n, "fresh_batch" if n > 1 else "fresh")
                    for t, (raw, y, stop) in zip(batch, values)
                ]
                db.executemany("insert into pred values(?,?,?,?,?,?)", rows)
                items = [t.uid for t in batch]
                ntok = sum(len(v[1]) for v in values)
                prefills = n
            else:
                rows = [
                    (m, t.k, t.w, t.src, b, len(t.y), v, elapsed / n if j == 0 else 0.0)
                    for t, v in zip(batch, values)
                    for j, b in enumerate(t.targets)
                ]
                db.executemany("insert into ll values(?,?,?,?,?,?,?,?)", rows)
                items = [dump(r[1:5]) for r in rows]
                ntok = sum(len(t.y) for t in batch)
                prefills = len({(t.k, t.w, t.src) for t in batch})
            record(db, sid, phase, n, len(rows), prefills, width, ntok, chunk, elapsed, peak, items)
        calls += 1
        count += len(rows)
        tokens += ntok
        physical += n
        i += n
        now = time.monotonic()
        if calls <= 3 or i == len(jobs) or now - tlog >= 25 or width > 6000:
            dt = max(now - started, 1e-6)
            eta = (len(jobs) - i) * dt / i / 3600
            print(
                f"[{phase}] {m} {count}/{goal} bs={n} in={width} prefills={prefills} "
                f"peak={peak:.1f}GiB {tokens / dt:.1f} tok/s batch={elapsed:.1f}s "
                f"elapsed={dt / 60:.1f}m stage_ETA~{eta:.2f}h",
                flush=True,
            )
            tlog = now
    check(count == goal, f"Unexpected {phase} total {count}/{goal}")
    print(f"[complete] {m} {phase} jobs={physical} batches={calls} rows={count}/{goal}")


def counts(db, m):
    total, n = db.execute(
        """select count(*),count(p.id) from jobs j left join pred p using(id)
                       where j.m=?""",
        (m,),
    ).fetchone()
    ll = db.execute("select count(*) from ll where m=?", (m,)).fetchone()[0]
    return total, n, ll


def work(db, m, mode, device_map="auto"):
    import torch

    cfg = verify(db, [m])
    ctx = cfg["contexts"][m]
    total, n, ll = counts(db, m)
    target = cfg["ll_model"]
    check(ll <= target, "Too many likelihood rows")
    gen = mode in ("run", "generate") and n < total
    score = mode in ("run", "likelihood") and ll < target
    print(f"[resume] {m} responses {n}/{total}, likelihood {ll}/{target}", flush=True)
    if mode == "likelihood":
        check(n == total, "Complete generation first")
    if not gen and not score:
        return
    check(device_map == "cpu" or torch.cuda.is_available(), "No visible CUDA GPU")
    torch.manual_seed(SEED)
    db.executescript(AUDIT_DDL)
    code = fh(HERE / "fast_engine.py")
    prior = {
        r[0] for r in db.execute("select distinct code_hash from fast_sessions where m=?", (m,))
    }
    check(
        not prior or prior == {code},
        "Different batching code recorded for this model. Use the same A100 bundle to resume.",
    )
    model, tok = engine.load_model(m, cfg, device_map)
    gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"
    limits = Limits(m, model, ctx)
    print(
        f"[loaded] {m} {gpu} available={limits.gpu_budget / 2**30:.1f}GiB kv={limits.kv_bytes} B/token"
    )
    probes = smoke(db, m, model, tok, cfg, limits, gen, score)
    if limits.cap["ll"] == 1:
        limits.chunk = min(limits.chunk, 32)
    opts = dict(
        gpu=gpu,
        device_map=device_map,
        cap=limits.cap,
        chunk=limits.chunk,
        max_tokens=limits.max_tokens,
        logit_tokens=limits.logit_tokens,
        frozen_code=cfg["code"],
        timing="batch device wall time divided by effective batch size",
    )
    with db:
        sid = db.execute(
            """insert into fast_sessions(m,started_utc,code_hash,settings,checks)
           values(?,datetime('now'),?,?,?)""",
            (m, code, dump(opts), dump(probes)),
        ).lastrowid
    print("[batch settings]", dump(opts), flush=True)
    if gen:
        pending = generation_jobs(db, m, ctx)
        check(len(pending) == total - n, "Generation scheduling error")
        process(db, m, model, tok, limits, sid, "gen", pending, n, total)
        del pending
        release()
    if score:
        print("[ll] checking identical targets and missing cells", flush=True)
        jobs, copies = score_jobs(db, m, ctx)
        check(ll + len(copies) + sum(len(t.targets) for t in jobs) == target, "LL scheduling error")
        if copies:
            with db:
                db.executemany("insert into ll values(?,?,?,?,?,?,?,?)", copies)
                record(
                    db,
                    sid,
                    "reuse_ll",
                    0,
                    len(copies),
                    0,
                    0,
                    0,
                    0,
                    0.0,
                    0.0,
                    [dump(v[1:5]) for v in copies],
                )
            ll += len(copies)
        print(f"[ll] {len(jobs)} distinct computations, {len(copies)} empty or previously scored")
        process(db, m, model, tok, limits, sid, "ll", jobs, ll, target)
    _, done, sc = counts(db, m)
    check(done == total and (mode == "generate" or sc == target), "Incomplete SQLite commit")
    del model, tok


def run_models(mode):
    want = os.environ.get("ONLY", "all").lower()
    chosen = [m for m in LLMS if want in {"all", m, envs()[m].lower()}]
    check(chosen, "ONLY must be qwen, gemma, mistral or all")
    # Lock all selected models before touching any GPU. Serial pilot uses these same locks.
    from contextlib import ExitStack

    with ExitStack() as stack:
        for m in chosen:
            lock = stack.enter_context((RUN / (m + ".lock")).open("a"))
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError as exc:
                raise RuntimeError(
                    f"A pilot or run is still processing {m}. Wait for it to finish."
                ) from exc
        for m in chosen:
            db = conn()
            try:
                work(db, m, mode, os.environ.get("DEVICE_MAP", "auto"))
            finally:
                db.close()
                release()
        db = conn()
        try:
            status(db)
        finally:
            db.close()
