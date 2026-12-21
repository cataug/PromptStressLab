"""Resumable single-device / Accelerate inference. One transaction per successful call."""

import fcntl
import gc
import inspect
import os
import time
from pathlib import Path

from shared import (
    LLMS,
    RUN,
    SEED,
    H,
    check,
    conn,
    envs,
    llpairs,
    pack,
    read,
    status,
    unpack,
    verify,
)
from templates import tokenizer


def load_model(m, config, device_map):
    import torch
    import transformers as hf

    ref = config["models"][m]
    path = Path(ref["path"])
    tok = tokenizer(path)
    cfg = read(path / "config.json")
    cls = (
        hf.AutoModelForImageTextToText
        if cfg.get("model_type") == "gemma3"
        else hf.AutoModelForCausalLM
    )
    dev = {"": 0} if device_map == "full" else device_map
    dtype = torch.bfloat16
    if device_map == "cpu" and os.environ.get("TEST_CPU") == "1":
        dtype = torch.float32
    opts = dict(
        use_kernels=False,
        local_files_only=True,
        device_map=dev,
        low_cpu_mem_usage=True,
        attn_implementation="sdpa",
    )
    try:
        model = cls.from_pretrained(path, dtype=dtype, **opts)
    except TypeError as e:
        if "dtype" not in str(e):
            raise
        model = cls.from_pretrained(path, torch_dtype=dtype, **opts)
    model.eval()
    # Prevent any checkpoint-specific beam search or auxiliary outputs from changing the design.
    model.generation_config.do_sample = False
    model.generation_config.num_beams = 1
    model.generation_config.output_hidden_states = False
    model.generation_config.output_attentions = False
    model.generation_config.output_scores = False
    return model, tok


def keep_arg(model):
    names = inspect.signature(model.forward).parameters
    for name in ("logits_to_keep", "num_logits_to_keep"):
        if name in names:
            return name
    raise RuntimeError(
        "The installed forward() lacks logits_to_keep. Cannot safely score a long prefix."
    )


def lp_kernel(model, prefix, answer, chunk):
    """Causal y[i] gets the logit at len(prefix)+i-1. Prefix evaluated once."""
    import torch

    if not answer:
        return None
    dev = model.get_input_embeddings().weight.device
    x = torch.tensor([prefix], device=dev, dtype=torch.long)
    y = torch.tensor(answer, device=dev, dtype=torch.long)
    keep = keep_arg(model)
    with torch.inference_mode():
        out = model(input_ids=x, use_cache=True, **{keep: 1})
        cache_name = (
            "cache" if "cache" in inspect.signature(model.forward).parameters else "past_key_values"
        )
        kv = getattr(out, cache_name, None)
        if kv is None:
            cache_name = "past_key_values" if cache_name == "cache" else "cache"
            kv = getattr(out, cache_name, None)
        check(kv is not None, "This model failed to return the KV cache")

        def score(z, t):
            z = z.reshape(-1, z.size(-1)).float()
            check(len(z) == len(t), "Unexpected number of logits")
            return (
                -torch.nn.functional.cross_entropy(z, t.to(z.device), reduction="none")
                .double()
                .sum()
            )

        total = score(out.logits[:, -1:, :], y[:1])
        del out
        for a in range(1, len(answer), chunk):
            b = min(a + chunk, len(answer))
            batch = y[a - 1 : b - 1].unsqueeze(0)
            out = model(input_ids=batch, use_cache=True, **{cache_name: kv, keep: b - a})
            kv = getattr(out, cache_name)
            total += score(out.logits, y[a:b])
            del out
        ans = total.item()
        check(-float("inf") < ans <= 1e-5, "Nonfinite or positive token log-likelihood")
        return float(ans)


def score_raw(model, prefix, answer, chunk):
    import torch

    while True:
        try:
            return lp_kernel(model, prefix, answer, chunk)
        except torch.cuda.OutOfMemoryError:
            if chunk <= 1:
                raise
        chunk = max(1, chunk // 2)
        gc.collect()
        torch.cuda.empty_cache()
        print("[OOM] retrying pair with chunk", chunk)


def generate(model, tok, ids, budget):
    import torch

    device = model.get_input_embeddings().weight.device
    x = torch.tensor([ids], device=device, dtype=torch.long)
    params = dict(
        input_ids=x,
        attention_mask=torch.ones_like(x),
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
    with torch.inference_mode():
        pred = model.generate(**params)
    ids = pred[0, len(ids) :].tolist()
    stop = "limit"
    if ids and ids[-1] == tok.eos_token_id:
        stop = "eos"
        ids.pop()
    elif len(ids) < budget:
        stop = "other"
    return tok.decode(ids, skip_special_tokens=True).strip(), ids, stop


def work(db, m, mode, chunk, device_map):
    import torch

    check(chunk >= 1, "LP_CHUNK must be positive")
    cfg = verify(db, [m])
    check(
        device_map == "cpu" or torch.cuda.is_available(),
        "No visible CUDA GPU. Check CUDA_VISIBLE_DEVICES.",
    )
    if torch.cuda.is_available():
        print(
            f"[GPU] {torch.cuda.get_device_name(0)} free={torch.cuda.mem_get_info()[0] / 2**30:.1f} GiB"
        )
    torch.manual_seed(SEED)
    gen = mode in ("pilot", "generate", "run")
    ll = mode in ("pilot", "likelihood", "run")
    pilot = mode == "pilot"
    records = db.execute("""select k,s,split,nwin,abl from records order by split,s,k""").fetchall()
    if pilot:
        # Use 11 calibration units. They are part of the final run.
        picks = {}
        for r in records:
            if r["split"] == "calibration":
                picks.setdefault(r["s"], r)
        records = list(picks.values())
    already = db.execute(
        "select count(*) from pred join jobs using(id) where m=?", (m,)
    ).fetchone()[0]
    target = db.execute("select count(*) from jobs where m=?", (m,)).fetchone()[0]
    sc = db.execute("select count(*) from ll where m=?", (m,)).fetchone()[0]
    print(f"[{mode}] {m} resume responses {already}/{target}, likelihood {sc}/{cfg['ll_model']}")
    if not pilot and (not gen or already == target) and (not ll or sc == cfg["ll_model"]):
        return
    if mode == "likelihood":
        check(already == target, "Finish generation before separate likelihood stage")
    model = tok = None

    def load():
        nonlocal model, tok
        if model is None:
            model, tok = load_model(m, cfg, device_map)
            print("[loaded]", m, "keep:", keep_arg(model))

    since = time.monotonic()
    t0 = since
    newly = 0
    for i, r in enumerate(records, 1):
        k, sp = r["k"], r["split"]
        for w in range(r["nwin"]):
            if pilot and w > 0:
                continue
            jobs = {
                j["c"]: j
                for j in db.execute(
                    """select j.*,p.ids as answer from jobs j
                   left join pred p using(id) where j.k=? and j.w=? and j.m=?""",
                    (k, w, m),
                )
            }
            done = {
                (q[0], q[1])
                for q in db.execute("select src,tgt from ll where k=? and m=? and w=?", (k, m, w))
            }
            need = ("P5", "P6") if pilot else tuple(jobs)
            pending = [c for c in need if jobs[c]["answer"] is None] if gen else []
            pairs = (
                [(a, b) for a, b in llpairs(sp) if (a, b) not in done and a in need and b in need]
                if ll
                else []
            )
            if not (pending or pairs):
                continue
            load()
            ans = {c: unpack(j["answer"]) for c, j in jobs.items() if j["answer"] is not None}
            prefixes = {c: unpack(jobs[c]["ids"]) for c in need}
            for c in pending:
                j = jobs[c]
                print(
                    f"[gen] {m} {already + 1}/{target} {r['s']} {k[:8]} w{w} {c} in={j['ninput']}",
                    end="\r",
                    flush=True,
                )
                ts = time.monotonic()
                raw, y, stop = generate(model, tok, prefixes[c], j["budget"])
                with db:
                    db.execute(
                        "insert into pred values(?,?,?,?,?,?)",
                        (j["id"], raw, pack(y), stop, time.monotonic() - ts, "fresh"),
                    )
                ans[c] = y
                newly += 1
                already += 1
            computed = {}
            for a, b in pairs:
                y = ans[b]
                cachekey = (a, H(y))
                check(len(prefixes[a]) + len(y) <= cfg["contexts"][m], "Scoring overflow")
                if cachekey in computed:
                    total = computed[cachekey]
                    elapsed = 0.0
                else:
                    ts = time.monotonic()
                    total = score_raw(model, prefixes[a], y, chunk)
                    elapsed = time.monotonic() - ts
                    computed[cachekey] = total
                with db:
                    db.execute(
                        "insert into ll values(?,?,?,?,?,?,?,?)",
                        (m, k, w, a, b, len(y), total, elapsed),
                    )
                sc += 1
                if time.monotonic() - since > 45:
                    print(f"\n[score] {m} {sc}/{cfg['ll_model']} current={a}|{b} tokens={len(y)}")
                    since = time.monotonic()
        if pilot or i % 10 == 0 or i == len(records):
            print(
                f"\n[{m}] units={i}/{len(records)} answers={already}/{target} LL={sc}/{cfg['ll_model']} added={newly} elapsed={(time.monotonic() - t0) / 60:.1f}m"
            )
    del model, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def run_models(mode):
    want = os.environ.get("ONLY", "all").lower()
    chosen = [m for m in LLMS if want in {"all", m, envs()[m].lower()}]
    check(chosen, "ONLY must be qwen, gemma, mistral or all")
    for m in chosen:
        with (RUN / (m + ".lock")).open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            db = conn()
            try:
                work(
                    db,
                    m,
                    mode,
                    int(os.environ.get("LP_CHUNK", "32")),
                    os.environ.get("DEVICE_MAP", "auto"),
                )
            finally:
                db.close()
    db = conn()
    status(db)
    db.close()
