"""Reference evaluation, fields, and conditional likelihood. Schema failure is not an empty set."""

import json
import os
import re
from collections import Counter, defaultdict
from functools import lru_cache

import numpy as np
from scipy.optimize import linear_sum_assignment
from shared import (
    ADJ,
    ALLPAIRS,
    ENC,
    OLD,
    RUN,
    A,
    H,
    P,
    check,
    family,
    fprint,
    read,
    txt,
    unpack,
    write,
)


def norm(s):
    return txt(s).casefold()


@lru_cache(maxsize=150000)
def words(s):
    return frozenset(re.findall(r"\w+", s.casefold(), flags=re.UNICODE))


def jacc(a, b):
    return 1 - len(a & b) / len(a | b) if a or b else 0.0


def wordset(vals):
    return set().union(*(words(v) for v in vals))


def nonblank(v):
    return isinstance(v, str) and bool(v.strip())


def strict(raw):
    def pairs(xs):
        check(len(dict(xs)) == len(xs), "duplicate JSON key")
        return dict(xs)

    def reject(k):
        raise ValueError(k)

    return json.loads(raw, object_pairs_hook=pairs, parse_constant=reject)


def schema(r, x, spec):
    s = r["setting"]
    check(isinstance(x, dict), "object required")
    if s == "CUAD":
        check(
            set(x) == {"answers"}
            and isinstance(x["answers"], list)
            and all(map(nonblank, x["answers"])),
            "answers",
        )
        return
    required = (
        {"entities", "relations"} if s in OLD else {"relations" if s == "DocRED" else "entities"}
    )
    check(set(x) == required and all(isinstance(v, list) for v in x.values()), "keys or array")
    for e in x.get("entities", []):
        check(isinstance(e, dict) and e.get("type") in spec["entity_types"], "entity type")
        if s in OLD:
            check(set(e) == {"type", "text"} and nonblank(e["text"]), "entity keys")
        else:
            check(
                set(e) == {"type", "start", "end"}
                and type(e["start"]) is int
                and type(e["end"]) is int
                and 0 <= e["start"] < e["end"] <= len(r["tokens"]),
                "token span",
            )
    ids = (
        {c["id"] for c in r.get("clusters", [])}
        if s == "DocRED"
        else {norm(e["text"]) for e in x.get("entities", []) if "text" in e}
    )
    for rel in x.get("relations", []):
        check(
            isinstance(rel, dict)
            and set(rel) == {"head", "type", "tail"}
            and rel["type"] in spec["relation_types"],
            "relation type",
        )
        for a in ("head", "tail"):
            v = rel[a]
            check(nonblank(v) and (v if s == "DocRED" else norm(v)) in ids, "relation endpoint")


def parse(r, raws, spec):
    flags = []
    xs = []
    for raw in raws:
        try:
            x = strict(raw)
        except (ValueError, TypeError, OverflowError, RecursionError):
            flags.append("json")
            continue
        try:
            schema(r, x, spec)
        except (ValueError, TypeError, KeyError) as e:
            flags.append("schema " + str(e))
            continue
        xs.append(x)
    if flags:
        return None, int("json" not in flags), " | ".join(sorted(set(flags)))
    if r["setting"] == "CUAD":
        return {"answers": list(dict.fromkeys(t for x in xs for t in x["answers"]))}, 1, ""
    check(len(xs) == 1, "Multiple windows on a non-CUAD task")
    return xs[0], 1, ""


def triples(s, x):
    convert = (lambda a: a) if s == "DocRED" else norm
    return [(convert(t["head"]), t["type"], convert(t["tail"])) for t in x.get("relations", [])]


def entities(s, x):
    if s == "CUAD":
        return [
            (a, "answers")
            for a in dict.fromkeys(v["text"] if isinstance(v, dict) else v for v in x["answers"])
        ]
    if s in OLD:
        return [(norm(e["text"]), e["type"]) for e in x["entities"]]
    return [((e["start"], e["end"]), e["type"]) for e in x["entities"]]


def counts(g, p, tp=None):
    if tp is None:
        tp = sum((Counter(g) & Counter(p)).values())
    return float(2 * tp / (len(g) + len(p)) if g or p else 1.0), int(tp)


def partial(g, p):
    # Legacy greedy matching, threshold >= 0.5. BIO uses overlap of token positions.
    if not g or not p:
        return counts(g, p)[0]

    def tok(a):
        return set(range(*a)) if isinstance(a, tuple) else words(a)

    gt = [(tok(x), l) for x, l in g]
    pred = [(tok(x), l) for x, l in p]
    candidates = []
    for i, (a, l) in enumerate(pred):
        for j, (b, u) in enumerate(gt):
            if l != u:
                continue
            v = 1 - jacc(a, b) if a or b else float(g[j][0] == p[i][0])
            if v >= 0.5:
                candidates.append((v, i, j))
    left, right = set(), set()
    for _, i, j in sorted(candidates, reverse=True):
        if i not in left and j not in right:
            left.add(i)
            right.add(j)
    return counts(g, p, len(left))[0]


def answer_soft(g, p):
    if not g or not p:
        return counts(g, p)[0]

    def score(a, b):
        aa, bb = Counter(re.findall(r"\w+", norm(a))), Counter(re.findall(r"\w+", norm(b)))
        n = sum(aa.values()) + sum(bb.values())
        return 2 * sum((aa & bb).values()) / n if n else float(a == b)

    z = np.array([[score(a[0], b[0]) for b in p] for a in g])
    rr, cc = linear_sum_assignment(-z)
    return float(2 * z[rr, cc].sum() / (len(g) + len(p)))


def evaluate(r, x):
    s = r["setting"]
    gold = r["gold"]
    out = {}
    if s != "DocRED":
        g = entities(s, gold)
        p = entities(s, x) if x is not None else []
        f, tp = counts(g, p)
        out.update(
            exact=f if x is not None else 0.0,
            partial=partial(g, p) if x is not None else 0.0,
            gold_n=len(g),
            pred_n=len(p),
            tp=tp,
        )
        if s == "CUAD":
            out.update(
                answerability=float(x is not None and bool(g) == bool(p)),
                answerable=int(bool(g)),
                soft_f1=answer_soft(g, p) if x is not None else 0.0,
                unsupported=sum(v not in r["input_text"] for v, _ in p),
            )
        elif s in OLD:
            out["unsupported"] = sum(v not in norm(r["input_text"]) for v, _ in p)
        else:
            out["unsupported"] = 0
    if s in ("DocRED", "SciERC", "SciER"):
        g = triples(s, gold)
        p = triples(s, x) if x is not None else []
        if s == "DocRED":
            g, p = list(set(g)), list(set(p))
        f, tp = counts(g, p)
        out.update(
            relation_f1=f if x is not None else 0.0, gold_rel=len(g), pred_rel=len(p), tp_rel=tp
        )
        if s == "DocRED":
            out.update(gold_n=len(g), pred_n=len(p), tp=tp)
    out["quality"] = out["relation_f1"] if s == "DocRED" else out["exact"]
    return out


def field_names(s, spec):
    if s == "CUAD":
        return ["answers"]
    return list(spec.get("entity_types", [])) + (
        ["__RELATIONS__"] if spec.get("relation_types") else []
    )


def fields(r, x, spec):
    if x is None:
        return None
    s = r["setting"]
    out = defaultdict(set)
    if s == "CUAD":
        out["answers"].update(norm(a) for a in x["answers"])
    else:
        for e in x.get("entities", []):
            t = e["text"] if s in OLD else " ".join(r["tokens"][e["start"] : e["end"]])
            out[e["type"]].add(norm(t))
        names = {}
        if s == "DocRED":
            for c in r["clusters"]:
                name = next((m["text"] for m in c["mentions"] if m["text"].strip()), "")
                names[c["id"]] = c["id"] + " " + name
        for a, l, b in triples(s, x):
            label = spec.get("rel_info", {}).get(l, l)
            out["__RELATIONS__"].add(norm(f"{names.get(a, a)} || {label} || {names.get(b, b)}"))
    return {f: sorted(v) for f, v in out.items() if v}


def meta(r, m):
    return dict(
        k=r["k"],
        setting=r["setting"],
        family=family(r["setting"]),
        model=m,
        rid=r["record_id"],
        split=r["partition"],
        source_split=r["source_split"],
        group=r["grp"],
        text_hash=fprint(r["input_text"]),
    )


def measure(db, specs):
    metrics = []
    outputs = {}
    vocab = set()
    for rec in db.execute("select * from records order by k"):
        r = unpack(rec["body"])
        k = r["k"]
        spec = specs[r["setting"]]["spec"]
        jobs = defaultdict(list)
        for j in db.execute(
            """select m,c,w,lo,hi,raw,p.ids,stop,origin,seconds,ninput
              from jobs j join pred p using(id) where k=? order by w""",
            (k,),
        ):
            jobs[j["m"], j["c"]].append(j)
        for (m, c), js in jobs.items():
            check(len(js) == rec["nwin"], f"Missing generation {k}/{m}/{c}")
            x, jv, err = parse(r, [j["raw"] for j in js], spec)
            values = evaluate(r, x)
            if r["setting"] == "CUAD":
                ans = r["gold"]["answers"]
                values["gold_in_window"] = sum(
                    any(j["lo"] <= a["start_char"] and j["hi"] >= a["end_char"] for j in js)
                    for a in ans
                )
                values["gold_offsets"] = len(ans)
            fi = fields(r, x, spec)
            if fi is not None:
                for v in fi.values():
                    vocab.update(v)
            origins = {j["origin"] for j in js}
            origin = next(iter(origins)) if len(origins) == 1 else "mixed_windows"
            new_only = origins.issubset({"fresh", "fresh_batch"})
            row = dict(
                **meta(r, m),
                condition=c,
                block="main" if c in P else "ablation",
                origin=origin,
                nwin=len(js),
                input_tokens=sum(j["ninput"] for j in js),
                output_tokens=sum(len(unpack(j["ids"])) for j in js),
                latency=sum(j["seconds"] for j in js) if origin == "fresh" else None,
                truncated=int(any(j["stop"] == "limit" for j in js)) if new_only else None,
                amortized_seconds=sum(j["seconds"] for j in js) if new_only else None,
                batch_windows=sum(j["origin"] == "fresh_batch" for j in js),
                json_valid=jv,
                valid=int(x is not None),
                failure=err,
                **values,
            )
            metrics.append(row)
            outputs.setdefault((k, m), {})[c] = (row, fi)
    return metrics, outputs, sorted(vocab)


def likelihood(db, r, m):
    # z[a,b]=log P(y_b | x_a). Pairwise symmetry is the mean of both directions.
    obs = defaultdict(dict)
    for z in db.execute("select * from ll where k=? and m=?", (r["k"], m)):
        obs[z["src"], z["tgt"]][z["w"]] = (z["n"], z["total"])
    terms = {}
    for (a, b), allw in obs.items():
        check(len(allw) == r["nwin"], "Missing directed likelihood")
        ref = obs[b, b]
        total, n = 0.0, 0
        for w, (nt, ll) in allw.items():
            nr, base = ref[w]
            check(nr == nt, "Scored response changed length")
            if nt:
                total += abs(ll - base)
                n += nt
        terms[a, b] = total / n if n else np.nan
    return {(a, b): (terms[a, b] + terms[b, a]) / 2 for a, b in ALLPAIRS if (a, b) in terms}


def embed(m, path, vocab, proof, device, bsize):
    import gc

    import torch
    from transformers import AutoModel, AutoTokenizer, CLIPTextModelWithProjection

    fp = (
        RUN / "embeddings" / (m + "_" + H([vocab, proof["sha256"], "a100-v1", bsize])[:24] + ".npy")
    )
    fp.parent.mkdir(exist_ok=True)
    if not fp.exists():
        tok = AutoTokenizer.from_pretrained(path, local_files_only=True, use_fast=True)
        cls = CLIPTextModelWithProjection if m == "clip" else AutoModel
        model = (
            cls.from_pretrained(path, local_files_only=True, use_kernels=False).eval().to(device)
        )
        check(bsize > 0, "EMBED_BATCH must be positive")
        nmax = {"clip": 77, "mpnet": 384, "specter": 512}[m]
        cfg = getattr(model.config, "text_config", model.config)
        limit = min(nmax, int(getattr(cfg, "max_position_embeddings", nmax)))
        start = trunc = 0
        arr = None
        order = sorted(range(len(vocab)), key=lambda i: len(vocab[i]))
        batch_requested = bsize
        while start < len(vocab):
            indices = order[start : start + bsize]
            batch = [vocab[i] for i in indices]
            retry = False
            try:
                with torch.inference_mode():
                    features = tok(
                        batch, padding=True, truncation=True, max_length=limit, return_tensors="pt"
                    )
                    features = {
                        k: v.to(device)
                        for k, v in features.items()
                        if k in ("input_ids", "attention_mask")
                    }
                    out = model(**features)
                    if m == "clip":
                        v = out.text_embeds
                    elif m == "specter":
                        v = out.last_hidden_state[:, 0]
                    else:
                        mask = features["attention_mask"].unsqueeze(-1)
                        v = (out.last_hidden_state * mask).sum(1) / mask.sum(1).clamp(min=1)
                    v = torch.nn.functional.normalize(v.float(), dim=-1).cpu().numpy()
                    check(
                        np.isfinite(v).all() and (np.linalg.norm(v, axis=1) > 0.9).all(),
                        "Invalid encoder output",
                    )
                    if arr is None:
                        arr = np.empty((len(vocab), v.shape[1]), np.float32)
                    arr[indices] = v
                    near = (features["attention_mask"].sum(1) == limit).cpu().tolist()
                    trunc += sum(
                        len(tok.encode(t, verbose=False)) > limit
                        for t, full in zip(batch, near)
                        if full
                    )
                    del out, features
            except torch.cuda.OutOfMemoryError:
                if bsize <= 1:
                    raise
                bsize = max(bsize // 2, 1)
                retry = True
            if retry:
                out = features = mask = v = None
                gc.collect()
                torch.cuda.empty_cache()
                print(f"[OOM] {m} embedding batch -> {bsize}")
                continue
            start += len(batch)
            if start % (100 * bsize) == 0 or start == len(vocab):
                print(f"[{m}] {start}/{len(vocab)}")
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        if arr is None:
            arr = np.empty((0, 0), np.float32)
        with fp.with_suffix(".tmp").open("wb") as f:
            np.save(f, arr)
        write(
            fp.with_suffix(".json"),
            dict(
                items=len(vocab),
                encoder=m,
                max_tokens=limit,
                truncated=trunc,
                batch_requested=batch_requested,
                batch_final=bsize,
                model_sha256=proof["sha256"],
            ),
        )
        os.replace(fp.with_suffix(".tmp"), fp)
    mat = np.load(fp, mmap_mode="r" if vocab else None, allow_pickle=False)
    check(mat.shape[0] == len(vocab), "Corrupt embeddings")
    return mat, read(fp.with_suffix(".json"))


def centers(fields, vocab, emb):
    if fields is None:
        return None
    out = {}
    for f, items in fields.items():
        ids = [vocab[v] for v in items]
        vecs = {}
        for m, a in emb.items():
            u = a[ids].mean(0)
            vecs[m] = u / max(1e-12, float(np.linalg.norm(u)))
        out[f] = (set(items), wordset(items), vecs)
    return out


SCORES = (*ENC, "token_jaccard", "set_jaccard")


def field_distance(left, right):
    if left is None or right is None:
        return dict.fromkeys(SCORES, float(left is not right))
    a, at, av = left
    b, bt, bv = right
    d = {"set_jaccard": jacc(a, b), "token_jaccard": jacc(at, bt)}
    for m in ENC:
        d[m] = 0.0 if a == b else float(np.clip(1.0 - av[m].dot(bv[m]), 0, 2))
    return d


def meancomplete(xs):
    return float(np.mean(xs)) if len(xs) > 0 and all(np.isfinite(xs)) else np.nan


def diff(a, b):
    if a is None or b is None:
        return np.nan
    return b - a


def pair_data(db, outputs, specs, vocab, emb):
    rows, docs, byfield, ab, examples = [], [], [], [], []
    vi = {t: i for i, t in enumerate(vocab)}
    for (k, m), cs in outputs.items():
        rec = db.execute("select * from records where k=?", (k,)).fetchone()
        s = rec["s"]
        spec = specs[s]["spec"]
        fields = field_names(s, spec)
        first = cs["P1"][0]
        base = {
            k1: first[k1]
            for k1 in (
                "k",
                "setting",
                "family",
                "model",
                "rid",
                "split",
                "source_split",
                "group",
                "text_hash",
            )
        }
        vec = {c: centers(fi, vi, emb) for c, (row, fi) in cs.items()}
        pos = likelihood(db, rec, m)
        docpairs = []
        pairs = list(ALLPAIRS)
        if rec["abl"]:
            pairs += [("P3", a) for a in A] + [
                ("P4", "A2"),
                ("A2", "P5"),
                ("A5", "P6"),
                ("A6", "P6"),
            ]
        for a, b in pairs:
            left, right = cs[a][0], cs[b][0]
            isadj = (a, b) in ADJ
            d = right["quality"] - left["quality"]
            row = dict(
                **base,
                src=a,
                tgt=b,
                transition=a + "->" + b,
                adjacent=int(isadj),
                both_valid=left["valid"] * right["valid"],
                invalid_from=1 - left["valid"],
                invalid_to=1 - right["valid"],
                schema_break=left["valid"] * (1 - right["valid"]),
                from_quality=left["quality"],
                to_quality=right["quality"],
                delta=d,
                magnitude=abs(d),
                drop=int(d <= -0.10 + 1e-12),
                change=int(abs(d) >= 0.1 - 1e-12),
                both_pred_nonempty=int(left["pred_n"] > 0 and right["pred_n"] > 0),
                gold_nonempty=int(left["gold_n"] > 0),
                delta_partial=diff(left.get("partial"), right.get("partial")),
                delta_relation=diff(left.get("relation_f1"), right.get("relation_f1")),
                delta_input=right["input_tokens"] - left["input_tokens"],
                delta_output=right["output_tokens"] - left["output_tokens"],
                posix=pos.get((a, b), np.nan),
            )
            if row["both_valid"]:
                active = set(vec[a]) | set(vec[b])
                ds = []
                for f in sorted(active):
                    v = field_distance(vec[a].get(f), vec[b].get(f))
                    ds.append(v)
                    if isadj:
                        byfield.append(
                            dict(
                                **base,
                                field=f,
                                transition=row["transition"],
                                empty_switch=int((f in vec[a]) != (f in vec[b])),
                                **v,
                            )
                        )
                check(active <= set(fields), "Field outside frozen schema")
                for name in SCORES:
                    total = sum(v[name] for v in ds)
                    row[name] = total / len(fields)
                    row[name + "_active"] = total / max(1, len(active))
                row["active_fields"] = len(active)
                row["empty_switches"] = len(set(vec[a]) ^ set(vec[b]))
                row["exact_output_change"] = int(cs[a][1] != cs[b][1])
                if isadj and base["split"] == "evaluation" and row["mpnet"] > 0:
                    examples.append(
                        dict(
                            **base,
                            transition=row["transition"],
                            delta=d,
                            mpnet=row["mpnet"],
                            token_jaccard=row["token_jaccard"],
                            removed={
                                f: sorted(set(cs[a][1].get(f, [])) - set(cs[b][1].get(f, [])))
                                for f in sorted(active)
                            },
                            added={
                                f: sorted(set(cs[b][1].get(f, [])) - set(cs[a][1].get(f, [])))
                                for f in sorted(active)
                            },
                        )
                    )
            else:
                for name in SCORES:
                    row[name] = row[name + "_active"] = np.nan
                row["active_fields"] = row["empty_switches"] = row["exact_output_change"] = np.nan
            if (a, b) in ALLPAIRS:
                rows.append(row)
                docpairs.append(row)
                if rec["abl"] and (a, b) in [("P3", "P4"), ("P3", "P5"), ("P3", "P6")]:
                    ab.append(row)
            else:
                ab.append(row)
        doc = dict(
            **base,
            valid6=int(all(x["both_valid"] for x in docpairs)),
            prosa_style_pss=meancomplete([x["magnitude"] for x in docpairs]),
            pss_partial=meancomplete([abs(x["delta_partial"]) for x in docpairs]),
        )
        for metric in (*SCORES, "posix"):
            doc[metric] = meancomplete([x[metric] for x in docpairs])
            doc[metric + "_adj"] = meancomplete([x[metric] for x in docpairs if x["adjacent"]])
        docs.append(doc)
    return rows, docs, byfield, ab, examples

# Final evaluation overlay (does not change generation or likelihood).
def measure(db, specs):
    import sys
    from evaluation_final import measure_for_engine
    return measure_for_engine(db, specs, sys.modules[__name__])

# evaluation overlay SHA256: 41493423b00a6ad3b50196a00839c3b4fb0bb30dc9bc7f3d4153c202b6c5d9f0
