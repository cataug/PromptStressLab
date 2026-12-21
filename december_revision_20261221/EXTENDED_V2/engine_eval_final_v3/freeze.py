import os
import time
from collections import Counter
from pathlib import Path

from inputs import cohort
from shared import (
    ALIASES,
    DDL,
    GENERIC,
    LIMIT,
    LLMS,
    OLD,
    ROOT,
    RUN,
    A,
    H,
    P,
    check,
    codeid,
    config,
    conn,
    dump,
    fh,
    lines,
    llpairs,
    model_proof,
    pack,
    paths,
    read,
    runtime,
    status,
    table,
    write,
)
from templates import context, tokenizer, windows

RUNNER = "c869dc168eddb18ae08c23cfa3c805905842c44d6b8e19bb3ff87cf216f13e30"


def old_data():
    bykey = {}
    p = ROOT / "manifests/experiment_jobs.jsonl"
    if p.exists():
        for j in lines(p):
            if j["phase"] != "main" or j["condition"] not in P:
                continue
            k = (j["model_id"], j["dataset"], j["split"], str(j["record_id"]), j["condition"])
            check(k not in bykey, "Duplicate legacy job")
            bykey[k] = j
    answers = {}
    files = list(sorted((ROOT / "outputs/generations").rglob("predictions.jsonl")))
    for path in files:
        for i, j in enumerate(lines(path), 1):
            if (
                j.get("phase") != "main"
                or j.get("status") not in ("ok", "invalid_json")
                or not isinstance(j.get("raw_output"), str)
            ):
                continue
            uid = j["job_id"]
            if uid in answers and answers[uid].get("raw_output") != j["raw_output"]:
                answers[uid] = {"conflict": True}
            elif uid not in answers:
                answers[uid] = dict(j, file=str(path), line=i)
    evidence = {}
    if os.environ.get("PROOF"):
        for q in lines(Path(os.environ["PROOF"])):
            check(q["job_id"] not in evidence, "Duplicate proof")
            evidence[q["job_id"]] = q
    runner = ROOT / "scripts/run_model_experiment.py"
    runner_ok = runner.exists() and fh(runner) == RUNNER
    meta = {}
    for m in LLMS:
        path = ROOT / "outputs/generations" / m / "run_metadata.json"
        if path.exists():
            meta[m] = read(path)
    return bykey, answers, evidence, runner_ok, meta


def compare(m, r, c, prompt, ids, budget, uid, legacy, proof, mode, tok):
    jobs, preds, extra, runner_ok, meta = legacy
    s = r["setting"]
    j = jobs.get((m, s, r["source_split"], r["record_id"], c))
    row = dict(
        id=uid,
        model=m,
        setting=s,
        record_id=r["record_id"],
        condition=c,
        prompt_match=0,
        eligible=0,
        reused=0,
        reason="no_manifest_job",
    )
    if not j:
        return row, None
    row["old_job_id"] = j["job_id"]
    row["prompt_match"] = int(
        j["prompt_sha256"] == H(prompt) and j["prompt_characters"] == len(prompt)
    )
    if not row["prompt_match"]:
        return dict(row, reason="prompt_changed"), None
    pred = preds.get(j["job_id"])
    if not pred or pred.get("conflict"):
        return dict(row, reason="missing_or_conflicting_prediction"), None
    fields = [
        "job_id",
        "phase",
        "dataset",
        "record_id",
        "model_id",
        "condition",
        "split",
        "prompt_sha256",
        "max_new_tokens",
    ]
    if (
        any(str(pred.get(k)) != str(j[k]) for k in fields)
        or pred.get("prompt_tokens") != len(ids)
        or budget != j["max_new_tokens"]
    ):
        return dict(row, reason="prediction_metadata_mismatch"), None
    row.update(old_file=pred["file"], line=pred["line"], raw_sha256=H(pred["raw_output"]))
    cert = extra.get(j["job_id"], {})
    ok = (
        cert.get("model_sha256") == proof["sha256"]
        and cert.get("prefix_ids_sha256") == H(ids)
        and cert.get("raw_sha256") == row["raw_sha256"]
        and cert.get("do_sample") is False
        and cert.get("num_beams") == 1
        and cert.get("max_new_tokens") == budget
        and cert.get("dtype") == "bfloat16"
        and cert.get("eos_token_id") == tok.eos_token_id
        and cert.get("pad_token_id") == tok.pad_token_id
    )
    md = meta.get(m, {})
    compatible = (
        runner_ok
        and md.get("model_id") == m
        and md.get("model_path")
        and str(Path(md["model_path"]).resolve()) == proof["path"]
    )
    row.update(
        eligible=int(ok),
        reason="verified" if ok else ("metadata_only" if compatible else "unverified_history"),
    )
    origin = "legacy_verified" if ok else "legacy_metadata"
    if mode == "never" or not (ok or (mode == "compatible" and compatible)):
        return row, None
    row["reused"] = 1
    raw = pred["raw_output"]
    seq = tok.encode(raw, add_special_tokens=False, verbose=False)
    if len(seq) > budget:
        return dict(row, reused=0, reason="retokenization_overflow"), None
    return row, (uid, raw, pack(seq), "legacy_stop_unknown", None, origin)


def freeze():
    if (RUN / "run.sqlite").exists():
        db = conn()
        prev = config(db)
        print(
            "[saved settings] reuse",
            prev["reuse"],
            "CUAD cap",
            prev["cuad_context_cap"],
            "contexts",
            prev["contexts"],
        )
        if os.environ.get("REUSE") and os.environ["REUSE"] != prev["reuse"]:
            raise ValueError(
                "This frozen RUN uses a different REUSE. Use the original value or a fresh RUN."
            )
        print(
            "[frozen] using saved cohort, prompts, weights and decoding. Use a new RUN to change the design."
        )
        status(db)
        db.close()
        return
    RUN.mkdir(parents=True, exist_ok=True)
    records, specs, audit, changes = cohort()
    check(
        len(records) == 1417 and sum(r["ablation"] for r in records) == 160, "Design totals differ"
    )
    modelpaths = paths()
    ctx = int(os.environ.get("CTX", "32768"))
    reuse = os.environ.get("REUSE", "verified")
    check(
        reuse in ("verified", "compatible", "never"), "REUSE must be verified, compatible or never"
    )
    check(ctx >= 2048, "CTX is too small")
    data = RUN / "manifests"
    data.mkdir(exist_ok=True)
    table(
        data / "selection_changes.csv",
        changes,
        ["setting", "split", "action", "record_id", "text_sha256"],
    )
    write(data / "input_audit.json", audit)
    write(data / "training_demos_and_schemas.json", specs)
    print("[freeze] hashing six local models. This can take several minutes.")
    proofs = {}
    for m, p in modelpaths.items():
        proofs[m] = model_proof(p)
        print(m, p, proofs[m]["sha256"][:16])
    toks = {m: tokenizer(modelpaths[m]) for m in LLMS}
    contexts = {m: context(tok, modelpaths[m], ctx) for m, tok in toks.items()}
    old = old_data()
    runtime_info = runtime()
    conf = dict(
        cuad_context_cap=int(os.environ.get("CUAD_CTX", "16384")),
        design=GENERIC,
        code=codeid(),
        models=proofs,
        contexts=contexts,
        reuse=reuse,
        runtime=runtime_info,
        legacy_renderer_sha256=fh(ROOT / "scripts/psl_common.py"),
        generated_at=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    )
    t = RUN / "building.sqlite"
    if t.exists():
        t.unlink()
    db = conn(t)
    db.executescript(DDL)
    reuse_rows, roster, gaps = [], [], []
    logical = Counter()
    nll = 0
    aliases = []
    emit = data / "experiment_jobs.jsonl"
    raw = data / "prompts.jsonl.gz"
    import gzip

    with (
        emit.open("w", encoding="utf-8") as mf,
        gzip.open(raw, "wt", encoding="utf-8", compresslevel=2) as pf,
    ):
        for ii, r in enumerate(records, 1):
            s, sp, k = r["setting"], r["partition"], r["k"]
            budget = LIMIT.get(s, 768)
            db.execute(
                "insert into records values(?,?,?,?,?,?,?,?)",
                (k, s, sp, r["record_id"], r["grp"], int(r["ablation"]), 0, pack(r)),
            )
            for w, (lo, hi, results) in enumerate(windows(r, specs, toks, contexts)):
                nll += len(llpairs(sp))
                for m, ts in results.items():
                    if "A5" in ts:
                        gap = len(ts["A5"][1]) - len(ts["P6"][1])
                        gaps.append(dict(model=m, k=k, w=w, token_gap=gap))
                    for c, (prompt, ids) in ts.items():
                        uid = H([k, m, c, w])[:32]
                        if w == 0:
                            logical["ablation" if c in A else sp] += 1
                        db.execute(
                            "insert into jobs values(?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (
                                uid,
                                k,
                                m,
                                c,
                                w,
                                lo,
                                hi,
                                budget,
                                len(ids),
                                H(prompt),
                                H(ids),
                                pack(prompt),
                                pack(ids),
                            ),
                        )
                        job = dict(
                            job_id=uid,
                            unit=k,
                            setting=s,
                            record_id=r["record_id"],
                            group_id=r["grp"],
                            model_id=m,
                            condition=c,
                            partition=sp,
                            source_split=r["source_split"],
                            window=w,
                            start=lo,
                            end=hi,
                            max_new_tokens=budget,
                            prompt_tokens=len(ids),
                            prompt_sha256=H(prompt),
                            prefix_ids_sha256=H(ids),
                            model_sha256=proofs[m]["sha256"],
                            origin="new",
                        )
                        if s in OLD and sp == "evaluation":
                            result, a = compare(
                                m, r, c, prompt, ids, budget, uid, old, proofs[m], reuse, toks[m]
                            )
                            reuse_rows.append(result)
                            if a:
                                db.execute("insert into pred values(?,?,?,?,?,?)", a)
                                job["origin"] = a[-1]
                        if r["ablation"] and c in ALIASES.values():
                            aliases.append(
                                dict(
                                    job_id=uid,
                                    k=k,
                                    m=m,
                                    window=w,
                                    alias="A0" if c == "P3" else "A1",
                                    source=c,
                                    sha256=H(prompt),
                                )
                            )
                        mf.write(dump(job) + "\n")
                        pf.write(dump(dict(job_id=uid, prompt=prompt)) + "\n")
            db.execute("update records set nwin=? where k=?", (w + 1, k))
            roster.append(
                dict(
                    k=k,
                    setting=s,
                    partition=sp,
                    rid=r["record_id"],
                    source_split=r["source_split"],
                    group_id=r["grp"],
                    windows=w + 1,
                    ablation=int(r["ablation"]),
                    text_sha256=H(r["input_text"]),
                    question_sha256=H(r.get("question", "")),
                    record_sha256=H(r),
                )
            )
            if ii % 50 == 0 or ii == len(records):
                db.commit()
                print(
                    f"[materialize] {ii}/{len(records)}  logical={sum(logical.values())}  teacher-forced/model={nll}"
                )
    check(dict(logical) == dict(evaluation=19926, calibration=5580, ablation=2400), str(logical))
    n = db.execute("select count(*) from jobs").fetchone()[0]
    nr = db.execute("select count(*) from pred").fetchone()[0]
    table(data / "reuse_audit.csv", reuse_rows)
    table(data / "sample.csv", roster)
    table(data / "aliases.csv", aliases)
    table(data / "A5_length_gap.csv", gaps)
    costs = []
    for row in db.execute("""select s,split,m,case when c like 'A%' then 'ablation' else 'main' end block,count(*) n,
             sum(ninput) input_tokens, max(ninput) max_input, sum(budget) output_cap from records join jobs using(k) group by s,split,m,block"""):
        costs.append(dict(row))
    table(data / "costs.csv", costs)
    conf.update(
        logical=dict(logical),
        generation_calls=n,
        reused=nr,
        remaining=n - nr,
        ll_model=nll,
        manifest_sha256=fh(emit),
        schemas_sha256=fh(data / "training_demos_and_schemas.json"),
        sample_sha256=fh(data / "sample.csv"),
        ablation_alias_rows=len(aliases),
    )
    db.execute("insert into meta values(?)", (dump(conf),))
    db.commit()
    check(db.execute("pragma integrity_check").fetchone()[0] == "ok", "SQLite integrity error")
    db.close()
    write(data / "protocol.json", conf)
    os.replace(t, RUN / "run.sqlite")
    print(
        "[frozen]",
        dict(logical),
        "physical",
        n,
        "reuse",
        nr,
        "new",
        n - nr,
        "teacher-forced",
        3 * nll,
    )
    print("[legacy]", Counter(x["reason"] for x in reuse_rows))
    print("[contexts]", contexts, "max |A5-P6| tokens", max(abs(i["token_gap"]) for i in gaps))
    print("[out]", RUN)
