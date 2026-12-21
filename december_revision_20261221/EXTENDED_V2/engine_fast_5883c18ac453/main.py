"""Entry point. See README.md for commands and estimands."""

import argparse
import csv
import fcntl
import os
import sys
from pathlib import Path

from shared import (
    ENC,
    HERE,
    ROOT,
    RUN,
    H,
    check,
    conn,
    dump,
    fh,
    jsonl,
    paths,
    read,
    runtime,
    status,
    table,
    unpack,
    verify,
    write,
)


def check_packages():
    import accelerate
    import matplotlib
    import numpy
    import pandas
    import scipy
    import torch

    print(
        "[runtime]",
        sys.executable,
        runtime(),
        "accelerate",
        accelerate.__version__,
        "cuda",
        torch.cuda.is_available(),
    )
    print(
        "[analysis]",
        scipy.__version__,
        pandas.__version__,
        numpy.__version__,
        matplotlib.__version__,
    )


def exports(db):
    dest = RUN / "exports"
    dest.mkdir(exist_ok=True)

    def predictions():
        for r in db.execute("""select j.id,k,s,split,rid,m,c,w,sha,tsha,ninput,budget,raw,p.ids,stop,seconds,origin
                          from jobs j join records using(k) join pred p using(id) order by j.rowid"""):
            d = dict(r)
            d["output_ids"] = unpack(d.pop("ids"))
            yield d

    jsonl(dest / "predictions.jsonl", predictions())
    q = db.execute("""select a.m model,r.s setting,r.split,r.rid record_id,a.k,a.w,a.src source_condition,
        a.tgt target_condition,a.n response_tokens,a.total sum_logprob,a.total/nullif(a.n,0) mean_logprob,
        abs(a.total-b.total)/nullif(a.n,0) abs_shift,a.seconds
        from ll a join ll b on a.m=b.m and a.k=b.k and a.w=b.w and b.src=a.tgt and b.tgt=a.tgt
        join records r on a.k=r.k order by a.m,a.k,a.w,a.src,a.tgt""")
    p = dest / "posix_pair_logprobs.csv"
    with p.with_suffix(".tmp").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow([c[0] for c in q.description])
        w.writerows(q)
    os.replace(p.with_suffix(".tmp"), p)
    print("[export]", dest)


def analysis():
    import torch
    from metrics import embed, measure, pair_data
    from stats import B, analyze

    check(B >= 10, "BOOT must be >=10 (default 2000)")
    db = conn()
    check(
        status(db),
        "Analysis requires all generations and all scheduled likelihood scores. Resume using run.",
    )
    conf = verify(db, ENC)
    man = RUN / "manifests"
    check(
        fh(man / "training_demos_and_schemas.json") == conf["schemas_sha256"],
        "Frozen schema changed",
    )
    specs = read(man / "training_demos_and_schemas.json")
    print("[evaluate] strict parsing, exact and partial F1")
    rows, outputs, vocab = measure(db, specs)
    check(len(rows) == 27906, "Incomplete model responses")
    print("[evaluation] unique field strings", len(vocab))
    emb, logs = {}, {}
    device = os.environ.get("EMBED_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
    for e in ENC:
        ref = conf["models"][e]
        emb[e], logs[e] = embed(
            e, Path(ref["path"]), vocab, ref, device, int(os.environ.get("FAST_EMBED_BATCH", "128"))
        )
    from datetime import datetime

    stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    work = RUN / "reports" / stamp
    out = work / "STATS"
    out.mkdir(parents=True)
    sessions = []
    if db.execute(
        "select 1 from sqlite_master where type='table' and name='fast_sessions'"
    ).fetchone():
        sessions = [dict(r) for r in db.execute("select * from fast_sessions order by sid")]
        for name in ("fast_sessions", "fast_batches", "fast_items"):
            with (out / (name + ".csv")).open("w", encoding="utf-8", newline="") as stream:
                cursor = db.execute("select * from " + name + " order by rowid")
                w = csv.writer(stream)
                w.writerow([c[0] for c in cursor.description])
                w.writerows(cursor)
    print("[metrics] adjacent, all unordered, PSS and ablation contrasts")
    parts = pair_data(db, outputs, specs, vocab, emb)
    print("[bootstrap] draws", B)
    analyze(db, out, rows, *parts, specs)
    exports(db)
    from figures import plots

    plots(out, work / "FIGURES")
    write(
        work / "audit.json",
        dict(
            boot=B,
            fast_sessions=sessions,
            physical_generations=db.execute("select count(*) from pred").fetchone()[0],
            likelihood_cells=db.execute("select count(*) from ll").fetchone()[0],
            timing="latency for fully serial fresh requests only. amortized_seconds allocates batch time evenly.",
            hash=conf["manifest_sha256"],
            embeddings=logs,
            models=conf["runtime"],
            analysis_version=H([fh(HERE / x) for x in ("metrics.py", "stats.py", "figures.py")]),
            records=len(rows),
            unordered_pairs=len(parts[0]),
            model_units=len(parts[1]),
            ablation_pairs=len(parts[3]),
            valid=sum(r["valid"] for r in rows),
            missing_ll=db.execute("select count(*) from ll where n=0").fetchone()[0],
        ),
    )
    db.close()
    # Link only complete reports. Never replace a real directory.
    for name in ("STATS", "FIGURES", "LATEST"):
        lnk = RUN / name
        check(
            not lnk.exists() or lnk.is_symlink(),
            f"Unexpected directory {lnk}. Report already saved at {work}.",
        )
        tmp = RUN / ("." + name + ".new")
        if tmp.is_symlink():
            tmp.unlink()
        dest = work / name if name != "LATEST" else work
        tmp.symlink_to(dest.relative_to(RUN), target_is_directory=True)
        os.replace(tmp, lnk)
    print("[DONE]", work)
    print("[stats]", RUN / "STATS", "[figures]", RUN / "FIGURES")


def pilot_summary():
    import torch
    from metrics import embed, parse

    db = conn()
    cfg = verify(db, ENC)
    specs = read(RUN / "manifests/training_demos_and_schemas.json")
    rows = []
    for q in db.execute("""select r.s,r.k,r.body,j.m,j.c,j.ninput,p.* from records r join jobs j using(k)
                   join pred p using(id) where split='calibration' and w=0 and c in ('P5','P6')
                   and r.k=(select min(x.k) from records x where x.s=r.s and x.split='calibration') order by s,m,c"""):
        x, j, error = parse(unpack(q["body"]), [q["raw"]], specs[q["s"]]["spec"])
        rows.append(
            dict(
                setting=q["s"],
                unit=q["k"],
                model=q["m"],
                condition=q["c"],
                prompt_tokens=q["ninput"],
                output_tokens=len(unpack(q["ids"])),
                seconds=q["seconds"],
                stop=q["stop"],
                json_valid=j,
                schema_valid=int(x is not None),
                error=error,
            )
        )
    table(RUN / "pilot.csv", rows)
    print(
        "[pilot] schema valid",
        sum(q["schema_valid"] for q in rows),
        "/",
        len(rows),
        "first windows only",
    )
    for e in ENC:
        ref = cfg["models"][e]
        vec, _ = embed(
            e,
            Path(ref["path"]),
            ["entity", "directed relation"],
            ref,
            os.environ.get("EMBED_DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu"),
            2,
        )
        print("[pilot] encoder", e, "shape", vec.shape)
    db.close()


def bundle_results():
    import zipfile

    run = RUN / "LATEST"
    check((run / "audit.json").is_file(), "No completed report to package")
    target = run / "RQ_summary.zip"
    files = (
        list((run / "STATS").glob("RQ*.csv"))
        + list((run / "FIGURES").glob("*.pdf"))
        + [run / "audit.json", run / "STATS/likelihood_and_PSS.csv"]
    )
    with zipfile.ZipFile(target.with_suffix(".tmp"), "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in sorted(files):
            if p.name == "RQ3_fusion_predictions.csv":
                continue
            z.write(p, p.relative_to(run).as_posix())
    os.replace(target.with_suffix(".tmp"), target)
    print("[local summary]", target.resolve())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "stage",
        choices="check freeze pilot run generate likelihood analyze figures status export summary all".split(),
    )
    stage = parser.parse_args().stage
    print("[stage]", stage, "[root]", ROOT, "[run]", RUN)
    if stage in ("all", "analyze"):
        for key in ("CPU_WORKERS", "FAST_EMBED_BATCH"):
            check(int(os.environ.get(key, "1")) > 0, key + " must be positive")
    if stage == "check":
        check_packages()
        for k, v in paths().items():
            print("[model]", k, v)
        from inputs import cohort

        records, _, audit, changes = cohort()
        print("[cohort]", len(records), "changes", len(changes))
        print("[audit]", dump(audit)[:2500])
        return
    if stage in ("freeze", "pilot", "all", "run", "generate"):
        import freeze

        RUN.mkdir(parents=True, exist_ok=True)
        with (RUN / "freeze.lock").open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            if not (RUN / "run.sqlite").exists():
                check(
                    stage in ("freeze", "pilot"),
                    f"Missing {RUN}/run.sqlite. Check RUN. For a new experiment use freeze or pilot explicitly.",
                )
                check_packages()
            freeze.freeze()
        if stage == "freeze":
            return
    check((RUN / "run.sqlite").is_file(), f"Missing frozen job database in {RUN}")
    if stage in ("status", "export"):
        db = conn()
        full = status(db)
        if (
            stage == "status"
            and db.execute(
                "select 1 from sqlite_master where type='table' and name='fast_batches'"
            ).fetchone()
        ):
            for r in db.execute("""select m,phase,count(*) as batches,sum(rows_written) as written,
                     avg(batch_size) as mean_bs,max(batch_size) as max_bs,
                     sum(output_tokens)/nullif(sum(seconds),0) as rate,max(peak_alloc_gib) peak
                     from fast_batches join fast_sessions using(sid) where phase in ('gen','ll')
                     group by m,phase order by m,phase"""):
                print(
                    f"[{r['phase']}] {r['m']} batches={r['batches']} saved={r['written']} "
                    f"mean_bs={r['mean_bs']:.1f} max_bs={r['max_bs']} "
                    f"{(r['rate'] or 0):.1f} tok/s peak={r['peak']:.1f}GiB"
                )
        if stage == "export":
            check(full, "Complete the run before final export.")
            exports(db)
        db.close()
    if stage in ("pilot", "generate", "run", "likelihood", "all"):
        if stage == "pilot":
            from engine import run_models
        else:
            from fast_engine import run_models

        if stage == "all":
            check(
                os.environ.get("ONLY", "all").lower() == "all",
                "Use run for one model, then analyze",
            )
        run_models("run" if stage == "all" else stage)
    if stage == "pilot":
        pilot_summary()
    if stage in ("analyze", "all"):
        with (RUN / "analysis.lock").open("a") as f:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            analysis()
    if stage in ("analyze", "all", "summary"):
        bundle_results()
    if stage == "figures":
        from figures import plots

        plots(RUN / "STATS", RUN / "FIGURES")


if __name__ == "__main__":
    main()
