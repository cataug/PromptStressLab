import os
import sys
import time
import gc
import fcntl
import math
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, os.environ["ENG"])

import torch
import engine
import fast_engine as fast

from shared import (
    RUN, LLMS, conn, verify, check,
    dump, fh, SEED
)

M = LLMS[1]
CHUNK = 32
TOL = 0.002
CAP = 6


def run(db):

    cfg = verify(db, [M])
    total, n, done = fast.counts(db, M)
    goal = cfg["ll_model"]

    check(n == total, "Incomplete stored responses")

    if done == goal:
        print("[DONE] Already complete", flush=True)
        return

    jobs, copies = fast.score_jobs(
        db, M, cfg["contexts"][M]
    )

    check(
        done + len(copies)
        + sum(len(t.targets) for t in jobs) == goal,
        "Schedule mismatch"
    )

    print(
        f"[PLAN] cells={done}/{goal}, "
        f"unique={len(jobs)}, copies={len(copies)}",
        flush=True
    )

    check(torch.cuda.is_available(), "CUDA unavailable")

    free, _ = torch.cuda.mem_get_info(0)

    check(
        free >= 32 * 2**30,
        f"Need >=32 GiB free; available={free/2**30:.1f} GiB"
    )

    torch.manual_seed(SEED)

    model, _ = engine.load_model(M, cfg, "full")
    torch.cuda.synchronize()

    streams = [
        torch.cuda.Stream(device=0)
        for _ in range(CAP)
    ]

    def one(task, stream):
        with torch.cuda.device(0), torch.cuda.stream(stream):
            v = engine.lp_kernel(
                model, task.x, task.y, CHUNK
            )

        check(
            math.isfinite(v) and v <= 1e-5,
            "Invalid likelihood"
        )

        return v

    with ThreadPoolExecutor(max_workers=CAP) as pool:

        def wave(batch):

            futures = [
                pool.submit(one, t, streams[i])
                for i, t in enumerate(batch)
            ]

            values, errors = [], []

            for f in futures:
                try:
                    values.append(f.result())
                except Exception as e:
                    errors.append(e)

            if errors:
                non_oom = [
                    e for e in errors
                    if not isinstance(
                        e, torch.cuda.OutOfMemoryError
                    )
                ]

                if non_oom:
                    raise non_oom[0]

                return None

            return values

        def cleanup():
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()

        # Benchmark on original stored responses.
        widths = sorted(jobs, key=lambda t: t.size)

        sample = (
            [
                widths[round(i * (len(widths)-1) / 11)]
                for i in range(12)
            ]
            if len(widths) >= 12 else widths
        )

        start = time.monotonic()

        reference = [
            engine.lp_kernel(model, t.x, t.y, CHUNK)
            for t in sample
        ]

        baseline = time.monotonic() - start
        trials = []

        for k in (2, 4, 6):

            if k > len(sample):
                continue

            cleanup()
            start = time.monotonic()
            values = []

            for i in range(0, len(sample), k):

                result = wave(sample[i:i+k])

                if result is None:
                    values = None
                    break

                values.extend(result)

            elapsed = time.monotonic() - start

            if values is None:
                print(
                    f"[BENCH] streams={k} OOM",
                    flush=True
                )
                continue

            err = max(
                abs(a-b) / len(t.y)
                for a, b, t in zip(
                    reference, values, sample
                )
            )

            print(
                f"[BENCH] streams={k} "
                f"error={err:.8f} "
                f"speedup={baseline/elapsed:.2f}x",
                flush=True
            )

            if err <= TOL:
                trials.append((elapsed, k, err))

        cleanup()

        if jobs and not trials:
            raise RuntimeError(
                "No verified parallel configuration. "
                "No new scores written."
            )

        best = min(trials)[1] if trials else 1

        # Preserve provenance in the existing audit tables.
        db.executescript(fast.AUDIT_DDL)

        with db:

            sid = db.execute(
                """
                insert into fast_sessions
                (m,started_utc,code_hash,settings,checks)
                values(?,datetime('now'),?,?,?)
                """,
                (
                    M,
                    fh(Path(os.environ["ENG"]) / "fast_engine.py"),
                    dump(dict(
                        driver="independent_cuda_streams",
                        driver_sha256=fh(__file__),
                        streams=best,
                        chunk=CHUNK,
                        device_map="full"
                    )),
                    dump(dict(
                        tolerance=TOL,
                        reference_seconds=baseline,
                        trials=trials
                    ))
                )
            ).lastrowid

            if copies:
                db.executemany(
                    "insert into ll values(?,?,?,?,?,?,?,?)",
                    copies
                )

                fast.record(
                    db, sid, "reuse_ll",
                    0, len(copies), 0, 0,
                    0, 0, 0.0, 0.0,
                    [dump(v[1:5]) for v in copies]
                )

        done += len(copies)

        print(
            f"[RUN] streams={best} "
            f"remaining={goal-done}",
            flush=True
        )

        i = tokens = 0
        start = time.monotonic()
        tick = start

        while i < len(jobs):

            k = min(best, len(jobs)-i)
            ts = time.monotonic()

            while True:

                batch = jobs[i:i+k]

                torch.cuda.reset_peak_memory_stats()

                values = wave(batch)

                if values is not None:
                    break

                cleanup()

                if k == 1:
                    raise RuntimeError(
                        "Single pair OOM; "
                        "completed scores preserved."
                    )

                k = max(1, k//2)

                print(
                    f"[OOM] retry streams={k}",
                    flush=True
                )

            elapsed = time.monotonic() - ts

            rows = [
                (
                    M, t.k, t.w, t.src, b,
                    len(t.y), v,
                    elapsed/k if j == 0 else 0.0
                )
                for t, v in zip(batch, values)
                for j, b in enumerate(t.targets)
            ]

            nt = sum(len(t.y) for t in batch)

            peak = (
                torch.cuda.max_memory_allocated() / 2**30
            )

            with db:

                db.executemany(
                    "insert into ll values(?,?,?,?,?,?,?,?)",
                    rows
                )

                fast.record(
                    db, sid, "ll",
                    k, len(rows), k,
                    max(len(t.x) for t in batch),
                    nt, CHUNK, elapsed, peak,
                    [dump(v[1:5]) for v in rows]
                )

            i += k
            done += len(rows)
            tokens += nt

            now = time.monotonic()

            if (
                i <= best
                or i == len(jobs)
                or now-tick >= 10
            ):

                dt = max(now-start, 1e-6)
                eta = (len(jobs)-i)*dt/i/3600

                print(
                    f"[LL] {done}/{goal} "
                    f"streams={k} "
                    f"{tokens/dt:.1f} tok/s "
                    f"peak={peak:.1f} GiB "
                    f"ETA={eta:.2f}h",
                    flush=True
                )

                tick = now

        check(
            fast.counts(db, M)[2] == goal,
            "Incomplete likelihood"
        )

        print(f"[DONE] {M} {goal}/{goal}", flush=True)


if __name__ == "__main__":

    with (RUN / (M + ".lock")).open("a") as lock:

        fcntl.flock(
            lock,
            fcntl.LOCK_EX | fcntl.LOCK_NB
        )

        db = conn()

        try:
            run(db)
        finally:
            db.close()
