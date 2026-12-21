"""Frozen design and local storage. All code runs offline."""

from __future__ import annotations

import csv
import hashlib
import itertools
import json
import os
import platform
import sqlite3
import zlib
from pathlib import Path

ROOT = Path(os.environ.get("ROOT", "/home/tahiti/PromptStressLab")).expanduser().resolve()
V2 = ROOT / "EXTENDED_V2"
N = V2 / "normalized"
RUN = Path(os.environ.get("RUN") or V2 / "RQ_RUN_1").resolve()
HERE = Path(__file__).parent.resolve()
SEED = 42
OLD = ("SciERC", "EBM-NLP", "SciER")
CROSS = tuple("CrossNER-" + d for d in ("ai", "literature", "music", "politics", "science"))
NEW = CROSS + ("FiNER-139", "CUAD", "DocRED")
SETS = OLD + NEW
LLMS = ("qwen3_8b", "gemma_3_12b_it", "mistral_7b_instruct_v03")
NAMES = dict(zip(LLMS, ("Qwen3-8B", "Gemma-3-12B-IT", "Mistral-7B-Instruct-v0.3")))
ENC = ("mpnet", "specter", "clip")
P = tuple("P" + str(i) for i in range(1, 7))
A = tuple("A" + str(i) for i in range(2, 7))
ADJ = tuple(zip(P, P[1:]))
ALLPAIRS = tuple(itertools.combinations(P, 2))
LIMIT = {"SciER": 2048, "DocRED": 1536, "CUAD": 1536}
ALIASES = {"A0": "P3", "A1": "P4"}
GENERIC = {
    "version": "psl-rq1.2",
    "seed": SEED,
    "ablation_n": 20,
    "primary_event": "delta <= -0.10",
    "budgets": [0.1, 0.2, 0.3],
    "empty_empty": 1,
    "invalid_utility": 0,
    "max_new_tokens_default": 768,
    "max_new_tokens": LIMIT,
    "posix": "eval36_cal16",
    "aliases": ALIASES,
    "thresholds": [0.05, 0.10, 0.20],
    "greedy": True,
    "thinking": False,
    "score_unit": "content_token_no_terminal_eos",
}


def family(s):
    return "CrossNER" if s in CROSS else s


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def dump(x):
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def H(x):
    if not isinstance(x, (bytes, str)):
        x = dump(x)
    return hashlib.sha256(x if isinstance(x, bytes) else x.encode()).hexdigest()


def fh(p):
    h = hashlib.sha256()
    with Path(p).open("rb") as f:
        for b in iter(lambda: f.read(8 << 20), b""):
            h.update(b)
    return h.hexdigest()


def txt(x):
    return " ".join(x.split())


def fprint(x):
    return H(txt(x).casefold())


def read(p):
    return json.loads(Path(p).read_text(encoding="utf-8"))


def lines(p):
    with p.open(encoding="utf-8") as f:
        for i, line in enumerate(f, 1):
            if line.strip():
                try:
                    yield json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"{p}:{i} {e}") from e


def write(p, x):
    p = Path(p)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name + ".tmp")
    t.write_text(
        json.dumps(x, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(t, p)


def jsonl(p, rows):
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name + ".tmp")
    with t.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(dump(r) + "\n")
    os.replace(t, p)


def table(p, rows, cols=None):
    rows = list(rows)
    p.parent.mkdir(parents=True, exist_ok=True)
    t = p.with_name(p.name + ".tmp")
    with t.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(
            f, fieldnames=cols or list(dict.fromkeys(k for r in rows for k in r)) or ["empty"]
        )
        w.writeheader()
        w.writerows(rows)
    os.replace(t, p)


def pack(x):
    return zlib.compress(dump(x).encode(), 2)


def unpack(b):
    return json.loads(zlib.decompress(b))


def key(s, split, rid):
    return H([s, split, str(rid)])[:24]


def seed(*x):
    return int(H([SEED, *x])[:12], 16)


def llpairs(split):
    return (
        tuple(itertools.product(P, P))
        if split == "evaluation"
        else tuple((p, p) for p in P) + ADJ + tuple((b, a) for a, b in ADJ)
    )


def envs():
    return dict(zip(LLMS + ENC, ("QWEN", "GEMMA", "MISTRAL", "MPNET", "SPECTER", "CLIP")))


def paths():
    default = [
        ROOT / "models/Qwen3-8B",
        ROOT / "models/Gemma-3-12B-it",
        ROOT / "models/Mistral-7B-Instruct-v0.3",
        ROOT / "models/all-mpnet-base-v2",
        ROOT / "models/allenai-specter",
        ROOT.parent / "Forensics/models/clip_vit_base_patch32",
    ]
    alt = [
        ROOT.parent / "RIFT/models/Qwen3-8B",
        ROOT.parent / "RIFT/models/Gemma-3-12B-it",
        ROOT.parent / "TimeBound/models/mistralai__Mistral-7B-Instruct-v0.3",
        *default[3:5],
        ROOT / "models/clip_vit_base_patch32",
    ]
    cfg = ROOT / "config/experiment.json"
    cfg = {m["model_id"]: m.get("path") for m in read(cfg)["models"]} if cfg.is_file() else {}
    out = {}
    for (m, k), a, b in zip(envs().items(), default, alt):
        candidates = [os.environ[k]] if os.environ.get(k) else [cfg.get(m), a, b]
        candidates = [Path(x).expanduser().resolve() for x in candidates if x]
        out[m] = next((p for p in candidates if (p / "config.json").is_file()), candidates[0])
        check(
            (out[m] / "config.json").is_file(),
            f"Missing {m} in {candidates}. Set {k}=/path/to/model",
        )
    return out


def runtime():
    import torch
    import transformers

    return dict(
        torch=str(torch.__version__),
        transformers=str(transformers.__version__),
        python=platform.python_version(),
    )


def model_proof(p, prior=None):
    p = Path(p)
    files = {}
    for f in sorted(p.iterdir()):
        if not (
            f.is_file()
            and f.suffix
            in {".json", ".jinja", ".safetensors", ".model", ".bin", ".txt", ".tiktoken"}
        ):
            continue
        st = f.stat()
        stat = [st.st_size, st.st_mtime_ns, st.st_ino]
        old = (prior or {}).get("files", {}).get(f.name, {})
        digest = (
            old["sha256"] if old.get("stat") == stat and os.environ.get("REHASH") != "1" else fh(f)
        )
        files[f.name] = {"stat": stat, "sha256": digest}
    check(any(n.endswith((".safetensors", ".bin")) for n in files), f"No local weights in {p}")
    return {"path": str(p), "files": files, "sha256": H({k: v["sha256"] for k, v in files.items()})}


def conn(file=None):
    db = sqlite3.connect(file or RUN / "run.sqlite", timeout=120)
    db.row_factory = sqlite3.Row
    db.execute("pragma busy_timeout=120000")
    db.execute("pragma foreign_keys=on")
    db.execute("pragma synchronous=FULL")
    return db


DDL = """
create table records(k text primary key, s text, split text, rid text, grp text, abl integer, nwin integer, body blob);
create table jobs(id text primary key, k text references records, m text, c text, w integer,
    lo integer, hi integer, budget integer, ninput integer, sha text, tsha text, prompt blob, ids blob,
    unique(k,m,c,w));
create table pred(id text primary key references jobs, raw text, ids blob, stop text, seconds real, origin text);
create table ll(m text, k text references records, w integer, src text, tgt text, n integer, total real, seconds real,
    primary key(m,k,w,src,tgt));
create table meta(config text);
create index job_model on jobs(m,k,w,c);
"""


def config(db):
    return json.loads(db.execute("select config from meta").fetchone()[0])


def codeid():
    return H(
        [
            (n, fh(HERE / n))
            for n in ("shared.py", "inputs.py", "templates.py", "freeze.py", "engine.py")
        ]
    )


def verify(db, models):
    cfg = config(db)
    check(
        cfg["code"] == codeid(),
        "Generation code changed. Keep the original engine or choose a separate RUN.",
    )
    check(
        cfg["runtime"] == runtime(),
        "Generation environment changed. Restore saved versions or choose another RUN.",
    )
    for m in models:
        ref = cfg["models"][m]
        check(model_proof(ref["path"], ref)["sha256"] == ref["sha256"], f"{m} changed since freeze")
    return cfg


def status(db):
    cfg = config(db)
    complete = True
    for m in LLMS:
        cnt = db.execute(
            "select count(*),count(p.id),sum(case when p.origin like 'legacy%' then 1 else 0 end) from jobs j left join pred p using(id) where j.m=?",
            (m,),
        ).fetchone()
        n = db.execute("select count(*) from ll where m=?", (m,)).fetchone()[0]
        print(
            f"{NAMES[m]:26} answers {cnt[1]}/{cnt[0]}  reused {cnt[2]}  likelihood {n}/{cfg['ll_model']}"
        )
        complete &= cnt[0] == cnt[1] and n == cfg["ll_model"]
    return complete
