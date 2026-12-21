"""Synthetic integration checks. All writes are confined to TemporaryDirectory."""

import os
import shutil
import sys
import tempfile
from pathlib import Path

temporary = tempfile.TemporaryDirectory(prefix="psl-unit-")
realroot = Path(os.environ.get("ROOT", ".")).resolve()
os.environ.update(ROOT=temporary.name, RUN=temporary.name + "/run", BOOT="25", REUSE="never")
for var in ("PROOF", "FINER_GROUPS", "ONLY"):
    os.environ.pop(var, None)
import freeze
import numpy as np
import templates
from inputs import bio
from metrics import evaluate, field_distance, fields, parse, partial
from shared import (
    CROSS,
    ENC,
    LLMS,
    NAMES,
    OLD,
    ROOT,
    RUN,
    SETS,
    V2,
    H,
    N,
    P,
    config,
    conn,
    dump,
    envs,
    jsonl,
    llpairs,
    pack,
    read,
    status,
    unpack,
    write,
)
from stats import corr, roc_ap, wcorr


def unit():
    rng = np.random.default_rng(42)
    r = bio("CrossNER-ai", "test", 3, ["C", "#", "here"], ["B-programlang", "I-programlang", "O"])
    assert r["gold"]["entities"][0]["end"] == 2
    valid = {"entities": [{"start": 0, "end": 2, "type": "programlang"}]}
    spec = {"entity_types": ["programlang"]}
    assert parse(r, [dump(valid)], spec)[0] == valid and evaluate(r, valid)["quality"] == 1
    assert parse(r, ['{"entities":[],"entities":[]}'], spec)[1] == 0
    assert (
        parse(r, ['{"entities":[{"start":false,"end":1,"type":"programlang"}]}'], spec)[0] is None
    )
    assert evaluate(r, None)["quality"] == 0 and fields(r, None, spec) is None
    assert evaluate(dict(r, gold={"entities": []}), {"entities": []})["quality"] == 1
    assert partial([("a b", "a")], [("b", "a")]) == 1
    assert partial([("a", "t"), ("a", "t")], [("a", "t")]) == 2 / 3
    assert field_distance(None, None)["mpnet"] == 0 and field_distance(None, ({},))["mpnet"] == 1
    q = dict(setting="CUAD", gold={"answers": [{"text": "Q"}]}, input_text="Q")
    x, j, _ = parse(q, ['{"answers":["Q"]}', '{"answers":["Q"]}'], {})
    assert j and evaluate(q, x)["quality"] == 1 and len(x["answers"]) == 1
    assert parse(q, ['{"answers":["Q"]}', "bad"], {})[0] is None
    rr = dict(setting="DocRED", gold={"relations": [dict(head="x", type="p", tail="y")]})
    assert evaluate(rr, {"relations": [dict(head="y", type="p", tail="x")]})["quality"] == 0
    for _ in range(10):
        y = rng.integers(0, 2, 18)
        x = rng.integers(0, 5, 18)
        w = rng.integers(0, 4, (3, 18))
        a, b = roc_ap(y, x, w)
        rho = wcorr(x, y, w)
        for t in range(3):
            xx, yy = np.repeat(x, w[t]), np.repeat(y, w[t])
            if not (0 < sum(yy) < len(yy)):
                continue
            z = xx[yy == 1, None] - xx[yy == 0]
            assert abs(a[t] - np.mean((z > 0) + 0.5 * (z == 0))) < 1e-10
            assert abs(b[t] - np.mean([yy[xx >= i].mean() for i in xx[yy == 1]])) < 1e-10
            assert abs(corr(xx, yy) - rho[t]) < 1e-10
    print(
        "[PASS] span, JSON, directed relation, empty sets, weighted bootstrap ranks and tied AUROC/AP"
    )


class TestTok:
    bos_token_id = -1
    eos_token_id = 1
    pad_token_id = 1
    model_max_length = 32768

    def apply_chat_template(self, x, **kw):
        return x[0]["content"]

    def encode(self, x, **kw):
        return [2] * max(1, len(x) // 4)


def window_test():
    r = dict(
        record_id="fixture",
        setting="CUAD",
        input_text="word abc d " * 11000,
        question="question",
        ablation=True,
    )
    d = dict(r, input_text="example", gold={"answers": []})
    specs = {"CUAD": {"spec": {}, "demos": [d] * 3}}
    wins = list(
        templates.windows(r, specs, {m: TestTok() for m in LLMS}, dict.fromkeys(LLMS, 4096))
    )
    assert len(wins) > 1 and wins[0][0] == 0 and wins[-1][1] == len(r["input_text"])
    for a, b in zip(wins, wins[1:]):
        assert a[0] < b[0] < a[1] <= b[1]
    for a, b, w in wins:
        for variants in w.values():
            assert all(len(seq) + 1536 <= 4096 for _, seq in variants.values())
    print("[PASS] label-blind common CUAD windows", len(wins))


def fixture():
    # Build exactly the design dimensions and V2 schema, with reserved synthetic examples.
    (ROOT / "scripts").mkdir()
    src = realroot / "scripts/psl_common.py"
    if src.exists():
        shutil.copy(src, ROOT / "scripts/psl_common.py")
    else:
        (ROOT / "scripts/psl_common.py").write_text("""
DATASET_SPECS={s:{'entity_types':['Task']} for s in ('EBM-NLP','SciER','SciERC')}
def compact_gold(r):return r['gold']
def build_prompt(dataset,record,condition,demos,relation_types): return condition+' '+record['input_text']
""")
    sys.path.insert(0, str(ROOT / "scripts"))
    import psl_common

    dm = {"datasets": {}, "relation_types": {}}
    specs = {}
    jobs = []
    for s in SETS:
        specs[s] = {"entity_types": ["type"], "relation_types": []}
        if s in OLD:
            dm["datasets"][s] = []
            dm["relation_types"][s] = ["Used-for"] if s != "EBM-NLP" else []
        if s == "DocRED":
            specs[s] = {"relation_types": ["P1"]}
            write(ROOT / "datasets_ext/docred/rel_info.json", {"P1": "parent"})
        if s in CROSS:
            path = ROOT / "datasets_ext/crossner/ner_data" / s.split("-")[-1]
            path.mkdir(parents=True)
            external = realroot / "datasets_ext/crossner/ner_data" / s.split("-")[-1]
            for split in ("train", "dev", "test"):
                file = path / (split + ".txt")
                if (external / file.name).exists():
                    shutil.copy(external / file.name, file)
                else:
                    file.write_text(
                        "".join(f"{split}{s}{i}\tB-type\n#\tI-type\nZ\tO\n\n" for i in range(130))
                    )
        for sp, n, split in (
            ("demos", 3, "train"),
            ("evaluation", {"SciER": 16, "EBM-NLP": 191}.get(s, 100), "test"),
            ("calibration", 10 if s == "SciER" else 30, "dev"),
        ):
            arr = []
            if s == "DocRED":
                split = "train_annotated" if sp == "demos" else "dev"
            if s == "CUAD" and sp == "calibration":
                split = "train"
            if s == "FiNER-139" and sp == "calibration":
                split = "validation"
            raw = []
            for i in range(n):
                rid = f"{s}-{sp}-{i}"
                t = rid + " test text here"
                g = {"entities": [], "relations": []}
                r = dict(
                    setting=s,
                    record_id=rid,
                    input_text=t,
                    source_split=split,
                    group_id=rid,
                    gold=g,
                    split=split,
                )
                if s in OLD:
                    tp = psl_common.DATASET_SPECS[s]["entity_types"][0]
                    g["entities"] = [{"text": "text", "type": tp}]
                    if sp == "demos":
                        dm["datasets"][s].append(dict(record_id=rid, input_text=t, output=g))
                if s == "DocRED":
                    g.update(
                        entity_clusters=[
                            dict(id=k, mentions=[dict(sentence_index=0, text=w)])
                            for k, w in (("X", "test"), ("Y", "text"))
                        ],
                        relations=[dict(head="X", tail="Y", type="P1", evidence=[0])],
                    )
                if s == "CUAD":
                    q = "Find Q"
                    r.update(question=q, contract_title=rid)
                    answers = (
                        [dict(text=rid, start_char=0, end_char=len(rid))] if i % 2 == 0 else []
                    )
                    g["answers"] = answers
                    if split == "train":
                        raw.append(
                            dict(
                                title=rid,
                                paragraphs=[
                                    dict(
                                        context=t,
                                        qas=[
                                            dict(
                                                id=rid,
                                                question=q,
                                                answers=[
                                                    dict(text=x["text"], answer_start=0)
                                                    for x in answers
                                                ],
                                            )
                                        ],
                                    )
                                ],
                            )
                        )
                if s == "FiNER-139":
                    r["record_id"] = f"finer:{split}:{i}"
                    raw.append(dict(id=i, tokens=t.split(), ner_tags=["O", "B-type", "O", "O"]))
                arr.append(r)
            if s == "FiNER-139":
                jsonl(ROOT / "datasets_ext/finer139" / (split + ".jsonl"), raw)
            if s == "CUAD" and split == "train":
                p = ROOT / "datasets_ext/cuad/train_separate_questions.json"
                write(p, {"data": raw + (read(p)["data"] if p.is_file() else [])})
            if s in OLD and sp == "demos":
                path = {"SciER": "scier/sentence", "SciERC": "scierc", "EBM-NLP": "ebm_nlp"}[s]
                jsonl(ROOT / "data/normalized" / path / "train.jsonl", arr)
            if s == "EBM-NLP" and sp == "evaluation":
                jsonl(ROOT / "data/normalized/ebm_nlp/test.jsonl", arr)
                arr = arr[:100]
            jsonl(N / s / (sp + ".jsonl"), arr)
            if sp != "demos":
                jobs.extend(
                    dict(
                        setting=s,
                        split=sp,
                        record_id=r["record_id"],
                        model_id=NAMES[m],
                        condition=c,
                        text_sha256=H(r["input_text"]),
                    )
                    for r in arr
                    for m in LLMS
                    for c in P
                )
    write(ROOT / "manifests/demo_manifest.json", dm)
    write(V2 / "manifests/task_schemas.json", specs)
    jsonl(V2 / "manifests/experiment_jobs.jsonl", jobs)
    for m, env in envs().items():
        p = ROOT / "fakes" / m
        os.environ[env] = str(p)
        write(p / "config.json", dict(max_position_embeddings=16384))
        (p / "synthetic.bin").write_bytes(b"synthetic test data only")
    freeze.runtime = lambda: dict(test=True)
    freeze.tokenizer = lambda path: TestTok()
    freeze.freeze()


def mock_answers(db):
    rng = np.random.default_rng(42)

    def stream():
        for rec in db.execute("select * from records"):
            r = unpack(rec["body"])
            s = r["setting"]
            for j in db.execute("select * from jobs where k=?", (rec["k"],)):
                n = int(rng.integers(0, 10))
                x = r["gold"]
                if s == "DocRED":
                    x = {"relations": x["relations"] if n > 3 else []}
                elif s == "CUAD":
                    x = {"answers": [t["text"] for t in x["answers"]] if n > 4 else ["text"]}
                elif s in OLD:
                    x = x if n > 3 else {"entities": [], "relations": []}
                else:
                    x = {
                        "entities": [
                            {a: e[a] for a in ("start", "end", "type")} for e in x["entities"]
                        ]
                        if n > 3
                        else []
                    }
                yield (
                    j["id"],
                    dump(x) if n != 0 else "bad json",
                    pack([1, 2]),
                    "eos",
                    0.0,
                    "synthetic",
                )

    db.executemany("insert into pred values(?,?,?,?,?,?)", stream())
    db.executemany(
        "insert into ll values(?,?,?,?,?,?,?,?)",
        (
            (m, r["k"], w, a, b, 2, -rng.uniform(1, 8), 0.025)
            for r in db.execute("select * from records")
            for w in range(r["nwin"])
            for m in LLMS
            for a, b in llpairs(r["split"])
        ),
    )
    db.commit()
    assert status(db) and config(db)["ll_model"] == 44812


def full():
    fixture()
    db = conn()
    mock_answers(db)
    import main
    import metrics
    import shared

    def synthetic_embed(name, path, vocab, proof, device, bsize):
        rng = np.random.default_rng(42 + ENC.index(name))
        v = rng.normal(size=(len(vocab), 16)).astype(np.float32)
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        return v, dict(test=True)

    metrics.embed = synthetic_embed
    shared.runtime = freeze.runtime
    main.pilot_summary()
    main.analysis()
    main.bundle_results()
    out = RUN / "STATS"
    audit = read(RUN / "LATEST/audit.json")
    assert (
        audit["records"] == 27906
        and audit["unordered_pairs"] == 63765
        and audit["model_units"] == 4251
        and audit["ablation_pairs"] == 5760
    )
    assert (RUN / "LATEST/RQ_summary.zip").is_file()
    with (RUN / "exports/posix_pair_logprobs.csv").open() as f:
        assert sum(1 for _ in f) == 134437
    assert len(list((RUN / "FIGURES").glob("*.pdf"))) == 4
    import pandas as pd

    f = pd.read_csv(out / "RQ4_policies.csv")
    assert (f[f.policy == "rank_budget"].eval("abs(review_rate-budget)") < 0.01).all()
    assert set(f.setting) == set(SETS)
    assert len(pd.read_csv(out / "RQ1_quality.csv")) == 198
    db.close()
    print(
        "[PASS] simulated end-to-end, 11 settings, 27906 responses, 134436 likelihood cells, all STATS and FIGURES"
    )


if __name__ == "__main__":
    unit()
    window_test()
    if "full" in sys.argv:
        full()
