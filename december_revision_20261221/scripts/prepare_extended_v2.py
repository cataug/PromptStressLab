#!/usr/bin/env python3

from pathlib import Path
from collections import Counter, defaultdict
import argparse
import hashlib
import json
import random
import re
import csv

parser = argparse.ArgumentParser()
parser.add_argument("--root", required=True)
parser.add_argument("--cap", type=int, default=100)
parser.add_argument("--calibration", type=int, default=30)
parser.add_argument("--seed", type=int, default=42)
args = parser.parse_args()

if min(args.cap, args.calibration) < 1:
    raise ValueError("Selection sizes must be positive")

ROOT = Path(args.root).resolve()
OUT = ROOT / "EXTENDED_V2"
NORM = OUT / "normalized"
MAN = OUT / "manifests"

for p in (NORM, MAN):
    p.mkdir(parents=True, exist_ok=True)

def digest(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()

def write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8"
    )

def write_jsonl(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

def read_json(path):
    with path.open(encoding="utf-8") as f:
        return json.load(f)

def read_jsonl(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)

def source(path):
    return str(path.relative_to(ROOT))

def stable_order(rows, namespace):
    return sorted(
        rows,
        key=lambda r: digest(
            f"{args.seed}|{namespace}|{r['record_id']}"
        )
    )

def join_tokens(tokens):
    text = " ".join(tokens)
    offsets = []
    pos = 0
    for token in tokens:
        offsets.append((pos, pos + len(token)))
        pos += len(token) + 1
    return text, offsets

def make_record(setting, rid, group, text, gold, schema,
                src, split, unit):
    return {
        "setting": setting,
        "record_id": str(rid),
        "group_id": str(group),
        "input_text": text,
        "text_sha256": digest(text),
        "gold": gold,
        "task_schema": schema,
        "source_file": source(src),
        "source_split": split,
        "input_unit": unit,
    }

def check_record(r):
    text = r["input_text"]
    if not isinstance(text, str) or not text.strip():
        raise ValueError(f"Empty text: {r['record_id']}")

    for e in r["gold"].get("entities", []):
        a, b = e.get("start_char"), e.get("end_char")
        if a is None or b is None:
            continue
        if not (0 <= a < b <= len(text)):
            raise ValueError(
                f"Invalid span {r['record_id']} {a}:{b}"
            )
        if "text" in e and text[a:b] != e["text"]:
            raise ValueError(
                f"Span mismatch {r['record_id']} {a}:{b}"
            )

def bio_entities(tokens, tags):
    if len(tokens) != len(tags):
        raise ValueError("Token/tag length mismatch")

    text, offsets = join_tokens(tokens)
    entities = []
    active = None
    repairs = 0

    def close(end):
        nonlocal active
        if active is None:
            return
        start, label = active
        a, b = offsets[start][0], offsets[end - 1][1]
        entities.append({
            "id": f"E{len(entities):04d}",
            "type": label,
            "text": text[a:b],
            "start_char": a,
            "end_char": b,
            "start_token": start,
            "end_token_exclusive": end,
        })
        active = None

    for i, tag in enumerate(tags):
        if not isinstance(tag, str):
            raise ValueError(f"Expected string BIO tag, got {tag!r}")
        if tag == "O":
            close(i)
            continue
        if not tag.startswith(("B-", "I-")):
            raise ValueError(f"Unknown BIO tag: {tag}")

        prefix, label = tag.split("-", 1)
        if prefix == "B":
            close(i)
            active = (i, label)
        elif active is None or active[1] != label:
            close(i)
            active = (i, label)
            repairs += 1

    close(len(tokens))
    return text, entities, repairs

def read_conll(path):
    tokens, tags = [], []
    with path.open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                if tokens:
                    yield tokens, tags
                    tokens, tags = [], []
                continue
            if line.startswith(("-DOCSTART-", "#")):
                if tokens:
                    yield tokens, tags
                    tokens, tags = [], []
                continue
            cols = line.split()
            if len(cols) < 2:
                raise ValueError(f"Malformed line in {path}: {line}")
            tokens.append(cols[0])
            tags.append(cols[-1])
    if tokens:
        yield tokens, tags

def bio_record(setting, rid, group, tokens, tags, path, split):
    text, ents, repairs = bio_entities(tokens, tags)
    r = make_record(
        setting, rid, group, text,
        {"entities": ents, "relations": []},
        {"task": "typed_span_extraction",
         "entity_types": sorted({e["type"] for e in ents}),
         "relation_types": []},
        path, split, "sentence_or_source_record"
    )
    r["bio_repairs"] = repairs
    return r

# ============================================================
# LEGACY DATA
# ============================================================

def legacy_rows(setting, path, split):
    for obj in read_jsonl(path):
        rid = str(obj["record_id"])
        r = make_record(
            setting, rid, obj.get("document_id", rid),
            obj["input_text"], obj["gold"], obj["task_schema"],
            path, split, obj.get("input_unit", "document")
        )
        yield r

# ============================================================
# CROSSNER
# ============================================================

def crossner_rows(domain, split):
    path = ROOT / "datasets_ext/crossner/ner_data" / domain / f"{split}.txt"
    setting = f"CrossNER-{domain}"

    for i, (tokens, tags) in enumerate(read_conll(path)):
        rid = f"{domain}:{split}:{i:07d}"
        yield bio_record(
            setting, rid, rid, tokens, tags, path, split
        )

# ============================================================
# FINER
# ============================================================

def finer_rows(split):
    path = ROOT / "datasets_ext/finer139" / f"{split}.jsonl"
    for obj in read_jsonl(path):
        rid = f"finer:{split}:{obj['id']}"
        yield bio_record(
            "FiNER-139", rid, rid,
            obj["tokens"], obj["ner_tags"], path, split
        )

# ============================================================
# CUAD
# ============================================================

def cuad_rows(split):
    filename = {
        "train": "train_separate_questions.json",
        "test": "test.json",
    }[split]
    path = ROOT / "datasets_ext/cuad" / filename

    for di, doc in enumerate(read_json(path)["data"]):
        title = doc["title"]
        group = "cuad:" + digest(title)[:20]

        for pi, para in enumerate(doc["paragraphs"]):
            context = para["context"]

            for qi, qa in enumerate(para["qas"]):
                rid = f"cuad:{split}:{di}:{pi}:{qi}"
                answers = []

                for ans in qa.get("answers", []):
                    a = int(ans["answer_start"])
                    b = a + len(ans["text"])

                    if context[a:b] != ans["text"]:
                        raise ValueError(
                            f"CUAD answer offset mismatch: {qa['id']}"
                        )

                    answers.append({
                        "text": ans["text"],
                        "start_char": a,
                        "end_char": b,
                    })

                r = make_record(
                    "CUAD", rid, group, context,
                    {"answers": answers},
                    {"task": "question_conditioned_span_extraction"},
                    path, split, "contract_question"
                )
                r["question"] = qa["question"]
                r["source_question_id"] = qa["id"]
                r["is_impossible"] = bool(qa.get("is_impossible", False))
                r["contract_title"] = title
                yield r

# ============================================================
# DOCRED
# ============================================================

def docred_rows(split, rel_info):
    path = ROOT / "datasets_ext/docred" / f"{split}.json"

    for i, doc in enumerate(read_json(path)):
        if "labels" not in doc:
            raise ValueError(f"Unlabelled DocRED document: {i}")

        sents = doc["sents"]
        text_parts = []
        sent_offsets = []
        position = 0

        for sent in sents:
            st, offs = join_tokens(sent)
            sent_offsets.append([
                (a + position, b + position) for a, b in offs
            ])
            text_parts.append(st)
            position += len(st) + 1

        text = "\n".join(text_parts)
        clusters = []

        for ci, mentions in enumerate(doc["vertexSet"]):
            converted = []

            for m in mentions:
                si = int(m["sent_id"])
                a, b = map(int, m["pos"])

                if not (0 <= si < len(sent_offsets)):
                    raise ValueError(f"DocRED sentence index: {i}")
                if not (0 <= a < b <= len(sent_offsets[si])):
                    raise ValueError(f"DocRED mention index: {i}")

                ca = sent_offsets[si][a][0]
                cb = sent_offsets[si][b - 1][1]
                converted.append({
                    "text": text[ca:cb],
                    "type": m["type"],
                    "start_char": ca,
                    "end_char": cb,
                    "sentence_index": si,
                })

            clusters.append({
                "id": f"E{ci:04d}",
                "mentions": converted,
            })

        relations = []

        for rel in doc["labels"]:
            h, t, label = int(rel["h"]), int(rel["t"]), rel["r"]

            if not (0 <= h < len(clusters) and 0 <= t < len(clusters)):
                raise ValueError(f"DocRED relation endpoint: {i}")
            if label not in rel_info:
                raise ValueError(f"Unknown DocRED relation: {label}")

            relations.append({
                "head": f"E{h:04d}",
                "tail": f"E{t:04d}",
                "type": label,
                "evidence": rel.get("evidence", []),
            })

        rid = f"docred:{split}:{i:05d}"
        r = make_record(
            "DocRED", rid, "docred:" + digest(doc["title"])[:20],
            text,
            {"entity_clusters": clusters, "relations": relations},
            {"task": "document_relation_extraction",
             "relation_types": sorted(rel_info)},
            path, split, "document"
        )
        r["title"] = doc["title"]
        yield r

# ============================================================
# SAMPLING
# ============================================================

def annotation_count(r):
    g = r["gold"]
    for key in ("entities", "answers", "entity_clusters"):
        if key in g:
            return len(g[key])
    return 0

def stratified_select(rows, n, namespace):
    """Deterministic length strata, with annotation count as tie-breaker."""
    rows = list(rows)
    if len(rows) <= n:
        return stable_order(rows, namespace)

    ordered = sorted(
        rows,
        key=lambda r: (
            len(r["input_text"]),
            annotation_count(r),
            digest(r["record_id"])
        )
    )

    bins = [
        ordered[i * len(ordered) // 4:(i + 1) * len(ordered) // 4]
        for i in range(4)
    ]

    chosen = []
    for i, part in enumerate(bins):
        k = n // 4 + int(i < n % 4)
        chosen.extend(stable_order(part, f"{namespace}:{i}")[:k])

    used = {r["record_id"] for r in chosen}
    if len(chosen) < n:
        remaining = [r for r in ordered if r["record_id"] not in used]
        chosen.extend(
            stable_order(remaining, namespace + ":fill")[:n-len(chosen)]
        )
    return stable_order(chosen, namespace + ":final")

def group_partition(rows, fraction, namespace):
    groups = sorted(
        {r["group_id"] for r in rows},
        key=lambda g: digest(f"{args.seed}|{namespace}|{g}")
    )
    cut = max(1, min(len(groups) - 1, round(len(groups) * fraction)))
    first = set(groups[:cut])
    return (
        [r for r in rows if r["group_id"] in first],
        [r for r in rows if r["group_id"] not in first]
    )

def unique_ids(rows, name):
    ids = [r["record_id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError(f"Duplicate record IDs in {name}")

summary = []
all_eval = []
all_cal = []
all_demos = []
schemas = {}

def register(setting, train, calibration, evaluation, provenance):
    train = list(train)
    calibration = list(calibration)
    evaluation = list(evaluation)

    for name, rows in (
        ("train", train),
        ("calibration", calibration),
        ("evaluation", evaluation)
    ):
        unique_ids(rows, f"{setting}/{name}")
        for r in rows:
            check_record(r)

    eval_groups = {r["group_id"] for r in evaluation}
    cal_groups = {r["group_id"] for r in calibration}
    train_groups = {r["group_id"] for r in train}

    if eval_groups & cal_groups:
        raise ValueError(f"Calibration/evaluation leakage: {setting}")
    if train_groups & eval_groups:
        raise ValueError(f"Train/evaluation leakage: {setting}")
    if train_groups & cal_groups:
        raise ValueError(f"Train/calibration leakage: {setting}")

    eval_cap = len(evaluation) if setting in {
        "SciERC", "EBM-NLP", "SciER"
    } else args.cap

    selected_eval = stratified_select(
        evaluation, eval_cap, setting + ":evaluation"
    )
    selected_cal = stratified_select(
        calibration, args.calibration, setting + ":calibration"
    )

    if setting == "SciER":
        demo_path = ROOT / "data/normalized/scier/sentence/train.jsonl"
        demo_source = list(legacy_rows("SciER", demo_path, "train"))
        print(
            f"[DEMO SOURCE] SciER: {len(demo_source)} training sentences",
            flush=True
        )
    else:
        demo_source = train

    demo_pool = [
        r for r in demo_source
        if annotation_count(r) > 0
        and len(r["input_text"]) <= 5000
    ]
    demos = sorted(
        stable_order(demo_pool, setting + ":demo"),
        key=lambda r: len(r["input_text"])
    )[:3]

    if len(demos) < 3:
        raise ValueError(f"Insufficient training demonstrations: {setting}")

    folder = NORM / setting
    write_jsonl(folder / "evaluation.jsonl", selected_eval)
    write_jsonl(folder / "calibration.jsonl", selected_cal)
    write_jsonl(folder / "demos.jsonl", demos)

    for split_name, rows in (
        ("evaluation", selected_eval),
        ("calibration", selected_cal),
        ("demos", demos)
    ):
        for r in rows:
            r["benchmark_split"] = split_name

    all_eval.extend(selected_eval)
    all_cal.extend(selected_cal)
    all_demos.extend(demos)

    # For new BIO datasets, derive label vocabulary from training only.
    if train and train[0]["task_schema"].get("task") == "typed_span_extraction":
        labels = sorted({
            e["type"]
            for r in train
            for e in r["gold"].get("entities", [])
        })
        schemas[setting] = {
            "task": "typed_span_extraction",
            "entity_types": labels,
            "relation_types": [],
        }
    elif setting == "CUAD":
        schemas[setting] = {
            "task": "question_conditioned_span_extraction",
            "output_fields": ["answers"]
        }
    else:
        schemas[setting] = train[0]["task_schema"] if train else {}

    entry = {
        "setting": setting,
        "train_available": len(train),
        "calibration_available": len(calibration),
        "evaluation_available": len(evaluation),
        "evaluation_selected": len(selected_eval),
        "calibration_selected": len(selected_cal),
        "demos": len(demos),
        "provenance": provenance,
    }
    summary.append(entry)
    print(
        f"[OK] {setting:20} "
        f"eval={len(selected_eval):4}/{len(evaluation):4} "
        f"cal={len(selected_cal):3} demos={len(demos)}",
        flush=True
    )

# ============================================================
# LEGACY SPLITS
# ============================================================

base = ROOT / "data/normalized"

register(
    "SciERC",
    legacy_rows("SciERC", base / "scierc/train.jsonl", "train"),
    legacy_rows("SciERC", base / "scierc/dev.jsonl", "dev"),
    legacy_rows("SciERC", base / "scierc/test.jsonl", "test"),
    "official train/dev/test"
)

ebm_train = list(legacy_rows(
    "EBM-NLP", base / "ebm_nlp/train.jsonl", "train"
))
ebm_cal, ebm_train = group_partition(ebm_train, 0.05, "ebm-cal")

register(
    "EBM-NLP", ebm_train, ebm_cal,
    legacy_rows("EBM-NLP", base / "ebm_nlp/test.jsonl", "test"),
    "official test; calibration held out from training"
)

scier_base = base / "scier/document"
scier_eval = []
for split in ("test", "test_ood"):
    p = scier_base / f"{split}.jsonl"
    if p.exists():
        scier_eval.extend(legacy_rows("SciER", p, split))

register(
    "SciER",
    legacy_rows("SciER", scier_base / "train.jsonl", "train"),
    legacy_rows("SciER", scier_base / "dev.jsonl", "dev"),
    scier_eval,
    "official document test and test_ood; descriptive stress set"
)

# ============================================================
# NEW SPLITS
# ============================================================

for domain in ("ai", "literature", "music", "politics", "science"):
    register(
        f"CrossNER-{domain}",
        crossner_rows(domain, "train"),
        crossner_rows(domain, "dev"),
        crossner_rows(domain, "test"),
        "official domain-specific splits"
    )

# Stream FiNER training records and retain a bounded demo pool.
# Keep the entire training label vocabulary for the schema.
finer_train = []
finer_labels = set()

for r in finer_rows("train"):
    finer_labels.update(r["task_schema"]["entity_types"])
    if len(finer_train) < 3000 and r["gold"]["entities"]:
        finer_train.append(r)

finer_cal = list(finer_rows("validation"))

# Deterministic bounded selection from test without retaining all records.
# Full test records are needed for length-stratified sampling.
finer_test = list(finer_rows("test"))

register(
    "FiNER-139",
    finer_train, finer_cal, finer_test,
    "official train/validation/test; bounded training demo pool"
)
schemas["FiNER-139"]["entity_types"] = sorted(finer_labels)
del finer_test, finer_cal, finer_train

cuad_train = list(cuad_rows("train"))
cuad_cal, cuad_train = group_partition(cuad_train, 0.10, "cuad-cal")

register(
    "CUAD", cuad_train, cuad_cal, cuad_rows("test"),
    "official test; calibration held out by contract from train"
)
del cuad_train, cuad_cal

rel_info = read_json(ROOT / "datasets_ext/docred/rel_info.json")
docred_train = list(docred_rows("train_annotated", rel_info))
docred_dev = list(docred_rows("dev", rel_info))

docred_cal, docred_eval = group_partition(
    docred_dev, 0.30, "docred-dev"
)

register(
    "DocRED", docred_train, docred_cal, docred_eval,
    "labelled dev partitioned by document; official test excluded"
)

# ============================================================
# FREEZE OUTPUT
# ============================================================

write_json(MAN / "task_schemas.json", schemas)
write_json(MAN / "dataset_summary.json", summary)

models = [
    "Qwen3-8B",
    "Gemma-3-12B-IT",
    "Mistral-7B-Instruct-v0.3"
]
conditions = ["P1", "P2", "P3", "P4", "P5", "P6"]

jobs = []
for split, rows in (
    ("evaluation", all_eval),
    ("calibration", all_cal)
):
    for r in rows:
        for model in models:
            for condition in conditions:
                identity = "|".join([
                    "extended_v2", split, r["setting"],
                    r["record_id"], model, condition
                ])
                jobs.append({
                    "job_id": digest(identity)[:24],
                    "setting": r["setting"],
                    "record_id": r["record_id"],
                    "group_id": r["group_id"],
                    "split": split,
                    "model_id": model,
                    "condition": condition,
                    "text_sha256": r["text_sha256"],
                    "record_file": (
                        f"normalized/{r['setting']}/{split}.jsonl"
                    ),
                    "status": "needs_prompt_materialization",
                    "reuse_old_generation": False,
                })

ids = [j["job_id"] for j in jobs]
if len(ids) != len(set(ids)):
    raise ValueError("Duplicate job IDs")

write_jsonl(MAN / "experiment_jobs.jsonl", jobs)

counts = Counter(j["split"] for j in jobs)
protocol = {
    "version": "2.0",
    "seed": args.seed,
    "phase_1": False,
    "models": models,
    "conditions": conditions,
    "evaluation_cap_per_setting": args.cap,
    "calibration_cap_per_setting": args.calibration,
    "evaluation_records": len(all_eval),
    "calibration_records": len(all_cal),
    "physical_jobs_planned": len(jobs),
    "jobs_by_split": dict(counts),
    "prompt_materialization": "pending",
    "generation_ready": False,
    "legacy_reuse": "requires exact prompt/model/decoding audit",
    "decoding": {"do_sample": False},
    "evaluation_unit": {
        "CUAD": "contract_question",
        "DocRED": "document",
        "SciER": "document"
    },
}
write_json(MAN / "benchmark_manifest_v2.json", protocol)

with (MAN / "dataset_summary.csv").open(
    "w", encoding="utf-8", newline=""
) as f:
    fields = list(summary[0])
    writer = csv.DictWriter(f, fieldnames=fields)
    writer.writeheader()
    writer.writerows(summary)

print("\n" + "=" * 76)
print("EXTENDED V2 PREPARATION COMPLETE")
print("=" * 76)
print("Settings             :", len(summary))
print("Evaluation records   :", len(all_eval))
print("Calibration records  :", len(all_cal))
print("Evaluation jobs      :", counts["evaluation"])
print("Calibration jobs     :", counts["calibration"])
print("Total planned jobs   :", len(jobs))
print("Output               :", OUT)
print("Generation ready     : NO — prompt materialization pending")
