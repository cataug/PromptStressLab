#!/usr/bin/env python3
from pathlib import Path
from collections import Counter
import hashlib
import json
import csv
import argparse

parser = argparse.ArgumentParser()
parser.add_argument("--root", required=True)
args = parser.parse_args()

ROOT = Path(args.root).resolve()
OUT = ROOT / "EXTENDED_V2" / "manifests"
OUT.mkdir(parents=True, exist_ok=True)

def write_json(path, obj):
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8"
    )

def sha256(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()

def inspect_file(p):
    info = {}
    try:
        if p.suffix.lower() == ".jsonl":
            n = 0
            keys = Counter()
            with p.open(encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    n += 1
                    if isinstance(obj, dict):
                        keys.update(obj.keys())
            info = {"records": n, "keys": sorted(keys)}
        elif p.suffix.lower() == ".json":
            with p.open(encoding="utf-8") as f:
                obj = json.load(f)
            if isinstance(obj, list):
                info = {"items": len(obj)}
                if obj and isinstance(obj[0], dict):
                    info["keys"] = sorted(obj[0])
            elif isinstance(obj, dict):
                info = {"keys": sorted(obj)}
                info["list_lengths"] = {
                    k: len(v) for k, v in obj.items()
                    if isinstance(v, list)
                }
        elif p.suffix.lower() in {".txt", ".conll", ".bio", ".tsv", ".csv"}:
            with p.open(encoding="utf-8", errors="replace") as f:
                info = {"lines": sum(1 for _ in f)}
        elif p.suffix.lower() in {".parquet", ".arrow"}:
            info = {"inspection": "columnar_format_requires_reader"}
    except Exception as e:
        info = {"inspection_error": str(e)}
    return info

legacy = {
    "SciERC": ROOT / "data/normalized/scierc",
    "EBM-NLP": ROOT / "data/normalized/ebm_nlp",
    "SciER": ROOT / "data/normalized/scier",
}
external = {
    "CrossNER": ROOT / "datasets_ext/crossner",
    "FiNER-139": ROOT / "datasets_ext/finer139",
    "CUAD": ROOT / "datasets_ext/cuad",
    "DocRED": ROOT / "datasets_ext/docred",
}

datasets = {
    "SciERC": {
        "task": "entity_relation_extraction",
        "role": "legacy_anchor",
        "domain": "scientific",
    },
    "EBM-NLP": {
        "task": "span_extraction",
        "role": "legacy_anchor",
        "domain": "biomedical",
    },
    "SciER": {
        "task": "entity_relation_extraction",
        "role": "legacy_anchor",
        "domain": "scientific_long_document",
    },
    "CrossNER": {
        "task": "named_entity_recognition",
        "role": "new_domain",
        "domain": "multiple",
        "subdomains": ["ai", "literature", "music", "politics", "science"],
    },
    "FiNER-139": {
        "task": "financial_entity_tagging",
        "role": "new_domain",
        "domain": "financial",
    },
    "CUAD": {
        "task": "contract_clause_extraction",
        "role": "new_domain",
        "domain": "legal",
    },
    "DocRED": {
        "task": "document_relation_extraction",
        "role": "new_domain",
        "domain": "encyclopedic",
    },
}

paths = {**legacy, **external}
inventory = []
manifest_datasets = {}
extensions = {
    ".json", ".jsonl", ".txt", ".conll", ".bio",
    ".tsv", ".csv", ".parquet", ".arrow"
}

for name, base in paths.items():
    print("\n" + "=" * 76)
    print("DATASET", name, "|", base, flush=True)
    files = []
    if base.exists():
        for p in sorted(base.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in extensions:
                continue
            if any(part.startswith(".") for part in p.relative_to(base).parts):
                continue
            if p.name in {"DATASET_MANIFEST.json", "DOWNLOAD_SHA256SUMS.txt"}:
                continue
            rel = str(p.relative_to(ROOT))
            item = {
                "dataset": name,
                "path": rel,
                "bytes": p.stat().st_size,
                "sha256": sha256(p),
                "inspection": inspect_file(p),
            }
            inventory.append(item)
            files.append(rel)
            print(" ", rel, "|", item["bytes"], "|", item["inspection"], flush=True)
    manifest_datasets[name] = {
        **datasets[name],
        "root": str(base.relative_to(ROOT)),
        "directory_exists": base.exists(),
        "candidate_files": files,
        "normalization_status": "pending_source_validation",
    }

manifest = {
    "benchmark": "PromptStressLab-Extended",
    "version": "2.0",
    "protocol_status": "planned",
    "phase_1": False,
    "legacy_results_policy": "preserve_and_track_provenance",
    "datasets": manifest_datasets,
    "models": [
        "Qwen3-8B",
        "Gemma-3-12B-IT",
        "Mistral-7B-Instruct-v0.3"
    ],
    "prompt_conditions": ["P1", "P2", "P3", "P4", "P5", "P6"],
    "component_ablations": {
        "conditions": ["A0", "A1", "A2", "A3", "A4", "A5", "A6"],
        "legacy_aliases": {"A0": "P3", "A1": "P4"},
        "execution_status": "requires_prompt_equivalence_verification"
    },
    "sampling": {
        "seed": 42,
        "evaluation_split": "official_labeled_test_or_declared_heldout",
        "max_records_per_setting": None,
        "selection_policy": "freeze_before_generation",
        "stratification": ["input_length", "gold_annotation_count"],
        "calibration": "separate_validation_documents",
    },
    "metrics": [
        "task_specific_exact_f1",
        "task_specific_partial_f1",
        "schema_validity",
        "json_validity",
        "output_semantic_psi",
        "token_jaccard",
        "posix",
        "review_auroc",
        "review_auprc"
    ],
    "decoding": {
        "mode": "greedy",
        "do_sample": False,
        "max_new_tokens": "set_per_task_before_run"
    },
    "provenance": {
        "reuse": "only_if_prompt_model_decoding_and_data_match",
        "publication_overlap": "document_and_disclose",
    }
}

write_json(OUT / "benchmark_manifest_v2.json", manifest)
write_json(OUT / "source_inventory.json", inventory)

with (OUT / "source_inventory.csv").open("w", encoding="utf-8", newline="") as f:
    writer = csv.DictWriter(
        f, fieldnames=["dataset", "path", "bytes", "sha256", "inspection"]
    )
    writer.writeheader()
    for item in inventory:
        writer.writerow({
            **item,
            "inspection": json.dumps(item["inspection"], ensure_ascii=False)
        })

print("\n" + "=" * 76)
print("EXTENDED V2 SUMMARY")
for name, obj in manifest_datasets.items():
    print(f"{name:12} files={len(obj['candidate_files']):4} "
          f"exists={obj['directory_exists']} role={obj['role']}")
print("TOTAL FILES:", len(inventory))
print("OUTPUT:", OUT)
print("DONE — source inventory and protocol manifest saved.")
