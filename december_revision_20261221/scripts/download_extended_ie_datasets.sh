#!/usr/bin/env bash

ROOT=/home/tahiti/PromptStressLab
OUT="$ROOT/datasets_ext"
DL="$OUT/_downloads"
SRC="$OUT/_sources"

PY=/home/tahiti/Forensics/.venv_forensics/bin/python
if [ ! -x "$PY" ]; then
    PY=/home/tahiti/Malashin_Projects/.venv_a100/bin/python
fi

if [ ! -x "$PY" ]; then
    echo "[ERROR] Existing Python environment not found."
    exit 1
fi

mkdir -p "$OUT" "$DL" "$SRC"

echo
echo "============================================================"
echo " EXTENDED IE DATASETS"
echo "============================================================"
echo "[ROOT] $ROOT"
echo "[OUT ] $OUT"
echo "[PY  ] $PY"
echo

command -v curl >/dev/null 2>&1 || {
    echo "[ERROR] curl not found"
    exit 1
}

command -v git >/dev/null 2>&1 || {
    echo "[ERROR] git not found"
    exit 1
}


download_file () {
    URL="$1"
    DST="$2"

    if [ -s "$DST" ]; then
        echo "[EXISTS] $DST"
        return 0
    fi

    echo "[DOWNLOAD]"
    echo "  $URL"
    echo "  -> $DST"

    rm -f "${DST}.part"

    curl \
        -L \
        --fail \
        --retry 5 \
        --retry-delay 2 \
        --connect-timeout 30 \
        --progress-bar \
        "$URL" \
        -o "${DST}.part"

    RC=$?

    if [ "$RC" -ne 0 ]; then
        echo "[ERROR] Download failed: $URL"
        rm -f "${DST}.part"
        return "$RC"
    fi

    mv "${DST}.part" "$DST"
}


verify_sha256 () {
    FILE="$1"
    EXPECTED="$2"

    ACTUAL=$(sha256sum "$FILE" | awk '{print $1}')

    echo "[SHA256] $(basename "$FILE")"
    echo "  expected: $EXPECTED"
    echo "  actual:   $ACTUAL"

    if [ "$ACTUAL" != "$EXPECTED" ]; then
        echo "[ERROR] SHA256 mismatch"
        exit 1
    fi

    echo "  OK"
}


# ============================================================
# 1. CrossNER
# Politics / Natural Science / Music / Literature / AI
# ============================================================

echo
echo "============================================================"
echo "[1/4] CrossNER"
echo "============================================================"

CROSS_SRC="$SRC/CrossNER"
CROSS_OUT="$OUT/crossner"

if [ ! -d "$CROSS_SRC/.git" ]; then
    git clone \
        --depth 1 \
        https://github.com/zliucr/CrossNER.git \
        "$CROSS_SRC"

    if [ "$?" -ne 0 ]; then
        echo "[ERROR] CrossNER git clone failed"
        exit 1
    fi
else
    echo "[EXISTS] CrossNER repository"
fi

if [ ! -d "$CROSS_SRC/ner_data" ]; then
    echo "[ERROR] CrossNER ner_data directory missing"
    exit 1
fi

rm -rf "$CROSS_OUT/ner_data"
mkdir -p "$CROSS_OUT"
cp -a "$CROSS_SRC/ner_data" "$CROSS_OUT/"

git -C "$CROSS_SRC" rev-parse HEAD \
    > "$CROSS_OUT/SOURCE_COMMIT.txt"

cat > "$CROSS_OUT/SOURCE.txt" <<'EOF'
Dataset: CrossNER
Source: https://github.com/zliucr/CrossNER
Paper: CrossNER: Evaluating Cross-Domain Named Entity Recognition
Domains: politics, natural science, music, literature, artificial intelligence
Task: named entity recognition
EOF

echo "[OK] CrossNER copied to:"
echo "     $CROSS_OUT"


# ============================================================
# 2. FiNER-139
# Financial NER / XBRL
# ============================================================

echo
echo "============================================================"
echo "[2/4] FiNER-139"
echo "============================================================"

FINER_OUT="$OUT/finer139"
FINER_ZIP="$DL/finer139.zip"
FINER_INFO="$FINER_OUT/dataset_infos.json"

mkdir -p "$FINER_OUT"

# Pinned HF revision for reproducibility.
FINER_URL="https://huggingface.co/datasets/nlpaueb/finer-139/resolve/7a2d0351f451c7610ee13b59fb50bd0526c05a59/finer139.zip"

download_file \
    "$FINER_URL" \
    "$FINER_ZIP"

if [ "$?" -ne 0 ]; then
    exit 1
fi

# Official HF archive checksum.
verify_sha256 \
    "$FINER_ZIP" \
    "b9932fb2b936da766df79634e5438bd34fb9c035d7fd9209154ea3c740abced2"


download_file \
    "https://huggingface.co/datasets/nlpaueb/finer-139/resolve/main/dataset_infos.json" \
    "$FINER_INFO"

if [ "$?" -ne 0 ]; then
    exit 1
fi


if [ ! -f "$FINER_OUT/.extracted" ]; then

    echo "[EXTRACT] FiNER-139"

    "$PY" - "$FINER_ZIP" "$FINER_OUT" <<'PY'
import os
import sys
import zipfile

src = sys.argv[1]
dst = sys.argv[2]

with zipfile.ZipFile(src, "r") as z:
    print(f"[ZIP] members={len(z.infolist())}")
    z.extractall(dst)

print("[ZIP] extraction complete")
PY

    if [ "$?" -ne 0 ]; then
        echo "[ERROR] FiNER extraction failed"
        exit 1
    fi

    touch "$FINER_OUT/.extracted"
else
    echo "[EXISTS] FiNER-139 already extracted"
fi


cat > "$FINER_OUT/SOURCE.txt" <<'EOF'
Dataset: FiNER-139
Source: https://huggingface.co/datasets/nlpaueb/finer-139
Repository: https://github.com/nlpaueb/finer
Task: financial numeric entity recognition / XBRL tagging
Domain: financial reports / SEC filings
Entity types: 139
License: CC BY-SA 4.0
EOF

echo "[OK] FiNER-139"


# ============================================================
# 3. CUAD
# Legal contract clause extraction
# ============================================================

echo
echo "============================================================"
echo "[3/4] CUAD"
echo "============================================================"

CUAD_OUT="$OUT/cuad"
CUAD_ZIP="$DL/cuad_v1.zip"

mkdir -p "$CUAD_OUT"

download_file \
    "https://raw.githubusercontent.com/TheAtticusProject/cuad/master/data.zip" \
    "$CUAD_ZIP"

CUAD_RC=$?

# Fallback for branch migration.
if [ "$CUAD_RC" -ne 0 ]; then

    echo "[INFO] Trying main branch fallback..."

    rm -f "$CUAD_ZIP"

    download_file \
        "https://github.com/TheAtticusProject/cuad/raw/main/data.zip" \
        "$CUAD_ZIP"

    if [ "$?" -ne 0 ]; then
        echo "[ERROR] CUAD download failed"
        exit 1
    fi
fi


verify_sha256 \
    "$CUAD_ZIP" \
    "f8161d18bea4e9c05e78fa6dda61c19c846fb8087ea969c172753bc2f45b999a"


if [ ! -f "$CUAD_OUT/.extracted" ]; then

    echo "[EXTRACT] CUAD"

    "$PY" - "$CUAD_ZIP" "$CUAD_OUT" <<'PY'
import sys
import zipfile

src = sys.argv[1]
dst = sys.argv[2]

with zipfile.ZipFile(src, "r") as z:
    print(f"[ZIP] members={len(z.infolist())}")
    z.extractall(dst)

print("[ZIP] extraction complete")
PY

    if [ "$?" -ne 0 ]; then
        echo "[ERROR] CUAD extraction failed"
        exit 1
    fi

    touch "$CUAD_OUT/.extracted"
else
    echo "[EXISTS] CUAD already extracted"
fi


cat > "$CUAD_OUT/SOURCE.txt" <<'EOF'
Dataset: Contract Understanding Atticus Dataset (CUAD)
Source: https://github.com/TheAtticusProject/cuad
Dataset page: https://www.atticusprojectai.org/cuad/
Domain: commercial legal contracts
Task: clause / span extraction
Contracts: 510
Clause categories: 41
License: CC BY 4.0
EOF

echo "[OK] CUAD"


# ============================================================
# 4. DocRED
# General-domain document-level entity + relation extraction
# ============================================================

echo
echo "============================================================"
echo "[4/4] DocRED"
echo "============================================================"

DOCRED_OUT="$OUT/docred"
mkdir -p "$DOCRED_OUT"

for F in \
    train_annotated.json.gz \
    dev.json.gz \
    test.json.gz \
    rel_info.json.gz
do
    download_file \
        "https://huggingface.co/datasets/thunlp/docred/resolve/main/data/$F" \
        "$DL/docred_$F"

    if [ "$?" -ne 0 ]; then
        echo "[ERROR] DocRED download failed for $F"
        exit 1
    fi
done


echo "[EXTRACT] DocRED gzip files"

"$PY" - "$DL" "$DOCRED_OUT" <<'PY'
import gzip
import shutil
import sys
from pathlib import Path

dl = Path(sys.argv[1])
out = Path(sys.argv[2])

files = [
    "train_annotated.json.gz",
    "dev.json.gz",
    "test.json.gz",
    "rel_info.json.gz",
]

for name in files:
    src = dl / ("docred_" + name)
    dst = out / name[:-3]

    if dst.exists() and dst.stat().st_size > 0:
        print(f"[EXISTS] {dst.name}")
        continue

    print(f"[GUNZIP] {src.name} -> {dst.name}")

    with gzip.open(src, "rb") as fi, open(dst, "wb") as fo:
        shutil.copyfileobj(fi, fo)
PY

if [ "$?" -ne 0 ]; then
    echo "[ERROR] DocRED extraction failed"
    exit 1
fi


cat > "$DOCRED_OUT/SOURCE.txt" <<'EOF'
Dataset: DocRED
Official repository: https://github.com/thunlp/DocRED
Mirror used for machine-readable data: https://huggingface.co/datasets/thunlp/docred
Domain: Wikipedia / Wikidata
Task: document-level entity and relation extraction
Evaluation note: human-annotated dev set is suitable for local scored evaluation;
official test labels are not required for the planned experiments.
EOF

echo "[OK] DocRED"


# ============================================================
# GLOBAL SANITY CHECK
# ============================================================

echo
echo "============================================================"
echo " SANITY CHECK"
echo "============================================================"

"$PY" - "$OUT" <<'PY'
from __future__ import annotations

import collections
import hashlib
import json
import os
import re
import sys
from pathlib import Path

root = Path(sys.argv[1])

print()
print("=" * 72)
print("DATASET SANITY REPORT")
print("=" * 72)


# ------------------------------------------------------------
# CrossNER
# ------------------------------------------------------------

print()
print("[CrossNER]")

cross = root / "crossner" / "ner_data"

if not cross.exists():
    print("  ERROR: ner_data not found")
else:
    domains = sorted(
        p.name
        for p in cross.iterdir()
        if p.is_dir()
    )

    print("  domain directories:", domains)

    for domain in domains:
        d = cross / domain

        files = sorted(
            p for p in d.rglob("*")
            if p.is_file()
            and p.suffix.lower() in {".txt", ".bio", ".conll"}
        )

        if not files:
            continue

        print(f"  {domain}:")

        for f in files:
            sent = 0
            tokens = 0
            labels = collections.Counter()
            inside = False

            try:
                with open(f, "r", encoding="utf-8", errors="replace") as fh:
                    for raw in fh:
                        line = raw.strip()

                        if not line:
                            if inside:
                                sent += 1
                                inside = False
                            continue

                        parts = line.split()

                        if len(parts) >= 2:
                            inside = True
                            tokens += 1
                            labels[parts[-1]] += 1

                if inside:
                    sent += 1

                non_o = {
                    x for x in labels
                    if x not in {"O", "0"}
                }

                print(
                    f"    {f.name:20s}"
                    f" sentences={sent:6d}"
                    f" tokens={tokens:8d}"
                    f" labels={len(non_o):3d}"
                )

            except Exception as e:
                print(f"    {f.name}: unreadable ({e})")


# ------------------------------------------------------------
# FiNER-139
# ------------------------------------------------------------

print()
print("[FiNER-139]")

finer = root / "finer139"

info = finer / "dataset_infos.json"

if info.exists():
    try:
        obj = json.loads(info.read_text(encoding="utf-8"))

        # Old HF dataset_infos format.
        if obj:
            cfg = next(iter(obj.values()))
            splits = cfg.get("splits", {})

            for name in ("train", "validation", "test"):
                if name in splits:
                    print(
                        f"  {name:10s}: "
                        f"{splits[name].get('num_examples', '?')} examples"
                    )

            features = cfg.get("features", {})
            ner = features.get("ner_tags", {})
            feature = ner.get("feature", {})
            names = feature.get("names", [])

            if names:
                base_types = set()

                for n in names:
                    if n == "O":
                        continue
                    base_types.add(
                        re.sub(r"^[BI]-", "", n)
                    )

                print(f"  BIO labels: {len(names)}")
                print(f"  base entity types: {len(base_types)}")

    except Exception as e:
        print("  dataset_infos parse error:", e)

files = [
    p for p in finer.rglob("*")
    if p.is_file()
    and p.name not in {"SOURCE.txt", ".extracted"}
]

print(f"  extracted files: {len(files)}")

largest = sorted(
    files,
    key=lambda p: p.stat().st_size,
    reverse=True
)[:10]

for p in largest:
    print(
        f"    {p.relative_to(finer)}"
        f"  {p.stat().st_size / 1024**2:.1f} MiB"
    )


# ------------------------------------------------------------
# CUAD
# ------------------------------------------------------------

print()
print("[CUAD]")

cuad = root / "cuad"

candidates = list(cuad.rglob("CUADv1.json"))

if not candidates:
    print("  ERROR: CUADv1.json not found")
else:
    path = candidates[0]
    print("  file:", path.relative_to(cuad))

    try:
        obj = json.loads(path.read_text(encoding="utf-8"))

        docs = obj.get("data", [])

        n_contracts = len(docs)
        n_qas = 0
        n_answers = 0
        questions = set()

        for doc in docs:
            for para in doc.get("paragraphs", []):
                for qa in para.get("qas", []):
                    n_qas += 1
                    questions.add(qa.get("question", "").strip())
                    n_answers += len(qa.get("answers", []))

        print(f"  contracts: {n_contracts}")
        print(f"  QA/category instances: {n_qas}")
        print(f"  annotated answer spans: {n_answers}")
        print(f"  distinct question formulations: {len(questions)}")

    except Exception as e:
        print("  parse error:", e)


# ------------------------------------------------------------
# DocRED
# ------------------------------------------------------------

print()
print("[DocRED]")

docred = root / "docred"

for name in (
    "train_annotated.json",
    "dev.json",
    "test.json",
):

    path = docred / name

    if not path.exists():
        print(f"  MISSING: {name}")
        continue

    try:
        data = json.loads(path.read_text(encoding="utf-8"))

        n_docs = len(data)
        n_entities = 0
        n_relations = 0
        relation_types = set()

        for doc in data:
            n_entities += len(doc.get("vertexSet", []))

            labels = doc.get("labels", []) or []
            n_relations += len(labels)

            for x in labels:
                r = (
                    x.get("r")
                    or x.get("relation_id")
                    or x.get("relation")
                )
                if r:
                    relation_types.add(str(r))

        print(
            f"  {name:22s}"
            f" docs={n_docs:5d}"
            f" entity_clusters={n_entities:7d}"
            f" relations={n_relations:7d}"
            f" relation_types={len(relation_types):3d}"
        )

    except Exception as e:
        print(f"  {name}: parse error: {e}")


# ------------------------------------------------------------
# Sizes
# ------------------------------------------------------------

print()
print("[DISK USAGE]")

for name in (
    "crossner",
    "finer139",
    "cuad",
    "docred",
):
    path = root / name
    total = sum(
        p.stat().st_size
        for p in path.rglob("*")
        if p.is_file()
    )
    print(
        f"  {name:12s}: "
        f"{total / 1024**2:10.1f} MiB"
    )


# ------------------------------------------------------------
# Manifest
# ------------------------------------------------------------

manifest = {
    "datasets": {},
}

for name in (
    "crossner",
    "finer139",
    "cuad",
    "docred",
):
    path = root / name

    entries = []

    for p in sorted(path.rglob("*")):
        if not p.is_file():
            continue

        # Do not hash huge extracted data recursively here;
        # source/raw archive checksums are recorded separately.
        entries.append({
            "path": str(p.relative_to(root)),
            "size_bytes": p.stat().st_size,
        })

    manifest["datasets"][name] = {
        "files": entries,
        "total_size_bytes": sum(x["size_bytes"] for x in entries),
    }

(root / "DATASET_MANIFEST.json").write_text(
    json.dumps(manifest, indent=2),
    encoding="utf-8",
)

print()
print("[WRITE]")
print(" ", root / "DATASET_MANIFEST.json")

print()
print("=" * 72)
print("ALL DATASETS DOWNLOADED / CHECKED")
print("=" * 72)
PY

if [ "$?" -ne 0 ]; then
    echo "[ERROR] sanity check failed"
    exit 1
fi


# ============================================================
# Download provenance
# ============================================================

echo
echo "============================================================"
echo " RAW DOWNLOAD CHECKSUMS"
echo "============================================================"

(
    cd "$DL" || exit 1
    sha256sum * 2>/dev/null
) > "$OUT/DOWNLOAD_SHA256SUMS.txt"

cat "$OUT/DOWNLOAD_SHA256SUMS.txt"


echo
echo "============================================================"
echo " FINAL TREE / SIZE"
echo "============================================================"

du -sh \
    "$OUT/crossner" \
    "$OUT/finer139" \
    "$OUT/cuad" \
    "$OUT/docred" \
    2>/dev/null

echo
echo "[DONE]"
echo "Datasets:"
echo "  $OUT/crossner"
echo "  $OUT/finer139"
echo "  $OUT/cuad"
echo "  $OUT/docred"
echo
echo "Manifest:"
echo "  $OUT/DATASET_MANIFEST.json"
echo
echo "Checksums:"
echo "  $OUT/DOWNLOAD_SHA256SUMS.txt"
