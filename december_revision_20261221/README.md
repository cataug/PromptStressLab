# PromptStressLab - December 2026 revision

This directory contains the December extension of PromptStressLab.

## Contents

- Expanded multi-domain experimental protocol.
- Original and recovered experimental runs.
- Frozen manifests and model provenance.
- Inference, recovery, evaluation and POSIX scripts.
- Saved generation outputs and teacher-forced likelihood scores.
- Per-dataset, per-model and per-condition evaluation results.
- Statistical analyses, robustness analyses and figures.
- Qualitative PDF extraction atlas, when available.

The original and recovered runs are retained separately.

SQLite databases, model weights, raw datasets, embedding caches,
and complete frozen prompt corpora containing dataset inputs
are excluded.

Database exports retain saved model predictions, token IDs,
prompt hashes, and likelihood values.

Large text artifacts may be gzip-compressed.

REPORT_POINTERS.tsv identifies the actual archived report directories.
EXCLUSIONS.tsv lists excluded files and directories.
SHA256SUMS.tsv records the checksums of the published snapshot.

Database snapshot status files report the number of likelihood
cells available at the time of export.
