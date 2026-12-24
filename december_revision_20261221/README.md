# PromptStressLab — Extended Experimental Evaluation

December 2026 revision

## Overview

This directory contains the extended experimental evaluation of prompt-induced quality regressions in large language model (LLM)-based information extraction.

The study investigates whether changes in structured outputs following prompt modifications can be used to identify extraction-quality degradation without access to reference annotations during operational monitoring.

The evaluation distinguishes four related problems:

- The effect of prompt composition on extraction accuracy and structural validity.
- The relationship between semantic, lexical, and likelihood-based sensitivity.
- The detection of substantial record-level quality regressions.
- The prioritization of records for verification under limited review capacity.

The objective is not to establish the universal superiority of semantic sensitivity over simpler alternatives, but to determine the conditions under which different sensitivity measures provide useful diagnostic information.

## Experimental Scope

| Component | Configuration |
|---|---|
| Datasets | 7 |
| Extraction settings | 11 |
| Language models | 3 |
| Main prompt conditions | 6 |
| Component ablations | 5 |
| Evaluation records | 1,107 |
| Calibration records | 310 |
| Main evaluation outputs | 19,926 |
| Calibration outputs | 5,580 |
| Ablation outputs | 2,400 |
| Total logical outputs | 27,906 |
| Window-level generations | 29,076 |
| Adjacent prompt comparisons | 16,605 |
| Likelihood evaluations | 140,196 |
| Bootstrap replicates | 6,000 |

Evaluation and calibration records are disjoint. Prompt comparisons retain the same source document, extraction target, schema, and model.

## Datasets

The evaluation covers scientific, biomedical, financial, legal, and general-domain information extraction.

| Dataset | Domain | Evaluation | Calibration |
|---|---|---:|---:|
| SciERC | Scientific information extraction | 100 | 30 |
| EBM-NLP | Biomedical PICO extraction | 191 | 30 |
| SciER | Scientific information extraction | 16 | 10 |
| CrossNER-AI | Artificial intelligence | 100 | 30 |
| CrossNER-Literature | Literature | 100 | 30 |
| CrossNER-Music | Music | 100 | 30 |
| CrossNER-Politics | Politics | 100 | 30 |
| CrossNER-Science | Science | 100 | 30 |
| FiNER-139 | Financial entity recognition | 100 | 30 |
| CUAD | Contract information extraction | 100 | 30 |
| DocRED | Document-level relation extraction | 100 | 30 |
| **Total** | | **1,107** | **310** |

The extraction units and matching rules are dataset-specific. Consequently, absolute F1 values should be interpreted within the corresponding extraction setting rather than as directly interchangeable measures across datasets.

## Language Models

The experiments use three open-weight instruction-tuned language models:

- Qwen3-8B
- Gemma-3-12B-IT
- Mistral-7B-Instruct-v0.3

Inference is performed using greedy decoding, BF16 model weights, and model-specific chat templates. Thinking mode is disabled for Qwen3-8B.

The experimental hardware is an NVIDIA A100 GPU with 40 GB of memory.

## Controlled Prompt Composition

Six prompt conditions introduce successive modifications to the extraction instructions.

| Condition | Prompt composition |
|---|---|
| P1 | Task description and JSON schema |
| P2 | Explicit formatting requirements |
| P3 | Source-grounding rules |
| P4 | One worked demonstration |
| P5 | Three demonstrations and a label glossary |
| P6 | Negative examples, checklist, and repeated reminders |

The principal analysis compares five adjacent prompt transitions:

```text
P1 -> P2 -> P3 -> P4 -> P5 -> P6
```

Each transition is evaluated on matched record–model pairs. This produces 16,605 adjacent comparisons.

Prompt conditions are executed independently with fresh contexts. The sequence represents an analytical ordering of instruction modifications rather than a multi-turn conversation.

### Component Ablations

Five additional conditions investigate the contribution of individual prompt components.

| Ablation | Modification | Reference |
|---|---|---|
| A2 | Remove the label glossary | P5 |
| A3 | Add the label glossary | P3 |
| A4 | Add the checklist | P3 |
| A5 | Length-matched repetition of core instructions | P6 |
| A6 | Compress instructions while retaining key components | P6 |

The ablation subset contains 160 records across eight extraction settings, producing 2,400 additional logical outputs.

The length-matched control separates the contribution of instructional content from the effect of increasing prompt length.

## Evaluation Pipeline

```mermaid
flowchart TD
    A[Evaluation and calibration records] --> B[Controlled prompt conditions]
    B --> C[LLM inference]
    C --> D[Deterministic parsing]
    D --> E[Schema validation]
    E --> F[Matched output pairs]
    F --> G[Reference-based quality evaluation]
    F --> H[Reference-free sensitivity estimation]
    G --> I[Quality-loss events]
    H --> J[Candidate detection scores]
    I --> K[Detection evaluation]
    J --> K
    K --> L[Capacity-constrained review]
    K --> M[Grouped statistical analysis]
    L --> N[Local and transferred thresholds]
```

## Structural Validation and Extraction Quality

The evaluation separates structural validity from the correctness of extracted information.

Three aspects of response processing are considered:

- Literal first-turn schema validity.
- Normalized schema validity after deterministic recovery.
- Recoverable content under additional diagnostic parsing rules.

The primary evaluation requires normalized schema validity. Additional content-recovery diagnostics do not modify the primary validity decision.

For reference items G and predicted items H, extraction quality is measured using record-level F1:

```math
Q(G,H)=\frac{2|G\cap H|}{|G|+|H|}
```

A valid empty prediction receives a score of one when the reference is also empty. Invalid responses receive a score of zero.

For two adjacent prompt conditions, quality change is defined as:

```math
\Delta Q=Q_b-Q_a
```

Two detection targets are considered:

- Substantial quality loss: ΔQ ≤ −0.10.
- Substantial absolute quality change: |ΔQ| ≥ 0.10.

Additional analyses use thresholds of 0.05 and 0.20.

These thresholds define operational events rather than statistical significance.

## Sensitivity Measures

The evaluation compares sensitivity measures derived from structured outputs, model likelihoods, and reference-based performance changes.

| Measure | Information source | Reference-free |
|---|---|---|
| MPNet PSI | Semantic field embeddings | Yes |
| CLIP PSI | Semantic field embeddings | Yes |
| SPECTER PSI | Semantic field embeddings | Yes |
| Token Jaccard | Field-level token sets | Yes |
| Set Jaccard | Complete extracted values | Yes |
| POSIX | Prompt-conditioned response likelihoods | Yes |
| ProSA-inspired comparator | Reference-based performance changes | No |

### Output-Semantic Prompt Sensitivity Index

The output-semantic Prompt Sensitivity Index (PSI) measures changes in the semantic representations of corresponding schema fields.

For each field, the distance is defined as:

- Zero for identical value sets.
- One when information appears or disappears.
- Cosine distance between normalized field embeddings otherwise.

Two aggregation strategies are evaluated:

```math
\mathrm{PSI}_{F}=
\frac{1}{|F|}\sum_{f\in F}d_f
```

```math
\mathrm{PSI}_{A}=
\frac{1}{\max(1,|A|)}\sum_{f\in A}d_f
```

Here, F denotes all schema fields and A denotes fields that are nonempty in at least one of the compared outputs.

Active-field normalization prevents jointly empty fields from diluting the measured output variation.

Semantic sensitivity is evaluated using:

- `sentence-transformers/all-mpnet-base-v2`
- `allenai/specter`
- CLIP ViT-B/32

MPNet is the primary semantic encoder. CLIP and SPECTER provide complementary encoder-robustness evaluations.

### Lexical and Set-Based Sensitivity

Token Jaccard and set Jaccard provide embedding-free alternatives to semantic PSI.

Both measures use the same schema-field decomposition and normalization strategies as PSI, allowing comparisons under common information availability.

These baselines are particularly relevant when exact entity names, relation labels, numerical values, or contractual attributes determine extraction correctness.

### Likelihood-Based Sensitivity

POSIX characterizes changes in the likelihood assigned to generated responses under alternative prompt conditions.

The extended evaluation uses bidirectional, length-normalized teacher-forced likelihood comparisons.

Unlike output-based sensitivity, likelihood sensitivity requires access to the underlying language model.

### Performance-Based Sensitivity

A ProSA-inspired comparator measures absolute reference-based performance variation across prompt conditions.

Because it requires reference annotations, it is used for comparative analysis rather than operational review decisions.

## Research Questions

| RQ | Research objective |
|---|---|
| RQ1 | Characterize prompt-induced quality regressions across models, domains, and structural-validity conditions. |
| RQ2 | Evaluate sensitivity to encoder selection, field aggregation, and appearing or disappearing information. |
| RQ3 | Determine whether semantic sensitivity improves quality-loss detection relative to lexical and likelihood-based measures. |
| RQ4 | Evaluate sensitivity-based review allocation and threshold transfer under constrained verification capacity. |

## Detection Evaluation

Sensitivity measures are evaluated as ranking scores for identifying substantial quality losses and absolute quality changes.

The primary detection analysis considers adjacent prompt pairs with two structurally valid outputs.

Reported metrics include:

- Area under the ROC curve (AUROC).
- Average precision (AP).
- Spearman rank correlation.
- Detection performance at alternative quality-change thresholds.
- Paired differences between detection methods.
- Grouped bootstrap confidence intervals.

Correlations with signed and absolute F1 changes are reported separately.

A large output displacement does not necessarily indicate degradation: the modified response may contain corrected information.

## Capacity-Constrained Review

The operational evaluation considers review capacities of 10%, 20%, and 30% of the available transitions.

The schema-first policy prioritizes invalid target responses and allocates remaining review slots according to sensitivity scores.

The evaluated policies include:

- Random selection.
- Schema-only selection.
- Schema-first ranking with POSIX.
- Schema-first ranking with token Jaccard.
- Schema-first ranking with set Jaccard.
- Schema-first ranking with semantic PSI.

The evaluation measures how many substantial quality losses are selected for verification.

Selection for review is not equivalent to successful human correction.

### Threshold Calibration and Transfer

Local calibration uses records from the corresponding extraction setting.

Transferred calibration excludes the target dataset family and derives thresholds from the remaining families. All CrossNER domains are treated as members of the same family.

Fixed-capacity ranking and threshold-based selection are evaluated separately because a transferred threshold does not necessarily preserve the intended review workload.

## Principal Results

### Structural Validity Does Not Guarantee Correctness

Among 16,605 adjacent prompt comparisons:

- 10,719 contain two schema-valid outputs.
- 1,557 exhibit substantial F1 losses.
- 1,133 substantial losses occur between schema-valid outputs.

Approximately 72.8% of substantial quality losses are therefore not identifiable through structural validation alone.

### Sensitivity and Quality Change

Median within-setting Spearman correlations with absolute F1 change are:

| Sensitivity measure | Spearman correlation |
|---|---:|
| Active-field MPNet PSI | 0.211 |
| Active-field token Jaccard | 0.251 |
| Active-field set Jaccard | 0.311 |
| POSIX | 0.248 |

Correlations with signed F1 change remain close to zero.

Sensitivity measures characterize the magnitude of output variation more readily than its direction.

### Quality-Loss Detection

Mean detection performance across estimable model–setting combinations:

| Method | AUROC | Average precision |
|---|---:|---:|
| Active-field token Jaccard | 0.678 | 0.222 |
| Active-field set Jaccard | 0.678 | 0.200 |
| Active-field MPNet PSI | 0.667 | 0.222 |
| POSIX | 0.613 | 0.179 |

Semantic sensitivity does not consistently outperform lexical alternatives.

Nevertheless, task-specific advantages are observed. On Gemma–CUAD, MPNet achieves an average precision advantage of 0.169 over token Jaccard.

### Review Allocation at 20% Capacity

The nominal review budget corresponds to 3,321 available slots.

| Review policy | Detected losses | Loss recall |
|---|---:|---:|
| Random selection | 319 | 20.5% |
| Schema-only selection | 317 | 20.4% |
| Schema-first + POSIX | 487 | 31.3% |
| Schema-first + token Jaccard | 528 | 33.9% |
| Schema-first + set Jaccard | 545 | 35.0% |
| Schema-first + MPNet PSI | 523 | 33.6% |

Schema-only selection uses 2,246 slots because it does not fill the remaining capacity with structurally valid candidates.

Sensitivity-based ranking increases the number of detected losses relative to random and schema-only selection, although most substantial losses remain outside the selected review queue.

### Threshold Transfer

Threshold transfer is affected by differences in schema failure rates and sensitivity-score distributions.

At the nominal transferred review threshold of 20%, schema alerts occupy every selected slot in the combined review queue.

This motivates explicit capacity constraints and separate monitoring of structurally valid records.

## Statistical Analysis

Uncertainty estimation uses 6,000 grouped bootstrap replicates.

The resampling procedure preserves:

- Record-level dependence.
- Matched predictions across prompt conditions.
- Adjacent transitions belonging to the same record.
- Contract-level grouping for CUAD.

Paired detector comparisons use common bootstrap samples.

Multiple comparisons are controlled using Holm adjustment. Detector comparisons are exploratory, and prompt-effect confidence intervals are interpreted descriptively.

## Extended Sensitivity Diagnostics

Additional analyses examine:

- Encoder agreement at transition, document, and field levels.
- All-field versus active-field normalization.
- POSIX score distributions.
- Token and set Jaccard distributions.
- Relationships between likelihood sensitivity and realized output changes.
- Transition-specific quality-loss detection.
- Sensitivity profiles across extraction settings.
- Incremental diagnostic value of semantic representations.
- Review-budget and threshold-transfer behavior.

The original scientific-extraction subset is retained for supplementary comparisons with canonical POSIX and ProSA-inspired performance sensitivity.

Results from that subset are distinguished from the expanded evaluation because of differences in dataset coverage, scoring, and aggregation.

## Interpretation and Limitations

The experiments support several distinctions relevant to knowledge-acquisition systems:

- Schema compliance and factual correctness are separate properties.
- Output sensitivity is not a direct estimate of extraction accuracy.
- Semantic representations may obscure exact-value errors.
- Lexical measures may overstate differences between equivalent expressions.
- Detection performance depends on the extraction domain and model.
- Threshold calibration does not automatically transfer between domains.

The evaluation is restricted to three language models and deterministic decoding. It does not establish robustness under stochastic sampling or other model families.

Review policies are evaluated retrospectively using reference annotations to identify selected quality-loss events. Actual human verification time, correction success, and downstream knowledge-base maintenance costs are not measured.

## Reproducibility

Reproduction of the experimental protocol requires:

- Identical dataset splits and record identifiers.
- Fixed prompt templates and demonstration examples.
- Matching model checkpoints and chat templates.
- Deterministic generation settings.
- Consistent response parsing and normalization.
- Identical semantic encoder checkpoints.
- Disjoint evaluation and calibration records.
- Group-aware statistical resampling.

Raw responses, normalized records, sensitivity scores, and reference-based quality measurements should be retained separately to allow independent verification of the evaluation stages.


## Repository

This experimental revision is part of the PromptStressLab project:

https://github.com/cataug/PromptStressLab

The extended evaluation focuses on quality monitoring following prompt modifications, rather than prompt optimization or the construction of a universally optimal sensitivity measure.
