# Data Factory — Operation Ledger-Mind

The Data Factory converts the [Uber 2024 Annual Report](../../data/raw/2024-Annual-Report.pdf) into a structured Q/A dataset for supervised fine-tuning and RAG evaluation.

## 1\. Workflow

| Notebook | Responsibility |
| --- | --- |
| [01\_document\_processing](01_document_processing.ipynb) | PDF extraction, cleaning, metadata extraction and 1,500-character chunking |
| [02\_question\_generation](02_question_generation.ipynb) | Generate 10 grounded questions per chunk |
| [03\_answer\_generation](03_answer_generation.ipynb) | Generate source-grounded answers |
| [04\_dataset\_preparation](04_dataset_preparation.ipynb) | Quality analysis, visualization and train/test split |

## 2\. Execution

Use the project's `.venv` Python kernel and run notebooks in order.

All write and API execution flags are disabled by default.

| Flag | Purpose |
| --- | --- |
| `RUN_DOCUMENT_PROCESSING` | Rebuild document artifacts |
| `RUN_PILOT` | Test generation on a small sample |
| `RUN_GENERATION` | Generate missing question or answer batches |
| `RUN_RECOVERY` | Retry unresolved failed batches |
| `RUN_SORT_CHECKPOINT` | Sort saved records |
| `RUN_EXPORT` | Export prepared datasets |

Existing checkpoints support resumable generation. Completed valid batches are skipped.

For an already generated dataset, run [notebook 04](04_dataset_preparation.ipynb) directly with `RUN_EXPORT=True` to export the final datasets.

## 3\. Dataset Overview

| Metric | Result | Meaning |
| --- | --- | --- |
| [Source chunks](../../data/processed/chunks.jsonl) | 421 | Number of document segments |
| Chunk size | 1,500 characters | Maximum source context per chunk |
| Questions per chunk | 10 | Target generation density |
| [Generated questions](../../data/processed/full_generation/questions.jsonl) | 4,210 | Total generated questions |
| [Q/A pairs](../../data/processed/full_generation/qa_pairs.jsonl) | 4,210 | Total question-answer records |
| Chunk coverage | 100% | All expected chunks have complete batches |
| Missing records | 0 | All expected record IDs exist |
| Duplicate IDs | 0 | Every record has a unique identifier |

## 4\. Dataset Quality Metrics

### Validation Status

| Status | Count | Percentage | Meaning |
| --- | --- | --- | --- |
| PASS\_INITIAL\_CHECKS | 4,168 | 99.00% | Passed deterministic validation |
| REVIEW | 42 | 1.00% | Contains potential quality concerns |
| FAIL | 0 | 0.00% | Failed mandatory validation checks |

[Validation](../../src/financial_intelligence/data_factory/dataset_validator.py) covers record integrity, question-answer alignment, source metadata, evidence grounding and numerical screening.

### Warning Distribution

| Warning | Count | Meaning |
| --- | --- | --- |
| Unverified numerical values | 25 | Answer contains numbers not detected in the source or permitted metadata |
| Context-dependent questions | 8 | Question may require surrounding context |
| Duplicate question text | 9 | Identical normalized questions occur multiple times |

Warnings indicate potential problems, not confirmed errors.

### Question Category Distribution

| Category | Count | Percentage |
| --- | --- | --- |
| Hard facts | 1,693 | 40.21% |
| Strategic summaries | 1,260 | 29.93% |
| Stylistic/creative | 1,257 | 29.86% |

Category distribution measures dataset diversity across factual recall, contextual synthesis and stylistic response generation.

### Question and Answer Length

| Metric (words) | Question | Answer |
| --- | --- | --- |
| Minimum | 8 | 5 |
| Maximum | 43 | 234 |
| Mean | 21.95 | 38.88 |
| Median | 22 | 35 |

Length statistics help understand response complexity and inform training sequence-length selection. Actual token lengths are measured during fine-tuning.

## 5\. Dataset Preparation

Retain PASS\_INITIAL\_CHECKS and REVIEW records.

Exclude FAIL records and preserve their validation errors.

Preserve warnings separately for future analysis.

Keep [original generation checkpoints](../../data/processed/full_generation/) unchanged.

## 6\. Train/Test Split

The dataset is split by source chunk using random seed `42`.

| Metric | Training | Golden Test |
| --- | --- | --- |
| Q/A pairs | 3,370 | 840 |
| Source chunks | 337 | 84 |
| Percentage | 80.05% | 19.95% |
| Hard facts | 1,354 | 339 |
| Strategic summaries | 1,010 | 250 |
| Stylistic/creative | 1,006 | 251 |

[Chunk-level splitting](../../src/financial_intelligence/data_factory/dataset_preparation.py) prevents shared source chunks between partitions. Exact duplicate-question groups are reserved for training to reduce evaluation leakage.

The golden test set is reserved exclusively for evaluation.

## 7\. Output Artifacts

[data/datasets/](../../data/datasets/)

*   [validated\_qa\_pairs.jsonl](../../data/datasets/validated_qa_pairs.jsonl)
*   [train.jsonl](../../data/datasets/train.jsonl)
*   [golden\_test\_set.jsonl](../../data/datasets/golden_test_set.jsonl)
*   [qa\_validation\_warnings.jsonl](../../data/datasets/qa_validation_warnings.jsonl)
*   [excluded\_qa\_pairs.jsonl](../../data/datasets/excluded_qa_pairs.jsonl)

[artifacts/results/](../../artifacts/results/)

*   [dataset\_statistics.json](../../artifacts/results/dataset_statistics.json)

SHA-256 hashes support artifact integrity and reproducibility.

## 8\. Verification and Limitations

[Unit tests](../../tests/): 142/142 passed (reported).

Dataset integrity checks: 13/13 passed.

No shared chunk IDs or exact normalized questions across partitions.

No additional LLM calls during dataset preparation.

The 99% structural validation pass rate does not represent semantic or factual accuracy. REVIEW records are retained for the initial experiment, and semantic leakage through paraphrased or repeated facts remains possible.

See [verification.json](verification.json) for detailed verification results.