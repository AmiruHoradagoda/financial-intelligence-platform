# Data Factory stages

The original [`../01_data_factory.ipynb`](../01_data_factory.ipynb) remains the  
unchanged legacy reference. Keep it for the final assignment until the required  
submission format is confirmed. The unrelated fine-tuning, RAG, and evaluation  
notebooks are not part of this refactor.

| Order | Notebook | Required inputs | Outputs on explicit opt-in |
| --- | --- | --- | --- |
| 1 | [Document processing](01_document_processing.ipynb) | `data/raw/2024-Annual-Report.pdf`; existing processed artifacts for default inspection | `pages.jsonl`, `cleaned_pages.jsonl`, `metadata.jsonl`, `chunks.jsonl` under `data/processed/` |
| 2 | [Question generation](02_question_generation.ipynb) | `data/processed/chunks.jsonl` | `full_generation/questions.jsonl`, `full_generation/failed_questions.jsonl` |
| 3 | [Answer generation](03_answer_generation.ipynb) | Saved chunks and `full_generation/questions.jsonl` | `full_generation/qa_pairs.jsonl`, `full_generation/failed_answers.jsonl` |
| 4 | [Dataset preparation](04_dataset_preparation.ipynb) | Saved chunks, final questions, final Q/A pairs | Quality charts, validated/train/golden files, warning and FAIL sidecars, statistics |

All `full_generation/` paths above are relative to `data/processed/`.  
The generated dataset already exists. You can run stage 4 immediately to inspect  
it; there is no need to regenerate earlier stages.

## Environment and execution

Use the project's configured `.venv` Python kernel. The package must be installed  
in that environment, so paths resolve from `utils/config.py` regardless of the  
notebook working directory. From the repository root, if necessary:

```
uv pip install --python .venv\Scripts\python.exe --no-deps -e .
```

This command only registers the existing project; it does not install missing  
dependencies. Use the already configured project environment. Select that  
interpreter in your notebook editor, restart the kernel, and run cells top to  
bottom. Each notebook includes its own imports and loads inputs from disk.  
Missing required artifacts produce an actionable error rather than starting  
generation automatically.

Default execution only reads artifacts and displays reports. No LLM client is  
created, API request made, checkpoint written, or active DLQ reconciled with all  
flags left at `False`. Source table inspection is separately optional and  
read-only. Restart the kernel after Python implementation changes or changes to  
`.env`; no repeated module reloads are required. Never print API keys.

## Explicit generation and resume

*   Document processing: `RUN_DOCUMENT_PROCESSING=True` rebuilds and exports source  
    artifacts using the existing algorithms. Existing Q/A records refer to their  
    chunk IDs and source content, so leave this disabled for the generated dataset.  
    `RUN_METADATA_EXTRACTION=True` permits metadata extraction only when the saved  
    metadata file is absent. Both are disabled by default.
*   Questions: `RUN_LLM_TESTS=True` enables optional API checks;  
    `RUN_PILOT=True` generates inspection-only pilot results in memory.  
    `RUN_GENERATION=True` selects incomplete or invalid saved question batches,  
    limited by `BATCH_SIZE`, and calls the existing question pipeline. It requires  
    exactly 10 valid questions and the expected IDs per chunk.
*   Answers: `RUN_PILOT=True` generates sample answers in memory.  
    `RUN_GENERATION=True` selects incomplete or invalid answer batches only where  
    complete valid questions already exist. It never regenerates questions.
*   To resume, restart the appropriate notebook, retain the checkpoint files, and  
    enable the relevant generation flag. Completed valid batches are skipped;  
    smaller batch sizes allow controlled runs. Keep `RUN_GENERATION=False` when  
    only inspecting completion.

The last cell in each generation notebook sorts its saved checkpoint by numeric  
chunk ID and question number. It saves automatically when `RUN_GENERATION` or  
`RUN_RECOVERY` is enabled. To sort an existing checkpoint separately, set  
`RUN_SORT_CHECKPOINT=True` in the main execution configuration cell, run that
configuration cell, then run the final sorting cell. The flag defaults to
`False` alongside the other execution controls and is not reset in the sorting
cell. With all flags disabled, it only  
previews the order. Sorting preserves every record field and changes row order  
only; the save uses the shared atomic JSONL writer.

Generation uses the configured models without changing them. Every opt-in cell  
closes its LLM client in `finally`. API checks, pilots, generation, and recovery  
can consume API quota when enabled.

## Recovery and checkpoint behavior

Leave `RUN_RECOVERY=False` for read-only failure inspection. Set it to `True` in  
stage 2 or 3 only when you explicitly want to reconcile the active failure log  
and retry failures. These operations are implemented in `question_recovery.py`  
and `answer_recovery.py` with explicit paths and parameters.

Recovery deduplicates failure records by chunk ID, retaining the latest record.  
It removes only failures whose saved batches meet the existing completion and  
validation rules. Unknown IDs and unresolved failures are retained. Answer  
recovery also retains failures blocked by missing/invalid questions and checks  
that saved answers match the current question text, category, IDs, and evidence.  
Insufficient-context behavior is unchanged.

API and HTTPX transport interruptions stop recovery gracefully. DLQs are  
reconciled in `finally`, including after a keyboard interruption, so successful  
checkpoints are retained. An interruption report contains only its error type  
and API status code. No credentials or response payloads are displayed.

Only one process/notebook should write a given artifact at a time. The shared  
JSONL writer replaces each checkpoint atomically using a temporary file on the  
same filesystem. Existing successful batches are retained when another batch  
fails validation. Atomicity applies to each file; it is not a transaction across  
all artifacts. Do not delete/reset checkpoints or seed them from pilot files.

## Diagnostics and dataset preparation

Use `DIAGNOSTIC_CHUNK_ID` in the question or answer notebook for optional source,  
question, and failure inspection. The historical hardcoded repairs, repeated  
generation trials, chunk-specific checkpoint replacement, and combined  
question/answer loops remain in the legacy notebook rather than executing in the  
normal stage workflow. No historical correction is applied automatically.

Stage 4 is a visual dataset-quality report followed by a simple preparation and
split workflow. It reuses the unchanged validator and `split_by_chunk` helper.
The notebook contains no LLM review, manual decisions, corrections, approval
steps, semantic checkpoints, or unresolved-review export gate. Reusable review
functions and their tests are preserved outside the notebook.

Run it top to bottom to see summary tables and matplotlib charts for:

1. Dataset counts, expected-ID coverage, duplicate IDs, and missing records.
2. PASS_INITIAL_CHECKS / REVIEW / FAIL counts and percentages.
3. Hard-fact, strategic-summary, and stylistic/creative category counts.
4. Numerical, context-dependent, and duplicate-question warning counts.
5. Question/answer word-count histograms and min/max/mean/median.
6. Q/A pairs per source chunk.
7. Train/golden-test sizes and actual split percentages.
8. Category counts in each partition.

Matplotlib is declared in both dependency files and installed in the project
venv. Use `uv pip install --python .venv\Scripts\python.exe matplotlib` if setting
up an existing environment without it, then select/restart the project kernel.

Stage 4 has one execution switch: **`RUN_EXPORT=False`**. Default execution only
reads the saved inputs, computes metrics, displays plots, and previews the split.
There are no LLM API calls. Set **`RUN_EXPORT=True`** in its setup cell and rerun
from that cell to save:

| Output | Contents |
| --- | --- |
| `data/datasets/validated_qa_pairs.jsonl` | All PASS_INITIAL_CHECKS and REVIEW records, unchanged |
| `data/datasets/train.jsonl` | Training partition |
| `data/datasets/golden_test_set.jsonl` | Held-out partition for later evaluation, never fine-tuning |
| `data/datasets/qa_validation_warnings.jsonl` | Original records with warning details and validation status |
| `data/datasets/excluded_qa_pairs.jsonl` | FAIL records with their original data and validation errors |
| `artifacts/results/dataset_statistics.json` | Counts, coverage, warning/status distributions, lengths, split and source hashes |

REVIEW warnings are documented and **do not block export**. FAIL records are
excluded from the prepared dataset. Missing records, duplicate IDs, incomplete
chunks, or question/answer identity/source alignment failures block export.
Original checkpoints are protected by path checks and SHA-256 comparisons.
Existing differing outputs, including golden-test data, raise an error; identical
outputs are not rewritten. All destinations are preflighted. Writes are atomic
per file, not a transaction across all files. Actual exported-file SHA-256 hashes
are displayed after a successful save.

The seeded split keeps entire chunks together and reserves duplicate-question
chunks for training. It checks chunk IDs, question IDs, normalized exact question
text, and record accounting. The actual split is approximately 80/20; this does
not guarantee matching category proportions. The charts make that comparison
visible.

The current original dataset contains **421 chunks, 4,210 questions, and 4,210
Q/A pairs**, with **4,168 PASS_INITIAL_CHECKS, 42 REVIEW, and zero FAIL**. All 4,210
pairs are retained, with a preview split of **3,370 train / 840 golden-test pairs**
from **337 / 84 chunks**. All four duplicate-question groups stay in training.

These results measure structural/evidence checks, **not semantic or factual
accuracy**. Known quality concerns remain in the unchanged REVIEW records for
this initial experiment; warnings do not establish which claims are correct.
The `validated_qa_pairs.jsonl` filename does not certify semantic correctness.
This notebook does not launch fine-tuning.

## Verification

Last verified: **2026-12-08**. The full pytest suite passed **142 tests**; reusable
review functions and tests are unchanged. `nbformat`, syntax, undefined-name
checks, and fresh-kernel execution from an unrelated temporary directory passed.
API clients and artifact writers were blocked during default execution. Seven
matplotlib figures containing ten chart panels rendered successfully.

Additional checks used temporary output paths to verify the unchanged-record
export and warning sidecar, FAIL exclusion/audit, question-alignment blocking,
missing-record blocking, duplicate-ID blocking, idempotent exports, and protection
of an existing differing golden set. Original dataset and package-file SHA-256
hashes and the `data/` / `artifacts/` file sets remained unchanged. No real API
calls or real artifact exports were performed. Details are in `verification.json`.

The simplified notebook is saved with cleared execution counts and empty outputs
so that stale manual-review results do not appear as current results. Run all
cells to display the current charts. Verification executes in-memory copies and
does not save their outputs to the source notebook.
