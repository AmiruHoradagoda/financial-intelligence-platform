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
| 4 | [Dataset preparation](04_dataset_preparation.ipynb) | Saved chunks, final questions, final Q/A pairs | Review audits, validated dataset, train/golden split, statistics (all opt-in) |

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

Stage 4 retains the existing integrity, coverage, alignment, validation, and
category reports. It now implements semantic inspection, manual decisions,
validated export, a chunk-level train/test split, and reproducibility statistics.
The small helper module `data_factory/dataset_preparation.py` reuses the existing
models, validator, client, and atomic JSONL utilities; generation prompts and
validation algorithms are unchanged.

Run stage 4 top to bottom with its default controls to inspect the dataset.
It displays all flagged records with source context and evidence, plus three
seed-42 examples per category. `INSPECT_QUESTION_ID` displays one complete record.
The review rubric covers facts, financial values and units, reporting periods,
answer relevance and requested format, and evidence support.

The controls cell contains all opt-ins, initially `False`:

| Control | Effect |
| --- | --- |
| `RUN_LLM_REVIEW` | Advisory structured review of the nine sampled records in two batches using `config.ANSWER_MODEL`; consumes API quota |
| `APPLY_MANUAL_REVIEW` | Apply saved and inline `MANUAL_DECISIONS` to in-memory copies |
| `SAVE_REVIEW_ARTIFACTS` | Save decisions and advisory reviews under `artifacts/results/`; requires manual review enabled |
| `RUN_DATASET_EXPORT` | Write `data/datasets/validated_qa_pairs.jsonl` and `excluded_qa_pairs.jsonl` after resolving all flagged issues |
| `RUN_SPLIT_EXPORT` | Export validated records, exclusion audit, `train.jsonl`, and `golden_test_set.jsonl` using configured paths |
| `RUN_STATISTICS_EXPORT` | Save the current report to `artifacts/results/dataset_statistics.json`, including whether export is ready |
| `ALLOW_OVERWRITE_EXPORTS` | Permit replacing differing preparation outputs; original checkpoints remain protected |
| `ALLOW_REPLACE_GOLDEN_TEST` | Separately permit replacing a differing existing golden test set |

After inspecting `problematic_df`, add decisions with a `question_id`, `action`
(`accept`, `correct`, or `exclude`), and a source-based `reason`. For `correct`,
provide a `changes` dictionary containing approved question/answer text and/or
evidence. Examples are beside `MANUAL_DECISIONS` in the notebook. Question
corrections also update the corresponding copied question record. IDs, categories,
and source metadata cannot be edited. Decisions are fingerprinted against the
original record, and stale saved approvals are rejected.

Enable `APPLY_MANUAL_REVIEW`, rerun from the controls cell, and inspect the
revalidation results. Corrected records with remaining inspected warnings need
`approve_remaining_warnings=True`. Structural FAILs cannot be waived. REVIEW
warnings stay in the candidate dataset and block export until explicitly accepted,
corrected, or excluded; they are never automatic exclusions. Enable
`SAVE_REVIEW_ARTIFACTS` to retain decisions in
`artifacts/results/dataset_review_decisions.jsonl` and advisory results in
`semantic_review.jsonl`. Exclusion exports include the original records and reasons.
The original question and Q/A checkpoints are never rewritten.

The seed-42 split reserves every chunk involved in an exact normalized duplicate
question for training, then selects roughly 20% of all eligible chunks from the
remaining chunks for testing. It checks chunk IDs, question IDs, duplicate question
text, and record accounting. No records are dropped to remove overlap. The split
is only a preview until review issues are resolved. Existing identical outputs
are left untouched; differing outputs require explicit replacement flags. Writes
are atomic per file, not a transaction across all output files. Keep the golden
test set for evaluation only; never use it for fine-tuning.

Statistics distinguish candidates, approved records, and existing exported files.
They include review coverage, lengths, categories, split ratios, and file hashes.
Configured model names describe the current environment; historical per-record
generation models were not saved and cannot be reconstructed from these records.
A sample or advisory LLM review does not establish correctness of the entire dataset.

## Verification

Last verified: **2026-12-08**, after implementing the remaining preparation stages.
The earlier safe-default and insufficient-context fixes remain in place.

Tests use mocked clients and temporary files. Notebook format, syntax,
undefined-name checks, fresh-kernel default execution, and artifact hash results
are recorded in `verification.json`. No real generation, recovery, or semantic
review was run. All existing data files, the legacy notebook, generation prompts,
and the validation algorithm were protected with before/after SHA-256 checks.

The insufficient-context tests now match the existing bounded retry behavior:
a grounded response after an insufficient-context response succeeds, while
persistent insufficient context exhausts the configured attempt count and raises
`RuntimeError`. A separate recovery test verifies that fabricated evidence is
still rejected before a later grounded answer is accepted. Generation code,
prompts, and grounding rules are unchanged.

The full suite passed **142 tests**, including 28 preparation tests and all
existing pipeline and recovery tests. All four notebooks passed `nbformat`, syntax, undefined-name, execution
control, and fresh-kernel safe-default checks from unrelated working directories.
Verification blocks API clients, generation/recovery entry points, and artifact
writers; all dataset files are also checked with before/after SHA-256 hashes.

Stages 1-3 retain empty outputs and cleared execution counts. Stage 4 preserves
its seven existing output blocks and their execution counts; the new preparation
cells have empty outputs and no execution counts. Verification runs in-memory
copies and saves no new runtime outputs to the source notebooks.

The current read-only result is **4,210 pairs across 421 chunks**, with **4,168
PASS_INITIAL_CHECKS, 42 REVIEW, and zero FAIL**. Nine category samples are selected;
none have been semantically reviewed by this implementation run. No human decisions
were invented. Export remains blocked by the 42 unresolved records. The preview
split contains **3,370 training / 840 golden-test records** from **337 / 84 chunks**;
four duplicate-question groups are kept wholly within training. No prepared dataset,
review audit, or statistics file was written during verification.

Optional API review was tested only with mocks. Manual decisions and exports were
tested on temporary fixture data, including correction consistency, stale approval
rejection, unresolved warnings, source protection, duplicate isolation, golden-test
protection, and valid JSON statistics. Real financial claims still require review.
