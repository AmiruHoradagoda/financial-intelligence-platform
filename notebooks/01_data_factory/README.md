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
| 4 | [Dataset preparation](04_dataset_preparation.ipynb) | Saved chunks, final questions, final Q/A pairs | Read-only integrity, coverage, and validation reports |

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

Stage 4 retains the existing final Dataset Quality Assurance implementation:  
expected IDs, duplicates, per-chunk coverage, question/answer alignment, existing  
validation, FAIL/REVIEW inspection, and category statistics. It makes no API calls.  
Structural validation does not replace semantic review.

Markdown-only placeholders identify future semantic review, manual corrections,  
validated export, a chunk-level 80/20 split, and reproducibility metadata. Those  
stages are not implemented. Future path constants in `config.py` do not create  
any files.

## Verification

Recovery tests use temporary files and mocked generation only. Notebook format,  
undefined-name checks, fresh-kernel default execution, and artifact hash results  
are recorded in `verification.json`. No real generation or recovery is run as  
part of this refactor. The legacy notebook and existing data artifacts are  
checked byte for byte against pre-refactor SHA-256 hashes.

The insufficient-context tests now match the existing bounded retry behavior:
a grounded response after an insufficient-context response succeeds, while
persistent insufficient context exhausts the configured attempt count and raises
`RuntimeError`. A separate recovery test verifies that fabricated evidence is
still rejected before a later grounded answer is accepted. Generation code,
prompts, and grounding rules are unchanged.

The final full suite passed **114 tests**, including all pipeline and recovery
tests. All four notebooks passed `nbformat`, syntax, undefined-name, execution
control, and fresh-kernel safe-default checks from unrelated working directories.
Verification blocks API clients, generation/recovery entry points, and artifact
writers; all dataset files are also checked with before/after SHA-256 hashes.

The notebook files are saved with **empty outputs and cleared execution counts**.
Verification executes in-memory copies and does not save their runtime outputs.
Optional generation, recovery, and document rebuilding were not exercised against
real artifacts; their focused tests use mocked clients and temporary files.
