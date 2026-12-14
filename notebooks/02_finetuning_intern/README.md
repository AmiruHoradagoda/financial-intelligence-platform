# Intern fine-tuning

Self-contained Colab notebooks, training data, and artifacts for fine-tuning  
`meta-llama/Llama-3.1-8B-Instruct` with 4-bit NF4 quantization and LoRA.

## Notebooks

Run the notebooks in order. Each has its configuration and paths near the top.

| Notebook | Purpose | GPU required |
| --- | --- | --- |
| [01\_dataset\_preparation.ipynb](01_dataset_preparation.ipynb) | Verify data, format prompt/completion records, inspect token lengths, and optionally create a validation split | No |
| [02\_qlora\_training.ipynb](02_qlora_training.ipynb) | Configure LoRA, train or resume one experiment, and save adapters/checkpoints/metrics | Yes |
| [03\_training\_analysis.ipynb](03_training_analysis.ipynb) | Read saved metrics and plot loss, gradients, token accuracy, validation loss, and memory | No |
| [04\_inference\_and\_diagnostics.ipynb](04_inference_and_diagnostics.ipynb) | Reload an adapter and compare base/fine-tuned answers on diagnostic questions | Yes |

## Files and directories

| Path | Purpose |
| --- | --- |
| [data/datasets/train.jsonl](data/datasets/train.jsonl) | Unchanged 3,370-record training partition from the Data Factory |
| [data/prepared/run\_02/](data/prepared/run_02/) | Formatted training/validation records, tokenizer, and preparation manifest; 3,030 training / 340 validation records |
| [artifacts/adapters/](artifacts/adapters/) | Saved LoRA adapters and tokenizers, separated by run name |
| [artifacts/checkpoints/](artifacts/checkpoints/) | Trainer checkpoints, including optimizer/scheduler state for resuming |
| [artifacts/results/](artifacts/results/) | Experiment configuration, metrics, training history, diagnostic answers, and import provenance |
| [artifacts/plots/](artifacts/plots/) | Training, validation, memory, and latency charts |
| [requirements.txt](requirements.txt) | Training dependencies pinned to the original notebook's stack |
| [verification.json](verification.json) | Implementation checks and their limitations; not a model-accuracy score |
| [.gitignore](.gitignore) | Excludes generated run outputs from Git |
| [MODEL\_PERFORMANCE.md](MODEL_PERFORMANCE.md) | Essential results, sample answers, validity assessments, and conclusion |

`run_01` and `run_02` artifacts are available. Each run's results folder contains  
`IMPORTED_RUN.md` and `artifact_import.json` describing its imported files and hashes.  
The executed run\_02 Colab notebooks are preserved in  
[executed\_notebooks/](artifacts/results/run_02/executed_notebooks/); working templates  
remain separate. Artifact directories are created automatically when notebooks save outputs.

## Colab usage

1.  Upload the entire folder to `MyDrive/02_finetuning_intern`.
2.  Open the required notebook and confirm  
    `PROJECT_ROOT = Path("/content/drive/MyDrive/02_finetuning_intern")`.
3.  Set `RUN_NAME` to select the experiment. Use a new name for fresh training;  
    set `PREPARATION_RUN_NAME` in notebook 02 to an existing prepared-data run.
4.  Enable `HF_TOKEN` in Colab Secrets for notebooks 01, 02, and 04. Run cells top  
    to bottom; use a fresh GPU runtime before notebook 04.

For existing results, select `RUN_NAME="run_01"` or `RUN_NAME="run_02"` in notebooks  
03/04. The imported run\_01 has no prepared SFT export; run\_02 includes one.  
Resume an interrupted run only with matching prepared data and  
`RESUME_TRAINING=True`. `NUM_EPOCHS` is the total target, not additional epochs.  
Existing run artifacts are protected against accidental overwrites.

The golden test set remains outside this folder for final evaluation. Diagnostic  
answers and training loss do not establish held-out factual accuracy.