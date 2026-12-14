"""Check portable notebook boundaries without downloads, Colab access, or GPU training."""

import ast
import hashlib
import json
import sys
import types
from pathlib import Path

import nbformat
import pandas as pd
import pytest

PACKAGE = Path(__file__).resolve().parents[1] / "notebooks/02_finetuning_intern"
NOTEBOOKS = [
    "01_dataset_preparation.ipynb",
    "02_qlora_training.ipynb",
    "03_training_analysis.ipynb",
    "04_inference_and_diagnostics.ipynb",
]


def tagged(filename, tag):
    notebook = nbformat.read(PACKAGE / filename, 4)
    return next(
        cell.source for cell in notebook.cells if tag in cell.metadata.get("tags", [])
    )


def configuration(filename, root, run_name="run_01"):
    source = tagged(filename, "parameters")
    source = source.replace(
        '"/content/drive/MyDrive/02_finetuning_intern"', repr(root.as_posix())
    )
    source = source.replace('RUN_NAME = "run_01"', f"RUN_NAME = {run_name!r}", 1)
    namespace = {}
    exec(source, namespace)
    return namespace


@pytest.mark.parametrize("filename", NOTEBOOKS)
def test_notebook_configuration_keeps_run_artifacts_inside_uploaded_folder(
    filename, tmp_path
):
    namespace = configuration(filename, tmp_path, "experiment_three_epochs")
    for key in ("ADAPTER_DIR", "CHECKPOINT_DIR", "RESULTS_DIR", "PLOTS_DIR"):
        assert namespace[key].is_relative_to(tmp_path / "artifacts")
        assert namespace[key].name == "experiment_three_epochs"
    assert namespace["TRAIN_PATH"] == tmp_path / "data/datasets/train.jsonl"


def test_stage_notebooks_have_no_repeated_training_or_source_package_dependency():
    for filename in NOTEBOOKS:
        notebook = nbformat.read(PACKAGE / filename, 4)
        nbformat.validate(notebook)
        assert all(
            not c.outputs and c.execution_count is None
            for c in notebook.cells
            if c.cell_type == "code"
        )
        source = "\n\n".join(c.source for c in notebook.cells if c.cell_type == "code")
        tree = ast.parse(source)
        assert "financial_intelligence" not in source
        assert "intern_run_02" not in source
        training_calls = [
            node
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and isinstance(node.func.value, ast.Name)
            and node.func.value.id == "trainer"
            and node.func.attr == "train"
        ]
        assert len(training_calls) == (1 if filename == NOTEBOOKS[1] else 0)


class SelectableRows(list):
    """The only Dataset operation needed for the pure partition/save cells."""

    def select(self, indices):
        return SelectableRows(self[index] for index in indices)


def format_function(system_prompt):
    tree = ast.parse(tagged(NOTEBOOKS[0], "format_dataset"))
    function = next(
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name == "format_training_record"
    )
    namespace = {"SYSTEM_PROMPT": system_prompt}
    exec(
        compile(
            ast.Module(body=[function], type_ignores=[]), "notebook-format", "exec"
        ),
        namespace,
    )
    return namespace["format_training_record"]


@pytest.fixture
def prepared(tmp_path):
    import random
    from collections import Counter

    namespace = configuration(NOTEBOOKS[0], tmp_path)
    records = [
        {
            "question_id": f"chunk_{chunk}_q{index}",
            "chunk_id": f"chunk_{chunk}",
            "question": f"What is the result for topic {chunk}-{index}?",
            "answer": "The recorded result is supported.",
        }
        for chunk in range(10)
        for index in range(2)
    ]
    namespace["TRAIN_PATH"].parent.mkdir(parents=True)
    namespace["TRAIN_PATH"].write_text(
        "\n".join(json.dumps(row) for row in records) + "\n", encoding="utf-8"
    )
    formatter = format_function(namespace["SYSTEM_PROMPT"])
    sft = SelectableRows(formatter(row) for row in records)
    namespace.update(
        train_dataset=records,
        sft_dataset=sft,
        Counter=Counter,
        random=random,
        hashlib=hashlib,
        json=json,
        VALIDATION_RATIO=0.1,
        token_length_df=pd.DataFrame({"total_tokens": [130] * len(records)}),
        longest_sequence=130,
        MAX_SEQ_LENGTH=256,
        actual_sha256=hashlib.sha256(namespace["TRAIN_PATH"].read_bytes()).hexdigest(),
    )

    class TokenizerFixture:
        def save_pretrained(self, folder):
            path = Path(folder)
            path.mkdir(parents=True)
            (path / "tokenizer_config.json").write_text("{}")

    namespace["tokenizer"] = TokenizerFixture()
    exec(tagged(NOTEBOOKS[0], "partition_dataset"), namespace)
    exec(tagged(NOTEBOOKS[0], "save_preparation"), namespace)
    return namespace


def test_preparation_round_trip_and_hash_verification(prepared, tmp_path):
    namespace = configuration(NOTEBOOKS[1], tmp_path)
    exec(tagged(NOTEBOOKS[1], "verify_preparation"), namespace)
    assert namespace["preparation"]["training_records"] == 18
    assert namespace["preparation"]["validation_records"] == 2
    assert namespace["MAX_SEQ_LENGTH"] == 256
    manifest = namespace["preparation"]
    assert not set(manifest["training_chunks"]) & set(manifest["validation_chunks"])
    for name, count in [("sft_train.jsonl", 18), ("sft_validation.jsonl", 2)]:
        rows = [
            json.loads(line)
            for line in (prepared["PREPARED_DIR"] / name)
            .read_text(encoding="utf-8")
            .splitlines()
        ]
        assert len(rows) == count
        assert set(rows[0]) == {"prompt", "completion"}
        assert [message["role"] for message in rows[0]["prompt"]] == ["system", "user"]
        assert rows[0]["completion"][0]["role"] == "assistant"


def test_preparation_cannot_overwrite_saved_or_imported_run_reports(prepared):
    report = prepared["RESULTS_DIR"] / "training_data_statistics.json"
    before = report.read_bytes()
    with pytest.raises(FileExistsError, match="refusing to overwrite"):
        exec(tagged(NOTEBOOKS[0], "save_preparation"), prepared)
    assert report.read_bytes() == before


def test_modified_prepared_records_are_rejected_before_model_loading(
    prepared, tmp_path
):
    (prepared["PREPARED_DIR"] / "sft_train.jsonl").write_text("{}\n", encoding="utf-8")
    namespace = configuration(NOTEBOOKS[1], tmp_path)
    with pytest.raises(AssertionError, match="Prepared data changed"):
        exec(tagged(NOTEBOOKS[1], "verify_preparation"), namespace)


def test_shorter_sequence_length_cannot_silently_truncate_prepared_answers(
    prepared, tmp_path
):
    namespace = configuration(NOTEBOOKS[1], tmp_path)
    namespace["MAX_SEQ_LENGTH"] = 64
    with pytest.raises(AssertionError, match="truncate"):
        exec(tagged(NOTEBOOKS[1], "verify_preparation"), namespace)


def test_optional_validation_keeps_duplicate_questions_in_training(prepared):
    namespace = dict(prepared)
    namespace["train_dataset"][2]["question"] = namespace["train_dataset"][0][
        "question"
    ]
    exec(tagged(NOTEBOOKS[0], "partition_dataset"), namespace)
    assert 0 in namespace["training_indices"] and 2 in namespace["training_indices"]
    assert not {
        namespace["normalized_questions"][i] for i in namespace["training_indices"]
    } & {namespace["normalized_questions"][i] for i in namespace["validation_indices"]}
    assert (
        len(namespace["training_indices"]) + len(namespace["validation_indices"]) == 20
    )
    expected_validation = namespace["validation_indices"]
    exec(tagged(NOTEBOOKS[0], "partition_dataset"), namespace)
    assert namespace["validation_indices"] == expected_validation
    namespace["VALIDATION_RATIO"] = 0.0
    exec(tagged(NOTEBOOKS[0], "partition_dataset"), namespace)
    assert (
        len(namespace["training_indices"]) == 20 and not namespace["validation_indices"]
    )


def test_unsplittable_duplicates_do_not_leak_into_validation(prepared):
    for record in prepared["train_dataset"]:
        record["question"] = "Exactly the same question"
    with pytest.raises(ValueError, match="independent chunks"):
        exec(tagged(NOTEBOOKS[0], "partition_dataset"), prepared)


def test_formatting_preserves_source_and_masks_separate_completion():
    record = {"question": "  A question?  ", "answer": "  An answer.  "}
    formatted = format_function("System instruction")(record)
    assert record == {"question": "  A question?  ", "answer": "  An answer.  "}
    assert formatted["prompt"] == [
        {"role": "system", "content": "System instruction"},
        {"role": "user", "content": "A question?"},
    ]
    assert formatted["completion"] == [{"role": "assistant", "content": "An answer."}]


def fake_checkpoints(monkeypatch):
    module = types.ModuleType("transformers.trainer_utils")

    def last_checkpoint(folder):
        paths = sorted(Path(folder).glob("checkpoint-*"))
        return str(paths[-1]) if paths else None

    module.get_last_checkpoint = last_checkpoint
    monkeypatch.setitem(sys.modules, "transformers.trainer_utils", module)


def test_new_run_does_not_overwrite_completed_training(prepared, tmp_path, monkeypatch):
    fake_checkpoints(monkeypatch)
    namespace = configuration(NOTEBOOKS[1], tmp_path)
    namespace["json"] = json
    path = namespace["RESULTS_DIR"] / "training_metrics.json"
    path.write_text('{"saved": true}', encoding="utf-8")
    before = path.read_bytes()
    with pytest.raises(FileExistsError, match="already has training artifacts"):
        exec(tagged(NOTEBOOKS[1], "resume_guard"), namespace)
    assert path.read_bytes() == before


def test_explicit_resume_requires_a_checkpoint(prepared, tmp_path, monkeypatch):
    fake_checkpoints(monkeypatch)
    namespace = configuration(NOTEBOOKS[1], tmp_path)
    namespace.update(json=json, RESUME_TRAINING=True)
    with pytest.raises(FileNotFoundError, match="No checkpoint"):
        exec(tagged(NOTEBOOKS[1], "resume_guard"), namespace)


def test_resuming_changed_adapter_configuration_is_rejected(
    prepared, tmp_path, monkeypatch
):
    fake_checkpoints(monkeypatch)
    namespace = configuration(NOTEBOOKS[1], tmp_path)
    namespace.update(json=json, RESUME_TRAINING=True)
    exec(tagged(NOTEBOOKS[1], "verify_preparation"), namespace)
    checkpoint = namespace["CHECKPOINT_DIR"] / "checkpoint-100"
    checkpoint.mkdir(parents=True)
    manifest = {
        "model_id": namespace["MODEL_ID"],
        "training_dataset_sha256": namespace["preparation"]["training_dataset_sha256"],
        "prepared_sha256": namespace["preparation"]["prepared_sha256"],
        "max_sequence_length": namespace["MAX_SEQ_LENGTH"],
        "lora_rank": 8,
    }
    (namespace["RESULTS_DIR"] / "experiment_config.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="lora_rank"):
        exec(tagged(NOTEBOOKS[1], "resume_guard"), namespace)


def test_matching_checkpoint_can_resume_with_a_larger_total_epoch_target(
    prepared, tmp_path, monkeypatch
):
    fake_checkpoints(monkeypatch)
    namespace = configuration(NOTEBOOKS[1], tmp_path)
    namespace.update(json=json, RESUME_TRAINING=True, NUM_EPOCHS=3)
    exec(tagged(NOTEBOOKS[1], "verify_preparation"), namespace)
    checkpoint = namespace["CHECKPOINT_DIR"] / "checkpoint-100"
    checkpoint.mkdir(parents=True)
    manifest = {
        "model_id": namespace["MODEL_ID"],
        "training_dataset_sha256": namespace["preparation"]["training_dataset_sha256"],
        "prepared_sha256": namespace["preparation"]["prepared_sha256"],
        "max_sequence_length": namespace["MAX_SEQ_LENGTH"],
        "lora_rank": namespace["LORA_RANK"],
        "lora_alpha": namespace["LORA_ALPHA"],
        "lora_dropout": namespace["LORA_DROPOUT"],
        "target_modules": namespace["TARGET_MODULES"],
        "batch_size": namespace["BATCH_SIZE"],
        "gradient_accumulation_steps": namespace["GRADIENT_ACCUMULATION_STEPS"],
        "maximum_epochs": 1,
    }
    (namespace["RESULTS_DIR"] / "experiment_config.json").write_text(
        json.dumps(manifest), encoding="utf-8"
    )
    exec(tagged(NOTEBOOKS[1], "resume_guard"), namespace)
    assert namespace["last_checkpoint"] == str(checkpoint)
    assert namespace["NUM_EPOCHS"] == 3


@pytest.mark.parametrize("with_validation", [False, True])
def test_top_level_epochs_and_run_paths_reach_the_single_trainer(
    prepared, tmp_path, monkeypatch, with_validation
):
    namespace = configuration(NOTEBOOKS[1], tmp_path, "run_three_epochs")
    namespace.update(json=json, NUM_EPOCHS=3, MIN_TRAINING_STEPS=0)
    exec(tagged(NOTEBOOKS[1], "verify_preparation"), namespace)
    created = []

    class ConfigFixture(types.SimpleNamespace):
        def to_json_string(self):
            return json.dumps(vars(self))

    def trainer_fixture(**kwargs):
        created.append(kwargs)
        return types.SimpleNamespace(**kwargs)

    trl = types.ModuleType("trl")
    trl.SFTConfig = ConfigFixture
    trl.SFTTrainer = trainer_fixture
    transformers = types.ModuleType("transformers")
    transformers.EarlyStoppingCallback = lambda **kwargs: kwargs
    monkeypatch.setitem(sys.modules, "trl", trl)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    namespace["RESULTS_DIR"].mkdir(parents=True)
    namespace.update(
        TRAINING_OUTPUT_DIR=namespace["CHECKPOINT_DIR"],
        sft_dataset=prepared["sft_train_dataset"],
        sft_validation_dataset=prepared["sft_validation_dataset"]
        if with_validation
        else None,
        torch=types.SimpleNamespace(cuda=types.SimpleNamespace(device_count=lambda: 1)),
        model=object(),
        tokenizer=object(),
        trainable_params=128,
        trainable_percentage=0.1,
        last_checkpoint=None,
        display=lambda value: None,
        EARLY_STOPPING_PATIENCE=1 if with_validation else None,
    )
    exec(tagged(NOTEBOOKS[1], "configure_trainer"), namespace)
    assert len(created) == 1
    args = created[0]["args"]
    assert args.num_train_epochs == 3
    assert args.output_dir == str(tmp_path / "artifacts/checkpoints/run_three_epochs")
    assert args.completion_only_loss is True and args.packing is False
    assert args.eval_strategy == ("epoch" if with_validation else "no")
    assert args.save_strategy == ("epoch" if with_validation else "steps")
    assert args.load_best_model_at_end == with_validation
    assert bool(created[0]["callbacks"]) == with_validation
    saved = json.loads(
        (namespace["RESULTS_DIR"] / "experiment_config.json").read_text()
    )
    assert saved["run_name"] == "run_three_epochs" and saved["maximum_epochs"] == 3


def test_analysis_executes_from_saved_artifacts_without_a_gpu(tmp_path, monkeypatch):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda: plt.close("all"))
    namespace = configuration(NOTEBOOKS[2], tmp_path)
    results = namespace["RESULTS_DIR"]
    results.mkdir(parents=True)
    fixtures = {
        "experiment_config.json": {"run_name": "run_01", "max_grad_norm": 1.0},
        "training_history.json": [
            {
                "step": 10,
                "loss": 1.2,
                "learning_rate": 0.0002,
                "grad_norm": 0.4,
                "mean_token_accuracy": 0.7,
            },
            {
                "step": 120,
                "loss": 0.8,
                "learning_rate": 0.0001,
                "grad_norm": 0.2,
                "mean_token_accuracy": 0.8,
            },
            {"step": 120, "epoch": 1, "eval_loss": 0.9},
        ],
        "training_metrics.json": {
            "model_id": "fixture",
            "training_records": 20,
            "global_steps": 120,
            "minimum_training_steps": 100,
            "epochs": 1,
            "train_loss": 1.0,
            "session_peak_gpu_memory_gib": 4.0,
            "session_training_seconds": 120,
        },
        "base_model_statistics.json": {"memory_after_loading": {"allocated_gib": 2.0}},
        "lora_statistics.json": {
            "trainable_parameters": 100,
            "trainable_percentage": 0.1,
            "memory_after_lora": {"allocated_gib": 3.0},
        },
    }
    for name, value in fixtures.items():
        (results / name).write_text(json.dumps(value), encoding="utf-8")
    notebook = nbformat.read(PACKAGE / NOTEBOOKS[2], 4)
    for cell in notebook.cells:
        if cell.cell_type != "code" or set(cell.metadata.get("tags", [])) & {
            "parameters",
            "colab_mount",
        }:
            continue
        assert "import torch" not in cell.source
        exec(cell.source, namespace)
    report = json.loads((results / "training_analysis.json").read_text())
    assert report["completed_steps"] == 120 and report["minimum_training_steps_met"]
    assert report["finite_logged_losses"]
    assert (namespace["PLOTS_DIR"] / "training_loss.png").is_file()
    assert (namespace["PLOTS_DIR"] / "validation_loss.png").is_file()


def test_inference_verifies_selected_adapter_dimensions_instead_of_fixed_rank(tmp_path):
    namespace = configuration(NOTEBOOKS[3], tmp_path)
    namespace["ADAPTER_DIR"].mkdir(parents=True)
    namespace.update(
        json=json,
        display=lambda value: None,
        MODEL_ID="fixture",
        experiment_config={
            "lora_rank": 8,
            "lora_alpha": 16,
            "target_modules": ["q_proj", "v_proj"],
        },
    )
    adapter = {
        "base_model_name_or_path": "fixture",
        "r": 8,
        "lora_alpha": 16,
        "target_modules": ["q_proj", "v_proj"],
    }
    path = namespace["ADAPTER_DIR"] / "adapter_config.json"
    path.write_text(json.dumps(adapter), encoding="utf-8")
    exec(tagged(NOTEBOOKS[3], "verify_adapter_config"), namespace)
    adapter["r"] = 16
    path.write_text(json.dumps(adapter), encoding="utf-8")
    with pytest.raises(AssertionError):
        exec(tagged(NOTEBOOKS[3], "verify_adapter_config"), namespace)


def test_packaged_training_data_matches_the_original_export():
    original = PACKAGE.parents[1] / "data/datasets/train.jsonl"
    copied = PACKAGE / "data/datasets/train.jsonl"
    assert (
        hashlib.sha256(copied.read_bytes()).digest()
        == hashlib.sha256(original.read_bytes()).digest()
    )
    assert not (PACKAGE / "data/datasets/golden_test_set.jsonl").exists()
