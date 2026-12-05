import json
from pathlib import Path
from collections.abc import Iterable, Mapping
from tempfile import NamedTemporaryFile
from typing import Any, TypeVar

from pydantic import BaseModel

def write_jsonl_atomic(
    records: Iterable[BaseModel | Mapping[str, Any]],
    file_path: str | Path,
) -> None:

    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with NamedTemporaryFile(
        dir=path.parent,
        suffix=".tmp",
        delete=False,
    ) as temp_file:
        temp_path = Path(temp_file.name)

    try:
        write_jsonl(records, temp_path)
        temp_path.replace(path)

    finally:
        temp_path.unlink(missing_ok=True)

def write_jsonl(
    records: Iterable[BaseModel | Mapping[str, Any]],
    file_path: str | Path,
) -> None:

    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:

        for record in records:
            data = record.model_dump(mode="json") if isinstance(record, BaseModel) else dict(record)

            file.write(
                json.dumps(data, ensure_ascii=False) + "\n"
            )

def read_jsonl(
    file_path: str | Path,
) -> list[dict]:
    with Path(file_path).open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]
    



ModelT = TypeVar("ModelT", bound=BaseModel)


def load_jsonl_models(
    file_path: str | Path,
    model: type[ModelT],
    *,
    missing_ok: bool = False,
) -> list[ModelT]:
    """Load validated records; missing checkpoints can be treated as empty."""
    path = Path(file_path)
    if not path.is_file():
        if missing_ok:
            return []
        raise FileNotFoundError(
            f"Required artifact not found: {path}. Run its preceding Data Factory stage first."
        )
    return [model.model_validate(record) for record in read_jsonl(path)]


def reconcile_jsonl_failures(
    file_path: str | Path,
    completed_ids: set[str],
    *,
    write: bool = False,
) -> tuple[set[str], list[dict]]:
    """Keep the latest unresolved record per chunk; inspect without writing by default."""
    path = Path(file_path)
    records = read_jsonl(path) if path.is_file() else []
    latest = {}
    for record in records:
        chunk_id = record.get("chunk_id")
        if not isinstance(chunk_id, str) or not chunk_id:
            raise ValueError(f"Failure record in {path} has no valid chunk_id")
        latest[chunk_id] = record
    resolved = set(latest) & completed_ids
    remaining = [record for chunk_id, record in latest.items() if chunk_id not in resolved]
    if write and records != remaining:
        write_jsonl_atomic(remaining, path)
    return resolved, remaining
