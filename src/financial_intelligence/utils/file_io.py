import json
from pathlib import Path
from collections.abc import Iterable

from pydantic import BaseModel


def write_jsonl(
    records: Iterable[BaseModel],
    file_path: str | Path,
) -> None:

    path = Path(file_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as file:

        for record in records:
            data = record.model_dump(mode="json")

            file.write(
                json.dumps(data, ensure_ascii=False) + "\n"
            )

def read_jsonl(
    file_path: str | Path,
) -> list[dict]:
    with Path(file_path).open("r", encoding="utf-8") as file:
        return [json.loads(line) for line in file if line.strip()]
    

