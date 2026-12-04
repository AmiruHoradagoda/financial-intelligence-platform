import json
import re
from pathlib import Path
from tempfile import NamedTemporaryFile
from google.genai import errors as genai_errors

from financial_intelligence.data_factory.models import (
    GeneratedQuestion,
    QuestionBatch,
    QuestionDraft,
)
from financial_intelligence.data_factory.prompts import (
    build_question_prompt,
)
from financial_intelligence.document_processing.models import (
    DocumentChunk,
)
from financial_intelligence.utils.config import (
    QUESTION_MODEL,
)
from financial_intelligence.utils.llm_client import (
    GeminiClient,
)


def generate_questions(
    chunk: DocumentChunk,
    llm: GeminiClient,
    model: str = QUESTION_MODEL,
    num_questions: int = 10,
    max_retries: int = 3,
) -> list[GeneratedQuestion]:
    """
    Generate exactly the requested number of valid questions
    using bounded retries and validation feedback.
    """
    if num_questions <= 0:
        raise ValueError("Number of questions must be positive")

    base_prompt = build_question_prompt(
        chunk=chunk.model_dump(mode="json"),
        num_questions=num_questions,
    )
    company_name = chunk.metadata.company_name
    last_error = ""
    best_valid_items: list[QuestionDraft] = []

    for _attempt in range(max_retries):
        current_prompt = base_prompt
        if last_error:
            current_prompt += (
                f"\n\nPREVIOUS ATTEMPT FAILED VALIDATION:\n{last_error}\n"
                "Fix these exact issues and ensure all evidence quotes match <source> verbatim."
            )

        try:
            batch = llm.generate_structured(
                prompt=current_prompt,
                model=model,
                schema=QuestionBatch,
                max_output_tokens=4096,
            )

            valid_items, errors = _filter_valid_questions(
                batch=batch,
                chunk_text=chunk.text,
                company_name=company_name,
            )

            if len(valid_items) == num_questions:
                best_valid_items = valid_items
                break

            if len(best_valid_items) < len(valid_items) < num_questions:
                best_valid_items = valid_items

            errors.append(
                f"Expected {num_questions} valid questions, "
                f"received {len(valid_items)}."
            )

            last_error = "; ".join(errors)

        except ValueError as e:
            last_error = str(e)

    if len(best_valid_items) != num_questions:
        raise RuntimeError(
            f"Chunk {chunk.chunk_id}: "
            f"Expected {num_questions} valid questions, "
            f"received {len(best_valid_items)}. "
            f"Last error: {last_error}")

    return [
        GeneratedQuestion(
            question_id=f"{chunk.chunk_id}_q{index:02d}",
            chunk_id=chunk.chunk_id,
            question=item.question.strip(),
            category=item.category,
            evidence=item.evidence,
        )
        for index, item in enumerate(best_valid_items, start=1)
    ]


def run_batch_pipeline(
    chunks: list[DocumentChunk],
    llm: GeminiClient,
    output_path: str,
    dlq_path: str,
    model: str = QUESTION_MODEL,
    num_questions: int = 10,
) -> None:
    """
    Processes all chunks with incremental JSONL checkpointing (resume support)
    and Dead-Letter Queue (DLQ) logging for any chunk that completely fails.
    """
    if num_questions <= 0:
        raise ValueError("Number of questions must be positive")

    out_file = Path(output_path)
    out_file.parent.mkdir(parents=True, exist_ok=True)

    saved_records: list[dict] = []
    records_by_chunk: dict[str, list[dict]] = {}
    if out_file.exists():
        with out_file.open("r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    data = json.loads(line)
                    saved_records.append(data)
                    records_by_chunk.setdefault(data["chunk_id"], []).append(data)

    for chunk in chunks:
        existing = records_by_chunk.get(chunk.chunk_id, [])
        if len(existing) == num_questions:
            try:
                saved_questions = [
                    GeneratedQuestion.model_validate(record) for record in existing
                ]
                batch = QuestionBatch(questions=[
                    QuestionDraft(
                        question=question.question,
                        category=question.category,
                        evidence=question.evidence,
                    )
                    for question in saved_questions
                ])
                valid_items, errors = _filter_valid_questions(
                    batch, chunk.text, chunk.metadata.company_name
                )
                unique_ids = {question.question_id for question in saved_questions}
                if len(unique_ids) == num_questions and len(valid_items) == num_questions and not errors:
                    continue
            except ValueError:
                # Regenerate records that no longer satisfy the question schema.
                pass

        try:
            questions = generate_questions(
                chunk=chunk,
                llm=llm,
                model=model,
                num_questions=num_questions,
            )

            # Replace partial records only after a complete batch is generated.
            new_records = [question.model_dump(mode="json") for question in questions]
            checkpoint = [
                record for record in saved_records
                if record["chunk_id"] != chunk.chunk_id
            ] + new_records
            checkpoint_path = None
            try:
                with NamedTemporaryFile(
                    mode="w", encoding="utf-8", dir=out_file.parent,
                    prefix=f"{out_file.name}.", suffix=".tmp", delete=False,
                ) as checkpoint_file:
                    checkpoint_path = Path(checkpoint_file.name)
                    for record in checkpoint:
                        checkpoint_file.write(json.dumps(record, ensure_ascii=False) + "\n")
                checkpoint_path.replace(out_file)
            finally:
                if checkpoint_path is not None:
                    checkpoint_path.unlink(missing_ok=True)
            saved_records = checkpoint
            records_by_chunk[chunk.chunk_id] = new_records

        except genai_errors.APIError:
            raise
        except (ValueError, RuntimeError) as e:
            dlq_file = Path(dlq_path)
            dlq_file.parent.mkdir(parents=True, exist_ok=True)
            with dlq_file.open("a", encoding="utf-8") as dlq:
                dlq.write(
                    json.dumps({"chunk_id": chunk.chunk_id, "error": str(e)}) + "\n"
                )
            print(f"[DLQ Logged] {chunk.chunk_id}: {e}")


def _filter_valid_questions(
    batch: QuestionBatch,
    chunk_text: str,
    company_name: str | None = None,
) -> tuple[list[QuestionDraft], list[str]]:
    """
    Auto-repairs generic company references and partitions questions into
    valid items and validation error messages without crashing on single-item errors.
    """
    valid_items: list[QuestionDraft] = []
    errors: list[str] = []
    seen_questions: set[str] = set()
    normalized_chunk = _normalize_text(chunk_text,ignore_pipes=True)

    for item in batch.questions:
        # 1. Auto-replace generic company references with the filing's company name
        if company_name:
            item.question = re.sub(
                r"\bthe company's\b",
                lambda _: f"{company_name}'s",
                item.question,
                flags=re.IGNORECASE,
            )
            item.question = re.sub(
                r"\bthe company\b",
                lambda _: company_name,
                item.question,
                flags=re.IGNORECASE,
            )

        question = _normalize_text(item.question)

        # 2. Empty check
        if not question:
            errors.append("Empty question detected")
            continue

        # 3. Relative time check (preserving financial terms like 'current assets')
        has_explicit_year = bool(re.search(r"\b(?:FY)?20\d{2}\b", question))
        relative_pattern = (
            r"\b(?:currently|today|now|recently)\b"
            if has_explicit_year
            else r"\b(?:currently|today|now|recently|"
                 r"current(?!\s+(?:assets|liabilities|ratios?|"
                 r"or\s+(?:former|potential))\b))\b"
        )
        if re.search(relative_pattern, question, flags=re.IGNORECASE):
            errors.append(f"Relative time expression in '{question}'")
            continue

        # Reject questions that require surrounding text to be understood.
        if re.search(
            r"\b(?:this excerpt|the above text|the provided text|"
            r"the provided data|the provided table|the provided facts|"
            r"the provided information)\b",
            question,
            flags=re.IGNORECASE,
        ):
            errors.append(f"Context-dependent question '{question}'")
            continue

        # 4. Duplicate question check
        question_key = question.casefold()
        if question_key in seen_questions:
            errors.append(f"Duplicate question '{question}'")
            continue

        # 5. Evidence presence & verbatim grounding check
        if not item.evidence:
            errors.append(f"Missing evidence for '{question}'")
            continue
        normalized_ev_items = [
            _normalize_text(ev, ignore_pipes=True) for ev in item.evidence
        ]
        if any(not ev for ev in normalized_ev_items):
            errors.append(f"Empty evidence string in '{question}'")
            continue
        # අකුරු 4කට වඩා අඩු කැපුණු කොටස් (උදා: "t", "o") පමණක් reject කරන්න
        combined_evidence = " ".join(normalized_ev_items)
        if len(combined_evidence) < 4:
            errors.append(f"Evidence quote too short in '{question}'")
            continue
        invalid_ev = [
            ev
            for ev in item.evidence
            if not _normalize_text(ev, ignore_pipes=True)
            or _normalize_text(ev, ignore_pipes=True) not in normalized_chunk
        ]
        if invalid_ev:
            errors.append(f"Invalid source evidence: {invalid_ev[0]}")
            continue
        seen_questions.add(question_key)
        valid_items.append(item)

    return valid_items, errors



def _normalize_text(text: str, *, ignore_pipes: bool = False) -> str:
    """
    Rejoins line-break hyphenated words (e.g., 'self-\\nassessment' -> 'self-assessment'),
    optionally strips table pipe delimiters ('|'), and collapses whitespace.
    """
    # 1. Rejoin words broken across PDF line endings with a hyphen
    cleaned = re.sub(r"-\s*\n\s*", "-", text)
    # Remove standalone page numbers between paragraphs/lines (e.g., "\n  22\n")
    cleaned = re.sub(r"\n\s*\d{1,4}\s*\n", " ", cleaned)
    # Normalize smart quotes/apostrophes
    cleaned = cleaned.replace("\u2019", "'").replace("\u2018", "'").replace("\u201c", '"').replace("\u201d", '"')
    # 2. Optionally replace table column separators with spaces
    if ignore_pipes:
        cleaned = cleaned.replace("|", " ")

    # 3. Collapse all remaining whitespace into single spaces
    return " ".join(cleaned.split())
