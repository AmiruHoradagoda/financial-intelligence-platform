import json
from unittest.mock import Mock

import pytest

from financial_intelligence.data_factory import dataset_preparation as preparation
from financial_intelligence.data_factory.models import (
    GeneratedQAPair,
    GeneratedQuestion,
)
from financial_intelligence.document_processing.models import DocumentChunk
from financial_intelligence.utils.file_io import read_jsonl, write_jsonl_atomic


@pytest.fixture
def dataset():
    chunks, questions, pairs = [], [], []
    for number in range(1, 11):
        chunk = DocumentChunk(
            chunk_id=f"example_chunk_{number:04d}",
            document_id="example",
            source="example.pdf",
            page_start=number,
            page_end=number,
            text="Example reported revenue of $100 million in 2024. Profit was $20 million.",
            metadata={
                "company_name": "Example",
                "legal_name": "Example Inc.",
                "fiscal_year": "FY2024",
                "period_end_date": "December 31, 2024",
            },
        )
        chunks.append(chunk)
        for index, category in enumerate(
            ("hard_fact", "strategic_summary", "stylistic_creative"), 1
        ):
            question = GeneratedQuestion(
                question_id=f"{chunk.chunk_id}_q{index:02d}",
                chunk_id=chunk.chunk_id,
                category=category,
                question=f"What does Example report for topic {number}-{index} in FY2024?",
                evidence=[chunk.text],
            )
            questions.append(question)
            pairs.append(
                GeneratedQAPair(
                    question_id=question.question_id,
                    chunk_id=chunk.chunk_id,
                    document_id=chunk.document_id,
                    source=chunk.source,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    category=category,
                    question=question.question,
                    answer="Example reported $100 million in revenue in 2024.",
                    question_evidence=question.evidence,
                    answer_evidence=[chunk.text],
                )
            )
    return chunks, questions, pairs


def decision(pair, action, **kwargs):
    return {
        "question_id": pair.question_id,
        "action": action,
        "reason": "Checked against the supplied source.",
        "original_record_sha256": preparation.record_sha256(pair),
        **kwargs,
    }


def test_category_sampling_is_reproducible_and_order_independent(dataset):
    _, _, pairs = dataset
    sample = preparation.sample_by_category(pairs, per_category=2, seed=42)
    reordered = preparation.sample_by_category(
        list(reversed(pairs)), per_category=2, seed=42
    )
    assert [pair.question_id for pair in sample] == [
        pair.question_id for pair in reordered
    ]
    assert len(sample) == 6
    assert all(
        sum(pair.category == category for pair in sample) == 2
        for category in {
            "hard_fact",
            "strategic_summary",
            "stylistic_creative",
        }
    )
    assert preparation.sample_by_category(pairs, per_category=0) == []


def test_corrections_update_question_copy_and_preserve_originals(dataset):
    chunks, questions, pairs = dataset
    original_pair, original_question = pairs[0].model_dump(), questions[0].model_dump()
    changes = {
        "question": "What revenue did Example report in 2024?",
        "answer": "Example reported $100 million in revenue.",
        "question_evidence": ["Example reported revenue of $100 million in 2024."],
    }
    decisions = [decision(pairs[0], "correct", changes=changes)]
    reviewed, reviewed_questions, excluded = preparation.apply_review_decisions(
        pairs, questions, decisions
    )
    assert reviewed[0].question == reviewed_questions[0].question == changes["question"]
    assert (
        reviewed[0].question_evidence
        == reviewed_questions[0].evidence
        == changes["question_evidence"]
    )
    assert reviewed[0].question_id == pairs[0].question_id
    assert reviewed[0].category == pairs[0].category
    assert (
        pairs[0].model_dump() == original_pair
        and questions[0].model_dump() == original_question
    )
    assert not excluded
    unresolved, results = preparation.unresolved_review_ids(
        reviewed, reviewed_questions, chunks, decisions, []
    )
    assert not unresolved and all(
        result.status == "PASS_INITIAL_CHECKS" for result in results
    )


def test_review_warning_is_held_not_automatically_excluded(dataset):
    chunks, questions, pairs = dataset
    pairs[0].answer = "1. Revenue was $100 million. 2. Profit was $20 million."
    copied, copied_questions, excluded = preparation.apply_review_decisions(
        pairs, questions, []
    )
    unresolved, _ = preparation.unresolved_review_ids(
        copied, copied_questions, chunks, [], []
    )
    assert pairs[0].question_id in unresolved
    assert len(copied) == len(pairs) and not excluded
    accepted = [
        decision(
            pairs[0], "accept", reason="1 and 2 are list markers, not financial values."
        )
    ]
    copied, copied_questions, _ = preparation.apply_review_decisions(
        pairs, questions, accepted
    )
    unresolved, _ = preparation.unresolved_review_ids(
        copied, copied_questions, chunks, accepted, []
    )
    assert not unresolved


def test_exclusion_preserves_original_record_and_reason(dataset):
    _, questions, pairs = dataset
    decisions = [
        decision(
            pairs[0], "exclude", reason="Unsupported relationship in the question."
        )
    ]
    retained, _, excluded = preparation.apply_review_decisions(
        pairs, questions, decisions
    )
    assert len(retained) == len(pairs) - 1
    assert excluded == [
        {"record": pairs[0].model_dump(mode="json"), "decision": decisions[0]}
    ]
    assert len(pairs) == 30


@pytest.mark.parametrize(
    "changes",
    [
        {"question_id": "different"},
        {"chunk_id": "different"},
        {"category": "hard_fact"},
        {"source": "different.pdf"},
    ],
)
def test_corrections_cannot_change_provenance_or_categories(dataset, changes):
    _, questions, pairs = dataset
    with pytest.raises(ValueError, match="only question/answer text and evidence"):
        preparation.apply_review_decisions(
            pairs, questions, [decision(pairs[0], "correct", changes=changes)]
        )


def test_stale_approvals_are_rejected(dataset):
    _, questions, pairs = dataset
    approval = decision(pairs[0], "accept")
    pairs[0].answer = "A regenerated answer."
    with pytest.raises(ValueError, match="Stale"):
        preparation.apply_review_decisions(pairs, questions, [approval])


@pytest.mark.parametrize(
    "problem",
    ["no_reason", "no_hash", "unknown_action", "duplicate", "no_changes", "unknown_id"],
)
def test_invalid_review_decisions_are_rejected(dataset, problem):
    _, questions, pairs = dataset
    row = decision(pairs[0], "accept")
    if problem == "no_reason":
        row["reason"] = " "
    if problem == "no_hash":
        del row["original_record_sha256"]
    if problem == "unknown_action":
        row["action"] = "approve_automatically"
    if problem == "no_changes":
        row["action"] = "correct"
    if problem == "unknown_id":
        row["question_id"] = "unknown"
    rows = [row, row] if problem == "duplicate" else [row]
    with pytest.raises(ValueError):
        preparation.apply_review_decisions(pairs, questions, rows)


def test_structural_failure_cannot_be_waived_by_acceptance(dataset):
    chunks, questions, pairs = dataset
    pairs[0].answer_evidence = ["Fabricated supporting evidence."]
    decisions = [decision(pairs[0], "accept")]
    reviewed, copied_questions, _ = preparation.apply_review_decisions(
        pairs, questions, decisions
    )
    unresolved, _ = preparation.unresolved_review_ids(
        reviewed, copied_questions, chunks, decisions, []
    )
    assert pairs[0].question_id in unresolved


def test_corrected_records_with_remaining_warnings_need_explicit_approval(dataset):
    chunks, questions, pairs = dataset
    row = decision(
        pairs[0], "correct", changes={"answer": "1. Revenue was $100 million."}
    )
    reviewed, copied_questions, _ = preparation.apply_review_decisions(
        pairs, questions, [row]
    )
    unresolved, _ = preparation.unresolved_review_ids(
        reviewed, copied_questions, chunks, [row], []
    )
    assert pairs[0].question_id in unresolved
    row["approve_remaining_warnings"] = True
    unresolved, _ = preparation.unresolved_review_ids(
        reviewed, copied_questions, chunks, [row], []
    )
    assert not unresolved


def test_advisory_semantic_concern_requires_human_decision(dataset):
    chunks, questions, pairs = dataset
    advisory = [{"question_id": pairs[0].question_id, "status": "uncertain"}]
    unresolved, _ = preparation.unresolved_review_ids(
        pairs, questions, chunks, [], advisory
    )
    assert pairs[0].question_id in unresolved
    unresolved, _ = preparation.unresolved_review_ids(
        pairs, questions, chunks, [decision(pairs[0], "accept")], advisory
    )
    assert not unresolved


def test_semantic_review_batches_use_mocked_structured_output(dataset):
    chunks, _, pairs = dataset
    sample = preparation.sample_by_category(pairs, per_category=2)
    llm = Mock()

    def response(**kwargs):
        import json

        payload = json.loads(kwargs["prompt"].split("\n\n", 1)[1])
        return preparation.SemanticReviewBatch(
            reviews=[
                preparation.SemanticReviewItem(
                    question_id=item["pair"]["question_id"],
                    factual_accuracy="supported",
                    financial_values_and_units="supported",
                    reporting_period="supported",
                    answer_relevance="supported",
                    evidence_support="supported",
                    notes="Source supports this record.",
                )
                for item in payload
            ]
        )

    llm.generate_structured.side_effect = response
    reviews = preparation.review_semantics(
        sample, chunks, llm, "test-review-model", batch_size=5
    )
    assert llm.generate_structured.call_count == 2
    assert {row["question_id"] for row in reviews} == {
        pair.question_id for pair in sample
    }
    assert all(row["status"] == "supported" for row in reviews)
    assert all(row["review_model"] == "test-review-model" for row in reviews)
    assert all(row["original_record_sha256"] for row in reviews)


def test_semantic_review_rejects_missing_ids(dataset):
    chunks, _, pairs = dataset
    llm = Mock()
    llm.generate_structured.return_value = preparation.SemanticReviewBatch(reviews=[])
    with pytest.raises(ValueError, match="IDs do not match"):
        preparation.review_semantics(pairs[:1], chunks, llm, "test-model")


def test_chunk_split_is_reproducible_complete_and_leakage_free(dataset):
    _, _, pairs = dataset
    # The duplicate is kept, but both affected chunks must remain in training.
    pairs[3].question = pairs[0].question
    train, test, info = preparation.split_by_chunk(pairs, seed=42)
    other_train, other_test, _ = preparation.split_by_chunk(
        list(reversed(pairs)), seed=42
    )
    assert {p.question_id for p in train} == {p.question_id for p in other_train}
    assert {p.question_id for p in test} == {p.question_id for p in other_test}
    assert not {p.chunk_id for p in train} & {p.chunk_id for p in test}
    assert not {p.question_id for p in train} & {p.question_id for p in test}
    assert not {p.question for p in train} & {p.question for p in test}
    assert {p.question_id for p in train + test} == {p.question_id for p in pairs}
    assert len(train) + len(test) == len(pairs)
    assert pairs[0].chunk_id in {p.chunk_id for p in train}
    assert pairs[3].chunk_id in {p.chunk_id for p in train}
    assert info["train_chunks"] == 8 and info["test_chunks"] == 2


def test_unsplittable_duplicates_and_ids_fail_explicitly(dataset):
    _, _, pairs = dataset
    with pytest.raises(ValueError, match="Duplicate|duplicate"):
        preparation.split_by_chunk([pairs[0], pairs[0]])
    for pair in pairs:
        pair.question = "The same exact question"
    with pytest.raises(ValueError, match="Too many duplicate"):
        preparation.split_by_chunk(pairs)
    with pytest.raises(ValueError, match="At least two"):
        preparation.split_by_chunk(pairs[:1])


def test_existing_golden_is_preflighted_before_other_exports(dataset, tmp_path):
    _, _, pairs = dataset
    validated, golden = tmp_path / "validated.jsonl", tmp_path / "golden.jsonl"
    write_jsonl_atomic(pairs[:1], golden)
    original = golden.read_bytes()
    with pytest.raises(FileExistsError, match="Golden"):
        preparation.export_jsonl_files(
            {validated: pairs, golden: pairs[1:]},
            protected_paths=[],
            overwrite=True,
            golden_path=golden,
        )
    assert golden.read_bytes() == original
    assert not validated.exists()


def test_export_cannot_overwrite_generation_checkpoints(dataset, tmp_path):
    _, _, pairs = dataset
    checkpoint = tmp_path / "original.jsonl"
    write_jsonl_atomic(pairs, checkpoint)
    before = checkpoint.read_bytes()
    with pytest.raises(ValueError, match="cannot overwrite source"):
        preparation.export_jsonl_files(
            {checkpoint: []}, protected_paths=[checkpoint], overwrite=True
        )
    assert checkpoint.read_bytes() == before


def test_exports_preserve_records_and_identical_golden_is_not_rewritten(
    dataset, tmp_path, monkeypatch
):
    _, _, pairs = dataset
    validated, golden = tmp_path / "validated.jsonl", tmp_path / "golden.jsonl"
    hashes = preparation.export_jsonl_files(
        {validated: pairs, golden: pairs[:3]}, protected_paths=[], golden_path=golden
    )
    assert read_jsonl(validated) == [pair.model_dump(mode="json") for pair in pairs]
    assert hashes[str(golden)] == preparation.file_sha256(golden)
    before = golden.read_bytes()
    monkeypatch.setattr(
        preparation,
        "write_jsonl_atomic",
        Mock(side_effect=AssertionError("Unexpected rewrite")),
    )
    preparation.export_jsonl_files(
        {golden: pairs[:3]}, protected_paths=[], golden_path=golden
    )
    assert golden.read_bytes() == before


def test_golden_replacement_requires_explicit_opt_in(dataset, tmp_path):
    _, _, pairs = dataset
    golden = tmp_path / "golden.jsonl"
    write_jsonl_atomic(pairs[:1], golden)
    preparation.export_jsonl_files(
        {golden: pairs[1:3]},
        protected_paths=[],
        golden_path=golden,
        replace_golden=True,
    )
    assert read_jsonl(golden) == [pair.model_dump(mode="json") for pair in pairs[1:3]]


def test_length_statistics_handles_empty_and_nonempty_data(dataset):
    _, _, pairs = dataset
    assert preparation.length_statistics([])["answer_words"]["mean"] == 0
    result = preparation.length_statistics(pairs)
    assert result["answer_words"]["min"] > 0
    assert result["question_characters"]["max"] >= result["question_characters"]["min"]


def test_review_to_export_round_trip_preserves_original_checkpoint(dataset, tmp_path):
    chunks, questions, pairs = dataset
    pairs[0].answer = "1. Revenue was $100 million. 2. Profit was $20 million."
    checkpoint = tmp_path / "original_qa.jsonl"
    write_jsonl_atomic(pairs, checkpoint)
    original_hash = preparation.file_sha256(checkpoint)
    decisions = [
        decision(pairs[0], "accept", reason="The extra numbers are list markers."),
        decision(
            pairs[1],
            "correct",
            changes={"answer": "Example reported $20 million in profit."},
        ),
        decision(pairs[2], "exclude", reason="Excluded after human source review."),
    ]
    reviewed, reviewed_questions, excluded = preparation.apply_review_decisions(
        pairs, questions, decisions
    )
    unresolved, _ = preparation.unresolved_review_ids(
        reviewed, reviewed_questions, chunks, decisions, []
    )
    assert not unresolved
    train, test, split = preparation.split_by_chunk(reviewed)
    validated = tmp_path / "validated.jsonl"
    golden = tmp_path / "golden.jsonl"
    audit = tmp_path / "excluded.jsonl"
    report_path = tmp_path / "statistics.json"
    report = {
        "final_validated_count": len(reviewed),
        "split": split,
        "source_sha256": {str(checkpoint): original_hash},
    }
    preparation.export_jsonl_files(
        {
            validated: reviewed,
            tmp_path / "train.jsonl": train,
            golden: test,
            audit: excluded,
            tmp_path / "decisions.jsonl": decisions,
            report_path: [report],
        },
        protected_paths=[checkpoint],
        golden_path=golden,
    )
    assert json.loads(report_path.read_text()) == report
    assert len(read_jsonl(validated)) == len(train) + len(test) == len(pairs) - 1
    assert read_jsonl(audit)[0]["record"] == pairs[2].model_dump(mode="json")
    assert preparation.file_sha256(checkpoint) == original_hash
