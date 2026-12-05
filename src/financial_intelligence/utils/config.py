import os
from pathlib import Path
from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "data"

RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
DATASET_DIR = DATA_DIR / "datasets"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

ANNUAL_REPORT_PATH = RAW_DATA_DIR / "2024-Annual-Report.pdf"

# Shared Data Factory artifacts. Defining paths does not create or modify files.
PAGES_PATH = PROCESSED_DATA_DIR / "pages.jsonl"
CLEANED_PAGES_PATH = PROCESSED_DATA_DIR / "cleaned_pages.jsonl"
METADATA_PATH = PROCESSED_DATA_DIR / "metadata.jsonl"
CHUNKS_PATH = PROCESSED_DATA_DIR / "chunks.jsonl"
FULL_GENERATION_DIR = PROCESSED_DATA_DIR / "full_generation"
QUESTIONS_PATH = FULL_GENERATION_DIR / "questions.jsonl"
QA_PATH = FULL_GENERATION_DIR / "qa_pairs.jsonl"
QUESTION_DLQ = FULL_GENERATION_DIR / "failed_questions.jsonl"
ANSWER_DLQ = FULL_GENERATION_DIR / "failed_answers.jsonl"
VALIDATED_DATASET_PATH = DATASET_DIR / "validated_qa_pairs.jsonl"
TRAIN_DATASET_PATH = DATASET_DIR / "train.jsonl"
GOLDEN_TEST_SET_PATH = DATASET_DIR / "golden_test_set.jsonl"

load_dotenv(PROJECT_ROOT / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

QUESTION_MODEL = os.getenv(
    "QUESTION_MODEL",
    "gemini-3.5-flash-lite",
)

ANSWER_MODEL = os.getenv(
    "ANSWER_MODEL",
    "gemini-3.5-flash-lite",
)
