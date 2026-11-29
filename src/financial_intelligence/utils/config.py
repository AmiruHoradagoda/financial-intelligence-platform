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

load_dotenv(PROJECT_ROOT / ".env")

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

QUESTION_MODEL = os.getenv(
    "QUESTION_MODEL",
    "gemini-3.1-flash-lite",
)

ANSWER_MODEL = os.getenv(
    "ANSWER_MODEL",
    "gemini-3.5-flash-lite",
)