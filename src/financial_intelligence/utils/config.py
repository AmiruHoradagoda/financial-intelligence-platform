from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATA_DIR = PROJECT_ROOT / "data"

RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
DATASET_DIR = DATA_DIR / "datasets"

ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

ANNUAL_REPORT_PATH = RAW_DATA_DIR / "2024-Annual-Report.pdf"