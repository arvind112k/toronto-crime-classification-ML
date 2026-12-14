"""Configuration constants, mappings, and paths for Toronto Crime Classification."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
DEFAULT_ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
DEFAULT_LATEST_DIR = DEFAULT_ARTIFACTS_DIR / "latest"
DEFAULT_MODEL_PATH = DEFAULT_LATEST_DIR / "model.joblib"

TARGET_COLUMN = "MCI_CATEGORY"
FEATURE_SCHEMA_VERSION = "2.0.0"

MCI_CATEGORIES = [
    "Assault",
    "Auto Theft",
    "Break and Enter",
    "Robbery",
    "Theft Over",
]

DROP_COLUMNS = [
    "_id",
    "EVENT_UNIQUE_ID",
    "OCC_DATE",
    "OCC_YEAR",
    "OCC_MONTH",
    "OCC_DAY",
    "OCC_DOY",
    "OCC_DOW",
    "OCC_HOUR",
]

RAW_FEATURE_COLUMNS = [
    "REPORT_YEAR",
    "REPORT_MONTH",
    "REPORT_DAY",
    "REPORT_HOUR",
    "REPORT_DOW",
    "DIVISION",
    "NEIGHBOURHOOD_140",
    "LOCATION_TYPE",
    "PREMISES_TYPE",
    "LONG_WGS84",
    "LAT_WGS84",
]

CATEGORICAL_FEATURES = [
    "DIVISION",
    "NEIGHBOURHOOD_140",
    "LOCATION_TYPE",
    "PREMISES_TYPE",
]

MONTH_TO_NUM = {
    "January": 1,
    "February": 2,
    "March": 3,
    "April": 4,
    "May": 5,
    "June": 6,
    "July": 7,
    "August": 8,
    "September": 9,
    "October": 10,
    "November": 11,
    "December": 12,
}

DOW_TO_NUM = {
    "Monday": 0,
    "Tuesday": 1,
    "Wednesday": 2,
    "Thursday": 3,
    "Friday": 4,
    "Saturday": 5,
    "Sunday": 6,
}

# Downtown Toronto (Yonge & Dundas / City Hall) reference coordinates
TORONTO_CENTER_LAT = 43.6532
TORONTO_CENTER_LON = -79.3832

# Reasonable bounding box for Toronto WGS84 coordinates
TORONTO_LAT_BOUNDS = (43.55, 43.90)
TORONTO_LON_BOUNDS = (-79.70, -79.05)

TEST_SIZE = 0.2
RANDOM_STATE = 42
DEFAULT_N_SPATIAL_CLUSTERS = 15
