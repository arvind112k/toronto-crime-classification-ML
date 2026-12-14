"""Pydantic v2 schemas for input validation, API responses, and artifact metadata."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from src.toronto_crime.config import DOW_TO_NUM, MONTH_TO_NUM

ValidMonth = Literal[
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
]

ValidDow = Literal[
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday",
]


class CrimeIncidentInput(BaseModel):
    """Validated input schema for a single Toronto crime incident prediction."""

    REPORT_YEAR: int = Field(..., ge=2014, le=2035, description="Report year")
    REPORT_MONTH: str = Field(..., description="Full English month name, e.g. January")
    REPORT_DAY: int = Field(..., ge=1, le=31, description="Day of month (1-31)")
    REPORT_HOUR: int = Field(..., ge=0, le=23, description="Hour of day (0-23)")
    REPORT_DOW: str = Field(..., description="Day of week, e.g. Friday")
    DIVISION: str = Field(..., min_length=1, description="Toronto Police division, e.g. D51")
    NEIGHBOURHOOD_140: str = Field(..., min_length=1, description="Neighbourhood 140 name")
    LOCATION_TYPE: str = Field(..., min_length=1, description="Location type description")
    PREMISES_TYPE: str = Field(..., min_length=1, description="Premises type category")
    LONG_WGS84: float = Field(..., ge=-80.5, le=-78.5, description="WGS84 longitude")
    LAT_WGS84: float = Field(..., ge=43.0, le=44.5, description="WGS84 latitude")

    @field_validator("REPORT_MONTH", mode="before")
    @classmethod
    def validate_month(cls, v: Any) -> str:
        val = str(v).strip()
        if val not in MONTH_TO_NUM:
            raise ValueError(f"Invalid REPORT_MONTH '{val}'. Expected one of {list(MONTH_TO_NUM)}")
        return val

    @field_validator("REPORT_DOW", mode="before")
    @classmethod
    def validate_dow(cls, v: Any) -> str:
        val = str(v).strip()
        if val not in DOW_TO_NUM:
            raise ValueError(f"Invalid REPORT_DOW '{val}'. Expected one of {list(DOW_TO_NUM)}")
        return val

    @field_validator(
        "DIVISION", "NEIGHBOURHOOD_140", "LOCATION_TYPE", "PREMISES_TYPE", mode="before"
    )
    @classmethod
    def strip_text(cls, v: Any) -> str:
        val = str(v).strip()
        if not val:
            raise ValueError("String field cannot be empty")
        return val


class ShapContribution(BaseModel):
    """Top feature contribution for a single prediction."""

    feature: str
    shap_value: float
    feature_value: float


class PredictionResponse(BaseModel):
    """Structured prediction response for a single incident."""

    predicted_mci_category: str
    probabilities: dict[str, float]
    model_version: str
    model_name: str
    top_shap_features: list[ShapContribution] | None = None


class BatchPredictionRequest(BaseModel):
    """Batch inference request payload."""

    records: list[CrimeIncidentInput] = Field(..., min_length=1, max_length=1000)
    include_shap: bool = False


class ModelArtifactMetadata(BaseModel):
    """Versioned metadata stored alongside each trained model artifact."""

    model_version: str
    model_name: str
    feature_schema_version: str
    created_at_utc: str
    git_sha: str | None = None
    training_rows: int
    test_rows: int
    n_features: int
    classes: list[str]
    best_params: dict[str, Any]
    metrics: dict[str, Any]
