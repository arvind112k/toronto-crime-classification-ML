"""Unit and integration tests for data validation, geospatial features, Optuna training, and SHAP."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from pydantic import ValidationError
import pytest

import app
from src.toronto_crime.config import MCI_CATEGORIES, RAW_FEATURE_COLUMNS
from src.toronto_crime.data import clean_data, split_features_target
from src.toronto_crime.features import GeospatialCrimeFeaturizer
from src.toronto_crime.predict import load_model_bundle, predict_incidents
from src.toronto_crime.schemas import CrimeIncidentInput
from src.toronto_crime.train import train_and_benchmark


def make_sample_dataframe(n_per_class: int = 12) -> pd.DataFrame:
    """Create a synthetic dataset matching the Toronto Major Crime Indicators schema."""
    months = ["January", "February", "March", "April", "May", "June"]
    dows = ["Monday ", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    divisions = ["D11", "D14", "D32", "D51", "D52"]
    neighbourhoods = [
        "Victoria Village (43)",
        "Corso Italia-Davenport (92)",
        "Waterfront Communities-The Island (77)",
    ]
    location_types = [
        "Apartment (Rooming House, Condo)",
        "Parking Lots (Apt., Commercial Or Non-Commercial)",
        "Streets, Roads, Highways (Bicycle Path, Private Road)",
        "Commercial Dwelling Unit (Hotel, Motel, B & B, Short Term Rental)",
    ]
    premises_types = ["Apartment", "Outside", "Commercial", "House"]

    rows = []
    idx = 0
    for cls_idx, category in enumerate(MCI_CATEGORIES):
        for j in range(n_per_class):
            idx += 1
            rows.append(
                {
                    "_id": idx,
                    "EVENT_UNIQUE_ID": f"GO-2024{idx:06d}",
                    "REPORT_DATE": f"2024-0{(j % 6) + 1}-1{(j % 9) + 1}",
                    "OCC_DATE": "2024-01-01",
                    "REPORT_YEAR": 2020 + (j % 5),
                    "REPORT_MONTH": months[(j + cls_idx) % len(months)],
                    "REPORT_DAY": 1 + (j % 28),
                    "REPORT_DOY": 1 + j,
                    "REPORT_DOW": dows[(j + cls_idx) % len(dows)],
                    "REPORT_HOUR": (cls_idx * 4 + j) % 24,
                    "OCC_YEAR": 2024,
                    "OCC_MONTH": "January",
                    "OCC_DAY": 1,
                    "OCC_DOY": 1,
                    "OCC_DOW": "Monday",
                    "OCC_HOUR": 12,
                    "DIVISION": divisions[(j + cls_idx) % len(divisions)],
                    "LOCATION_TYPE": location_types[cls_idx % len(location_types)],
                    "PREMISES_TYPE": premises_types[cls_idx % len(premises_types)],
                    "UCR_CODE": 1430,
                    "UCR_EXT": 100,
                    "OFFENCE": category,
                    "MCI_CATEGORY": category,
                    "HOOD_158": "043",
                    "NEIGHBOURHOOD_158": neighbourhoods[j % len(neighbourhoods)],
                    "HOOD_140": "043",
                    "NEIGHBOURHOOD_140": neighbourhoods[(j + cls_idx) % len(neighbourhoods)],
                    "LONG_WGS84": -79.35 - 0.02 * cls_idx + 0.001 * j,
                    "LAT_WGS84": 43.65 + 0.01 * cls_idx + 0.001 * j,
                }
            )
    return pd.DataFrame(rows)


def test_pydantic_input_validation() -> None:
    valid = CrimeIncidentInput(
        REPORT_YEAR=2024,
        REPORT_MONTH=" January ",
        REPORT_DAY=1,
        REPORT_HOUR=23,
        REPORT_DOW=" Friday ",
        DIVISION="D51",
        NEIGHBOURHOOD_140="Waterfront Communities-The Island (77)",
        LOCATION_TYPE="Apartment (Rooming House, Condo)",
        PREMISES_TYPE="Apartment",
        LONG_WGS84=-79.3908,
        LAT_WGS84=43.6491,
    )
    assert valid.REPORT_MONTH == "January"
    assert valid.REPORT_DOW == "Friday"

    with pytest.raises(ValidationError):
        CrimeIncidentInput(
            REPORT_YEAR=2024,
            REPORT_MONTH="NotAMonth",
            REPORT_DAY=1,
            REPORT_HOUR=25,
            REPORT_DOW="Friday",
            DIVISION="D51",
            NEIGHBOURHOOD_140="Annex (95)",
            LOCATION_TYPE="Outside",
            PREMISES_TYPE="Outside",
            LONG_WGS84=-79.3908,
            LAT_WGS84=43.6491,
        )


def test_clean_data_and_geospatial_featurizer() -> None:
    df = make_sample_dataframe(n_per_class=4)
    df.loc[0, "LONG_WGS84"] = None
    cleaned = clean_data(df)
    assert len(cleaned) == len(df) - 1
    assert "_id" not in cleaned.columns

    X, _ = split_features_target(cleaned)
    featurizer = GeospatialCrimeFeaturizer(n_spatial_clusters=5, random_state=42)
    X_train_enc = featurizer.fit_transform(X)

    for col in [
        "hour_sin",
        "hour_cos",
        "dow_sin",
        "dow_cos",
        "month_sin",
        "month_cos",
        "is_weekend",
        "is_holiday",
        "dist_downtown_km",
        "dist_cluster_km",
    ]:
        assert col in X_train_enc.columns

    single_row = X.iloc[[0]].copy()
    single_row["DIVISION"] = "D99_UNSEEN"
    single_row["REPORT_MONTH"] = "January"
    single_row["REPORT_DAY"] = 1  # New Year's Day in Ontario
    X_single = featurizer.transform(single_row)

    assert list(X_single.columns) == list(X_train_enc.columns)
    assert X_single.shape == (1, X_train_enc.shape[1])
    assert X_single["is_holiday"].iloc[0] == 1.0


@pytest.mark.parametrize("model_name", ["lightgbm", "xgboost", "catboost"])
def test_train_benchmark_calibration_and_shap(tmp_path: Path, model_name: str) -> None:
    csv_path = tmp_path / "sample_mci.csv"
    df = make_sample_dataframe(n_per_class=12)
    df.to_csv(csv_path, index=False)

    out_dir = tmp_path / f"artifacts_{model_name}"
    result = train_and_benchmark(
        data_path=csv_path,
        models=[model_name],  # type: ignore[list-item]
        output_dir=out_dir,
        n_trials=2,
        n_spatial_clusters=4,
        calibrate=True,
        save_plots=True,
        version_tag="vtest",
    )

    version_dir = out_dir / "vtest"
    assert (version_dir / "model.joblib").exists()
    assert (version_dir / "metadata.json").exists()
    assert (version_dir / "confusion_matrix.png").exists()
    assert (version_dir / "shap_summary.png").exists()
    assert (out_dir / "latest" / "model.joblib").exists()
    assert 0.0 <= result["metrics"]["macro_f1"] <= 1.0

    bundle = load_model_bundle(out_dir / "latest" / "model.joblib")
    sample_input = df[RAW_FEATURE_COLUMNS].iloc[0].to_dict()
    preds = predict_incidents(sample_input, bundle=bundle, include_shap=True, top_k_shap=5)

    assert len(preds) == 1
    assert preds[0].predicted_mci_category in MCI_CATEGORIES
    assert pytest.approx(sum(preds[0].probabilities.values()), abs=1e-2) == 1.0
    assert preds[0].top_shap_features is not None
    assert len(preds[0].top_shap_features) == 5


def test_cli_app_predicts_with_shap(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    csv_path = tmp_path / "sample_mci.csv"
    df = make_sample_dataframe(n_per_class=10)
    df.to_csv(csv_path, index=False)

    out_dir = tmp_path / "artifacts"
    result = train_and_benchmark(
        data_path=csv_path,
        models=["lightgbm"],
        output_dir=out_dir,
        n_trials=1,
        n_spatial_clusters=4,
        calibrate=True,
        save_plots=False,
        version_tag="vcli",
    )

    exit_code = app.main(
        [
            "--model-path",
            result["latest_model_path"],
            "--report-year",
            "2024",
            "--report-month",
            "January",
            "--report-day",
            "15",
            "--report-hour",
            "22",
            "--report-dow",
            "Friday",
            "--division",
            "D51",
            "--neighbourhood",
            "Waterfront Communities-The Island (77)",
            "--location-type",
            "Apartment (Rooming House, Condo)",
            "--premises-type",
            "Apartment",
            "--long",
            "-79.3908",
            "--lat",
            "43.6491",
            "--include-shap",
            "--json",
        ]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["predicted_mci_category"] in MCI_CATEGORIES
    assert payload["model_version"] == "vcli"
    assert len(payload["top_shap_features"]) == 5
