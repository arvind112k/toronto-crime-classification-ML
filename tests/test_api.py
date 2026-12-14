"""Integration tests for the FastAPI inference service."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient
import pytest

from src.toronto_crime import api as api_module
from src.toronto_crime.config import MCI_CATEGORIES
from src.toronto_crime.train import train_and_benchmark
from tests.test_pipeline import make_sample_dataframe


def test_fastapi_health_and_predict(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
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
        version_tag="vapi",
    )

    monkeypatch.setenv("MODEL_PATH", result["latest_model_path"])
    api_module._STATE["bundle"] = None
    api_module._STATE["model_path"] = None

    with TestClient(api_module.app) as client:
        health_resp = client.get("/health")
        assert health_resp.status_code == 200
        health_data = health_resp.json()
        assert health_data["status"] == "ok"
        assert health_data["model_loaded"] is True
        assert health_data["model_version"] == "vapi"

        sample_payload = {
            "REPORT_YEAR": 2024,
            "REPORT_MONTH": "January",
            "REPORT_DAY": 15,
            "REPORT_HOUR": 22,
            "REPORT_DOW": "Friday",
            "DIVISION": "D51",
            "NEIGHBOURHOOD_140": "Waterfront Communities-The Island (77)",
            "LOCATION_TYPE": "Apartment (Rooming House, Condo)",
            "PREMISES_TYPE": "Apartment",
            "LONG_WGS84": -79.3908,
            "LAT_WGS84": 43.6491,
        }

        pred_resp = client.post("/predict?include_shap=true", json=sample_payload)
        assert pred_resp.status_code == 200
        pred_data = pred_resp.json()
        assert pred_data["predicted_mci_category"] in MCI_CATEGORIES
        assert pred_data["model_version"] == "vapi"
        assert len(pred_data["top_shap_features"]) == 5

        batch_resp = client.post(
            "/predict/batch",
            json={"records": [sample_payload, sample_payload], "include_shap": False},
        )
        assert batch_resp.status_code == 200
        assert len(batch_resp.json()) == 2
