"""Validated inference and SHAP explanation helpers for Toronto Crime Classification."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.toronto_crime.config import DEFAULT_MODEL_PATH
from src.toronto_crime.explain import explain_prediction
from src.toronto_crime.schemas import CrimeIncidentInput, PredictionResponse


def load_model_bundle(model_path: str | Path = DEFAULT_MODEL_PATH) -> dict[str, Any]:
    """Load persisted versioned model bundle."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found at: {path}")
    return joblib.load(path)


def predict_incidents(
    records: CrimeIncidentInput | dict[str, Any] | list[CrimeIncidentInput | dict[str, Any]],
    bundle: dict[str, Any] | None = None,
    model_path: str | Path = DEFAULT_MODEL_PATH,
    include_shap: bool = False,
    top_k_shap: int = 5,
) -> list[PredictionResponse]:
    """Validate inputs with Pydantic, featurize, predict calibrated probabilities, and explain."""
    if bundle is None:
        bundle = load_model_bundle(model_path)

    raw_items = records if isinstance(records, list) else [records]
    validated = [
        item if isinstance(item, CrimeIncidentInput) else CrimeIncidentInput.model_validate(item)
        for item in raw_items
    ]
    df = pd.DataFrame([item.model_dump() for item in validated])

    featurizer = bundle["featurizer"]
    model = bundle["model"]
    label_encoder = bundle["label_encoder"]
    model_version = str(bundle.get("model_version", "unknown"))
    model_name = str(bundle.get("model_name", "unknown"))

    X_enc = featurizer.transform(df)
    raw_preds = np.asarray(model.predict(X_enc)).reshape(-1)
    predicted_labels = label_encoder.inverse_transform(raw_preds).tolist()
    classes = label_encoder.classes_.tolist()
    probas = model.predict_proba(X_enc)

    responses: list[PredictionResponse] = []
    for idx, label in enumerate(predicted_labels):
        class_idx = int(raw_preds[idx])
        prob_map = {
            str(cls): round(float(prob), 4) for cls, prob in zip(classes, probas[idx], strict=True)
        }
        shap_items = (
            explain_prediction(
                model, X_enc.iloc[[idx]], predicted_class_index=class_idx, top_k=top_k_shap
            )
            if include_shap
            else None
        )
        responses.append(
            PredictionResponse(
                predicted_mci_category=str(label),
                probabilities=prob_map,
                model_version=model_version,
                model_name=model_name,
                top_shap_features=shap_items,
            )
        )
    return responses
