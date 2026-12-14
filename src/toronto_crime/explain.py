"""SHAP explainability utilities for global and per-prediction insights."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from catboost import CatBoostClassifier, Pool
import numpy as np
import pandas as pd
import shap
from sklearn.calibration import CalibratedClassifierCV

from src.toronto_crime.schemas import ShapContribution


def unwrap_tree_estimator(model: Any) -> Any:
    """Extract underlying tree estimator from CalibratedClassifierCV if wrapped."""
    if isinstance(model, CalibratedClassifierCV):
        if hasattr(model, "calibrated_classifiers_") and model.calibrated_classifiers_:
            return model.calibrated_classifiers_[0].estimator
        if hasattr(model, "estimator"):
            return model.estimator
    return model


def _extract_class_shap_values(
    shap_values: Any,
    class_index: int,
    row_index: int = 0,
) -> np.ndarray:
    """Normalize SHAP output across versions/tree libraries into a 1D array for one class."""
    if isinstance(shap_values, list):
        arr = np.asarray(shap_values[class_index])
        return arr[row_index].reshape(-1)

    arr = np.asarray(shap_values)
    if arr.ndim == 3:
        return arr[row_index, :, class_index].reshape(-1)
    if arr.ndim == 2:
        return arr[row_index].reshape(-1)
    return arr.reshape(-1)


def _compute_catboost_shap(model: CatBoostClassifier, X: pd.DataFrame) -> list[np.ndarray]:
    """Use CatBoost native ShapValues to avoid shap.TreeExplainer C++ crashes on Windows."""
    raw = np.asarray(model.get_feature_importance(Pool(X), type="ShapValues"))
    if raw.ndim == 3:
        # Shape: (n_samples, n_classes, n_features + 1)
        return [raw[:, c, :-1] for c in range(raw.shape[1])]
    # Binary / 2D fallback: (n_samples, n_features + 1)
    return [raw[:, :-1]]


def explain_prediction(
    model: Any,
    X_encoded: pd.DataFrame,
    predicted_class_index: int,
    top_k: int = 5,
) -> list[ShapContribution]:
    """Compute top-k SHAP feature contributions for a single encoded prediction row."""
    base_estimator = unwrap_tree_estimator(model)
    row_df = X_encoded.iloc[[0]]

    if isinstance(base_estimator, CatBoostClassifier):
        cb_shap = _compute_catboost_shap(base_estimator, row_df)
        idx = min(predicted_class_index, len(cb_shap) - 1)
        row_shap = cb_shap[idx][0].reshape(-1)
    else:
        explainer = shap.TreeExplainer(base_estimator)
        shap_values = explainer.shap_values(row_df)
        row_shap = _extract_class_shap_values(
            shap_values,
            class_index=predicted_class_index,
            row_index=0,
        )

    feature_names = X_encoded.columns.tolist()
    row_values = row_df.iloc[0].to_numpy(dtype=float)

    top_indices = np.argsort(np.abs(row_shap))[::-1][:top_k]
    return [
        ShapContribution(
            feature=str(feature_names[idx]),
            shap_value=round(float(row_shap[idx]), 5),
            feature_value=round(float(row_values[idx]), 5),
        )
        for idx in top_indices
    ]


def save_global_shap_summary(
    model: Any,
    X_sample: pd.DataFrame,
    output_path: str | Path,
    max_display: int = 20,
) -> Path:
    """Compute and save a global SHAP bar summary plot."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    base_estimator = unwrap_tree_estimator(model)
    if isinstance(base_estimator, CatBoostClassifier):
        shap_values: Any = _compute_catboost_shap(base_estimator, X_sample)
    else:
        explainer = shap.TreeExplainer(base_estimator)
        shap_values = explainer.shap_values(X_sample)

    plt.figure(figsize=(10, 7))
    shap.summary_plot(
        shap_values,
        X_sample,
        plot_type="bar",
        max_display=max_display,
        show=False,
    )
    plt.tight_layout()
    plt.savefig(path, dpi=150, bbox_inches="tight")
    plt.close()
    return path
