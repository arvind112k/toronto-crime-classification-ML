"""Training, Optuna tuning, probability calibration, and versioned artifact persistence."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime
from pathlib import Path
import shutil
import subprocess
from typing import Any, Literal

from catboost import CatBoostClassifier
import joblib
from lightgbm import LGBMClassifier
import numpy as np
import optuna
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

from src.toronto_crime.config import (
    DEFAULT_ARTIFACTS_DIR,
    DEFAULT_N_SPATIAL_CLUSTERS,
    FEATURE_SCHEMA_VERSION,
    RANDOM_STATE,
    TEST_SIZE,
)
from src.toronto_crime.data import clean_data, load_raw_data, split_features_target
from src.toronto_crime.evaluate import (
    evaluate_predictions,
    save_confusion_matrix_plot,
    save_metrics,
)
from src.toronto_crime.explain import save_global_shap_summary
from src.toronto_crime.features import GeospatialCrimeFeaturizer
from src.toronto_crime.schemas import ModelArtifactMetadata

optuna.logging.set_verbosity(optuna.logging.WARNING)

ModelFamily = Literal["lightgbm", "xgboost", "catboost"]


def _get_git_sha() -> str | None:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        )
        return out.strip()
    except Exception:
        return None


def _build_estimator(
    model_name: ModelFamily,
    params: dict[str, Any],
    n_classes: int,
    random_state: int = RANDOM_STATE,
) -> Any:
    if model_name == "lightgbm":
        return LGBMClassifier(
            objective="multiclass",
            num_class=n_classes,
            class_weight="balanced",
            random_state=random_state,
            n_jobs=-1,
            verbose=-1,
            **params,
        )
    if model_name == "xgboost":
        return XGBClassifier(
            objective="multi:softprob",
            num_class=n_classes,
            eval_metric="mlogloss",
            random_state=random_state,
            n_jobs=-1,
            **params,
        )
    if model_name == "catboost":
        return CatBoostClassifier(
            loss_function="MultiClass",
            auto_class_weights="Balanced",
            random_seed=random_state,
            verbose=0,
            thread_count=-1,
            **params,
        )
    raise ValueError(f"Unsupported model_name: {model_name}")


def _suggest_params(trial: optuna.Trial, model_name: ModelFamily) -> dict[str, Any]:
    if model_name == "lightgbm":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 80, 300),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 15, 63),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
        }
    if model_name == "xgboost":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 80, 300),
            "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.2, log=True),
            "max_depth": trial.suggest_int("max_depth", 3, 8),
            "subsample": trial.suggest_float("subsample", 0.7, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
        }
    if model_name == "catboost":
        return {
            "iterations": trial.suggest_int("iterations", 80, 250),
            "learning_rate": trial.suggest_float("learning_rate", 0.03, 0.2, log=True),
            "depth": trial.suggest_int("depth", 4, 8),
        }
    raise ValueError(f"Unsupported model_name: {model_name}")


def tune_and_fit_model(
    model_name: ModelFamily,
    X_train_enc: Any,
    y_train_enc: np.ndarray,
    n_classes: int,
    n_trials: int = 10,
    cv_folds: int = 3,
    calibrate: bool = True,
    random_state: int = RANDOM_STATE,
) -> tuple[Any, dict[str, Any]]:
    """Tune hyperparameters with Optuna (optimizing macro-F1), then fit and calibrate."""
    from sklearn.metrics import f1_score

    effective_folds = min(cv_folds, max(2, int(np.min(np.bincount(y_train_enc)))))

    def objective(trial: optuna.Trial) -> float:
        params = _suggest_params(trial, model_name)
        skf = StratifiedKFold(n_splits=effective_folds, shuffle=True, random_state=random_state)
        fold_scores: list[float] = []
        for tr_idx, val_idx in skf.split(X_train_enc, y_train_enc):
            X_tr, X_val = X_train_enc.iloc[tr_idx], X_train_enc.iloc[val_idx]
            y_tr, y_val = y_train_enc[tr_idx], y_train_enc[val_idx]

            est = _build_estimator(
                model_name, params, n_classes=n_classes, random_state=random_state
            )
            if model_name == "xgboost":
                sw = compute_sample_weight("balanced", y_tr)
                est.fit(X_tr, y_tr, sample_weight=sw)
            else:
                est.fit(X_tr, y_tr)

            preds = est.predict(X_val)
            preds_arr = np.asarray(preds).reshape(-1)
            fold_scores.append(float(f1_score(y_val, preds_arr, average="macro", zero_division=0)))

        return float(np.mean(fold_scores))

    if n_trials > 0:
        study = optuna.create_study(
            direction="maximize",
            sampler=optuna.samplers.TPESampler(seed=random_state),
        )
        study.optimize(objective, n_trials=n_trials)
        best_params = study.best_params
    else:
        best_params = {}

    base_estimator = _build_estimator(
        model_name,
        best_params,
        n_classes=n_classes,
        random_state=random_state,
    )

    if calibrate:
        cal_folds = min(3, max(2, int(np.min(np.bincount(y_train_enc)))))
        calibrated = CalibratedClassifierCV(
            estimator=base_estimator,
            method="sigmoid",
            cv=cal_folds,
        )
        if model_name == "xgboost":
            sw = compute_sample_weight("balanced", y_train_enc)
            calibrated.fit(X_train_enc, y_train_enc, sample_weight=sw)
        else:
            calibrated.fit(X_train_enc, y_train_enc)
        return calibrated, best_params

    if model_name == "xgboost":
        sw = compute_sample_weight("balanced", y_train_enc)
        base_estimator.fit(X_train_enc, y_train_enc, sample_weight=sw)
    else:
        base_estimator.fit(X_train_enc, y_train_enc)
    return base_estimator, best_params


def train_and_benchmark(
    data_path: str | Path,
    models: list[ModelFamily] | None = None,
    output_dir: str | Path = DEFAULT_ARTIFACTS_DIR,
    n_trials: int = 8,
    n_spatial_clusters: int = DEFAULT_N_SPATIAL_CLUSTERS,
    calibrate: bool = True,
    save_plots: bool = True,
    test_size: float = TEST_SIZE,
    random_state: int = RANDOM_STATE,
    version_tag: str | None = None,
) -> dict[str, Any]:
    """Run full geospatial featurization, multi-model Optuna benchmark, and versioned save."""
    model_list: list[ModelFamily] = models or ["lightgbm", "xgboost", "catboost"]

    raw_df = load_raw_data(data_path)
    cleaned_df = clean_data(raw_df)
    X, y = split_features_target(cleaned_df)

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )

    featurizer = GeospatialCrimeFeaturizer(
        n_spatial_clusters=n_spatial_clusters,
        random_state=random_state,
    )
    X_train_enc = featurizer.fit_transform(X_train)
    X_test_enc = featurizer.transform(X_test)

    label_encoder = LabelEncoder()
    y_train_enc = label_encoder.fit_transform(y_train)
    classes = label_encoder.classes_.tolist()
    n_classes = len(classes)

    benchmark_results: dict[str, dict[str, Any]] = {}
    best_model_name: ModelFamily | None = None
    best_model_obj: Any = None
    best_macro_f1 = -1.0
    best_params_winner: dict[str, Any] = {}
    best_metrics_winner: dict[str, Any] = {}

    for m_name in model_list:
        fitted_model, best_params = tune_and_fit_model(
            model_name=m_name,
            X_train_enc=X_train_enc,
            y_train_enc=y_train_enc,
            n_classes=n_classes,
            n_trials=n_trials,
            calibrate=calibrate,
            random_state=random_state,
        )
        y_pred_enc = np.asarray(fitted_model.predict(X_test_enc)).reshape(-1)
        y_pred = label_encoder.inverse_transform(y_pred_enc)
        y_proba = fitted_model.predict_proba(X_test_enc)

        metrics = evaluate_predictions(y_test, y_pred, labels=classes, y_proba=y_proba)
        benchmark_results[m_name] = {
            "accuracy": metrics["accuracy"],
            "macro_f1": metrics["macro_f1"],
            "weighted_f1": metrics["weighted_f1"],
            "log_loss": metrics.get("log_loss"),
            "brier_score": metrics.get("brier_score"),
            "best_params": best_params,
        }

        if metrics["macro_f1"] > best_macro_f1:
            best_macro_f1 = metrics["macro_f1"]
            best_model_name = m_name
            best_model_obj = fitted_model
            best_params_winner = best_params
            best_metrics_winner = metrics

    assert best_model_name is not None

    timestamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
    model_version = version_tag or f"v{timestamp}"

    base_out = Path(output_dir)
    version_dir = base_out / model_version
    version_dir.mkdir(parents=True, exist_ok=True)

    metadata = ModelArtifactMetadata(
        model_version=model_version,
        model_name=best_model_name,
        feature_schema_version=FEATURE_SCHEMA_VERSION,
        created_at_utc=datetime.now(UTC).isoformat(),
        git_sha=_get_git_sha(),
        training_rows=int(len(X_train_enc)),
        test_rows=int(len(X_test_enc)),
        n_features=int(X_train_enc.shape[1]),
        classes=classes,
        best_params=best_params_winner,
        metrics={k: v for k, v in best_metrics_winner.items() if k != "classification_report_text"},
    )

    bundle = {
        "model": best_model_obj,
        "featurizer": featurizer,
        "label_encoder": label_encoder,
        "model_name": best_model_name,
        "model_version": model_version,
        "classes": classes,
        "metadata": metadata.model_dump(),
        "benchmark": benchmark_results,
    }

    model_path = version_dir / "model.joblib"
    joblib.dump(bundle, model_path)
    (version_dir / "metadata.json").write_text(metadata.model_dump_json(indent=2), encoding="utf-8")
    save_metrics(best_metrics_winner, version_dir / "metrics.json")
    save_metrics({"benchmark": benchmark_results}, version_dir / "benchmark.json")

    if save_plots:
        save_confusion_matrix_plot(
            best_metrics_winner["confusion_matrix"],
            labels=classes,
            output_path=version_dir / "confusion_matrix.png",
            title=f"Confusion Matrix - {best_model_name} ({model_version})",
        )
        sample_size = min(200, len(X_test_enc))
        save_global_shap_summary(
            best_model_obj,
            X_test_enc.sample(sample_size, random_state=random_state),
            output_path=version_dir / "shap_summary.png",
        )

    latest_dir = base_out / "latest"
    if latest_dir.exists():
        shutil.rmtree(latest_dir)
    shutil.copytree(version_dir, latest_dir)

    return {
        "model_version": model_version,
        "best_model": best_model_name,
        "model_path": str(model_path),
        "latest_model_path": str(latest_dir / "model.joblib"),
        "benchmark": benchmark_results,
        "metrics": best_metrics_winner,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark & train LightGBM, XGBoost, and CatBoost with Optuna."
    )
    parser.add_argument("--data-path", type=Path, required=True, help="Path to MCI CSV file")
    parser.add_argument(
        "--models",
        nargs="+",
        default=["lightgbm", "xgboost", "catboost"],
        choices=["lightgbm", "xgboost", "catboost"],
        help="Model families to benchmark",
    )
    parser.add_argument("--n-trials", type=int, default=8, help="Optuna trials per model")
    parser.add_argument(
        "--n-spatial-clusters",
        type=int,
        default=DEFAULT_N_SPATIAL_CLUSTERS,
        help="Number of KMeans spatial clusters",
    )
    parser.add_argument(
        "--no-calibrate", action="store_true", help="Disable probability calibration"
    )
    parser.add_argument("--no-plots", action="store_true", help="Disable confusion/SHAP plots")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_ARTIFACTS_DIR,
        help="Base directory for versioned artifacts",
    )
    parser.add_argument("--version-tag", type=str, default=None, help="Optional version tag")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    result = train_and_benchmark(
        data_path=args.data_path,
        models=args.models,
        output_dir=args.output_dir,
        n_trials=args.n_trials,
        n_spatial_clusters=args.n_spatial_clusters,
        calibrate=not args.no_calibrate,
        save_plots=not args.no_plots,
        version_tag=args.version_tag,
    )
    print(f"Best model: {result['best_model']} (version: {result['model_version']})")
    print(
        f"Macro F1: {result['metrics']['macro_f1']:.4f} | Accuracy: {result['metrics']['accuracy']:.4f}"
    )
    print("\nClassification Report:\n" + result["metrics"]["classification_report_text"])
    print(f"Saved versioned artifact to: {result['model_path']}")
    print(f"Updated latest artifact at: {result['latest_model_path']}")


if __name__ == "__main__":
    main()
