# Toronto Crime Classification — Geospatial & Tabular ML

A production-grade geospatial and tabular machine learning system for classifying Toronto Major Crime Indicators (`MCI_CATEGORY`) from incident time, geographic coordinates, and contextual features.

Originally developed as an exploratory notebook ([toronto_crime_classification_ML.ipynb](toronto_crime_classification_ML.ipynb)), the project is structured as an installable Python package with `uv`, Pydantic schema validation, cyclical temporal & spatial clustering features, Optuna hyperparameter tuning across LightGBM/XGBoost/CatBoost, probability calibration, SHAP explainability, a FastAPI service, an interactive Streamlit + PyDeck map dashboard, Docker support, and GitHub Actions CI.

## Architecture

```mermaid
flowchart LR
    A["Raw MCI CSV / API JSON"] --> B["Data Cleaning & Pydantic Validation"]
    B --> C["GeospatialCrimeFeaturizer<br/>(sin/cos time, Ontario holidays, KMeans clusters, Haversine)"]
    C --> D["Optuna Tuning (Macro-F1)<br/>LightGBM / XGBoost / CatBoost"]
    D --> E["CalibratedClassifierCV + Versioned Artifacts<br/>(artifacts/v.../ & artifacts/latest/)"]
    E --> F["FastAPI (/predict, /predict/batch, /health)"]
    E --> G["Streamlit + PyDeck Map Dashboard"]
    E --> H["SHAP TreeExplainer<br/>(Global & Per-Prediction)"]
```

## Problem & Dataset

- **Task**: 5-class classification of `MCI_CATEGORY` (`Assault`, `Auto Theft`, `Break and Enter`, `Robbery`, `Theft Over`)
- **Dataset**: Toronto Major Crime Indicators (`major-crime-indicators.csv`, Kaggle: `mohammadbadi/crimes-in-toronto`, 2014–2024)
  - Raw: 420,200 rows × 29 columns
  - Cleaned: 413,904 rows (after dropping occurrence/ID columns and ~6,296 rows missing `LONG_WGS84`/`LAT_WGS84`)
  - Split: 80% train (331,123) / 20% test (82,781), stratified on `MCI_CATEGORY` (`random_state=42`)

### Notebook Baseline Benchmarks (82,781 Test Rows)

| Model | Accuracy | Macro Avg F1 | Weighted Avg F1 | Notes |
| --- | --- | --- | --- | --- |
| Logistic Regression (`StandardScaler`) | 61.58% | 0.37 | 0.57 | Baseline; fails on minority `Theft Over` |
| **Random Forest (`class_weight="balanced"`)** | **70.53%** | **0.52** | **0.68** | Best notebook baseline |
| XGBoost (default) | 66.57% | 0.44 | 0.63 | Strong on majority classes |

### Production Feature Engineering (`GeospatialCrimeFeaturizer`)

All stateful transformers are fitted exclusively on training data:
- **Cyclical Temporal Features**: `hour_sin`, `hour_cos`, `dow_sin`, `dow_cos`, `month_sin`, `month_cos`
- **Calendar & Context Indicators**: `is_weekend`, `is_night` (22:00–05:59), `is_holiday` (Canada/Ontario statutory holidays via `holidays`)
- **Geospatial Features**:
  - `dist_downtown_km`: Haversine distance to Downtown Toronto (`43.6532, -79.3832`)
  - `spatial_cluster`: `MiniBatchKMeans` coordinate clusters (`LAT_WGS84`, `LONG_WGS84`)
  - `dist_cluster_km`: Haversine distance to assigned cluster centroid
- **Categorical Encoding**: `OneHotEncoder(handle_unknown="ignore")` over `DIVISION`, `NEIGHBOURHOOD_140`, `LOCATION_TYPE`, `PREMISES_TYPE`, and `spatial_cluster`

## Project Structure

```text
.
├── .github/workflows/ci.yml            # Ruff lint/format + Pytest CI
├── Dockerfile                          # Containerized FastAPI service
├── pyproject.toml                      # uv, Ruff, and Pytest configuration
├── requirements.txt                    # Pinned dependencies
├── app.py                              # CLI inference tool
├── dashboard.py                        # Streamlit + PyDeck interactive map & predictor
├── src/toronto_crime/
│   ├── config.py                       # Paths, constants, Toronto bounds
│   ├── schemas.py                      # Pydantic v2 input/output/metadata schemas
│   ├── data.py                         # CSV loading, cleaning, range validation
│   ├── features.py                     # Cyclical temporal + KMeans/Haversine featurizer
│   ├── train.py                        # Optuna macro-F1 tuning + calibration + versioning
│   ├── evaluate.py                     # Macro-F1, per-class metrics, log-loss, Brier score
│   ├── explain.py                      # SHAP TreeExplainer (global + per-prediction)
│   ├── predict.py                      # Validated inference with calibrated probabilities
│   └── api.py                          # FastAPI service (/health, /predict, /predict/batch)
└── tests/
    ├── test_pipeline.py                # Unit & end-to-end training/CLI/SHAP tests
    └── test_api.py                     # FastAPI TestClient integration tests
```

## Setup (with `uv`)

```bash
uv venv --python 3.11 .venv
.venv\Scripts\activate
uv pip install -r requirements.txt
uv pip install -e ".[dev]"
```

## Usage

### 1. Train & Benchmark Models (Optuna + Calibration + SHAP)

```bash
python -m src.toronto_crime.train \
  --data-path data/major-crime-indicators.csv \
  --models lightgbm xgboost catboost \
  --n-trials 15 \
  --output-dir artifacts
```

This tunes each model for **macro-F1** with balanced class/sample weights, calibrates probabilities via `CalibratedClassifierCV`, saves versioned artifacts under `artifacts/<version>/` (`model.joblib`, `metadata.json`, `metrics.json`, `benchmark.json`, `confusion_matrix.png`, `shap_summary.png`), and updates `artifacts/latest/`.

### 2. Run the FastAPI Service

```bash
uvicorn src.toronto_crime.api:app --host 0.0.0.0 --port 8000
```

Example request:

```bash
curl -X POST "http://localhost:8000/predict?include_shap=true" \
  -H "Content-Type: application/json" \
  -d '{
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
    "LAT_WGS84": 43.6491
  }'
```

### 3. Launch the Interactive Map Dashboard

```bash
streamlit run dashboard.py
```

Includes a PyDeck Toronto hotspot map, Plotly hourly/category charts, and a live prediction form with SHAP explanations.

### 4. CLI Inference

```bash
python app.py --input-json incident.json --include-shap --json
```

### 5. Docker

```bash
docker build -t toronto-crime-api .
docker run -p 8000:8000 -v $(pwd)/artifacts:/app/artifacts toronto-crime-api
```

### 6. Lint & Test

```bash
ruff check .
ruff format --check .
pytest -v
```
