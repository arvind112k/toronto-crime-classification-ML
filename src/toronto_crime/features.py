"""Temporal and geospatial feature engineering for Toronto Crime Classification."""

from __future__ import annotations

import re

import holidays
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import OneHotEncoder

from src.toronto_crime.config import (
    CATEGORICAL_FEATURES,
    DEFAULT_N_SPATIAL_CLUSTERS,
    DOW_TO_NUM,
    MONTH_TO_NUM,
    RANDOM_STATE,
    RAW_FEATURE_COLUMNS,
    TORONTO_CENTER_LAT,
    TORONTO_CENTER_LON,
)


def _sanitize_feature_names(names: list[str]) -> list[str]:
    """Replace special JSON characters so feature names work with LightGBM/XGBoost/CatBoost."""
    sanitized: list[str] = []
    seen: dict[str, int] = {}
    for name in names:
        clean = re.sub(r"[^A-Za-z0-9_]+", "_", name).strip("_") or "feature"
        if clean in seen:
            seen[clean] += 1
            clean = f"{clean}_{seen[clean]}"
        else:
            seen[clean] = 0
        sanitized.append(clean)
    return sanitized


def _haversine_km(
    lat1: np.ndarray | float,
    lon1: np.ndarray | float,
    lat2: float,
    lon2: float,
) -> np.ndarray:
    """Vectorized Haversine distance in kilometers."""
    r_km = 6371.0
    lat1_rad = np.radians(lat1)
    lon1_rad = np.radians(lon1)
    lat2_rad = np.radians(lat2)
    lon2_rad = np.radians(lon2)

    dlat = lat2_rad - lat1_rad
    dlon = lon2_rad - lon1_rad
    a = np.sin(dlat / 2.0) ** 2 + np.cos(lat1_rad) * np.cos(lat2_rad) * np.sin(dlon / 2.0) ** 2
    return 2.0 * r_km * np.arcsin(np.sqrt(a))


class GeospatialCrimeFeaturizer(BaseEstimator, TransformerMixin):
    """Builds cyclical temporal, Ontario holiday/weekend, and spatial cluster features.

    All learned state (KMeans spatial clusters and OneHotEncoder categories) is fitted
    exclusively on training data to prevent data leakage.
    """

    def __init__(
        self,
        n_spatial_clusters: int = DEFAULT_N_SPATIAL_CLUSTERS,
        random_state: int = RANDOM_STATE,
    ) -> None:
        self.n_spatial_clusters = n_spatial_clusters
        self.random_state = random_state
        self.kmeans_: MiniBatchKMeans | None = None
        self.encoder_: OneHotEncoder | None = None
        self.feature_names_: list[str] | None = None
        self._ontario_holidays = holidays.country_holidays("CA", subdiv="ON")

    def _compute_base_features(self, X: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in RAW_FEATURE_COLUMNS if c not in X.columns]
        if missing:
            raise ValueError(f"Missing required feature columns: {missing}")

        df = X[RAW_FEATURE_COLUMNS].copy()
        month_num = df["REPORT_MONTH"].astype(str).str.strip().map(MONTH_TO_NUM)
        dow_num = df["REPORT_DOW"].astype(str).str.strip().map(DOW_TO_NUM)

        if month_num.isna().any():
            bad = df.loc[month_num.isna(), "REPORT_MONTH"].unique().tolist()
            raise ValueError(f"Unrecognized REPORT_MONTH values: {bad}")
        if dow_num.isna().any():
            bad = df.loc[dow_num.isna(), "REPORT_DOW"].unique().tolist()
            raise ValueError(f"Unrecognized REPORT_DOW values: {bad}")

        hour = pd.to_numeric(df["REPORT_HOUR"], errors="raise").astype(float)
        day = pd.to_numeric(df["REPORT_DAY"], errors="raise").astype(float)
        year = pd.to_numeric(df["REPORT_YEAR"], errors="raise").astype(float)
        lat = pd.to_numeric(df["LAT_WGS84"], errors="raise").astype(float)
        lon = pd.to_numeric(df["LONG_WGS84"], errors="raise").astype(float)

        # Cyclical temporal encodings
        hour_sin = np.sin(2.0 * np.pi * hour / 24.0)
        hour_cos = np.cos(2.0 * np.pi * hour / 24.0)
        dow_sin = np.sin(2.0 * np.pi * dow_num / 7.0)
        dow_cos = np.cos(2.0 * np.pi * dow_num / 7.0)
        month_sin = np.sin(2.0 * np.pi * (month_num - 1) / 12.0)
        month_cos = np.cos(2.0 * np.pi * (month_num - 1) / 12.0)

        # Weekend and Ontario statutory holiday indicators
        is_weekend = (dow_num >= 5).astype(float)
        is_night = ((hour >= 22) | (hour <= 5)).astype(float)

        dates = pd.to_datetime(
            {
                "year": year.astype(int),
                "month": month_num.astype(int),
                "day": day.astype(int),
            },
            errors="coerce",
        )
        is_holiday = dates.map(
            lambda d: float(d.date() in self._ontario_holidays) if pd.notna(d) else 0.0
        )

        # Spatial distance to Downtown Toronto
        dist_downtown_km = _haversine_km(
            lat.to_numpy(),
            lon.to_numpy(),
            TORONTO_CENTER_LAT,
            TORONTO_CENTER_LON,
        )

        numeric_df = pd.DataFrame(
            {
                "REPORT_YEAR": year,
                "REPORT_DAY": day,
                "REPORT_HOUR": hour,
                "LONG_WGS84": lon,
                "LAT_WGS84": lat,
                "hour_sin": hour_sin,
                "hour_cos": hour_cos,
                "dow_sin": dow_sin,
                "dow_cos": dow_cos,
                "month_sin": month_sin,
                "month_cos": month_cos,
                "is_weekend": is_weekend,
                "is_night": is_night,
                "is_holiday": is_holiday,
                "dist_downtown_km": dist_downtown_km,
            },
            index=df.index,
        )
        return numeric_df

    def fit(self, X: pd.DataFrame, y: pd.Series | None = None) -> GeospatialCrimeFeaturizer:
        """Fit spatial KMeans clustering and OneHotEncoder on training data."""
        base_df = self._compute_base_features(X)
        coords = base_df[["LAT_WGS84", "LONG_WGS84"]].to_numpy()

        effective_clusters = min(self.n_spatial_clusters, max(1, len(coords)))
        self.kmeans_ = MiniBatchKMeans(
            n_clusters=effective_clusters,
            random_state=self.random_state,
            n_init=3,
        )
        clusters = self.kmeans_.fit_predict(coords)

        cat_df = X[CATEGORICAL_FEATURES].astype(str).apply(lambda s: s.str.strip()).copy()
        cat_df["spatial_cluster"] = clusters.astype(str)

        self.encoder_ = OneHotEncoder(
            handle_unknown="ignore",
            sparse_output=False,
            dtype=np.float64,
        )
        encoded_cats = self.encoder_.fit_transform(cat_df)
        cat_names = _sanitize_feature_names(
            self.encoder_.get_feature_names_out([*CATEGORICAL_FEATURES, "spatial_cluster"]).tolist()
        )
        self.cat_feature_names_ = cat_names

        self.feature_names_ = [*base_df.columns.tolist(), "dist_cluster_km", *cat_names]
        # Ensure attribute dimensions match
        if encoded_cats.shape[1] != len(cat_names):
            raise RuntimeError("Mismatch between encoded categories and feature names.")
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        """Transform raw incident records into engineered tabular + geospatial features."""
        if self.kmeans_ is None or self.encoder_ is None or self.feature_names_ is None:
            raise RuntimeError("GeospatialCrimeFeaturizer must be fitted before transform().")

        base_df = self._compute_base_features(X)
        coords = base_df[["LAT_WGS84", "LONG_WGS84"]].to_numpy()

        clusters = self.kmeans_.predict(coords)
        # Distance to assigned cluster centroid in km
        centers = self.kmeans_.cluster_centers_[clusters]
        dist_cluster_km = np.array(
            [
                float(_haversine_km(lat, lon, c_lat, c_lon))
                for (lat, lon), (c_lat, c_lon) in zip(coords, centers, strict=True)
            ]
        )

        cat_df = X[CATEGORICAL_FEATURES].astype(str).apply(lambda s: s.str.strip()).copy()
        cat_df["spatial_cluster"] = clusters.astype(str)
        encoded_cats = self.encoder_.transform(cat_df)
        cat_names = getattr(
            self,
            "cat_feature_names_",
            _sanitize_feature_names(
                self.encoder_.get_feature_names_out(
                    [*CATEGORICAL_FEATURES, "spatial_cluster"]
                ).tolist()
            ),
        )

        out = pd.concat(
            [
                base_df.reset_index(drop=True),
                pd.DataFrame({"dist_cluster_km": dist_cluster_km}),
                pd.DataFrame(encoded_cats, columns=cat_names),
            ],
            axis=1,
        )
        return out
