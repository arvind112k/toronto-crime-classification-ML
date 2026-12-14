"""CLI inference script for Toronto Crime Classification."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from src.toronto_crime.config import DEFAULT_MODEL_PATH
from src.toronto_crime.predict import predict_incidents


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Predict Toronto crime category (MCI_CATEGORY) from time, location, and context.",
    )
    parser.add_argument(
        "--model-path",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help="Path to trained model bundle (default: artifacts/latest/model.joblib)",
    )
    parser.add_argument(
        "--input-json",
        type=str,
        default=None,
        help="JSON string or path to a JSON file containing one incident object or a list of incidents.",
    )
    parser.add_argument("--report-year", type=int, help="Year of report (e.g. 2024)")
    parser.add_argument("--report-month", type=str, help="Month name (e.g. January)")
    parser.add_argument("--report-day", type=int, help="Day of month (1-31)")
    parser.add_argument("--report-hour", type=int, help="Hour of day (0-23)")
    parser.add_argument("--report-dow", type=str, help="Day of week (e.g. Monday)")
    parser.add_argument("--division", type=str, help="Police division (e.g. D51)")
    parser.add_argument("--neighbourhood", type=str, help="Neighbourhood 140 name")
    parser.add_argument("--location-type", type=str, help="Location type")
    parser.add_argument("--premises-type", type=str, help="Premises type")
    parser.add_argument("--long", dest="long_wgs84", type=float, help="Longitude (e.g. -79.3908)")
    parser.add_argument("--lat", dest="lat_wgs84", type=float, help="Latitude (e.g. 43.6491)")
    parser.add_argument(
        "--include-shap",
        action="store_true",
        help="Include top SHAP feature contributions",
    )
    parser.add_argument("--json", action="store_true", help="Output prediction results as JSON.")
    return parser


def _parse_input_records(args: argparse.Namespace) -> dict[str, Any] | list[dict[str, Any]]:
    if args.input_json is not None:
        candidate = Path(args.input_json)
        raw_text = candidate.read_text(encoding="utf-8") if candidate.exists() else args.input_json
        return json.loads(raw_text)

    required_flags = {
        "REPORT_YEAR": args.report_year,
        "REPORT_MONTH": args.report_month,
        "REPORT_DAY": args.report_day,
        "REPORT_HOUR": args.report_hour,
        "REPORT_DOW": args.report_dow,
        "DIVISION": args.division,
        "NEIGHBOURHOOD_140": args.neighbourhood,
        "LOCATION_TYPE": args.location_type,
        "PREMISES_TYPE": args.premises_type,
        "LONG_WGS84": args.long_wgs84,
        "LAT_WGS84": args.lat_wgs84,
    }
    missing = [key for key, value in required_flags.items() if value is None]
    if missing:
        raise SystemExit(
            "Provide either --input-json or all feature flags. Missing: " + ", ".join(missing)
        )
    return required_flags


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    records = _parse_input_records(args)
    predictions = predict_incidents(
        records,
        model_path=args.model_path,
        include_shap=args.include_shap,
    )

    if args.json:
        serialized = [p.model_dump() for p in predictions]
        print(json.dumps(serialized if len(serialized) > 1 else serialized[0], indent=2))
    else:
        for idx, pred in enumerate(predictions, start=1):
            prefix = f"[Record {idx}] " if len(predictions) > 1 else ""
            print(
                f"{prefix}Predicted MCI_CATEGORY: {pred.predicted_mci_category} "
                f"(model={pred.model_name}, version={pred.model_version})"
            )
            sorted_probs = sorted(pred.probabilities.items(), key=lambda x: x[1], reverse=True)
            print("Calibrated class probabilities:")
            for cls, prob in sorted_probs:
                print(f"  - {cls}: {prob:.2%}")
            if pred.top_shap_features:
                print("Top SHAP drivers:")
                for item in pred.top_shap_features:
                    print(f"  - {item.feature}: {item.shap_value:+.4f} (val={item.feature_value})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
