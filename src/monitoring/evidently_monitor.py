"""
Evidently AI monitoring script
Generates data drift, target drift, and performance reports.
"""
from __future__ import annotations

import argparse
import json
import logging
from datetime import datetime
from pathlib import Path

import pandas as pd

logger = logging.getLogger(__name__)
logging.basicConfig(level=logging.INFO)


def _import_evidently():
    try:
        from evidently.report import Report
        from evidently.metric_preset import (
            DataDriftPreset,
            TargetDriftPreset,
            ClassificationPerformancePreset,
            DataQualityPreset,
        )
    except Exception as exc:  # pragma: no cover - optional dependency
        raise RuntimeError(
            "Evidently is not installed. Install it with:\n"
            "pip install -r requirements-monitoring.txt"
        ) from exc

    try:
        from evidently import ColumnMapping
    except Exception:  # pragma: no cover - compatibility
        from evidently.pipeline.column_mapping import ColumnMapping

    try:
        from evidently.test_suite import TestSuite
        from evidently.test_preset import DataDriftTestPreset, DataQualityTestPreset
    except Exception:
        TestSuite = None
        DataDriftTestPreset = None
        DataQualityTestPreset = None

    return {
        "Report": Report,
        "DataDriftPreset": DataDriftPreset,
        "TargetDriftPreset": TargetDriftPreset,
        "ClassificationPerformancePreset": ClassificationPerformancePreset,
        "DataQualityPreset": DataQualityPreset,
        "ColumnMapping": ColumnMapping,
        "TestSuite": TestSuite,
        "DataDriftTestPreset": DataDriftTestPreset,
        "DataQualityTestPreset": DataQualityTestPreset,
    }


def guess_target_column(df: pd.DataFrame, explicit_target: str | None) -> str | None:
    if explicit_target:
        return explicit_target if explicit_target in df.columns else None
    candidates = [
        "default.payment.next.month",
        "default payment next month",
        "default",
        "target",
    ]
    for col in candidates:
        if col in df.columns:
            return col
    return None


def infer_feature_types(df: pd.DataFrame, target: str | None, prediction: str | None):
    excluded = {c for c in [target, prediction] if c}
    numeric_features = []
    categorical_features = []
    for col in df.columns:
        if col in excluded:
            continue
        if pd.api.types.is_numeric_dtype(df[col]):
            numeric_features.append(col)
        else:
            categorical_features.append(col)
    return numeric_features, categorical_features


def build_reports(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    target_col: str | None,
    prediction_col: str | None,
    output_dir: Path,
):
    ev = _import_evidently()
    ColumnMapping = ev["ColumnMapping"]
    Report = ev["Report"]

    numeric_features, categorical_features = infer_feature_types(
        reference_df, target_col, prediction_col
    )

    column_mapping = ColumnMapping(
        target=target_col,
        prediction=prediction_col,
        numerical_features=numeric_features,
        categorical_features=categorical_features,
    )

    metrics = [
        ev["DataDriftPreset"](),
        ev["DataQualityPreset"](),
    ]
    if target_col:
        metrics.append(ev["TargetDriftPreset"]())
    if target_col and prediction_col:
        metrics.append(ev["ClassificationPerformancePreset"]())

    report = Report(metrics=metrics)
    report.run(
        reference_data=reference_df,
        current_data=current_df,
        column_mapping=column_mapping,
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir.mkdir(parents=True, exist_ok=True)

    report_html = output_dir / f"evidently_report_{timestamp}.html"
    report_json = output_dir / f"evidently_report_{timestamp}.json"

    report.save_html(str(report_html))
    with open(report_json, "w", encoding="utf-8") as f:
        json.dump(report.as_dict(), f, ensure_ascii=False, indent=2)

    logger.info("Evidently report saved: %s", report_html)
    logger.info("Evidently report JSON saved: %s", report_json)

    TestSuite = ev["TestSuite"]
    if TestSuite and ev["DataDriftTestPreset"] and ev["DataQualityTestPreset"]:
        test_suite = TestSuite(
            tests=[ev["DataDriftTestPreset"](), ev["DataQualityTestPreset"]()]
        )
        test_suite.run(
            reference_data=reference_df,
            current_data=current_df,
            column_mapping=column_mapping,
        )
        tests_html = output_dir / f"evidently_tests_{timestamp}.html"
        test_suite.save_html(str(tests_html))
        logger.info("Evidently test suite saved: %s", tests_html)


def main():
    parser = argparse.ArgumentParser(description="Evidently AI drift monitoring")
    parser.add_argument("--baseline", type=str, default="data/processed/train.csv")
    parser.add_argument("--current", type=str, default="data/processed/test.csv")
    parser.add_argument("--output-dir", type=str, default="reports/monitoring")
    parser.add_argument("--target-col", type=str, default=None)
    parser.add_argument("--prediction-col", type=str, default=None)
    args = parser.parse_args()

    baseline_path = Path(args.baseline)
    current_path = Path(args.current)
    output_dir = Path(args.output_dir)

    logger.info("Loading baseline data from %s", baseline_path)
    reference_df = pd.read_csv(baseline_path)

    logger.info("Loading current data from %s", current_path)
    current_df = pd.read_csv(current_path)

    target_col = guess_target_column(reference_df, args.target_col)
    prediction_col = args.prediction_col if args.prediction_col in reference_df.columns else None

    build_reports(reference_df, current_df, target_col, prediction_col, output_dir)


if __name__ == "__main__":
    main()
