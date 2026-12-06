"""Evaluate masked event-attribute presence labels using the shared model API.

Run with ``python src/main/events/predict_event_attr.py``; configure paths below.
Like predict_obj_attr.py, this evaluates a stratified 10% mask for seeds 42--44
and writes per-run, per-file, and overall binary classification metrics.
It predicts presence (0/1), not attribute values or attribute names.

Targets are event_attr__*__exists columns produced by json_to_csv.py. These flags
represent attribute-key presence, including keys with null or blank values.
Unknown flags are excluded from evaluation. Older CSVs without these flags must
be regenerated from JSON into a new output directory (the converter skips existing
files). No source CSV is modified.

The selected value and its companion flags, event_id, and (by default)
event_activity are excluded from predictors to limit target/identifier leakage.
"""

from __future__ import annotations

import gc
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

if __package__:
    from ..model_api import create_model
    from ..objects.predict_obj_attr import (
        aggregate_results,
        calculate_metrics,
        detect_delimiter,
        stratified_mask_indices,
        write_run_checkpoint,
    )
else:
    # Allow direct execution from any working directory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from src.main.model_api import create_model
    from src.main.objects.predict_obj_attr import (
        aggregate_results,
        calculate_metrics,
        detect_delimiter,
        stratified_mask_indices,
        write_run_checkpoint,
    )


ROOT = Path(__file__).resolve().parents[3]
MANUFACTURING_DIR = ROOT / "Manufacturing"
LOGISTICS_DIR = ROOT / "Logistics"
INPUT_DIR = MANUFACTURING_DIR / "manufact_tabular"
INPUT_PATTERNS = ("event_level.csv", "event_level_*.csv")
OUTPUT_DIR = MANUFACTURING_DIR / "results_event_attribute"
MISSING_RATE = 0.10
SEEDS = (42, 43, 44)
MAX_CONTEXT_SIZE = 2048
BAGGING = 1
KEEP_EVENT_ID = False
KEEP_TARGET_VALUE = False
WITH_EVENT_ACTIVITY = False
FLAG_SUFFIXES = ("__exists", "__applicable", "__exits")


def load_event_table(path: Path) -> pd.DataFrame:
    df = pd.read_csv(
        path, sep=detect_delimiter(path), low_memory=False, encoding="utf-8-sig"
    )
    df.columns = [str(column).strip() for column in df.columns]
    if "event_activity" not in df.columns:
        raise KeyError(f"Required column 'event_activity' is missing from {path}.")
    if "event_id" in df.columns and df["event_id"].duplicated().any():
        raise ValueError(f"{path.name}: expected one row per event_id.")
    return df


def find_targets(df: pd.DataFrame) -> list[str]:
    """Find presence columns with at least one observed binary label."""
    targets = []
    for column in df.columns:
        if column.startswith("event_attr__") and column.endswith("__exists"):
            observed = pd.to_numeric(df[column], errors="coerce").dropna()
            if not observed.empty and observed.isin([0, 1]).all():
                targets.append(column)
    return targets


def eligible_rows(df: pd.DataFrame, target: str):
    numeric = pd.to_numeric(df[target], errors="coerce")
    valid = numeric.isin([0, 1])
    return (
        df.loc[valid].reset_index(drop=True),
        numeric.loc[valid].astype(np.int64).reset_index(drop=True),
        int((~valid).sum()),
    )


def make_features(
    df: pd.DataFrame,
    target: str,
    keep_event_id: bool = False,
    keep_target_value: bool = False,
    with_event_activity: bool = False,
) -> pd.DataFrame:
    value_column = target.removesuffix("__exists")
    drop = [target, *(f"{value_column}{suffix}" for suffix in FLAG_SUFFIXES)]
    if not keep_target_value:
        drop.append(value_column)
    if not keep_event_id:
        drop.append("event_id")
    if not with_event_activity:
        drop.append("event_activity")
    features = df.drop(columns=drop, errors="ignore").dropna(axis=1, how="all").copy()
    if features.shape[1] == 0:
        raise ValueError("No predictor columns remain after leakage filtering.")
    return features


def positive_probabilities(model, X_query: pd.DataFrame) -> np.ndarray:
    probabilities = np.asarray(model.predict_proba(X_query))
    classes = pd.to_numeric(pd.Series(model.classes_), errors="coerce").to_numpy()
    if probabilities.shape != (len(X_query), len(classes)):
        raise ValueError("Probability dimensions do not match query rows/classes_.")
    positive = np.flatnonzero(classes == 1)
    if len(positive) != 1:
        raise ValueError("Cannot identify the probability column for class 1.")
    return probabilities[:, positive[0]].astype(float)


def clear_model_cache() -> None:
    """Call after releasing the caller's model reference."""
    gc.collect()
    try:
        import torch
    except ImportError:
        return
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def main() -> None:
    if not 0 < MISSING_RATE < 1:
        raise ValueError("MISSING_RATE must be strictly between 0 and 1.")
    input_dir = INPUT_DIR.expanduser().resolve()
    output_dir = OUTPUT_DIR.expanduser().resolve()
    if not input_dir.is_dir():
        raise SystemExit(f"Input directory does not exist: {input_dir}")
    files = sorted({
        path
        for pattern in INPUT_PATTERNS
        for path in input_dir.glob(pattern)
        if path.is_file() and output_dir not in path.parents
    })
    if not files:
        raise SystemExit(f"No files matching {INPUT_PATTERNS!r} found in {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    per_run_path = output_dir / "per_run_metrics.csv"
    skipped_path = output_dir / "skipped_file_targets.csv"
    records = []
    skipped = []
    print(f"Found {len(files)} input file(s). Missing rate: {MISSING_RATE:.1%}")

    for path in files:
        source = load_event_table(path)
        targets = find_targets(source)
        print(f"\n{path.name}: found {len(targets)} binary presence target(s)")
        if not targets:
            skipped.append({
                "file": path.name, "target": "",
                "reason": "no binary event_attr__*__exists targets; regenerate older CSVs with json_to_csv.py",
            })
        for target in targets:
            df, y, dropped = eligible_rows(source, target)
            n_positive = int(y.eq(1).sum())
            n_negative = int(y.eq(0).sum())
            activities = sorted({
                str(value).strip()
                for value in df.loc[y.eq(1), "event_activity"].dropna()
                if str(value).strip()
            })
            details = {
                "file": path.name, "target": target,
                "label_source": "explicit_flag",
                "n_rows": len(df), "n_positive": n_positive,
                "n_negative": n_negative,
                "n_positive_event_activities": len(activities),
                "positive_event_activities": "|".join(activities),
                "excluded_invalid_target_rows": dropped,
            }
            reason = None
            if min(n_positive, n_negative) < 2:
                reason = "each class requires at least 2 events for stratified evaluation"
            else:
                try:
                    X = make_features(
                        df, target, KEEP_EVENT_ID, KEEP_TARGET_VALUE, WITH_EVENT_ACTIVITY
                    )
                except ValueError as exc:
                    reason = str(exc)
            if reason:
                skipped.append({**details, "reason": reason})
                print(f"  {target}: SKIPPED - {reason}")
                continue

            for seed in SEEDS:
                context, query = stratified_mask_indices(y, MISSING_RATE, seed)
                X_context = X.iloc[context].reset_index(drop=True)
                y_context = y.iloc[context].reset_index(drop=True)
                X_query = X.iloc[query].reset_index(drop=True)
                y_query = y.iloc[query].to_numpy(dtype=np.int64)
                print(f"  {target} | seed={seed}: context={len(context)}, query={len(query)}")
                try:
                    model = create_model(
                        "classification", max_context_size=MAX_CONTEXT_SIZE,
                        bagging=BAGGING, seed=seed,
                    )
                except ImportError as exc:
                    raise SystemExit(
                        "Model backend dependencies are unavailable. Install the "
                        "backend configured in model_api.py before inference."
                    ) from exc
                try:
                    model.fit(X_context, y_context)
                    predictions = pd.to_numeric(
                        pd.Series(model.predict(X_query)), errors="raise"
                    ).to_numpy()
                    if not np.isin(predictions, [0, 1]).all():
                        raise ValueError("Expected binary presence predictions (0 or 1).")
                    scores = positive_probabilities(model, X_query)
                    metrics = calculate_metrics(y_query, predictions.astype(np.int64), scores)
                    metadata = model.metadata()
                finally:
                    del model
                    clear_model_cache()
                records.append({
                    **details, "seed": seed, "missing_rate": MISSING_RATE,
                    "n_context": len(context), "n_query": len(query),
                    "n_query_positive": int(y_query.sum()),
                    "n_query_negative": int(len(y_query) - y_query.sum()),
                    "positive_rate": float(y.mean()),
                    "max_context_size": MAX_CONTEXT_SIZE, "bagging": BAGGING,
                    "keep_event_id": KEEP_EVENT_ID,
                    "keep_target_value": KEEP_TARGET_VALUE,
                    "with_event_activity": WITH_EVENT_ACTIVITY,
                    "model_metadata": json.dumps(metadata, sort_keys=True),
                    **metrics,
                })
                write_run_checkpoint(records, per_run_path)
        if skipped:
            pd.DataFrame(skipped).to_csv(skipped_path, index=False)

    if not records:
        raise SystemExit(
            "No eligible file-target pairs remained after filtering. "
            f"See {skipped_path} for details."
        )
    per_file, overall = aggregate_results(pd.DataFrame(records))
    per_file.to_csv(output_dir / "per_file_mean_metrics.csv", index=False)
    overall.to_csv(output_dir / "overall_mean_std_across_files.csv", index=False)
    print(f"\nSaved results to: {output_dir}")


if __name__ == "__main__":
    main()
