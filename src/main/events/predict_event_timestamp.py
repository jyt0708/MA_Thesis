"""Predict masked event timestamps from event features and E2O object counts.

INPUT_DIR contains event_level_*.csv and matching e2o_level_*.csv tables. 
For seeds 42--44, hide approximately 10% of observed timestamps and regress 
fractional days relative to the mean context timestamp for each run.
Blank timestamps are excluded from evaluation; malformed observed timestamps
raise an error.

Each experiment must have:
- At least two context rows: 
  events whose timestamps remain visible as examples for the model.
- At least one masked row: 
  an event whose timestamp is hidden, predicted, and compared against its true value.

OUTPUT_DIR receives masked_predictions.csv, per-run and per-file metrics, and 
mean/SD across files after averaging seeds within a file.
MAE and RMSE are in hours. Predictions are also saved as UTC timestamps.
"""

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd

if __package__:
    from ..model_api import create_model
    from .predict_event_attr_value import regression_metrics
else:
    # Allow direct execution from any working directory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from src.main.model_api import create_model
    from src.main.events.predict_event_attr_value import regression_metrics


ROOT = Path(__file__).resolve().parents[3]

MANUFACTURING_DIR = ROOT / "Manufacturing" / "manufact_tabular"
LOGISTICS_DIR = ROOT / "Logistics" / "container_logistics_tabular"
INPUT_DIR = MANUFACTURING_DIR  # MANUFACTURING_DIR or LOGISTICS_DIR.
INPUT_PATTERN = "event_level_*.csv"
OUTPUT_DIR = INPUT_DIR.parent / "results_event_timestamp"

MISSING_RATE = 0.10
SEEDS = [42, 43, 44]
MAX_CONTEXT_SIZE = 2048
BAGGING = 1

TARGET = "event_timestamp"
RELATED_OBJECT_COUNT = "related_object_count"
FLAG_SUFFIXES = ("__exists", "__applicable", "__exits")
METRIC_COLUMNS = ["RMSE", "MAE", "R2", "MAPE_percent"]


def read_csv_auto(path, **kwargs):
    return pd.read_csv(
        path, sep=None, engine="python", encoding="utf-8-sig", **kwargs,
    )


def discover_files():
    input_dir = Path(INPUT_DIR).expanduser().resolve()
    return sorted({
        path.resolve()
        for path in input_dir.glob(INPUT_PATTERN)
        if path.is_file()
    })


def paired_e2o_path(event_path):
    event_path = Path(event_path)
    return event_path.with_name(
        "e2o_level_" + event_path.name.removeprefix("event_level_")
    )


def file_identity(path):
    path = Path(path).resolve()
    return path.relative_to(ROOT).as_posix() if path.is_relative_to(ROOT) else path.as_posix()


def numeric_timestamp_target(datetimes, time_origin):
    """Convert UTC timestamps to days from the context mean, retaining sub-day precision."""
    return (datetimes - time_origin).dt.total_seconds() / 86_400


def prepare_features(events, relations):
    """Join a distinct-object count."""
    if "event_id" not in events.columns:
        raise ValueError("Event table must contain event_id.")
    
    ids = events["event_id"].astype("string")
    if ids.isna().any() or ids.str.strip().eq("").any() or ids.duplicated().any():
        raise ValueError("Expected one row per event_id, with nonblank unique IDs.")
    
    if not {"event_id", "object_id"}.issubset(relations.columns):
        raise ValueError("E2O table must contain event_id and object_id.")

    pairs = relations[["event_id", "object_id"]].astype("string")
    
    valid = (
        pairs["event_id"].notna() & pairs["event_id"].str.strip().ne("")
        & pairs["object_id"].notna() & pairs["object_id"].str.strip().ne("")
    )
    
    counts = pairs.loc[valid].groupby("event_id")["object_id"].nunique()
    features = events.drop(
        columns=[TARGET, "event_id", *(f"{TARGET}{suffix}" for suffix in FLAG_SUFFIXES)],
        errors="ignore",
    ).copy()
    features[RELATED_OBJECT_COUNT] = ids.map(counts).fillna(0).astype("int64")
    return features


def run_one(events, relations, file_name, seed):
    if not 0 < MISSING_RATE < 1:
        raise ValueError("MISSING_RATE must be strictly between 0 and 1.")
    
    if TARGET not in events.columns:
        raise ValueError(f"{file_name}: missing {TARGET!r} column.")
    
    events = events.reset_index(drop=True)
    features = prepare_features(events, relations)
    observed = events[TARGET].notna() & events[TARGET].astype(str).str.strip().ne("")
    eligible = np.flatnonzero(observed.to_numpy())
    if len(eligible) < 3:
        warnings.warn(f"{file_name}: fewer than 3 observed timestamps; skipped.")
        return None
    datetimes = pd.to_datetime(
        events.loc[observed, TARGET], format="%Y-%m-%d %H:%M:%S", errors="raise", utc=True,
    )

    # Keep at least two regression context rows, and at least one masked row.
    n_mask = min(max(1, int(round(len(eligible) * MISSING_RATE))), len(eligible) - 2)
    query_idx = np.random.default_rng(seed).choice(eligible, size=n_mask, replace=False)
    context_idx = np.setdiff1d(eligible, query_idx)
    time_origin = datetimes.loc[context_idx].mean()
    y = numeric_timestamp_target(datetimes, time_origin)
    if not np.isfinite(y.to_numpy(dtype=float)).all():
        raise ValueError(f"{file_name}: observed timestamps must convert to finite days.")
    model = create_model(
        "regression", max_context_size=MAX_CONTEXT_SIZE, bagging=BAGGING, seed=seed,
    )
    model.fit(features.loc[context_idx].copy(), y.loc[context_idx])
    y_pred = np.asarray(model.predict(features.loc[query_idx].copy()), dtype=float)
    if y_pred.shape != (n_mask,) or not np.isfinite(y_pred).all():
        raise ValueError("Model must return one finite prediction per masked event.")
    y_true = y.loc[query_idx].to_numpy()
    metrics = regression_metrics(y_true, y_pred)
    metrics["MAE"] *= 24  # Convert the absolute error from days to hours.
    metrics["RMSE"] *= 24
    result = {
        "file": file_name,
        "target": TARGET,
        "task_type": "regression",
        "seed": seed,
        "missing_rate": MISSING_RATE,
        "n_events": len(events),
        "n_eligible": len(eligible),
        "n_context": len(context_idx),
        "n_masked": n_mask,
        **metrics,
    }
    predictions = pd.DataFrame({
        "file": file_name,
        "seed": seed,
        "event_id": events.loc[query_idx, "event_id"].to_numpy(),
        "true_timestamp": pd.to_datetime(
            events.loc[query_idx, TARGET], format="mixed", utc=True,
        ).to_numpy(),
        "predicted_timestamp": time_origin + pd.to_timedelta(y_pred, unit="D"),
        "true_days": y_true,
        "predicted_days": y_pred,
        "absolute_error_days": np.abs(y_true - y_pred),
    })
    return result, predictions


def save_results(results, predictions):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result_df = pd.DataFrame(results)
    result_df.to_csv(OUTPUT_DIR / "per_run_metrics.csv", index=False)
    pd.concat(predictions, ignore_index=True).to_csv(
        OUTPUT_DIR / "masked_predictions.csv", index=False,
    )
    per_file = result_df.groupby(["file", "target"])[METRIC_COLUMNS].mean().reset_index()
    per_file.to_csv(OUTPUT_DIR / "per_file_mean_metrics.csv", index=False)
    overall = per_file.groupby("target")[METRIC_COLUMNS].agg(["mean", "std"])
    overall.to_csv(OUTPUT_DIR / "overall_mean_std_across_files.csv")
    return result_df, per_file, overall


def main():
    files = discover_files()
    if not files:
        raise FileNotFoundError(f"No {INPUT_PATTERN!r} files found in {INPUT_DIR!r}.")
    results, predictions = [], []
    for file_path in files:
        relation_path = paired_e2o_path(file_path)
        
        if not relation_path.is_file():
            raise FileNotFoundError(f"Missing matching E2O table: {relation_path}")
        
        name = file_identity(file_path)
        print(f"\n=== {name} ===")
        events = read_csv_auto(file_path, dtype={"event_id": "string"})
        relations = read_csv_auto(
            relation_path, usecols=["event_id", "object_id"],
            dtype={"event_id": "string", "object_id": "string"},
        )
        for seed in SEEDS:
            print(f"  {TARGET} | seed={seed}")
            run = run_one(events, relations, name, seed)
            if run is not None:
                result, rows = run
                results.append(result)
                predictions.append(rows)

    if not results:
        print("No valid experiments were run.")
        return
    
    result_df, per_file, overall = save_results(results, predictions)
    print("\n=== Per-run metrics (MAE and RMSE in hours) ===")
    print(result_df.to_string(index=False))
    print("\n=== Per-file mean over seeds ===")
    print(per_file.to_string(index=False))
    print("\n=== Overall mean +/- SD across files ===")
    print(overall)
    print(f"\nSaved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
