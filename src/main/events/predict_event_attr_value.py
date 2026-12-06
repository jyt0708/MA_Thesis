"""Evaluate SAP RPT 1-OSS on missing event-attribute values.

Run with ``python src/main/events/predict_event_attr_value.py``. Configure input/output
paths and optional target-type overrides below. Each experiment hides 10% of
observed values, trains on the remaining events, and evaluates the hidden values
for seeds 42, 43, and 44. Existing missing cells have no ground truth and are
excluded from evaluation. Inputs are event-level CSVs from json_to_csv.py.

SAP RPT and Hugging Face authentication are required for model inference, as in
predict_obj_attr_value.py. Numeric attributes use regression; other attributes
use classification. Add date attributes to DATE_TARGETS to regress in days.
Constant context targets use their sole observed value without model inference.
Results are grouped by prediction method; R2 is undefined (NaN) for constant
evaluation targets or fewer than two evaluation rows.
Rows containing e/E followed by a character other than '-' in explicitly
configured numeric regression attributes are excluded before all experiments.
Date and classification targets are exempt; source CSVs are not modified.
"""

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    mean_absolute_error,
    mean_squared_error,
    precision_recall_fscore_support,
    r2_score,
)

if __package__:
    from ..model_api import create_model
else:
    # Allow direct execution from any working directory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from src.main.model_api import create_model


# ============================================================
# CONFIG
# ============================================================

ROOT = Path(__file__).resolve().parents[3]
MANUFACTURING_DIR = ROOT / "Manufacturing"
INPUT_DIR = MANUFACTURING_DIR / "manufact_tabular"
INPUT_PATTERNS = ("event_level_*.csv",)  
OUTPUT_DIR = MANUFACTURING_DIR / "results_event_attribute_values"

MISSING_RATE = 0.10
SEEDS = [42, 43, 44]
MAX_CONTEXT_SIZE = 2048
BAGGING = 1

# Optional overrides, e.g. {"event_attr__status_code": "classification"}.
TARGET_TYPES = {
    "event_attr__s_co2e[kg]": "regression",
}
# Dates are converted to days since 2023-01-01 (UTC).
DATE_TARGETS = set()
DROP_FEATURE_COLUMNS = ["event_id"]
FLAG_SUFFIXES = ("__exists", "__applicable", "__exits")


def read_csv_auto(path):
    # Preserve exponent spelling until filtering (1e+05 must not become 100000).
    numeric_types = {
        target: str for target, task_type in TARGET_TYPES.items()
        if task_type == "regression" and target not in DATE_TARGETS
    }
    return pd.read_csv(path, sep=None, engine="python", dtype=numeric_types)


def filter_regression_rows(df, file_name):
    """Exclude entire rows with disallowed exponents in configured targets."""
    invalid_rows = pd.Series(False, index=df.index)
    counts = {}
    numeric_targets = [
        target for target, task_type in TARGET_TYPES.items()
        if task_type == "regression"
        and target not in DATE_TARGETS
        and target in df.columns
    ]
    for target in numeric_targets:
        invalid = df[target].astype("string").str.contains(r"[eE][^-]", na=False)
        invalid_rows |= invalid
        if invalid.any():
            counts[target] = int(invalid.sum())

    filtered = df.loc[~invalid_rows].copy().reset_index(drop=True)
    print(
        f"{file_name}: excluded {int(invalid_rows.sum())} rows with "
        f"disallowed exponent notation; matches per column: {counts}"
    )
    # Restore numeric feature types only after checking the original spelling.
    for target in numeric_targets:
        filtered[target] = pd.to_numeric(filtered[target], errors="raise")
    return filtered


def discover_files():
    input_dir = INPUT_DIR.expanduser().resolve()
    return sorted({
        path.resolve()
        for pattern in INPUT_PATTERNS
        for path in input_dir.glob(pattern)
        if path.is_file()
    })


def find_attribute_value_columns(df):
    return [
        column for column in df.columns
        if column.startswith("event_attr__")
        and not column.endswith(FLAG_SUFFIXES)
    ]


def paired_columns(target):
    return [f"{target}{suffix}" for suffix in FLAG_SUFFIXES]


def eligible_rows(df, target):
    """Keep observed, nonblank values whose optional presence flags are true."""
    values = df[target]
    eligible = values.notna() & values.astype(str).str.strip().ne("")
    for column in paired_columns(target):
        if column in df.columns:
            eligible &= pd.to_numeric(df[column], errors="coerce").eq(1)
    return eligible


def detect_target_type(values, target):
    if target in TARGET_TYPES:
        task_type = TARGET_TYPES[target]
        if task_type not in {"classification", "regression"}:
            raise ValueError(f"Unsupported target type for {target}: {task_type!r}")
        return task_type
    if target in DATE_TARGETS:
        return "regression"
    observed = values.dropna()
    if not observed.empty and not pd.api.types.is_bool_dtype(observed):
        if pd.to_numeric(observed, errors="coerce").notna().all():
            return "regression"
    return "classification"


def numeric_regression_target(values, target):
    if target in DATE_TARGETS:
        datetimes = pd.to_datetime(values, errors="raise", utc=True)
        numeric = (
            datetimes - pd.Timestamp("2023-01-01", tz="UTC")
        ).dt.total_seconds() / 86_400
    else:
        numeric = pd.to_numeric(values, errors="raise")
    if not np.isfinite(numeric.to_numpy(dtype=float)).all():
        raise ValueError(f"{target} contains non-finite regression values.")
    return numeric


def prepare_features(df, target):
    """Exclude the value being predicted, its flags, and event identity."""
    return df.drop(
        columns=[target, *paired_columns(target), *DROP_FEATURE_COLUMNS],
        errors="ignore",
    )


def make_model(task_type):
    return create_model(
        task_type,
        max_context_size=MAX_CONTEXT_SIZE,
        bagging=BAGGING,
    )


def regression_metrics(y_true, y_pred):
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    nonzero = np.abs(y_true) > 1e-12
    return {
        "RMSE": np.sqrt(mean_squared_error(y_true, y_pred)),
        "MAE": mean_absolute_error(y_true, y_pred),
        "R2": (
            r2_score(y_true, y_pred)
            if len(y_true) >= 2 and np.unique(y_true).size > 1 else np.nan
        ),
        "MAPE_percent": (
            np.mean(np.abs((y_true[nonzero] - y_pred[nonzero]) / y_true[nonzero]))
            * 100 if nonzero.any() else np.nan
        ),
    }


def classification_metrics(y_true, y_pred):
    y_true = pd.Series(y_true).astype(str)
    y_pred = pd.Series(y_pred).astype(str)
    metrics = {"Accuracy": accuracy_score(y_true, y_pred)}
    for average in ("macro", "weighted"):
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average=average, zero_division=0,
        )
        metrics.update({
            f"Precision_{average}": precision,
            f"Recall_{average}": recall,
            f"F1_{average}": f1,
        })
    return metrics


def run_one(df, file_name, target, seed):
    if not 0 < MISSING_RATE < 1:
        raise ValueError("MISSING_RATE must be strictly between 0 and 1.")
    # Positional indexing also handles callers with non-unique DataFrame indices.
    eligible = np.flatnonzero(eligible_rows(df, target).to_numpy())
    if len(eligible) < 2:
        warnings.warn(f"{file_name} / {target}: fewer than 2 eligible rows; skipped.")
        return None

    rng = np.random.default_rng(seed)
    n_mask = min(max(1, int(round(len(eligible) * MISSING_RATE))), len(eligible) - 1)
    query_idx = rng.choice(eligible, size=n_mask, replace=False)
    context_idx = np.setdiff1d(eligible, query_idx)
    values = df[target]
    task_type = detect_target_type(values.iloc[eligible], target)
    if task_type == "regression":
        y_context = numeric_regression_target(values.iloc[context_idx], target)
        y_true = numeric_regression_target(values.iloc[query_idx], target)
    else:
        y_context = values.iloc[context_idx].astype(str)
        y_true = values.iloc[query_idx].astype(str)

    # Select the predictor using context only, never the held-out target values.
    if y_context.nunique() == 1:
        method = "constant"
        y_pred = np.repeat(y_context.iloc[0], len(y_true))
    else:
        method = "sap_rpt"
        features = prepare_features(df, target)
        X_context = features.iloc[context_idx].copy()
        X_query = features.iloc[query_idx].copy()
        model = make_model(task_type)
        model.fit(X_context, y_context)
        y_pred = model.predict(X_query)
    metrics = (
        regression_metrics(y_true, y_pred) if task_type == "regression"
        else classification_metrics(y_true, y_pred)
    )
    return {
        "file": file_name,
        "target": target,
        "task_type": task_type,
        "method": method,
        "seed": seed,
        "missing_rate": MISSING_RATE,
        "n_eligible": len(eligible),
        "n_masked": n_mask,
        **metrics,
    }


def save_results(results):
    result_df = pd.DataFrame(results)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(OUTPUT_DIR / "per_run_metrics.csv", index=False)
    id_cols = {
        "file", "target", "task_type", "seed", "missing_rate", "n_eligible", "n_masked",
        "method",
    }
    metric_cols = [
        column for column in result_df.columns
        if column not in id_cols and pd.api.types.is_numeric_dtype(result_df[column])
    ]
    # Average seeds within each file and method, then compute SD across files.
    # Keep deterministic imputations separate from learned predictions.
    per_file = result_df.groupby(
        ["file", "target", "task_type", "method"], dropna=False,
    )[metric_cols].mean().reset_index()
    per_file.to_csv(OUTPUT_DIR / "per_file_mean_metrics.csv", index=False)
    overall = per_file.groupby(
        ["target", "task_type", "method"], dropna=False,
    )[metric_cols].agg(["mean", "std"])
    overall.to_csv(OUTPUT_DIR / "overall_mean_std_across_files.csv")
    return result_df, per_file, overall


def main():
    files = discover_files()
    if not files:
        raise FileNotFoundError(
            f"No files matching {INPUT_PATTERNS!r} found in "
            f"{INPUT_DIR.expanduser().resolve()}."
        )

    results = []
    for file_path in files:
        print(f"\n=== {file_path.name} ===")
        df = read_csv_auto(file_path)
        # Repeated events would allow their values to leak between splits.
        if "event_id" in df.columns and df["event_id"].duplicated().any():
            raise ValueError(f"{file_path.name}: expected one row per event_id.")
        df = filter_regression_rows(df, file_path.name)
        targets = find_attribute_value_columns(df)
        if not targets:
            print("No event-attribute value columns; skipped.")
            continue
        print("Targets:", targets)
        for target in targets:
            for seed in SEEDS:
                print(f"  {target} | seed={seed}")
                result = run_one(df, file_path.name, target, seed)
                if result is not None:
                    results.append(result)

    if not results:
        print("No valid experiments were run.")
        return
    result_df, per_file, overall = save_results(results)
    print("\n=== Per-run metrics ===")
    print(result_df.to_string(index=False))
    print("\n=== Per-file mean over seeds ===")
    print(per_file.to_string(index=False))
    print("\n=== Overall mean +/- SD across files ===")
    print(overall)
    print(f"\nSaved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
