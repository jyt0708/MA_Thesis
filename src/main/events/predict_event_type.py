"""Evaluate missing event types, following predict_obj_type.py.

Run with ``python src/main/events/predict_event_type.py``; configure paths below.
Event types are stored in the event_activity column of event_level CSVs.
Each experiment hides approximately 10% of observed labels within each class,
preserves at least one context example per class, and evaluates seeds 42--44.
Already missing or blank labels have no ground truth and are excluded.
This evaluates missing labels on existing event rows, not absent event rows.

The shared model_api loads SAP RPT 1-OSS only when inference starts. Install
its dependencies and authenticate with Hugging Face before running inference.
Defaults match predict_obj_type.py: max_context_size=8192 and bagging=8.
Inputs are never modified. Metrics are saved per run, per file, and overall.
"""

from pathlib import Path
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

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
LOGISTICS_DIR = ROOT / "Logistics"

# Relative paths are resolved from the repository root, regardless of cwd.
FILES = []
INPUT_GLOB = "Manufacturing/manufact_tabular/event_level*.csv"
OUTPUT_DIR = MANUFACTURING_DIR / "results_event_type"

MISSING_RATE = 0.10
SEEDS = [42, 43, 44]
MAX_CONTEXT_SIZE = 2048
BAGGING = 1
TARGET = "event_activity"

# The converter prefixes event_id with an abbreviation of the event type.
DROP_EVENT_ID = True
# Attribute-schema flags can reveal the event type. Attribute values remain
# available, as in predict_obj_type.py; their missingness can still be informative.
DROP_SCHEMA_INDICATOR_COLUMNS = True
FLAG_SUFFIXES = ("__exists", "__applicable", "__exits")


def read_csv_auto(path):
    return pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig")


def discover_files():
    paths = [Path(path).expanduser() for path in FILES]
    paths = [path if path.is_absolute() else ROOT / path for path in paths]
    if INPUT_GLOB:
        paths.extend(ROOT.glob(INPUT_GLOB))
    return sorted({path.resolve() for path in paths if path.is_file()})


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


def stratified_query_indices(y, rate, seed):
    """Mask within each class, keeping singletons exclusively in context."""
    if not 0 < rate < 1:
        raise ValueError("Missing rate must be strictly between 0 and 1.")
    rng = np.random.default_rng(seed)
    selected = []
    for cls in y.dropna().unique():
        cls_idx = y.index[y == cls].to_numpy()
        if len(cls_idx) <= 1:
            continue
        n = min(max(1, int(round(len(cls_idx) * rate))), len(cls_idx) - 1)
        selected.extend(rng.choice(cls_idx, size=n, replace=False).tolist())
    return np.asarray(selected, dtype=y.index.dtype)


def prepare_features(df):
    drop_cols = [TARGET]
    if DROP_EVENT_ID:
        drop_cols.append("event_id")
    if DROP_SCHEMA_INDICATOR_COLUMNS:
        drop_cols.extend(c for c in df.columns if c.endswith(FLAG_SUFFIXES))
    return df.drop(columns=drop_cols, errors="ignore")


def run_one(df, file_name, seed):
    if TARGET not in df.columns:
        warnings.warn(f"{file_name}: {TARGET!r} not found; skipped.")
        return None

    # Positional row identities remain unique even for caller-supplied indices.
    df = df.reset_index(drop=True)
    valid = df[TARGET].notna() & df[TARGET].astype(str).str.strip().ne("")
    y = df.loc[valid, TARGET].astype(str)
    if y.nunique() < 2:
        warnings.warn(f"{file_name}: {TARGET} has fewer than 2 classes; skipped.")
        return None

    query_idx = stratified_query_indices(y, MISSING_RATE, seed)
    if len(query_idx) == 0:
        warnings.warn(f"{file_name} / seed {seed}: no query rows; skipped.")
        return None
    context_idx = y.index.difference(query_idx)

    X = prepare_features(df)
    if X.shape[1] == 0:
        warnings.warn(f"{file_name}: no predictor columns remain; skipped.")
        return None

    model = create_model(
        "classification", max_context_size=MAX_CONTEXT_SIZE,
        bagging=BAGGING, seed=seed,
    )
    model.fit(X.loc[context_idx].copy(), y.loc[context_idx])
    y_pred = model.predict(X.loc[query_idx].copy())

    return {
        "file": file_name,
        "target": TARGET,
        "seed": seed,
        "missing_rate": MISSING_RATE,
        "n_events": len(y),
        "n_masked": len(query_idx),
        "n_classes": y.nunique(),
        **classification_metrics(y.loc[query_idx], y_pred),
    }


def save_results(results):
    result_df = pd.DataFrame(results)
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(OUTPUT_DIR / "per_run_metrics.csv", index=False)

    id_cols = {
        "file", "target", "seed", "missing_rate",
        "n_events", "n_masked", "n_classes",
    }
    metric_cols = [
        c for c in result_df.columns
        if c not in id_cols and pd.api.types.is_numeric_dtype(result_df[c])
    ]
    per_file = (
        result_df.groupby(["file", "target"], dropna=False)[metric_cols]
        .mean().reset_index()
    )
    per_file.to_csv(OUTPUT_DIR / "per_file_mean_metrics.csv", index=False)
    overall = (
        per_file.groupby(["target"], dropna=False)[metric_cols].agg(["mean", "std"])
    )
    overall.to_csv(OUTPUT_DIR / "overall_mean_std_across_files.csv")
    return result_df, per_file, overall


def main():
    if not 0 < MISSING_RATE < 1:
        raise ValueError("MISSING_RATE must be strictly between 0 and 1.")
    files = discover_files()
    if not files:
        raise FileNotFoundError("No event CSV files found. Configure FILES or INPUT_GLOB.")

    results = []
    for file_path in files:
        print(f"\n=== {file_path.name} ===")
        df = read_csv_auto(file_path)
        for seed in SEEDS:
            print(f"  {TARGET} | seed={seed}")
            result = run_one(df, file_path.name, seed)
            if result is not None:
                results.append(result)

    if not results:
        print("No valid experiments were run.")
        return

    result_df, per_file, overall = save_results(results)
    print("\n=== Per-run metrics ===")
    print(result_df.to_string(index=False))
    print(f"\n=== Per-file mean over {len(SEEDS)} seeds ===")
    print(per_file.to_string(index=False))
    print("\n=== Overall mean +/- SD across files ===")
    print(overall)
    print(f"\nSaved to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
