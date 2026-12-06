"""Predict missing O2O endpoints with candidate-restricted SAP RPT contexts.

Ready queries are greedily grouped so each group's union of supported candidate 
target IDs fits within the OSS classifier's 62-class limit.
Context rows come only from those IDs, with at least one example per ID and at
most --max-context-size rows. Each group gets a separate fit/predict_proba call.
Probabilities are relative to that group's classes, not to all observed targets.

Unsupported candidates are not injected into the context, and predictions stay
within each query's own DVIDEO candidate set.

Examples (from the repository root):
    python src/main/relations/predict_o2o_grouped.py --domain logistics --prepare-only
    python src/main/relations/predict_o2o_grouped.py --domain logistics --log-ids 1
    python src/main/relations/predict_o2o_grouped.py --domain logistics --max-classes-per-group 32

Prepare-only builds the same grouped contexts without loading a model. Results
default to Logistics/results_o2o_new_grouped[_DOMAIN], with preparation-only
outputs in its preparation/ subdirectory. Context row totals include reuse of
the same observed row across groups; per-group statistics describe each fit.
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

import numpy as np

if __package__:
    from . import predict_o2o_with_dvideo as base
    from ..model_api import create_model
else:
    # Allow direct execution from any working directory.
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    from src.main.relations import predict_o2o_with_dvideo as base
    from src.main.model_api import create_model


# The OSS cross-entropy tokenizer retains QUANTILE_DIMENSION (64) minus 2 IDs.
MAX_TARGET_CLASSES = 62


def group_queries(records: list[dict], ready_indices: list[int],
                  class_limit: int) -> list[tuple[list[int], set[str]]]:
    """
    Split ready queries into groups so that each group's combined set of 
    candidate IDs stays within class_limit.
    
    - records: query records, each containing "supported_candidate_ids".
    - ready_indices: indices of the records to group, processed in that order.
    - class_limit: maximum number of distinct candidate IDs allowed per group (default is 62)
    
    Example:
    
    records = [
        {"supported_candidate_ids": ["A", "B"]},  # Query 0
        {"supported_candidate_ids": ["B", "C"]},  # Query 1
        {"supported_candidate_ids": ["C", "D"]},  # Query 2
    ]
    ready_indices = [0, 1, 2]
    class_limit = 3
        
    Returns a list of tuples, where each tuple represents one group:
    [
        ([0, 1], {"A", "B", "C"}), # Group 1
        ([2], {"C", "D"}), # Group 2
    ]
    """

    if not 1 <= class_limit <= MAX_TARGET_CLASSES:
        raise ValueError(f"max-classes-per-group must be between 1 and {MAX_TARGET_CLASSES}.")

    groups = []
    indices, candidates = [], set()
    for index in ready_indices:
        supported = set(records[index]["supported_candidate_ids"])
        if not supported:
            raise ValueError(f"Ready query {index} has no supported candidates.")
        if len(supported) > class_limit:
            raise ValueError(
                f"Query {index} needs {len(supported)} candidate classes, exceeding "
                f"the effective group limit {class_limit}; increase "
                "--max-classes-per-group and/or --max-context-size "
                f"(at most {MAX_TARGET_CLASSES} classes).")

        if indices and len(candidates | supported) > class_limit:
            groups.append((indices, candidates))
            indices, candidates = [], set()
        indices.append(index)
        candidates.update(supported)

    if indices:
        groups.append((indices, candidates))
    return groups


def predict(prepared: base.Prepared, model, max_context_size: int, seed: int,
            max_classes_per_group: int = MAX_TARGET_CLASSES,
            *, prepare_only: bool = False) -> dict:
    """
    Build candidate-only contexts and optionally run inference per group.

    The same selection path is used in prepare-only and inference modes. 
    Only candidate lists and the masked context table influence grouping/selection.
    """
    if max_context_size < 1:
        raise ValueError("max_context_size must be positive.")
    
    if not 1 <= max_classes_per_group <= MAX_TARGET_CLASSES:
        raise ValueError(f"max_classes_per_group must be between 1 and {MAX_TARGET_CLASSES}.")
    
    class_limit = min(max_classes_per_group, max_context_size)
    ready = [i for i, record in enumerate(prepared.records) if record["status"] == "ready"]
    
    groups = group_queries(prepared.records, ready, class_limit)
    if groups and not prepare_only and model is None:
        raise ValueError("A model is required for inference on ready queries.")

    for record in prepared.records:
        record["prediction_group_id"] = None

    # statistics for each group
    group_stats = []
    for group_id, (indices, candidates) in enumerate(groups, start=1):
        # Restrict BOTH guaranteed examples and random filling to this group's
        # candidate IDs (pool). Never fill from the full, unrestricted O2O table.
        pool = prepared.context.loc[
            prepared.context[base.TARGET].isin(candidates)
        ].reset_index(drop=True)
        
        # Selects up ot the context budget
        context = base.select_context(pool, candidates, max_context_size, seed)
        labels = set(context[base.TARGET].astype(str))
        if labels != candidates or len(labels) > class_limit:
            raise ValueError(f"Group {group_id}: selected context does not preserve its candidate classes.")

        group_stats.append({
            "group_id": group_id,
            "query_count": len(indices),
            "context_rows_available": len(pool),
            "context_rows_used": len(context),
            "context_classes": len(labels),
            "candidate_target_ids": sorted(candidates),
        })
        for index in indices:
            prepared.records[index]["prediction_group_id"] = group_id
        if prepare_only:
            continue

        # A smaller model budget could resample away guaranteed examples.
        if len(context) > model.max_context_size:
            raise ValueError(f"Group {group_id}: context exceeds the model's max_context_size.")
        
        X_context = base.prepare_features(context)
        X_query = base.prepare_features(prepared.queries.iloc[indices]).reindex(columns=X_context.columns)
        model.fit(X_context, context[base.TARGET].astype(str))
        classes = [str(label) for label in model.classes_]
        if set(classes) != candidates or len(classes) != len(candidates):
            raise ValueError(f"Group {group_id}: fitted model changed the candidate classes.")

        probabilities = np.asarray(model.predict_proba(X_query))
        if probabilities.shape != (len(indices), len(classes)):
            raise ValueError(f"Group {group_id}: unexpected predict_proba shape.")

        for index, row in zip(indices, probabilities):
            record = prepared.records[index]
            selection = base.constrain_scores(
                row, classes, record["candidate_target_ids"], record["required_additions"])
            record.update({
                "status": selection["status"],
                "predicted_target_ids": selection["selected"],
                "predicted_target_ids_raw": [prepared.table_to_raw[c] for c in selection["selected"]],
                "ranked_target_ids": selection["ranked"],
                "ranked_target_ids_raw": [prepared.table_to_raw[c] for c in selection["ranked"]],
                "ranked_probabilities": selection["scores"],
                "allowed_probability_mass": selection["mass"],
            })
            if not set(record["predicted_target_ids_raw"]) <= set(record["dvideo_candidates_raw"]):
                raise ValueError(f"Query {index}: prediction outside its DVIDEO candidate set.")

    return {
        "context_rows_available": len(prepared.context),
        "effective_class_limit": class_limit,
        "prediction_group_count": len(groups),
        "supported_candidate_classes": len({c for _, candidates in groups for c in candidates}),
        "context_rows_used_total_including_reuse": sum(g["context_rows_used"] for g in group_stats),
        "max_context_rows_used_per_group": max((g["context_rows_used"] for g in group_stats), default=0),
        "max_context_classes_per_group": max((g["context_classes"] for g in group_stats), default=0),
        "prediction_groups": group_stats,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--domain", default=None, help="Domain suffix for masked and output directories.")
    parser.add_argument("--log-ids", nargs="+", type=int, choices=base.LOGS, default=[1, 2])
    parser.add_argument("--masked-dir", type=Path, default=base.LOGISTICS_DIR / "masked_o2o_relations")
    parser.add_argument("--tabular-dir", type=Path, default=base.LOGISTICS_DIR / "container_logistics_tabular_o2o_masked")
    parser.add_argument("--constraints-dir", type=Path,
                        default=base.LOGISTICS_DIR / "container_logistics_constraints")
    parser.add_argument("--original-dir", type=Path, default=base.LOGISTICS_DIR)
    parser.add_argument("--output-dir", type=Path, default=base.LOGISTICS_DIR / "results_o2o_new_grouped")
    parser.add_argument("--max-context-size", type=int, default=2048, help="Maximum observed rows per group.")
    parser.add_argument("--max-classes-per-group", type=int, default=MAX_TARGET_CLASSES,
                        help="Maximum distinct supported target IDs per group (1-62).")
    parser.add_argument("--bagging", type=int, default=1)
    parser.add_argument("--query-batch-size", type=int, default=64,
                        help="Model inference chunk size within a group; does not control class grouping.")
    parser.add_argument("--seed", type=int, default=42, help="RPT/context selection seed; no new masking.")
    parser.add_argument("--prepare-only", action="store_true", help="Prepare grouped contexts without loading RPT.")
    parser.add_argument("--no-evaluate", action="store_true", help="Do not read original logs or compute metrics.")
    args = parser.parse_args(argv)
    if min(args.max_context_size, args.bagging, args.query_batch_size) < 1:
        parser.error("Context size, bagging, and query batch size must be positive.")
    if not 1 <= args.max_classes_per_group <= MAX_TARGET_CLASSES:
        parser.error(f"--max-classes-per-group must be between 1 and {MAX_TARGET_CLASSES}.")
    if args.seed < 0:
        parser.error("--seed must be nonnegative.")
    if args.domain:
        args.masked_dir = args.masked_dir.with_name(f"{args.masked_dir.name}_{args.domain}")
        args.output_dir = args.output_dir.with_name(f"{args.output_dir.name}_{args.domain}")

    output = args.output_dir / "preparation" if args.prepare_only else args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    summaries, failures = [], 0
    model = None
    for log_id in dict.fromkeys(args.log_ids):
        name = Path(base.LOGS[log_id])
        try:
            prepared = base.prepare(
                args.masked_dir / f"{name.stem}_masked{name.suffix}",
                args.tabular_dir / f"o2o_level_{log_id}.csv",
                args.tabular_dir / f"object_level_{log_id}.csv",
                args.constraints_dir / f"cardinality_constraints_{name.stem}.yaml")
            ready = [i for i, r in enumerate(prepared.records) if r["status"] == "ready"]
            # Reject impossible budgets before any model/checkpoint download.
            group_queries(prepared.records, ready, min(args.max_classes_per_group, args.max_context_size))
            summary = {
                "log_id": log_id, "input": name.name, "prepare_only": args.prepare_only,
                "context_strategy": "grouped_supported_candidates",
                "seed": args.seed, "max_context_size": args.max_context_size,
                "max_classes_per_group": args.max_classes_per_group,
                "bagging": args.bagging, "query_batch_size": args.query_batch_size,
                "dvideo_source_rule_groups": len(prepared.records), "ready_groups": len(ready),
            }
            if ready and not args.prepare_only and model is None:
                model = create_model(
                    "classification",
                    max_context_size=args.max_context_size,
                    bagging=args.bagging,
                    test_chunk_size=args.query_batch_size,
                    seed=args.seed,
                )
            summary.update(predict(prepared, model, args.max_context_size, args.seed,
                                   args.max_classes_per_group, prepare_only=args.prepare_only))

            details = None
            if not args.no_evaluate:
                details, metrics = base.evaluate(prepared, args.original_dir / name, not args.prepare_only)
                summary.update(metrics)

            prefix = f"ContainerLogistics_{log_id}"
            base.write_records(output / f"{prefix}_candidate_predictions.csv", prepared.records,
                               ["source_id_raw", "qualifier", "status", "prediction_group_id", "predicted_target_ids"])
            prepared.queries.to_csv(output / f"{prefix}_query_features.csv", index=False)
            base.write_records(output / f"{prefix}_prediction_groups.csv", summary["prediction_groups"],
                               ["group_id", "query_count", "context_rows_available", "context_rows_used",
                                "context_classes", "candidate_target_ids"])
            if details is not None:
                base.write_records(output / f"{prefix}_removed_edge_evaluation.csv", details,
                                   ["source_id_raw", "qualifier", "true_target_id_raw", "status"])
            summary["statuses"] = dict(Counter(r["status"] for r in prepared.records))
            (output / f"{prefix}_summary.json").write_text(
                json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
            # Per-group details are in JSON and a dedicated CSV; keep console and
            # cross-log metrics compact and scalar (apart from status counts).
            metrics_summary = {k: v for k, v in summary.items() if k != "prediction_groups"}
            summaries.append(metrics_summary)
            print(json.dumps(metrics_summary, indent=2))
        except Exception as error:
            failures += 1
            print(f"ERROR {name.name}: {type(error).__name__}: {error}", file=sys.stderr)

    if summaries:
        base.write_records(output / "per_file_metrics.csv", summaries, ["log_id"])
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
