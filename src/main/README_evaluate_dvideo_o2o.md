# Evaluating DVIDEO on masked O2O relations

[evaluate_dvideo_o2o.py](evaluate_dvideo_o2o.py) compares DVIDEO's missing-O2O detections with relations removed from the original logs. It reports exact O2O row counts, detection counts, **TP, FP, FN, precision, and recall**, and candidate false-negative reason counts per log and in total, plus a CSV identifying each FP and FN.

## Run

From the repository root, with the required dependencies installed:

```powershell
python -X utf8 src/main/evaluate_dvideo_o2o.py --domain logistics --overwrite
```

Use `--logs 1 2` to evaluate selected logs. Omit `--logs` to evaluate all matching originals, in numeric order.

Use `--domain logistics` to read masked logs from `Logistics/masked_o2o_relations_logistics/` (named `ContainerLogistics_<N>_masked.<ext>`) and write reports to `Logistics/results_dvideo_o2o_logistics/`. The original-log, constraints, and DVIDEO directories are unchanged.

Default inputs:

- Originals: `ContainerLogistics_<N>.json` or `.jsonocel` in `Logistics/`.
- Masked logs: `Logistics/masked_o2o_relations/ContainerLogistics_<N>_masked.<same extension>` (without `--domain`).
- Constraints: `Logistics/container_logistics_constraints/cardinality_constraints_ContainerLogistics_<N>.yaml`.
- Detector: the local DVIDEO missing-O2O detector in `coopis-dvideo/detection`.

Use constraints generated from the originals. Dependencies are `pandas`, `PyYAML`, `pydantic>=2`, and `tqdm`. 

## Measurements

Ground truth is the relationships removed from the original log. Row counts are subtracted first, then each affected edge is evaluated once, including when a duplicate copy remains.

| Measurement | What is compared? |
|---|---|
| `source_alerts` | `(source ID, qualifier, target type)` groups with removed relations versus groups flagged by DVIDEO |
| `candidate_edges` | Removed `(source ID, qualifier, target ID)` edges versus candidate edges proposed by DVIDEO |

For each measurement:

- **TP:** expected and detected.
- **FP:** detected but not expected.
- **FN:** expected but not detected.
- **Precision:** `TP / (TP + FP)`.
- **Recall:** `TP / (TP + FN)`.

Precision and recall are fractions between 0 and 1. An empty denominator produces `0.0`.

Candidates are proposed connections, not confirmed repairs. A correct source alert can still have incorrect target candidates. Removed relations with missing target objects or blank qualifiers remain part of the ground truth.

## Summary

The script prints results and writes three reports in the output directory:

- `summary.csv`: one row per log plus `TOTAL`, containing all counts, metrics, and candidate false-negative reason counts as columns.
- `summary.json`: the same information in nested form, with a `logs` list and a `total` object. Each log contains `candidate_edges` and `source_alerts` objects with `tp`, `fp`, `fn`, `precision`, and `recall`, and a `candidate_false_negative_reasons` object mapping each FN reason below to its count. All seven FN reasons are included, even when their count is zero.
- `errors.csv`: the individual FP/FN identities and explanations described below.

Each log and the totals include these counts:

| Field | Meaning |
|---|---|
| `original_rows` | Total O2O relationship rows in the original, unmasked log. |
| `masked_rows` | O2O rows removed by masking, including duplicate copies. |
| `remaining_rows` | O2O rows still present in the masked input file. |
| `removed_unique_edges` | Distinct `(source ID, qualifier, target ID)` edges with at least one removed copy. |
| `detected_missing_relations` | Removed unique edges correctly returned as candidates; equals `candidate_edges.tp`. |
| `detected_candidate_edges` | All unique candidate edges proposed, including false positives; equals candidate `tp + fp`. |
| `detected_source_alerts` | Unique source groups flagged; equals source-alert `tp + fp`. |

`original_rows = masked_rows + remaining_rows`. These are O2O relationship rows, not object or event counts. Row counts retain duplicate copies; candidate metrics evaluate each directed edge once. Thus `removed_unique_edges = candidate_edges.tp + candidate_edges.fn` can be smaller than `masked_rows`. A detected edge does not establish how many duplicate copies should be restored.

For example, a log entry in `summary.json` can contain:

```json
{
  "log": "ContainerLogistics_13",
  "original_rows": 5,
  "masked_rows": 3,
  "remaining_rows": 2,
  "removed_unique_edges": 2,
  "detected_missing_relations": 1,
  "detected_candidate_edges": 2,
  "detected_source_alerts": 1,
  "candidate_edges": {"tp": 1, "fp": 1, "fn": 1, "precision": 0.5, "recall": 0.5},
  "source_alerts": {"tp": 1, "fp": 0, "fn": 0, "precision": 1.0, "recall": 1.0},
  "candidate_false_negative_reasons": {
    "target_object_missing": 0,
    "blank_qualifier": 0,
    "no_matching_constraint": 0,
    "outgoing_minimum_disabled": 0,
    "remaining_count_satisfies_minimum": 0,
    "no_alert_after_candidate_filters": 0,
    "target_not_in_returned_candidates": 1
  }
}
```

Existing output files require `--overwrite`. Totals sum the per-log counts and recompute precision/recall from total TP/FP/FN (micro averages); they do not average the per-log rates. Candidate FN reason counts sum to `candidate_edges.fn`, both per log and overall. In the CSV, reason columns are named `candidate_false_negative_reasons_<reason>`. If an input fails, the script stops with a nonzero exit code without writing new reports.

## False positives and false negatives

`results_dvideo_o2o/errors.csv` lists all errors across the evaluated logs. Filter its `category` column to select `source_alerts_fp`, `source_alerts_fn`, `candidate_edges_fp`, or `candidate_edges_fn`.

Each row includes the log, source ID/type, qualifier, target type, reason, and a plain-language explanation. `min_outgoing` and `actual_outgoing` show the constraint and the remaining matching row count, where applicable.

- **Candidate-edge rows:** `target_id` identifies the exact edge.
- **Source-alert rows:** `target_id` is blank because the measurement concerns a group, not a particular target. `removed_target_ids` lists the removed targets in that group, separated by semicolons. It is empty for source-alert FPs because that group lost no relationships.

There is one row per error in each measurement. Filtering by log and category therefore gives exactly the corresponding FP/FN count in `summary.csv`. A removed edge may contribute to both measurements; do not treat their combined rows as a count of distinct missing relations.

Reasons include:

| Reason | Meaning |
|---|---|
| `no_removed_relation_in_group` | DVIDEO flagged a source group that lost no relationships. |
| `already_present_in_masked_log` | A candidate edge remains present, and no copy was removed. |
| `not_in_original_log` (FP) | A candidate edge never existed in the reference log. |
| `target_object_missing` (FN) | A removed edge points to an object absent from the log. |
| `blank_qualifier` | The removed relation has a blank qualifier and no matching constraint. |
| `no_matching_constraint` | No rule covers the source type, qualifier, and target type. |
| `outgoing_minimum_disabled` (FN) | The minimum is zero or unset. |
| `remaining_count_satisfies_minimum` | Enough matching rows remain to satisfy the minimum. |
| `no_alert_after_candidate_filters` | The source is below the minimum, but DVIDEO returned no alert. |
| `target_not_in_returned_candidates` (FN) | DVIDEO returned an alert, but omitted the removed target from its candidates. |

The last two reasons describe the observed outcome. DVIDEO does not return a filter trace, so the report does not claim which individual filter excluded a target. Its current implementation filters by incoming capacity and event cooccurrence and keeps at most ten candidates per alert.

Directory options: `--original-dir`, `--masked-dir`, `--constraints-dir`, `--dvideo-dir`, and `--output-dir`. With `--domain logistics`, the domain suffix is appended to the default masked and output directory names; explicit directory options are used unchanged. Use `--progress` to show DVIDEO's progress bars.
