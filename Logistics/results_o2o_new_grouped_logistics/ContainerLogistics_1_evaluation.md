# Evaluation of grouped O2O prediction: ContainerLogistics_1

Evaluated on 2026-11-17 from the saved inference outputs, masked and original logs, and the current prediction code. No model inference was rerun and no prediction files were modified.

The grouped implementation substantially improves the saved ungrouped result, but this run provides weak evidence that RPT ranks ambiguous candidates well. A simple shared-event baseline recovers 1,489 missing edges using the same supported candidates and abstentions, compared with RPT's 601.

## Verified results

| Metric | Grouped result | Interpretation |
|---|---:|---|
| Removed edges | 1,514 | Ground truth from original minus masked O2O multisets |
| Detected removed edges | 1,514 / 1,514 (100%) | Every removed edge has a matching detection |
| Truth in DVIDEO candidates | 1,505 / 1,514 (99.41%) | Candidate generation ceiling |
| Truth in supported candidates | 1,489 / 1,514 (98.35%) | Ceiling under the current support filter |
| Predictions | 1,498 / 1,514 (98.94%) | One endpoint per predicted query |
| Correct predictions | 601 | 897 proposed edges are incorrect |
| Repair precision | 40.12% | 601 / 1,498 |
| Repair recall | 39.70% | 601 / 1,514 |
| Edge micro F1 | 39.91% | 2 * 601 / (1,498 + 1,514) |
| Hits@3 | 63.80% | 966 / 1,514 |
| Hits@5 | 82.56% | 1,250 / 1,514 |
| Mean reciprocal rank | 0.5653 | Missing/unranked truth contributes zero |

The saved endpoint macro F1 is 38.31% and weighted F1 is 38.93%. These classification metrics use only the 1,498 queries with predictions; they exclude the 16 abstentions. They average over target IDs, not relation types. Edge recall is the more direct measure of overall repair coverage. Hits@3/5 indicate shortlist inclusion, not successful repair: this run selects one endpoint per query.

Independent checks confirmed the O2O counts (15,953 original, 14,439 masked), all 601 recovered edges, exact agreement of removed edges with the evaluation CSV, unchanged events and object metadata, and that every context CSV edge occurs in the masked graph. Predictions remain within their allowed candidates, and every supported candidate is ranked for each predicted query.

## Relation types and candidate ambiguity

| Relation | Removed | Predicted | Correct | Precision | Recall |
|---|---:|---:|---:|---:|---:|
| Container -> Transport Document (`CR for TD`) | 1,146 | 1,135 | 238 | 20.97% | 20.77% |
| Customer Order -> Transport Document (`TD for CO`) | 368 | 363 | 363 | 100% | 98.64% |

All 363 predicted Customer Order queries have one supported candidate. Their perfect accuracy therefore does not demonstrate learned ranking. There are another 19 singleton Container queries. Together, the 382 singleton queries account for 63.56% of the model's 601 correct predictions.

For the 1,116 queries with more than one supported candidate, RPT gets 219 correct: **19.62% accuracy**, compared with **16.44% expected accuracy** for uniform random selection from the same candidates.

The 913 unrecovered edges decompose into mutually exclusive categories:

- 9: the true endpoint is absent from the DVIDEO candidate list.
- 16: the true endpoint is in DVIDEO's list but absent from supported candidates.
- 888: the true endpoint is supported and ranked, but RPT chooses another endpoint.

The status counts are 1,498 predicted, 11 with no supported candidates, and 5 with sources filtered from the tables. There are no failures caused by unusable candidate probabilities in the grouped run. Ranking accounts for 97.26% of unrecovered edges.

## Baselines on the same queries

All baselines below use the same supported candidate sets and make no prediction on the same 16 abstentions. They use no hidden O2O edges for ranking. Ground truth is used only to score the results.

| Method | Correct or expected correct | Recall over all 1,514 removed edges |
|---|---:|---:|
| RPT grouped | 601 | 39.70% |
| Uniform random supported candidate | 565.44 expected | 37.35% |
| First supported candidate by raw-ID lexicographic order | 603 | 39.83% |
| Most frequent target in masked context CSV | 526.88 expected | 34.80% |
| Most shared events with source | 1,489 | 98.35% |

Frequency ties receive uniform expected credit. The lexicographic baseline is an ordering sanity check, not a recommended inference rule. The model does not beat it in this run. Uniform random ranking also gives expected Hits@3 of 60.82% and Hits@5 of 80.39%, so the model's shortlist improvements are only 2.98 and 2.18 percentage points, respectively.

The shared-event baseline scores a candidate `t` for source `s` as `len(events[s] & events[t])`, using distinct event IDs from the masked log. It recovers all 1,489 supported truths, each as a unique maximum; correctness does not depend on tie breaking. The other 9 predicted queries have tied maxima and no true endpoint in their candidates. With deterministic raw-ID tie breaking, this baseline has **99.40% precision and 98.35% recall**. Its per-query scores and predictions are saved in `ContainerLogistics_1_baseline_comparison.csv`.

This is a post-hoc baseline on one log, not a validated estimate for other logs. Its strength shows that retained event-object relations contain highly informative evidence for this particular masking task.

## Comparison with the saved ungrouped run

The comparison uses `../results_o2o_new_logistics/ContainerLogistics_1_summary.json` and its candidate CSV. Query identities and supported candidate lists match exactly.

| Metric | Ungrouped | Grouped |
|---|---:|---:|
| Predicted edges | 584 | 1,498 |
| Recovered edges | 91 | 601 |
| Precision | 15.58% | 40.12% |
| Recall | 6.01% | 39.70% |
| Hits@3 | 6.94% | 63.80% |
| Hits@5 | 6.94% | 82.56% |
| No usable candidate probability | 914 | 0 |

Grouping improves precision by 24.54 percentage points and recall by 33.69 points. On paired queries, 48 are correct in both runs, 553 only in grouped, and 43 only in ungrouped. The large gain includes restoring prediction coverage; it should not be presented solely as an improvement in ranking quality.

The ungrouped summary reports 1,965 context classes; the current grouped code caps classes at 62. The saved results are consistent with grouping resolving a class/probability coverage problem, but the ungrouped model's internal failure mechanism was not reproduced. The output does not record sufficient model provenance or timing to establish a controlled model-version comparison or a speedup.

## Implementation implications and evaluation limits

The grouped run uses 30 fits, with 51-62 classes and 89-126 context rows per fit. The 3,229 total context rows count reuse; only 1,061 distinct CSV rows are used across groups. Every group's full candidate-restricted context pool fits below the 2,048-row budget. Increasing `max_context_size` alone would not add context for these groups.

`prepare_features()` in `src/main/predict_o2o_new.py` leaves only source ID, source type, relation origin, source event count, and source O2O degree for this run. It drops shared-event count and all other target-side fields. Thus the model receives neither candidate-specific event overlap nor event identities/times. Dropping hidden-target fields avoids direct target leakage, but candidate-pair shared-event counts can legitimately be recomputed from the masked log, as the baseline demonstrates. Exploiting them requires candidate scoring or reranking, rather than filling a query feature using its unknown true target.

Further limits:

- This is one log and one saved seed. Inference results for other logs are not present in this grouped output directory; preparation outputs are not inference results.
- The actual removed edges cover only two qualifiers, both targeting Transport Documents. This does not evaluate general O2O repair across all relation types.
- The masking implementation preserves target support in the remaining raw graph and never masks singleton targets. This favors observed-target reconstruction and excludes unseen-target evaluation. CSV filtering still removes some support.
- The cardinality YAML explicitly states that its constraints were derived from the complete reference log before masking. This is reference-informed evaluation; 100% detection should not be described as performance using independently specified domain rules.
- Source object IDs remain features. An ID ablation and tests across logs would help distinguish structural learning from dependence on synthetic identifier patterns.
- Stored probabilities are relative to each group's classes and are not calibrated confidence across groups. Normalizing within allowed candidates does not establish calibration. High-confidence aggregate results are dominated by singleton candidates: at a normalized threshold of 0.9, 384 of 390 accepted predictions are correct, but 382 accepted queries are singletons; only 2 of the other 8 are correct.

For the next experiment, retain grouping as the operational fix, add the shared-event baseline as a required comparison, and report ambiguous-query accuracy separately from singleton recovery. Evaluate a candidate-pair ranker using masked-log event overlap and temporal/activity evidence, then repeat across logs and masking seeds. Tune any confidence threshold on separate validation data. On the present evidence, the grouped pipeline is functioning, but its RPT ranking is not competitive with the available structural evidence.

Supporting artifacts: `ContainerLogistics_1_evaluation_audit.json` contains recomputed metrics and baseline definitions; `ContainerLogistics_1_baseline_comparison.csv` contains per-query model and shared-event predictions.
