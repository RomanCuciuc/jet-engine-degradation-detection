# LSTM validation error diagnostics

This is a descriptive audit of three frozen LSTM models on 15 validation engines and 2,875 causal windows per horizon. No model training, threshold retuning, held-out evaluation or official-test evaluation was performed. Models were selected earlier by minimum validation log loss.

Near-boundary means abs(RUL-H) <= 5, including both sides of the inclusive RUL <= H label boundary. Far means more than 10 cycles from that boundary. A high-score false positive has score >= 0.9; a low-score false negative has score <= 0.1. These scores are not calibrated confidence guarantees. These diagnostic cutoffs do not change labels or acceptance criteria.

## Baseline threshold 0.5

| H | FP | FN | Total errors | Errors within 5 cycles of boundary | Top three engines by error count | Their share of errors | High-score FP / low-score FN |
|---|---:|---:|---:|---:|---|---:|---:|
| 20 | 24 | 35 | 59 | 42 (71.2%) | [31, 7, 86] | 47.5% | 3 / 7 |
| 30 | 39 | 46 | 85 | 62 (72.9%) | [12, 75, 45] | 37.6% | 0 / 11 |
| 50 | 76 | 80 | 156 | 73 (46.8%) | [50, 83, 75] | 35.9% | 7 / 11 |

Each horizon has 165 near-boundary windows, just 5.74% of the validation windows. All 15 validation engines have at least one error at threshold 0.5 for every horizon; errors are not confined to a single outlier. Engine rankings use raw error counts and are descriptive, with ties ordered by engine ID. Engine window counts and normalized metrics are included in engine_metrics.csv.

## Errors away from the boundary

| H | FP at RUL > H+10 | FN at RUL < H-10 | High-confidence errors more than 10 cycles away | FN in final six cycles (RUL 0 through 5) |
|---|---:|---:|---:|---:|
| 20 | 6 | 0 | 0 | 0 / 90 |
| 30 | 1 | 0 | 0 | 0 / 90 |
| 50 | 29 | 24 | 1 | 0 / 90 |

At H=50, engine 75 cycle 168 has RUL=61 and score=0.910910 (false positive). Engine 35 cycle 148 has RUL=33 and score=0.115287 (false negative). Both directions of error occur beyond the immediate boundary.

## Consecutive errors at threshold 0.5

| H | Longest FP sequence: engine, cycles, length | Longest FN sequence: engine, cycles, length |
|---|---|---|
| 20 | 86, 242-247, 6 | 31, 215-223, 9 |
| 30 | 75, 188-198, 11 | 12, 140-147, 8 |
| 50 | 50, 130-147, 18 | 45, 108-119, 12 |

These overlapping-window errors are correlated. They are not independent failures. Long false-positive sequences mean that a short persistence filter would not necessarily remove them; no alternative alarm rule was tested.

## Existing validation FPR policy

Thresholds below were already saved with the models; no new thresholds were selected in this audit.

| H | Threshold | FP | FN | Recall | FPR |
|---|---:|---:|---:|---:|---:|
| 20 | 0.065932512 | 91 | 2 | 99.37% | 3.55% |
| 30 | 0.094486907 | 118 | 10 | 97.85% | 4.90% |
| 50 | 0.385503471 | 104 | 53 | 93.07% | 4.93% |

## Interpretation and limits

H20/H30 errors are concentrated around the artificial warning boundary: a one-cycle difference switches the target, but does not imply an equally abrupt change in sensors. This pattern is consistent with boundary ambiguity, not proof that those errors are irreducible. H50 has broader errors and both premature warnings and missed in-window observations. This audit does not establish whether the cause is overfitting, initialization, insufficient history or representation. It does not justify changing H, relabeling observations, excluding difficult engines, or claiming performance on independent data.

No misses were observed in the final six cycles on validation, but this is neither an independent-test result nor a substitute for measuring advance detection lead time. Validation has been reused for model selection; the small sample and overlapping windows limit generalization claims.

## Reproduction and artifacts

Run from source: `.venv/Scripts/python.exe -B results/diagnostics/lstm-validation-errors/analyze.py`. Existing outputs are protected against overwrite; use a new diagnostic directory for a repeated audit.

summary.json records definitions, paths and aggregate counts; engine_metrics.csv includes denominators, confusion counts and longest error runs; boundary_bands.csv includes error rates with denominators; errors.csv lists each erroneous window with engine, cycle, true RUL, score and error type for both policies. Source models and prepared validation arrays were verified by hashes and prediction reload.
