# Feature-based XGBoost versus temporal LSTM: frozen FD001 evaluation

Run: best-repeat-cpu. Models, preprocessing, both threshold policies and the single-cycle alarm rule were frozen before evaluation in models/best-repeat-cpu/frozen_manifest.json. No fitting or tuning was performed during or between evaluations. Held-out comprises 15 complete engine histories and 2,779 windows. Official test comprises 100 truncated histories and 11,196 observed windows.

## Research finding

These results do not establish universal superiority of temporal deep learning. At threshold 0.5 LSTM has higher held-out F1 and lower per-cycle FPR at all horizons. On official-test observed windows it has higher F1 at H20/H30, but XGBoost has higher F1 at H50. Warning timing on complete held-out histories is mixed: with validation-FPR-selected thresholds, the mean paired LSTM-minus-XGBoost valid lead-time difference is 0.00 cycles at H20, +0.53 at H30 and -0.93 at H50; all paired medians are zero. Both approaches detect all 15 held-out engines in advance under both policies.

The comparison concerns two complete approaches (representation plus classifier). It does not isolate the causal effect of temporal representation. Higher cycle-level F1 does not necessarily imply earlier warnings. XGBoost has substantially lower measured inference time on this workload.

## held_out: baseline

Metrics below are percentages; decisions use frozen model-specific thresholds.

| H | Model | Threshold | Precision | Recall | F1 | FPR |
|---|---|---:|---:|---:|---:|---:|
| 20 | lstm | 0.500000000 | 92.95 | 87.94 | 90.38 | 0.85 |
| 20 | xgboost | 0.500000000 | 88.20 | 90.16 | 89.17 | 1.54 |
| 30 | lstm | 0.500000000 | 92.37 | 91.18 | 91.77 | 1.51 |
| 30 | xgboost | 0.500000000 | 91.63 | 89.46 | 90.53 | 1.64 |
| 50 | lstm | 0.500000000 | 94.74 | 87.19 | 90.81 | 1.84 |
| 50 | xgboost | 0.500000000 | 93.29 | 83.66 | 88.22 | 2.28 |

## held_out: validation_fpr

Metrics below are percentages; decisions use frozen model-specific thresholds.

| H | Model | Threshold | Precision | Recall | F1 | FPR |
|---|---|---:|---:|---:|---:|---:|
| 20 | lstm | 0.065932512 | 78.23 | 98.10 | 87.04 | 3.49 |
| 20 | xgboost | 0.159285232 | 79.18 | 97.78 | 87.50 | 3.29 |
| 30 | lstm | 0.094486907 | 79.41 | 97.85 | 87.67 | 5.10 |
| 30 | xgboost | 0.177911922 | 81.99 | 95.91 | 88.40 | 4.24 |
| 50 | lstm | 0.385503471 | 90.45 | 90.33 | 90.39 | 3.62 |
| 50 | xgboost | 0.286610544 | 86.75 | 90.72 | 88.69 | 5.26 |

## official_test: baseline

Metrics below are percentages; decisions use frozen model-specific thresholds.

| H | Model | Threshold | Precision | Recall | F1 | FPR |
|---|---|---:|---:|---:|---:|---:|
| 20 | lstm | 0.500000000 | 79.51 | 78.86 | 79.18 | 0.23 |
| 20 | xgboost | 0.500000000 | 70.45 | 75.61 | 72.94 | 0.35 |
| 30 | lstm | 0.500000000 | 83.22 | 74.70 | 78.73 | 0.46 |
| 30 | xgboost | 0.500000000 | 85.19 | 69.28 | 76.41 | 0.37 |
| 50 | lstm | 0.500000000 | 79.64 | 70.20 | 74.63 | 1.54 |
| 50 | xgboost | 0.500000000 | 88.63 | 72.12 | 79.53 | 0.80 |

## official_test: validation_fpr

Metrics below are percentages; decisions use frozen model-specific thresholds.

| H | Model | Threshold | Precision | Recall | F1 | FPR |
|---|---|---:|---:|---:|---:|---:|
| 20 | lstm | 0.065932512 | 53.42 | 95.12 | 68.42 | 0.92 |
| 20 | xgboost | 0.159285232 | 56.72 | 92.68 | 70.37 | 0.79 |
| 30 | lstm | 0.094486907 | 61.26 | 93.37 | 73.99 | 1.80 |
| 30 | xgboost | 0.177911922 | 68.72 | 87.35 | 76.92 | 1.22 |
| 50 | lstm | 0.385503471 | 76.26 | 75.40 | 75.82 | 2.02 |
| 50 | xgboost | 0.286610544 | 79.91 | 81.26 | 80.58 | 1.76 |

## Held-out advance detection and premature alarms

Valid lead time is failure cycle minus the first correctly positive cycle with 0 < RUL <= H. Raw lead time may reflect premature warnings and is not a measure of valid early detection. All rows below detect 15/15 engines with zero missed advance detections.

| Policy | H | Model | Mean valid lead | Median valid lead | Mean raw lead | Median raw lead | Engines with premature alarms / 15 |
|---|---:|---|---:|---:|---:|---:|---:|
| baseline | 20 | lstm | 18.00 | 20.00 | 21.13 | 22.00 | 8/15 |
| baseline | 20 | xgboost | 18.47 | 20.00 | 21.87 | 20.00 | 7/15 |
| baseline | 30 | lstm | 28.07 | 30.00 | 30.87 | 30.00 | 6/15 |
| baseline | 30 | xgboost | 27.13 | 27.00 | 29.93 | 27.00 | 7/15 |
| baseline | 50 | lstm | 45.27 | 48.00 | 55.93 | 50.00 | 7/15 |
| baseline | 50 | xgboost | 46.47 | 48.00 | 54.13 | 52.00 | 8/15 |
| validation_fpr | 20 | lstm | 19.87 | 20.00 | 28.27 | 26.00 | 13/15 |
| validation_fpr | 20 | xgboost | 19.87 | 20.00 | 27.00 | 24.00 | 13/15 |
| validation_fpr | 30 | lstm | 29.33 | 30.00 | 40.87 | 40.00 | 12/15 |
| validation_fpr | 30 | xgboost | 28.80 | 30.00 | 39.60 | 37.00 | 12/15 |
| validation_fpr | 50 | lstm | 47.33 | 50.00 | 65.07 | 52.00 | 10/15 |
| validation_fpr | 50 | xgboost | 48.27 | 48.00 | 63.53 | 57.00 | 11/15 |

## Paired held-out timing

The mean difference uses the same 15 detected engines for both models; positive values mean LSTM warned correctly earlier.

| Policy | H | LSTM earlier | XGBoost earlier | Tie | Mean difference | Median difference |
|---|---:|---:|---:|---:|---:|---:|
| baseline | 20 | 4 | 5 | 6 | -0.47 | 0.00 |
| validation_fpr | 20 | 1 | 1 | 13 | 0.00 | 0.00 |
| baseline | 30 | 7 | 2 | 6 | 0.93 | 0.00 |
| validation_fpr | 30 | 7 | 1 | 7 | 0.53 | 0.00 |
| baseline | 50 | 5 | 6 | 4 | -1.20 | 0.00 |
| validation_fpr | 50 | 2 | 5 | 8 | -0.93 | 0.00 |

The validation FPR budget was 5%, not a guarantee of equal evaluation FPR. On held-out, validation_fpr thresholds produce XGBoost/LSTM FPR of 3.29%/3.49% (H20), 4.24%/5.10% (H30), and 5.26%/3.62% (H50). Therefore the H30 LSTM timing advantage and H50 XGBoost timing advantage cannot be described as earlier warnings at matched false-alarm rates. Premature alarm incidence is high for both approaches under the recall-oriented policy and is reported separately above.

## Official-test censoring

Only 16, 25 and 33 engines have an observed eligible positive window at H20, H30 and H50, respectively. Remaining engines must not be counted as missed future warnings. Detection counts below apply only to observed opportunities; future unobserved readings are not inferred. Official-test lead times are not pooled with held-out lead times.

| Policy | H | Model | Detected / engines with observed opportunity | Engines without observed opportunity |
|---|---:|---|---:|---:|
| baseline | 20 | lstm | 12/16 | 84 |
| baseline | 20 | xgboost | 13/16 | 84 |
| baseline | 30 | lstm | 21/25 | 75 |
| baseline | 30 | xgboost | 22/25 | 75 |
| baseline | 50 | lstm | 29/33 | 67 |
| baseline | 50 | xgboost | 29/33 | 67 |
| validation_fpr | 20 | lstm | 15/16 | 84 |
| validation_fpr | 20 | xgboost | 14/16 | 84 |
| validation_fpr | 30 | lstm | 25/25 | 75 |
| validation_fpr | 30 | xgboost | 24/25 | 75 |
| validation_fpr | 50 | lstm | 30/33 | 67 |
| validation_fpr | 50 | xgboost | 31/33 | 67 |

## Computational cost

Single-run wall-clock measurements on CPU with two threads. Inference uses batch size 128 for LSTM and excludes model loading; preparation includes both representations and is shared per split. Timings are descriptive and subject to startup/system-load effects, not repeated benchmark estimates.

| Split | H | Model | Training seconds | Model inference ms | Shared preparation ms | Preparation plus inference ms | Model bytes |
|---|---:|---|---:|---:|---:|---:|---:|
| held_out | 20 | lstm | 28.587 | 47.056 | 44.990 | 92.046 | 27901 |
| held_out | 20 | xgboost | 0.880 | 6.468 | 44.990 | 51.458 | 196782 |
| held_out | 30 | lstm | 11.820 | 37.181 | 44.990 | 82.171 | 27901 |
| held_out | 30 | xgboost | 1.544 | 4.786 | 44.990 | 49.776 | 306972 |
| held_out | 50 | lstm | 24.556 | 39.255 | 44.990 | 84.244 | 27901 |
| held_out | 50 | xgboost | 0.832 | 3.122 | 44.990 | 48.111 | 156643 |
| official_test | 20 | lstm | 28.587 | 147.257 | 195.993 | 343.251 | 27901 |
| official_test | 20 | xgboost | 0.880 | 11.543 | 195.993 | 207.536 | 196782 |
| official_test | 30 | lstm | 11.820 | 151.774 | 195.993 | 347.768 | 27901 |
| official_test | 30 | xgboost | 1.544 | 18.745 | 195.993 | 214.738 | 306972 |
| official_test | 50 | lstm | 24.556 | 87.010 | 195.993 | 283.003 | 27901 |
| official_test | 50 | xgboost | 0.832 | 10.907 | 195.993 | 206.900 | 156643 |

## Limitations and verification

Only 15 held-out engines; windows overlap and are not independent samples. No statistical significance claim is made. Complete train-file EDA preceded the split, so held-out is independent of fitting but not wholly untouched exploratory data. The primary models use seed42; later seed experiments showed sensitivity and no consistent scheduler benefit. Hyperparameter search budgets differed between families, and repeated validation selection may be optimistic. Results concern simulated FD001 and a RUL-based warning proxy, not real aircraft safety or physical onset of degradation.

Both test sources are now evaluated and must not be reused as model-selection data while still claiming an untouched test. Earlier stage2-smoke outputs remain verification-only.

Verification independently recomputed confusion metrics, engine alarm events, valid/raw lead times, detection counts, censoring behavior and paired outcomes from predictions.csv. Model/preprocessing/threshold hashes match the pre-evaluation freeze. A serialization issue in the additional audit summary (NumPy integer to JSON) was corrected; it did not affect evaluate.py, raw prediction CSVs, models or metrics. The audit passed on rerun.

Files: metrics.csv, predictions.csv, engine_metrics.csv, paired_metrics.csv and evaluation_config.json are the primary pipeline exports. paired_summary.json and verification.json record the additional audit. The dashboard can load this experiment through its existing saved-result selection. No dashboard styling was changed.
