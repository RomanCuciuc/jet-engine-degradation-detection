# Selected six-model repeat: validation comparison

All six models were trained from scratch on CPU with seed42, two threads and the unchanged FD001 preparation (70 training engines; 15 validation engines, 2,875 validation windows). Held-out and official-test evaluation has not been performed for this run.

Configurations were selected by minimum validation log loss in the preceding experiments. This is not selection by maximum F1 or minimum FPR at threshold 0.5. Seed42 remains the original protocol seed; the sensitivity experiment was not used to choose a new seed. The scheduler does not have a demonstrated universal advantage across seeds.

## Baseline to current results

Each cell is original baseline-cpu → best-repeat-cpu, in percent, at threshold 0.5. These are validation results on overlapping windows, not independent-test findings.

| Model | H | Precision | Recall | F1 | FPR |
|---|---:|---:|---:|---:|---:|
| XGBoost | 20 | 91.09 → 91.09 | 87.62 → 87.62 | 89.32 → 89.32 | 1.05 → 1.05 |
| LSTM | 20 | 94.79 → 92.11 | 86.67 → 88.89 | 90.55 → 90.47 | 0.59 → 0.94 |
| XGBoost | 30 | 91.78 → 91.29 | 88.82 → 87.96 | 90.27 → 89.59 | 1.54 → 1.62 |
| LSTM | 30 | 91.48 → 91.48 | 90.11 → 90.11 | 90.79 → 90.79 | 1.62 → 1.62 |
| XGBoost | 50 | 94.91 → 94.42 | 85.36 → 86.27 | 89.88 → 90.16 | 1.66 → 1.85 |
| LSTM | 50 | 92.58 → 90.01 | 84.84 → 89.54 | 88.54 → 89.78 | 2.46 → 3.60 |

## Learning histories

| Model | H | Best round or epoch | Completed rounds or epochs | Validation log loss |
|---|---:|---:|---:|---:|
| xgboost | 20 | 156 | 166 | 0.048825901 |
| lstm | 20 | 25 | 35 | 0.047300152 |
| xgboost | 30 | 385 | 395 | 0.072014939 |
| lstm | 30 | 4 | 14 | 0.071444469 |
| xgboost | 50 | 194 | 204 | 0.113103050 |
| lstm | 50 | 20 | 30 | 0.118939781 |

All six runs stopped through early stopping. Predictions, train/validation loss histories, selected checkpoints and both threshold policies exactly reproduced their frozen reference models. Saved models were reloaded and scores verified; confusion counts and log loss were independently recomputed. No previous model artifacts or main project code were modified.

XGBoost H30 has lower validation log loss but worse threshold-0.5 F1 than the original baseline. LSTM H50 has higher recall and F1, accompanied by higher FPR than the original baseline. This tradeoff is retained explicitly; the selection criterion was not changed after observing the table.

## Existing threshold policies

| Model | H | Policy | Threshold | Precision (%) | Recall (%) | F1 (%) | FPR (%) |
|---|---:|---|---:|---:|---:|---:|---:|
| xgboost | 20 | baseline | 0.500000000 | 91.0891 | 87.6190 | 89.3204 | 1.0547 |
| xgboost | 20 | validation_fpr | 0.159285232 | 78.6967 | 99.6825 | 87.9552 | 3.3203 |
| lstm | 20 | baseline | 0.500000000 | 92.1053 | 88.8889 | 90.4685 | 0.9375 |
| lstm | 20 | validation_fpr | 0.065932512 | 77.4752 | 99.3651 | 87.0654 | 3.5547 |
| xgboost | 30 | baseline | 0.500000000 | 91.2946 | 87.9570 | 89.5947 | 1.6183 |
| xgboost | 30 | validation_fpr | 0.177911922 | 80.4921 | 98.4946 | 88.5880 | 4.6058 |
| lstm | 30 | baseline | 0.500000000 | 91.4847 | 90.1075 | 90.7909 | 1.6183 |
| lstm | 30 | validation_fpr | 0.094486907 | 79.4066 | 97.8495 | 87.6686 | 4.8963 |
| xgboost | 50 | baseline | 0.500000000 | 94.4206 | 86.2745 | 90.1639 | 1.8483 |
| xgboost | 50 | validation_fpr | 0.286610544 | 87.7278 | 94.3791 | 90.9320 | 4.7867 |
| lstm | 50 | baseline | 0.500000000 | 90.0131 | 89.5425 | 89.7772 | 3.6019 |
| lstm | 50 | validation_fpr | 0.385503471 | 87.2549 | 93.0719 | 90.0696 | 4.9289 |

## Artifacts

This complete six-model bundle is named best-repeat-cpu. selection_plan.json records per-horizon configurations, reference models, exact commands and source-code hashes. reproduction/run_all.py executes the six commands; reproduction/verify.py verifies the repeat and generates summaries. Existing outputs are protected against overwrite. Model subdirectories contain weights, metadata, thresholds, validation predictions and learning histories. baseline_comparison.csv contains threshold-0.5 changes in percentage points; validation_summary.csv contains both policies; validation_review.json records checkpoint/reproduction checks.

The global baseline defaults are unchanged. The application displays saved evaluation outputs; this training run does not create or replace independent evaluation outputs or switch the dashboard. The named bundle is available for a separately authorized evaluation. Model artifacts are local generated files ignored by Git.
