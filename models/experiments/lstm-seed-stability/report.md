# LSTM sensitivity to training seed

Primary experiment: three additional seeds (7, 123, 2026), each paired between fixed learning rate and ReduceLROnPlateau, for H=20/30/50: 18 new models. Training initialization and minibatch shuffling vary together. The FD001 engine split remains fixed at split seed 42 (70 training, 15 validation, 15 held-out engines). No held-out or official-test evaluation was performed.

Seed42 is shown separately as historical context: configurations and the scheduler were initially investigated using that seed. It is excluded from the primary three-seed means. No best seed was selected, no ensemble was formed, and previously selected models were not replaced.

## Validation log loss across new seeds

Sample standard deviations summarize training-seed sensitivity on this fixed validation set; they are not confidence intervals for independent engines. Lower loss is better.

| H | Fixed mean ± sample SD | Scheduled mean ± sample SD | Scheduled wins / ties / losses |
|---|---:|---:|---:|
| 20 | 0.055840 ± 0.001922 | 0.056693 ± 0.001993 | 0 / 1 / 2 |
| 30 | 0.079687 ± 0.004213 | 0.079943 ± 0.003843 | 0 / 2 / 1 |
| 50 | 0.130116 ± 0.001374 | 0.129611 ± 0.001451 | 1 / 2 / 0 |

## Paired results

Positive scheduled-minus-fixed difference means worse loss with the scheduler.

| Seed | H | Fixed loss | Scheduled loss | Difference |
|---|---:|---:|---:|---:|
| 7 | 20 | 0.058052800 | 0.058553630 | +0.000500829 |
| 7 | 30 | 0.075548248 | 0.076316473 | +0.000768225 |
| 7 | 50 | 0.128596717 | 0.128596717 | +0.000000000 |
| 123 | 20 | 0.054878585 | 0.056935097 | +0.002056512 |
| 123 | 30 | 0.079540984 | 0.079540984 | +0.000000000 |
| 123 | 50 | 0.130476474 | 0.128962867 | -0.001513607 |
| 2026 | 20 | 0.054589566 | 0.054589566 | +0.000000000 |
| 2026 | 30 | 0.083970640 | 0.083970640 | +0.000000000 |
| 2026 | 50 | 0.131273543 | 0.131273543 | +0.000000000 |
| 42 (historical) | 20 | 0.047624630 | 0.047300152 | -0.000324478 |
| 42 (historical) | 30 | 0.071444469 | 0.071444469 | +0.000000000 |
| 42 (historical) | 50 | 0.119417468 | 0.118939781 | -0.000477686 |

## Metrics at threshold 0.5

Values below are percentages, averaged equally over the three new seeds. They are not pooled predictions or ensemble scores.

| H | Variant | Precision mean | Recall mean | F1 mean | F1 range | FPR mean | FPR range |
|---|---|---:|---:|---:|---:|---:|---:|
| 20 | fixed | 88.345 | 88.889 | 88.602 | 87.461–90.424 | 1.445 | 1.289–1.719 |
| 20 | scheduled | 87.170 | 89.735 | 88.429 | 87.461–89.590 | 1.628 | 1.367–1.797 |
| 30 | fixed | 89.356 | 88.746 | 89.013 | 88.151–90.717 | 2.047 | 1.660–2.282 |
| 30 | scheduled | 89.164 | 88.674 | 88.879 | 88.151–90.316 | 2.089 | 1.660–2.324 |
| 50 | fixed | 91.690 | 88.235 | 89.914 | 89.039–90.400 | 2.907 | 2.607–3.412 |
| 50 | scheduled | 91.182 | 88.671 | 89.903 | 89.007–90.400 | 3.112 | 2.701–3.412 |

## Interpretation

The small scheduler gains observed at seed42 did not replicate consistently. For H20, two new seeds worsened and one tied. For H30, one worsened and two tied. For H50, one improved and two tied. All three new seeds had higher validation log loss than seed42 for both variants at every horizon. This is consistent with seed sensitivity and with prior configuration selection on seed42; this experiment does not isolate those effects.

For H50 the mean scheduler log loss is slightly lower, but mean F1 at 0.5 is nearly unchanged and mean FPR is higher (2.907% to 3.112%). There is no consistent improvement across metrics or horizons. Three additional seeds on the same validation engines are insufficient to claim statistical significance, optimal hyperparameters, or independent generalization.

All 18 new runs stopped through early stopping before 50 epochs. Training/validation losses match exactly within each pair until the first learning-rate change, supporting a matched initial trajectory. Scheduled and fixed runs that tie restored the same best loss; later updates need not produce different selected checkpoints.

## Verification and reproduction

All 18 new and six historical reference artifacts were checked by loading predictions on validation, recomputing log loss/confusion counts/thresholds, validating provenance and unchanged parameters apart from training seed and scheduler, checking minimum-loss checkpoint restoration and early stopping, and replaying the scheduler from learning histories. Previous model and main-code checksums are unchanged.

experiment_plan.json contains the exact seeds, all 18 commands, source commit and hashes. run_all.py executes the planned runs sequentially; analyze.py verifies and summarizes them. Existing outputs are protected against overwrite. validation_runs.csv contains every model, best epoch and metrics; paired_comparison.csv contains per-seed differences; aggregate.json includes mean, sample SD and range; threshold_policies.csv records both saved policies. The six new run directories contain full model artifacts and histories; console logs are separate. All paths are local generated artifacts ignored by Git.
