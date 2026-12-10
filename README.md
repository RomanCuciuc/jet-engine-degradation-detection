# Early Aircraft Engine Degradation Detection

This project compares engineered sensor-window features for XGBoost with ordered
sensor sequences for LSTM using NASA C-MAPSS FD001. The target is a warning when
remaining useful life is at most 20, 30 or 50 cycles.

## Current functionality

Data preparation validates FD001, splits histories by engine, fits preprocessing
on training engines and saves aligned inputs. XGBoost and LSTM training, validation
threshold selection, model persistence and inference are implemented for all three
horizons. Frozen-model evaluation exports cycle predictions, classification metrics,
engine warning events and paired comparisons for complete held-out and truncated
official test histories. A four-section Streamlit dashboard explores these saved results.
Short verification runs are explicitly separated from research experiments.

## Start the application

The project provides two launch workflows. On Windows, double-click the appropriate
file in this directory. Python 3.14 must already be installed; when .venv is absent,
the launcher runs setup to install the pinned dependencies.

| Workflow | Windows | Linux/macOS |
|---|---|---|
| Use trained models | `run.bat` | `bash run.sh` |
| Train all six models, evaluate and open the dashboard | `train_and_run.bat` | `bash train_and_run.sh` |

The saved-model workflow loads and checks the six model bundles. It reuses a
verified evaluation when present, or generates predictions and evaluation files
when absent. It then opens the local dashboard in the default browser. No model
is fitted during this workflow or dashboard navigation. Missing models produce
an explanatory error. The default run is the last successfully launched run, or
`best-repeat-cpu` when there is no local launch history.

The full workflow prepares FD001 in an isolated directory and trains the six fixed
configurations in `configs/selected_models.json`. These reproduce the settings
selected for `best-repeat-cpu`, including the H=20/H=50 LSTM learning-rate scheduler.
Seed 42, the 70/15/15 engine split, CPU execution and validation threshold selection
are unchanged. Models and thresholds are frozen before evaluation. The launcher
does not search parameters or tune on held-out or official test data.

Every full launch uses a new timestamped run name. Existing experiments are
protected from overwrite. New files are stored in `models/<run-name>/`,
`results/prepared/<run-name>/` and `results/evaluations/<run-name>/`.
The training profile is saved with preparation artifacts; `launch_freeze.json`
records model artifact checksums before evaluation. An interrupted run retains
its completed files, and a new run name starts a fresh full workflow.

Both wrappers delegate to `launch.py`, the common workflow entry point. Examples:

```powershell
.\run.bat --run-name best-repeat-cpu
.\train_and_run.bat --run-name reproduction-01
.venv\Scripts\python.exe -B launch.py run --run-name best-repeat-cpu --check-only
.venv\Scripts\python.exe -B launch.py train --run-name verification-01 --run-kind verification --no-ui
```

`--check-only` validates the launch plan without training or writing artifacts.
`--no-ui` completes the workflow without starting Streamlit. `--headless` starts
Streamlit without opening a browser. `--port` selects a port; otherwise a free local
port is chosen. The server listens only on 127.0.0.1. The launcher window remains
open while the dashboard runs; Ctrl+C stops it. Saved research results are retained.
New evaluations default to `experiment`; `--run-kind verification` marks execution
checks, and smoke run names always produce verification results. Existing
evaluations keep their recorded kind. `results/launch_state.json` is local state
excluded from version control.

## System requirements and installation

Use standard 64-bit CPython 3.14 with pip and venv. Core dependencies are
NumPy 2.3.5, XGBoost 3.2.0, scikit-learn 1.8.0, PyTorch 2.10.0,
[Streamlit 1.56.0](https://pypi.org/project/streamlit/1.56.0/) and
[pandas 2.3.3](https://pypi.org/project/pandas/2.3.3/). These and their
shared runtime dependencies are pinned in requirements.txt. Execution uses CPU.
Initial installation requires access to PyPI. Platform-specific dependencies
selected by binary wheels are recorded by the installed environment.

Windows requires the Python launcher or Python on PATH. Linux may require the
distribution's Python 3.14 venv package. Linux and macOS use Bash for the launchers.
Supported platforms require binary wheels for all pinned packages. The current
PyTorch macOS wheels target Apple Silicon. Windows uses the Microsoft Visual C++
2015-2022 x64 runtime if the DLL loader reports it missing. macOS XGBoost may
require the OpenMP runtime (libomp). Linux requires a compatible glibc and OpenMP
runtime for the published wheels. PyPI may install platform-specific accelerator
runtime packages on Linux even though training explicitly uses CPU.

Upstream installation details are available in the
[XGBoost installation guide](https://xgboost.readthedocs.io/en/stable/install.html)
and [PyTorch installation guide](https://pytorch.org/get-started/locally/).

Run setup.bat on Windows or bash setup.sh on Linux/macOS from this directory.
Setup checks Python and required files, creates .venv, installs requirements.txt
and checks dependencies. Repeated setup reuses and verifies the environment.

## Data preparation and tests

On Windows, run these commands from this directory.

    .venv\Scripts\python.exe preprocessing.py
    .venv\Scripts\python.exe -m unittest discover -s tests -v

On Linux/macOS, use the corresponding environment interpreter.

    .venv/bin/python preprocessing.py
    .venv/bin/python -m unittest discover -s tests -v

Default paths resolve relative to this directory regardless of working directory.
Options --data-dir and --output-dir select alternative locations. Options --window
and --seed control the history window and reproducible engine partition.

Baseline settings are W=20, stride 1, seed 42 and 70/15/15 engines in training,
validation and held-out partitions. The official test contains 100 separate
engines. Splitting uses NumPy default_rng permutation. The exact IDs are saved.
Re-running preparation replaces its artifacts in the selected output directory.

## Inputs and preprocessing

Only Dataset/CMAPSSData/train_FD001.txt, test_FD001.txt and RUL_FD001.txt are read.
Other supplied scenarios remain outside this experiment.

Training rows determine retained nonconstant sensors and the scaler. Both models
use the same sensors and window endpoints. IDs, cycle numbers, settings, RUL and
future observations are excluded from model inputs.

XGBoost receives six features per sensor in this order: mean, population standard
deviation, minimum, maximum, least-squares slope and endpoint rate of change.
Features retain raw sensor units. LSTM receives ordered windows standardized with
the training-row mean and population standard deviation, shaped [N, W, F].
Incomplete windows are skipped.

Labels use RUL <= H and include failure with RUL=0 on complete histories.
Official test RUL equals last observed cycle plus supplied final RUL minus current
cycle. Targets are stored separately from the input arrays.

## Generated artifacts

The results directory contains the following reproducible outputs.

- splits.json saves exact engine IDs and seed.
- preprocessing.json saves sensor order, feature order and scaler.
- run_config.json saves parameters, environment and input identities.
- data_audit.json saves hashes, counts, continuity, constants and reference checks.
- class_balance.csv gives class counts/proportions for original rows and eligible
  window endpoints, by source, split and horizon.
- windows_train.npz, windows_validation.npz, windows_held_out.npz and
  windows_official_test.npz contain xgboost, lstm, engine_id, cycle, rul, labels
  and horizons arrays. Label columns follow the horizons array.

Bundle filenames identify the split and source. Training, validation and held-out
originate from train_FD001. Official test originates from test_FD001. Engine IDs
are unique within their source. The repository can include saved research artifacts;
local environment files, caches and launch state are excluded from Git.

## Training

Run preparation once before training. Training verifies the prepared train and
validation bundles against their source histories, split and scaler. It reads
only these two input bundles. Both scripts share the same preparation artifacts.

Windows commands for configuration validation and training are shown below.

    .venv\Scripts\python.exe train_xgboost.py --check-only
    .venv\Scripts\python.exe train_lstm.py --check-only
    .venv\Scripts\python.exe train_xgboost.py --run-name baseline
    .venv\Scripts\python.exe train_lstm.py --run-name baseline

Linux/macOS use .venv/bin/python in place of the Windows interpreter path.
Each training command processes H=20, 30 and 50 by default. The --horizons option
accepts a subset, for example --horizons 50. The --check-only option verifies
configuration and inputs without fitting or writing model artifacts.

Starting defaults in config.py are configurable through --help.

- XGBoost uses binary:logistic, histogram trees, depth 3, 300 estimators and
  learning rate 0.05. Validation log loss controls early stopping.
- LSTM uses one recurrent layer with 32 hidden units and a linear logit output,
  BCEWithLogitsLoss, Adam, learning rate 0.001, batch size 128 and up to 50 epochs.
  Gradient norms are clipped at 5.0.
- Patience is 10 and training seed is 42. CPU execution uses two threads.
- Class weighting defaults to none. With --class-weight balanced, the positive
  weight is the negative/positive ratio computed exclusively from training labels.
- LSTM uses unweighted validation log loss for checkpoint selection. The checkpoint
  with the lowest observed validation loss is restored before threshold selection.
  --min-delta controls the improvement needed to reset early-stopping patience.
- XGBoost predictions automatically use best_iteration from validation early
  stopping, including after model reload.

Hyperparameters can be varied using separate run names and compared on validation.
Seeds and deterministic PyTorch algorithms support repeatability on the same
software and device. Cross-platform numerical identity is not guaranteed, as
described in the [PyTorch reproducibility documentation](https://docs.pytorch.org/docs/2.10/notes/randomness.html).

## Threshold policies

Each model stores a baseline threshold of 0.5 and a validation_fpr policy.
The latter maximizes validation recall subject to FPR <= --fpr-budget (default
0.05). Ties prefer the higher threshold. Threshold candidates are distinct
validation scores plus an explicit all-negative cutoff just above 1.0.
A score equal to its threshold is positive. The all-negative policy can be
selected when no useful detection meets the budget. Undefined precision is null.

Threshold metadata records the achieved validation confusion counts, recall,
precision, F1 and FPR. These thresholds are frozen for later evaluation.
Validation performance is distinct from independent held-out results.

## Model artifacts and inference

Artifacts are saved under models/<run-name>/<model>/h<horizon>/.

- model.json contains the XGBoost classifier, or model.pt contains LSTM weights.
- metadata.json contains architecture/parameters, preprocessing, split provenance,
  input hashes, software versions, selected checkpoint, training time and thresholds.
- training_logs.csv records training and validation losses for each iteration
  or epoch. LSTM logs also include per-epoch timing.
- validation_predictions.npz records engine IDs, cycles, labels and scores.

training_seconds measures fitting and checkpoint selection. Input reconstruction,
threshold selection, serialization and reload verification are outside that timer.

The run-level run.json binds both model families to the same input artifacts,
training seed and FPR budget. An existing horizon is protected against overwrite.
Additional horizons can be trained into the same compatible run. A failed horizon
leaves completed horizons available and publishes no partial horizon directory.
A run lock prevents concurrent writes. An interrupted process may leave the lock
for inspection. A different run name starts an independent experiment.

SavedPredictor in modeling.py loads a horizon directory and verifies its model
checksum. predict_inputs accepts already-prepared model arrays.
predict_sensor_windows accepts raw retained-sensor windows shaped [N, W, F] and
the exact ordered sensor names. It reconstructs features or standardized sequences
using the saved metadata and returns scores, classes, threshold and horizon.
Target labels and RUL are outside this inference interface.

Example using a saved LSTM artifact from the source directory:

    from modeling import SavedPredictor
    predictor = SavedPredictor("models/baseline/lstm/h50")
    result = predictor.predict_sensor_windows(raw_windows, sensor_names,
                                              policy="validation_fpr")

Model bundles are self-contained for inference. Training logs are stored beside
each model to preserve independent runs.

## Evaluation

Evaluation requires all six saved models in one run. It loads frozen weights and
validation thresholds without training or tuning on evaluation data.

    .venv\Scripts\python.exe evaluate.py --run-name baseline --run-kind experiment

The default run kind is verification. A short execution check uses separate artifacts:

    .venv\Scripts\python.exe train_xgboost.py --run-name stage2-smoke --estimators 8
    .venv\Scripts\python.exe train_lstm.py --run-name stage2-smoke --epochs 2
    .venv\Scripts\python.exe launch.py run --run-name stage2-smoke --no-ui

The two training commands create smoke artifacts when absent. Existing saved smoke
models can be evaluated directly; training does not overwrite an existing horizon.

Outputs are stored in results/evaluations/<run-name>/. Existing output is protected
against overwrite; --output-dir selects a different destination. Each CSV includes
run_name, run_kind, source and split. Smoke runs cannot be marked as experiments.
Verification outputs are not evidence for final research conclusions.

- predictions.csv contains actual scores, frozen thresholds, decisions and separate
  retrospective ground truth at each eligible window endpoint.
- metrics.csv contains confusion counts, precision, recall, F1, FPR, accuracy,
  class/window/engine counts, detection coverage, misses, raw and valid lead-time
  summaries, premature-alarm incidence and timing.
- engine_metrics.csv contains first warnings, first valid pre-failure warnings,
  raw/valid lead times, premature warnings, observed opportunity and censoring.
- paired_metrics.csv contains per-engine results for both models and LSTM minus
  XGBoost lead-time differences only when both detect. Outcomes distinguish earlier,
  tied, one-model-only and neither-model detections.
- evaluation_config.json contains the run kind, dataset identities, saved model
  metadata, evaluation environment, timing scope and SHA-256 hashes of result files.

Both policies evaluate identical scores. A single score >= threshold is a warning;
no persistence rule is applied. First valid warnings require 0 < RUL <= H.
Failure-only warnings contribute to classification but are missed advance warnings.
Missing alarms and undefined ratios are empty CSV fields, not fabricated zeroes.
Mean/median valid lead time use detected_engines as their denominator; raw lead
times use raw_warning_engines. Premature incidence uses all evaluated engines.

Held-out complete histories supply full-lifecycle coverage and misses. Official
test classification uses observed windows only. Its absent warnings remain
censored, with full-lifecycle coverage/misses empty. observed_opportunity_engines
reports the engines whose eligible observations enter the pre-failure warning
region. Its lead times describe observed warnings only and remain separate from
complete-history statistics.

CPU inference timing excludes loading and uses two threads and batches of 128 for
LSTM. Shared preparation time includes both input representations, labels and window
construction; preparation_and_inference_seconds is that shared cost plus the given
model's inference. It is not a separately optimized single-model pipeline benchmark.

## Application

The workflow launcher starts the local Streamlit app using .venv. The app reads
results/evaluations/*/evaluation_config.json and verifies result and dataset
checksums. Opening app.py directly without evaluation artifacts shows an explicit
preparation message; it does not invent predictions.

The four dashboard blocks are Engine Monitoring, Overall Performance, Warning
Horizon Analysis and Engine-by-Engine Comparison. Select a saved run, partition,
engine, horizon, threshold policy and observed cycle. Input tables show raw sensor
windows, named XGBoost features and standardized LSTM sequences with cycle labels.
Decisions, scores and thresholds are displayed alongside a separate ground-truth
panel. The score percentage refers to the Warning class, not real-aircraft risk.

Replay reveals scores and alarm events only through the selected cycle. Full
retrospective mode shows the observed trajectory. Warning-region shading and
failure annotations are retrospective in both modes. Official test curves stop at
their observations even when inferred failure is later. Aggregate tables always
describe the full selected evaluation partition, not the replay prefix.

The interface uses a light content area and a dark control panel. XGBoost is blue
and LSTM is orange consistently across decision cards and comparison charts.
Detailed input matrices and timing records are expandable; the main engine table
keeps paired timing and premature alarms visible. Verification runs display a
persistent warning. The interactive output is a browser dashboard, not an
automatically generated PDF. Evaluation CSV/JSON files remain the reusable output
for research plots and reports.

## Project structure

- launch.py orchestrates both workflows; app.py is the thin Streamlit entry point.
- dashboard/ contains UI composition, styles, data loading and charts.
- configs/selected_models.json records the six selected training configurations.
- Docs/ contains project presentations.
- Dataset/CMAPSSData/ contains original NASA files and documentation.
- config.py defines shared parameters and paths.
- preprocessing.py implements validation, labels, splits, windows and features.
- setup_project.py implements portable environment checks, setup and launch.
- setup.bat and setup.sh install the environment.
- run.bat and run.sh provide application launchers.
- train_xgboost.py and train_lstm.py implement training commands.
- training_common.py validates inputs, selects thresholds and manages artifacts.
- lstm_training.py implements the LSTM training loop and checkpoint selection.
- modeling.py defines the LSTM architecture and saved-model inference.
- evaluate.py evaluates frozen models and saves result artifacts.
- app.py displays model inputs, replay and evaluation comparisons.
- tests/ contains preparation, training, evaluation and dashboard checks.
- models/ and results/ contain generated artifacts.

## Validation

Verified on Windows with CPython 3.14.4. Installation, tests and dashboard execution
are checked in the project environment and a separate clean virtual environment.
All 24 tests passed in both environments, including the saved-run integration
checks. The local Streamlit server also passed HTTP page and health checks.
Preparation produces 13,077 training,
2,875 validation, 2,779 held-out and 11,196 official test windows. Each window
has 15 sensors and produces 90 XGBoost features.

A short stage2-smoke run trained all six classifiers on the complete training
partition with eight XGBoost estimators and two LSTM epochs per horizon.
Every model was saved, reloaded and checked for matching validation scores.
These runs verify execution and serialization. Their saved-model evaluation covers
2,779 held-out and 11,196 official test windows, with 24 aggregate result rows
(two models, three horizons, two policies and two partitions). These are verification
results, not final research findings. Training does not generate these predictions.

Automated checks cover data preparation, threshold optimality and ties, invalid
inputs, split isolation, preprocessing consistency, transactional artifact writes,
checkpoint restoration, deterministic LSTM training and inference roundtrips.
Evaluation checks include inclusive boundaries, premature/failure-only warnings,
censoring, independent confusion-count reconstruction, frozen policy scores and
artifact hashes. Streamlit AppTest covers empty-artifact startup and navigation
across cycle, policy, horizon and partition, including replay visibility.
Saved-run integration checks are skipped when stage2-smoke model/evaluation artifacts
are absent. Launcher checks cover saved-result reuse and protection against
overwriting existing runs or silently training when models are missing.
Linux/macOS installation and runtime execution remain unverified on those systems.

## CPU baseline training and validation (December 8, 2026)

Run `baseline-cpu` trained all six models with the baseline settings above, without
hyperparameter search. The commands were:

    .venv\Scripts\python.exe -B train_xgboost.py --run-name baseline-cpu
    .venv\Scripts\python.exe -B train_lstm.py --run-name baseline-cpu

Training used 13,077 windows from 70 engines. Validation used 2,875 windows from
15 separate engines. No held-out or official test evaluation was performed for
this run. The results below are validation results used for model development,
including checkpoint and threshold selection, not independent research estimates.

| Model | Horizon | Best step / steps executed | Validation log loss | Precision at 0.5 | Recall at 0.5 | F1 at 0.5 | FPR at 0.5 |
|---|---:|---|---:|---:|---:|---:|---:|
| XGBoost | 20 | 156 / 166 rounds | 0.048826 | 0.910891 | 0.876190 | 0.893204 | 0.010547 |
| XGBoost | 30 | 168 / 178 rounds | 0.072544 | 0.917778 | 0.888172 | 0.902732 | 0.015353 |
| XGBoost | 50 | 121 / 131 rounds | 0.118031 | 0.949128 | 0.853595 | 0.898830 | 0.016588 |
| LSTM | 20 | 13 / 23 epochs | 0.047879 | 0.947917 | 0.866667 | 0.905473 | 0.005859 |
| LSTM | 30 | 4 / 14 epochs | 0.071444 | 0.914847 | 0.901075 | 0.907909 | 0.016183 |
| LSTM | 50 | 6 / 16 epochs | 0.127819 | 0.925820 | 0.848366 | 0.885402 | 0.024645 |

All models stopped after ten steps without a new validation minimum and retained
the best checkpoint. XGBoost validation losses largely plateaued near their minima.
LSTM training losses continued to fall while validation fluctuated or worsened,
especially at H=50: validation loss rose from 0.127819 at epoch 6 to 0.190640 at
epoch 16. The saved model is from epoch 6, not the last epoch. This pattern is
consistent with overfitting after the selected checkpoint.

| Model | Horizon | Validation-selected threshold | Recall | FPR |
|---|---:|---:|---:|---:|
| XGBoost | 20 | 0.159285 | 0.996825 | 0.033203 |
| XGBoost | 30 | 0.143013 | 0.982796 | 0.047718 |
| XGBoost | 50 | 0.246674 | 0.937255 | 0.049763 |
| LSTM | 20 | 0.030203 | 0.990476 | 0.042578 |
| LSTM | 30 | 0.094487 | 0.978495 | 0.048963 |
| LSTM | 50 | 0.271508 | 0.915033 | 0.047867 |

The selected thresholds meet the 5% validation FPR budget, but their actual FPRs
are not identical. They do not establish a matched-FPR or independent model
advantage. Neither threshold policy has been assessed on the independent sets
for this run. No full-lifecycle lead-time conclusion is drawn from these tables.

All six saved models reproduced their stored validation scores within rtol=1e-6
and atol=1e-7. Checks verified finite losses, minimum-loss checkpoint selection,
early stopping, matching provenance, CPU settings and unweighted training.
Confusion counts and validation log loss were independently recomputed with
scikit-learn. Both saved threshold policies were rechecked against the validation
scores. The environment passed pip check.

Per-step learning histories and validation predictions remain in each model
directory. `archive/experiments/baseline-cpu/validation_summary.csv` contains both policies,
loss diagnostics and measured training time. `validation_review.json` records
the checks and validation-only scope. Total recorded fitting/checkpoint time
was approximately 2.34 seconds for XGBoost and 16.86 seconds for LSTM, excluding
input validation, threshold selection and serialization.

## Active runs and archives

Active models stay in `models/`. Historical experiments are preserved under
`archive/experiments/`, and technical checks under `archive/verification/`.
See [archive inventory](archive/README.md) and [model directory](models/README.md).
Archived evaluations appear only when **Show verification runs** is enabled.
The launcher resolves archived runs by their original names. Archived run names
cannot be reused for training. Historical commands describe completed runs;
new training uses a new name through `train_and_run.bat` or `launch.py train`.
