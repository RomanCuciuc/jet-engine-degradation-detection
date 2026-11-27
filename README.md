# Early Aircraft Engine Degradation Detection

This project compares engineered sensor-window features for XGBoost with ordered
sensor sequences for LSTM using NASA C-MAPSS FD001. The target is a warning when
remaining useful life is at most 20, 30 or 50 cycles.

## Current functionality

Data preparation validates FD001, splits histories by engine, fits preprocessing
on training engines and saves aligned inputs. Model training, evaluation and the
Streamlit interface are reserved for subsequent releases. Their existing entry
points report their availability. Model performance has not yet been measured.

## System requirements and installation

Use standard 64-bit CPython 3.14 with pip and venv. The current dependency is
NumPy 2.3.5, pinned in requirements.txt. Execution uses CPU. Initial installation
requires access to PyPI.

Windows requires the Python launcher or Python on PATH. Linux may require the
distribution's Python 3.14 venv package. Linux and macOS use Bash for the launchers.
Supported platforms require an available NumPy binary wheel. The current stage
needs no separately configured compiler. Future model/dashboard dependencies
will be pinned and tested when those components are implemented.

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
are unique within their source. Generated artifacts are excluded from Git.

## Training and application

Training will use train_xgboost.py and train_lstm.py after implementation. Saved
models, preprocessing and evaluation results will support independent dashboard
navigation.

run.bat and bash run.sh use .venv and launch Streamlit through the application
launcher when dashboard support is available. The current release reports that
support is unavailable. It does not perform training during launch.

## Project structure

- Docs/ contains project presentations.
- Dataset/CMAPSSData/ contains original NASA files and documentation.
- config.py defines shared parameters and paths.
- preprocessing.py implements validation, labels, splits, windows and features.
- setup_project.py implements portable environment checks, setup and launch.
- setup.bat and setup.sh install the environment.
- run.bat and run.sh provide application launchers.
- train_xgboost.py and train_lstm.py reserve training entry points.
- evaluate.py and app.py reserve evaluation and dashboard entry points.
- tests/ contains preparation invariant checks.
- models/ and results/ contain generated artifacts.

## Validation

Verified on Windows with CPython 3.14.4 in a newly created environment.
NumPy 2.3.5 installation, repeated setup, preparation and eight automated tests
passed. The launcher's unavailable-dashboard error was checked. Linux and macOS
scripts have not been executed on their target operating systems. Training and
dashboard validation depend on the subsequent implementations.

The baseline produces 13,077 training windows, 2,875 validation windows, 2,779
held-out windows and 11,196 official test windows. Each window has 15 sensors,
giving 90 XGBoost features. Tests cover reference statistics, labels, engine
isolation, causal inputs, train-only normalization, malformed data, test RUL and
artifact roundtrips.
