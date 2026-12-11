# Early Aircraft Engine Degradation Detection

## Goal

Compare XGBoost and LSTM to find which approach warns about approaching aircraft engine failure earlier and with fewer false alarms. The models predict whether an engine has 20, 30 or 50 operating cycles remaining before failure, or fewer. They predict a warning class, not the exact number of remaining cycles.

## Data

The project uses **NASA C-MAPSS FD001**, provided by the NASA Prognostics Center of Excellence. NASA researchers generated these sensor readings with a turbofan engine simulator as engines operated and gradually degraded.

FD001 contains 100 complete training engine histories and 100 incomplete test engine histories, with one operating condition and one degradation mode. The files are in `Dataset/CMAPSSData/`:

- `train_FD001.txt`: sensor readings up to failure for training engines.
- `test_FD001.txt`: sensor readings for test engines, ending before failure.
- `RUL_FD001.txt`: actual remaining cycles after the last recorded cycle of each test engine, used for evaluation.

## Models

Both models use the same 20-cycle history from 15 sensor channels:

- **XGBoost** uses 90 calculated features describing sensor levels, variation and changes over time.
- **LSTM** uses the sensor readings in chronological order to learn patterns over time.

Each model is trained separately for warning horizons of 20, 30 and 50 cycles: six trained models in total.

## Setup and launch

On Windows:

1. Install **Python 3.14 (64-bit)** with the Python launcher or Python added to PATH.
2. Double-click `setup.bat`. It creates `.venv` and installs the dependency versions listed in `requirements.txt`. Internet access is needed for installation.
3. Double-click `run.bat` to use the saved models and open the dashboard in a browser.

To train all six models, evaluate them and then open the dashboard, double-click `train_and_run.bat` instead. Training runs on the CPU.

Keep the launch window open while using the dashboard. Press `Ctrl+C` in that window to stop it.

For Linux/macOS, the equivalent commands are `bash setup.sh`, followed by `bash run.sh` or `bash train_and_run.sh`.
