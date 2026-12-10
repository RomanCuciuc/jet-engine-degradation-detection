#Create and validate the local Python environment.
import argparse
import importlib.util
import os
from pathlib import Path
import subprocess
import sys
import venv

ROOT = Path(__file__).resolve().parent
VERSION = (3, 14)# (3, 10)


def check():
    if sys.version_info[:2] != VERSION or sys.maxsize <= 2**32:
        raise RuntimeError("Python 3.14 (64-bit) is required.")

    for name in ("requirements.txt",
                 "config.py",
                 "preprocessing.py",
                 "app.py",
                 "launch.py",
                 "artifact_paths.py",
                 "dashboard/app.py",
                 "configs/selected_models.json",
                 "evaluate.py",
                 "train_xgboost.py",
                 "train_lstm.py",
                 "modeling.py",
                 "lstm_training.py",
                 "training_common.py",
                 "Dataset/CMAPSSData/train_FD001.txt",
                 "Dataset/CMAPSSData/test_FD001.txt",
                 "Dataset/CMAPSSData/RUL_FD001.txt"):
        if not (ROOT / name).is_file():
            raise RuntimeError(f"Required project file is missing: {name}")


def main():
    # in cmd run
    parser = argparse.ArgumentParser(description=__doc__)

    #todo extend
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--run", action="store_true")

    args = parser.parse_args()
    try:
        check()
        if args.run:
            if importlib.util.find_spec("streamlit") is None:
                raise RuntimeError("Streamlit is missing. Run setup.bat or bash setup.sh first.")
            subprocess.run([sys.executable, str(ROOT / "launch.py"), "run"], cwd=ROOT, check=True)
        elif not args.check:
            environment = ROOT / ".venv"
            interpreter = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

            if not environment.exists():
                venv.EnvBuilder(with_pip=True).create(environment)
            if not interpreter.is_file():
                raise RuntimeError("Existing .venv is incomplete. Use a fresh project directory.")

            subprocess.run([str(interpreter), str(Path(__file__).resolve()), "--check"], check=True)
            #subprocess.run([str(interpreter), "-v", "pip", "check"], check=True)
            subprocess.run([str(interpreter), "-m", "pip", "install", "-r", str(ROOT / "requirements.txt")], check=True)
            subprocess.run([str(interpreter), "-m", "pip", "check"], check=True)

            subprocess.run([str(interpreter), "-c",
                            "import numpy, xgboost, sklearn, torch, streamlit, pandas; "
                            "print('NumPy', numpy.__version__, 'XGBoost', xgboost.__version__, "
                            "'scikit-learn', sklearn.__version__, 'PyTorch', torch.__version__, "
                            "'Streamlit', streamlit.__version__, 'pandas', pandas.__version__)"],
                           check=True)

            print("Setup complete. Use run.bat / bash run.sh for saved models, or train_and_run.bat / bash train_and_run.sh to train.")
        else:
            print("Python and required files verified")
    except (OSError, RuntimeError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Setup failed: {error}\n")


if __name__ == "__main__":
    main()
