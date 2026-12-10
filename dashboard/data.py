from pathlib import Path
import pandas as pd
import streamlit as st
from training_common import read_json, file_hash
from preprocessing import load_trajectories

SENSORS = {
    2: "LPC outlet total temperature (°R)", 3: "HPC outlet total temperature (°R)",
    4: "LPT outlet total temperature (°R)", 6: "Bypass-duct total pressure (psia)",
    7: "HPC outlet total pressure (psia)", 8: "Physical fan speed (rpm)",
    9: "Physical core speed (rpm)", 11: "HPC outlet static pressure (psia)",
    12: "Fuel flow / HPC static pressure (pps/psi)", 13: "Corrected fan speed (rpm)",
    14: "Corrected core speed (rpm)", 15: "Bypass ratio", 17: "Bleed enthalpy",
    20: "HPT coolant bleed (lbm/s)", 21: "LPT coolant bleed (lbm/s)",
}


def sensor_label(name):
    return SENSORS.get(int(name.split('_')[1]), name)


def signature(folder, data_dir):
    paths = sorted(Path(folder).glob('*.csv')) + [Path(folder)/'evaluation_config.json']
    paths += [Path(data_dir)/f for f in ('train_FD001.txt', 'test_FD001.txt', 'RUL_FD001.txt')]
    return tuple((str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in paths)


@st.cache_data(show_spinner=False)
def load_evaluation(folder, data_dir, fingerprint):
    folder, data_dir = Path(folder), Path(data_dir)
    config = read_json(folder/'evaluation_config.json')

    for filename, info in config['provenance']['preparation']['dataset_files'].items():
        if file_hash(data_dir/filename) != info['sha256']:
            raise ValueError(f'Dataset differs from the evaluated run: {filename}')

    for filename, digest in config['result_hashes'].items():
        if file_hash(folder/filename) != digest:
            raise ValueError(f'Evaluation artifact changed: {filename}')

    frames = {name: pd.read_csv(folder/f'{name}.csv') for name in
              ('predictions', 'metrics', 'paired_metrics', 'engine_metrics')}

    rows = {name: load_trajectories(data_dir/f'{name}_FD001.txt') for name in ('train', 'test')}
    return config, frames, rows
