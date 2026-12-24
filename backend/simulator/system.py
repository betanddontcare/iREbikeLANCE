"""
Which data set is simulated: Warsaw, or another one from the environment variable SIMULATOR_DATA.
"""

import os

from simulator.dataset import Dataset
from simulator.warsaw import WARSAW_FILE


def data_file():
    return os.environ.get('SIMULATOR_DATA') or WARSAW_FILE


def load_system():
    path = data_file()
    if not os.path.exists(path):
        raise ValueError(f"There is no data set {path} (environment variable SIMULATOR_DATA)")
    return Dataset.load(path)
