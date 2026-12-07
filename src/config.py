"""
FILE PURPOSE: small helpers used by every script: read the YAML config, fix random seeds,
choose CPU or GPU, and make output folders.
"""
import os
import random
import pathlib

import numpy as np
import yaml


"""
repo_root(): returns the absolute path of the repository folder (the folder that contains src/ and scripts/).
"""
def repo_root():
    return pathlib.Path(__file__).resolve().parents[1]


"""
load_config(path): reads a YAML file and returns it as a nested Python dictionary.
The path is relative to the repository folder unless it is absolute. Default: the file named in the environment variable
SBI_CONFIG if it is set (e.g. a cluster or test config), otherwise configs/prototype.yaml.
"""
def load_config(path=None):
    path = pathlib.Path(path or os.environ.get("SBI_CONFIG", "configs/prototype.yaml"))
    if not path.is_absolute():
        path = repo_root() / path
    with open(path, "r") as f:
        return yaml.safe_load(f)


"""
set_seed(seed): sets the random seed of Python, NumPy and PyTorch so a run can be repeated exactly.
"""
def set_seed(seed):
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


"""
get_device(): returns "cuda" if an NVIDIA GPU is visible to PyTorch, otherwise "cpu".
The same code therefore runs on your laptop (CPU) and later on the cluster (GPU).
"""
def get_device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


"""
ensure_dir(path): creates a folder (and parents) if it does not exist and returns it as a Path.
"""
def ensure_dir(path):
    p = pathlib.Path(path)
    p.mkdir(parents=True, exist_ok=True)
    return p
