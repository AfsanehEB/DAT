"""Output helpers that never overwrite existing files.

Every run writes into a brand-new directory ``<output_root>/<run_name>_<timestamp>``.
Files are opened in exclusive-create mode ('x'), so an existing file can never be
replaced, even if two runs start in the same second.
"""

import json
import os
import random
import time

import numpy as np
import torch


def make_run_dir(output_root: str, run_name: str) -> str:
    os.makedirs(output_root, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    base = os.path.join(output_root, f"{run_name}_{stamp}")
    path, i = base, 1
    while True:
        try:
            os.makedirs(path, exist_ok=False)
            return path
        except FileExistsError:
            path = f"{base}_{i}"
            i += 1


def _open_new(path: str):
    return open(path, "x", newline="")  # raises FileExistsError instead of overwriting


def save_csv(df, path: str):
    with _open_new(path) as f:
        df.to_csv(f, index=False)


def save_json(obj, path: str):
    with _open_new(path) as f:
        json.dump(obj, f, indent=2, default=str)


def seed_everything(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
