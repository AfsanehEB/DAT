"""DAT scoring and group-robustness metrics for the binary benchmarks.

Given per-sample cosine similarities and SLOF densities (the CSV written by
``scripts/compute_scores.py``), DAT computes

    s~_{y,a}(x) = s_{y,a}(x) / (D_{y,a}(x) + eps) ** lambda          (group scores)
    c~_y(x)     = (s~_{y,0}(x) + s~_{y,1}(x) + s_y(x)) / 3            (class score)

and predicts the class of the arg-max over all group and class scores.
Groups without a reference set get a score of 0.
"""

import numpy as np
import pandas as pd

GROUPS = [(0, 0), (0, 1), (1, 0), (1, 1)]
# Column order used for the arg-max (ties resolve to the first column).
_ARGMAX_ORDER = ["g01", "g10", "g11", "g00", "c1", "c0"]


def dat_predict(df: pd.DataFrame, lam: float = 10.0, eps: float = 1e-4, use_abs: bool = False) -> np.ndarray:
    """Return DAT class predictions for every row of a score CSV."""
    s = {}
    for (y, a) in GROUPS:
        cos, lid = f"cosine_label{y}{a}", f"lid_{y}{a}"
        if lid in df.columns and df[lid].notna().all():
            cos_v = df[cos].values
            factor = 1.0 / np.power(df[lid].values + eps, lam)
            s[f"g{y}{a}"] = np.abs(cos_v) * np.abs(factor) if use_abs else cos_v * factor
        else:
            s[f"g{y}{a}"] = np.zeros(len(df))
    for y in (0, 1):
        s[f"c{y}"] = (s[f"g{y}0"] + s[f"g{y}1"] + df[f"cosine_label{y}"].values) / 3.0
    mat = np.stack([s[k] for k in _ARGMAX_ORDER], axis=1)
    winner = mat.argmax(axis=1)
    label_of = np.array([0, 1, 1, 0, 1, 0])  # class of each column in _ARGMAX_ORDER
    return label_of[winner]


def group_metrics(y: np.ndarray, a: np.ndarray, pred: np.ndarray) -> dict:
    """Per-group accuracy, worst-group accuracy, average accuracy and gap (all in %)."""
    y, a, pred = map(np.asarray, (y, a, pred))
    per_group = {}
    for (yi, ai) in GROUPS:
        m = (y == yi) & (a == ai)
        if m.any():
            per_group[f"y={yi},a={ai}"] = {"acc": 100.0 * float((pred[m] == y[m]).mean()), "n": int(m.sum())}
    wg = min(v["acc"] for v in per_group.values())
    avg = 100.0 * float((pred == y).mean())
    return {"worst_group": wg, "average": avg, "gap": avg - wg, "per_group": per_group, "n": int(len(y))}


def evaluate_csv(path: str, lam: float = 10.0, eps: float = 1e-4, use_abs: bool = False):
    """Load a score CSV and return (metrics_dict, dataframe_with_predictions). Read-only."""
    df = pd.read_csv(path)
    pred = dat_predict(df, lam=lam, eps=eps, use_abs=use_abs)
    zs = df[["cosine_label0", "cosine_label1"]].values.argmax(axis=1)
    out = df.assign(dat_pred=pred, zs_pred=zs)
    metrics = {
        "dat": group_metrics(df["label"], df["sensitive"], pred),
        "zero_shot": group_metrics(df["label"], df["sensitive"], zs),
        "settings": {"lambda": lam, "eps": eps, "use_abs": use_abs},
    }
    return metrics, out
