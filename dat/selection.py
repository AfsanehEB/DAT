"""Reference-set construction.

For every (class y, attribute a) group we pick a small, deterministic set of
reference embeddings from a labelled pool (train or validation split) using
feature-space herding (or k-center as an alternative).

Three ways of assigning the attribute ``a`` of the pool samples are supported:

* ``metadata``            - ground-truth attribute labels (DAT).
* ``zeroshot_argmax``     - attribute = argmax of zero-shot attribute prompts (DAT*).
* ``zeroshot_confident``  - per class, rank samples by the zero-shot probability of
                            the target attribute, keep those above ``conf_thresh``
                            and top up with the most probable remaining ones
                            (up to ``cand_factor * k`` candidates), then herd (DAT*,
                            used for Waterbirds / ISIC).
"""

from collections import defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np
import torch

Group = Tuple[int, int]


@torch.no_grad()
def select_herding(feats: torch.Tensor, k: int) -> torch.Tensor:
    """Greedy mean-matching herding with deterministic tie-breaking."""
    n = feats.size(0)
    if n <= k:
        return torch.arange(n, dtype=torch.long)
    mu = feats.mean(0, keepdim=True)
    chosen = torch.zeros(n, dtype=torch.bool)
    running_sum = torch.zeros_like(mu)
    sel = []
    for t in range(k):
        idxs = torch.nonzero(~chosen, as_tuple=False).squeeze(1)
        scores = -torch.norm((running_sum + feats[idxs]) / (t + 1) - mu, dim=1)
        candidates = idxs[torch.nonzero(scores == torch.max(scores), as_tuple=False).squeeze(1)]
        j = int(candidates.min().item())
        chosen[j] = True
        sel.append(j)
        running_sum = running_sum + feats[j:j + 1]
    return torch.tensor(sel, dtype=torch.long)


@torch.no_grad()
def select_kcenter(feats: torch.Tensor, k: int) -> torch.Tensor:
    """Greedy k-center starting from the point closest to the mean."""
    n = feats.size(0)
    if n <= k:
        return torch.arange(n, dtype=torch.long)
    mu = feats.mean(0, keepdim=True)
    start = torch.argmin(torch.cdist(feats, mu).squeeze(1))
    selected = [start.item()]
    min_d = torch.cdist(feats, feats[start:start + 1]).squeeze(1)
    for _ in range(1, k):
        candidates = torch.nonzero(min_d == torch.max(min_d), as_tuple=False).squeeze(1)
        nxt = int(candidates.min().item())
        selected.append(nxt)
        min_d = torch.minimum(min_d, torch.cdist(feats, feats[nxt:nxt + 1]).squeeze(1))
    return torch.tensor(selected, dtype=torch.long)


SELECTORS = {"herding": select_herding, "kcenter": select_kcenter}


def _select(feats: torch.Tensor, pool: Sequence[int], k: int, method: str) -> List[int]:
    local = SELECTORS[method](feats[list(pool)], min(k, len(pool)))
    return [int(pool[i]) for i in local.tolist()]


def build_reference_indices(
    feats: torch.Tensor,
    y: np.ndarray,
    groups: Iterable[Group],
    num_per_group: int,
    mode: str = "metadata",
    a: np.ndarray = None,
    a_probs: np.ndarray = None,
    method: str = "herding",
    conf_thresh: float = 0.65,
    cand_factor: int = 4,
    require_full_group: bool = False,
    verbose: bool = True,
) -> Tuple[List[int], Dict[Group, List[int]]]:
    """Select reference indices for every group.

    Args:
        feats:   [N, D] (L2-normalised) embeddings of the pool, in dataset order.
        y:       [N] class labels.
        groups:  (y, a) groups to build.
        mode:    'metadata' | 'zeroshot_argmax' | 'zeroshot_confident'.
        a:       [N] attribute labels (metadata mode).
        a_probs: [N, A] zero-shot attribute probabilities (zero-shot modes).
        require_full_group: skip groups with fewer than ``num_per_group`` candidates
                 (used for FMoW) instead of taking all of them.

    Returns:
        (sorted unique indices, {group: selected indices})
    """
    y = np.asarray(y).astype(int)
    if mode == "metadata":
        a_assign = np.asarray(a).astype(int)
    elif mode in ("zeroshot_argmax", "zeroshot_confident"):
        a_assign = np.asarray(a_probs).argmax(axis=1)
    else:
        raise ValueError(f"Unknown reference mode: {mode}")

    by_group: Dict[Group, List[int]] = {}
    skipped = []
    for (cls, a_t) in groups:
        idx_cls = np.nonzero(y == cls)[0]
        if mode == "zeroshot_confident":
            p_t = a_probs[idx_cls, a_t]
            hi = idx_cls[p_t >= conf_thresh]
            if len(hi) < num_per_group:
                rem, p_rem = idx_cls[p_t < conf_thresh], p_t[p_t < conf_thresh]
                extra = rem[np.argsort(-p_rem)[:max(0, cand_factor * num_per_group - len(hi))]]
                pool = np.concatenate([hi, extra]) if extra.size else hi
            else:
                pool = hi
        else:
            pool = idx_cls[a_assign[idx_cls] == a_t]

        if len(pool) == 0 or (require_full_group and len(pool) < num_per_group):
            skipped.append(((cls, a_t), len(pool)))
            continue
        if len(pool) < num_per_group and verbose:
            print(f"[WARN] group {(cls, a_t)} has only {len(pool)} candidates; taking all.")
        by_group[(cls, a_t)] = _select(feats, pool.tolist(), num_per_group, method)

    if skipped and verbose:
        print(f"Skipped {len(skipped)} groups with too few candidates "
              f"(< {num_per_group if require_full_group else 1}).")
    indices = sorted({i for v in by_group.values() for i in v})
    return indices, by_group


def group_embeddings(z: torch.Tensor, y: torch.Tensor, a: torch.Tensor, groups: Iterable[Group]):
    """Split reference embeddings into {group: [n_g, D]} tensors (empty groups omitted)."""
    out = {}
    for (cls, a_t) in groups:
        mask = (y == cls) & (a == a_t)
        if mask.any():
            out[(cls, a_t)] = z[mask]
    return out


def group_counts(y: np.ndarray, a: np.ndarray) -> Dict[Group, int]:
    counts = defaultdict(int)
    for yi, ai in zip(np.asarray(y).astype(int), np.asarray(a).astype(int)):
        counts[(yi, ai)] += 1
    return dict(sorted(counts.items()))
