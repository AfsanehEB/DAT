"""Local density estimation used by DAT.

DAT rescales the image-text similarity of each (class, attribute) group by a
local density term computed against that group's reference set. We use the
Simplified Local Outlier Factor (SLOF): the ratio between the query's k-NN
distance to the reference set and the k-NN distances of its neighbours inside
the reference set. SLOF ~ 1 means the query lies in a region as dense as the
reference group; SLOF > 1 means it lies in a sparser (outlying) region.
"""

import torch

_CDIST_MODE = "use_mm_for_euclid_dist_if_necessary"


@torch.no_grad()
def slof(query: torch.Tensor, reference: torch.Tensor, k: int = 10, eps: float = 0.0) -> torch.Tensor:
    """Simplified Local Outlier Factor of each query w.r.t. a reference set.

    Args:
        query:     [N, D] query embeddings.
        reference: [M, D] reference embeddings (M must be > k).
        k:         number of nearest neighbours.
        eps:       added to the neighbours' k-distance before dividing
                   (0 for the binary benchmarks, 1e-9 for FMoW, as in the paper runs).

    Returns:
        [N] tensor of SLOF scores (NaN / inf are mapped to 1000).
    """
    query = torch.flatten(query, start_dim=1)
    reference = torch.flatten(reference, start_dim=1)

    # query -> reference distances, sorted
    d_qr = torch.cdist(query, reference, p=2, compute_mode=_CDIST_MODE)
    sorted_qr, idx = torch.sort(d_qr, dim=1)
    d_k_query = sorted_qr[:, k].unsqueeze(1)          # [N, 1]
    knn_idx = idx[:, :k]                              # [N, k]

    # reference -> reference distances (column 0 is the point itself)
    d_rr = torch.cdist(reference, reference, p=2, compute_mode=_CDIST_MODE)
    sorted_rr, _ = torch.sort(d_rr, dim=1)
    d_k_neighbours = sorted_rr[knn_idx, k]            # [N, k]

    scores = (d_k_query / (d_k_neighbours + eps)).mean(dim=1)
    return torch.nan_to_num(scores, nan=1000.0, posinf=1000.0, neginf=0.0)
