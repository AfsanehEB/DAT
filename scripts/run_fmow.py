"""DAT on FMoW (WILDS), 62 classes x 5 regions, CLIP ViT-L/14.

Reference sets: 50 images per (class, region) group from the training split,
selected with herding; groups with fewer than 50 candidates are skipped and get
a score of 0. Density: SLOF with k = 30, lambda = 10.

    --attr metadata  -> DAT   (true regions)
    --attr zeroshot  -> DAT*  (regions inferred zero-shot from region prompts)

Outputs go to a NEW directory <output_root>/fmow_<model>_<dat|datstar>_<timestamp>/.

Requires the `wilds` package and the FMoW v1.1 data (`--data_root` is the folder
that contains `fmow_v1.1/`).
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dat.density import slof  # noqa: E402
from dat.io_utils import make_run_dir, save_csv, save_json, seed_everything  # noqa: E402
from dat.models import ALL_MODELS, extract_embeddings, l2n, load_model  # noqa: E402
from dat.prompts import FMOW_CLASSES, FMOW_REGIONS  # noqa: E402
from dat.selection import build_reference_indices  # noqa: E402

NUM_CLASSES, NUM_REGIONS = 62, 5


def load_fmow(root):
    """Load WILDS FMoW (pandas>=2 needs ISO8601 date parsing)."""
    from wilds.datasets.fmow_dataset import FMoWDataset

    orig = pd.to_datetime

    def iso_to_datetime(*a, **kw):
        kw["format"] = "ISO8601"
        return orig(*a, **kw)

    pd.to_datetime = iso_to_datetime
    try:
        ds = FMoWDataset(root_dir=root, download=False)
    finally:
        pd.to_datetime = orig
    print("WILDS region index order:", ds.metadata_map["region"])
    return ds


class FMoWSplit(Dataset):
    def __init__(self, wilds_ds, split, preprocess):
        self.subset = wilds_ds.get_subset(split)
        region_col = wilds_ds.metadata_fields.index("region")
        self.a_array = self.subset.metadata_array[:, region_col].numpy().astype(int)
        self.y_array = self.subset.y_array.numpy().astype(int)
        self.preprocess = preprocess

    def __len__(self):
        return len(self.subset)

    def __getitem__(self, idx):
        img, y, _ = self.subset[idx]
        return self.preprocess(img), y, int(self.a_array[idx])


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data_root", required=True)
    p.add_argument("--model", default="ViT-L-14", choices=ALL_MODELS)
    p.add_argument("--attr", default="metadata", choices=["metadata", "zeroshot"])
    p.add_argument("--output_root", default="results")
    p.add_argument("--num_per_group", type=int, default=50)
    p.add_argument("--k", type=int, default=30)
    p.add_argument("--lam", type=float, default=10.0)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    seed_everything(args.seed)
    vlm = load_model(args.model, args.device)
    regions = FMOW_REGIONS
    tag = "dat" if args.attr == "metadata" else "datstar"
    run_dir = make_run_dir(args.output_root, f"fmow_{args.model}_{tag}")
    print(f"Writing outputs to {run_dir}")

    wilds_ds = load_fmow(args.data_root)
    train = FMoWSplit(wilds_ds, "train", vlm.preprocess)
    test = FMoWSplit(wilds_ds, "test", vlm.preprocess)

    # --------------------------------------------------------------- reference sets
    t0 = time.time()
    feats = extract_embeddings(vlm, DataLoader(train, batch_size=args.batch_size, shuffle=False,
                                               num_workers=args.num_workers))
    groups = [(c, r) for c in range(NUM_CLASSES) for r in range(NUM_REGIONS)]
    if args.attr == "metadata":
        a_pool = train.a_array
    else:
        # Zero-shot region of every training image. The paper runs used the
        # un-normalised text embeddings here, and "Over America." with a period.
        zs_regions = [r + "." if r == "Over America" else r for r in regions]
        region_text = vlm.encode_text(zs_regions)
        a_pool = (feats.to(args.device) @ region_text.t().float()).argmax(1).cpu().numpy()
    ref_idx, by_group = build_reference_indices(
        feats, train.y_array, groups, args.num_per_group, mode="metadata", a=a_pool,
        require_full_group=True)
    refs = {g: l2n(feats[idx]).to(args.device) for g, idx in by_group.items()}
    print(f"{len(refs)} / {len(groups)} (class, region) groups have a reference set")

    # --------------------------------------------------------------- text
    names = [c.replace("_", " ") for c in FMOW_CLASSES]
    class_text = l2n(vlm.encode_text([f"A satellite image of {n}" for n in names]))
    group_text = l2n(vlm.encode_text([f"A satellite image of {names[c]} {regions[r]}" for c, r in groups]))
    available = torch.tensor([g in refs for g in groups], dtype=torch.float32, device=args.device)
    group_cls = torch.tensor([c for c, _ in groups], device=args.device)
    W = F.one_hot(group_cls, NUM_CLASSES).float()                    # [G, C]
    has_ref = (available @ W) > 0                                     # [C]

    # --------------------------------------------------------------- test
    loader = DataLoader(test, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)
    preds, labels, regs = [], [], []
    for imgs, y, a in tqdm(loader, desc="DAT scoring"):
        z = l2n(vlm.encode_image(imgs))
        cos_g = z @ group_text.t()                                    # [B, G]
        cos_c = z @ class_text.t()                                    # [B, C]
        s = torch.zeros_like(cos_g)
        for j, g in enumerate(groups):
            if g in refs:
                s[:, j] = cos_g[:, j] / torch.pow(slof(z, refs[g], k=args.k, eps=1e-9), args.lam)
        class_score = (cos_c + s @ W) / float(NUM_REGIONS + 1)
        class_score[:, ~has_ref] = 0
        scores = torch.cat([s, class_score], dim=1)
        col_cls = torch.cat([group_cls, torch.arange(NUM_CLASSES, device=args.device)])
        preds.append(col_cls[scores.argmax(1)].cpu())
        labels.append(y)
        regs.append(a)
    elapsed = time.time() - t0

    pred, y, a = torch.cat(preds).numpy(), torch.cat(labels).numpy(), torch.cat(regs).numpy()
    region_names = wilds_ds.metadata_map["region"]
    per_region = {}
    correct_total, count_total = 0, 0
    for r in range(NUM_REGIONS):           # region 5 ('Other') is excluded, as in WILDS
        m = a == r
        if m.any():
            per_region[region_names[r]] = {"acc": 100.0 * float((pred[m] == y[m]).mean()), "n": int(m.sum())}
            correct_total += int((pred[m] == y[m]).sum())
            count_total += int(m.sum())
    wg = min(v["acc"] for v in per_region.values())
    avg = 100.0 * correct_total / count_total
    metrics = {"dat": {"worst_group": wg, "average": avg, "gap": avg - wg, "per_region": per_region},
               "runtime_sec": elapsed}

    save_csv(pd.DataFrame({"label": y, "region": a, "dat_pred": pred}), os.path.join(run_dir, "predictions.csv"))
    save_json(metrics, os.path.join(run_dir, "metrics.json"))
    save_json({"args": vars(args), "regions_prompts": regions, "wilds_regions": region_names},
              os.path.join(run_dir, "config.json"))
    print(json.dumps(metrics, indent=2))
    print(f"DAT{'*' if args.attr == 'zeroshot' else ''} (FMoW, {args.model}): "
          f"WG {wg:.2f} | Avg {avg:.2f} | Gap {avg - wg:.2f}")


if __name__ == "__main__":
    main()
