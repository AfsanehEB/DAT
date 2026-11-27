"""Stage 1 (binary benchmarks): build reference sets, compute SLOF densities and
cosine similarities for every test image, save them to a CSV and evaluate DAT.

Datasets: waterbirds, celeba, isic, covid.
Attribute source for the reference sets:
    --attr metadata   -> DAT  (ground-truth spurious attribute labels)
    --attr zeroshot   -> DAT* (attribute inferred zero-shot from attribute prompts)

All outputs go to a NEW directory  <output_root>/<dataset>_<model>_<dat|datstar>_<timestamp>/
containing  scores.csv, metrics.json, config.json, reference_indices.json.
Existing files are never overwritten.

Example:
    python scripts/compute_scores.py --dataset waterbirds --model ViT-L-14 \
        --data_root /path/to/waterbirds --attr metadata
"""

import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dat.datasets import DATASETS  # noqa: E402
from dat.density import slof  # noqa: E402
from dat.io_utils import make_run_dir, save_csv, save_json, seed_everything  # noqa: E402
from dat.models import ALL_MODELS, OPEN_CLIP_MODELS, extract_embeddings, l2n, load_model  # noqa: E402
from dat.prompts import get_prompts  # noqa: E402
from dat.scoring import evaluate_csv  # noqa: E402
from dat.selection import build_reference_indices, group_counts, group_embeddings  # noqa: E402

ALL_GROUPS = [(0, 0), (0, 1), (1, 0), (1, 1)]

# Settings used for the paper experiments.
CONFIG = {
    "waterbirds": dict(ref_split="train", num_per_group=56, k=10, groups=ALL_GROUPS,
                       zeroshot_mode="zeroshot_confident", normalize_query=True,
                       batch_size=256, drop_last=False, eps=1e-4, use_abs=False),
    # NOTE: CelebA test embeddings were not L2-normalised before computing SLOF
    # (reference embeddings are), and the CLIP runs used batch 512 with drop_last=True.
    "celeba": dict(ref_split="val", num_per_group=128, k=10, groups=ALL_GROUPS,
                   zeroshot_mode="zeroshot_argmax", normalize_query=False,
                   batch_size=512, drop_last=True, eps=1e-4, use_abs=False),
    # Group (malignant, colour patch) has only 2 training images, so it is not used.
    "isic": dict(ref_split="train", num_per_group=40, k=10, groups=[(0, 0), (0, 1), (1, 0)],
                 zeroshot_mode="zeroshot_confident", normalize_query=True,
                 batch_size=256, drop_last=False, eps=1e-4, use_abs=True),
    # COVID was evaluated with batch size 2 and drop_last=True (144 of 145 test images).
    "covid": dict(ref_split="train", num_per_group=40, k=10, groups=ALL_GROUPS,
                  zeroshot_mode="zeroshot_argmax", normalize_query=True,
                  batch_size=2, drop_last=True, eps=0.0, use_abs=False),
}
# ALIGN / AltCLIP CelebA runs used batch 256 without drop_last.
HF_OVERRIDES = {"celeba": dict(batch_size=256, drop_last=False)}
DEFAULT_MODEL = {"waterbirds": "ViT-L-14", "celeba": "ViT-L-14", "isic": "BiomedCLIP", "covid": "BiomedCLIP"}


def paper_lambda(dataset: str, attr: str, model: str) -> float:
    """Density exponent used in the paper (Sec. 4, 'Settings')."""
    if dataset == "celeba":
        return 1.0
    if dataset == "waterbirds" and attr == "zeroshot" and model in OPEN_CLIP_MODELS:
        return 1.0
    return 10.0


def zero_shot_attr_probs(feats: torch.Tensor, attr_text: torch.Tensor) -> torch.Tensor:
    """Softmax over cosine similarities to the attribute prompts (no temperature, as in the paper runs)."""
    return (feats @ l2n(attr_text).t()).softmax(dim=1)


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dataset", required=True, choices=list(CONFIG))
    p.add_argument("--data_root", required=True)
    p.add_argument("--model", default=None, choices=ALL_MODELS)
    p.add_argument("--model_path", default=None, help="local HF snapshot for ALIGN / AltCLIP")
    p.add_argument("--attr", default="metadata", choices=["metadata", "zeroshot"])
    p.add_argument("--output_root", default="results")
    p.add_argument("--num_per_group", type=int, default=None)
    p.add_argument("--k", type=int, default=None, help="SLOF neighbourhood size")
    p.add_argument("--selection", default="herding", choices=["herding", "kcenter"])
    p.add_argument("--lam", type=float, default=None, help="density exponent (default: paper value)")
    p.add_argument("--batch_size", type=int, default=None)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--isic_seed", type=int, default=1)
    p.add_argument("--seed", type=int, default=1024)
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    return p.parse_args()


@torch.no_grad()
def main():
    args = parse_args()
    seed_everything(args.seed)
    model_name = args.model or DEFAULT_MODEL[args.dataset]
    cfg = dict(CONFIG[args.dataset])
    vlm = load_model(model_name, args.device, args.model_path)
    if vlm.family == "hf":
        cfg.update(HF_OVERRIDES.get(args.dataset, {}))
    for key in ("num_per_group", "k", "batch_size"):
        if getattr(args, key) is not None:
            cfg[key] = getattr(args, key)
    lam = args.lam if args.lam is not None else paper_lambda(args.dataset, args.attr, model_name)
    prompts = get_prompts(args.dataset, model_name)
    groups = cfg["groups"]

    tag = "dat" if args.attr == "metadata" else "datstar"
    run_dir = make_run_dir(args.output_root, f"{args.dataset}_{model_name}_{tag}")
    print(f"Writing outputs to {run_dir}")

    # ------------------------------------------------------------------ data
    ds_cls = DATASETS[args.dataset]
    extra = {"seed": args.isic_seed} if args.dataset == "isic" else {}
    ref_pool = ds_cls(args.data_root, cfg["ref_split"], vlm.preprocess, **extra)
    test_set = ds_cls(args.data_root, "test", vlm.preprocess, **extra)
    print("reference pool groups:", group_counts(ref_pool.y_array, ref_pool.a_array))
    print("test groups:", group_counts(test_set.y_array, test_set.a_array))

    # ------------------------------------------------------------------ text embeddings
    attr_text = vlm.encode_text(prompts["attributes"])
    class_text = l2n(vlm.encode_text(prompts["classes"]))
    group_order = [(0, 1), (1, 0), (0, 0), (1, 1)]
    group_text = l2n(vlm.encode_text([prompts["groups"][g] for g in group_order]))

    # ------------------------------------------------------------------ reference set
    t0 = time.time()
    pool_loader = DataLoader(ref_pool, batch_size=cfg["batch_size"], shuffle=False,
                             drop_last=False, num_workers=args.num_workers)
    feats = extract_embeddings(vlm, pool_loader)
    if args.attr == "metadata":
        sel_kwargs = dict(mode="metadata", a=ref_pool.a_array)
    else:
        probs = zero_shot_attr_probs(feats.to(args.device), attr_text).cpu().numpy()
        sel_kwargs = dict(mode=cfg["zeroshot_mode"], a_probs=probs)
    ref_idx, by_group = build_reference_indices(
        feats, ref_pool.y_array, groups, cfg["num_per_group"], method=args.selection, **sel_kwargs)

    ref_subset = Subset(ref_pool, ref_idx)
    ref_imgs, ref_y, ref_a = next(iter(DataLoader(ref_subset, batch_size=len(ref_subset), shuffle=False)))
    z_ref = l2n(vlm.encode_image(ref_imgs))
    ref_y = ref_y.to(args.device)
    if args.attr == "metadata":
        ref_a = ref_a.to(args.device)
    else:  # group the reference images by their zero-shot attribute
        ref_a = zero_shot_attr_probs(z_ref, attr_text).argmax(dim=1)
    refs = group_embeddings(z_ref, ref_y, ref_a, groups)
    print("reference set sizes:", {g: int(v.shape[0]) for g, v in refs.items()})

    # ------------------------------------------------------------------ test pass
    test_loader = DataLoader(test_set, batch_size=cfg["batch_size"], shuffle=False,
                             drop_last=cfg["drop_last"], num_workers=args.num_workers)
    rows = []
    for imgs, y, a in tqdm(test_loader, desc="DAT scoring"):
        z = vlm.encode_image(imgs)
        z_q = l2n(z) if cfg["normalize_query"] else z
        lids = {g: slof(z_q, r, k=cfg["k"]).cpu().numpy() for g, r in refs.items()}
        z_n = l2n(z)
        cos_c = (z_n @ class_text.t()).cpu().numpy()
        cos_g = (z_n @ group_text.t()).cpu().numpy()
        batch = {
            "label": y.numpy(), "sensitive": a.numpy(), "predict": cos_c.argmax(1),
            "cos_sim_0": cos_c[:, 0], "cos_sim_1": cos_c[:, 1],
            "cosine_label0": cos_c[:, 0], "cosine_label1": cos_c[:, 1],
        }
        for j, (gy, ga) in enumerate(group_order):
            batch[f"cosine_label{gy}{ga}"] = cos_g[:, j]
        for (gy, ga), v in lids.items():
            batch[f"lid_{gy}{ga}"] = v
        rows.append(pd.DataFrame(batch))
    elapsed = time.time() - t0

    df = pd.concat(rows, ignore_index=True)
    csv_path = os.path.join(run_dir, "scores.csv")
    save_csv(df, csv_path)

    metrics, _ = evaluate_csv(csv_path, lam=lam, eps=cfg["eps"], use_abs=cfg["use_abs"])
    metrics["runtime_sec"] = elapsed
    save_json(metrics, os.path.join(run_dir, "metrics.json"))
    save_json({"dataset": args.dataset, "model": model_name, "attr": args.attr, "lambda": lam,
               "selection": args.selection, **{k: v for k, v in cfg.items() if k != "groups"},
               "groups": [list(g) for g in groups], "prompts": {k: (v if k != "groups" else
               {f"{g[0]}{g[1]}": t for g, t in v.items()}) for k, v in prompts.items()},
               "args": vars(args)}, os.path.join(run_dir, "config.json"))
    save_json({f"{g[0]}{g[1]}": v for g, v in by_group.items()}, os.path.join(run_dir, "reference_indices.json"))

    d = metrics["dat"]
    print(json.dumps(d, indent=2))
    print(f"DAT{'*' if args.attr == 'zeroshot' else ''} ({args.dataset}, {model_name}, lambda={lam:g}): "
          f"WG {d['worst_group']:.2f} | Avg {d['average']:.2f} | Gap {d['gap']:.2f}")


if __name__ == "__main__":
    main()
