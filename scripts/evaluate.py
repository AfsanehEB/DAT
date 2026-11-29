"""Stage 2: apply DAT scoring to a per-sample score CSV and report WG / Avg / Gap.

The input CSV is only read. Metrics are printed and, unless --no_save is given,
written to a NEW run directory under --output_root (existing files are never
overwritten).

Example:
    python scripts/evaluate.py --csv results/waterbirds_ViT-B-32_dat_<stamp>/scores.csv --dataset waterbirds
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from dat.io_utils import make_run_dir, save_csv, save_json  # noqa: E402
from dat.scoring import evaluate_csv  # noqa: E402

# Scoring settings used in the paper runs. lambda differs per dataset / variant and is read
# from the run's config.json (see paper_lambda in compute_scores.py).
EVAL_DEFAULTS = {
    "waterbirds": dict(eps=1e-4, use_abs=False),
    "celeba": dict(eps=1e-4, use_abs=False),
    "covid": dict(eps=0.0, use_abs=False),
}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", required=True, help="score CSV written by compute_scores.py")
    p.add_argument("--dataset", choices=list(EVAL_DEFAULTS), default=None,
                   help="selects the paper's eps / abs defaults")
    p.add_argument("--lam", type=float, default=None,
                   help="density exponent lambda (default: value in config.json next to the CSV, else 10)")
    p.add_argument("--eps", type=float, default=None)
    p.add_argument("--use_abs", type=int, choices=[0, 1], default=None)
    p.add_argument("--output_root", default="results")
    p.add_argument("--no_save", action="store_true", help="only print metrics")
    args = p.parse_args()

    cfg_path = os.path.join(os.path.dirname(os.path.abspath(args.csv)), "config.json")
    run_cfg = json.load(open(cfg_path)) if os.path.exists(cfg_path) else {}
    if args.dataset is None:
        args.dataset = run_cfg.get("dataset")
    if args.lam is None:
        args.lam = float(run_cfg.get("lambda", 10.0))

    d = EVAL_DEFAULTS.get(args.dataset, dict(eps=1e-4, use_abs=False))
    eps = d["eps"] if args.eps is None else args.eps
    use_abs = d["use_abs"] if args.use_abs is None else bool(args.use_abs)

    metrics, df = evaluate_csv(args.csv, lam=args.lam, eps=eps, use_abs=use_abs)
    metrics["source_csv"] = os.path.abspath(args.csv)
    print(json.dumps({k: v for k, v in metrics.items() if k != "zero_shot"}, indent=2))

    if not args.no_save:
        name = os.path.splitext(os.path.basename(args.csv))[0]
        run_dir = make_run_dir(args.output_root, f"eval_{name}_lam{args.lam:g}")
        save_json(metrics, os.path.join(run_dir, "metrics.json"))
        save_csv(df, os.path.join(run_dir, "predictions.csv"))
        print(f"Saved to {run_dir}")


if __name__ == "__main__":
    main()
