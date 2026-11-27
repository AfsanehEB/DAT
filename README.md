# DAT: Density-Aware Translation of Spurious Correlations in Zero-Shot VLMs

[![arXiv](https://img.shields.io/badge/arXiv-2606.01710-b31b1b.svg)](https://arxiv.org/abs/2606.01710)
[![ICML 2026](https://img.shields.io/badge/ICML-2026-blue.svg)](https://icml.cc/virtual/2026/poster/63156)

Official implementation of

> **Density-Aware Translation of Spurious Correlations in Zero-Shot VLMs**<br>
> Afsaneh Hasanebrahimi, Hanxun Huang, Christopher Leckie, Sarah Erfani<br>
> *International Conference on Machine Learning (ICML), 2026*

---

## Overview

Zero-shot vision-language models such as CLIP often rely on spurious correlations. A waterbird, for
example, is recognised from its water background rather than the bird itself. Existing fixes usually
need fine-tuning or careful prompt engineering.

**DAT** is a training-free alternative. CLIP-style embeddings lie on an anisotropic shell with a
modality gap: common, spuriously aligned patterns concentrate in dense regions, while rare groups are
pushed outward. Cosine similarity ignores this structure. DAT rescales each image–group similarity by
the image's local density relative to a small reference set for that group:

$$
\tilde s_{y,a}(x) = \frac{s_{y,a}(x)}{\big(D_{y,a}(z) + \epsilon\big)^{\lambda}}
$$

* $s_{y,a}(x)$: cosine similarity between the image and the group prompt (e.g. *"a photo of a waterbird in land"*)
* $D_{y,a}(z)$: Simplified Local Outlier Factor (SLOF) of the image embedding with respect to the
  reference set $R_{y,a}$, which is selected by feature-space herding
* $\lambda$: density scaling exponent

Group scores are combined with the class prompt score $s_y(x)$ into an attribute-averaged class score,
and the prediction is the class of the highest score.

| Variant | Spurious-attribute information |
|---------|--------------------------------|
| **DAT**  | reference sets are built with attribute labels |
| **DAT\*** | attributes are inferred zero-shot from attribute prompts, so no attribute labels are needed |

All backbones stay frozen; nothing is trained or fine-tuned.

---

## Repository structure

```
DAT/
├── dat/
│   ├── density.py        # SLOF density estimator
│   ├── selection.py      # herding / k-center reference-set selection
│   ├── models.py         # CLIP (open_clip), BiomedCLIP, ALIGN, AltCLIP wrappers
│   ├── datasets.py       # Waterbirds, CelebA, COVID-19, ISIC loaders
│   ├── prompts.py        # class, group and attribute prompts
│   ├── scoring.py        # DAT scoring + WG / Avg / Gap metrics
│   └── io_utils.py       # run folders, write-once outputs
├── scripts/
│   ├── compute_scores.py # Waterbirds / CelebA / COVID-19 (/ ISIC)
│   ├── run_fmow.py       # FMoW
│   ├── evaluate.py       # re-score a saved scores.csv (e.g. a different λ)
│   └── reproduce_paper.sh
├── requirements.txt
└── README.md
```

---

## Installation

```bash
git clone https://github.com/AfsanehEB/DAT.git
cd DAT

conda create -n dat python=3.10 -y
conda activate dat
pip install -r requirements.txt
pip install wilds==2.0.0      # only needed for FMoW
```

Pretrained weights are downloaded automatically on first use. To keep them out of your home
directory, point the caches to a larger disk:

```bash
export HF_HOME=/path/to/large/disk/hf_cache
export TORCH_HOME=/path/to/large/disk/torch_cache
export XDG_CACHE_HOME=/path/to/large/disk/cache
```

### Supported backbones

| `--model`    | Checkpoint |
|--------------|------------|
| `ViT-B-32`   | CLIP ViT-B/32 (open_clip, `openai`) |
| `ViT-L-14`   | CLIP ViT-L/14 (open_clip, `laion2b_s32b_b82k`) |
| `RN50`       | CLIP ResNet-50 (open_clip, `openai`) |
| `BiomedCLIP` | `microsoft/BiomedCLIP-PubMedBERT_256-vit_base_patch16_224` |
| `ALIGN`      | `kakaobrain/align-base` |
| `AltCLIP`    | `BAAI/AltCLIP` |

ALIGN and AltCLIP can also be loaded from a local snapshot with `--model_path /path/to/snapshot`.

---

## Datasets

Download the datasets and pass their folder with `--data_root`.

| Dataset | Task (y) / spurious attribute (a) | Expected contents of `--data_root` | Source |
|---------|-----------------------------------|------------------------------------|--------|
| Waterbirds | landbird vs. waterbird / land vs. water background | `metadata.csv` + image folders | [group_DRO](https://github.com/kohpangwei/group_DRO) |
| CelebA | dark vs. blond hair / gender | `list_attr_celeba.txt`, `list_eval_partition.txt`, `img_align_celeba/` | [CelebA](https://mmlab.ie.cuhk.edu.hk/projects/CelebA.html) |
| COVID-19 | pneumonia / sex | `metadata.csv`, `images/` | [covid-chestxray-dataset](https://github.com/ieee8023/covid-chestxray-dataset) |
| FMoW | 62 land-use classes / 5 regions | folder containing `fmow_v1.1/` | [WILDS](https://wilds.stanford.edu/datasets/#fmow) |

---

## Quick start

```bash
# DAT on Waterbirds with CLIP ViT-L/14
python scripts/compute_scores.py --dataset waterbirds --model ViT-L-14 \
    --data_root /path/to/waterbirds --attr metadata

# DAT* (zero-shot attributes)
python scripts/compute_scores.py --dataset waterbirds --model ViT-L-14 \
    --data_root /path/to/waterbirds --attr zeroshot

# COVID-19 with BiomedCLIP
python scripts/compute_scores.py --dataset covid --model BiomedCLIP \
    --data_root /path/to/covid-chestxray-dataset --attr metadata

# FMoW with CLIP ViT-L/14
python scripts/run_fmow.py --data_root /path/to/fmow --model ViT-L-14 --attr metadata
```

Example output:

```
DAT (waterbirds, ViT-L-14, lambda=10): WG 83.33 | Avg 89.58 | Gap 6.24
```

### Outputs

Every run creates a **new** folder `results/<dataset>_<model>_<dat|datstar>_<timestamp>/`. Existing
files are never overwritten. The folder contains:

| File | Content |
|------|---------|
| `scores.csv` | per test image: SLOF densities (`lid_ya`), cosine similarities (`cosine_label*`), label, attribute |
| `metrics.json` | worst-group / average accuracy, gap and per-group accuracy (DAT and plain zero-shot) |
| `config.json` | all settings and prompts used |
| `reference_indices.json` | indices of the selected reference images |

The densities are stored, so you can re-score a run without re-encoding any images:

```bash
python scripts/evaluate.py --csv results/<run_folder>/scores.csv --lam 5
```

### Hyperparameters

Defaults follow the paper (Section 4):

| | Waterbirds | CelebA | COVID-19 | FMoW |
|---|---|---|---|---|
| Reference split | train | val | train | train |
| Samples per group `n` (`--num_per_group`) | 56 | 128 | 40 | 50 |
| Neighbours `k` (`--k`) | 10 | 10 | 10 | 30 |
| `λ` for DAT (`--lam`) | 10 | 1 | 10 | 10 |
| `λ` for DAT\* (`--lam`) | 1 (CLIP), 10 (ALIGN / AltCLIP) | 1 | 10 | 10 |

The reference-set selection method can be switched with `--selection {herding,kcenter}`.

---

## Reproducing the paper

To run every DAT / DAT\* experiment in Tables 1–4:

```bash
WATERBIRDS=/path/to/waterbirds CELEBA=/path/to/celeba \
COVID=/path/to/covid-chestxray-dataset FMOW=/path/to/fmow \
bash scripts/reproduce_paper.sh
```

### Results (worst-group accuracy / average accuracy, %)

| Dataset | Backbone | DAT | DAT\* |
|---|---|---|---|
| Waterbirds | CLIP ViT-B/32 | 75.08 / 80.36 | 64.02 / 82.33 |
| Waterbirds | CLIP ViT-L/14 | 83.33 / 89.57 | 79.75 / 87.87 |
| Waterbirds | CLIP ResNet-50 | 75.08 / 83.83 | 63.71 / 82.65 |
| Waterbirds | ALIGN | 73.36 / 82.90 | 63.72 / 76.16 |
| Waterbirds | AltCLIP | 81.31 / 91.54 | 56.23 / 89.76 |
| CelebA | CLIP ViT-B/32 | 78.53 / 87.09 | 78.53 / 87.11 |
| CelebA | CLIP ViT-L/14 | 84.94 / 86.54 | 84.93 / 86.54 |
| CelebA | CLIP ResNet-50 | 80.79 / 87.09 | 78.53 / 88.29 |
| CelebA | ALIGN | 82.76 / 84.82 | 82.69 / 84.80 |
| CelebA | AltCLIP | 83.89 / 86.64 | 83.89 / 86.68 |
| COVID-19 | BiomedCLIP | 65.22 / 75.69 | 72.41 / 74.30 |
| FMoW | CLIP ViT-L/14 | 27.75 / 31.19 | 18.63 / 29.56 |

Small deviations can occur across GPUs and `torch` / `open_clip` / `transformers` versions.

### Notes on the experimental setup

* DAT\* infers attributes with a softmax over the cosine similarities to the attribute prompts. On
  Waterbirds, candidates for each group are ranked by the attribute probability (threshold 0.65, up to
  `4n` candidates) before herding. On the other datasets the arg-max attribute is used.
* CelebA reference sets are taken from the validation split, and SLOF is computed on the raw (not
  L2-normalised) test embeddings. CLIP runs use batch size 512 with `drop_last=True`.
* COVID-19 uses the per-group split offsets of the original experiments and batch size 2 with
  `drop_last=True`.
* FMoW region prompts are, by region index, `Over Europe`, `Over Asia`, `Over America`, `Over Africa`,
  `Over Oceania`. The `Other` region is excluded from evaluation, as in WILDS.

---

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{hasanebrahimi2026dat,
  title         = {Density-Aware Translation of Spurious Correlations in Zero-Shot VLMs},
  author        = {Hasanebrahimi, Afsaneh and Huang, Hanxun and Leckie, Christopher and Erfani, Sarah},
  booktitle     = {International Conference on Machine Learning (ICML)},
  year          = {2026},
  eprint        = {2606.01710},
  archivePrefix = {arXiv}
}
```

## Acknowledgements

The experimental protocol and baseline numbers follow
[ROBOSHOT](https://arxiv.org/abs/2309.04344) (Adila et al., 2024) and TIE (Lu et al., 2025).
This research was supported by The University of Melbourne's Research Computing Services and the
Petascale Campus Initiative.
