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

`requirements.txt` pins the versions used for the paper (torch 2.6.0, open_clip 2.32.0,
transformers 4.52.3). Use these to reproduce the reported numbers: with other `open_clip` / `torch`
versions the CLIP embeddings change slightly, which can shift Waterbirds results by several points.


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


```bash
python scripts/evaluate.py --csv results/<run_folder>/scores.csv --lam 5
```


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

The experimental design follow [ROBOSHOT](https://arxiv.org/abs/2309.04344) (Adila et al., 2024) and [TIE](https://arxiv.org/pdf/2304.03916) (Lu et al., 2025).
This research was supported by The University of Melbourne's Research Computing Services and the
Petascale Campus Initiative.
