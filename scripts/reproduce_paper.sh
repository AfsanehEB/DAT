#!/usr/bin/env bash
# Reproduce the DAT / DAT* rows of Tables 1-4.
# Set the dataset roots below. Every command writes to a new, timestamped folder
# under ./results and never overwrites existing files.
set -e
cd "$(dirname "$0")/.."

WATERBIRDS=${WATERBIRDS:-data/waterbirds}
CELEBA=${CELEBA:-data/celeba}
COVID=${COVID:-data/covid-chestxray-dataset}
FMOW=${FMOW:-data/fmow}            # folder containing fmow_v1.1/

# Table 1 (Waterbirds) and Table 2 (CelebA): CLIP ViT-B/32, ViT-L/14, ResNet-50
for model in ViT-B-32 ViT-L-14 RN50; do
  for attr in metadata zeroshot; do
    python scripts/compute_scores.py --dataset waterbirds --model $model --data_root "$WATERBIRDS" --attr $attr
    python scripts/compute_scores.py --dataset celeba     --model $model --data_root "$CELEBA"     --attr $attr
  done
done

# Table 3a (COVID-19, BiomedCLIP)
for attr in metadata zeroshot; do
  python scripts/compute_scores.py --dataset covid --model BiomedCLIP --data_root "$COVID" --attr $attr
done

# Table 3b (FMoW, CLIP ViT-L/14) - needs `pip install wilds`
for attr in metadata zeroshot; do
  python scripts/run_fmow.py --data_root "$FMOW" --model ViT-L-14 --attr $attr
done

# Table 4 (ALIGN / AltCLIP on Waterbirds and CelebA)
for model in ALIGN AltCLIP; do
  for attr in metadata zeroshot; do
    python scripts/compute_scores.py --dataset waterbirds --model $model --data_root "$WATERBIRDS" --attr $attr
    python scripts/compute_scores.py --dataset celeba     --model $model --data_root "$CELEBA"     --attr $attr
  done
done
