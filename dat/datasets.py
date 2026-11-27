"""Datasets with (class y, spurious attribute a) annotations.

Every dataset returns ``(image_tensor, y, a)`` and exposes ``y_array`` / ``a_array``.

Expected layouts (``root`` is what you pass as ``--data_root``):

Waterbirds   root/metadata.csv, root/<img_filename>         (y: landbird=0 / waterbird=1, a: land=0 / water=1)
CelebA       root/list_attr_celeba.txt, root/list_eval_partition.txt, root/img_align_celeba/*.jpg
             (y: Blond_Hair, a: Male)
ISIC         root/trap-sets/isic_annotated_{train,test}{seed}.csv, root/ISIC2018_Task1-2_Training_Input/
             (y: benign=0 / malignant=1, a: colour patch)
COVID        root/metadata.csv, root/images/       (ieee8023/covid-chestxray-dataset)
             (y: COVID-19 pneumonia, a: male=1 / female=0)
"""

import os
import os.path as osp

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import Dataset

SPLITS = {"train": 0, "val": 1, "test": 2}


class _Base(Dataset):
    def __init__(self, files, y, a, preprocess):
        self.files = list(files)
        self.y_array = np.asarray(y).astype(int)
        self.a_array = np.asarray(a).astype(int)
        self.preprocess = preprocess

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        img = Image.open(self.files[idx]).convert("RGB")
        return self.preprocess(img), torch.tensor(self.y_array[idx]), torch.tensor(self.a_array[idx])


class Waterbirds(_Base):
    def __init__(self, root, split, preprocess):
        meta = pd.read_csv(osp.join(root, "metadata.csv"))
        meta = meta[meta["split"] == SPLITS[split]]
        files = [osp.join(root, f) for f in meta["img_filename"]]
        super().__init__(files, meta["y"].values, meta["place"].values, preprocess)


class CelebA(_Base):
    def __init__(self, root, split, preprocess, target="Blond_Hair", attribute="Male"):
        attr = pd.read_csv(osp.join(root, "list_attr_celeba.txt"), sep=r"\s+", skiprows=1)
        attr.index.name = "image_id"
        attr = attr.reset_index()
        attr.iloc[:, 1:] = (attr.iloc[:, 1:] + 1) // 2           # {-1, 1} -> {0, 1}
        part = pd.read_csv(osp.join(root, "list_eval_partition.txt"), sep=r"\s+",
                           header=None, names=["image_id", "split"])
        meta = pd.merge(attr, part, on="image_id")
        meta = meta[meta["split"] == SPLITS[split]].reset_index(drop=True)
        files = [osp.join(root, "img_align_celeba", f) for f in meta["image_id"]]
        super().__init__(files, meta[target].values, meta[attribute].values, preprocess)


class ISIC(_Base):
    """ISIC 2018 with the 'trap-sets' colour-patch annotations.

    The annotated test file is split 20/80 into val/test with ``random_state=0``.
    """

    def __init__(self, root, split, preprocess, seed=1):
        split_dir = osp.join(root, "trap-sets")
        img_dir = osp.join(root, "ISIC2018_Task1-2_Training_Input")
        if split == "train":
            meta = pd.read_csv(osp.join(split_dir, f"isic_annotated_train{seed}.csv"))
        else:
            from sklearn.model_selection import train_test_split

            tv = pd.read_csv(osp.join(split_dir, f"isic_annotated_test{seed}.csv"))
            idx_val, idx_test = train_test_split(np.arange(len(tv)), test_size=0.8, random_state=0)
            meta = tv.iloc[idx_val if split == "val" else idx_test]
        files = [osp.join(img_dir, f) for f in meta["image"]]
        super().__init__(files, meta["label"].values, meta["patches"].values, preprocess)


class COVID(_Base):
    """COVID-19 chest X-rays (pneumonia vs. not), spurious attribute = sex.

    The split construction (per-group offsets) follows the original experiments.
    """

    VIEWS = ["AP", "AP Erect", "PA", "AP Supine"]

    def __init__(self, root, split, preprocess):
        meta = pd.read_csv(osp.join(root, "metadata.csv"))
        d = meta[meta["view"].isin(self.VIEWS)]
        covid = d["finding"] == "Pneumonia/Viral/COVID-19"
        groups = [d[covid & (d["sex"] == "M")], d[covid & (d["sex"] == "F")],
                  d[~covid & (d["sex"] == "M")], d[~covid & (d["sex"] == "F")]]
        if split == "train":
            starts, counts = [76] * 4, None
        elif split == "val":
            starts, counts = [183, 92, 107, 76], [46, 24, 27, 19]
        else:
            starts, counts = [183 + 46, 92 + 24, 107 + 27, 76 + 19], None
        if counts is None:
            counts = [len(g) - s for g, s in zip(groups, starts)]
        files, y, a = [], [], []
        for g, s, c in zip(groups, starts, counts):
            rows = g.iloc[s:s + c]
            files += [osp.join(root, "images", f) for f in rows["filename"]]
            y += [int("COVID-19" in f) for f in rows["finding"]]
            a += [int(sx == "M") for sx in rows["sex"]]
        super().__init__(files, y, a, preprocess)


DATASETS = {"waterbirds": Waterbirds, "celeba": CelebA, "isic": ISIC, "covid": COVID}
