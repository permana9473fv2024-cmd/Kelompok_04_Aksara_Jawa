"""Dataset PyTorch + augmentasi geometris terukur (HANYA pada data train, SETELAH split)."""
import random

import albumentations as A
import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

from config import CLASSES, PROC_DIR

_K3 = np.ones((3, 3), np.uint8)


def build_train_aug():
    """Parameter augmentasi dicatat di sini agar bisa dilaporkan (terukur).
    TIDAK ada flip: aksara bersifat asimetris, flip mengubah identitas huruf."""
    return A.Compose([
        A.Affine(rotate=(-10, 10), scale=(0.85, 1.15),
                 translate_percent=(-0.08, 0.08), shear=(-8, 8), p=0.9),
        A.Perspective(scale=(0.02, 0.06), p=0.3),
    ])


class AksaraDataset(Dataset):
    def __init__(self, split, augment=False, root=PROC_DIR):
        self.augment = augment
        self.aug = build_train_aug() if augment else None
        self.items = []
        for idx, c in enumerate(CLASSES):
            for p in sorted((root / split / c).glob("*.png")):
                self.items.append((p, idx))
        if not self.items:
            raise RuntimeError(f"Tidak ada data di {root / split}. Jalankan src/build_dataset.py dulu.")

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        path, y = self.items[i]
        img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if self.augment:
            img = self.aug(image=img)["image"]
            r = random.random()                       # variasi ketebalan goresan
            if r < 0.2:
                img = cv2.dilate(img, _K3)
            elif r < 0.4:
                img = cv2.erode(img, _K3)
        x = torch.from_numpy(img).float().div(255.0).sub(0.5).div(0.5).unsqueeze(0)
        return x, y

    def sources(self):
        """'own' / 'jawa' / 'hanacaraka' per item (dari prefix nama file) untuk analisis domain shift."""
        m = {"own": "own", "jaw": "jawa", "han": "hanacaraka", "pub": "hanacaraka"}
        return [m.get(p.name[:3], "hanacaraka") for p, _ in self.items]
