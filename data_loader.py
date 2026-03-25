"""
data_loader.py — ScanSure AI v3
Handles BraTS 2020 data loading, augmentation, and splitting.

BraTS folder structure expected:
    MICCAI_BraTS2020_TrainingData/
    └── BraTS20_Training_001/
        ├── BraTS20_Training_001_flair.nii
        ├── BraTS20_Training_001_seg.nii
        └── ...
"""

import os
import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
from pathlib import Path
from PIL import Image
import nibabel as nib
import torchvision.transforms as T
import torchvision.transforms.functional as TF
import random


# ──────────────────────────────────────────────────────────────
# NIfTI helpers
# ──────────────────────────────────────────────────────────────

def load_nifti(path):
    return nib.load(path).get_fdata().astype(np.float32)

def normalize(volume):
    p1, p99 = np.percentile(volume, 1), np.percentile(volume, 99)
    volume = np.clip(volume, p1, p99)
    return (volume - p1) / (p99 - p1 + 1e-8)

def binarize_mask(mask):
    return (mask > 0).astype(np.float32)

def find_files(patient_dir):
    d = Path(patient_dir)
    flair = (list(d.glob("*_flair.nii.gz")) or list(d.glob("*_flair.nii")) or
             list(d.glob("*-t2f.nii.gz"))   or list(d.glob("*-t2f.nii")))
    seg   = (list(d.glob("*_seg.nii.gz"))   or list(d.glob("*_seg.nii")) or
             list(d.glob("*-seg.nii.gz"))   or list(d.glob("*-seg.nii")))
    return (str(flair[0]) if flair else None,
            str(seg[0])   if seg   else None)


# ──────────────────────────────────────────────────────────────
# Augmentation (applied identically to image + mask)
# ──────────────────────────────────────────────────────────────

class JointAugment:
    """Random augmentation applied consistently to image and mask."""

    def __call__(self, image_pil, mask_pil):
        # Random horizontal flip
        if random.random() > 0.5:
            image_pil = TF.hflip(image_pil)
            mask_pil  = TF.hflip(mask_pil)

        # Random vertical flip
        if random.random() > 0.5:
            image_pil = TF.vflip(image_pil)
            mask_pil  = TF.vflip(mask_pil)

        # Random rotation ±15°
        if random.random() > 0.5:
            angle = random.uniform(-15, 15)
            image_pil = TF.rotate(image_pil, angle)
            mask_pil  = TF.rotate(mask_pil,  angle)

        # Random brightness/contrast (image only)
        if random.random() > 0.5:
            image_pil = TF.adjust_brightness(image_pil, random.uniform(0.8, 1.2))
        if random.random() > 0.5:
            image_pil = TF.adjust_contrast(image_pil, random.uniform(0.8, 1.2))

        return image_pil, mask_pil


# ──────────────────────────────────────────────────────────────
# Dataset
# ──────────────────────────────────────────────────────────────

class BraTSDataset(Dataset):
    """
    Returns (image_tensor [1,H,W], mask_tensor [1,H,W], label int)
    label: 1 = has tumor, 0 = no tumor
    """

    def __init__(self, slices, img_size=256, augment=False):
        self.slices   = slices      # list of (flair_path, seg_path, slice_idx)
        self.img_size = img_size
        self.augment  = augment
        self.aug      = JointAugment()

    def __len__(self):
        return len(self.slices)

    def __getitem__(self, idx):
        flair_path, seg_path, slice_idx = self.slices[idx]

        flair_vol = normalize(load_nifti(flair_path))
        seg_vol   = binarize_mask(load_nifti(seg_path))

        img_2d  = flair_vol[:, :, slice_idx]
        mask_2d = seg_vol[:, :, slice_idx]

        # Convert to PIL for transforms (L = 8-bit grayscale for augmentation compatibility)
        img_uint8 = (np.clip(img_2d, 0, 1) * 255).astype(np.uint8)
        img_pil   = Image.fromarray(img_uint8, mode="L").resize((self.img_size, self.img_size), Image.BILINEAR)
        mask_pil  = Image.fromarray((mask_2d * 255).astype(np.uint8), mode="L").resize((self.img_size, self.img_size), Image.NEAREST)

        if self.augment:
            img_pil, mask_pil = self.aug(img_pil, mask_pil)

        img_arr  = np.array(img_pil,  dtype=np.float32) / 255.0
        mask_arr = np.array(mask_pil, dtype=np.float32) / 255.0
        mask_arr = (mask_arr > 0.5).astype(np.float32)

        label = 1 if mask_arr.sum() > 0 else 0

        return (torch.from_numpy(img_arr).unsqueeze(0),
                torch.from_numpy(mask_arr).unsqueeze(0),
                torch.tensor(label, dtype=torch.long))


# ──────────────────────────────────────────────────────────────
# Slice scanner
# ──────────────────────────────────────────────────────────────

def scan_slices(root_dir, max_patients=None, min_lesion_ratio=0.001,
                include_no_tumor_ratio=0.3):
    """
    Scans BraTS folder and returns list of (flair_path, seg_path, slice_idx).
    Balances tumor vs no-tumor slices.
    """
    root         = Path(root_dir)
    patient_dirs = sorted([d for d in root.iterdir() if d.is_dir()])
    if max_patients:
        patient_dirs = patient_dirs[:max_patients]

    tumor_slices    = []
    no_tumor_slices = []

    print(f"[DataLoader] Scanning {len(patient_dirs)} patients...")
    for pd in patient_dirs:
        flair_path, seg_path = find_files(pd)
        if not flair_path:
            continue

        seg_vol = binarize_mask(load_nifti(seg_path))
        n_slices = seg_vol.shape[2]

        for i in range(n_slices):
            ratio = seg_vol[:, :, i].mean()
            if ratio >= min_lesion_ratio:
                tumor_slices.append((flair_path, seg_path, i))
            else:
                no_tumor_slices.append((flair_path, seg_path, i))

    # Balance: keep a fraction of no-tumor slices
    n_no_tumor = int(len(tumor_slices) * include_no_tumor_ratio)
    random.shuffle(no_tumor_slices)
    no_tumor_slices = no_tumor_slices[:n_no_tumor]

    all_slices = tumor_slices + no_tumor_slices
    random.shuffle(all_slices)

    print(f"[DataLoader] Tumor slices: {len(tumor_slices)}, "
          f"No-tumor slices: {len(no_tumor_slices)}, "
          f"Total: {len(all_slices)}")
    return all_slices


# ──────────────────────────────────────────────────────────────
# Split + DataLoaders
# ──────────────────────────────────────────────────────────────

def get_dataloaders(root_dir, img_size=256, batch_size=8,
                    val_split=0.15, test_split=0.15,
                    max_patients=None, num_workers=2):

    slices = scan_slices(root_dir, max_patients=max_patients)

    n       = len(slices)
    n_test  = int(n * test_split)
    n_val   = int(n * val_split)
    n_train = n - n_val - n_test

    train_slices = slices[:n_train]
    val_slices   = slices[n_train:n_train + n_val]
    test_slices  = slices[n_train + n_val:]

    train_ds = BraTSDataset(train_slices, img_size, augment=True)
    val_ds   = BraTSDataset(val_slices,   img_size, augment=False)
    test_ds  = BraTSDataset(test_slices,  img_size, augment=False)

    # Weighted sampler to handle class imbalance in training
    labels = [1 if s[1] else 0 for s in train_slices]  # approximate
    class_counts = [labels.count(0), labels.count(1)]
    weights = [1.0 / class_counts[l] for l in labels]
    sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

    pin = torch.cuda.is_available()
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler,
                              num_workers=num_workers, pin_memory=pin)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=pin)
    test_loader  = DataLoader(test_ds,  batch_size=batch_size, shuffle=False,
                              num_workers=num_workers, pin_memory=pin)

    print(f"[DataLoader] Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")
    return train_loader, val_loader, test_loader
