"""
train_v2.py — ScanSure AI v3
Trains both:
  1. TumorClassifier  (EfficientNet-B0)
  2. SegmentationUNet (U-Net)

Usage:
    python train_v2.py --data_dir MICCAI_BraTS2020_TrainingData --epochs 20

Saves:
    checkpoints/classifier_best.pth
    checkpoints/segmentation_best.pth
"""

import os
import sys
import argparse
import torch
import torch.nn as nn
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import matplotlib.pyplot as plt

from data_loader import get_dataloaders
from model import TumorClassifier, SegmentationUNet, BCEDiceLoss


# ──────────────────────────────────────────────────────────────
# Metrics
# ──────────────────────────────────────────────────────────────

def dice_score(pred, target, threshold=0.5):
    pred_bin = (pred > threshold).float()
    inter    = (pred_bin * target).sum()
    return (2 * inter / (pred_bin.sum() + target.sum() + 1e-8)).item()


# ──────────────────────────────────────────────────────────────
# Train / Validate — Classifier
# ──────────────────────────────────────────────────────────────

def train_classifier_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, correct, total = 0, 0, 0
    for imgs, _, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        optimizer.zero_grad()
        out  = model(imgs)
        loss = criterion(out, labels)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        correct    += (out.argmax(1) == labels).sum().item()
        total      += labels.size(0)
    return total_loss / len(loader), correct / total


@torch.no_grad()
def eval_classifier(model, loader, criterion, device):
    model.eval()
    total_loss, correct, total = 0, 0, 0
    all_preds, all_labels = [], []
    for imgs, _, labels in loader:
        imgs, labels = imgs.to(device), labels.to(device)
        out  = model(imgs)
        loss = criterion(out, labels)
        total_loss += loss.item()
        preds = out.argmax(1)
        correct += (preds == labels).sum().item()
        total   += labels.size(0)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    return total_loss / len(loader), correct / total, all_preds, all_labels


# ──────────────────────────────────────────────────────────────
# Train / Validate — Segmentation
# ──────────────────────────────────────────────────────────────

def train_seg_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss, total_dice = 0, 0
    for imgs, masks, _ in loader:
        imgs, masks = imgs.to(device), masks.to(device)
        optimizer.zero_grad()
        preds = model(imgs)
        loss  = criterion(preds, masks)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        total_dice += dice_score(preds.detach(), masks)
    return total_loss / len(loader), total_dice / len(loader)


@torch.no_grad()
def eval_seg(model, loader, criterion, device):
    model.eval()
    total_loss, total_dice = 0, 0
    for imgs, masks, _ in loader:
        imgs, masks = imgs.to(device), masks.to(device)
        preds = model(imgs)
        total_loss += criterion(preds, masks).item()
        total_dice += dice_score(preds, masks)
    return total_loss / len(loader), total_dice / len(loader)


# ──────────────────────────────────────────────────────────────
# Plot helpers
# ──────────────────────────────────────────────────────────────

def save_history_plot(history, save_dir):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    axes[0].plot(history["clf_train_loss"], label="Train Loss")
    axes[0].plot(history["clf_val_loss"],   label="Val Loss")
    axes[0].set_title("Classifier Loss")
    axes[0].legend()

    axes[1].plot(history["seg_train_dice"], label="Train Dice")
    axes[1].plot(history["seg_val_dice"],   label="Val Dice")
    axes[1].set_title("Segmentation Dice")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_curves.png"))
    plt.close()
    print(f"[Train] Saved training curves → {save_dir}/training_curves.png")


# ──────────────────────────────────────────────────────────────
# Main
# ──────────────────────────────────────────────────────────────

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data_dir",     type=str,   required=True)
    p.add_argument("--epochs",       type=int,   default=20)
    p.add_argument("--batch_size",   type=int,   default=8)
    p.add_argument("--lr",           type=float, default=1e-3)
    p.add_argument("--img_size",     type=int,   default=256)
    p.add_argument("--max_patients", type=int,   default=None)
    p.add_argument("--save_dir",     type=str,   default="checkpoints")
    p.add_argument("--patience",     type=int,   default=5,
                   help="Early stopping patience")
    return p.parse_args()


def main():
    args   = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[Train] Device: {device}")

    os.makedirs(args.save_dir, exist_ok=True)

    # Data
    train_loader, val_loader, test_loader = get_dataloaders(
        args.data_dir,
        img_size=args.img_size,
        batch_size=args.batch_size,
        max_patients=args.max_patients,
    )

    # ── Classifier ────────────────────────────────────────────
    print("\n[Train] ── Training Classifier (EfficientNet-B0) ──")
    clf       = TumorClassifier(num_classes=2, pretrained=True).to(device)
    clf_opt   = torch.optim.AdamW(clf.parameters(), lr=args.lr, weight_decay=1e-4)
    clf_sched = torch.optim.lr_scheduler.ReduceLROnPlateau(clf_opt, patience=3, factor=0.5)
    clf_crit  = nn.CrossEntropyLoss()

    best_clf_loss = float("inf")
    clf_patience  = 0
    clf_ckpt      = os.path.join(args.save_dir, "classifier_best.pth")

    # ── Segmentation ──────────────────────────────────────────
    print("[Train] ── Training Segmentation (U-Net) ──")
    seg       = SegmentationUNet(in_channels=1, base=32).to(device)
    seg_opt   = torch.optim.AdamW(seg.parameters(), lr=args.lr, weight_decay=1e-4)
    seg_sched = torch.optim.lr_scheduler.ReduceLROnPlateau(seg_opt, patience=3, factor=0.5)
    seg_crit  = BCEDiceLoss()

    best_seg_dice = 0.0
    seg_patience  = 0
    seg_ckpt      = os.path.join(args.save_dir, "segmentation_best.pth")

    history = {k: [] for k in ["clf_train_loss", "clf_val_loss", "clf_train_acc", "clf_val_acc",
                                "seg_train_loss", "seg_val_loss", "seg_train_dice", "seg_val_dice"]}

    for epoch in range(1, args.epochs + 1):
        print(f"\n═══ Epoch {epoch}/{args.epochs} ═══")

        # Classifier
        clf_tl, clf_ta = train_classifier_epoch(clf, train_loader, clf_opt, clf_crit, device)
        clf_vl, clf_va, _, _ = eval_classifier(clf, val_loader, clf_crit, device)
        clf_sched.step(clf_vl)

        print(f"  [CLF]  Train Loss: {clf_tl:.4f}  Acc: {clf_ta:.4f} | "
              f"Val Loss: {clf_vl:.4f}  Acc: {clf_va:.4f}")

        if clf_vl < best_clf_loss:
            best_clf_loss = clf_vl
            clf_patience  = 0
            torch.save({"epoch": epoch, "model_state_dict": clf.state_dict(),
                        "val_loss": clf_vl, "val_acc": clf_va}, clf_ckpt)
            print(f"  [CLF]  ✅ Saved best classifier (val_loss={clf_vl:.4f})")
        else:
            clf_patience += 1

        # Segmentation
        seg_tl, seg_td = train_seg_epoch(seg, train_loader, seg_opt, seg_crit, device)
        seg_vl, seg_vd = eval_seg(seg, val_loader, seg_crit, device)
        seg_sched.step(seg_vl)

        print(f"  [SEG]  Train Loss: {seg_tl:.4f}  Dice: {seg_td:.4f} | "
              f"Val Loss: {seg_vl:.4f}  Dice: {seg_vd:.4f}")

        if seg_vd > best_seg_dice:
            best_seg_dice = seg_vd
            seg_patience  = 0
            torch.save({"epoch": epoch, "model_state_dict": seg.state_dict(),
                        "val_loss": seg_vl, "val_dice": seg_vd}, seg_ckpt)
            print(f"  [SEG]  ✅ Saved best segmentation (val_dice={seg_vd:.4f})")
        else:
            seg_patience += 1

        # Record history
        for k, v in zip(history.keys(),
                        [clf_tl, clf_vl, clf_ta, clf_va,
                         seg_tl, seg_vl, seg_td, seg_vd]):
            history[k].append(v)

        # Early stopping (both models must stall)
        if clf_patience >= args.patience and seg_patience >= args.patience:
            print(f"\n[Train] Early stopping at epoch {epoch}")
            break

    # ── Final evaluation on test set ──────────────────────────
    print("\n[Train] ── Test Set Evaluation ──")

    clf.load_state_dict(torch.load(clf_ckpt, map_location=device)["model_state_dict"])
    _, test_acc, preds, labels = eval_classifier(clf, test_loader, clf_crit, device)
    print(f"  Test Accuracy: {test_acc:.4f}")
    print(classification_report(labels, preds, target_names=["No Tumor", "Tumor"]))
    print("  Confusion Matrix:")
    print(confusion_matrix(labels, preds))

    seg.load_state_dict(torch.load(seg_ckpt, map_location=device)["model_state_dict"])
    _, test_dice = eval_seg(seg, test_loader, seg_crit, device)
    print(f"  Test Dice Score: {test_dice:.4f}")

    save_history_plot(history, args.save_dir)
    torch.save(history, os.path.join(args.save_dir, "training_history_v3.pt"))
    print("\n[Train] Done.")


if __name__ == "__main__":
    main()
