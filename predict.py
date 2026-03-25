"""
predict.py — ScanSure AI v3
Runs classification + segmentation on a single MRI image.
Generates a rule-based medical-style summary.

Usage:
    python predict.py --image path/to/mri.png
"""

import os
import argparse
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
import torchvision.transforms as T

from model import TumorClassifier, SegmentationUNet
from unet_model import LightUNet


# ──────────────────────────────────────────────────────────────
# Checkpoint paths
# ──────────────────────────────────────────────────────────────

CLF_CKPT      = os.path.join("checkpoints", "classifier_best.pth")
SEG_CKPT      = os.path.join("checkpoints", "segmentation_best.pth")
SEG_CKPT_OLD  = os.path.join("checkpoints", "best_model.pth")   # LightUNet from v2


# ──────────────────────────────────────────────────────────────
# Load models
# ──────────────────────────────────────────────────────────────

def load_models(device):
    clf_trained, seg_trained = False, False

    # ── Classifier ────────────────────────────────────────────
    clf = TumorClassifier(num_classes=2, pretrained=False).to(device)
    if os.path.exists(CLF_CKPT):
        clf.load_state_dict(torch.load(CLF_CKPT, map_location=device)["model_state_dict"])
        clf_trained = True
        print(f"[Predict] Loaded classifier from {CLF_CKPT}")
    else:
        print("[Predict] No classifier checkpoint - using random weights")

    # ── Segmentation: prefer new checkpoint, fall back to v2 LightUNet ───
    if os.path.exists(SEG_CKPT):
        seg = SegmentationUNet(in_channels=1, base=32).to(device)
        seg.load_state_dict(torch.load(SEG_CKPT, map_location=device)["model_state_dict"])
        seg_trained = True
        print(f"[Predict] Loaded segmentation model from {SEG_CKPT}")
    elif os.path.exists(SEG_CKPT_OLD):
        seg = LightUNet(in_channels=1, dropout_p=0.2).to(device)
        ckpt = torch.load(SEG_CKPT_OLD, map_location=device)
        seg.load_state_dict(ckpt["model_state_dict"])
        seg_trained = True
        print(f"[Predict] Loaded v2 LightUNet from {SEG_CKPT_OLD} "
              f"(Epoch {ckpt.get('epoch')}, Dice {ckpt.get('val_dice', 0):.4f})")
    else:
        seg = SegmentationUNet(in_channels=1, base=32).to(device)
        print("[Predict] No segmentation checkpoint - using random weights")

    clf.eval()
    seg.eval()
    return clf, seg, clf_trained, seg_trained


# ──────────────────────────────────────────────────────────────
# Preprocessing
# ──────────────────────────────────────────────────────────────

def preprocess(pil_image, img_size=256):
    transform = T.Compose([
        T.Grayscale(),
        T.Resize((img_size, img_size)),
        T.ToTensor(),
    ])
    return transform(pil_image).unsqueeze(0)  # [1, 1, H, W]


# ──────────────────────────────────────────────────────────────
# Tumor location estimation (rule-based)
# ──────────────────────────────────────────────────────────────

def estimate_location(mask_np, threshold=0.5):
    """
    Estimates tumor location from segmentation mask.
    Returns (hemisphere, vertical_position, size_label)
    """
    binary = (mask_np > threshold).astype(np.float32)
    if binary.sum() == 0:
        return None, None, None

    h, w = binary.shape
    ys, xs = np.where(binary > 0)

    cx = xs.mean() / w  # 0=left, 1=right
    cy = ys.mean() / h  # 0=top, 1=bottom

    hemisphere = "left hemisphere"  if cx < 0.5 else "right hemisphere"
    vertical   = "superior (upper)" if cy < 0.4 else ("inferior (lower)" if cy > 0.6 else "central")
    coverage   = binary.mean() * 100

    if coverage < 2:
        size = "small"
    elif coverage < 10:
        size = "moderate"
    elif coverage < 25:
        size = "large"
    else:
        size = "extensive"

    return hemisphere, vertical, size, coverage


# ──────────────────────────────────────────────────────────────
# Rule-based medical summary
# ──────────────────────────────────────────────────────────────

def generate_summary(label, confidence, mask_np, is_trained, threshold=0.5):
    """
    Generates a plain-English medical-style summary.
    """
    if not is_trained:
        return ("⚠ Model has not been trained on BraTS data. "
                "The following output is based on random weights and is not clinically meaningful.")

    conf_pct = confidence * 100

    if label == 0:
        if conf_pct > 85:
            return (f"The MRI scan appears normal with no significant tumor regions detected. "
                    f"The model reports high confidence ({conf_pct:.1f}%) in this assessment. "
                    f"Routine follow-up is recommended.")
        else:
            return (f"No tumor regions were detected, however model confidence is moderate "
                    f"({conf_pct:.1f}%). Clinical review is advised to confirm this finding.")

    # Tumor detected
    result = estimate_location(mask_np, threshold)
    if result[0] is None:
        return (f"The classifier indicates a tumor is likely present (confidence: {conf_pct:.1f}%), "
                f"however the segmentation model could not isolate a specific region. "
                f"Further imaging is strongly recommended.")

    hemisphere, vertical, size, coverage = result

    summary = (
        f"The MRI scan shows a suspected {size} tumor region in the {vertical} {hemisphere} "
        f"with approximately {coverage:.1f}% lesion coverage. "
        f"The model reports {conf_pct:.1f}% confidence in this classification. "
    )

    if coverage > 20:
        summary += ("The extent of the abnormality is significant. "
                    "Urgent clinical review and further imaging (contrast MRI, biopsy) is strongly recommended.")
    elif coverage > 5:
        summary += ("Further imaging and clinical correlation is advised to characterize the lesion.")
    else:
        summary += ("The region is small. Clinical follow-up and repeat imaging is recommended.")

    summary += ("\n\n⚠ This is an AI-assisted screening tool. "
                "Results must be reviewed by a qualified radiologist or clinician.")

    return summary


# ──────────────────────────────────────────────────────────────
# Main inference function
# ──────────────────────────────────────────────────────────────

@torch.no_grad()
def predict(pil_image, clf, seg, device, threshold=0.5, img_size=256):
    """
    Returns:
        label       : 0 or 1
        confidence  : float (0-1)
        probs       : [no_tumor_prob, tumor_prob]
        mask_np     : np.ndarray [H, W] segmentation probability map
        overlay_pil : PIL image with red tumor overlay
    """
    tensor = preprocess(pil_image, img_size).to(device)

    # Classification
    logits = clf(tensor)
    probs  = torch.softmax(logits, dim=1)[0].cpu().numpy()
    label  = int(probs.argmax())
    confidence = float(probs[label])

    # Segmentation
    mask_tensor = seg(tensor)
    mask_np     = mask_tensor[0, 0].cpu().numpy()

    # Overlay
    orig_resized = pil_image.convert("RGB").resize((img_size, img_size))
    overlay_pil  = make_overlay(orig_resized, mask_np, threshold)

    return label, confidence, probs, mask_np, overlay_pil


def make_overlay(orig_pil, mask_np, threshold=0.5, alpha=0.45):
    """Overlays red tumor mask on original image."""
    orig_arr = np.array(orig_pil).astype(np.float32)
    binary   = (mask_np > threshold).astype(np.float32)

    overlay = orig_arr.copy()
    overlay[:, :, 0] = np.clip(orig_arr[:, :, 0] + binary * 180 * alpha, 0, 255)
    overlay[:, :, 1] = np.clip(orig_arr[:, :, 1] * (1 - binary * alpha), 0, 255)
    overlay[:, :, 2] = np.clip(orig_arr[:, :, 2] * (1 - binary * alpha), 0, 255)

    return Image.fromarray(overlay.astype(np.uint8))


# ──────────────────────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--image",     type=str, required=True)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    clf, seg, clf_trained, seg_trained = load_models(device)

    pil_image = Image.open(args.image).convert("RGB")
    label, confidence, probs, mask_np, overlay = predict(
        pil_image, clf, seg, device, threshold=args.threshold
    )

    print(f"\nPrediction : {'TUMOR' if label == 1 else 'NO TUMOR'}")
    print(f"Confidence : {confidence*100:.1f}%")
    print(f"No Tumor   : {probs[0]*100:.1f}%  |  Tumor: {probs[1]*100:.1f}%")
    print(f"\nSummary:\n{generate_summary(label, confidence, mask_np, clf_trained)}")

    overlay.save("prediction_overlay.png")
    print("\nOverlay saved → prediction_overlay.png")
