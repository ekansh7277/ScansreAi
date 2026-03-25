"""
model.py — ScanSure AI v3
Two models:
  1. TumorClassifier  — EfficientNet-B0 (transfer learning) for Tumor / No Tumor
  2. SegmentationUNet — U-Net style for pixel-level tumor segmentation

Why these models?
  - EfficientNet-B0: Best accuracy/speed tradeoff for classification.
    Pretrained on ImageNet, fine-tuned for MRI. Proven in medical imaging.
  - U-Net: Gold standard for medical image segmentation. Skip connections
    preserve spatial detail lost during downsampling.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


# ──────────────────────────────────────────────────────────────
# 1. Tumor Classifier — EfficientNet-B0
# ──────────────────────────────────────────────────────────────

class TumorClassifier(nn.Module):
    """
    EfficientNet-B0 pretrained on ImageNet, adapted for grayscale MRI.
    Output: 2-class logits [no_tumor, tumor]
    """

    def __init__(self, num_classes=2, dropout=0.3, pretrained=True):
        super().__init__()

        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        backbone = models.efficientnet_b0(weights=weights)

        # Adapt first conv to accept 1-channel (grayscale) input
        # by averaging the pretrained RGB weights across channels
        orig_conv = backbone.features[0][0]
        new_conv  = nn.Conv2d(1, orig_conv.out_channels,
                              kernel_size=orig_conv.kernel_size,
                              stride=orig_conv.stride,
                              padding=orig_conv.padding,
                              bias=False)
        with torch.no_grad():
            new_conv.weight = nn.Parameter(orig_conv.weight.mean(dim=1, keepdim=True))
        backbone.features[0][0] = new_conv

        self.features  = backbone.features
        self.avgpool   = backbone.avgpool
        in_features    = backbone.classifier[1].in_features
        self.classifier = nn.Sequential(
            nn.Dropout(dropout),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)


# ──────────────────────────────────────────────────────────────
# 2. Segmentation U-Net
# ──────────────────────────────────────────────────────────────

class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout=0.1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class SegmentationUNet(nn.Module):
    """
    U-Net with 4 encoder levels + bottleneck + 4 decoder levels.
    Input:  [B, 1, H, W]
    Output: [B, 1, H, W] — sigmoid probability map
    """

    def __init__(self, in_channels=1, base=32, dropout=0.1):
        super().__init__()
        b = base

        # Encoder
        self.enc1 = ConvBlock(in_channels, b,    dropout)
        self.enc2 = ConvBlock(b,           b*2,  dropout)
        self.enc3 = ConvBlock(b*2,         b*4,  dropout)
        self.enc4 = ConvBlock(b*4,         b*8,  dropout)
        self.bot  = ConvBlock(b*8,         b*16, dropout)

        # Decoder
        self.up4  = nn.ConvTranspose2d(b*16, b*8, 2, stride=2)
        self.dec4 = ConvBlock(b*16, b*8,  dropout)
        self.up3  = nn.ConvTranspose2d(b*8,  b*4, 2, stride=2)
        self.dec3 = ConvBlock(b*8,  b*4,  dropout)
        self.up2  = nn.ConvTranspose2d(b*4,  b*2, 2, stride=2)
        self.dec2 = ConvBlock(b*4,  b*2,  dropout)
        self.up1  = nn.ConvTranspose2d(b*2,  b,   2, stride=2)
        self.dec1 = ConvBlock(b*2,  b,    dropout)

        self.out  = nn.Conv2d(b, 1, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b  = self.bot(self.pool(e4))

        d4 = self.dec4(torch.cat([self.up4(b),  e4], dim=1))
        d3 = self.dec3(torch.cat([self.up3(d4), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return torch.sigmoid(self.out(d1))


# ──────────────────────────────────────────────────────────────
# Loss Functions
# ──────────────────────────────────────────────────────────────

class DiceLoss(nn.Module):
    def forward(self, pred, target, smooth=1e-6):
        inter = (pred * target).sum(dim=(2, 3))
        return 1 - (2 * inter + smooth) / (pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3)) + smooth)

class BCEDiceLoss(nn.Module):
    def __init__(self, bce_w=0.5, dice_w=0.5):
        super().__init__()
        self.bce_w  = bce_w
        self.dice_w = dice_w
        self.bce    = nn.BCELoss()
        self.dice   = DiceLoss()

    def forward(self, pred, target):
        return self.bce_w * self.bce(pred, target) + self.dice_w * self.dice(pred, target).mean()
