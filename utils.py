import time
import torch
import torch.nn as nn
import numpy as np
from PIL import Image
import torchvision.transforms as T


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def preprocess_image(pil_image: Image.Image, img_size: int = 256) -> torch.Tensor:
    transform = T.Compose([
        T.Grayscale(),
        T.Resize((img_size, img_size)),
        T.ToTensor(),
    ])
    return transform(pil_image)


def tensor_to_numpy(tensor: torch.Tensor) -> np.ndarray:
    arr = tensor.detach().cpu().squeeze().numpy()
    return arr.astype(np.float32)


class BCEDiceLoss(nn.Module):
    def __init__(self, bce_weight=0.5, dice_weight=0.5):
        super().__init__()
        self.bce_weight  = bce_weight
        self.dice_weight = dice_weight
        self.bce         = nn.BCELoss()

    def forward(self, pred, target):
        bce_loss  = self.bce(pred, target)
        smooth    = 1e-6
        inter     = (pred * target).sum(dim=(2, 3))
        dice_loss = 1 - (2 * inter + smooth) / (pred.sum(dim=(2, 3)) + target.sum(dim=(2, 3)) + smooth)
        return self.bce_weight * bce_loss + self.dice_weight * dice_loss.mean()


class Timer:
    def __enter__(self):
        self._start = time.perf_counter()
        return self

    def __exit__(self, *_):
        self.elapsed = time.perf_counter() - self._start
        self.elapsed_str = f"{self.elapsed*1000:.0f} ms"
