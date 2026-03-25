import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, dropout_p=0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout_p),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class LightUNet(nn.Module):
    def __init__(self, in_channels=1, base_filters=32, dropout_p=0.2):
        super().__init__()
        f = base_filters

        self.enc1 = ConvBlock(in_channels, f,    dropout_p)
        self.enc2 = ConvBlock(f,           f*2,  dropout_p)
        self.enc3 = ConvBlock(f*2,         f*4,  dropout_p)
        self.bottleneck = ConvBlock(f*4,   f*8,  dropout_p)

        self.up3  = nn.ConvTranspose2d(f*8, f*4, 2, stride=2)
        self.dec3 = ConvBlock(f*8, f*4, dropout_p)

        self.up2  = nn.ConvTranspose2d(f*4, f*2, 2, stride=2)
        self.dec2 = ConvBlock(f*4, f*2, dropout_p)

        self.up1  = nn.ConvTranspose2d(f*2, f,   2, stride=2)
        self.dec1 = ConvBlock(f*2, f,   dropout_p)

        self.out  = nn.Conv2d(f, 1, 1)
        self.pool = nn.MaxPool2d(2)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        b  = self.bottleneck(self.pool(e3))

        d3 = self.dec3(torch.cat([self.up3(b),  e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        return torch.sigmoid(self.out(d1))


def mc_inference(model, input_tensor, n_passes=10, device=None):
    if device is None:
        device = next(model.parameters()).device

    model.train()  # enable dropout
    x = input_tensor.to(device)
    if x.dim() == 3:
        x = x.unsqueeze(0)

    preds = []
    with torch.no_grad():
        for _ in range(n_passes):
            preds.append(model(x))

    preds      = torch.stack(preds, dim=0)
    mean_pred  = preds.mean(dim=0)
    uncertainty = preds.var(dim=0)

    model.eval()
    return mean_pred, uncertainty
