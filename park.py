"""Признаки JPEG и четыре варианта свёрточной сети Пака."""
from math import cos, pi, sqrt

import numpy as np
import torch
from PIL import Image
from scipy.special import expit
from torch import nn
from torch.nn import functional as F

# Активация, сторона ядра и число выходных каналов по слоям.
VARIANTS = {
    "base": ("relu", 5, (64, 64, 128, 256)),
    "leaky": ("leaky", 5, (64, 64, 128, 256)),
    "kernel3": ("relu", 3, (64, 64, 128, 256)),
    "half": ("relu", 5, (32, 32, 64, 128)),
}
N_HIST = 120 * 64


def dct_basis():
    basis = np.empty((64, 1, 8, 8), np.float32)
    for u in range(8):
        for v in range(8):
            scale = (1 / sqrt(8) if u == 0 else 0.5) * (1 / sqrt(8) if v == 0 else 0.5)
            for row in range(8):
                for col in range(8):
                    vertical = cos(pi * (2 * row + 1) * u / 16)
                    horizontal = cos(pi * (2 * col + 1) * v / 16)
                    basis[u * 8 + v, 0, row, col] = scale * vertical * horizontal
    return torch.from_numpy(basis)


BASIS = dct_basis()


def features(source):
    """120 × 64 частот появления коэффициентов и 64 шага квантования."""
    with Image.open(source) as image:
        if image.format != "JPEG" or image.mode not in ("L", "RGB"):
            raise ValueError("требуется полутоновый JPEG или JPEG в YCbCr")
        if image.mode == "RGB" and image.layer[0][0] != 1:
            raise ValueError("требуется JPEG с яркостной составляющей")
        w, h = image.size
        if min(w, h) < 256:
            raise ValueError("размер изображения должен быть не меньше 256 × 256")
        table = np.asarray(image.quantization[image.layer[0][3]], dtype=np.float32)
        if table.max() > 255:
            raise ValueError("поддерживаются шаги квантования до 255")
        x, y = (w - 256) // 16 * 8, (h - 256) // 16 * 8
        patch = image.crop((x, y, x + 256, y + 256))
        pixels = np.array(patch.convert("YCbCr").getchannel("Y"), dtype=np.float32)

    image_tensor = torch.from_numpy(pixels)[None, None]
    coeff = F.conv2d(image_tensor, BASIS, stride=8).numpy().reshape(64, 1024)
    # Только у ближайшей границы сигмоида может принимать значения между 0 и 1.
    edge = np.rint(coeff)
    upper = expit((coeff - edge) * 1e6)
    index = (edge.astype(np.int32).clip(-61, 61) + 61) * 64 + np.arange(64)[:, None]
    index = index.ravel()
    right = np.bincount(index, weights=upper.ravel(), minlength=123 * 64).reshape(123, 64)
    left = np.bincount(index, weights=(1 - upper).ravel(), minlength=123 * 64).reshape(123, 64)
    # Для интервала [b, b+1] суммируются вклады справа от b и слева от b+1.
    hist = (right[1:121] + left[2:122]) / 1024
    return np.concatenate((hist.ravel(), table)).astype(np.float32)


class ParkNet(nn.Module):
    def __init__(self, variant="base"):
        super().__init__()
        activation, kernel, channels = VARIANTS[variant]
        self.activation = nn.ReLU() if activation == "relu" else nn.LeakyReLU(0.1)
        layers = []
        previous = 1
        for i, width in enumerate(channels):
            layers.extend([
                nn.Conv2d(previous, width, kernel, padding=kernel // 2),
                nn.BatchNorm2d(width),
                self.activation,
            ])
            if i > 0:
                layers.append(nn.MaxPool2d(2))
            previous = width
        self.conv = nn.Sequential(*layers)
        self.fc1 = nn.Linear(15 * 8 * previous + 64, 500)
        self.fc2 = nn.Linear(500 + 64, 500)
        self.fc3 = nn.Linear(500 + 64, 2)

    def forward(self, values):
        h = values[:, :N_HIST].reshape(-1, 1, 120, 64).contiguous(memory_format=torch.channels_last)
        q = values[:, N_HIST:]
        h = self.conv(h).flatten(1)
        h = self.activation(self.fc1(torch.cat((q, h), dim=1)))
        h = self.activation(self.fc2(torch.cat((q, h), dim=1)))
        return self.fc3(torch.cat((q, h), dim=1))
