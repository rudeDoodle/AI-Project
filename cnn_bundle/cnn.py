"""Custom CNN for Fashion-MNIST (own architecture, no pretrained weights).

Input: (B, 1, 28, 28) float32, normalized with the train-only mean/std from
data_utils (mean 0.2863, std 0.3532). Output: (B, 10) logits.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Conv 3x3 -> BatchNorm (optional) -> ReLU."""

    def __init__(self, in_channels, out_channels, use_bn=True):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                              padding=1)
        self.bn = nn.BatchNorm2d(out_channels) if use_bn else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class FashionCNN(nn.Module):
    """
    n_blocks conv blocks (32, 64, 128 channels), each followed by 2x2 max pool.
    Spatial size: 28 -> 14 -> 7 -> 3. The adaptive pool makes the classifier
    input 128*3*3 regardless of n_blocks, so the ablations (1/2/3 blocks) share
    the same head.
    """

    def __init__(self, num_classes=10, n_blocks=3, use_bn=True, dropout=0.4):
        super().__init__()
        if n_blocks not in (1, 2, 3):
            raise ValueError("n_blocks must be 1, 2, or 3")

        channels = [32, 64, 128][:n_blocks]
        layers = []
        in_channels = 1  # Fashion-MNIST is grayscale
        for out_channels in channels:
            layers.append(ConvBlock(in_channels, out_channels, use_bn))
            layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
            in_channels = out_channels

        self.features = nn.Sequential(*layers)
        self.final_channels = channels[-1]
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(self.final_channels * 3 * 3, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = F.adaptive_avg_pool2d(x, output_size=(3, 3))
        return self.classifier(x)


# Backward-compatible name used by earlier experiments.
fashionCNN = FashionCNN


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    model = FashionCNN(num_classes=10)
    print(model)
    print(f"Total trainable parameters: {count_parameters(model):,}")
    out = model(torch.zeros(2, 1, 28, 28))
    print(f"Output shape for a (2, 1, 28, 28) batch: {tuple(out.shape)}")