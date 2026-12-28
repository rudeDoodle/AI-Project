"""Improved custom CNN architecture used by the strict no-TTA checkpoint."""
import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvBlock(nn.Module):
    """Two convolutional layers with batch normalization and ReLU."""

    def __init__(self, in_channels, out_channels, use_bn=True):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=3,
                              padding=1)
        self.bn = nn.BatchNorm2d(out_channels) if use_bn else nn.Identity()
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        return self.relu(self.bn(self.conv(x)))


class FashionCNN(nn.Module):
    """Three-block Fashion-MNIST CNN matching the trained checkpoint."""

    def __init__(self, num_classes=10, n_blocks=3, use_bn=True, dropout=0.4):
        super().__init__()
        if n_blocks not in (1, 2, 3):
            raise ValueError("n_blocks must be 1, 2, or 3")

        channels = [32, 64, 128][:n_blocks]
        layers = []
        in_channels = 1
        for out_channels in channels:
            layers.append(ConvBlock(in_channels, out_channels, use_bn))
            layers.append(ConvBlock(out_channels, out_channels, use_bn))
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


def count_parameters(model):
    return sum(parameter.numel() for parameter in model.parameters()
               if parameter.requires_grad)
