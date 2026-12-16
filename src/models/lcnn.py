
import torch
import torch.nn as nn
import torch.nn.functional as F


class MaxFeatureMap(nn.Module):
    """Max Feature Map activation."""

    def forward(self, x):
        a, b = torch.chunk(x, 2, dim=1)
        return torch.maximum(a, b)


class MFMBlock(nn.Module):
    """Convolution + BatchNorm + MFM + MaxPooling."""

    def __init__(self, in_channels, out_channels, kernel_size=3, pool=True):
        super().__init__()

        self.conv = nn.Conv2d(
            in_channels,
            out_channels * 2,
            kernel_size=kernel_size,
            padding=kernel_size // 2
        )

        self.bn = nn.BatchNorm2d(out_channels * 2)
        self.mfm = MaxFeatureMap()

        self.pool = (
            nn.MaxPool2d(kernel_size=2, stride=2)
            if pool else nn.Identity()
        )

    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = self.mfm(x)
        x = self.pool(x)
        return x


class LCNN(nn.Module):
    """LCNN for real vs spoofed speech classification."""

    def __init__(self, num_classes=2):
        super().__init__()

        self.features = nn.Sequential(
            MFMBlock(1, 32),
            MFMBlock(32, 48),
            MFMBlock(48, 64),
            MFMBlock(64, 64)
        )

        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        x = self.classifier(x)
        return x


if __name__ == "__main__":

    model = LCNN(num_classes=2)

    # Test with a dummy Log-Mel spectrogram
    dummy_input = torch.randn(4, 1, 64, 404)

    output = model(dummy_input)

    print("LCNN architecture test")
    print("Input shape:", dummy_input.shape)
    print("Output shape:", output.shape)
    print("Total parameters:",
          sum(p.numel() for p in model.parameters()))

    assert output.shape == (4, 2)

    print("LCNN MODEL TEST PASSED!")

