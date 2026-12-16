import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SincConv1d(nn.Module):
    """Sinc-based parameterized 1D convolution for raw audio."""

    def __init__(
        self,
        out_channels=128,
        kernel_size=1024,
        sample_rate=16000,
        min_low_hz=50.0,
        min_band_hz=50.0
    ):
        super().__init__()

        if kernel_size % 2 == 0:
            kernel_size += 1

        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.sample_rate = sample_rate
        self.min_low_hz = min_low_hz
        self.min_band_hz = min_band_hz

        # Initialize filter cutoff frequencies on the Mel scale
        low_hz = 30.0
        high_hz = sample_rate / 2.0 - (min_low_hz + min_band_hz)

        mel_low = 2595.0 * np.log10(1.0 + low_hz / 700.0)
        mel_high = 2595.0 * np.log10(1.0 + high_hz / 700.0)
        mel_points = np.linspace(mel_low, mel_high, out_channels + 1)
        hz_points = 700.0 * (10.0 ** (mel_points / 2595.0) - 1.0)

        self.low_hz_ = nn.Parameter(
            torch.tensor(hz_points[:-1], dtype=torch.float32).view(-1, 1)
        )
        self.band_hz_ = nn.Parameter(
            torch.tensor(np.diff(hz_points), dtype=torch.float32).view(-1, 1)
        )

        # Half Hamming window (symmetric around center)
        n_lin = torch.linspace(
            0, (kernel_size / 2) - 1, steps=int(kernel_size // 2)
        )
        window = 0.54 - 0.46 * torch.cos(2.0 * math.pi * n_lin / kernel_size)
        self.register_buffer("window_", window)

        n = (kernel_size - 1) / 2.0
        n_grid = 2.0 * math.pi * torch.arange(-n, 0).view(1, -1) / sample_rate
        self.register_buffer("n_", n_grid)

    def forward(self, x):
        # Enforce valid frequency bounds
        low = self.min_low_hz + torch.abs(self.low_hz_)
        high = torch.clamp(
            low + self.min_band_hz + torch.abs(self.band_hz_),
            min=self.min_low_hz,
            max=self.sample_rate / 2.0
        )
        band = (high - low)[:, 0]

        f_times_t_low = torch.matmul(low, self.n_)
        f_times_t_high = torch.matmul(high, self.n_)

        band_pass_left = (
            (torch.sin(f_times_t_high) - torch.sin(f_times_t_low))
            / (self.n_ / 2.0)
        ) * self.window_

        band_pass_center = 2.0 * band.view(-1, 1)
        band_pass_right = torch.flip(band_pass_left, dims=[1])

        band_pass = torch.cat(
            [band_pass_left, band_pass_center, band_pass_right], dim=1
        )
        band_pass = band_pass / (2.0 * band[:, None])

        filters = band_pass.view(self.out_channels, 1, self.kernel_size)

        return F.conv1d(
            x,
            filters,
            stride=1,
            padding=self.kernel_size // 2
        )


class ResidualBlock(nn.Module):
    """Residual block with LeakyReLU and Feature Map Scaling (FMS)."""

    def __init__(self, in_channels, out_channels, first=False):
        super().__init__()
        self.first = first

        if not first:
            self.bn1 = nn.BatchNorm1d(in_channels)

        self.lrelu = nn.LeakyReLU(negative_slope=0.3)

        self.conv1 = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1
        )
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(
            out_channels,
            out_channels,
            kernel_size=3,
            padding=1
        )

        if in_channels != out_channels:
            self.downsample = nn.Conv1d(
                in_channels,
                out_channels,
                kernel_size=1
            )
        else:
            self.downsample = None

        self.pool = nn.MaxPool1d(kernel_size=3)

        # Feature Map Scaling (channel attention)
        self.fc_fms = nn.Linear(out_channels, out_channels)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        identity = x

        if not self.first:
            out = self.bn1(x)
            out = self.lrelu(out)
        else:
            out = x

        out = self.conv1(out)
        out = self.bn2(out)
        out = self.lrelu(out)
        out = self.conv2(out)

        if self.downsample is not None:
            identity = self.downsample(identity)

        out = out + identity
        out = self.pool(out)

        # Apply Feature Map Scaling
        scale = F.adaptive_avg_pool1d(out, 1).squeeze(-1)
        scale = self.sigmoid(self.fc_fms(scale)).unsqueeze(-1)
        out = out * scale + out

        return out


class RawNet2(nn.Module):
    """RawNet2 architecture for raw waveform spoofed speech detection."""

    def __init__(
        self,
        num_classes=2,
        sample_rate=16000,
        sinc_channels=128,
        sinc_kernel_size=1024,
        gru_hidden=256,
        dropout=0.3
    ):
        super().__init__()

        self.sinc_conv = SincConv1d(
            out_channels=sinc_channels,
            kernel_size=sinc_kernel_size,
            sample_rate=sample_rate
        )
        self.first_pool = nn.MaxPool1d(kernel_size=3)
        self.first_bn = nn.BatchNorm1d(sinc_channels)
        self.first_lrelu = nn.LeakyReLU(negative_slope=0.3)

        # Residual blocks (matching standard RawNet2 channel progression)
        self.block0 = ResidualBlock(sinc_channels, 128, first=True)
        self.block1 = ResidualBlock(128, 128, first=False)
        self.block2 = ResidualBlock(128, 256, first=False)
        self.block3 = ResidualBlock(256, 256, first=False)
        self.block4 = ResidualBlock(256, 256, first=False)
        self.block5 = ResidualBlock(256, 256, first=False)

        self.bn_before_gru = nn.BatchNorm1d(256)
        self.lrelu_before_gru = nn.LeakyReLU(negative_slope=0.3)

        self.gru = nn.GRU(
            input_size=256,
            hidden_size=gru_hidden,
            num_layers=1,
            batch_first=True
        )

        self.dropout = nn.Dropout(dropout)
        self.fc1 = nn.Linear(gru_hidden, 128)
        self.fc_out = nn.Linear(128, num_classes)

    def forward(self, x):
        # Accept (batch, length) or (batch, 1, length)
        if x.ndim == 2:
            x = x.unsqueeze(1)

        # SincNet front-end (take absolute value as in RawNet2)
        x = torch.abs(self.sinc_conv(x))
        x = self.first_pool(x)
        x = self.first_bn(x)
        x = self.first_lrelu(x)

        # Residual feature extraction
        x = self.block0(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)

        x = self.bn_before_gru(x)
        x = self.lrelu_before_gru(x)

        # Permute to (batch, time_steps, features) for GRU
        x = x.permute(0, 2, 1)
        self.gru.flatten_parameters()
        x, _ = self.gru(x)

        # Use final time step representation
        x = x[:, -1, :]

        x = self.dropout(x)
        x = self.first_lrelu(self.fc1(x))
        x = self.fc_out(x)
        return x


if __name__ == "__main__":
    model = RawNet2(num_classes=2)

    # Test with dummy 4.04s raw audio batch at 16 kHz
    dummy_waveforms = torch.randn(4, 64600)
    output = model(dummy_waveforms)

    print("RawNet2 architecture test")
    print("Input shape:", dummy_waveforms.shape)
    print("Output shape:", output.shape)
    print(
        "Total parameters:",
        sum(p.numel() for p in model.parameters())
    )

    assert output.shape == (4, 2)
    print("RAWNET2 MODEL TEST PASSED!")