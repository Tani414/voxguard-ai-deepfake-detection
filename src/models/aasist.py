import math
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class SincConv1d(nn.Module):
    """Sinc-based parameterized 1D convolution for raw audio."""

    def __init__(
        self,
        out_channels=70,
        kernel_size=129,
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

        n_lin = torch.linspace(
            0, (kernel_size / 2) - 1, steps=int(kernel_size // 2)
        )
        window = 0.54 - 0.46 * torch.cos(2.0 * math.pi * n_lin / kernel_size)
        self.register_buffer("window_", window)

        n = (kernel_size - 1) / 2.0
        n_grid = 2.0 * math.pi * torch.arange(-n, 0).view(1, -1) / sample_rate
        self.register_buffer("n_", n_grid)

    def forward(self, x):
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


class ResidualBlock2D(nn.Module):
    """2D Residual block operating on SincNet spectro-temporal feature maps."""

    def __init__(self, in_channels, out_channels, first=False, pool_kernel=(1, 3)):
        super().__init__()
        self.first = first

        if not first:
            self.bn1 = nn.BatchNorm2d(in_channels)

        self.selu = nn.SELU(inplace=True)

        self.conv1 = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=(2, 3),
            padding=(1, 1)
        )
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(
            out_channels,
            out_channels,
            kernel_size=(2, 3),
            padding=(0, 1)
        )

        if in_channels != out_channels:
            self.downsample = nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1
            )
        else:
            self.downsample = None

        self.pool = nn.MaxPool2d(kernel_size=pool_kernel)

    def forward(self, x):
        identity = x

        if not self.first:
            out = self.bn1(x)
            out = self.selu(out)
        else:
            out = x

        out = self.conv1(out)
        out = self.bn2(out)
        out = self.selu(out)
        out = self.conv2(out)

        if self.downsample is not None:
            identity = self.downsample(identity)

        out = out + identity
        out = self.pool(out)
        return out


class GraphAttentionLayer(nn.Module):
    """Self-attention graph layer over spectral or temporal nodes."""

    def __init__(self, in_dim, out_dim, dropout=0.2, temperature=1.0):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.temperature = temperature

        self.att_proj = nn.Linear(in_dim, out_dim, bias=False)
        self.att_weight = nn.Parameter(torch.empty(out_dim, 1))
        nn.init.xavier_uniform_(self.att_weight)

        self.proj_with_att = nn.Linear(in_dim, out_dim)
        self.proj_without_att = nn.Linear(in_dim, out_dim)

        self.bn = nn.BatchNorm1d(out_dim)
        self.dropout = nn.Dropout(dropout)
        self.selu = nn.SELU(inplace=True)

    def forward(self, x):
        _, num_nodes, _ = x.shape

        x_i = x.unsqueeze(2).expand(-1, -1, num_nodes, -1)
        x_j = x.unsqueeze(1).expand(-1, num_nodes, -1, -1)
        pair_map = torch.tanh(self.att_proj(x_i * x_j))

        att_scores = torch.matmul(pair_map, self.att_weight).squeeze(-1)
        att_probs = F.softmax(att_scores / self.temperature, dim=-1)
        att_probs = self.dropout(att_probs)

        agg = torch.bmm(att_probs, x)
        out = self.proj_with_att(agg) + self.proj_without_att(x)

        out = out.transpose(1, 2)
        out = self.bn(out)
        out = out.transpose(1, 2)
        out = self.selu(out)
        return out


class GraphPool(nn.Module):
    """Top-k attentive node pooling for graph representations."""

    def __init__(self, k_ratio, in_dim, dropout=0.2):
        super().__init__()
        self.k_ratio = k_ratio
        self.proj = nn.Linear(in_dim, 1)
        self.sigmoid = nn.Sigmoid()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        num_nodes = x.shape[1]
        k = max(1, int(num_nodes * self.k_ratio))

        scores = self.proj(self.dropout(x)).squeeze(-1)
        weights = self.sigmoid(scores)
        x = x * weights.unsqueeze(-1)

        _, top_idx = torch.topk(scores, k, dim=1)
        top_idx_expanded = top_idx.unsqueeze(-1).expand(-1, -1, x.shape[-1])
        pooled = torch.gather(x, dim=1, index=top_idx_expanded)
        return pooled


class AASIST(nn.Module):
    """
    AASIST-style Integrated Spectro-Temporal Graph Attention Network
    for raw waveform spoofed speech detection.
    """

    def __init__(
        self,
        num_classes=2,
        sample_rate=16000,
        sinc_channels=70,
        sinc_kernel_size=129,
        gat_dim=64,
        dropout=0.3
    ):
        super().__init__()

        self.sinc_conv = SincConv1d(
            out_channels=sinc_channels,
            kernel_size=sinc_kernel_size,
            sample_rate=sample_rate
        )
        self.first_pool = nn.MaxPool2d(kernel_size=(3, 3))
        self.first_bn = nn.BatchNorm2d(1)
        self.selu = nn.SELU(inplace=True)

        self.encoder = nn.Sequential(
            ResidualBlock2D(1, 32, first=True, pool_kernel=(1, 3)),
            ResidualBlock2D(32, 32, first=False, pool_kernel=(1, 3)),
            ResidualBlock2D(32, 64, first=False, pool_kernel=(1, 9)),
            ResidualBlock2D(64, 64, first=False, pool_kernel=(1, 3))
        )

        self.gat_spectral = GraphAttentionLayer(64, gat_dim, dropout=0.2)
        self.pool_spectral = GraphPool(0.5, gat_dim, dropout=0.2)

        self.gat_temporal = GraphAttentionLayer(64, gat_dim, dropout=0.2)
        self.pool_temporal = GraphPool(0.5, gat_dim, dropout=0.2)

        self.gat_joint_1 = GraphAttentionLayer(gat_dim, gat_dim, dropout=0.2)
        self.gat_joint_2 = GraphAttentionLayer(gat_dim, gat_dim, dropout=0.2)
        self.pool_joint = GraphPool(0.5, gat_dim, dropout=0.2)

        self.master_node = nn.Parameter(torch.randn(1, 1, gat_dim))
        self.dropout = nn.Dropout(dropout)
        self.fc_out = nn.Linear(gat_dim * 2, num_classes)

    def forward(self, x):
        if x.ndim == 2:
            x = x.unsqueeze(1)

        x = torch.abs(self.sinc_conv(x)).unsqueeze(1)
        x = self.first_pool(x)
        x = self.first_bn(x)
        x = self.selu(x)

        x = self.encoder(x)

        spec_nodes = torch.max(torch.abs(x), dim=3)[0].transpose(1, 2)
        spec_nodes = self.gat_spectral(spec_nodes)
        spec_nodes = self.pool_spectral(spec_nodes)

        temp_nodes = torch.max(torch.abs(x), dim=2)[0].transpose(1, 2)
        temp_nodes = self.gat_temporal(temp_nodes)
        temp_nodes = self.pool_temporal(temp_nodes)

        batch_size = x.shape[0]
        master = self.master_node.expand(batch_size, -1, -1)
        joint_nodes = torch.cat([spec_nodes, temp_nodes, master], dim=1)

        joint_nodes = self.gat_joint_1(joint_nodes)
        joint_nodes = self.gat_joint_2(joint_nodes)

        updated_master = joint_nodes[:, -1, :]
        graph_nodes = self.pool_joint(joint_nodes[:, :-1, :])

        graph_summary = torch.max(graph_nodes, dim=1)[0] + torch.mean(
            graph_nodes, dim=1
        )
        out = torch.cat([graph_summary, updated_master], dim=1)
        out = self.dropout(out)
        out = self.fc_out(out)
        return out


if __name__ == "__main__":
    model = AASIST(num_classes=2)
    dummy_waveforms = torch.randn(4, 64600)
    output = model(dummy_waveforms)
    print("AASIST architecture test")
    print("Input shape:", dummy_waveforms.shape)
    print("Output shape:", output.shape)
    print("Total parameters:", sum(p.numel() for p in model.parameters()))
    assert output.shape == (4, 2)
    print("AASIST MODEL TEST PASSED!")