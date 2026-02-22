from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

import torch
import torch.nn as nn

class SE1D(nn.Module):
    """Squeeze-and-Excitation for 1D feature maps (B, C, L)."""

    def __init__(self, channels: int, se_ratio: int = 16, dropout: float = 0.0):
        super().__init__()
        hidden = max(8, channels // se_ratio)
        self.fc1 = nn.Linear(channels, hidden)
        self.fc2 = nn.Linear(hidden, channels)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, L)
        b, c, _ = x.shape
        s = x.mean(dim=-1)                 # (B, C)
        s = self.fc1(s)                    # (B, hidden)
        s = self.act(s)
        s = self.drop(s)
        s = self.fc2(s)                    # (B, C)
        g = torch.sigmoid(s).view(b, c, 1) # (B, C, 1)
        return x * g # (B, C, L)

class ResSEBlock1D(nn.Module):
    """
    Pre-activation residual block:
    GN -> GELU -> Conv -> GN -> GELU -> Conv -> SE -> + skip
    """

    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        kernel_size: int = 3,
        dilation: int = 1,
        dropout: float = 0.0,
        se_ratio: int = 16,
        se_dropout: float = 0.0,
    ):
        super().__init__()
        padding = (kernel_size // 2) * dilation

        self.bn1 = nn.GroupNorm(_gn_groups(in_ch), in_ch)
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, padding=padding, dilation=dilation, bias=False)

        self.bn2 = nn.GroupNorm(_gn_groups(out_ch), out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size, padding=padding, dilation=dilation, bias=False)

        self.act = nn.GELU()
        self.drop      = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.se = SE1D(out_ch, se_ratio=se_ratio, dropout=se_dropout)

        self.skip = nn.Identity() if in_ch == out_ch else nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)

        y = self.bn1(x)     # GroupNorm 
        y = self.act(y)     # GELU
        y = self.conv1(y)   # Conv1D

        y = self.bn2(y)       # GroupNorm
        y = self.act(y)       # GELU
        y = self.drop(y)      # Dropout
        y = self.conv2(y)     # Conv1D

        y = self.se(y)        # SE block
        return y + residual # Residual add

def _gn_groups(ch: int) -> int:
    """Determine number of groups for GroupNorm."""
    for g in (8, 4, 2, 1):
        if ch % g == 0:
            return g
    return 1

@dataclass
class ConvSEConfig:
    # Model input/output
    input_channels: int = 4
    num_classes: int = 18

    # Parallel conv bank
    conv_channels: int = 64
    kernel_sizes: Iterable[int] = (3, 7, 15)
    conv_dropout: float = 0.05

    # Post-bank projection & ResSE stages
    width: int = 256
    stage_blocks: Iterable[int] = (2, 2, 2, 2)     # blocks per stage
    dilations: Iterable[int] = (1, 2, 4, 8)         # stage-wise dilation
    res_kernel_size: int = 3
    res_dropout: float = 0.1
    res_drop_paths: Iterable[float] = (0.10, 0.10, 0.10, 0.10)
    se_ratio: int = 16
    se_dropout: float = 0.0

    # Classification head
    head_hidden: int = 128
    head_dropout: float = 0.10

class ConvSENet(nn.Module):
    """
    Multi-kernel conv bank -> concat -> projection -> ResSE stages -> pooling -> head.
    Returns class logits (B, num_classes) along with pooled representation.
    Input: x (B, 4, 200) one-hot or embedded channels.
    """

    def __init__(self, cfg: ConvSEConfig):
        super().__init__()
        self.cfg = cfg

        kernel_sizes = list(cfg.kernel_sizes)
        if len(kernel_sizes) == 0:
            raise ValueError("kernel_sizes must be non-empty")

        # Parallel conv bank
        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=cfg.input_channels,
                    out_channels=cfg.conv_channels,
                    kernel_size=ks,
                    stride=1,
                    padding=ks // 2,
                )
                for ks in kernel_sizes
            ]
        )
        self.conv_activation = nn.GELU()
        self.conv_dropout = nn.Dropout(cfg.conv_dropout)

        bank_out_ch = cfg.conv_channels * len(kernel_sizes)

        # Project bank concat channels -> width
        self.proj = nn.Sequential(
            nn.Conv1d(bank_out_ch, cfg.width, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(cfg.width), cfg.width),
            nn.GELU(),
        )

        # ResSE stages (dilated)
        stage_blocks = list(cfg.stage_blocks)
        dilations = list(cfg.dilations)
        drop_paths = list(cfg.res_drop_paths)
        if len(drop_paths) != len(stage_blocks):
            raise ValueError("res_drop_paths and stage_blocks must have same length")
        if len(stage_blocks) != len(dilations):
            raise ValueError("stage_blocks and dilations must have same length")

        stages: List[nn.Module] = []
        in_ch = cfg.width
        for n_blocks, d, _drop_path in zip(stage_blocks, dilations, drop_paths):
            blocks: List[nn.Module] = []
            for _ in range(n_blocks):
                blocks.append(
                    ResSEBlock1D(
                        in_ch=in_ch,
                        out_ch=cfg.width,
                        kernel_size=cfg.res_kernel_size,
                        dilation=d,
                        dropout=cfg.res_dropout,
                        se_ratio=cfg.se_ratio,
                        se_dropout=cfg.se_dropout,
                    )
                )
                in_ch = cfg.width
            stages.append(nn.Sequential(*blocks))
        self.stages = nn.ModuleList(stages)

        # Classification head
        self.head = nn.Sequential(
            nn.LayerNorm(cfg.width),
            nn.Linear(cfg.width, cfg.head_hidden),
            nn.GELU(),
            nn.Dropout(cfg.head_dropout),
            nn.Linear(cfg.head_hidden, cfg.num_classes),
        )
        
    def forward(self, x: torch.Tensor):
        """
        x: (B,4,L)
        returns: logits
        """
        # encoder + pooling
        z = self._encode_and_pool(x)  # (B, width)
        logits = self.head(z)
        return logits
    
    def _encode_and_pool(self, x: torch.Tensor) -> torch.Tensor:
        """Shared feature extractor + pooling."""
        feats = []
        for conv in self.convs:
            y = conv(x)                    # (B, conv_channels, L)
            y = self.conv_activation(y)
            y = self.conv_dropout(y)
            feats.append(y)
        x = torch.cat(feats, dim=1)        # (B, conv_channels * n_kernels, L)

        x = self.proj(x)                   # (B, width, L)
        for stage in self.stages:
            x = stage(x)                   # (B, width, L)

        return x.mean(dim=-1)              # (B, width)


@dataclass
class SummitConvSEConfig:
    # Model input/output
    input_channels: int = 4
    num_classes: int = 141  # positions 31..171 inclusive

    # Parallel conv bank
    conv_channels: int = 128
    kernel_sizes: Iterable[int] = (3, 7, 21)
    conv_dropout: float = 0.0

    # Post-bank projection & ResSE stages
    width: int = 128
    stage_blocks: Iterable[int] = (1, 1, 1)
    dilations: Iterable[int] = (1, 2, 4)
    res_kernel_size: int = 3
    res_dropout: float = 0.2
    res_drop_paths: Iterable[float] = (0.0, 0.01, 0.02)
    se_ratio: int = 16
    se_dropout: float = 0.0


class SummitConvSENet(nn.Module):
    """CNN-SE encoder with per-position summit logits over window [31..171]."""

    def __init__(self, cfg: SummitConvSEConfig):
        super().__init__()
        self.cfg = cfg

        kernel_sizes = list(cfg.kernel_sizes)
        if len(kernel_sizes) == 0:
            raise ValueError("kernel_sizes must be non-empty")

        self.convs = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=cfg.input_channels,
                    out_channels=cfg.conv_channels,
                    kernel_size=ks,
                    stride=1,
                    padding=ks // 2,
                )
                for ks in kernel_sizes
            ]
        )
        self.conv_activation = nn.GELU()
        self.conv_dropout = nn.Dropout(cfg.conv_dropout)

        bank_out_ch = cfg.conv_channels * len(kernel_sizes)
        self.proj = nn.Sequential(
            nn.Conv1d(bank_out_ch, cfg.width, kernel_size=1, bias=False),
            nn.GroupNorm(_gn_groups(cfg.width), cfg.width),
            nn.GELU(),
        )

        stage_blocks = list(cfg.stage_blocks)
        dilations = list(cfg.dilations)
        drop_paths = list(cfg.res_drop_paths)
        if len(drop_paths) != len(stage_blocks):
            raise ValueError("res_drop_paths and stage_blocks must have same length")
        if len(stage_blocks) != len(dilations):
            raise ValueError("stage_blocks and dilations must have same length")

        stages: List[nn.Module] = []
        in_ch = cfg.width
        for n_blocks, d, _drop_path in zip(stage_blocks, dilations, drop_paths):
            blocks: List[nn.Module] = []
            for _ in range(n_blocks):
                blocks.append(
                    ResSEBlock1D(
                        in_ch=in_ch,
                        out_ch=cfg.width,
                        kernel_size=cfg.res_kernel_size,
                        dilation=d,
                        dropout=cfg.res_dropout,
                        se_ratio=cfg.se_ratio,
                        se_dropout=cfg.se_dropout,
                    )
                )
                in_ch = cfg.width
            stages.append(nn.Sequential(*blocks))
        self.stages = nn.ModuleList(stages)

        # Position-wise logits; no global pooling for localization.
        self.pos_head = nn.Conv1d(cfg.width, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x: (B, 4, 201)
        Returns:
            logits: (B, 141), corresponding to positions 31..171.
        """
        x = self._encode(x)                        # (B, width, 201)
        x = self.pos_head(x).squeeze(1)            # (B, 201)
        return x[:, 30:171]                        # classes for 31..171

    def _encode(self, x: torch.Tensor) -> torch.Tensor:
        feats = []
        for conv in self.convs:
            y = conv(x)
            y = self.conv_activation(y)
            y = self.conv_dropout(y)
            feats.append(y)
        x = torch.cat(feats, dim=1)
        x = self.proj(x)
        for stage in self.stages:
            x = stage(x)
        return x
