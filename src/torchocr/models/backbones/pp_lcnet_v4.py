"""PP-LCNetV4, the recognition backbone of PaddleOCR's PP-OCRv6.

A MetaFormer-style CNN: every block mixes tokens with a depthwise 3x3 convolution (optionally followed by
squeeze-excitation), then channels with a 1x1 expand -> GELU -> 1x1 compress MLP, with a residual connection
when the shape allows. Inside stages, the depthwise convolution is the re-parameterizable ``_RepDWConv``
(3x3 + 1x1 + identity branches, summed before one BatchNorm).

Module names mirror PaddleOCR's ``rec_lcnetv4.py`` (``conv1``, ``blocks2`` ... ``blocks5``,
``token_mixer``, ``channel_mixer``, ``rep_dw``) so checkpoints port with BatchNorm renames only.
"""

from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .mobilenet_v3 import _SEModule

# (in, out, stride, SE) per block; every depthwise kernel is 3x3. Stride (2, 1) halves the height only,
# so a 48-pixel-high text line ends as a 1-high feature map that keeps a column every 8 pixels.
_Block = tuple[int, int, int | tuple[int, int], bool]
_CONFIGS: dict[str, dict[str, object]] = {
    "small": {
        "stem": (48, 96),
        "blocks2": [(96, 96, 1, True)],
        "blocks3": [(96, 96, 1, False)] * 2,
        "blocks4": [(96, 192, (2, 1), False)] + [(192, 192, 1, True), (192, 192, 1, False)] * 3,
        "blocks5": [(192, 384, (2, 1), False), (384, 384, 1, True), (384, 384, 1, False)],
    },
    "medium": {
        "stem": (64, 128),
        "blocks2": [(128, 128, 1, True)],
        "blocks3": [(128, 256, 1, False), (256, 256, 1, False), (256, 256, 1, True)],
        "blocks4": [(256, 512, (2, 1), False)] + [(512, 512, 1, True), (512, 512, 1, False)] * 3,
        "blocks5": [(512, 768, (2, 1), False), (768, 768, 1, True), (768, 768, 1, False)],
    },
}

ModelSize = Literal["small", "medium"]


@torch.fx.wrap
def _check_backbone_input(x: Tensor) -> None:
    if x.ndim != 4 or x.shape[1] != 3 or x.shape[2] != 48:
        raise ValueError(f"PPLCNetV4 expects (B, 3, 48, W) text lines; got {tuple(x.shape)}.")


class _ConvBN(nn.Module):
    """Convolution without bias, then BatchNorm (``conv`` / ``bn``)."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int | tuple[int, int] = 1,
        padding: int = 0,
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)

    def forward(self, x: Tensor) -> Tensor:
        return self.bn(self.conv(x))


class _ConvBNReLU(_ConvBN):
    def forward(self, x: Tensor) -> Tensor:
        return F.relu(super().forward(x))


class _Stem(nn.Module):
    """Two-branch stem, stride 4: a 2x2 conv pair and a 2x2 max pool, concatenated."""

    def __init__(self, mid_channels: int, out_channels: int) -> None:
        super().__init__()
        self.stem1 = _ConvBNReLU(3, mid_channels, 3, stride=2, padding=1)
        self.stem2a = _ConvBNReLU(mid_channels, mid_channels // 2, 2)
        self.stem2b = _ConvBNReLU(mid_channels // 2, mid_channels, 2)
        self.stem3 = _ConvBNReLU(mid_channels * 2, mid_channels, 3, stride=2, padding=1)
        self.stem4 = _ConvBNReLU(mid_channels, out_channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        x = self.stem1(x)
        # Paddle's "SAME" padding for an even kernel: the extra row and column go after.
        convolved = self.stem2b(F.pad(self.stem2a(F.pad(x, [0, 1, 0, 1])), [0, 1, 0, 1]))
        pooled = F.max_pool2d(F.pad(x, [0, 1, 0, 1]), kernel_size=2, stride=1)
        return self.stem4(self.stem3(torch.cat([pooled, convolved], dim=1)))


class _RepDWConv(nn.Module):
    """Depthwise 3x3 + depthwise 1x1 + identity, summed, then BatchNorm.

    The three branches are linear, so they could be folded into one 3x3 convolution for inference;
    they are kept separate so the model trains as PaddleOCR trains it.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = _ConvBN(channels, channels, 3, padding=1, groups=channels)
        self.conv1 = nn.Conv2d(channels, channels, 1, groups=channels, bias=False)
        self.bn = nn.BatchNorm2d(channels)

    def forward(self, x: Tensor) -> Tensor:
        return self.bn(self.conv(x) + self.conv1(x) + x)


class _LCNetV4Block(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int | tuple[int, int], use_se: bool) -> None:
        super().__init__()
        self.residual = in_channels == out_channels and stride == 1
        self.token_mixer = nn.Sequential()
        if self.residual:
            self.token_mixer.add_module("rep_dw", _RepDWConv(in_channels))
        else:
            self.token_mixer.add_module(
                "dw_conv", _ConvBN(in_channels, in_channels, 3, stride, padding=1, groups=in_channels)
            )
        if use_se:
            self.token_mixer.add_module("se", _SEModule(in_channels))
        self.channel_mixer = nn.Sequential()
        self.channel_mixer.add_module("expand", _ConvBN(in_channels, 2 * in_channels, 1))
        self.channel_mixer.add_module("act", nn.GELU())
        self.channel_mixer.add_module("compress", _ConvBN(2 * in_channels, out_channels, 1))

    def forward(self, x: Tensor) -> Tensor:
        x = self.token_mixer(x)
        return x + self.channel_mixer(x) if self.residual else self.channel_mixer(x)


class PPLCNetV4(nn.Module):
    """PP-LCNetV4 recognition backbone (PP-OCRv6).

    Args:
        model_size: ``"small"`` (2.7M parameters, 384 output channels) or ``"medium"`` (768).

    Forward:
        ``(B, 3, 48, W)`` -> ``(B, C, 1, W // 8)``: the stem and two height-only strides reduce
        48 rows to 3, which a 3x2 average pool collapses to 1, also halving the width.
    """

    def __init__(self, model_size: ModelSize = "small") -> None:
        super().__init__()
        if model_size not in _CONFIGS:
            raise ValueError(f"model_size must be one of {sorted(_CONFIGS)}; got {model_size!r}.")
        config = _CONFIGS[model_size]
        self.conv1 = _Stem(*config["stem"])
        for name in ("blocks2", "blocks3", "blocks4", "blocks5"):
            setattr(self, name, nn.Sequential(*(_LCNetV4Block(*block) for block in config[name])))
        self.out_channels: int = config["blocks5"][-1][1]

    def forward(self, x: Tensor) -> Tensor:
        _check_backbone_input(x)
        x = self.blocks5(self.blocks4(self.blocks3(self.blocks2(self.conv1(x)))))
        # PaddleOCR pools 3x2 at inference; its adaptive (1, 40) training pool is the same for 320-wide lines.
        return F.avg_pool2d(x, kernel_size=(3, 2))
