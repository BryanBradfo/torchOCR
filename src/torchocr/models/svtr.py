"""SVTR-LCNet line recognizer: PP-LCNetV4 backbone, light SVTR encoder, CTC head (PaddleOCR PP-OCRv6)."""

from functools import partial
from typing import Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..transforms import RecognitionPreset
from .backbones.pp_lcnet_v4 import PPLCNetV4
from .hub import (
    BASE_URL,
    Weights,
    WeightsEnum,
    get_weight,
    load_weights,
    register_model,
)

ModelSize = Literal["small", "medium"]
# Light SVTR encoder width and MLP ratio per model size (PaddleOCR's PP-OCRv6_*_rec.yml).
_NECK = {"small": (120, 2.0), "medium": (192, 4.0)}


class SVTRLCNet_Small_Weights(WeightsEnum):
    PPOCR_V6 = Weights(
        url=f"{BASE_URL}/svtr_lcnet_v4_small_ppocr_v6-126bfcfe.pth",
        # PaddleOCR rec: BGR pixels, (x - 127.5) / 127.5, height 48.
        transforms=partial(RecognitionPreset, height=48, max_width=320, channel_order="bgr"),
        meta={
            "task": "recognition",
            "backbone": "pp_lcnet_v4_small",
            "model_size": "small",
            "num_params": 5_284_070,
            "num_classes": 18710,
            "charset": "ppocrv6",  # torchocr.charsets.load_charset
            "source": "PaddleOCR PP-OCRv6_small_rec, via scripts/convert_paddle_svtr.py",
            "license": "Apache-2.0",
            "languages": ["en", "fr", "de", "es", "it", "pt", "nl", "pl", "ch", "ja"],
            "_metrics": {
                "ICDAR2015-test-gt-quads": {"word_accuracy": 0.832, "char_error_rate": 0.0563},
                "TotalText-test-gt-quads": {"word_accuracy": 0.86, "char_error_rate": 0.0533},
                "FrenchAccents-synthetic": {"word_accuracy": 0.9955},
            },
            "_docs": (
                "Multilingual text-line recognizer (CTC, greedy decoding) trained by PaddleOCR, converted to PyTorch. "
                "One model reads Chinese, Japanese, English and 46 Latin-script languages with their accents "
                "(18708 characters). Word benchmarks: the alphanumeric care words of ICDAR-2015 and Total-Text test, "
                "cropped with crop_quads on their ground-truth quads, case-insensitive (same protocol as the CRNN "
                "weights). French accented words: 2000 words of a French word list printed in five fonts, case- and "
                "accent-sensitive (references/recognition/french_accents.py); a clean-print check, not scene text. "
                "PaddleOCR does not publish its training data, so overlap with these test sets cannot be ruled out. "
                "Lines are resized to 48 px high and squeezed to at most 320 px wide. "
                "Reproduce with references/recognition/evaluate.py."
            ),
        },
    )
    DEFAULT = PPOCR_V6


class SVTRLCNet_Medium_Weights(WeightsEnum):
    PPOCR_V6 = Weights(
        url=f"{BASE_URL}/svtr_lcnet_v4_medium_ppocr_v6-5a5a7b5a.pth",
        # PaddleOCR rec: BGR pixels, (x - 127.5) / 127.5, height 48.
        transforms=partial(RecognitionPreset, height=48, max_width=320, channel_order="bgr"),
        meta={
            "task": "recognition",
            "backbone": "pp_lcnet_v4_medium",
            "model_size": "medium",
            "num_params": 19_155_318,
            "num_classes": 18710,
            "charset": "ppocrv6",  # torchocr.charsets.load_charset
            "source": "PaddleOCR PP-OCRv6_medium_rec, via scripts/convert_paddle_svtr.py",
            "license": "Apache-2.0",
            "languages": ["en", "fr", "de", "es", "it", "pt", "nl", "pl", "ch", "ja"],
            "_metrics": {
                "ICDAR2015-test-gt-quads": {"word_accuracy": 0.8618, "char_error_rate": 0.0478},
                "TotalText-test-gt-quads": {"word_accuracy": 0.8781, "char_error_rate": 0.0467},
                "FrenchAccents-synthetic": {"word_accuracy": 0.9945},
            },
            "_docs": (
                "Multilingual text-line recognizer (CTC, greedy decoding) trained by PaddleOCR, converted to PyTorch. "
                "One model reads Chinese, Japanese, English and 46 Latin-script languages with their accents "
                "(18708 characters). Word benchmarks: the alphanumeric care words of ICDAR-2015 and Total-Text test, "
                "cropped with crop_quads on their ground-truth quads, case-insensitive (same protocol as the CRNN "
                "weights). French accented words: 2000 words of a French word list printed in five fonts, case- and "
                "accent-sensitive (references/recognition/french_accents.py); a clean-print check, not scene text. "
                "PaddleOCR does not publish its training data, so overlap with these test sets cannot be ruled out. "
                "Lines are resized to 48 px high and squeezed to at most 320 px wide. "
                "Reproduce with references/recognition/evaluate.py."
            ),
        },
    )
    DEFAULT = PPOCR_V6


_WEIGHTS_BY_SIZE: dict[str, type[WeightsEnum]] = {"small": SVTRLCNet_Small_Weights, "medium": SVTRLCNet_Medium_Weights}


@torch.fx.wrap
def _check_svtr_input(images: Tensor) -> None:
    if images.ndim != 4 or images.shape[1] != 3 or images.shape[2] != 48:
        raise ValueError(f"SVTRLCNet expects (B, 3, 48, W) text lines; got {tuple(images.shape)}.")


class _ConvBNSiLU(nn.Module):
    """1x1 convolution without bias -> BatchNorm -> SiLU (``conv`` / ``norm``)."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, 1, bias=False)
        self.norm = nn.BatchNorm2d(out_channels)

    def forward(self, x: Tensor) -> Tensor:
        return F.silu(self.norm(self.conv(x)))


class _Attention(nn.Module):
    def __init__(self, dim: int, num_heads: int, dropout: float) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.dropout = dropout
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: Tensor) -> Tensor:
        batch, length, dim = x.shape
        q, k, v = self.qkv(x).reshape(batch, length, 3, self.num_heads, dim // self.num_heads).permute(2, 0, 3, 1, 4)
        x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        return F.dropout(self.proj(x.transpose(1, 2).reshape(batch, length, dim)), self.dropout, self.training)


class _MLP(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden)
        self.fc2 = nn.Linear(hidden, dim)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: Tensor) -> Tensor:
        return self.dropout(self.fc2(self.dropout(F.silu(self.fc1(x)))))


class _TransformerBlock(nn.Module):
    """Pre-norm transformer block with global attention (``norm1``, ``mixer``, ``norm2``, ``mlp``)."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float, dropout: float) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.mixer = _Attention(dim, num_heads, dropout)
        self.norm2 = nn.LayerNorm(dim, eps=1e-5)
        self.mlp = _MLP(dim, int(dim * mlp_ratio), dropout)

    def forward(self, x: Tensor) -> Tensor:
        x = x + self.mixer(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class _LightSVTREncoder(nn.Module):
    """PaddleOCR's ``EncoderWithLightSVTR``: reduce channels, 1x7 depthwise context, transformer, skip.

    ``(B, C, 1, T)`` -> ``(B, dims, 1, T)``.
    """

    def __init__(
        self,
        in_channels: int,
        dims: int = 120,
        depth: int = 2,
        num_heads: int = 8,
        mlp_ratio: float = 2.0,
        local_kernel: int = 7,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.conv_reduce = _ConvBNSiLU(in_channels, dims)
        self.local_conv = nn.Sequential(
            nn.Conv2d(dims, dims, (1, local_kernel), padding=(0, local_kernel // 2), groups=dims, bias=False),
            nn.BatchNorm2d(dims),
            nn.SiLU(),
        )
        self.svtr_block = nn.ModuleList(
            _TransformerBlock(dims, num_heads, mlp_ratio, dropout) for _ in range(depth)
        )
        self.norm = nn.LayerNorm(dims, eps=1e-6)
        self.skip_conv = _ConvBNSiLU(in_channels, dims)

    def forward(self, x: Tensor) -> Tensor:
        skip = self.skip_conv(x)
        z = self.conv_reduce(x)
        z = z + self.local_conv(z)
        batch, channels, height, width = z.shape
        z = z.flatten(2).transpose(1, 2)  # (B, H*W, C)
        for block in self.svtr_block:
            z = block(z)
        z = self.norm(z).transpose(1, 2).reshape(batch, channels, height, width)
        return z + skip


class SVTRLCNet(nn.Module):
    """Text-line recognizer of PaddleOCR PP-OCRv6: PP-LCNetV4 CNN, light SVTR encoder, CTC classifier.

    A convolutional backbone turns a 48-pixel-high line into one feature column every 8 pixels; a
    two-layer transformer gives each column the context of the whole line; a linear layer scores every
    character of the charset (plus the CTC blank) at every column.

    Args:
        num_classes: Characters + CTC blank. Default: from ``weights``; required without them.
        model_size: ``"small"`` or ``"medium"`` backbone.
        weights: Pretrained weights (an enum member or its name). If the download fails, a warning is
            emitted and the model keeps its random initialization.
        progress: Show a download progress bar.

    Forward:
        ``(B, 3, 48, W)`` normalized BGR lines (see the weights' ``transforms``) ->
        ``(W // 8, B, num_classes)`` logits, the layout of :class:`CRNN` and torchocr's CTC decoders.

    State-dict layout mirrors PaddleOCR (``backbone``, ``neck`` = ``head.ctc_encoder.encoder``,
    ``head`` = ``head.ctc_head``) so ``scripts/convert_paddle_svtr.py`` is a rename and a transpose.
    """

    def __init__(
        self,
        num_classes: int | None = None,
        model_size: ModelSize = "small",
        weights: WeightsEnum | str | None = None,
        progress: bool = True,
    ) -> None:
        super().__init__()
        if isinstance(weights, str) and "." in weights:
            weights = get_weight(weights)  # "Cls.NAME" names the model size too
        if isinstance(weights, WeightsEnum):
            model_size = weights.meta["model_size"]
        if weights is not None:
            weights = _WEIGHTS_BY_SIZE[model_size].verify(weights)
            expected = weights.meta["num_classes"]
            if num_classes not in (None, expected):
                raise ValueError(f"{weights!r} has num_classes={expected}; got num_classes={num_classes}.")
            num_classes = expected
        if num_classes is None:
            raise ValueError("num_classes is required when no pretrained weights are given.")
        self.backbone = PPLCNetV4(model_size)
        dims, mlp_ratio = _NECK[model_size]
        self.neck = _LightSVTREncoder(self.backbone.out_channels, dims=dims, mlp_ratio=mlp_ratio)
        self.head = nn.Linear(dims, num_classes)
        if weights is not None:
            load_weights(self, weights, progress=progress)

    def forward(self, images: Tensor) -> Tensor:
        _check_svtr_input(images)
        features = self.neck(self.backbone(images))  # (B, dims, 1, T)
        logits = self.head(features.squeeze(2).transpose(1, 2))  # (B, T, num_classes)
        return logits.permute(1, 0, 2)


@register_model("svtr_lcnet_v4_small", weights=SVTRLCNet_Small_Weights)
def svtr_lcnet_v4_small(
    *, weights: SVTRLCNet_Small_Weights | str | None = None, num_classes: int | None = None, **kwargs: object
) -> SVTRLCNet:
    """PP-OCRv6 small line recognizer; see :class:`SVTRLCNet_Small_Weights`."""
    return SVTRLCNet(num_classes=num_classes, model_size="small", weights=weights, **kwargs)


@register_model("svtr_lcnet_v4_medium", weights=SVTRLCNet_Medium_Weights)
def svtr_lcnet_v4_medium(
    *, weights: SVTRLCNet_Medium_Weights | str | None = None, num_classes: int | None = None, **kwargs: object
) -> SVTRLCNet:
    """PP-OCRv6 medium line recognizer; see :class:`SVTRLCNet_Medium_Weights`."""
    return SVTRLCNet(num_classes=num_classes, model_size="medium", weights=weights, **kwargs)
