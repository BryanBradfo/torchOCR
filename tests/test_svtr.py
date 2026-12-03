"""SVTRLCNet (PP-OCRv6 recognizer): shape contract, PP-LCNetV4 backbone and the PaddleOCR converter."""

import sys
from pathlib import Path

import numpy as np
import pytest
import torch

from torchocr.models import SVTRLCNet
from torchocr.models.backbones import PPLCNetV4

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "scripts"))

from convert_paddle_svtr import remap  # noqa: E402


@pytest.mark.parametrize("model_size, channels", [("small", 384), ("medium", 768)])
def test_backbone_keeps_one_column_every_8_pixels(model_size, channels):
    features = PPLCNetV4(model_size).eval()(torch.randn(2, 3, 48, 200))
    assert features.shape == (2, channels, 1, 25)


def test_output_is_time_major_logits_and_input_must_be_48_high():
    model = SVTRLCNet(num_classes=97).eval()
    assert model(torch.randn(3, 3, 48, 320)).shape == (40, 3, 97)
    with pytest.raises(ValueError, match=r"\(B, 3, 48, W\)"):
        model(torch.randn(3, 3, 32, 320))


def _as_paddle(state: dict[str, torch.Tensor]) -> dict[str, np.ndarray]:
    """What PaddleOCR saves for the same weights: its names, (in, out) Linear weights, training heads."""
    paddle = {}
    for name, tensor in state.items():
        if name.endswith("num_batches_tracked"):
            continue
        name = name.replace(".running_mean", "._mean").replace(".running_var", "._variance")
        if name.startswith("neck."):
            name = "head.ctc_encoder.encoder." + name.removeprefix("neck.")
        elif name.startswith("head."):
            name = "head.ctc_head.fc." + name.removeprefix("head.")
        array = tensor.numpy()
        paddle[name] = array.T.copy() if array.ndim == 2 else array.copy()
    paddle["head.gtc_head.embedding.weight"] = np.zeros((4, 8), np.float32)
    paddle["head.before_gtc.0.fc.weight"] = np.zeros((8, 8), np.float32)
    return paddle


def test_converter_round_trips_a_paddle_checkpoint():
    torch.manual_seed(0)
    original = SVTRLCNet(num_classes=97).eval()
    for module in original.modules():  # non-trivial BatchNorm statistics
        if isinstance(module, torch.nn.BatchNorm2d):
            module.running_mean.uniform_(-1, 1)
            module.running_var.uniform_(0.5, 2)
    state = remap(_as_paddle(original.state_dict()))
    assert not any(k.startswith(("head.gtc", "head.before_gtc")) for k in state)

    converted = SVTRLCNet(num_classes=97).eval()
    state.update({k: v for k, v in converted.state_dict().items() if k.endswith("num_batches_tracked")})
    converted.load_state_dict(state)  # strict
    lines = torch.randn(2, 3, 48, 160)
    assert torch.equal(converted(lines), original(lines))


def test_converter_rejects_unknown_parameters():
    with pytest.raises(KeyError, match="neck.extra"):
        remap({"neck.extra": np.zeros(3, np.float32)})
