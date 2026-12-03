"""Convert a PaddleOCR PP-OCRv6 text-line recognizer (.pdparams) to a torchocr SVTRLCNet .pth.

Build-time utility, not part of the runtime package. Targets ``PP-OCRv6_small_rec`` and
``PP-OCRv6_medium_rec``, released by PaddlePaddle under Apache-2.0::

    https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv6_small_rec_pretrained.pdparams
    https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/PP-OCRv6_medium_rec_pretrained.pdparams

Only the CTC branch is kept: the training checkpoint also holds an attention decoder (``head.gtc_head``,
``head.before_gtc``) that PaddleOCR uses as a training-time guide and never runs at inference.

Usage:
    python scripts/convert_paddle_svtr.py --model-size small \\
        --paddle-weights PP-OCRv6_small_rec_pretrained.pdparams --output svtr_lcnet_v4_small_ppocr_v6.pth

Conversion recipe derived from PaddleOCR2Pytorch (Apache-2.0); see ``CREDITS.md``.
"""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import numpy as np
import torch
from _pdparams import load_paddle_state

from torchocr.models.hub import zero_subnormals_
from torchocr.models.svtr import SVTRLCNet

_PREFIXES = {"backbone.": "backbone.", "head.ctc_encoder.encoder.": "neck.", "head.ctc_head.fc.": "head."}
_TRAINING_ONLY = ("head.gtc_head.", "head.before_gtc.")


def remap(paddle_state: dict[str, np.ndarray]) -> dict[str, torch.Tensor]:
    """Paddle names -> :class:`SVTRLCNet` names; BatchNorm statistics renamed, Linear weights transposed."""
    state = {}
    for key, array in paddle_state.items():
        if key.startswith(_TRAINING_ONLY):
            continue
        prefix = next((p for p in _PREFIXES if key.startswith(p)), None)
        if prefix is None:
            raise KeyError(f"Unexpected parameter {key!r} in the checkpoint.")
        name = _PREFIXES[prefix] + key.removeprefix(prefix)
        name = name.replace("._mean", ".running_mean").replace("._variance", ".running_var")
        tensor = torch.from_numpy(np.ascontiguousarray(array)).float()
        # Paddle stores Linear weights as (in, out), PyTorch as (out, in); no other parameter is 2-D.
        state[name] = tensor.T.contiguous() if tensor.ndim == 2 else tensor
    return state


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--model-size", choices=["small", "medium"], required=True)
    parser.add_argument("--paddle-weights", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    state = remap(load_paddle_state(args.paddle_weights))
    model = SVTRLCNet(num_classes=state["head.weight"].shape[0], model_size=args.model_size)
    state.update({k: v for k, v in model.state_dict().items() if k.endswith("num_batches_tracked")})
    model.load_state_dict(state)  # strict: every name and shape must match
    zeroed = zero_subnormals_(model)

    torch.save(model.state_dict(), args.output)
    digest = hashlib.sha256(args.output.read_bytes()).hexdigest()
    final = args.output.with_name(f"{args.output.stem}-{digest[:8]}{args.output.suffix}")
    args.output.rename(final)
    print(f"Wrote {final} ({sum(p.numel() for p in model.parameters()):,} parameters, {zeroed} subnormals zeroed)")


if __name__ == "__main__":
    main()
