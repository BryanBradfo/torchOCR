"""Read PaddlePaddle ``.pdparams`` checkpoints without installing Paddle.

A ``.pdparams`` file is a pickle of numpy arrays. It is read here with an unpickler that only
resolves numpy's array constructors, so a tampered file cannot run code.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np

# The only globals a .pdparams pickle references.
_ALLOWED_GLOBALS = {
    ("numpy.core.multiarray", "_reconstruct"),
    ("numpy._core.multiarray", "_reconstruct"),
    ("numpy", "ndarray"),
    ("numpy", "dtype"),
    # Protocol-2 pickles (PaddleOCR 2.0 checkpoints) store array bytes as text re-encoded with it.
    ("_codecs", "encode"),
}


class _NumpyOnlyUnpickler(pickle.Unpickler):
    def find_class(self, module: str, name: str) -> object:
        if (module, name) not in _ALLOWED_GLOBALS:
            raise pickle.UnpicklingError(f"Refusing to load {module}.{name} from a .pdparams file.")
        return super().find_class(module, name)


def load_paddle_state(weights_path: Path) -> dict[str, np.ndarray]:
    """The arrays of a ``.pdparams`` checkpoint, keyed by Paddle parameter name."""
    if not weights_path.is_file():
        sys.exit(f"ERROR: {weights_path} does not exist.")
    with open(weights_path, "rb") as f:
        state = _NumpyOnlyUnpickler(f).load()
    # Paddle also stores a name-mapping dict ("StructuredToParameterName@@"); keep arrays only.
    return {k: v for k, v in state.items() if isinstance(v, np.ndarray)}
