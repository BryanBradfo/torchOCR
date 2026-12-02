"""scripts/_pdparams.py: read Paddle checkpoints without Paddle, and refuse anything but arrays."""

import importlib.util
import os
import pickle
from pathlib import Path

import numpy as np
import pytest

_spec = importlib.util.spec_from_file_location(
    "_pdparams", Path(__file__).parents[1] / "scripts" / "_pdparams.py"
)
_pdparams = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_pdparams)


@pytest.mark.parametrize("protocol", [2, 4])  # 2: PaddleOCR 2.0 checkpoints; 4: recent ones
def test_reads_arrays_and_drops_the_name_table(tmp_path, protocol):
    weights = {"conv.w": np.arange(6, dtype=np.float32).reshape(2, 3), "bn._mean": np.zeros(2)}
    path = tmp_path / "model.pdparams"
    path.write_bytes(
        pickle.dumps({**weights, "StructuredToParameterName@@": {"conv.w": "conv_0.w_0"}}, protocol=protocol)
    )
    state = _pdparams.load_paddle_state(path)
    assert state.keys() == weights.keys()
    for name, array in weights.items():
        np.testing.assert_array_equal(state[name], array)


class _RunsCode:
    def __reduce__(self):
        return os.system, ("echo pwned",)


def test_refuses_a_pickle_that_would_run_code(tmp_path):
    path = tmp_path / "evil.pdparams"
    path.write_bytes(pickle.dumps({"w": _RunsCode()}))
    with pytest.raises(pickle.UnpicklingError, match="Refusing"):
        _pdparams.load_paddle_state(path)
