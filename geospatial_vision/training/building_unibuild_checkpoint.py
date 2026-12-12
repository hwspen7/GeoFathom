"""Restricted UniBuild checkpoint loader for published NumPy scalar metadata.

The explicit allowlist is scoped to one local load, not the process. Never
retry with unrestricted pickle or dynamically import checkpoint globals.
"""

from collections.abc import Mapping

import numpy as np


def load_unibuild_state(checkpoint):
    import torch
    # NumPy 2 changed the serialized module name; the known checkpoint uses
    # the historical spelling. Accept only the two exact scalar aliases.
    if int(np.__version__.split(".", 1)[0]) >= 2:
        from numpy._core.multiarray import scalar
    else:
        from numpy.core.multiarray import scalar
    numeric = (
        np.bool_,
        np.int8,
        np.int16,
        np.int32,
        np.int64,
        np.uint8,
        np.uint16,
        np.uint32,
        np.uint64,
        np.float16,
        np.float32,
        np.float64,
    )
    allowed = [
        (scalar, "numpy.core.multiarray.scalar"),
        (scalar, "numpy._core.multiarray.scalar"),
        np.dtype,
        *{type(np.dtype(t)) for t in numeric},
    ]
    with torch.serialization.safe_globals(allowed):
        data = torch.load(
            str(checkpoint), map_location="cpu", weights_only=True
        )
    if not isinstance(data, Mapping):
        raise ValueError("UniBuild checkpoint must contain a state mapping.")
    state = data.get("state_dict", data)
    if (
        not isinstance(state, Mapping)
        or not state
        or any(
            not isinstance(key, str) or not isinstance(value, torch.Tensor)
            for key, value in state.items()
        )
    ):
        raise ValueError("UniBuild requires a nonempty tensor-only state_dict.")
    return state
