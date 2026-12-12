"""Georeferenced mask prediction and raster-to-vector tracing."""

# Native ORT may initialize its telemetry provider at import time, before
# session-level disable_telemetry_events() can take effect. Keep local model
# execution offline with respect to runtime usage reporting from startup.
import os as _os

_os.environ["ORT_DISABLE_TELEMETRY"] = "1"

# Public module identities remain stable across physical categorization.
from pathlib import Path as _LayoutPath

_layout_root = _LayoutPath(__file__).resolve().parent
_layout_categories = (
    'datasets',
    'evaluation',
    'inference',
    'integration',
    'models',
    'pipelines',
    'reconstruction',
    'training',
)
__path__.extend(str(_layout_root / part) for part in _layout_categories)
del _LayoutPath, _layout_root, _layout_categories
