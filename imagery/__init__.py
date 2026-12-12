"""Georeferenced imagery ingestion, discovery, preview, and safe file management."""

# Public module identities remain stable across physical categorization.
from pathlib import Path as _LayoutPath

_layout_root = _LayoutPath(__file__).resolve().parent
_layout_categories = (
    'acquisition',
    'fusion',
    'lidar_sources',
    'machine_learning',
    'raster',
    'remote_sensing',
    'sensor_physics',
)
__path__.extend(str(_layout_root / part) for part in _layout_categories)
del _LayoutPath, _layout_root, _layout_categories
