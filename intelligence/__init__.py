"""GeoFathom intelligence components."""

# Public module identities remain stable across physical categorization.
from pathlib import Path as _LayoutPath

_layout_root = _LayoutPath(__file__).resolve().parent
_layout_categories = (
    'agents',
    'data_sources',
    'evidence',
    'execution',
    'integration',
    'planning',
    'scientific_methods',
    'visualization',
)
__path__.extend(str(_layout_root / part) for part in _layout_categories)
del _LayoutPath, _layout_root, _layout_categories
