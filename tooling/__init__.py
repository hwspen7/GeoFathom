"""GeoFathom categorized modules."""

# Public module identities remain stable across physical categorization.
from pathlib import Path as _LayoutPath

_layout_root = _LayoutPath(__file__).resolve().parent
_layout_categories = (
    'building_extraction',
    'compute_validation',
    'launchers',
    'remote_sensing',
    'repository_management',
    'research_automation',
    'scientific_validation',
    'scientific_visualization',
    'system_validation',
)
__path__.extend(str(_layout_root / part) for part in _layout_categories)
del _LayoutPath, _layout_root, _layout_categories


def repository_script_path(name):
    """Resolve a unique categorized script or data filename."""
    from pathlib import Path

    if Path(name).name != name:
        raise ValueError('Expected a script filename')
    matches = [
        Path(folder) / name
        for folder in __path__
        if (Path(folder) / name).is_file()
    ]
    if len(matches) != 1:
        raise FileNotFoundError(name)
    return matches[0]
