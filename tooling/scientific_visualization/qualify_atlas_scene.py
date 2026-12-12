"""Generate the actual offline renderer output for browser qualification."""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import argparse
from pathlib import Path
import numpy as np
from intelligence.research_atlas_collection import Layer
from intelligence.research_atlas_scene import render_scene


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    y, x = np.indices((35, 41), dtype=float)
    a = 30 + 20 * np.sin(x / 8) * np.cos(y / 9) + 2 * y
    a[13:17, 16:20] = np.nan
    g = {
        "shape": list(a.shape),
        "affine": [10.0, 0.0, 500000.0, 0.0, -10.0, 2700000.0, 0.0, 0.0, 1.0],
        "crs": "EPSG:32650",
    }
    src = {"fixture": "deterministic native browser fixture"}
    z = Layer(a, g, "Elevation", "m", src)
    opt = Layer(
        np.where(np.isfinite(a), 0.1 + 0.01 * x, np.nan),
        g,
        "Optical index",
        "index",
        src,
    )
    html, _ = render_scene(z, opt)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_bytes(html)


if __name__ == "__main__":
    main()
