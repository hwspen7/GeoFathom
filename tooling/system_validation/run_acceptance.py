"""File-backed pytest entry point; safe with Windows multiprocessing spawn."""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import multiprocessing
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


def main():
    import os
    import pytest
    from core.cuda_environment import prepare_native_cuda

    os.chdir(ROOT)
    prepare_native_cuda()
    # GPU sessions preload ONNX libraries themselves. CPU-only acceptance does
    # not require ONNX Runtime or CUDA to be installed.
    return pytest.main(sys.argv[1:] or ["-q", "-rs"])


if __name__ == "__main__":
    multiprocessing.freeze_support()
    raise SystemExit(main())
