"""Private single-batch SAMPolyBuild inference worker.

A new interpreter isolates upstream MMEngine registries, visualizers and
Lightning state. The parent never reuses a runner or patches upstream files.
"""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import argparse
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from imagery.store import file_sha256
from geospatial_vision.building_dataset import canonical_sha
from geospatial_vision.building_external import upstream_identity
from tooling.building_raw_candidate_adapter import raw_sam_predict as sam_predict, safe_load


def run(request, response, root, checkpoint, authorized):
    import numpy as np
    import torch

    request = Path(request).resolve()
    response = Path(response).resolve()
    root = Path(root).resolve()
    checkpoint = Path(checkpoint).resolve()
    job = json.loads(request.read_text(encoding="utf-8"))
    if job.get("sha256") != canonical_sha(
        {k: v for k, v in job.items() if k != "sha256"}
    ):
        raise ValueError("Invalid SAM batch request hash.")
    rows = job["rows"]
    policy = job.get("inference_policy")
    if "profile_cuda" in job and type(job["profile_cuda"]) is not bool:
        raise ValueError("Invalid CUDA measurement request.")
    if policy is not None and (
        set(policy) != {"name", "max_instances"}
        or policy["name"] != "urban-tiled-v1"
        or type(policy["max_instances"]) is not int
        or not 100 <= policy["max_instances"] <= 1000
    ):
        raise ValueError("Unexpected SAM inference policy.")
    if (
        not 1 <= len(rows) <= 16
        or len({r["index"] for r in rows}) != len(rows)
        or any(
            type(r["index"]) is not int or not 0 <= r["index"] < 1000
            for r in rows
        )
        or job["score_threshold"] != (0.1 if policy else 0.3)
        or type(job["seed"]) is not int
    ):
        raise ValueError("Unexpected SAM batch request.")
    identity = upstream_identity(
        "sampolybuild", root, checkpoint, authorized=authorized
    )
    if identity != job["model"]:
        raise ValueError(
            "SAM worker checkpoint or upstream differs from parent."
        )
    for row in rows:
        source = Path(row["paths"]["image"])
        if (
            not source.is_absolute()
            or file_sha256(source) != row["image_sha256"]
        ):
            raise ValueError("SAM worker source image hash differs.")
    if not torch.cuda.is_available():
        raise ValueError("SAM CUDA worker requires CUDA.")
    safe_load(torch)
    torch.manual_seed(job["seed"])
    np.random.seed(job["seed"])
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.cuda.reset_peak_memory_stats()
    old = Path.cwd()
    sys.path.insert(0, str(root))
    os.chdir(root)
    try:
        # Only this worker uses the temporary visualizer and evaluator state.
        options = {"max_instances": policy["max_instances"]} if policy else {}
        if job.get("profile_cuda"):
            from geospatial_vision.building_cuda_evidence import measure_cuda

            predictions, gpu_evidence = measure_cuda(
                lambda: sam_predict(
                    checkpoint,
                    root,
                    rows,
                    request.parent,
                    job["score_threshold"],
                    **options,
                )
            )
        else:
            predictions = sam_predict(
                checkpoint,
                root,
                rows,
                request.parent,
                job["score_threshold"],
                **options,
            )
            gpu_evidence = None
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() / 1024**2
    finally:
        os.chdir(old)
        sys.path.remove(str(root))
    if set(predictions) != {r["index"] for r in rows}:
        raise ValueError("Incomplete SAM worker predictions.")
    result = {
        "request_sha256": job["sha256"],
        "predictions": {str(k): v for k, v in predictions.items()},
        "peak_torch_allocated_mib": peak,
    }
    if gpu_evidence is not None:
        result["gpu_evidence"] = gpu_evidence
    result["sha256"] = canonical_sha(result)
    with response.open("x", encoding="utf-8") as stream:
        json.dump(result, stream, allow_nan=False)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("request", "response", "upstream", "checkpoint"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--authorized", action="store_true")
    a = p.parse_args()
    run(a.request, a.response, a.upstream, a.checkpoint, a.authorized)
