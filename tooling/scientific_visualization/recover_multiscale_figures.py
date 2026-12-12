"""Requalify the two real SST tools on a wider observed grid, then resume figures."""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import argparse
import os
from pathlib import Path
import httpx
from intelligence.research_plan import research_software
from tooling.research_public_specialty import fusion_cases
from tooling.research_public_temporal import oisst_temporal_cases
from tooling.research_real_campaign import execute_case, validate_cases, aggregate, save
from tooling.qualify_real_figure_library import qualify, verified_prior


def recover(previous, output):
    previous = previous.resolve()
    output = output.resolve()
    if output.exists():
        raise ValueError("Recovery output must be new")
    figure_dir = previous / "complete-figure-qualification"
    budget = 8 * 1024**3
    old, _ = verified_prior(
        figure_dir, sorted(previous.glob("*/research.zip")), budget
    )
    missing = {k for k, r in old.items() if r["status"] != "PASS"}
    supported = {
        "atlas_fusion_estimate_multiscale",
        "atlas_fusion_uncertainty_multiscale",
        "atlas_forecast_multiscale",
        "atlas_forecast_uncertainty_multiscale",
    }
    if not missing or not missing <= supported:
        raise ValueError(
            "This targeted recovery requires the outstanding SST multiscale products"
        )
    token = os.environ["GEOFATHOM_MODEL_ADMIN_TOKEN"]
    identity = research_software()
    output.mkdir(parents=True)
    done = []
    with httpx.Client(
        base_url="http://127.0.0.1:8000",
        headers={"X-GeoFathom-Admin-Token": token},
        timeout=httpx.Timeout(1800, connect=30),
    ) as client:
        targets = {old[k]["tool"] for k in missing}
        cases = []
        if "sensor_fusion" in targets:
            cases.extend(
                fusion_cases(
                    client, output / "public-sources" / "fusion", identity
                )
            )
        if "raster_forecast" in targets:
            cases.extend(
                oisst_temporal_cases(
                    client,
                    output / "public-sources" / "temporal",
                    identity,
                    {"raster_forecast"},
                )
            )
        validate_cases(cases)
        save(
            output / "campaign-manifest.json",
            {
                "software": identity,
                "cases": cases,
                "purpose": "SST multiscale recovery",
            },
        )
        for case in cases:
            result = execute_case(
                client, case, Path.cwd(), output / case["name"], identity
            )
            done.append((case["name"], result))
        summary = aggregate(done)
        save(output / "coverage.json", summary)
        if any(
            r["status"] != "PASS"
            for r in summary["coverage"]
            if r["tool"] in targets
        ):
            raise ValueError(
                "Targeted science execution failed; original figure coverage unchanged"
            )
    # Original source collections and figure files remain in place. Only the
    # failed recipes are rendered; all retained passes are verified again.
    return qualify(
        previous, figure_dir, budget, additional_campaigns=[output], resume=True
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--previous", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    return recover(a.previous, a.output)


if __name__ == "__main__":
    raise SystemExit(main())
