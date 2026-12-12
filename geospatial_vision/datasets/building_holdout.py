"""Frozen external-model holdout protocol. No test-label model selection."""

import json
from pathlib import Path
from imagery.store import file_sha256
from .building_dataset import canonical_sha

SCHEMA = "geofathom-external-holdout"
MODELS = ("unibuild", "pix2poly", "sampolybuild")
# Fixed operating points from the completed validation experiments.
MODES = {
    "baseline": {
        "name": "baseline",
        "kind": "semantic",
        "probability_threshold": 0.35,
        "instance_mode": "adaptive",
        "seed_distance": 6,
    },
    "fast": {
        "name": "unibuild",
        "kind": "semantic",
        "baseline_weight": 0.0,
        "probability_threshold": 0.5,
        "instance_mode": "graph",
        "seed_distance": 6,
    },
    "precision": {
        "name": "pix2poly",
        "kind": "native_instances",
        "support": None,
    },
    "sam": {
        "name": "sampolybuild",
        "kind": "native_instances",
        "support": None,
    },
    "research": {
        "name": "corroborated",
        "kind": "corroborated_additive",
        "primary": "pix2poly",
        "secondary": "sampolybuild",
        "semantic": "unibuild",
        "agreement": 0.6,
        "support": 0.7,
    },
    "legacy_consensus": {
        "name": "consensus",
        "kind": "consensus",
        "primary": "pix2poly",
        "secondary": "sampolybuild",
        "semantic": "unibuild",
        "agreement": 0.5,
        "support": 0.5,
    },
    "shape_candidate": {
        "name": "refined_corroboration",
        "kind": "refined_corroboration",
        "primary": "pix2poly",
        "secondary": "sampolybuild",
        "semantic": "unibuild",
        "agreement": 0.6,
        "support": 0.7,
    },
}
REPO = Path(__file__).resolve().parents[2]
FILES = (
    "geospatial_vision/datasets/building_holdout.py",
    "tooling/building_extraction/building_external_predict.py",
    "tooling/building_extraction/building_external_study.py",
    "tooling/building_extraction/building_holdout.py",
    "tooling/building_extraction/building_sam_worker.py",
    "geospatial_vision/models/building_external.py",
    "geospatial_vision/reconstruction/building_pix2poly.py",
    "geospatial_vision/datasets/building_study_cache.py",
    "geospatial_vision/training/building_unibuild_checkpoint.py",
    "geospatial_vision/pipelines/building_study.py",
    "geospatial_vision/models/building_prediction.py",
    "geospatial_vision/models/building_ensemble_study.py",
    "geospatial_vision/evaluation/building_qualification.py",
    "geospatial_vision/reconstruction/building_instances.py",
    "geospatial_vision/reconstruction/building_graph.py",
    "geospatial_vision/reconstruction/building_seeds.py",
    "geospatial_vision/evaluation/building_evaluate.py",
    "geospatial_vision/evaluation/building_reliability.py",
    "geospatial_vision/evaluation/building_disagreement.py",
    "geospatial_vision/integration/building_router.py",
    "geospatial_vision/evaluation/building_object_risk.py",
    "geospatial_vision/reconstruction/building_outline.py",
    "geospatial_vision/reconstruction/building_shape_consensus.py",
)


def code_hash():
    return canonical_sha({p: file_sha256(REPO / p) for p in FILES})


def runtime_settings(settings):
    # Match inference options and installed versions; exclude phase and code
    # hashes, which the protocol independently binds to the current sources.
    keys = (
        "device",
        "torch",
        "dependencies",
        "seed",
        "tile_size",
        "stride",
        "sam_score_threshold",
        "sam_execution",
        "pix_variant",
        "encoder_cache",
        "checkpoint_loading",
        "checkpoint_metadata_policy",
        "source_validity_policy",
        "seed_policy",
        "sam_batch_size",
        "sam_serialization",
        "sam_batch_isolation",
    )
    return {k: settings.get(k) for k in keys}


def source_audit(dataset, audit):
    """Operator evidence, never infer independent pretraining from split names."""
    rows = [r for r in dataset["samples"] if r["split"] == "test"]
    groups = {r["group"] for r in rows}
    if audit is None:
        return {
            "status": "unverified_training_overlap",
            "groups": len(groups),
            "evidence": None,
        }
    if audit.get("dataset_fingerprint") != dataset["fingerprint"]:
        raise ValueError("Source audit belongs to a different dataset.")
    evidence = audit.get("groups", {})
    if set(evidence) != groups:
        raise ValueError("Audit must account for every test source group.")
    for name, item in evidence.items():
        for key in (
            "source",
            "acquisition",
            "label_source",
            "license",
            "training_overlap_review",
        ):
            if not isinstance(item.get(key), str) or not item[key].strip():
                raise ValueError("Incomplete holdout provenance for " + name)
        if item.get("status") not in (
            "reviewed_disjoint",
            "overlap_possible",
            "unknown",
        ):
            raise ValueError("Use explicit source overlap status.")
    status = (
        "operator_reviewed_disjoint_not_independently_verified"
        if all(v["status"] == "reviewed_disjoint" for v in evidence.values())
        else "unverified_training_overlap"
    )
    return {"status": status, "groups": len(groups), "evidence": audit}


def check_development_isolation(dataset, validation):
    """Reject reused source/region identities and known acquisition hashes across manifests."""
    dev = [r for r in validation["samples"] if r["split"] != "test"]
    test = [r for r in dataset["samples"] if r["split"] == "test"]
    for key in ("group", "region"):
        if {r[key] for r in dev} & {r[key] for r in test}:
            raise ValueError("Holdout repeats development " + key + ".")

    def hashes(rows):
        return {
            r[key]
            for r in rows
            for key in ("image_sha256", "source_image_sha256")
            if r.get(key)
        }

    if hashes(dev) & hashes(test):
        raise ValueError(
            "Holdout repeats development imagery or source acquisition."
        )


def seal(dataset, baseline, manifests, audit=None):
    if (
        set(manifests) != set(MODELS)
        or len(baseline) != 2
        or baseline[0] == baseline[1]
    ):
        raise ValueError(
            "Freeze exactly two baseline members and three external models."
        )
    plan = {
        "schema": SCHEMA,
        "dataset_fingerprint": dataset["fingerprint"],
        "code_sha256": code_hash(),
        "baseline_models": baseline,
        "models": {
            n: {
                "identity": manifests[n]["model"],
                "runtime": runtime_settings(manifests[n]["settings"]),
                "validation_receipt": manifests[n]["sha256"],
            }
            for n in MODELS
        },
        "modes": MODES,
        "source_audit": source_audit(dataset, audit),
        "test_used_for_selection": False,
    }
    plan["sha256"] = canonical_sha(plan)
    return plan


def read_protocol(path, dataset):
    p = json.loads(Path(path).read_text(encoding="utf-8"))
    if (
        p.get("schema") != SCHEMA
        or p.get("sha256")
        != canonical_sha({k: v for k, v in p.items() if k != "sha256"})
        or p.get("dataset_fingerprint") != dataset["fingerprint"]
        or p.get("code_sha256") != code_hash()
        or p.get("modes") != MODES
        or set(p.get("models", {})) != set(MODELS)
        or p.get("test_used_for_selection") is not False
    ):
        raise ValueError(
            "Frozen holdout protocol mismatch; do not change it after evaluation."
        )
    return p


def check_model(protocol, identity, settings):
    model = protocol["models"][identity["name"]]
    if model["identity"] != identity or model["runtime"] != runtime_settings(
        settings
    ):
        raise ValueError(
            "Holdout model/runtime differs from the frozen protocol."
        )


def check_prospective_isolation(dataset, used_datasets):
    """All rows of prior research manifests are already exposed, including tests.

    This is a conservative identity check, not a geographic proof against
    aliases, undetected overlapping acquisitions or foundation pretraining.
    """
    test = [r for r in dataset["samples"] if r["split"] == "test"]
    if not test or not used_datasets:
        raise ValueError(
            "Require prospective test rows and prior research manifests."
        )

    def hashes(rows):
        return {
            r[k]
            for r in rows
            for k in ("image_sha256", "source_image_sha256")
            if r.get(k)
        }

    for used in used_datasets:
        previous = used["samples"]
        for key in ("region", "group"):
            a = {str(r[key]).strip().casefold() for r in test}
            b = {str(r[key]).strip().casefold() for r in previous}
            if a & b:
                raise ValueError(
                    "Prospective test repeats previously exposed "
                    + key
                    + ": "
                    + ", ".join(sorted(a & b))
                )
        if hashes(test) & hashes(previous):
            raise ValueError(
                "Prospective test repeats previously exposed imagery."
            )
    return {
        "prior_fingerprints": [x["fingerprint"] for x in used_datasets],
        "all_prior_splits_excluded": True,
        "identity_checks_passed": True,
        "physical_nonoverlap_independently_verified": False,
    }
