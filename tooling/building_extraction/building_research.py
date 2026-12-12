"""Train/adapt or compare building models against a frozen study definition."""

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
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("train", "compare", "ensemble"))
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+")
    parser.add_argument(
        "--initial-model", default="whu-unetplusplus-efficientnet-b4"
    )
    parser.add_argument("--mode", choices=("head", "decoder"), default="head")
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--install-as")
    parser.add_argument("--enhanced-training", action="store_true")
    parser.add_argument(
        "--objective", choices=("standard", "hard_examples"), default="standard"
    )
    parser.add_argument("--max-samples", type=int, default=256)
    parser.add_argument("--cache-mb", type=int, default=2048)
    parser.add_argument("--early-stop-patience", type=int, default=5)
    parser.add_argument("--validation-only", action="store_true")
    parser.add_argument(
        "--evaluate-holdout",
        action="store_true",
        help="Explicitly evaluate the ensemble's frozen holdout",
    )
    parser.add_argument(
        "--augmentation",
        choices=("none", "flips", "multiscale"),
        default="none",
        help="Comparison inference mode",
    )
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    if args.offline:
        from tooling.building_benchmark import deny_network

        deny_network()
    if args.operation == "train":
        from geospatial_vision.building_training import train_model

        result = train_model(
            args.dataset,
            {
                "initial_model_id": args.initial_model,
                "mode": args.mode,
                "epochs": args.epochs,
                "learning_rate": args.learning_rate,
                "batch_size": args.batch_size,
                "device": args.device,
                "enhanced_training": args.enhanced_training,
                "objective": args.objective,
                "max_samples": args.max_samples,
                "cache_mb": args.cache_mb,
                "early_stop_patience": args.early_stop_patience,
            },
            args.output,
            progress=lambda value: print(
                "training_progress", round(value, 3), flush=True
            )
            if value > 0.3
            else None,
        )
        if args.install_as:
            from geospatial_vision.building_research_store import install_training_model

            result["installed"] = install_training_model(
                args.output, args.install_as
            )
        print(json.dumps(result, indent=2))
    elif args.operation == "ensemble":
        from geospatial_vision.building_ensemble_study import compare_ensemble

        if not args.models or len(args.models) != 2:
            raise SystemExit("Ensemble requires two distinct --models.")
        result = compare_ensemble(
            args.dataset,
            args.models,
            args.output,
            augmentation=args.augmentation,
            evaluate_test=args.evaluate_holdout and not args.validation_only,
            progress=lambda value: print(
                "ensemble_progress", round(value, 3), flush=True
            ),
        )
        print(
            json.dumps(
                {
                    "selection": result["selection"],
                    "deployment_parameters": result["deployment_parameters"],
                    "qualification": result["holdout"]["qualification"]
                    if result["holdout"]
                    else None,
                },
                indent=2,
            )
        )
    else:
        from geospatial_vision.building_study import compare_models

        if not args.models:
            raise SystemExit("Choose two or more --models.")
        result = compare_models(
            args.dataset,
            args.models,
            args.output,
            evaluate_test=not args.validation_only,
            augmentation=args.augmentation,
            progress=lambda value: print(
                "comparison_progress", round(value, 3), flush=True
            ),
        )
        print(
            json.dumps(
                {
                    "selection": result["selection"],
                    "test": {
                        key: value["aggregate"]
                        for key, value in result["test"].items()
                    },
                },
                indent=2,
            )
        )


if __name__ == "__main__":
    main()
