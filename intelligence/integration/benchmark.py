"""Explicit, small real-API benchmark for geographic intent parsing.

Use: python -m intelligence.benchmark --profile default --max-cases 6
This program consumes your provider's API quota. Never schedule it in CI.
The prompts are synthetic and contain no project data or credentials.
"""

import argparse
import asyncio
import json
import time
from dataclasses import dataclass
from typing import Literal

import httpx

from core.config import get_settings
from .llm import get_provider
from .catalog import model_spec, provider_for_spec


@dataclass(frozen=True)
class Case:
    message: str
    action: Literal["locate", "discover"]
    expected_name: str = ""


CASES = (
    Case(
        "Locate Shanghai Hongqiao International Airport.", "locate", "Hongqiao"
    ),
    Case(
        "\u8bf7\u5e2e\u6211\u6d4b\u91cf\u9752\u5c9b\u4e94\u56db\u5e7f\u573a\u7684\u5360\u5730\u9762\u79ef",
        "locate",
        "\u4e94\u56db",
    ),
    Case(
        "Find all buildings larger than 5,000 square meters in the current map view.",
        "discover",
    ),
    Case(
        "\u5bfb\u627e\u8fd9\u7247\u5730\u56fe\u4e0a\u6240\u6709\u9762\u79ef\u5927\u4e8e2\u516c\u9877\u7684\u6c34\u57df",
        "discover",
    ),
    Case(
        "Find Beijing Capital International Airport's mapped boundary.",
        "locate",
        "Beijing",
    ),
    Case(
        "\u5bfb\u627e\u8ddd\u79bb\u9053\u8def500\u7c73\u4ee5\u5185\u7684\u5de5\u4e1a\u5efa\u7b51",
        "discover",
    ),
)


def _matches(case: Case, result: dict) -> bool:
    if result["action"] != case.action:
        return False
    if not case.expected_name:
        return bool(result["query"])
    return case.expected_name.casefold() in result["query"].casefold()


async def evaluate(
    profile: Literal["default", "analysis"],
    max_cases: int = 6,
    model_id: str | None = None,
) -> dict:
    """Run a fixed, non-private suite and return numeric correctness evidence."""
    if not 1 <= max_cases <= len(CASES):
        raise ValueError("max_cases must be between 1 and 6")
    settings = get_settings()
    provider = (
        provider_for_spec(model_spec(model_id), settings)
        if model_id
        else get_provider(settings, profile)
    )
    if provider is None:
        return {
            "status": "not_configured",
            "profile": profile,
            "message": "Configure a provider and API key or local model before benchmarking.",
            "cases": [],
        }

    reports = []
    for case in CASES[:max_cases]:
        start = time.monotonic()
        try:
            parsed = await provider.parse(case.message)
            reports.append(
                {
                    "action": case.action,
                    "passed": _matches(case, parsed),
                    "actual_action": parsed["action"],
                    "latency_ms": round((time.monotonic() - start) * 1000),
                    "status": "ok",
                }
            )
        except httpx.HTTPStatusError as error:
            reports.append(
                {
                    "action": case.action,
                    "passed": False,
                    "status": f"http_{error.response.status_code}",
                    "latency_ms": round((time.monotonic() - start) * 1000),
                }
            )
        except (httpx.HTTPError, ValueError, KeyError, TypeError):
            reports.append(
                {
                    "action": case.action,
                    "passed": False,
                    "status": "invalid_or_unavailable",
                    "latency_ms": round((time.monotonic() - start) * 1000),
                }
            )

    count = sum(item["passed"] for item in reports)
    return {
        "status": "complete",
        "profile": profile,
        "model": model_spec(model_id).model
        if model_id
        else (
            settings.llm_model
            if profile == "default"
            else settings.analysis_model
        ),
        "cases": reports,
        "passed": count,
        "total": len(reports),
        "accuracy": count / len(reports),
        "limitations": "Intent parsing only; not a test of GIS accuracy or satellite image segmentation.",
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate configured geospatial AI provider on synthetic prompts."
    )
    parser.add_argument(
        "--profile", choices=("default", "analysis"), default="default"
    )
    parser.add_argument("--max-cases", type=int, default=6)
    parser.add_argument(
        "--model-id", default=None, help="Run any model from the user catalog."
    )
    args = parser.parse_args()
    print(
        json.dumps(
            asyncio.run(evaluate(args.profile, args.max_cases, args.model_id)),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
