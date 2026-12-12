"""Durable regional acquisition jobs; source preparation is not model training."""

import json

from pydantic import Field
from .fusion_cube import Strict
from .fusion_region_plan import RegionalInput, execute
from .research_acquisition import _canonical, client
from .remote_managed import result_path


class RegionalJob(Strict):
    plan: dict
    plan_sha256: str = Field(pattern=r'^[0-9a-f]{64}$')


def validate(payload):
    p = RegionalJob.model_validate(payload)
    q = RegionalInput.model_validate(p.plan.get('request'))
    plan = p.plan
    if (
        plan.get('schema') != 'geofathom-regional-acquisition-plan-1'
        or plan.get('plan_sha256') != p.plan_sha256
    ):
        raise ValueError(
            'Regional preparation requires the reviewed plan identity.'
        )
    body = {
        k: v for k, v in plan.items() if k not in ('plan_sha256', 'asset_count')
    }
    if (
        _canonical(body) != p.plan_sha256
        or len(json.dumps(plan)) > 512000
        or type(plan.get('asset_count')) is not int
        or not 1 <= plan['asset_count'] <= 96
    ):
        raise ValueError('Regional source plan is changed or unbounded.')
    return p


def archive_path(job_id):
    return result_path(job_id).with_suffix('.region.zip')


def run_managed(payload, job_id, progress, check):
    from .store import imagery_dir

    p = validate(payload)
    out = archive_path(job_id)
    out.parent.mkdir(parents=True, exist_ok=True)
    cache = imagery_dir() / '.regional-range-cache'
    try:
        with client() as session:
            result = execute(session, p.plan, out, cache, progress, check)
        check()
        return result
    except BaseException:
        out.unlink(missing_ok=True)
        raise
