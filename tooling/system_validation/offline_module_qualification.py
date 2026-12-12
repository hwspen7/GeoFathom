"""Audit offline engineering modules from complete, non-skipped JUnit evidence.

A passing engineering gate never changes failed regional model acceptance or
substitutes for live language-model, GPU, or task-specific field validation.
"""

# Resolve project imports consistently when invoked as a file.
if __package__ in (None, ''):
    import sys as _entry_sys
    from pathlib import Path as _EntryPath

    _entry_root = str(_EntryPath(__file__).resolve().parents[2])
    if _entry_root not in _entry_sys.path:
        _entry_sys.path.insert(0, _entry_root)
    del _entry_sys, _EntryPath, _entry_root

import argparse, json, hashlib
from pathlib import Path
from tooling.copilot_product_qualification import read_cases, evaluate


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


DOMAINS = {
    'terrain': [
        'test_terrain_research',
        'test_terrain_professional',
        'test_terrain_advanced',
        'test_terrain_scientific_invariants',
        'test_terrain_uncertainty',
        'test_terrain_independent_references',
    ],
    'spatial': ['test_spatial_science', 'test_spatial_workflows'],
    'network': ['test_network_science'],
    'spatiotemporal': ['test_spacetime_science'],
    'lidar': [
        'test_lidar_science',
        'test_lidar_advanced',
        'test_lidar_geometry',
        'test_lidar_disk_uncertainty',
        'test_lidar_registration',
        'test_lidar_reconstruction',
        'test_lidar_inference',
        'test_lidar_structures',
        'test_lidar_covariance_screen',
        'test_lidar_tiles',
    ],
}


def qualify(research, oracles, browser):
    basic = evaluate(research, browser)
    domains = {}
    for domain, modules in DOMAINS.items():
        rows = []
        missing = []
        for module in modules:
            selected = [
                r for r in oracles if r['class'].split('.')[-1] == module
            ]
            if not selected:
                missing.append(module)
            rows.extend(selected)
        domains[domain] = dict(
            passed=not missing
            and bool(rows)
            and all(r['status'] == 'passed' for r in rows),
            cases=len(rows),
            missing=missing,
            failed=sum(r['status'] == 'failed' for r in rows),
            skipped=sum(r['status'] == 'skipped' for r in rows),
        )
    complete = bool(oracles) and all(r['status'] == 'passed' for r in oracles)
    return dict(
        schema='geofathom-offline-module-qualification-1',
        engineering_passed=basic['passed']
        and complete
        and all(d['passed'] for d in domains.values()),
        research_domains=basic['domains'],
        scientific_oracle_domains=domains,
        totals=basic['totals'],
        oracle_totals={
            s: sum(r['status'] == s for r in oracles)
            for s in ['passed', 'failed', 'skipped']
        },
        deferred=dict(
            real_llm='Explicitly deferred by the operator; not evaluated.',
            gpu='Not evaluated by this CPU engineering gate.',
            independent_physical_accuracy='Task-specific field evidence required.',
            natural_classification='Use separately frozen regional acceptance; engineering completion is not accuracy qualification.',
        ),
        scope='Bounded offline engineering and independent numerical references; no universal scientific maturity score.',
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for name in ['research', 'oracles', 'browser', 'output']:
        p.add_argument('--' + name, type=Path, required=True)
    a = p.parse_args()
    reports = []
    errors = []
    for path in [a.research, a.oracles, a.browser]:
        rows, error = read_cases(path)
        reports.append(rows)
        if error:
            errors.append(error)
    result = qualify(*reports)
    result['report_errors'] = errors
    if errors:
        result['engineering_passed'] = False
    result['input_report_sha256'] = {
        p.name: digest(p)
        for p in [a.research, a.oracles, a.browser]
        if p.exists()
    }
    result['audit_script_sha256'] = digest(__file__)
    result['source_binding'] = (
        'Historical JUnit files do not attest their execution source; the script hash identifies this audit only.'
    )
    a.output.parent.mkdir(parents=True, exist_ok=True)
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(
        json.dumps(
            {
                k: result[k]
                for k in [
                    'engineering_passed',
                    'totals',
                    'oracle_totals',
                    'report_errors',
                ]
            },
            indent=2,
        )
    )
    return 0 if result['engineering_passed'] else 2


if __name__ == '__main__':
    raise SystemExit(main())
