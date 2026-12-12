from tooling.offline_module_qualification import qualify, DOMAINS
from test_copilot_product_qualification import fixtures


def test_every_domain_and_all_non_skipped_cases_are_required():
    py, browser = fixtures()
    oracles = [
        dict(
            name='oracle',
            **{'class': 'tests.' + module},
            status='passed',
            seconds=0.1,
        )
        for modules in DOMAINS.values()
        for module in modules
    ]
    result = qualify(py, oracles, browser)
    assert result['engineering_passed']
    assert not qualify(py, oracles[:-1], browser)['engineering_passed']
    oracles[-1]['status'] = 'skipped'
    assert not qualify(py, oracles, browser)['engineering_passed']
    assert 'deferred' in result and 'real_llm' in result['deferred']
