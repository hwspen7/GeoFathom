from tooling.copilot_product_qualification import REQUIRED, BROWSER, REQUIRED_CASE_COUNTS, evaluate, read_cases


def fixtures():
    py = [
        {
            "name": n if n not in REQUIRED_CASE_COUNTS else f"{n}[{i}]",
            "class": "tests.test_research_agent",
            "status": "passed",
            "seconds": 0.2,
        }
        for names in REQUIRED.values()
        for n in names
        for i in range(REQUIRED_CASE_COUNTS.get(n, 1))
    ]
    browser = [
        {
            "name": n,
            "class": "research-agent.spec.ts",
            "status": "passed",
            "seconds": 1.0,
        }
        for n in BROWSER
    ]
    return py, browser


def test_product_qualification_requires_all_domains():
    py, br = fixtures()
    assert evaluate(py, br)["passed"]
    assert not evaluate(py[:-1], br)["passed"]
    assert not evaluate(py, br[:-1])["passed"]
    py[0]["status"] = "skipped"
    assert not evaluate(py, br)["passed"]


def test_product_qualification_rejects_unrelated_failure_and_bad_report(
    tmp_path,
):
    py, br = fixtures()
    py.append(
        {
            "name": "unrelated_regression",
            "class": "test_other",
            "status": "failed",
            "seconds": 0.0,
        }
    )
    assert not evaluate(py, br)["passed"]
    path = tmp_path / "report.xml"
    path.write_text('<testsuite><testcase name="a" time="nan"/></testsuite>')
    rows, error = read_cases(path)
    assert rows == [] and error


def test_product_qualification_requires_complete_parameterized_inventory():
    py, br = fixtures()
    for name, count in REQUIRED_CASE_COUNTS.items():
        selected = [r for r in py if r["name"].startswith(name + "[")]
        assert len(selected) == count
        assert not evaluate([r for r in py if r is not selected[0]], br)[
            "passed"
        ]
        duplicate = {**selected[0], "class": "different_module"}
        assert not evaluate(py + [duplicate], br)["passed"]
        altered = [
            {**r, "status": "skipped"} if r is selected[-1] else r for r in py
        ]
        assert not evaluate(altered, br)["passed"]


def test_unrelated_skip_and_suite_collection_error_cannot_pass(tmp_path):
    py, br = fixtures()
    py.append(
        {
            'name': 'optional_dependency_missing',
            'class': 'tests.extra',
            'status': 'skipped',
            'seconds': 0,
        }
    )
    assert not evaluate(py, br)['passed']
    path = tmp_path / 'collection.xml'
    path.write_text(
        '<testsuite><error message="collection failed"/><testcase name="ok"/></testsuite>'
    )
    rows, error = read_cases(path)
    assert not rows and 'collection error' in error
