from scripts.copilot_product_qualification import REQUIRED,BROWSER,evaluate,read_cases

def fixtures():
    py=[{"name":n,"class":"tests.test_research_agent","status":"passed","seconds":.2} for names in REQUIRED.values() for n in names]
    browser=[{"name":n,"class":"research-agent.spec.ts","status":"passed","seconds":1.} for n in BROWSER]
    return py,browser

def test_product_qualification_requires_all_domains():
    py,br=fixtures()
    assert evaluate(py,br)["passed"]
    assert not evaluate(py[:-1],br)["passed"]
    assert not evaluate(py,br[:-1])["passed"]
    py[0]["status"]="skipped"
    assert not evaluate(py,br)["passed"]

def test_product_qualification_rejects_unrelated_failure_and_bad_report(tmp_path):
    py,br=fixtures()
    py.append({"name":"unrelated_regression","class":"test_other","status":"failed","seconds":0.})
    assert not evaluate(py,br)["passed"]
    path=tmp_path/"report.xml"
    path.write_text('<testsuite><testcase name="a" time="nan"/></testsuite>')
    rows,error=read_cases(path)
    assert rows==[] and error
