from imagery.provider_health import Circuit,record,snapshot

def test_origin_circuit_distinguishes_missing_object_and_outage():
    clock=[100.]
    c=Circuit(lambda:clock[0]);a="https://one.example/file-a";b="https://one.example/file-b"
    c.observe(a,404);assert c.remaining(b)==0
    c.observe(a,503);c.observe(b,503);assert c.remaining(a)==60
    clock[0]+=60;assert c.remaining(b)==0
    c.observe(a,429,"900");assert c.remaining(b)==900
    assert c.remaining("https://two.example/file")==0
    c.observe(b,200);assert c.remaining(a)==900

def test_health_receipt_never_records_signed_query():
    record("https://health.example/object?sig=secret",429,1.25)
    row=next(r for r in snapshot()["observations"] if r["origin"]=="health.example")
    assert row["http_429"]==1 and row["last_status"]==429
    assert "secret" not in str(row)
