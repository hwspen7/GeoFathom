from imagery.provider_health import Circuit, record, snapshot


def test_origin_circuit_distinguishes_missing_object_and_outage():
    clock = [100.0]
    c = Circuit(lambda: clock[0])
    a = "https://one.example/file-a"
    b = "https://one.example/file-b"
    c.observe(a, 404)
    assert c.remaining(b) == 0
    c.observe(a, 503)
    c.observe(b, 503)
    assert c.remaining(a) == 60
    clock[0] += 60
    assert c.remaining(b) == 0
    c.observe(a, 429, "900")
    assert c.remaining(b) == 900
    assert c.remaining("https://two.example/file") == 0
    c.observe(b, 200)
    assert c.remaining(a) == 900


def test_health_receipt_never_records_signed_query():
    record("https://health.example/object?sig=secret", 429, 1.25)
    row = next(
        r for r in snapshot()["observations"] if r["origin"] == "health.example"
    )
    assert row["http_429"] == 1 and row["last_status"] == 429
    assert "secret" not in str(row)


def test_provider_failure_categories_are_distinct_and_sanitized():
    import httpx
    from imagery.provider_health import classify_failure
    from imagery.research_acquisition import PublicResponseError
    from pyproj.exceptions import ProjError

    url = "https://example.invalid/data?token=secret"
    for code, expected, retryable in (
        (403, "provider_access_denied", False),
        (429, "provider_rate_limited", True),
        (502, "provider_service_error", True),
        (404, "source_not_found", False),
    ):
        failure = classify_failure(PublicResponseError(code, url))
        assert (
            failure["status"] == expected and failure["retryable"] is retryable
        )
        assert failure["http_status"] == code and "secret" not in str(failure)
    assert (
        classify_failure(httpx.ConnectTimeout("secret"))["status"]
        == "provider_timeout"
    )
    assert (
        classify_failure(httpx.ConnectError("secret"))["status"]
        == "provider_transport_error"
    )
    assert (
        classify_failure(ProjError("invalid"))["status"]
        == "crs_conflict_or_invalid_projection"
    )
