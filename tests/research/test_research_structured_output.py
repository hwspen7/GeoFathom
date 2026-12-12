"""Native schema transport and bounded model response recovery."""

import asyncio
import json
import time
import httpx
import pytest
from core.config import Settings
from intelligence import llm, research_requirements, research_protocol
from intelligence.research_plan import Plan


def test_native_schema_projects_tool_specific_parameters():
    schema = research_protocol.typed_schema(Plan)
    native = research_protocol.native_output_schema(schema)
    branches = native["$defs"]["Step"]["anyOf"]
    horn = next(
        b
        for b in branches
        if b["properties"]["tool"]["const"] == "terrain_summary"
    )
    ref = horn["properties"]["params"]["$ref"].split("/")[-1]
    assert native["$defs"][ref]["properties"]["gradient_method"]["enum"] == [
        "horn",
        "zevenbergen_thorne",
    ]
    assert "allOf" in schema["$defs"]["Step"]
    assert (
        research_protocol.response_schema(
            json.dumps({"original_request": {"plan_schema": schema}})
        )
        == native
    )


def test_native_ollama_schema_retry_and_context_reset(monkeypatch):
    original = httpx.AsyncClient
    payloads = []

    def respond(request):
        payloads.append(json.loads(request.content))
        content = (
            ""
            if len(payloads) == 1
            else '{"title":"Area","steps":[{"id":"area","tool":"measure"}]}'
        )
        return httpx.Response(
            200,
            json={
                "message": {"content": content},
                "done": True,
                "done_reason": "stop",
            },
        )

    monkeypatch.setattr(
        llm.httpx,
        "AsyncClient",
        lambda **kw: original(transport=httpx.MockTransport(respond), **kw),
    )
    monkeypatch.setenv("GEOFATHOM_RESEARCH_OLLAMA_CONTEXT", "16384")
    monkeypatch.setenv("GEOFATHOM_RESEARCH_OLLAMA_OUTPUT", "4096")
    provider = llm.OllamaProvider(Settings(llm_model="fixture"))
    schema = research_protocol.typed_schema(Plan)

    async def run():
        value = await research_requirements.complete(
            provider,
            "Scientific",
            json.dumps({"plan_schema": schema}),
            time.monotonic() + 30,
        )
        assert Plan.model_validate(value).steps[0].tool == "measure"
        assert llm.research_response_schema.get() is None
        await provider.complete_json("ordinary", "question")

    asyncio.run(run())
    assert len(payloads) == 3
    assert (
        payloads[0]["format"]
        == payloads[1]["format"]
        == research_protocol.native_output_schema(schema)
    )
    assert payloads[0]["options"]["num_ctx"] == 16384
    assert payloads[0]["options"]["num_predict"] == 4096
    assert payloads[2]["format"] == "json"


@pytest.mark.parametrize(
    "content", [None, "", "   ", "not json", "[]", '{"x":NaN}', "{"]
)
def test_invalid_content_is_classified_without_leaking_text(content):
    with pytest.raises(llm.ModelOutputError):
        llm._structured_response(
            {"message": {"content": content}, "done": True}, ollama=True
        )


def test_truncated_content_is_not_accepted():
    with pytest.raises(llm.ModelOutputError, match="truncated"):
        llm._structured_response(
            {"message": {"content": "{}"}, "done_reason": "length"}, ollama=True
        )


def test_persistent_output_failure_has_bounded_retry():
    class Provider:
        calls = 0

        async def complete_json(self, *_):
            self.calls += 1
            raise llm.ModelOutputError("Empty output.")

    provider = Provider()
    with pytest.raises(llm.ModelOutputError):
        asyncio.run(
            research_requirements.complete(
                provider, "system", "{}", time.monotonic() + 30
            )
        )
    assert provider.calls == 2
    assert llm.research_response_schema.get() is None


def test_maximum_budget_uses_selected_model_metadata(monkeypatch):
    monkeypatch.setenv("GEOFATHOM_RESEARCH_OLLAMA_CONTEXT", "max")
    monkeypatch.delenv("GEOFATHOM_RESEARCH_OLLAMA_OUTPUT", raising=False)
    # An ordinary request still has its short response limit.
    content = json.dumps({"value": "x" * 65_000})
    with pytest.raises(llm.ModelOutputError, match="budget"):
        llm._json_object(content)
    paths = []
    original = httpx.AsyncClient

    def respond(request):
        body = json.loads(request.content)
        paths.append(request.url.path)
        assert body["model"] == "fixture"
        if request.url.path == "/api/show":
            return httpx.Response(
                200,
                json={
                    "model_info": {
                        "general.architecture": "example",
                        "example.context_length": 262144,
                    }
                },
            )
        assert body["options"] == {
            "temperature": 0,
            "num_ctx": 262144,
            "num_predict": -1,
        }
        return httpx.Response(
            200, json={"message": {"content": content}, "done": True}
        )

    monkeypatch.setattr(
        llm.httpx,
        "AsyncClient",
        lambda **kw: original(transport=httpx.MockTransport(respond), **kw),
    )
    provider = llm.OllamaProvider(Settings(llm_model="fixture"))
    result = asyncio.run(
        research_requirements.complete(
            provider,
            "system",
            '{"schema":{"type":"object"}}',
            time.monotonic() + 30,
        )
    )
    assert result == json.loads(content)
    assert paths == ["/api/show", "/api/chat"]


def test_context_metadata_failure_is_actionable(monkeypatch):
    monkeypatch.setenv("GEOFATHOM_RESEARCH_OLLAMA_CONTEXT", "max")

    async def run():
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(
                lambda _: httpx.Response(200, json={})
            )
        ) as client:
            with pytest.raises(
                ValueError, match="Set GEOFATHOM_RESEARCH_OLLAMA_CONTEXT"
            ):
                await llm._ollama_research_options(
                    client, Settings(llm_model="fixture")
                )

    asyncio.run(run())


@pytest.mark.parametrize(
    "configured,effective",
    [("max", 4096), ("-1", 4096), ("2048", 2048), ("12000", 4096)],
)
def test_plan_stage_caps_native_ollama_output(
    monkeypatch, configured, effective
):
    monkeypatch.setenv("GEOFATHOM_RESEARCH_OLLAMA_CONTEXT", "32768")
    monkeypatch.setenv("GEOFATHOM_RESEARCH_OLLAMA_OUTPUT", configured)
    original = httpx.AsyncClient

    def respond(request):
        assert (
            json.loads(request.content)["options"]["num_predict"] == effective
        )
        return httpx.Response(
            200, json={"message": {"content": "{}"}, "done": True}
        )

    monkeypatch.setattr(
        llm.httpx,
        "AsyncClient",
        lambda **kw: original(transport=httpx.MockTransport(respond), **kw),
    )

    async def run():
        provider = llm.OllamaProvider(Settings(llm_model="fixture"))
        result = await research_requirements.complete(
            provider,
            "system",
            '{"schema":{"type":"object"}}',
            time.monotonic() + 10,
            stage="requirements",
            output_limit=4096,
        )
        assert result == {} and llm.research_output_limit.get() is None

    asyncio.run(run())


def test_expired_stage_cancels_pending_provider_and_restores_limits():
    async def run():
        cancelled = asyncio.Event()

        class Provider:

            async def complete_json(self, system, prompt):
                try:
                    await asyncio.Event().wait()
                except asyncio.CancelledError:
                    cancelled.set()
                    raise

        with pytest.raises(
            research_requirements.PlanningDeadlineExceeded, match="requirements"
        ):
            await research_requirements.complete(
                Provider(),
                "system",
                "{}",
                time.monotonic() + 0.05,
                stage="requirements",
                output_limit=4096,
            )
        assert cancelled.is_set()
        assert (
            llm.research_output_limit.get() is None
            and llm.research_request_timeout.get() is None
        )

    asyncio.run(run())


@pytest.mark.parametrize(
    "thinking,setting",
    [
        ({"values": [True, False]}, False),
        ({"values": ["low", "medium"]}, "low"),
        ({}, None),
    ],
)
def test_ollama_extracts_contract_from_compact_prompt_and_stream(
    monkeypatch, thinking, setting, caplog
):
    caplog.set_level("INFO", logger="uvicorn.error")
    monkeypatch.setenv("GEOFATHOM_RESEARCH_OLLAMA_CONTEXT", "max")
    original = httpx.AsyncClient
    paths = []

    def respond(request):
        body = json.loads(request.content)
        paths.append(request.url.path)
        if request.url.path == "/api/show":
            return httpx.Response(
                200,
                json={
                    "thinking": thinking,
                    "model_info": {
                        "general.architecture": "fixture",
                        "fixture.context_length": 32768,
                    },
                },
            )
        assert body["stream"] is True
        if setting is None:
            assert "think" not in body
        else:
            assert body["think"] == setting
        assert body["options"]["num_predict"] == 4096
        data = json.loads(body["messages"][1]["content"])
        assert (
            "schema" not in data
            and "ScientificRequirement" in data["response_fields"]
        )
        assert "supported" in data["status_values"] and data[
            "exact_tool_multiset"
        ] == ["measure"]
        assert body["format"]["title"] == "IntentAssessment"
        assert body["format"]["$defs"]["ScientificRequirement"]["anyOf"]
        chunks = [
            {"message": {"thinking": "private trace"}, "done": False},
            {
                "message": {
                    "content": '{"status":"supported","requirements":{"steps":['
                },
                "done": False,
            },
            {
                "message": {
                    "content": '{"tool":"measure","quote":"measure"}]}}'
                },
                "done": True,
                "done_reason": "stop",
            },
        ]
        return httpx.Response(200, text="\n".join(map(json.dumps, chunks)))

    monkeypatch.setattr(
        llm.httpx,
        "AsyncClient",
        lambda **kw: original(transport=httpx.MockTransport(respond), **kw),
    )
    provider = llm.OllamaProvider(Settings(llm_model="fixture"))
    assessment, source = asyncio.run(
        research_requirements.extract(
            provider,
            "Required exact tool multiset: measure.",
            time.monotonic() + 30,
            output_limit=4096,
        )
    )
    assert (
        source == "independent_model_extraction"
        and assessment.requirements.steps[0].tool == "measure"
    )
    assert paths == ["/api/show", "/api/chat"]
    assert (
        "phase=thinking" in caplog.text
        and "phase=generating_json" in caplog.text
        and "private trace" not in caplog.text
    )


@pytest.mark.parametrize(
    "chunks,error",
    [
        ([{"message": {"content": "{}"}, "done": False}], llm.ModelOutputError),
        (
            [
                {
                    "message": {"content": "{}"},
                    "done": True,
                    "done_reason": "length",
                }
            ],
            llm.ModelLengthError,
        ),
        ([{"error": "private upstream detail"}], httpx.RemoteProtocolError),
    ],
)
def test_requirements_stream_rejects_incomplete_or_failed_output(chunks, error):
    async def run():
        transport = httpx.MockTransport(
            lambda _: httpx.Response(
                200, text="\n".join(map(json.dumps, chunks))
            )
        )
        async with httpx.AsyncClient(transport=transport) as client:
            with pytest.raises(error):
                await llm._stream_requirements(
                    client,
                    "http://localhost/api/chat",
                    {
                        "model": "fixture",
                        "options": {"num_ctx": 8192, "num_predict": 4096},
                    },
                )

    asyncio.run(run())


def test_timeout_includes_stream_phase_without_partial_contract(monkeypatch):
    state = {}

    class SlowStream(httpx.AsyncByteStream):

        async def __aiter__(self):
            yield b'{"message":{"content":"{"},"done":false}\n'
            await asyncio.Event().wait()

        async def aclose(self):
            state["closed"] = True

    def respond(request):
        if request.url.path == "/api/show":
            return httpx.Response(200, json={})
        return httpx.Response(200, stream=SlowStream())

    original = httpx.AsyncClient
    monkeypatch.setattr(
        llm.httpx,
        "AsyncClient",
        lambda **kw: original(transport=httpx.MockTransport(respond), **kw),
    )
    monkeypatch.setenv("GEOFATHOM_RESEARCH_OLLAMA_CONTEXT", "32768")

    async def run():
        provider = llm.OllamaProvider(Settings(llm_model="fixture"))
        with pytest.raises(
            research_requirements.PlanningDeadlineExceeded,
            match=r"phase=generating_json, json_chars=1",
        ):
            await research_requirements.extract(
                provider,
                "Required exact tool multiset: measure.",
                time.monotonic() + 0.3,
                output_limit=4096,
            )
        assert state.get("closed") and llm.research_progress.get() is None

    asyncio.run(run())


@pytest.mark.parametrize(
    "metadata,expected",
    [
        ({"capabilities": ["completion", "thinking"]}, False),
        (
            {
                "capabilities": ["completion", "thinking"],
                "model_info": {"general.architecture": "gptoss"},
            },
            "low",
        ),
        ({"thinking": {"values": [True, False]}}, False),
        ({"thinking": {"values": ["low", "high"]}}, "low"),
        ({"capabilities": ["completion"]}, None),
    ],
)
def test_thinking_policy_handles_older_ollama_metadata(
    monkeypatch, metadata, expected
):
    monkeypatch.delenv("GEOFATHOM_RESEARCH_OLLAMA_THINK", raising=False)
    assert llm._ollama_think(metadata) == expected


def test_custom_model_can_force_no_thinking(monkeypatch):
    monkeypatch.setenv("GEOFATHOM_RESEARCH_OLLAMA_THINK", "false")
    assert llm._ollama_think({}) is False


def test_auto_context_is_bounded_by_stage_and_model(monkeypatch):
    monkeypatch.delenv("GEOFATHOM_RESEARCH_OLLAMA_CONTEXT", raising=False)
    metadata = {
        "model_info": {
            "general.architecture": "fixture",
            "fixture.context_length": 262144,
        }
    }

    async def run():
        async with httpx.AsyncClient() as client:
            for stage, expected in (
                ("requirements", 16384),
                ("plan generation", 32768),
            ):
                token = llm.research_stage.set(stage)
                try:
                    options = await llm._ollama_research_options(
                        client, Settings(llm_model="fixture"), metadata
                    )
                    assert options["num_ctx"] == expected
                finally:
                    llm.research_stage.reset(token)

    asyncio.run(run())


def test_reasoning_only_stream_fails_before_deadline():
    async def run():
        chunk = {"message": {"thinking": "x" * 4097}, "done": False}
        transport = httpx.MockTransport(
            lambda _: httpx.Response(200, text=json.dumps(chunk))
        )
        async with httpx.AsyncClient(transport=transport) as client:
            token = llm.research_stage.set("requirements")
            try:
                with pytest.raises(
                    llm.ModelOutputError, match="pre-JSON thinking budget"
                ):
                    await llm._stream_requirements(
                        client,
                        "http://localhost/api/chat",
                        {
                            "model": "fixture",
                            "options": {"num_ctx": 16384, "num_predict": 4096},
                        },
                    )
            finally:
                llm.research_stage.reset(token)

    asyncio.run(run())
