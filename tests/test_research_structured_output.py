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
    schema=research_protocol.typed_schema(Plan)
    native=research_protocol.native_output_schema(schema)
    branches=native["$defs"]["Step"]["anyOf"]
    horn=next(b for b in branches if b["properties"]["tool"]["const"]=="terrain_summary")
    ref=horn["properties"]["params"]["$ref"].split("/")[-1]
    assert native["$defs"][ref]["properties"]["gradient_method"]["enum"]==["horn","zevenbergen_thorne"]
    assert "allOf" in schema["$defs"]["Step"]
    assert research_protocol.response_schema(json.dumps({"original_request":{"plan_schema":schema}}))==native


def test_native_ollama_schema_retry_and_context_reset(monkeypatch):
    original=httpx.AsyncClient
    payloads=[]
    def respond(request):
        payloads.append(json.loads(request.content))
        content="" if len(payloads)==1 else '{"title":"Area","steps":[{"id":"area","tool":"measure"}]}'
        return httpx.Response(200,json={"message":{"content":content},"done":True,"done_reason":"stop"})
    monkeypatch.setattr(llm.httpx,"AsyncClient",lambda **kw:original(transport=httpx.MockTransport(respond),**kw))
    monkeypatch.setenv("GEOFATHOM_RESEARCH_OLLAMA_CONTEXT","16384")
    monkeypatch.setenv("GEOFATHOM_RESEARCH_OLLAMA_OUTPUT","4096")
    provider=llm.OllamaProvider(Settings(llm_model="fixture"))
    schema=research_protocol.typed_schema(Plan)
    async def run():
        value=await research_requirements.complete(provider,"Scientific",json.dumps({"plan_schema":schema}),time.monotonic()+30)
        assert Plan.model_validate(value).steps[0].tool=="measure"
        assert llm.research_response_schema.get() is None
        await provider.complete_json("ordinary","question")
    asyncio.run(run())
    assert len(payloads)==3
    assert payloads[0]["format"]==payloads[1]["format"]==research_protocol.native_output_schema(schema)
    assert payloads[0]["options"]["num_ctx"]==16384
    assert payloads[0]["options"]["num_predict"]==4096
    assert payloads[2]["format"]=="json"


@pytest.mark.parametrize("content",[None,"","   ","not json","[]",'{"x":NaN}',"{" ])
def test_invalid_content_is_classified_without_leaking_text(content):
    with pytest.raises(llm.ModelOutputError):
        llm._structured_response({"message":{"content":content},"done":True},ollama=True)


def test_truncated_content_is_not_accepted():
    with pytest.raises(llm.ModelOutputError,match="truncated"):
        llm._structured_response({"message":{"content":"{}"},"done_reason":"length"},ollama=True)


def test_persistent_output_failure_has_bounded_retry():
    class Provider:
        calls=0
        async def complete_json(self,*_):
            self.calls+=1
            raise llm.ModelOutputError("Empty output.")
    provider=Provider()
    with pytest.raises(llm.ModelOutputError):
        asyncio.run(research_requirements.complete(provider,"system","{}",time.monotonic()+30))
    assert provider.calls==2
    assert llm.research_response_schema.get() is None


def test_maximum_budget_uses_selected_model_metadata(monkeypatch):
    monkeypatch.delenv("GEOFATHOM_RESEARCH_OLLAMA_CONTEXT", raising=False)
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
            return httpx.Response(200, json={"model_info": {
                "general.architecture": "example", "example.context_length": 262144}})
        assert body["options"] == {"temperature": 0, "num_ctx": 262144, "num_predict": -1}
        return httpx.Response(200, json={"message": {"content": content}, "done": True})
    monkeypatch.setattr(llm.httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(respond), **kw))
    provider = llm.OllamaProvider(Settings(llm_model="fixture"))
    result = asyncio.run(research_requirements.complete(provider, "system", '{"schema":{"type":"object"}}', time.monotonic()+30))
    assert result == json.loads(content)
    assert paths == ["/api/show", "/api/chat"]


def test_context_metadata_failure_is_actionable(monkeypatch):
    monkeypatch.setenv("GEOFATHOM_RESEARCH_OLLAMA_CONTEXT", "max")
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: httpx.Response(200, json={}))) as client:
            with pytest.raises(ValueError, match="Set GEOFATHOM_RESEARCH_OLLAMA_CONTEXT"):
                await llm._ollama_research_options(client, Settings(llm_model="fixture"))
    asyncio.run(run())


@pytest.mark.parametrize("configured,effective", [("max", 4096), ("-1", 4096), ("2048", 2048), ("12000", 4096)])
def test_plan_stage_caps_native_ollama_output(monkeypatch, configured, effective):
    monkeypatch.setenv("GEOFATHOM_RESEARCH_OLLAMA_CONTEXT", "32768")
    monkeypatch.setenv("GEOFATHOM_RESEARCH_OLLAMA_OUTPUT", configured)
    original = httpx.AsyncClient
    def respond(request):
        assert json.loads(request.content)["options"]["num_predict"] == effective
        return httpx.Response(200, json={"message":{"content":"{}"}, "done":True})
    monkeypatch.setattr(llm.httpx, "AsyncClient", lambda **kw: original(transport=httpx.MockTransport(respond), **kw))
    async def run():
        provider = llm.OllamaProvider(Settings(llm_model="fixture"))
        result = await research_requirements.complete(provider, "system", '{"schema":{"type":"object"}}',
                                                      time.monotonic()+10, stage="requirements", output_limit=4096)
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
        with pytest.raises(research_requirements.PlanningDeadlineExceeded, match="requirements"):
            await research_requirements.complete(Provider(), "system", "{}", time.monotonic()+0.05,
                                                 stage="requirements", output_limit=4096)
        assert cancelled.is_set()
        assert llm.research_output_limit.get() is None and llm.research_request_timeout.get() is None
    asyncio.run(run())
