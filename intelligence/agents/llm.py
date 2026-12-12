"""Interchangeable local and OpenAI-compatible intent providers."""

import asyncio
import time
import json
import logging
import os
from dataclasses import replace
from contextvars import ContextVar
from typing import Literal, Protocol

import httpx

from core.config import Settings

# Research calls inherit the remaining wall-clock budget; interactive parsing does not.
research_request_timeout = ContextVar('research_request_timeout', default=None)
research_progress = ContextVar('research_progress', default=None)
research_stage = ContextVar('research_stage', default=None)
research_output_limit = ContextVar('research_output_limit', default=None)
research_response_schema = ContextVar('research_response_schema', default=None)
_LOG = logging.getLogger(__name__)


class ModelOutputError(ValueError):
    """Provider returned no usable structured response; safe to retry once."""


class ModelLengthError(ModelOutputError):
    """The model stopped because it reached a length limit."""


def _structured_response(body, *, ollama=False):
    # Do not include raw provider text, prompts or credentials in logs.
    try:
        if ollama:
            message = body["message"]
            reason = body.get("done_reason")
        else:
            choice = body["choices"][0]
            message = choice["message"]
            reason = choice.get("finish_reason")
        if reason == "length":
            raise ModelLengthError(
                "Model response was truncated at a length limit."
            )
        if ollama and body.get("done") is False:
            raise ModelOutputError(
                "Model response was truncated or incomplete."
            )
        return _json_object(
            message.get("content"),
            research=ollama and research_response_schema.get() is not None,
        )
    except (KeyError, IndexError, TypeError, AttributeError) as error:
        raise ModelOutputError("Model response envelope is invalid.") from error
    except ModelOutputError:
        _LOG.warning(
            "Structured model response rejected: provider=%s finish=%s prompt_tokens=%s output_tokens=%s",
            "ollama" if ollama else "compatible",
            reason
            if reason
            in ("stop", "length", "load", "content_filter", "tool_calls")
            else "other",
            body.get("prompt_eval_count") if ollama else None,
            body.get("eval_count") if ollama else None,
        )
        raise


async def _ollama_metadata(client, settings):
    response = await client.post(
        f"{settings.ollama_url}/api/show", json={"model": settings.llm_model}
    )
    response.raise_for_status()
    data = response.json()
    if not isinstance(data, dict):
        raise ValueError("Invalid Ollama model metadata.")
    return data


async def _ollama_research_options(client, settings, metadata=None):
    context_setting = (
        os.getenv("GEOFATHOM_RESEARCH_OLLAMA_CONTEXT", "auto").strip().lower()
    )
    output_setting = (
        os.getenv("GEOFATHOM_RESEARCH_OLLAMA_OUTPUT", "max").strip().lower()
    )
    if context_setting in ("max", "auto"):
        if metadata is None:
            metadata = await _ollama_metadata(client, settings)
        metadata_error = "Ollama did not report the model context length. Set GEOFATHOM_RESEARCH_OLLAMA_CONTEXT explicitly."
        try:
            info = metadata["model_info"]
            context = info[info["general.architecture"] + ".context_length"]
            if type(context) is not int or context <= 0:
                raise ValueError(metadata_error)
            if context_setting == "auto":
                # The advertised training context is not a local VRAM budget.
                context = min(
                    context,
                    16384 if research_stage.get() == "requirements" else 32768,
                )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(metadata_error) from error
    else:
        context = int(context_setting)
    output = -1 if output_setting == "max" else int(output_setting)
    if context <= 0 or (output != -1 and not 0 < output <= context):
        raise ValueError("Invalid Ollama research token budget.")
    stage_limit = research_output_limit.get()
    if stage_limit is not None:
        output = min(stage_limit, context, output if output > 0 else context)
    return {"temperature": 0, "num_ctx": context, "num_predict": output}


def _ollama_think(metadata):
    """Use the least expensive supported thinking mode for structured research.

    Explicit override supports local/custom model templates. Older Ollama
    versions may advertise capabilities without thinking.values.
    """
    override = (
        os.getenv("GEOFATHOM_RESEARCH_OLLAMA_THINK", "auto").strip().lower()
    )
    if override in ("false", "low", "medium", "high", "true"):
        return {"false": False, "true": True}.get(override, override)
    if override == "default":
        return None
    if override != "auto":
        raise ValueError(
            "Invalid GEOFATHOM_RESEARCH_OLLAMA_THINK; use auto, false, low, medium, high, true or default."
        )
    thinking = metadata.get("thinking")
    values = thinking.get("values") if isinstance(thinking, dict) else None
    if isinstance(values, list):
        if any(value is False for value in values):
            return False
        if "low" in values:
            return "low"
    info = metadata.get("model_info") or {}
    details = metadata.get("details") or {}
    architecture = str(info.get("general.architecture", "")).lower()
    family = str(details.get("family", "")).lower()
    if architecture in ("gptoss", "gpt-oss") or family in ("gptoss", "gpt-oss"):
        return "low"
    if "thinking" in (metadata.get("capabilities") or []):
        return False
    return None


def request_timeout():
    seconds = research_request_timeout.get()
    if seconds is None:
        return 40
    # Round down to microseconds: Windows monotonic arithmetic can produce a
    # sub-picosecond overshoot at exact stage boundaries (e.g. 600.0000000000002).
    import math

    seconds = max(1e-6, math.floor(seconds * 1e6) / 1e6)
    return httpx.Timeout(
        seconds, connect=min(30.0, seconds), pool=min(30.0, seconds)
    )


_SYSTEM = (
    "You are a geospatial intent parser. Respond ONLY with a JSON object with "
    "keys action, query, explanation. action is either locate or discover. "
    "For named place lookup, boundary lookup, or area measurement, use locate. "
    "The query must be only the geographic place name, with locality if supplied. "
    "For area filters, nearby feature search, or unnamed candidate discovery, "
    "use discover. Never fabricate coordinates, areas, geometries, or places."
)


class IntentProvider(Protocol):

    async def parse(self, message: str) -> dict:
        ...

    async def complete_json(self, system: str, message: str) -> dict:
        ...


async def _stream_requirements(client, url, payload):
    logger = logging.getLogger("uvicorn.error")
    started = time.monotonic()
    phase = "awaiting_first_chunk"
    progress = research_progress.get()
    if progress is not None:
        progress.update(phase=phase, json_chars=0)
    parts = []
    chars = 0
    thinking_chars = 0
    # Stop a reasoning-only loop before it consumes the entire stage deadline.
    # This cap is on characters, not an inferred token count.
    thinking_limit = 4096 if research_stage.get() == "requirements" else 12288
    content_limit = 256_000
    options = payload["options"]
    logger.info(
        "Ollama structured stage=%s model=%s context=%s output_limit=%s think=%s phase=%s",
        research_stage.get(),
        payload["model"],
        options["num_ctx"],
        options["num_predict"],
        payload.get("think", "default"),
        phase,
    )
    try:
        async with client.stream("POST", url, json=payload) as response:
            response.raise_for_status()
            async for line in response.aiter_lines():
                if not line:
                    continue
                try:
                    chunk = json.loads(line)
                    if not isinstance(chunk, dict):
                        raise TypeError
                    if "error" in chunk:
                        raise httpx.RemoteProtocolError(
                            "Ollama reported a generation error."
                        )
                    message = chunk["message"]
                    content = message.get("content", "")
                    if not isinstance(content, str):
                        raise TypeError
                except (
                    KeyError,
                    AttributeError,
                    TypeError,
                    ValueError,
                ) as error:
                    raise ModelOutputError(
                        "Invalid Ollama requirements stream."
                    ) from error
                thought = message.get("thinking")
                if isinstance(thought, str):
                    thinking_chars += len(thought)
                if content:
                    parts.append(content)
                    chars += len(content)
                    if chars > content_limit:
                        raise ModelLengthError(
                            "Research stream exceeds bounded JSON characters."
                        )
                if not chars and thinking_chars > thinking_limit:
                    raise ModelOutputError(
                        "Model exceeded the pre-JSON thinking budget. Select a non-thinking model or set a supported lower thinking mode."
                    )
                next_phase = (
                    "generating_json"
                    if chars
                    else (
                        "thinking"
                        if message.get("thinking")
                        else "awaiting_content"
                    )
                )
                if progress is not None:
                    progress.update(phase=next_phase, json_chars=chars)
                if next_phase != phase:
                    phase = next_phase
                    logger.info(
                        "Ollama structured stage=%s phase=%s elapsed_s=%.1f",
                        research_stage.get(),
                        phase,
                        time.monotonic() - started,
                    )
                if chunk.get("done") is True:
                    logger.info(
                        "Ollama requirements finished elapsed_s=%.1f load_ns=%s prompt_ns=%s generate_ns=%s prompt_tokens=%s output_tokens=%s",
                        time.monotonic() - started,
                        chunk.get("load_duration"),
                        chunk.get("prompt_eval_duration"),
                        chunk.get("eval_duration"),
                        chunk.get("prompt_eval_count"),
                        chunk.get("eval_count"),
                    )
                    chunk["message"] = {"content": "".join(parts)}
                    return _structured_response(chunk, ollama=True)
        raise ModelOutputError(
            "Ollama requirements stream ended before completion."
        )
    except (asyncio.CancelledError, httpx.TimeoutException):
        logger.warning(
            "Ollama requirements interrupted phase=%s elapsed_s=%.1f json_chars=%s",
            phase,
            time.monotonic() - started,
            chars,
        )
        raise


class OllamaProvider:

    def __init__(self, settings: Settings):
        self.settings = settings

    async def parse(self, message: str) -> dict:
        return _decode(json.dumps(await self.complete_json(_SYSTEM, message)))

    async def complete_json(self, system: str, message: str) -> dict:
        async with httpx.AsyncClient(timeout=request_timeout()) as client:
            schema = research_response_schema.get()
            extraction = research_progress.get() is not None
            controlled = extraction or (
                schema is not None
                and research_stage.get()
                in ("plan generation", "plan repair", "design", "revision")
            )
            metadata = None
            if controlled:
                logging.getLogger("uvicorn.error").info(
                    "Ollama requirements phase=reading_model_metadata"
                )
                try:
                    metadata = await _ollama_metadata(client, self.settings)
                except httpx.HTTPStatusError as error:
                    numeric_context = os.getenv(
                        "GEOFATHOM_RESEARCH_OLLAMA_CONTEXT", "auto"
                    ).strip().lower() not in ("max", "auto")
                    if (
                        not numeric_context
                        or error.response.status_code not in (404, 405, 501)
                    ):
                        raise
                    metadata = {}
            payload = {
                "model": self.settings.llm_model,
                "messages": [
                    {"role": "system", "content": system},
                    {"role": "user", "content": message},
                ],
                "stream": extraction,
                "format": schema if schema is not None else "json",
                "options": await _ollama_research_options(
                    client, self.settings, metadata
                )
                if schema is not None
                else {"temperature": 0},
            }
            url = f"{self.settings.ollama_url}/api/chat"
            if controlled:
                think = _ollama_think(metadata or {})
                if think is not None:
                    payload["think"] = think
                if extraction:
                    return await _stream_requirements(client, url, payload)
            response = await client.post(url, json=payload)
            response.raise_for_status()
            try:
                body = response.json()
            except ValueError as error:
                raise ModelOutputError(
                    "Ollama returned an invalid JSON envelope."
                ) from error
            return _structured_response(body, ollama=True)


class OpenAICompatibleProvider:

    def __init__(self, settings: Settings):
        self.settings = settings

    async def parse(self, message: str) -> dict:
        return _decode(json.dumps(await self.complete_json(_SYSTEM, message)))

    async def complete_json(self, system: str, message: str) -> dict:
        headers = {}
        if self.settings.openai_api_key:
            headers["Authorization"] = f"Bearer {self.settings.openai_api_key}"
        payload = {
            "model": self.settings.llm_model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": message},
            ],
            "temperature": 0,
        }
        if self.settings.llm_provider == "groq":
            # Groq GPT-OSS supports JSON object mode and constrained output.
            payload["response_format"] = {"type": "json_object"}
            payload["max_completion_tokens"] = min(
                16384,
                research_output_limit.get()
                or (1024 if system == _SYSTEM else 4096),
            )
            payload["reasoning_effort"] = "low"
        if (
            research_response_schema.get() is not None
            and self.settings.llm_provider != "groq"
        ):
            # JSON-object mode is widely supported but not guaranteed by every
            # compatible gateway. Do not assume native JSON Schema support.
            payload["max_tokens"] = research_output_limit.get() or 8192
        async with httpx.AsyncClient(
            timeout=request_timeout(), follow_redirects=False
        ) as client:
            response = await client.post(
                f"{self.settings.openai_base_url}/chat/completions",
                headers=headers,
                json=payload,
            )
            response.raise_for_status()
            try:
                body = response.json()
            except ValueError as error:
                raise ModelOutputError(
                    "Model returned an invalid JSON envelope."
                ) from error
            return _structured_response(body)


def _json_object(value: str, *, research: bool = False) -> dict:
    if not isinstance(value, str) or not value.strip():
        raise ModelOutputError("Model returned empty structured content.")
    if len(value) > (256_000 if research else 64_000):
        raise ModelOutputError(
            "Model response exceeds the structured output budget."
        )
    text = value.strip()
    fence = chr(96) * 3
    if text.startswith(fence):
        text = text.split("\n", 1)[-1].rsplit(fence, 1)[0].strip()
    try:
        result = json.loads(
            text,
            parse_constant=lambda _: (_ for _ in ()).throw(
                ValueError("Nonfinite JSON number")
            ),
        )
    except ValueError as error:
        raise ModelOutputError(
            "Model returned malformed structured JSON."
        ) from error
    if not isinstance(result, dict):
        raise ModelOutputError("Model did not return a JSON object.")
    return result


def _decode(value: str) -> dict:
    result = _json_object(value)
    action, query = result.get("action"), result.get("query")
    if action not in {"locate", "discover"} or not isinstance(query, str):
        raise ValueError("Model returned an unsupported action.")
    return {
        "action": action,
        "query": query.strip()[:200],
        "explanation": str(result.get("explanation", ""))[:300],
    }


def get_provider(
    settings: Settings, profile: Literal['default', 'analysis'] = 'default'
) -> IntentProvider | None:
    if profile == 'analysis':
        if not settings.analysis_model or settings.analysis_provider == 'none':
            return None
        settings = replace(
            settings,
            llm_provider=settings.analysis_provider,
            llm_model=settings.analysis_model,
            openai_base_url=settings.analysis_base_url,
            ollama_url=settings.analysis_ollama_url,
        )
    if not settings.llm_model:
        return None
    if settings.llm_provider == "ollama":
        return OllamaProvider(settings)
    if settings.llm_provider == "openai-compatible":
        return OpenAICompatibleProvider(settings)
    if settings.llm_provider == "groq":
        if not settings.groq_api_key:
            return None
        return OpenAICompatibleProvider(
            replace(
                settings,
                openai_base_url="https://api.groq.com/openai/v1",
                openai_api_key=settings.groq_api_key,
            )
        )
    if settings.llm_provider == "gemini":
        if not settings.gemini_api_key:
            return None
        return OpenAICompatibleProvider(
            replace(
                settings,
                openai_base_url="https://generativelanguage.googleapis.com/v1beta/openai",
                openai_api_key=settings.gemini_api_key,
            )
        )
    return None
