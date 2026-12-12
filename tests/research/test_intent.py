import pytest

from intelligence.intent import fallback_intent
from intelligence.llm import _decode


def test_chinese_area_request() -> None:
    result = fallback_intent(
        "\u8bf7\u5e2e\u6211\u6d4b\u91cf\u8679\u6865\u673a\u573a\u7684\u5360\u5730\u9762\u79ef"
    )
    assert result["action"] == "locate"
    assert "\u8679\u6865\u673a\u573a" in result["query"]
    assert "\u9762\u79ef" not in result["query"]


def test_spatial_filter_does_not_invent_results() -> None:
    assert (
        fallback_intent(
            "\u5bfb\u627e\u9762\u79ef\u8d85\u8fc720000\u5e73\u65b9\u7c73\u7684\u5efa\u7b51"
        )["action"]
        == "discover"
    )


def test_model_parser_rejects_invalid_actions() -> None:
    with pytest.raises(ValueError):
        _decode('{"action":"invent_coordinates","query":"airport"}')


def test_model_parser_accepts_structured_query() -> None:
    assert (
        _decode('{"action":"locate","query":"Hongqiao Airport"}')["query"]
        == "Hongqiao Airport"
    )


from core.config import Settings
from intelligence.llm import get_provider


def test_model_profiles_are_swappable():
    settings = Settings(
        llm_provider="ollama",
        llm_model="saluki",
        analysis_provider="openai-compatible",
        analysis_model="Qwen3.5-35B-A3B",
        analysis_base_url="http://localhost:8081/v1",
    )
    assert get_provider(settings).__class__.__name__ == "OllamaProvider"
    advanced = get_provider(settings, "analysis")
    assert advanced.__class__.__name__ == "OpenAICompatibleProvider"
    assert advanced.settings.llm_model == "Qwen3.5-35B-A3B"
    assert advanced.settings.openai_base_url == "http://localhost:8081/v1"


def test_advanced_profile_is_optional():
    assert get_provider(Settings(), "analysis") is None
