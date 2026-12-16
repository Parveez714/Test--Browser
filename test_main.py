import json
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from main import (
    AgentStepRequest,
    AGENTS_HTML,
    _is_transient_gemini_error,
    _parse_json_object,
    generate_step_with_retry,
    next_agent_step,
)


def test_is_transient_gemini_error():
    assert _is_transient_gemini_error(RuntimeError("503 UNAVAILABLE"))
    assert _is_transient_gemini_error(RuntimeError("429 RESOURCE_EXHAUSTED"))
    assert _is_transient_gemini_error(TimeoutError("Request timed out"))
    assert not _is_transient_gemini_error(ValueError("400 INVALID_ARGUMENT"))


def test_generate_step_with_retry_exponential_backoff():
    sleeps: list[float] = []
    attempts = {"count": 0}

    def fake_generate(**kwargs):
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise RuntimeError("503 Service Unavailable")
        return SimpleNamespace(text='{"done": false, "plan": [{"action": "get_dom"}]}')

    client = SimpleNamespace(models=SimpleNamespace(generate_content=fake_generate))
    res = generate_step_with_retry(
        client=client,
        model_name="gemini-2.5-flash",
        contents="{}",
        config={},
        max_retries=3,
        base_delay=1.0,
        sleep_fn=sleeps.append,
    )
    assert attempts["count"] == 3
    assert sleeps == [1.0, 2.0]
    assert json.loads(res.text)["plan"][0]["action"] == "get_dom"


def test_generate_step_with_retry_stops_on_non_transient():
    sleeps: list[float] = []

    def fake_generate(**kwargs):
        raise ValueError("400 Bad Request")

    client = SimpleNamespace(models=SimpleNamespace(generate_content=fake_generate))
    with pytest.raises(ValueError, match="400 Bad Request"):
        generate_step_with_retry(
            client=client,
            model_name="gemini-2.5-flash",
            contents="{}",
            config={},
            max_retries=3,
            base_delay=1.0,
            sleep_fn=sleeps.append,
        )
    assert sleeps == []


def test_next_agent_step_returns_plan_after_503(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    calls = {"count": 0}

    def fake_generate(**kwargs):
        calls["count"] += 1
        if calls["count"] == 1:
            raise RuntimeError("503 UNAVAILABLE")
        return SimpleNamespace(
            text=json.dumps({
                "done": False,
                "thought": "Fill form and submit",
                "plan": [
                    {"action": "type", "selector": "#name", "text": "Alice"},
                    {"action": "click", "selector": "#agree", "expectedChecked": True},
                ],
            })
        )

    fake_client = SimpleNamespace(models=SimpleNamespace(generate_content=fake_generate))
    monkeypatch.setattr("main.genai.Client", lambda api_key: fake_client)
    monkeypatch.setattr("main.time.sleep", lambda _: None)

    result = next_agent_step(AgentStepRequest(prompt="Fill form", tabId=1))
    assert calls["count"] == 2
    assert result["done"] is False
    assert len(result["plan"]) == 2


def test_agents_html_supports_plan_and_reobserve():
    assert "step.plan" in AGENTS_HTML
    assert 'action: "get_dom"' in AGENTS_HTML


def test_parse_json_object_ignores_trailing_extra_data():
    raw = '```json\n{"done": false, "thought": "ok", "plan": [{"action": "get_dom"}]}\n{"ignored": true}\n```'
    parsed = _parse_json_object(raw)
    assert parsed["done"] is False
    assert parsed["plan"] == [{"action": "get_dom"}]
