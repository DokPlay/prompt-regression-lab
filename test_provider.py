"""Contract tests at the HTTP boundary. No provider account is needed."""

import json

import httpx
import pytest

from llm import ModelError, complete


@pytest.fixture
def endpoint(monkeypatch):
    monkeypatch.setenv("LLM_BASE_URL", "http://127.0.0.1:8080/v1/")
    monkeypatch.setenv("LLM_MODEL", "test-model")
    monkeypatch.delenv("LLM_API_KEY", raising=False)

    def serve(handler):
        original = httpx.Client
        monkeypatch.setattr(
            httpx,
            "Client",
            lambda **kw: original(transport=httpx.MockTransport(handler), **kw),
        )

    return serve


def test_wire_contract(endpoint):
    def handler(req):
        assert req.method == "POST"
        assert req.url.path == "/v1/chat/completions"
        assert "authorization" not in req.headers
        body = json.loads(req.content)
        assert body["response_format"]["json_schema"]["strict"]
        assert json.loads(body["messages"][1]["content"]) == {"code": 8}
        return httpx.Response(
            200, json={"choices": [{"message": {"content": '{"ok":true}'}}]}
        )

    endpoint(handler)
    assert complete("test", {"code": 8}, {"type": "object"}) == {"ok": True}


@pytest.mark.parametrize(
    "reply",
    [
        {},
        {"choices": []},
        {"choices": [{"message": {"content": "[]"}}]},
        {"choices": [{"message": {"content": "invalid"}}]},
        {"choices": [{"finish_reason": "length", "message": {"content": "{}"}}]},
    ],
)
def test_bad_replies(endpoint, reply):
    endpoint(lambda req: httpx.Response(200, json=reply))
    with pytest.raises(ModelError):
        complete("test", {}, {})


def test_no_echo(endpoint):
    endpoint(lambda req: httpx.Response(429, text="hidden input"))
    with pytest.raises(ModelError, match="429") as error:
        complete("test", {}, {})
    assert "hidden" not in str(error.value)


def test_timeout(endpoint):
    def timeout(req):
        raise httpx.ReadTimeout("details")

    endpoint(timeout)
    with pytest.raises(ModelError, match="timed out"):
        complete("test", {}, {})


@pytest.mark.parametrize(
    "url",
    [
        "http://outside.invalid",
        "https://x:y@example.invalid",
        "http://localhost.example.invalid",
        "http://localhost/v1?query=value",
    ],
)
def test_unsafe_base(endpoint, monkeypatch, url):
    monkeypatch.setenv("LLM_BASE_URL", url)
    endpoint(lambda req: pytest.fail("unexpected network"))
    with pytest.raises(ModelError):
        complete("test", {}, {})
