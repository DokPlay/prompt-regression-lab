"""Small OpenAI-compatible structured chat client. Never logs requests or replies."""

import json
import os
from urllib.parse import urlsplit

import httpx


class ModelError(RuntimeError):
    """Sanitized failure, safe to surface to the CLI."""


def complete(system: str, data: dict, schema: dict) -> dict:
    """One explicit model call. Application validators must still verify the result."""
    base = os.getenv("LLM_BASE_URL", "").strip().rstrip("/")
    model = os.getenv("LLM_MODEL", "").strip()
    key = os.getenv("LLM_API_KEY", "").strip()
    if not base or not model:
        raise ModelError("Set LLM_BASE_URL (including /v1) and LLM_MODEL.")
    try:
        parts = urlsplit(base)
        local = parts.hostname in ("localhost", "127.0.0.1", "::1")
        if (
            not parts.hostname
            or parts.username is not None
            or parts.query
            or parts.fragment
            or "\\" in base
            or parts.port == 0
        ):
            raise ValueError
        if parts.scheme != "https" and not (local and parts.scheme == "http"):
            raise ValueError
    except ValueError:
        raise ModelError(
            "Use HTTPS or a local loopback endpoint without credentials in its URL."
        ) from None
    if not local and not key:
        raise ModelError("Set LLM_API_KEY for a remote provider.")
    payload = {
        "model": model,
        "temperature": 0,
        "max_tokens": 1024,
        "messages": [
            {"role": "system", "content": system},
            {
                "role": "user",
                "content": json.dumps(data, ensure_ascii=False, allow_nan=False),
            },
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "result", "strict": True, "schema": schema},
        },
    }
    headers = {"Authorization": f"Bearer {key}"} if key else {}
    try:
        with httpx.Client(
            timeout=httpx.Timeout(60, connect=8),
            trust_env=False,
            follow_redirects=False,
        ) as client:
            response = client.post(
                base + "/chat/completions", json=payload, headers=headers
            )
            response.raise_for_status()
        choice = response.json()["choices"][0]
        if choice.get("finish_reason") not in (None, "stop") or choice["message"].get(
            "refusal"
        ):
            raise ModelError("The provider refused or truncated the reply.")
        content = choice["message"]["content"]
        if not isinstance(content, str) or len(content) > 65536:
            raise ValueError
        result = json.loads(content)
        if not isinstance(result, dict):
            raise TypeError
        return result
    except httpx.TimeoutException:
        raise ModelError("Model request timed out.") from None
    except httpx.HTTPStatusError as exc:
        raise ModelError(
            f"Model provider returned HTTP {exc.response.status_code}."
        ) from None
    except (httpx.HTTPError, UnicodeError):
        raise ModelError("Model connection failed.") from None
    except (
        KeyError,
        TypeError,
        IndexError,
        AttributeError,
        ValueError,
        RecursionError,
    ):
        raise ModelError("Invalid structured response from model.") from None
