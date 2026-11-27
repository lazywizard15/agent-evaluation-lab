from __future__ import annotations

from dataclasses import dataclass, asdict
import json
import time
from typing import Any
from urllib import request, error


@dataclass(frozen=True)
class CompletionResult:
    text: str
    model: str
    latency_ms: float
    input_tokens: int | None = None
    output_tokens: int | None = None
    request_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class OpenAICompatibleClient:
    """Minimal OpenAI-compatible chat-completions client."""

    def __init__(self, base_url: str, api_key: str, model: str, timeout_s: float = 30.0, temperature: float = 0.0, max_tokens: int = 128) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self.temperature = temperature
        self.max_tokens = max_tokens

    def complete(self, messages: list[dict[str, str]]) -> CompletionResult:
        payload = json.dumps({"model": self.model, "messages": messages, "temperature": self.temperature, "max_tokens": self.max_tokens}).encode("utf-8")
        req = request.Request(f"{self.base_url}/chat/completions", data=payload, method="POST", headers={"Content-Type":"application/json","Authorization":f"Bearer {self.api_key}"})
        started = time.perf_counter()
        try:
            with request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8")
                request_id = resp.headers.get("x-request-id")
        except error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(f"LLM HTTP {exc.code}: {body[:500]}") from exc
        except error.URLError as exc:
            raise RuntimeError(f"LLM request failed: {exc.reason}") from exc
        latency_ms = (time.perf_counter() - started) * 1000.0
        data = json.loads(raw)
        text = data.get("choices", [{}])[0].get("message", {}).get("content")
        if not isinstance(text, str) or not text.strip():
            raise RuntimeError("LLM response did not contain choices[0].message.content")
        usage = data.get("usage") or {}
        return CompletionResult(text=text, model=str(data.get("model") or self.model), latency_ms=round(latency_ms,3), input_tokens=_maybe_int(usage.get("prompt_tokens")), output_tokens=_maybe_int(usage.get("completion_tokens")), request_id=request_id)


def _maybe_int(value: Any) -> int | None:
    try:
        return int(value) if value is not None else None
    except (TypeError, ValueError):
        return None
