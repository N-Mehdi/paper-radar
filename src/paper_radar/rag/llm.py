"""Chat model client: any object with the complete method of ChatModel can replace it.

HttpChatModel calls an OpenAI compatible chat completions API, Groq by default (LLM_BASE_URL).
It stays under the free quotas: at most REQUESTS_PER_MINUTE requests in any minute, and no
request before the tokens it needs are available, from the x-ratelimit headers of the last
answer. An HTTP 429 is retried after Retry-After, or after a capped exponential wait, until
max_wait_seconds is spent. A daily quota is not waited for: LLMDailyQuotaError is raised at
once. The key is never part of a message or of an error.
"""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from collections import deque
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from paper_radar.config import MissingSettingError

DEFAULT_BASE_URL = "https://api.groq.com/openai/v1"
DEFAULT_MODEL = "openai/gpt-oss-120b"
# Free plan of Groq, per model: 10 requests and 8,000 tokens per minute, 100 requests and
# 200,000 tokens per day. The token limit per minute is read from the answers.
REQUESTS_PER_MINUTE = 10
WINDOW_SECONDS = 60.0
# Low estimate, to ask for enough tokens: English text has about 4 characters per token.
CHARS_PER_TOKEN = 3.5
DEFAULT_REASONING = "low"
# Value of LLM_REASONING_EFFORT for servers that refuse the reasoning parameters.
NO_REASONING_PARAMETER = "off"
FIRST_WAIT_SECONDS = 2.0
LONGEST_WAIT_SECONDS = 60.0
TIMEOUT_SECONDS = 120.0
# Attempts on network errors and 5xx; a 429 is bounded by max_wait_seconds instead.
ATTEMPTS = 3
MAX_TOKENS = 1000
DAILY = re.compile(r"per day|\b[RT]PD\b", re.IGNORECASE)

Message = dict[str, str]


class LLMError(RuntimeError):
    """The model did not give a usable answer."""


class LLMRateLimitError(LLMError):
    """Still limited after the allowed wait."""


class LLMDailyQuotaError(LLMRateLimitError):
    """The quota of the day is spent; retry_after is in seconds, None when unknown."""

    def __init__(self, message: str, retry_after: float | None = None) -> None:
        super().__init__(message)
        self.retry_after = retry_after


class LLMOutputError(LLMError):
    """The model answered, but not in the expected format."""


@dataclass(frozen=True)
class Reply:
    text: str
    model: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0
    # Time spent waiting for the rate limit, not for the model.
    waited_seconds: float = 0.0


class ChatModel(Protocol):
    def complete(
        self, messages: list[Message], json_output: bool = False, max_tokens: int = MAX_TOKENS
    ) -> Reply: ...


def retry_after(response: httpx.Response) -> float | None:
    """Seconds given by Retry-After, None when absent or not a positive number."""
    try:
        seconds = float(response.headers.get("Retry-After", ""))
    except ValueError:
        return None
    return seconds if 0 < seconds < float("inf") else None


def error_details(response: httpx.Response) -> tuple[str, str]:
    """(code, message) of an error body, empty when absent."""
    try:
        error = response.json()["error"]
        return str(error.get("code") or error.get("type") or ""), str(error.get("message") or "")
    except (ValueError, KeyError, TypeError, AttributeError):
        return "", ""


def header_number(response: httpx.Response, name: str) -> float | None:
    try:
        value = float(response.headers.get(name, ""))
    except ValueError:
        return None
    return value if math.isfinite(value) and value >= 0 else None


def estimate_tokens(messages: list[Message], max_tokens: int) -> int:
    """Tokens counted by the limit: the prompt and the longest answer."""
    characters = 0
    for message in messages:
        characters += len(message["content"])
    return math.ceil(characters / CHARS_PER_TOKEN) + max_tokens


class HttpChatModel:
    def __init__(
        self,
        api_key: str,
        model: str = DEFAULT_MODEL,
        base_url: str = DEFAULT_BASE_URL,
        max_wait_seconds: float = 60.0,
        reasoning_effort: str | None = DEFAULT_REASONING,
        requests_per_minute: int = REQUESTS_PER_MINUTE,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.model = model
        self.max_wait_seconds = max_wait_seconds
        self.reasoning_effort = reasoning_effort
        self.requests_per_minute = requests_per_minute
        self.clock = clock
        self.sleep = sleep
        self.lock = threading.Lock()
        # Start of the last requests, sent or reserved.
        self.starts: deque[float] = deque()
        self.blocked_until: float | None = None
        # Token bucket of the server: tokens left at a time, None before the first answer.
        self.token_limit: float | None = None
        self.tokens_left = 0.0
        self.tokens_at = 0.0
        self.http = httpx.Client(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=TIMEOUT_SECONDS,
            transport=transport,
        )

    def close(self) -> None:
        self.http.close()

    def reserve(self, tokens: int) -> float:
        """Seconds to wait before a request of this many tokens. The slot is taken."""
        with self.lock:
            now = self.clock()
            start = now
            if self.blocked_until is not None:
                start = max(start, self.blocked_until)
            if len(self.starts) >= self.requests_per_minute:
                start = max(start, self.starts[-self.requests_per_minute] + WINDOW_SECONDS)
            if self.token_limit:
                rate = self.token_limit / WINDOW_SECONDS
                needed = min(tokens, self.token_limit)
                start = max(start, self.tokens_at + (needed - self.tokens_left) / rate)
                refilled = self.tokens_left + (start - self.tokens_at) * rate
                self.tokens_left = min(refilled, self.token_limit) - needed
                self.tokens_at = start
            self.starts.append(start)
            while len(self.starts) > self.requests_per_minute:
                self.starts.popleft()
            return start - now

    def update_tokens(self, response: httpx.Response) -> None:
        limit = header_number(response, "x-ratelimit-limit-tokens")
        left = header_number(response, "x-ratelimit-remaining-tokens")
        if limit and left is not None:
            with self.lock:
                self.token_limit = limit
                self.tokens_left = left
                self.tokens_at = self.clock()

    def delay_all(self, seconds: float) -> None:
        """No request of any thread before this many seconds."""
        with self.lock:
            until = self.clock() + seconds
            if self.blocked_until is None or until > self.blocked_until:
                self.blocked_until = until

    def body(self, messages: list[Message], json_output: bool, max_tokens: int) -> dict[str, Any]:
        values: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": 0,
            "max_tokens": max_tokens,
        }
        if self.reasoning_effort is not None:
            values["reasoning_effort"] = self.reasoning_effort
            values["include_reasoning"] = False
        if json_output:
            values["response_format"] = {"type": "json_object"}
        return values

    def complete(
        self, messages: list[Message], json_output: bool = False, max_tokens: int = MAX_TOKENS
    ) -> Reply:
        body = self.body(messages, json_output, max_tokens)
        tokens = estimate_tokens(messages, max_tokens)
        waited = 0.0
        limited = 0
        failures = 0
        while True:
            pause = self.reserve(tokens)
            if waited + pause > self.max_wait_seconds:
                raise LLMRateLimitError(f"rate limit still reached after {waited:.0f} s")
            if pause > 0:
                self.sleep(pause)
                waited += pause
            try:
                response = self.http.post("/chat/completions", json=body)
            except httpx.TransportError as exc:
                failures += 1
                if failures == ATTEMPTS:
                    raise LLMError(f"model unreachable: {type(exc).__name__}") from exc
                self.delay_all(FIRST_WAIT_SECONDS * failures)
                continue
            self.update_tokens(response)
            if response.status_code == 200:
                return self.read(response, waited)
            code, message = error_details(response)
            if response.status_code == 429:
                delay = retry_after(response)
                no_request_left = header_number(response, "x-ratelimit-remaining-requests") == 0
                if DAILY.search(message) or no_request_left:
                    raise LLMDailyQuotaError(f"daily quota of {self.model} reached", delay)
                if delay is None:
                    delay = min(FIRST_WAIT_SECONDS * 2**limited, LONGEST_WAIT_SECONDS)
                limited += 1
                self.delay_all(delay)
                continue
            if response.status_code >= 500:
                failures += 1
                if failures == ATTEMPTS:
                    raise LLMError(f"model error: HTTP {response.status_code}")
                self.delay_all(FIRST_WAIT_SECONDS * failures)
                continue
            if code == "json_validate_failed":
                raise LLMOutputError("the answer is not valid JSON")
            detail = f" ({code})" if code else ""
            raise LLMError(f"model refused the request: HTTP {response.status_code}{detail}")

    def read(self, response: httpx.Response, waited: float) -> Reply:
        try:
            body = response.json()
            text = body["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError) as exc:
            raise LLMOutputError("unexpected answer format") from exc
        if not isinstance(text, str) or not text.strip():
            raise LLMOutputError("empty answer")
        usage = body.get("usage") or {}
        return Reply(
            text=text.strip(),
            model=body.get("model") or self.model,
            prompt_tokens=int(usage.get("prompt_tokens") or 0),
            completion_tokens=int(usage.get("completion_tokens") or 0),
            waited_seconds=waited,
        )


def parse_json(text: str) -> dict[str, Any]:
    """JSON object of an answer, with or without a Markdown fence around it."""
    begin = text.find("{")
    end = text.rfind("}")
    if begin == -1 or end < begin:
        raise LLMOutputError("the answer is not a JSON object")
    try:
        return json.loads(text[begin : end + 1])
    except ValueError as exc:
        raise LLMOutputError("the answer is not valid JSON") from exc


def from_environment(
    environ: Mapping[str, str] | None = None,
    model_variable: str = "LLM_MODEL",
    default_model: str = DEFAULT_MODEL,
    max_wait_seconds: float = 60.0,
    default_reasoning: str = DEFAULT_REASONING,
) -> HttpChatModel:
    if environ is None:
        environ = os.environ
    api_key = environ.get("LLM_API_KEY", "").strip()
    if not api_key:
        raise MissingSettingError("missing environment variables: LLM_API_KEY")
    reasoning: str | None = environ.get("LLM_REASONING_EFFORT", "").strip() or default_reasoning
    if reasoning == NO_REASONING_PARAMETER:
        reasoning = None
    return HttpChatModel(
        api_key,
        model=environ.get(model_variable, "").strip() or default_model,
        base_url=environ.get("LLM_BASE_URL", "").strip() or DEFAULT_BASE_URL,
        max_wait_seconds=max_wait_seconds,
        reasoning_effort=reasoning,
    )
