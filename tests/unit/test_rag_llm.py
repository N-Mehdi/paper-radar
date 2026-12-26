"""Chat model client: rate limits, retries and errors, with a fake transport and clock."""

import httpx
import pytest

from paper_radar.config import MissingSettingError
from paper_radar.rag import llm

KEY = "secret-key"
MESSAGES = [{"role": "user", "content": "hello"}]


class FakeClock:
    """Time only moves when the client sleeps."""

    def __init__(self):
        self.now = 0.0
        self.sleeps = []

    def __call__(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


def good(text="answer"):
    return httpx.Response(
        200,
        json={
            "model": "m-1",
            "choices": [{"message": {"content": text}}],
            "usage": {"prompt_tokens": 7, "completion_tokens": 3},
        },
    )


def make_model(responses, max_wait_seconds=100.0):
    clock = FakeClock()
    requests = []

    def handler(request):
        requests.append(request)
        response = responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response

    model = llm.HttpChatModel(
        KEY,
        model="m",
        base_url="https://llm.test/v1",
        max_wait_seconds=max_wait_seconds,
        requests_per_minute=2,
        transport=httpx.MockTransport(handler),
        clock=clock,
        sleep=clock.sleep,
    )
    return model, clock, requests


def test_answer_and_usage():
    model, clock, requests = make_model([good()])
    reply = model.complete(MESSAGES)
    assert (reply.text, reply.model) == ("answer", "m-1")
    assert (reply.prompt_tokens, reply.completion_tokens) == (7, 3)
    assert reply.waited_seconds == 0
    assert clock.sleeps == []
    assert str(requests[0].url) == "https://llm.test/v1/chat/completions"
    assert b"response_format" not in requests[0].content


def test_requests_per_minute():
    model, clock, requests = make_model([good(), good(), good()])
    model.complete(MESSAGES)
    clock.now = 10.0
    model.complete(MESSAGES, json_output=True)
    assert clock.sleeps == []
    assert b"json_object" in requests[1].content
    # The third request waits until the first one is a minute old.
    assert model.complete(MESSAGES).waited_seconds == 50.0


def test_tokens_per_minute_follow_the_headers():
    first = good()
    first.headers["x-ratelimit-limit-tokens"] = "6000"
    first.headers["x-ratelimit-remaining-tokens"] = "500"
    model, clock, _ = make_model([first, good()])
    model.complete(MESSAGES)
    # 2 tokens of prompt and 1,000 of answer, at 100 tokens per second.
    model.complete(MESSAGES, max_tokens=1000)
    assert clock.sleeps == [pytest.approx(5.02)]


def test_daily_quota_is_not_waited_for():
    body = {"error": {"message": "Rate limit reached on tokens per day (TPD)", "code": "x"}}
    by_message = httpx.Response(429, json=body, headers={"Retry-After": "861"})
    by_header = httpx.Response(429, headers={"x-ratelimit-remaining-requests": "0"})
    for response, seconds in ((by_message, 861.0), (by_header, None)):
        model, clock, requests = make_model([response])
        with pytest.raises(llm.LLMDailyQuotaError) as caught:
            model.complete(MESSAGES)
        assert caught.value.retry_after == seconds
        assert clock.sleeps == []
        assert len(requests) == 1


def test_reasoning_parameters():
    model, _, requests = make_model([good(), good()])
    model.complete(MESSAGES)
    assert b'"reasoning_effort":"low"' in requests[0].content
    model.reasoning_effort = None
    model.complete(MESSAGES)
    assert b"reasoning" not in requests[1].content


def test_429_honors_retry_after():
    limited = httpx.Response(429, headers={"Retry-After": "7"})
    model, clock, _ = make_model([limited, good()])
    assert model.complete(MESSAGES).waited_seconds == 7.0
    assert clock.sleeps == [7.0]


def test_429_backs_off_without_retry_after():
    responses = [httpx.Response(429), httpx.Response(429), httpx.Response(429), good()]
    model, clock, _ = make_model(responses)
    model.requests_per_minute = 10
    model.complete(MESSAGES)
    assert clock.sleeps == [2.0, 4.0, 8.0]


def test_429_stops_after_the_allowed_wait():
    responses = []
    for _ in range(10):
        responses.append(httpx.Response(429))
    model, clock, requests = make_model(responses, max_wait_seconds=10)
    model.requests_per_minute = 10
    with pytest.raises(llm.LLMRateLimitError):
        model.complete(MESSAGES)
    assert sum(clock.sleeps) <= 10
    assert len(requests) == 3


def test_server_and_network_errors_are_retried():
    model, _, requests = make_model([httpx.Response(503), httpx.ConnectError("down"), good()])
    assert model.complete(MESSAGES).text == "answer"
    assert len(requests) == 3
    model, _, _ = make_model([httpx.Response(500), httpx.Response(500), httpx.Response(500)])
    with pytest.raises(llm.LLMError, match="HTTP 500"):
        model.complete(MESSAGES)


def test_refused_requests_are_not_retried_and_hide_the_key():
    refused = httpx.Response(402, json={"error": {"code": "no_budget", "message": KEY}})
    model, _, requests = make_model([refused])
    with pytest.raises(llm.LLMError, match=r"HTTP 402 \(no_budget\)") as caught:
        model.complete(MESSAGES)
    assert len(requests) == 1
    assert KEY not in str(caught.value)


def test_invalid_json_mode_answer_can_be_asked_again():
    failed = httpx.Response(400, json={"error": {"code": "json_validate_failed"}})
    model, _, _ = make_model([failed])
    with pytest.raises(llm.LLMOutputError):
        model.complete(MESSAGES, json_output=True)


def test_unusable_answers():
    for response in (httpx.Response(200, json={"choices": []}), good("  ")):
        model, _, _ = make_model([response])
        with pytest.raises(llm.LLMError):
            model.complete(MESSAGES)


def test_parse_json():
    assert llm.parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    for text in ("nothing", "{broken}"):
        with pytest.raises(llm.LLMError):
            llm.parse_json(text)


def test_settings_from_the_environment():
    with pytest.raises(MissingSettingError, match="LLM_API_KEY"):
        llm.from_environment({})
    assert llm.from_environment({"LLM_API_KEY": KEY}).model == llm.DEFAULT_MODEL
    environ = {"LLM_API_KEY": KEY, "LLM_MODEL": "x", "LLM_BASE_URL": "http://local/v1/"}
    model = llm.from_environment(environ)
    assert model.model == "x"
    assert str(model.http.base_url) == "http://local/v1/"
    assert model.reasoning_effort == "low"
    environ["LLM_REASONING_EFFORT"] = "off"
    assert llm.from_environment(environ).reasoning_effort is None
