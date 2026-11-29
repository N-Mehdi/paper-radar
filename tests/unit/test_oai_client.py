"""OAI client rules against a fake server (httpx.MockTransport) and a fake clock. No network."""

from datetime import date

import httpx
import pytest

from paper_radar.ingest.oai_client import (
    ClientPolicy,
    OaiClient,
    OaiError,
    OaiForbiddenError,
    OaiRetryExhaustedError,
    retry_after_seconds,
)

USER_AGENT = "paper-radar/test (+https://example.org; mailto:someone@example.org)"

PAGE_WITH_TOKEN = """<?xml version="1.0" encoding="UTF-8"?>
<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/"><ListRecords>
<resumptionToken>verb%3DListRecords%26skip%3D1</resumptionToken>
</ListRecords></OAI-PMH>"""

LAST_PAGE = """<?xml version="1.0" encoding="UTF-8"?>
<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/"><ListRecords>
<resumptionToken/>
</ListRecords></OAI-PMH>"""

NO_RECORDS = """<?xml version="1.0" encoding="UTF-8"?>
<OAI-PMH xmlns="http://www.openarchives.org/OAI/2.0/">
<error code="noRecordsMatch">empty</error></OAI-PMH>"""


class FakeClock:
    """Time only moves when the client sleeps."""

    def __init__(self):
        self.now = 1000.0
        self.sleeps = []

    def clock(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds


class FakeServer:
    """Answers with a scripted list of responses and records when each request arrives."""

    def __init__(self, clock, responses):
        self.clock = clock
        self.responses = list(responses)
        self.times = []
        self.requests = []

    def handler(self, request):
        self.times.append(self.clock.now)
        self.requests.append(request)
        if not self.responses:
            raise AssertionError("unexpected extra request")
        return self.responses.pop(0)


def make_client(responses, policy=None):
    clock = FakeClock()
    server = FakeServer(clock, responses)
    client = OaiClient(
        USER_AGENT,
        base_url="https://oai.test/oai",
        policy=policy,
        transport=httpx.MockTransport(server.handler),
        clock=clock.clock,
        sleep=clock.sleep,
    )
    return client, server, clock


def gaps(times):
    found = []
    previous = None
    for value in times:
        if previous is not None:
            found.append(value - previous)
        previous = value
    return found


def test_minimum_interval_between_requests():
    responses = []
    for _ in range(4):
        responses.append(httpx.Response(200, text=NO_RECORDS))
    client, server, _ = make_client(responses)
    for _ in range(4):
        client.fetch({"verb": "Identify"})
    assert len(server.times) == 4
    for gap in gaps(server.times):
        assert gap >= 5.0


def test_interval_also_holds_across_pages():
    responses = [httpx.Response(200, text=PAGE_WITH_TOKEN), httpx.Response(200, text=LAST_PAGE)]
    client, server, _ = make_client(responses)
    pages = list(client.list_records(date(2026, 11, 25)))
    assert len(pages) == 2
    assert gaps(server.times) == [5.0]
    first = server.requests[0].url.params
    assert first["from"] == "2026-11-25"
    assert first["until"] == "2026-11-25"
    assert first["metadataPrefix"] == "arXivRaw"
    second = server.requests[1].url.params
    assert second["resumptionToken"] == "verb%3DListRecords%26skip%3D1"
    assert "metadataPrefix" not in second


def test_no_wait_when_previous_request_is_old_enough():
    responses = [httpx.Response(200, text=NO_RECORDS), httpx.Response(200, text=NO_RECORDS)]
    client, _, clock = make_client(responses)
    client.fetch({"verb": "Identify"})
    clock.now += 60.0
    client.fetch({"verb": "Identify"})
    assert clock.sleeps == []


def test_403_stops_at_once_without_retry():
    responses = [httpx.Response(403), httpx.Response(200, text=NO_RECORDS)]
    client, server, clock = make_client(responses)
    with pytest.raises(OaiForbiddenError):
        client.fetch({"verb": "Identify"})
    assert len(server.requests) == 1
    assert clock.sleeps == []


def test_403_on_second_page_stops_the_harvest():
    responses = [httpx.Response(200, text=PAGE_WITH_TOKEN), httpx.Response(403)]
    client, server, _ = make_client(responses)
    with pytest.raises(OaiForbiddenError):
        list(client.list_records(date(2026, 11, 25)))
    assert len(server.requests) == 2


def test_user_agent_is_ours():
    client, server, _ = make_client([httpx.Response(200, text=NO_RECORDS)])
    client.fetch({"verb": "Identify"})
    assert server.requests[0].headers["User-Agent"] == USER_AGENT


def test_empty_user_agent_is_refused():
    with pytest.raises(ValueError):
        OaiClient("  ")


def test_retry_after_is_respected():
    responses = [
        httpx.Response(503, headers={"Retry-After": "42"}),
        httpx.Response(200, text=NO_RECORDS),
    ]
    client, server, clock = make_client(responses)
    client.fetch({"verb": "Identify"})
    assert clock.sleeps[0] == 42
    assert gaps(server.times) == [42.0]


def test_backoff_without_retry_after_then_clean_failure():
    responses = []
    for _ in range(4):
        responses.append(httpx.Response(429))
    client, server, clock = make_client(responses)
    with pytest.raises(OaiRetryExhaustedError):
        client.fetch({"verb": "Identify"})
    assert clock.sleeps == [30.0, 60.0, 120.0]
    assert len(server.requests) == 4


def test_zero_retry_after_falls_back_to_backoff():
    responses = [httpx.Response(503, headers={"Retry-After": "0"}), httpx.Response(200, text="ok")]
    client, _, clock = make_client(responses)
    client.fetch({"verb": "Identify"})
    assert clock.sleeps == [30.0]


def test_too_long_retry_after_fails_instead_of_blocking():
    responses = [httpx.Response(503, headers={"Retry-After": "3600"})]
    client, _, clock = make_client(responses)
    with pytest.raises(OaiRetryExhaustedError):
        client.fetch({"verb": "Identify"})
    assert clock.sleeps == []


def test_redirects_are_not_followed():
    responses = [httpx.Response(301, headers={"Location": "https://elsewhere.test/"})]
    client, server, _ = make_client(responses)
    with pytest.raises(OaiError):
        client.fetch({"verb": "Identify"})
    assert len(server.requests) == 1


def test_network_errors_use_the_backoff():
    clock = FakeClock()
    calls = []

    def handler(request):
        calls.append(clock.now)
        if len(calls) == 1:
            raise httpx.ConnectError("down", request=request)
        return httpx.Response(200, text=NO_RECORDS)

    client = OaiClient(
        USER_AGENT,
        transport=httpx.MockTransport(handler),
        clock=clock.clock,
        sleep=clock.sleep,
        policy=ClientPolicy(),
    )
    client.fetch({"verb": "Identify"})
    assert clock.sleeps == [30.0]


def test_retry_after_parsing():
    assert retry_after_seconds(None) is None
    assert retry_after_seconds("12") == 12
    assert retry_after_seconds("0") is None
    assert retry_after_seconds("soon") is None
    from datetime import UTC, datetime

    now = datetime(2026, 11, 28, 12, 0, 0, tzinfo=UTC)
    assert retry_after_seconds("Sat, 28 Nov 2026 12:01:00 GMT", now=now) == 60
    assert retry_after_seconds("Sat, 28 Nov 2026 11:00:00 GMT", now=now) is None
