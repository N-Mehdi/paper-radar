"""Polite OAI-PMH client for arXiv.

Rules: at least 5 s between two requests, one connection, never parallel,
descriptive User-Agent, Retry-After or capped backoff on 503/429, stop on 403.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from datetime import UTC, date, datetime
from email.utils import parsedate_to_datetime

import httpx

from paper_radar.ingest.oai_errors import (
    OaiError,
    OaiForbiddenError,
    OaiProtocolError,
    OaiRetryExhaustedError,
)
from paper_radar.ingest.oai_parser import OaiPage, parse_page

BASE_URL = "https://oaipmh.arxiv.org/oai"
METADATA_PREFIX = "arXivRaw"
RETRYABLE_STATUS = (429, 503)

log = logging.getLogger(__name__)


__all__ = [
    "ClientPolicy",
    "OaiClient",
    "OaiError",
    "OaiForbiddenError",
    "OaiProtocolError",
    "OaiRetryExhaustedError",
]


@dataclass(frozen=True)
class ClientPolicy:
    min_interval: float = 5.0
    backoff: tuple[float, ...] = (30.0, 60.0, 120.0)
    # Longer Retry-After values fail the task instead of blocking it.
    max_retry_after: float = 600.0
    timeout: float = 120.0


def retry_after_seconds(value: str | None, now: datetime | None = None) -> float | None:
    """Seconds from a Retry-After header, None when absent, invalid or not positive."""
    if value is None:
        return None
    text = value.strip()
    if text.isdigit():
        seconds = float(text)
    else:
        try:
            when = parsedate_to_datetime(text)
        except (TypeError, ValueError):
            return None
        if when.tzinfo is None:
            when = when.replace(tzinfo=UTC)
        if now is None:
            now = datetime.now(UTC)
        seconds = (when - now).total_seconds()
    if seconds <= 0:
        return None
    return seconds


class OaiClient:
    def __init__(
        self,
        user_agent: str,
        base_url: str = BASE_URL,
        policy: ClientPolicy | None = None,
        transport: httpx.BaseTransport | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if user_agent.strip() == "":
            raise ValueError("a descriptive User-Agent is required")
        self.base_url = base_url
        self.policy = policy if policy is not None else ClientPolicy()
        self._clock = clock
        self._sleep = sleep
        self._last_request_end: float | None = None
        self.requests_sent = 0
        # One connection at most, redirects are not followed silently.
        self._http = httpx.Client(
            headers={"User-Agent": user_agent},
            timeout=self.policy.timeout,
            limits=httpx.Limits(max_connections=1, max_keepalive_connections=1),
            follow_redirects=False,
            transport=transport,
        )

    def close(self) -> None:
        self._http.close()

    def __enter__(self) -> OaiClient:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()

    def _wait_turn(self) -> None:
        if self._last_request_end is None:
            return
        elapsed = self._clock() - self._last_request_end
        remaining = self.policy.min_interval - elapsed
        if remaining > 0:
            self._sleep(remaining)

    def _send(self, params: dict[str, str]) -> httpx.Response:
        self._wait_turn()
        log.info("OAI request %d: %s", self.requests_sent + 1, params)
        try:
            return self._http.get(self.base_url, params=params)
        finally:
            self.requests_sent += 1
            self._last_request_end = self._clock()

    def fetch(self, params: dict[str, str]) -> str:
        """One OAI-PMH request with throttling rules. Returns the XML text."""
        attempt = 0
        while True:
            try:
                response = self._send(params)
            except httpx.TransportError as exc:
                delay = self._next_backoff(attempt, f"network error: {exc}")
                attempt += 1
                self._sleep(delay)
                continue

            status = response.status_code
            if status == 200:
                return response.text
            if status == 403:
                raise OaiForbiddenError("HTTP 403 from arXiv OAI-PMH, harvesting stopped")
            if status in RETRYABLE_STATUS:
                header = response.headers.get("Retry-After")
                delay = retry_after_seconds(header)
                if delay is not None:
                    if delay > self.policy.max_retry_after:
                        raise OaiRetryExhaustedError(
                            f"HTTP {status} with Retry-After {delay:.0f} s, above the limit"
                        )
                    if attempt >= len(self.policy.backoff):
                        raise OaiRetryExhaustedError(f"HTTP {status} after {attempt} retries")
                else:
                    delay = self._next_backoff(attempt, f"HTTP {status}")
                log.warning("HTTP %s, waiting %.0f s before retry %d", status, delay, attempt + 1)
                attempt += 1
                self._sleep(delay)
                continue
            raise OaiError(f"unexpected HTTP {status} from arXiv OAI-PMH")

    def _next_backoff(self, attempt: int, reason: str) -> float:
        if attempt >= len(self.policy.backoff):
            raise OaiRetryExhaustedError(f"{reason} after {attempt} retries")
        return self.policy.backoff[attempt]

    def list_records(self, day: date, metadata_prefix: str = METADATA_PREFIX) -> Iterator[OaiPage]:
        """All ListRecords pages for records whose datestamp is this day."""
        params = {
            "verb": "ListRecords",
            "metadataPrefix": metadata_prefix,
            "from": day.isoformat(),
            "until": day.isoformat(),
        }
        while True:
            page = parse_page(self.fetch(params))
            yield page
            if page.resumption_token is None:
                return
            params = {"verb": "ListRecords", "resumptionToken": page.resumption_token}
