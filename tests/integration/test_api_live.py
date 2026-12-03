"""The running search API (compose service api), when API_URL is set.

Works with or without a collection behind the alias: in CI there is none and /health is
degraded, locally the alias points to the production collection.
"""

import os

import httpx
import pytest

pytestmark = pytest.mark.integration


@pytest.fixture()
def api_url():
    url = os.environ.get("API_URL", "").strip()
    if not url:
        pytest.skip("API_URL is not set")
    return url.rstrip("/")


def get(url, path, params=None):
    response = httpx.get(url + path, params=params, timeout=60)
    return response.status_code, response.json()


def test_health_reports_the_identities(api_url):
    status, body = get(api_url, "/health")
    assert status == 200
    assert body["status"] in ("ok", "degraded")
    assert body["alias"] == "arxiv_search"
    assert body["default_mode"] in ("dense", "bm25", "hybrid")
    if body["status"] == "ok":
        assert body["problems"] == []
        assert body["index_model"] == body["encoder_model"]
        assert body["index_revision"] == body["encoder_revision"]


def test_search_follows_the_health(api_url):
    _, health = get(api_url, "/health")
    params = {"q": "graph neural networks for molecules", "limit": 5, "category": "cs.LG"}
    status, body = get(api_url, "/search", params)
    if health["status"] != "ok":
        assert status == 503
        return
    assert status == 200
    assert body["mode"] == health["default_mode"]
    assert 0 < body["count"] <= 5
    for paper in body["results"]:
        assert "cs.LG" in paper["categories"]
        assert paper["url"] == "https://arxiv.org/abs/" + paper["arxiv_id"]


def test_invalid_requests_are_rejected(api_url):
    assert get(api_url, "/search", {"q": "   "})[0] == 422
    assert get(api_url, "/search", {"q": "x", "mode": "other"})[0] == 422
    reversed_dates = {"q": "x", "date_from": "2024-02-01", "date_to": "2024-01-01"}
    assert get(api_url, "/search", reversed_dates)[0] == 422
