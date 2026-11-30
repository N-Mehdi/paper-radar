import json

import httpx
import numpy as np
import pytest

from paper_radar.embed.shards import EMBEDDING_DIM
from paper_radar.encoder_client import EncoderClient, EncoderError


def unit_rows(count):
    vectors = np.zeros((count, EMBEDDING_DIM), dtype=np.float32)
    vectors[:, 0] = 1.0
    return vectors.tolist()


def client_with(handler):
    return EncoderClient("http://encoder", transport=httpx.MockTransport(handler), retry_seconds=0)


def test_embed_sends_batches_in_order():
    seen = []

    def handler(request):
        payload = json.loads(request.read())
        seen.append((payload["kind"], len(payload["texts"])))
        return httpx.Response(200, json={"vectors": unit_rows(len(payload["texts"]))})

    vectors = client_with(handler).embed(["a", "b", "c", "d", "e"], "document", batch=2)
    assert vectors.shape == (5, EMBEDDING_DIM)
    assert vectors.dtype == np.float32
    assert seen == [("document", 2), ("document", 2), ("document", 1)]
    assert client_with(handler).embed([], "query").shape == (0, EMBEDDING_DIM)


def test_embed_rejects_bad_vectors():
    def wrong_shape(request):
        return httpx.Response(200, json={"vectors": unit_rows(1)})

    with pytest.raises(EncoderError, match="shape"):
        client_with(wrong_shape).embed(["a", "b"], "document")

    def not_unit(request):
        rows = unit_rows(1)
        rows[0][1] = 1.0
        return httpx.Response(200, json={"vectors": rows})

    with pytest.raises(EncoderError, match="unit length"):
        client_with(not_unit).embed(["a"], "document")


def test_retries_server_errors_but_not_client_errors():
    calls = {"count": 0}

    def flaky(request):
        calls["count"] += 1
        if calls["count"] < 3:
            return httpx.Response(503)
        return httpx.Response(200, json={"status": "ok", "model": "m"})

    assert client_with(flaky).health()["model"] == "m"
    assert calls["count"] == 3

    calls["count"] = 0

    def rejected(request):
        calls["count"] += 1
        return httpx.Response(422)

    with pytest.raises(EncoderError, match="HTTP 422"):
        client_with(rejected).embed(["a"], "other")
    assert calls["count"] == 1


def test_gives_up_after_network_errors():
    def down(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(EncoderError, match="ConnectError"):
        client_with(down).health()
