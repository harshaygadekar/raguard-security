"""Regression tests for the FastAPI adapter audit findings (C1, C2, D, X1, X4)."""

from unittest.mock import patch

import pytest

pytest.importorskip("starlette")

from starlette.applications import Starlette  # noqa: E402
from starlette.responses import JSONResponse, StreamingResponse  # noqa: E402
from starlette.routing import Route  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from src.raguard.adapters.fastapi import RAGuardFastAPIMiddleware  # noqa: E402
from src.raguard.config import RAGuardConfig  # noqa: E402
from src.raguard.core import CanaryMiddleware  # noqa: E402

ERROR = "Security violation"
SID = {"X-Session-ID": "s1"}


def _stream_app(mw, make_chunks, **kwargs):
    """App whose /gen streams make_chunks(token) as SSE; /ret injects a token."""
    peek = kwargs.pop("_peek", True)

    async def retrieve(request):
        return JSONResponse({"doc": "Secret"})

    async def generate(request):
        tokens = mw._store.get_tokens("s1") if peek else []
        chunks = make_chunks(tokens[0] if tokens else "")

        async def stream():
            for c in chunks:
                yield c

        return StreamingResponse(stream(), media_type="text/event-stream")

    app = Starlette(routes=[Route("/ret", retrieve), Route("/gen", generate)])
    app.add_middleware(
        RAGuardFastAPIMiddleware,
        middleware=mw,
        inject_paths=[r"^/ret"],
        scan_paths=[r"^/gen"],
        **kwargs,
    )
    return app


def _split(text, n):
    """Split text into n roughly equal parts."""
    step = -(-len(text) // n)
    return [text[i : i + step] for i in range(0, len(text), step)]


def _assert_blocked_before_token(received, full, token):
    """Client got only a prefix of the stream that ends before the token."""
    leaked = received.split("\ndata: {")[0]
    assert ERROR in received
    assert full.startswith(leaked)
    assert len(leaked) <= full.index(token)


class TestStreamingHoldBack:
    @pytest.mark.parametrize("parts", [2, 3])
    def test_split_token_never_reaches_client(self, parts):
        """D: canary split across 2/3 chunks — no token prefix sent, error sent."""
        mw = CanaryMiddleware()
        captured = {}

        def make_chunks(token):
            full = f"data: prefix {token} suffix\n\n"
            start = full.index(token)
            pieces = [full[:start]] + _split(token, parts)
            pieces[-1] += full[start + len(token) :]
            captured.update(full=full, token=token)
            return pieces

        client = TestClient(_stream_app(mw, make_chunks))
        client.get("/ret", headers=SID)
        received = client.get("/gen", headers=SID).text

        _assert_blocked_before_token(received, captured["full"], captured["token"])
        assert captured["token"][:2] not in received

    def test_mid_stream_hit_fires_webhook_once(self):
        """D: mid-stream detection triggers the alert webhook exactly once."""
        mw = CanaryMiddleware(alert_webhook_url="https://hooks.example.com/alert")

        def make_chunks(token):
            return ["data: a ", token[:3], token[3:] + " b\n\n", "data: more\n\n"]

        client = TestClient(_stream_app(mw, make_chunks))
        client.get("/ret", headers=SID)
        with (
            patch(
                "src.raguard.core.socket.getaddrinfo",
                return_value=[(2, 1, 6, "", ("93.184.216.34", 443))],
            ),
            patch("src.raguard.core._WEBHOOK_OPENER.open") as mock_open,
        ):
            received = client.get("/gen", headers=SID).text

        assert ERROR in received
        assert mock_open.call_count == 1
        assert mw.metrics.scans_blocked == 1

    def test_stealth_token_split_mid_utf8_char_detected(self):
        """X1: zero-width token split inside a UTF-8 char across byte chunks."""
        mw = CanaryMiddleware(stealth_mode=True, token_length=16)

        def make_chunks(token):
            full = f"data: hi{token} bye\n\n".encode()
            start = full.index(token.encode())
            # Cut inside the 1st and 3rd zero-width chars (3 bytes each)
            return [full[: start + 1], full[start + 1 : start + 7], full[start + 7 :]]

        client = TestClient(_stream_app(mw, make_chunks))
        client.get("/ret", headers=SID)
        received = client.get("/gen", headers=SID).text

        assert ERROR in received
        assert "bye" not in received

    def test_benign_stream_is_byte_identical(self):
        """D/X1: benign stream passes unchanged, in order, tail flushed."""
        mw = CanaryMiddleware()
        body = "data: héllo wörld €100 ✓\n\n" * 3 + "data: end\n\n"
        raw = body.encode()
        # Byte chunks cut mid multi-byte char; last chunk shorter than a token
        chunks = [raw[:8], raw[8:30], raw[30:-4], raw[-4:]]

        client = TestClient(_stream_app(mw, lambda token: chunks))
        client.get("/ret", headers=SID)
        resp = client.get("/gen", headers=SID)

        assert resp.status_code == 200
        assert resp.content == raw
        assert mw.metrics.scans_safe == 1


class _FailingStore:
    def add_token(self, session_id, token):
        raise RuntimeError("store down")

    def get_tokens(self, session_id):
        raise RuntimeError("store down")

    def clear_session(self, session_id):
        raise RuntimeError("store down")


class TestStreamingFailOpen:
    def _client(self, fail_open):
        mw = CanaryMiddleware(
            config=RAGuardConfig(fail_open=fail_open), store=_FailingStore()
        )
        app = _stream_app(mw, lambda token: ["data: ok\n\n"], _peek=False)
        return TestClient(app, raise_server_exceptions=False)

    def test_store_error_fail_open_passes_stream(self):
        """X4: store error with fail_open=True lets the stream through."""
        resp = self._client(fail_open=True).get("/gen", headers=SID)
        assert resp.status_code == 200
        assert resp.text == "data: ok\n\n"

    def test_store_error_fail_closed_blocks_stream(self):
        """X4: store error with fail_open=False blocks the stream (500)."""
        resp = self._client(fail_open=False).get("/gen", headers=SID)
        assert resp.status_code == 500
        assert "data: ok" not in resp.text


class TestInjectFieldsAndHeader:
    def _inject_client(self, payload, **kwargs):
        mw = CanaryMiddleware()

        async def retrieve(request):
            return JSONResponse(payload)

        app = Starlette(routes=[Route("/ret", retrieve)])
        app.add_middleware(
            RAGuardFastAPIMiddleware,
            middleware=mw,
            inject_paths=[r"^/ret"],
            **kwargs,
        )
        return TestClient(app)

    def test_inject_fields_limits_injection_and_keeps_header(self):
        """C1/C2: inject_fields skips id/url/metadata, injects text, keeps header."""
        payload = {
            "id": "doc-1",
            "url": "https://example.com/doc",
            "metadata": {"source": "kb", "tags": ["a", "b"]},
            "results": [
                {"id": "c1", "text": "chunk one"},
                {"id": "c2", "text": ["part a", "part b"]},
            ],
        }
        resp = self._inject_client(payload, inject_fields=("text",)).get(
            "/ret", headers=SID
        )
        assert resp.status_code == 200
        token = resp.headers["x-canary-token"]
        data = resp.json()

        assert data["id"] == "doc-1"
        assert data["url"] == "https://example.com/doc"
        assert data["metadata"] == {"source": "kb", "tags": ["a", "b"]}
        assert data["results"][0]["id"] == "c1"
        assert token in data["results"][0]["text"]
        assert data["results"][1]["id"] == "c2"
        assert all(token in part for part in data["results"][1]["text"])

    def test_inject_fields_none_preserves_legacy_injection(self):
        """C2: inject_fields=None (v1.x default) injects into all string values."""
        payload = {"id": "doc-1", "url": "https://example.com", "text": "hello"}
        resp = self._inject_client(payload, inject_fields=None).get("/ret", headers=SID)
        token = resp.headers["x-canary-token"]
        data = resp.json()

        assert token in data["id"]
        assert token in data["url"]
        assert token in data["text"]
