"""Performance benchmark and memory footprint tests for RAGuard.

Run with: pytest tests/test_benchmarks.py --benchmark-only --no-cov
Timing benchmarks are informational and disabled in CI coverage runs.
"""

from __future__ import annotations

import asyncio
import itertools
import json
import sys

import pytest

from src.raguard.config import RAGuardConfig
from src.raguard.core import CanaryMiddleware
from src.raguard.store import InMemoryTokenStore


def _realistic_payload(target_bytes: int) -> str:
    """Build deterministic mixed prose/Markdown/JSON/hex/Base64-like text."""
    block = (
        "Summary of configuration and authentication documentation for the API. "
        "Commit a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2 updated "
        "https://docs.example.com/guide?ref=internationalization&v=2 "
        '{"status": "ok", "trace": "YWJjZGVmZ2hpamtsbW5vcHFyc3R1dnd4eXo="} '
        "Check `benchmark_throughput` and 4f 4b 20 73 74 61 74 75 73.\n"
    )
    repeats = max(1, (target_bytes // len(block)) + 1)
    return (block * repeats)[:target_bytes]


_MIXED_10KB = _realistic_payload(10_000)
_MIXED_100KB = _realistic_payload(100_000)
_ADVERSARIAL_100KB = ("41 42 43 44 45 46 47 48 YWJjZGVmZ2hpamtsbW5vcA== " * 2_000)[
    :100_000
]


@pytest.fixture
def mw():
    return CanaryMiddleware()


@pytest.fixture
def mw_unique():
    return CanaryMiddleware(config=RAGuardConfig(unique_token_per_chunk=True))


@pytest.fixture
def mw_decode():
    return CanaryMiddleware(decode_response=True)


def test_benchmark_generate_token(benchmark, mw):
    """Fresh-session token generation."""
    counter = itertools.count()
    benchmark.pedantic(
        mw.generate_token,
        setup=lambda: ((f"gen_{next(counter)}",), {}),
        rounds=200,
        warmup_rounds=10,
    )


def test_benchmark_is_safe_10kb(benchmark, mw):
    """is_safe on a realistic 10KB response with 1 token (default mode)."""
    session_id = "bench_10kb"
    mw.generate_token(session_id)
    assert benchmark(mw.is_safe, _MIXED_10KB, session_id) is True


def test_benchmark_inject_10_chunks(benchmark, mw):
    """inject() on 10 chunks with shared token (fresh session per round)."""
    chunks = [f"Document chunk {i} " * 50 for i in range(10)]
    counter = itertools.count()
    benchmark.pedantic(
        mw.inject,
        setup=lambda: ((chunks, f"inj_{next(counter)}"), {}),
        rounds=100,
        warmup_rounds=10,
    )


def test_benchmark_inject_10_chunks_unique(benchmark, mw_unique):
    """inject() on 10 chunks with unique_token_per_chunk=True."""
    chunks = [f"Document chunk {i} " * 50 for i in range(10)]
    counter = itertools.count()
    benchmark.pedantic(
        mw_unique.inject,
        setup=lambda: ((chunks, f"inju_{next(counter)}"), {}),
        rounds=100,
        warmup_rounds=10,
    )


def test_benchmark_is_safe_with_decode_10kb(benchmark, mw_decode):
    """is_safe with decode_response=True on realistic 10KB mixed prose."""
    session_id = "bench_decode_10kb"
    mw_decode.generate_token(session_id)
    assert benchmark(mw_decode.is_safe, _MIXED_10KB, session_id) is True


def test_benchmark_is_safe_100_tokens_10kb(benchmark, mw):
    """is_safe on 10KB mixed text with 100 active tokens."""
    session_id = "bench_100tok_10kb"
    for _ in range(100):
        mw.generate_token(session_id)
    assert benchmark(mw.is_safe, _MIXED_10KB, session_id) is True


def test_benchmark_is_safe_100_tokens_decode_10kb(benchmark, mw_decode):
    """is_safe with decode_response=True on 10KB text with 100 active tokens."""
    session_id = "bench_100tok_dec_10kb"
    for _ in range(100):
        mw_decode.generate_token(session_id)
    assert benchmark(mw_decode.is_safe, _MIXED_10KB, session_id) is True


def test_benchmark_is_safe_100_tokens_100kb(benchmark, mw):
    """is_safe on 100KB mixed text with 100 active tokens."""
    session_id = "bench_100tok_100kb"
    for _ in range(100):
        mw.generate_token(session_id)
    assert benchmark(mw.is_safe, _MIXED_100KB, session_id) is True


def test_benchmark_is_safe_stealth_10kb(benchmark):
    """is_safe in stealth_mode=True on 10KB UTF-8 prose."""
    mw_stealth = CanaryMiddleware(stealth_mode=True, token_length=16)
    session_id = "bench_stealth"
    mw_stealth.generate_token(session_id)
    utf8_payload = ("Héllo wörld €100 — " + _MIXED_10KB)[:10_000]
    assert benchmark(mw_stealth.is_safe, utf8_payload, session_id) is True


def test_benchmark_decode_adversarial_100kb(benchmark, mw_decode):
    """decode_response=True scales linearly on 100KB repeated hex/Base64 spans."""
    session_id = "bench_adv_100kb"
    mw_decode.generate_token(session_id)
    assert benchmark(mw_decode.is_safe, _ADVERSARIAL_100KB, session_id) is True


def test_benchmark_fastapi_streaming_sse(benchmark):
    """FastAPI streaming scan over 200 SSE JSON delta chunks with 10 tokens."""
    starlette_resp = pytest.importorskip("starlette.responses")
    from src.raguard.adapters.fastapi import RAGuardFastAPIMiddleware

    streaming_cls = starlette_resp.StreamingResponse
    mw = CanaryMiddleware()
    adapter = RAGuardFastAPIMiddleware(lambda *a: None, middleware=mw)
    sse_chunks = [
        (
            f"data: {json.dumps({'choices': [{'delta': {'content': f'tok{i} '}}]})}\n\n"
        ).encode()
        for i in range(200)
    ] + [b"data: [DONE]\n\n"]

    async def _run_stream() -> int:
        for _ in range(10):
            mw.generate_token("sse_bench")

        async def _gen():
            for chunk in sse_chunks:
                yield chunk

        resp = await adapter._handle_streaming_scan(
            streaming_cls(_gen(), media_type="text/event-stream"),
            "sse_bench",
        )
        total = 0
        async for out in resp.body_iterator:
            total += len(out)
        return total

    total = benchmark(lambda: asyncio.run(_run_stream()))
    assert total > 0


def test_memory_footprint_per_session():
    """Verify actual Python object-graph memory for 1-token vs 100-token sessions."""

    def _session_graph_bytes(store: InMemoryTokenStore, session_id: str) -> int:
        entries = store._tokens[session_id]
        total = sys.getsizeof(session_id) + sys.getsizeof(entries)
        for ts, tok in entries:
            total += sys.getsizeof((ts, tok)) + sys.getsizeof(ts) + sys.getsizeof(tok)
        return total

    s1 = InMemoryTokenStore()
    s1.add_token("sess_0001", "A1b2C3d4E5f6")
    bytes_1 = _session_graph_bytes(s1, "sess_0001")

    s100 = InMemoryTokenStore(max_tokens_per_session=100)
    s100.add_tokens("sess_0100", [f"T{i:011d}" for i in range(100)])
    bytes_100 = _session_graph_bytes(s100, "sess_0100")

    assert 0 < bytes_1 < 1024, f"1-token session used {bytes_1} bytes (expected < 1KB)"
    assert 0 < bytes_100 < 20 * 1024, (
        f"100-token session used {bytes_100} bytes (expected < 20KB)"
    )
