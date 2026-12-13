# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

## [1.0.1] - 2026-12-13

### Added

- FastAPI `inject_fields` option (planned to default to `("text", "content", "page_content")` in 2.0).
- Python 3.13 in CI test matrix.
- `pip-audit` CI job and Dependabot configuration.

### Fixed

- Encoded canaries inside prose are now detected.
- Webhook targets are resolved via DNS and redirects are refused.
- FastAPI streaming no longer leaks canary prefixes, alerts on mid-stream hits, detects stealth tokens split across byte chunks, and honors `fail_open`.
- README FastAPI stealth quickstart (`token_length=16`).
- Project URLs in `pyproject.toml`, `README.md`, and `docs/release-notes-v1.0.0.md` updated to `raguard-security`.
- `clear_session()` method on `RAGuardLlamaIndexPostprocessor`.

### Planned for 2.0

- `inject_fields` in `RAGuardFastAPIMiddleware` defaults to `("text", "content", "page_content")`.

## [1.0.0] - 2026-06-19

### Added

- Core `CanaryMiddleware` engine with token generation, injection, and scanning.
- `InMemoryTokenStore` with TTL eviction, FIFO pruning, session limits, and background sweep.
- `RedisTokenStore` for horizontally scaled deployments using Redis sorted sets.
- `RAGuardConfig` with Pydantic Settings, environment variable support (`RAGUARD_` prefix).
- Framework adapters:
  - `RAGuardLangChainCallback` — LangChain `BaseCallbackHandler` integration.
  - `RAGuardLlamaIndexPostprocessor` — LlamaIndex `BaseNodePostprocessor` integration.
  - `RAGuardFastAPIMiddleware` — FastAPI/Starlette middleware with streaming support.
- Zero-width stealth mode for invisible canary tokens.
- Encoding bypass detection (`decode_response`): Base64, ROT13, hex, reversed, character-split.
- Webhook alerting with SSRF validation and circuit-breaker protection.
- Fail-open / fail-closed operational modes.
- Thread-safe in-process metrics (`RAGuardMetrics`).
- `max_scan_body_bytes` guardrail in the FastAPI adapter (default 1 MB) to prevent OOM on oversized generation responses.
- CI pipeline: Ruff, MyPy strict, Pytest with 85% coverage gate across Python 3.10/3.11/3.12.
- 178 tests across 14 files including property-based (Hypothesis), adversarial, concurrency, and benchmark tests.

### Known Limitations

- `decode_response` defaults to `False` for performance. Enable it to catch encoded bypass attempts.
- `InMemoryTokenStore` is single-process only. Use `RedisTokenStore` for multi-worker deployments.
- Stealth mode (zero-width tokens) may be stripped by some LLM APIs during tokenization.
- Semantic paraphrasing attacks are out of scope by design. See README threat model.
