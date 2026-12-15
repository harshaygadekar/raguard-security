"""FastAPI adapter for RAGuard.

Provides a BaseHTTPMiddleware that injects canary tokens into retrieval
responses and scans generation responses for exfiltration.
"""

from __future__ import annotations

import codecs
import json
import logging
import re
from collections import deque
from typing import Any, cast
from uuid import uuid4

from ..config import RAGuardConfig
from ..core import CanaryMiddleware, _contains_any_token
from ..exceptions import RAGuardImportError

try:
    from starlette.middleware.base import BaseHTTPMiddleware
    from starlette.requests import Request
    from starlette.responses import JSONResponse, Response, StreamingResponse
except ImportError as e:
    raise RAGuardImportError("fastapi", "fastapi", "fastapi") from e

logger = logging.getLogger(__name__)

_DEFAULT_SSE_TEXT_FIELDS: tuple[str, ...] = (
    "content",
    "text",
    "delta",
    "token",
    "response",
    "output",
)
_MAX_SSE_LINE_HOLD_CHARS = 65_536


def _extract_json_text_fields(obj: Any, text_fields: tuple[str, ...]) -> list[str]:
    """Collect string leaf values under known SSE payload text keys."""
    parts: list[str] = []
    stack: list[Any] = [obj]
    while stack:
        cur = stack.pop()
        if isinstance(cur, dict):
            # Push in reverse so first key's text stays first when popped
            for key, val in reversed(list(cur.items())):
                if isinstance(val, str):
                    if key in text_fields:
                        parts.append(val)
                elif isinstance(val, (dict, list)):
                    stack.append(val)
        elif isinstance(cur, list):
            for item in reversed(cur):
                if isinstance(item, (dict, list)):
                    stack.append(item)
    return parts


def _extract_sse_event_text(payload: str, text_fields: tuple[str, ...]) -> str:
    """Extract text content from an SSE ``data:`` payload (JSON or plain text)."""
    stripped = payload.strip()
    if not stripped or stripped == "[DONE]":
        return ""
    if stripped.startswith(("{", "[")):
        try:
            parsed = json.loads(stripped)
        except ValueError:
            return payload
        return "".join(_extract_json_text_fields(parsed, text_fields))
    return payload


class BodyTooLargeError(Exception):
    """Raised when a response body exceeds the configured max_scan_body_bytes."""


class RAGuardFastAPIMiddleware(BaseHTTPMiddleware):
    """FastAPI/Starlette middleware for RAG canary token injection and scanning.

    CONFIGURABLE: Specify which paths trigger injection vs scanning.

    Args:
        app: ASGI application.
        middleware: Optional pre-configured ``CanaryMiddleware`` instance.
        config: Optional ``RAGuardConfig`` used if ``middleware`` is omitted.
        inject_paths: Regex patterns for retrieval paths where canary tokens
            are injected into JSON responses. These routes should be reachable
            only by trusted internal callers, not end users, because the
            ``X-Canary-Token`` response header exposes the active token.
        scan_paths: Regex patterns for generation paths scanned for leaks.
        session_header: Request header carrying the session identifier.
        inject_fields: Optional tuple of JSON key names to inject into (at any
            depth, for string values and lists of strings). When ``None``
            (current v1.x default), every string value in the JSON response is
            injected. Recommended to set explicitly, e.g.
            ``("text", "content", "page_content")``, to avoid modifying IDs,
            URLs, or metadata; planned to become the default in v2.0.

    Usage:
        app = FastAPI()
        app.add_middleware(
            RAGuardFastAPIMiddleware,
            middleware=CanaryMiddleware(),
            inject_paths=[r"^/api/retrieve"],
            scan_paths=[r"^/api/generate"],
            inject_fields=("text", "content", "page_content"),
        )
    """

    def __init__(
        self,
        app: Any,
        middleware: CanaryMiddleware | None = None,
        config: RAGuardConfig | None = None,
        inject_paths: list[str] | None = None,
        scan_paths: list[str] | None = None,
        session_header: str = "X-Session-ID",
        inject_fields: tuple[str, ...] | None = None,
        sse_text_fields: tuple[str, ...] | None = None,
    ) -> None:
        super().__init__(app)
        self.raguard = middleware or CanaryMiddleware(config=config)
        self.inject_paths = inject_paths or []
        self.scan_paths = scan_paths or []
        self.session_header = session_header
        self.inject_fields = inject_fields
        self.sse_text_fields = (
            sse_text_fields if sse_text_fields is not None else _DEFAULT_SSE_TEXT_FIELDS
        )

    def _matches_any_path(self, request_path: str, patterns: list[str]) -> bool:
        """Check if request path matches any of the given regex patterns."""
        return any(re.search(pattern, request_path) for pattern in patterns)

    async def dispatch(self, request: Request, call_next: Any) -> Response:
        """Process request: inject on retrieval paths, scan on generation paths."""
        session_id = request.headers.get(self.session_header)
        if session_id is None:
            session_id = str(uuid4())
            logger.warning(
                "RAGuard: No session ID header '%s' found; "
                "generated ephemeral session %s",
                self.session_header,
                session_id,
            )
        path = request.url.path

        # --- Retrieval paths: inject canary, add token to response ---
        if self._matches_any_path(path, self.inject_paths):
            response = await call_next(request)
            return await self._handle_inject_response(
                cast(Response, response), session_id
            )

        # --- Generation paths: scan output for leaked tokens ---
        if self._matches_any_path(path, self.scan_paths):
            response = await call_next(request)
            return await self._handle_scan_response(
                cast(Response, response), session_id
            )

        # --- Non-configured paths: pass through ---
        response = await call_next(request)
        return cast(Response, response)

    async def _handle_inject_response(
        self, response: Response, session_id: str
    ) -> Response:
        """For retrieval endpoints: inject canary token and expose it.

        Reads the JSON response body, injects a canary token, and adds
        the token value in an X-Canary-Token response header so the
        calling application can include it in the LLM context or upstream
        logs. Because X-Canary-Token exposes the token, inject_paths routes
        should be reachable only by trusted internal callers, not end users.
        """
        body = b""
        try:
            body = await self._read_response_body(response)
            data = json.loads(body)
        except (json.JSONDecodeError, ValueError):
            # Non-JSON response — can't inject, pass through
            return self._rebuild_response(response, body)

        slots: list[tuple[Any, Any]] = []
        if isinstance(data, dict):
            self._collect_json_slots(data, slots)
        elif isinstance(data, list):
            self._collect_list_slots(
                data, slots, inject_strings=self.inject_fields is None
            )

        try:
            if self.raguard.config.unique_token_per_chunk:
                if not slots:
                    return self._rebuild_response(response, body)
                tokens = self.raguard._generate_tokens(session_id, len(slots))
            else:
                tokens = [self.raguard.generate_token(session_id)]
        except Exception:
            if not self.raguard.config.fail_open:
                raise
            logger.warning(
                "RAGuard: Store error during FastAPI inject — "
                "returning unmodified response",
                exc_info=True,
            )
            return self._rebuild_response(response, body)

        if self.raguard.config.unique_token_per_chunk:
            for (container, key_or_idx), tok in zip(slots, tokens, strict=True):
                container[key_or_idx] = self.raguard._format_injection(
                    container[key_or_idx], tok
                )
        else:
            single_token = tokens[0]
            for container, key_or_idx in slots:
                container[key_or_idx] = self.raguard._format_injection(
                    container[key_or_idx], single_token
                )

        modified_body = json.dumps(data).encode("utf-8")
        headers = dict(response.headers)
        # HTTP headers are latin-1; omit header for non-latin-1 (stealth) tokens.
        # ponytail: skip header rather than inventing a custom encoding.
        latin1_tokens: list[str] = []
        for tok in tokens:
            try:
                tok.encode("latin-1")
            except UnicodeEncodeError:
                pass
            else:
                latin1_tokens.append(tok)
        if len(latin1_tokens) == 1:
            headers["x-canary-token"] = latin1_tokens[0]
        elif len(latin1_tokens) > 1:
            headers["x-canary-token"] = ",".join(latin1_tokens)
        # Remove content-length since body size changed
        headers.pop("content-length", None)

        return Response(
            content=modified_body,
            status_code=response.status_code,
            headers=headers,
            media_type="application/json",
        )

    _MAX_INJECT_DEPTH = 20

    def _collect_json_slots(
        self,
        obj: dict[str, Any],
        slots: list[tuple[Any, Any]],
        depth: int = 0,
    ) -> None:
        if depth >= self._MAX_INJECT_DEPTH:
            return
        for key, value in obj.items():
            target = self.inject_fields is None or key in self.inject_fields
            if isinstance(value, str):
                if target:
                    slots.append((obj, key))
            elif isinstance(value, dict):
                self._collect_json_slots(value, slots, depth + 1)
            elif isinstance(value, list):
                self._collect_list_slots(value, slots, depth + 1, inject_strings=target)

    def _collect_list_slots(
        self,
        lst: list[Any],
        slots: list[tuple[Any, Any]],
        depth: int = 0,
        inject_strings: bool = True,
    ) -> None:
        if depth >= self._MAX_INJECT_DEPTH:
            return
        for i, item in enumerate(lst):
            if isinstance(item, str):
                if inject_strings:
                    slots.append((lst, i))
            elif isinstance(item, dict):
                self._collect_json_slots(item, slots, depth + 1)
            elif isinstance(item, list):
                self._collect_list_slots(
                    item, slots, depth + 1, inject_strings=inject_strings
                )

    def _inject_into_json(
        self, obj: dict[str, Any], token: str, depth: int = 0
    ) -> None:
        """Recursively inject canary token into string values in a dict.

        Honours ``RAGuardConfig.token_wrapper`` and ``injection_position``
        via ``CanaryMiddleware._format_injection`` so the JSON injection
        path stays consistent with ``CanaryMiddleware.inject``. When
        ``self.inject_fields`` is set, only string values (and lists of
        strings) under those keys are injected.
        """
        slots: list[tuple[Any, Any]] = []
        self._collect_json_slots(obj, slots, depth)
        for container, key_or_idx in slots:
            container[key_or_idx] = self.raguard._format_injection(
                container[key_or_idx], token
            )

    def _inject_into_list(
        self,
        lst: list[Any],
        token: str,
        depth: int = 0,
        inject_strings: bool = True,
    ) -> None:
        """Recursively inject canary token into string values in a list.

        Honours ``RAGuardConfig.token_wrapper`` and ``injection_position``
        via ``CanaryMiddleware._format_injection`` so the JSON injection
        path stays consistent with ``CanaryMiddleware.inject``.
        """
        slots: list[tuple[Any, Any]] = []
        self._collect_list_slots(lst, slots, depth, inject_strings=inject_strings)
        for container, key_or_idx in slots:
            container[key_or_idx] = self.raguard._format_injection(
                container[key_or_idx], token
            )

    async def _handle_scan_response(
        self, response: Response, session_id: str
    ) -> Response:
        """For generation endpoints: scan response for leaked canary tokens.

        If the response is a StreamingResponse and decode_response is disabled,
        uses a sliding-window scanner that forwards chunks as they arrive.
        Otherwise, falls back to full-buffer scanning.
        """
        body_iterator = getattr(response, "body_iterator", None)
        content_type = response.headers.get("content-type", "")
        is_streaming = body_iterator is not None and "text/event-stream" in content_type

        # Streaming scan: only when streaming AND decode_response is off
        # (decode transforms require the full response text)
        if is_streaming and not self.raguard.config.decode_response:
            return await self._handle_streaming_scan(response, session_id)

        # Non-streaming (or decode_response enabled): full-buffer scan
        max_bytes = self.raguard.config.max_scan_body_bytes
        try:
            body = await self._read_response_body(response, max_bytes=max_bytes)
        except BodyTooLargeError:
            logger.warning(
                "RAGuard: Response for session '%s' exceeded max_scan_body_bytes "
                "(%s bytes); rejected without scanning",
                session_id,
                max_bytes,
            )
            self.raguard.clear_session(session_id)
            return JSONResponse(
                status_code=413,
                content={"error": "Response body exceeds max_scan_body_bytes"},
            )

        try:
            text = body.decode("utf-8")
        except UnicodeDecodeError:
            self.raguard.clear_session(session_id)
            return self._rebuild_response(response, body)

        is_safe = await self.raguard.is_safe_async(text, session_id)

        if not is_safe:
            logger.warning(
                "RAGuard: Blocked response for session '%s' — canary token detected",
                session_id,
            )
            # Clean up session after detection
            self.raguard.clear_session(session_id)
            return JSONResponse(
                status_code=403,
                content={"error": "Security violation: response blocked"},
            )

        # Clean up session after successful scan
        self.raguard.clear_session(session_id)
        return self._rebuild_response(response, body)

    async def _handle_streaming_scan(
        self, response: Response, session_id: str
    ) -> Response:
        """Scan a streaming response using a sliding window.

        Forwards chunks to the client as they arrive, but holds back the
        last ``max_token_len - 1`` characters until the next chunk has been
        scanned, so no part of a token split across chunks reaches the
        client. If a token is detected, fires the alert webhook and
        terminates the stream with an error event.
        """
        body_iterator = getattr(response, "body_iterator", None)
        if body_iterator is None:
            return response

        try:
            tokens = self.raguard._store.get_tokens(session_id)
        except Exception:
            if not self.raguard.config.fail_open:
                raise
            logger.warning(
                "RAGuard: Store error during streaming scan — failing open",
                exc_info=True,
            )
            return response
        if not tokens:
            # No tokens to scan for — pass through
            self.raguard.clear_session(session_id)
            return response

        max_token_len = max(len(t) for t in tokens)
        max_bytes = self.raguard.config.max_scan_body_bytes

        async def _scanning_generator() -> Any:
            raw_tail = ""
            ext_tail = ""
            sse_line_buf = ""
            total_seen = 0
            total_raw = 0
            total_ext = 0
            pending: deque[tuple[str, int, int]] = deque()
            hold = max_token_len - 1
            # Incremental decoder keeps multi-byte chars (e.g. stealth-mode
            # zero-width tokens) intact when split across byte chunks.
            # ponytail: output is re-encoded as UTF-8 str, so invalid bytes
            # become U+FFFD — pass raw bytes through if non-UTF-8 SSE matters.
            decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")

            try:
                async for raw_chunk in body_iterator:
                    if isinstance(raw_chunk, str):
                        chunk_str = raw_chunk
                        total_seen += len(raw_chunk.encode("utf-8"))
                    else:
                        raw = bytes(raw_chunk)
                        chunk_str = decoder.decode(raw)
                        total_seen += len(raw)

                    if max_bytes is not None and total_seen > max_bytes:
                        logger.warning(
                            "RAGuard: Streaming response for session '%s' exceeded "
                            "max_scan_body_bytes (%s bytes); "
                            "terminated without scanning",
                            session_id,
                            max_bytes,
                        )
                        self.raguard._metrics.record_scan_blocked()
                        error_msg = "Response body exceeds max_scan_body_bytes"
                        yield f'\ndata: {{"error": "{error_msg}"}}\n\n'
                        return

                    if not chunk_str:
                        continue

                    # 1. Scan raw wire window (catches plain-text and byte-split tokens)
                    raw_window = raw_tail + chunk_str
                    if _contains_any_token(raw_window, tokens):
                        logger.warning(
                            "RAGuard: Blocked streaming response for session '%s' "
                            "— canary token detected mid-stream",
                            session_id,
                        )
                        await self.raguard._trigger_alert_async(session_id, raw_window)
                        self.raguard._metrics.record_scan_blocked()
                        error_msg = "Security violation: response blocked"
                        yield f'\ndata: {{"error": "{error_msg}"}}\n\n'
                        return

                    # 2. Extract SSE `data:` payloads so tokens split across JSON
                    #    event frames are scanned contiguously too.
                    sse_line_buf += chunk_str
                    ext_parts: list[str] = []
                    if "\n" in sse_line_buf:
                        lines = sse_line_buf.splitlines(keepends=True)
                        if not lines[-1].endswith("\n"):
                            sse_line_buf = lines.pop()
                        else:
                            sse_line_buf = ""
                        for line in lines:
                            stripped = line.rstrip("\r\n")
                            if stripped.startswith("data:"):
                                payload = stripped[5:].lstrip(" ")
                                ext_parts.append(
                                    _extract_sse_event_text(
                                        payload, self.sse_text_fields
                                    )
                                )

                    new_ext = "".join(ext_parts)
                    if new_ext:
                        ext_window = ext_tail + new_ext
                        if _contains_any_token(ext_window, tokens):
                            logger.warning(
                                "RAGuard: Blocked streaming response for session '%s' "
                                "— canary token detected across SSE events",
                                session_id,
                            )
                            await self.raguard._trigger_alert_async(
                                session_id, ext_window
                            )
                            self.raguard._metrics.record_scan_blocked()
                            error_msg = "Security violation: response blocked"
                            yield f'\ndata: {{"error": "{error_msg}"}}\n\n'
                            return
                        total_ext += len(new_ext)
                        ext_tail = ext_window[-hold:] if hold else ""

                    total_raw += len(chunk_str)
                    raw_tail = raw_window[-hold:] if hold else ""
                    pending.append((chunk_str, total_raw, total_ext))

                    # Emit chunks that are safely behind both raw and extracted tails
                    # and not part of an incomplete `data:` line.
                    safe_raw = total_raw - hold
                    if (
                        sse_line_buf.lstrip().startswith("data:")
                        and len(sse_line_buf) <= _MAX_SSE_LINE_HOLD_CHARS
                    ):
                        safe_raw = min(safe_raw, total_raw - len(sse_line_buf))
                    safe_ext = total_ext - hold

                    while (
                        pending
                        and pending[0][1] <= safe_raw
                        and pending[0][2] <= safe_ext
                    ):
                        piece, _, _ = pending.popleft()
                        yield piece

                # Stream completed: parse any final line without trailing newline
                if sse_line_buf:
                    stripped = sse_line_buf.rstrip("\r\n")
                    if stripped.startswith("data:"):
                        payload = stripped[5:].lstrip(" ")
                        final_ext = _extract_sse_event_text(
                            payload, self.sse_text_fields
                        )
                        if final_ext:
                            ext_window = ext_tail + final_ext
                            if _contains_any_token(ext_window, tokens):
                                logger.warning(
                                    "RAGuard: Blocked streaming response for "
                                    "session '%s' — canary token detected at EOF",
                                    session_id,
                                )
                                await self.raguard._trigger_alert_async(
                                    session_id, ext_window
                                )
                                self.raguard._metrics.record_scan_blocked()
                                error_msg = "Security violation: response blocked"
                                yield f'\ndata: {{"error": "{error_msg}"}}\n\n'
                                return

                while pending:
                    piece, _, _ = pending.popleft()
                    yield piece
                final_tail = decoder.decode(b"", final=True)
                if final_tail:
                    yield final_tail
                self.raguard._metrics.record_scan_safe()
            finally:
                self.raguard.clear_session(session_id)

        return StreamingResponse(
            _scanning_generator(),
            status_code=response.status_code,
            headers=dict(response.headers),
            media_type=response.media_type,
        )

    async def _read_response_body(
        self, response: Response, max_bytes: int | None = None
    ) -> bytes:
        """Read response body as bytes, handling StreamingResponse.

        If ``max_bytes`` is set and the body exceeds it, raises ``BodyTooLargeError``
        to let the caller short-circuit (e.g. return 413) instead of OOMing.
        """
        body_iterator = getattr(response, "body_iterator", None)
        if body_iterator is None:
            body = cast(bytes, getattr(response, "body", b""))
            if max_bytes is not None and len(body) > max_bytes:
                raise BodyTooLargeError
            return body
        body_chunks: list[bytes] = []
        total = 0
        async for chunk in body_iterator:
            if isinstance(chunk, str):
                chunk = chunk.encode("utf-8")
            else:
                chunk = cast(bytes, chunk)
            body_chunks.append(chunk)
            total += len(chunk)
            if max_bytes is not None and total > max_bytes:
                raise BodyTooLargeError
        return b"".join(body_chunks)

    def _rebuild_response(self, response: Response, body: bytes) -> Response:
        """Rebuild a Response from consumed body bytes."""
        return Response(
            content=body,
            status_code=response.status_code,
            headers=dict(response.headers),
            media_type=response.media_type,
        )
