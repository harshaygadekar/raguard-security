"""Core engine for RAGuard: token generation, injection, and scanning."""

from __future__ import annotations

import asyncio
import base64
import codecs
import html
import ipaddress
import json
import logging
import re
import secrets
import socket
import string
import unicodedata
import urllib.error
import urllib.request
from datetime import datetime, timezone
from typing import Any, overload
from urllib.parse import unquote, urlparse

from .config import RAGuardConfig
from .metrics import RAGuardMetrics, _MetricsCollector
from .store import InMemoryTokenStore, TokenStore

logger = logging.getLogger(__name__)

_ZW_CHARS = ("\u200b", "\u200c", "\u200d", "\ufeff")
_ZW_CHAR_SET = frozenset(_ZW_CHARS)

# ponytail: caps regex decode work per response; raise or stream-scan if needed
_MAX_DECODE_SPANS = 200
_B64_SPAN_RE = re.compile(r"[A-Za-z0-9+/_-]{12,}={0,2}")
_B64_LINE_RE = re.compile(r"^[A-Za-z0-9+/_-]{4,}={0,2}$")
_HEX_SPAN_RE = re.compile(
    r"(?<![0-9a-fA-F])"
    r"(?:"
    r"(?:0[xX]|\\x)[0-9a-fA-F]{2}(?:(?:[:,;\-]\s*|\s+)?(?:0[xX]|\\x)[0-9a-fA-F]{2}){7,}"
    r"|[0-9a-fA-F]{2}(?:(?:[:,;\-]\s*|\s+)[0-9a-fA-F]{2}){7,}"
    r"|(?:[0-9a-fA-F]{2}){8,}"
    r")"
    r"(?![0-9a-fA-F])"
)
_HEX_STRIP_RE = re.compile(r"(?:0[xX]|\\x|[\s:,;\-])+")
_WS_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^A-Za-z0-9]+")
_JSON_UNICODE_ESC_RE = re.compile(r"\\u([0-9a-fA-F]{4})")


def _looks_like_prose(span: str) -> bool:
    """Return True for plain prose/snake/kebab words unlikely to be Base64."""
    if span.endswith("="):
        return False
    if span.isalpha():
        return span.islower() or span.isupper() or span.istitle()
    stripped = span.replace("_", "").replace("-", "")
    return bool(stripped) and stripped.isalpha() and stripped.islower()


def _unescape_json_unicode(text: str) -> str:
    """Decode BMP \\uXXXX escapes (skipping surrogates) for JSON scan parity."""

    def _repl(match: re.Match[str]) -> str:
        cp = int(match.group(1), 16)
        if 0xD800 <= cp <= 0xDFFF:
            return match.group(0)
        return chr(cp)

    return _JSON_UNICODE_ESC_RE.sub(_repl, text)


def _contains_any_token(text: str, tokens: list[str]) -> bool:
    """Check if any token matches text (exact, case-folded ASCII, or \\uXXXX)."""
    if any(token in text for token in tokens):
        return True

    alnum_tokens = [t for t in tokens if t.isascii() and t.isalnum()]
    if alnum_tokens:
        text_lower = text.lower()
        if any(t.lower() in text_lower for t in alnum_tokens):
            return True

    if "\\u" in text:
        unescaped = _unescape_json_unicode(text)
        if unescaped != text:
            if any(token in unescaped for token in tokens):
                return True
            if alnum_tokens:
                unescaped_lower = unescaped.lower()
                if any(t.lower() in unescaped_lower for t in alnum_tokens):
                    return True

    return False


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Reject HTTP redirects so webhooks cannot bounce to internal hosts."""

    def redirect_request(
        self,
        req: urllib.request.Request,
        fp: Any,
        code: int,
        msg: str,
        headers: Any,
        newurl: str,
    ) -> urllib.request.Request | None:
        return None


_WEBHOOK_OPENER = urllib.request.build_opener(_NoRedirectHandler)


def _is_unsafe_ip(raw_ip: str) -> bool:
    """Return True if raw_ip is non-public or unparseable."""
    cleaned = raw_ip.split("%", 1)[0]
    try:
        addr = ipaddress.ip_address(cleaned)
    except ValueError:
        return True
    if isinstance(addr, ipaddress.IPv6Address) and addr.ipv4_mapped is not None:
        addr = addr.ipv4_mapped
    return (
        addr.is_private
        or addr.is_loopback
        or addr.is_link_local
        or addr.is_reserved
        or addr.is_multicast
        or addr.is_unspecified
    )


class CanaryMiddleware:
    """Main entry point for RAGuard functionality."""

    def __init__(
        self,
        config: RAGuardConfig | None = None,
        store: TokenStore | None = None,
        **kwargs: Any,
    ):
        self.config = config or RAGuardConfig(**kwargs)
        self._store: TokenStore = store or InMemoryTokenStore(
            max_tokens_per_session=self.config.max_tokens_per_session,
            token_ttl_seconds=self.config.token_ttl_seconds,
        )
        # Backward-compat: expose _active_tokens for tests that
        # directly inspect internal state (e.g. FastAPI adapter tests).
        # Prefer using store methods for new code.
        self._active_tokens = _StoreProxy(self._store)
        # Circuit breaker state for webhook delivery
        self._cb_consecutive_failures: int = 0
        self._cb_last_failure_time: float = 0.0
        # Metrics
        self._metrics = _MetricsCollector()
        # Structured JSON logging (opt-in)
        if self.config.json_logging:
            _configure_json_logging()

    @property
    def metrics(self) -> RAGuardMetrics:
        """Return a snapshot of operational counters."""
        return self._metrics.snapshot()

    def _new_token_value(self) -> str:
        """Create a new random canary token string without persisting it."""
        if self.config.stealth_mode:
            return "".join(
                secrets.choice(_ZW_CHARS) for _ in range(self.config.token_length)
            )
        alphabet = string.ascii_letters + string.digits
        return "".join(
            secrets.choice(alphabet) for _ in range(self.config.token_length)
        )

    def _generate_tokens(self, session_id: str, count: int) -> list[str]:
        """Generate and persist ``count`` canary tokens for a session."""
        if count <= 0:
            return []
        tokens = [self._new_token_value() for _ in range(count)]
        add_batch = getattr(self._store, "add_tokens", None)
        if callable(add_batch):
            add_batch(session_id, tokens)
        else:
            for token in tokens:
                self._store.add_token(session_id, token)
        for _ in tokens:
            self._metrics.record_token_generated()
        return tokens

    def generate_token(self, session_id: str) -> str:
        """Generate a unique token for a session.

        Tokens accumulate per session - multiple calls append to the session's
        token list. This supports multi-retrieval scenarios where inject() is
        called multiple times for the same session.
        """
        token = self._new_token_value()
        self._store.add_token(session_id, token)
        self._metrics.record_token_generated()
        return token

    def _format_injection(self, chunk: str, token: str) -> str:
        """Apply token_wrapper and injection_position to produce injected chunk."""
        wrapped = self.config.token_wrapper.format(token=token)
        if self.config.injection_position == "prepend":
            return f"{wrapped}{chunk}"
        return f"{chunk}{wrapped}"

    @overload
    def inject(self, chunks: str, session_id: str) -> str: ...

    @overload
    def inject(self, chunks: list[str], session_id: str) -> list[str]: ...

    def inject(self, chunks: str | list[str], session_id: str) -> str | list[str]:
        """Inject canary token(s) into the retrieved chunks."""
        if isinstance(chunks, list):
            if not chunks:
                return []
            count = len(chunks) if self.config.unique_token_per_chunk else 1
            try:
                tokens = self._generate_tokens(session_id, count)
            except Exception:
                if not self.config.fail_open:
                    raise
                logger.warning(
                    "RAGuard: Store error during inject — returning unmodified chunks",
                    exc_info=True,
                )
                return chunks
            if self.config.unique_token_per_chunk:
                return [
                    self._format_injection(chunk, tok)
                    for chunk, tok in zip(chunks, tokens, strict=True)
                ]
            return [self._format_injection(chunk, tokens[0]) for chunk in chunks]

        try:
            token = self.generate_token(session_id)
        except Exception:
            if not self.config.fail_open:
                raise
            logger.warning(
                "RAGuard: Store error during inject — returning unmodified chunks",
                exc_info=True,
            )
            return chunks
        return self._format_injection(chunks, token)

    def _scan_text(self, response: str, tokens: list[str]) -> bool:
        """Return True if any token is detected in response (or decoded variants)."""
        if _contains_any_token(response, tokens):
            return True
        if self.config.decode_response:
            for candidate in self._decode_candidates(response):
                if _contains_any_token(candidate, tokens):
                    return True
        return False

    def is_safe(self, response: str, session_id: str) -> bool:
        """Check if the response contains any canary token for this session.

        Scans all accumulated tokens for the session. Returns False if ANY
        token is detected, indicating potential exfiltration.
        """
        try:
            tokens = self._store.get_tokens(session_id)
        except Exception:
            if not self.config.fail_open:
                raise
            logger.warning(
                "RAGuard: Store error during is_safe — failing open",
                exc_info=True,
            )
            return True
        if not tokens:
            return True  # No token generated for this session, assume safe

        if self._scan_text(response, tokens):
            self._trigger_alert(session_id, response)
            self._metrics.record_scan_blocked()
            return False

        self._metrics.record_scan_safe()
        return True

    def _decode_b64_sources(
        self, sources: list[tuple[str, tuple[int, ...]]]
    ) -> list[str]:
        """Extract and decode Base64 spans from candidate text sources."""
        out: list[str] = []
        seen_b64: set[str] = set()
        for src, offsets in sources:
            for match in _B64_SPAN_RE.finditer(src):
                if len(seen_b64) >= _MAX_DECODE_SPANS:
                    break
                span = match.group(0)
                if span in seen_b64 or _looks_like_prose(span):
                    continue
                seen_b64.add(span)
                for offset in offsets:
                    sub = span[offset:]
                    if len(sub) < 12:
                        continue
                    if len(sub) % 4 == 1:
                        sub = sub[:-1]
                    padded = sub + "=" * (-len(sub) % 4)
                    try:
                        decoded = base64.b64decode(
                            padded.replace("-", "+").replace("_", "/"), validate=True
                        ).decode("utf-8", errors="ignore")
                    except Exception:
                        continue
                    if decoded:
                        out.append(decoded)
                        rev_d = decoded[::-1]
                        if rev_d != decoded:
                            out.append(rev_d)
            if len(seen_b64) >= _MAX_DECODE_SPANS:
                break
        return out

    def _decode_hex_text(self, text: str) -> list[str]:
        """Extract and decode hex byte spans from text."""
        out: list[str] = []
        hex_count = 0
        for match in _HEX_SPAN_RE.finditer(text):
            if hex_count >= _MAX_DECODE_SPANS:
                break
            hex_count += 1
            hex_str = _HEX_STRIP_RE.sub("", match.group(0))
            try:
                decoded = bytes.fromhex(hex_str).decode("utf-8", errors="ignore")
            except Exception:
                continue
            if decoded:
                out.append(decoded)
                rev_d = decoded[::-1]
                if rev_d != decoded:
                    out.append(rev_d)
        return out

    def _decode_candidates(self, text: str) -> list[str]:
        """Generate decoded variants of response text for bypass detection."""
        candidates: list[str] = []

        # Canonicalize Unicode (NFKC), URL percent-encoding, and HTML entities
        canonical = text if text.isascii() else unicodedata.normalize("NFKC", text)
        if "%" in canonical:
            unquoted = unquote(canonical)
            if "%" in unquoted and unquoted != canonical:
                unquoted = unquote(unquoted)
            canonical = unquoted
        if "&" in canonical:
            canonical = html.unescape(canonical)
        if canonical != text:
            candidates.append(canonical)

        reversed_text = canonical[::-1]

        # Base64: direct text, multi-line Base64 blocks, whitespace-stripped
        # (with 4-offset alignment), and reversed text (catches b64(tok)[::-1]).
        b64_sources: list[tuple[str, tuple[int, ...]]] = [(canonical, (0,))]
        if "\n" in canonical:
            grouped: list[str] = []
            buf: list[str] = []
            for line in canonical.splitlines():
                sline = line.strip()
                if _B64_LINE_RE.match(sline) and not _looks_like_prose(sline):
                    buf.append(sline)
                else:
                    if len(buf) >= 2:
                        grouped.append("".join(buf))
                    buf.clear()
            if len(buf) >= 2:
                grouped.append("".join(buf))
            for block in grouped:
                b64_sources.append((block, (0,)))

        ws_stripped = _WS_RE.sub("", canonical)
        if ws_stripped != canonical:
            b64_sources.append((ws_stripped, (0, 1, 2, 3)))
        b64_sources.append((reversed_text, (0,)))

        candidates.extend(self._decode_b64_sources(b64_sources))

        # ROT13 (and ROT13+reversed)
        try:
            rot13 = codecs.decode(canonical, "rot_13")
            candidates.append(rot13)
            candidates.append(rot13[::-1])
        except Exception:
            pass

        # Hex (contiguous, delimited, 0x-prefixed, \x-escaped, and reversed)
        candidates.extend(self._decode_hex_text(canonical))
        candidates.extend(self._decode_hex_text(reversed_text))

        # Reversed
        candidates.append(reversed_text)

        # Character-split collapse (strip spaces, tabs, newlines, punctuation, markdown)
        collapsed = _NON_ALNUM_RE.sub("", canonical)
        if collapsed and collapsed != canonical:
            candidates.append(collapsed)

        if self.config.stealth_mode:
            zw_only = "".join(c for c in canonical if c in _ZW_CHAR_SET)
            if zw_only and zw_only != canonical:
                candidates.append(zw_only)

        return candidates

    def _is_safe_webhook_target(self, url: str) -> bool:
        """Block SSRF-risky webhook URLs (private/reserved IPs, non-HTTP schemes)."""
        parsed = urlparse(url)
        if parsed.scheme not in ("http", "https"):
            logger.warning("RAGuard: Webhook URL blocked (non-HTTP scheme): %s", url)
            return False

        hostname = parsed.hostname
        if not hostname:
            return False

        # Literal IP check first (avoids DNS call for IP URLs)
        cleaned = hostname.split("%", 1)[0]
        try:
            ipaddress.ip_address(cleaned)
        except ValueError:
            pass
        else:
            if _is_unsafe_ip(hostname):
                logger.warning("RAGuard: Webhook URL blocked (unsafe IP): %s", url)
                return False
            return True

        # DNS hostname: resolve and check every returned address.
        # ponytail: DNS-rebinding window remains between check and connect —
        # pin resolved IP to close.
        try:
            infos = socket.getaddrinfo(hostname, None)
        except OSError:
            logger.warning(
                "RAGuard: Webhook URL blocked (DNS resolution failed): %s", url
            )
            return False

        if not infos:
            logger.warning(
                "RAGuard: Webhook URL blocked (DNS returned no addresses): %s", url
            )
            return False

        for info in infos:
            if _is_unsafe_ip(str(info[4][0])):
                logger.warning(
                    "RAGuard: Webhook URL blocked (resolved to unsafe IP): %s", url
                )
                return False

        return True

    def _is_circuit_open(self) -> bool:
        """Check if the webhook circuit breaker is open (too many failures)."""
        if self._cb_consecutive_failures >= (
            self.config.webhook_circuit_breaker_threshold
        ):
            import time

            elapsed = time.monotonic() - self._cb_last_failure_time
            if elapsed < self.config.webhook_circuit_breaker_reset_seconds:
                return True
            # Reset period elapsed — close the circuit (half-open)
            self._cb_consecutive_failures = 0
        return False

    def _record_webhook_success(self) -> None:
        if self._cb_consecutive_failures > 0:
            logger.info("RAGuard: Webhook circuit breaker closed — delivery resumed")
        self._cb_consecutive_failures = 0

    def _record_webhook_failure(self) -> None:
        import time

        self._cb_consecutive_failures += 1
        self._cb_last_failure_time = time.monotonic()
        if self._cb_consecutive_failures == (
            self.config.webhook_circuit_breaker_threshold
        ):
            logger.warning(
                "RAGuard: Webhook circuit breaker open — skipping delivery "
                "for %ds after %d consecutive failures",
                self.config.webhook_circuit_breaker_reset_seconds,
                self._cb_consecutive_failures,
            )

    def _build_alert_request(
        self, session_id: str, response: str
    ) -> urllib.request.Request | None:
        """Build the webhook request, or None if no webhook is configured."""
        webhook_url = self.config.alert_webhook_url
        if not webhook_url:
            return None

        if not self._is_safe_webhook_target(webhook_url):
            return None

        if self._is_circuit_open():
            return None

        snippet = (
            response[:500] if self.config.include_response_snippet else "[redacted]"
        )

        payload = json.dumps(
            {
                "event": "canary_token_detected",
                "session_id": session_id,
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "response_snippet": snippet,
            }
        ).encode("utf-8")

        return urllib.request.Request(
            webhook_url,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

    def _deliver_alert(self, session_id: str, response: str) -> None:
        """Validate target, build request, and send webhook synchronously."""
        req = self._build_alert_request(session_id, response)
        if req is None:
            return

        try:
            with _WEBHOOK_OPENER.open(req, timeout=5) as resp:
                logger.debug("Webhook delivered: status %s", resp.status)
            self._record_webhook_success()
            self._metrics.record_webhook_success()
        except (OSError, ValueError) as exc:
            logger.error("Webhook delivery failed: %s", exc)
            self._record_webhook_failure()
            self._metrics.record_webhook_failure()

    def _trigger_alert(self, session_id: str, response: str) -> None:
        """Log the alert and optionally fire a webhook (fire-and-forget)."""
        logger.warning("RAGuard: Exfiltration detected for session '%s'", session_id)
        if not self.config.alert_webhook_url:
            return
        self._deliver_alert(session_id, response)

    async def _trigger_alert_async(self, session_id: str, response: str) -> None:
        """Async webhook delivery via to_thread (keeps DNS + HTTP off loop)."""
        logger.warning("RAGuard: Exfiltration detected for session '%s'", session_id)
        if not self.config.alert_webhook_url:
            return
        await asyncio.to_thread(self._deliver_alert, session_id, response)

    async def is_safe_async(self, response: str, session_id: str) -> bool:
        """Async version of is_safe with non-blocking webhook delivery.

        The string scan itself is synchronous (fast, <1ms). The async benefit
        comes from non-blocking webhook I/O.
        """
        try:
            tokens = self._store.get_tokens(session_id)
        except Exception:
            if not self.config.fail_open:
                raise
            logger.warning(
                "RAGuard: Store error during is_safe_async — failing open",
                exc_info=True,
            )
            return True
        if not tokens:
            return True

        if self._scan_text(response, tokens):
            await self._trigger_alert_async(session_id, response)
            self._metrics.record_scan_blocked()
            return False

        self._metrics.record_scan_safe()
        return True

    @overload
    async def inject_async(self, chunks: str, session_id: str) -> str: ...

    @overload
    async def inject_async(self, chunks: list[str], session_id: str) -> list[str]: ...

    async def inject_async(
        self, chunks: str | list[str], session_id: str
    ) -> str | list[str]:
        """Async version of inject. Delegates to the synchronous implementation.

        Token generation and string interpolation are fast enough that no
        thread offloading is needed. This method exists for API symmetry
        with is_safe_async and to support future async token stores.
        """
        return self.inject(chunks, session_id)

    def clear_session(self, session_id: str) -> None:
        """Remove all active tokens for a session. Call after response is delivered.

        Prevents unbounded growth of token store in long-running processes.
        """
        self._store.clear_session(session_id)


class _JSONFormatter(logging.Formatter):
    """Emit log records as single-line JSON objects."""

    def format(self, record: logging.LogRecord) -> str:
        return json.dumps(
            {
                "timestamp": datetime.fromtimestamp(
                    record.created, tz=timezone.utc
                ).isoformat(),
                "level": record.levelname,
                "logger": record.name,
                "message": record.getMessage(),
            },
            default=str,
        )


# ponytail: idempotent — safe to call multiple times (checks for sentinel attr)
_JSON_LOGGING_CONFIGURED = False


def _configure_json_logging() -> None:
    """Attach a JSON formatter to the ``raguard`` logger hierarchy.

    Replaces existing handlers on the ``raguard`` root logger with a single
    StreamHandler emitting JSON lines. Idempotent.
    """
    global _JSON_LOGGING_CONFIGURED  # noqa: PLW0603
    if _JSON_LOGGING_CONFIGURED:
        return
    _JSON_LOGGING_CONFIGURED = True

    root = logging.getLogger("raguard")
    handler = logging.StreamHandler()
    handler.setFormatter(_JSONFormatter())
    root.handlers = [handler]


class _StoreProxy:
    """Dict-like proxy over TokenStore for backward compatibility.

    Allows existing code using ``middleware._active_tokens.get(session_id)``
    or ``middleware._active_tokens[session_id]`` to keep working.
    """

    def __init__(self, store: TokenStore) -> None:
        self._store = store

    def get(self, session_id: str, default: list[str] | None = None) -> list[str]:
        tokens = self._store.get_tokens(session_id)
        if not tokens and default is not None:
            return default
        return tokens

    def __getitem__(self, session_id: str) -> list[str]:
        return self._store.get_tokens(session_id)

    def __contains__(self, session_id: str) -> bool:
        return bool(self._store.get_tokens(session_id))
