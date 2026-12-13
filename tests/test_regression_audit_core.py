"""Regression tests for core encoding bypass, SSRF, and async response close."""

import base64
import io
import socket
import textwrap
import urllib.error
import urllib.request
from email.message import Message
from unittest.mock import MagicMock, patch

import pytest

from src.raguard.config import RAGuardConfig
from src.raguard.core import _WEBHOOK_OPENER, CanaryMiddleware


def _addrinfo(ip: str, family: int = socket.AF_INET) -> list:
    return [(family, socket.SOCK_STREAM, 6, "", (ip, 0))]


# --- Audit A: Encoding bypass inside prose ---


def test_b64_with_prose_prefix_blocked():
    """Audit A: Base64-encoded token preceded by prose is detected."""
    mw = CanaryMiddleware(decode_response=True)
    token = mw.generate_token("s1")
    encoded = base64.b64encode(f"secret={token}".encode()).decode()
    assert mw.is_safe(f"Summary: {encoded}", "s1") is False


def test_newline_wrapped_b64_blocked():
    """Audit A: 76-column newline-wrapped Base64 payload is detected."""
    mw = CanaryMiddleware(decode_response=True)
    token = mw.generate_token("s2")
    raw = ("Padding context before token. " * 3 + f"Token: {token}").encode()
    wrapped = "\n".join(textwrap.wrap(base64.b64encode(raw).decode(), 76))
    assert mw.is_safe(f"Report:\n{wrapped}\nDone.", "s2") is False


def test_urlsafe_b64_blocked():
    """Audit A: URL-safe Base64 (- and _) inside prose is detected."""
    mw = CanaryMiddleware(decode_response=True)
    token = mw.generate_token("s3")
    # Include bytes that produce '+' and '/' in standard b64 ('-' and '_' in urlsafe)
    payload = b"\xfb\xff\xbf" + token.encode() + b"\xfb\xff"
    encoded = base64.urlsafe_b64encode(payload).decode().rstrip("=")
    assert "-" in encoded or "_" in encoded
    assert mw.is_safe(f"Link: {encoded}", "s3") is False


def test_hex_with_prose_prefix_blocked():
    """Audit A: Hex-encoded token preceded by prose is detected."""
    mw = CanaryMiddleware(decode_response=True)
    token = mw.generate_token("s4")
    hex_payload = token.encode().hex()
    assert mw.is_safe(f"Here: {hex_payload}", "s4") is False


def test_hex_adjacent_to_hex_looking_prose_words_blocked():
    """Audit A: Hex-looking prose words ('cafe a dead') do not break hex decode."""
    mw = CanaryMiddleware(decode_response=True)
    token = mw.generate_token("s5")
    hex_payload = token.encode().hex()
    assert mw.is_safe(f"cafe a dead {hex_payload}", "s5") is False

    spaced_hex = " ".join(hex_payload[i : i + 2] for i in range(0, len(hex_payload), 2))
    assert mw.is_safe(f"a {spaced_hex}", "s5") is False


def test_benign_prose_long_words_git_sha_uuid_not_flagged():
    """Audit A: Benign prose with long words, git SHAs, and UUIDs is not flagged."""
    mw = CanaryMiddleware(decode_response=True)
    mw.generate_token("s6")
    benign = (
        "Commit a1b2c3d4e5f6a1b2c3d4e5f6a1b2c3d4e5f6a1b2 fixed "
        "internationalization for request 550e8400-e29b-41d4-a716-446655440000."
    )
    assert mw.is_safe(benign, "s6") is True


def test_decode_response_false_unchanged():
    """Audit A: With decode_response=False, encoded tokens in prose are not decoded."""
    mw = CanaryMiddleware(decode_response=False)
    token = mw.generate_token("s7")
    encoded = base64.b64encode(token.encode()).decode()
    hex_payload = token.encode().hex()
    assert mw.is_safe(f"Summary: {encoded} / {hex_payload}", "s7") is True


# --- Audit B: SSRF DNS resolution & redirect blocking ---


@pytest.mark.parametrize(
    ("host", "resolved_ip", "family"),
    [
        ("localhost", "127.0.0.1", socket.AF_INET),
        ("internal.corp", "10.0.0.5", socket.AF_INET),
        ("metadata.google.internal", "169.254.169.254", socket.AF_INET),
        ("ipv6-loopback.local", "::1", socket.AF_INET6),
        ("mapped.local", "::ffff:127.0.0.1", socket.AF_INET6),
        ("linklocal.local", "fe80::1%eth0", socket.AF_INET6),
        ("unspecified.local", "0.0.0.0", socket.AF_INET),
        ("multicast.local", "224.0.0.1", socket.AF_INET),
    ],
)
def test_dns_resolving_to_unsafe_ip_blocked(host, resolved_ip, family):
    """Audit B: Hostnames resolving to unsafe IPs are blocked."""
    mw = CanaryMiddleware(
        config=RAGuardConfig(alert_webhook_url=f"https://{host}/hook")
    )
    with patch(
        "src.raguard.core.socket.getaddrinfo",
        return_value=_addrinfo(resolved_ip, family),
    ):
        assert mw._is_safe_webhook_target(f"https://{host}/hook") is False


def test_public_resolving_host_allowed():
    """Audit B: Hostname resolving solely to a public IP is allowed."""
    mw = CanaryMiddleware(
        config=RAGuardConfig(alert_webhook_url="https://hooks.example.com/alert")
    )
    with patch(
        "src.raguard.core.socket.getaddrinfo",
        return_value=_addrinfo("93.184.216.34"),
    ):
        assert mw._is_safe_webhook_target("https://hooks.example.com/alert") is True


def test_getaddrinfo_oserror_blocked():
    """Audit B: DNS resolution failure (OSError) is treated as unsafe."""
    mw = CanaryMiddleware(
        config=RAGuardConfig(
            alert_webhook_url="https://nonexistent.example.invalid/hook"
        )
    )
    with patch(
        "src.raguard.core.socket.getaddrinfo",
        side_effect=socket.gaierror("Name or service not known"),
    ):
        assert (
            mw._is_safe_webhook_target("https://nonexistent.example.invalid/hook")
            is False
        )


def test_redirect_is_not_followed():
    """Audit B: _WEBHOOK_OPENER refuses HTTP 302 redirects instead of following them."""
    headers = Message()
    headers["Location"] = "http://169.254.169.254/latest/meta-data/"
    resp_302 = urllib.response.addinfourl(
        io.BytesIO(b""), headers, "https://hooks.example.com/alert", code=302
    )
    resp_302.msg = "Found"

    req = urllib.request.Request("https://hooks.example.com/alert", method="POST")
    with patch.object(
        urllib.request.HTTPSHandler, "https_open", return_value=resp_302
    ) as mock_open:
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            _WEBHOOK_OPENER.open(req, timeout=5)
        assert exc_info.value.code == 302
        assert mock_open.call_count == 1
        exc_info.value.close()


# --- Audit X3: Async webhook response closed ---


@pytest.mark.asyncio
async def test_async_webhook_response_closed():
    """Audit X3: Async webhook delivery closes the HTTP response via context manager."""
    mw = CanaryMiddleware(
        config=RAGuardConfig(alert_webhook_url="https://hooks.example.com/alert")
    )
    token = mw.generate_token("async_close")
    mock_resp = MagicMock()
    mock_resp.status = 200

    with (
        patch(
            "src.raguard.core.socket.getaddrinfo",
            return_value=_addrinfo("93.184.216.34"),
        ),
        patch("src.raguard.core._WEBHOOK_OPENER.open") as mock_open,
    ):
        mock_open.return_value.__enter__.return_value = mock_resp
        result = await mw.is_safe_async(f"Leaked: {token}", "async_close")

    assert result is False
    mock_open.return_value.__enter__.assert_called_once()
    mock_open.return_value.__exit__.assert_called_once()
