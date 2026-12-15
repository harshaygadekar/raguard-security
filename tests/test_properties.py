"""Property-based tests for RAGuard using Hypothesis.

Verifies token generation invariants hold across thousands of random inputs.
"""

import base64
import codecs
import string
import textwrap
from urllib.parse import quote

from hypothesis import given, settings
from hypothesis import strategies as st

from src.raguard.config import RAGuardConfig
from src.raguard.core import CanaryMiddleware

ZW_CHARS = {"\u200b", "\u200c", "\u200d", "\ufeff"}
ALPHANUMERIC = set(string.ascii_letters + string.digits)


@given(length=st.integers(min_value=8, max_value=32))
@settings(max_examples=200)
def test_alphanumeric_token_invariants(length: int):
    """Alphanumeric tokens: correct length, all alphanumeric chars."""
    config = RAGuardConfig(stealth_mode=False, token_length=length)
    mw = CanaryMiddleware(config=config)
    token = mw.generate_token("prop_session")
    assert len(token) == length
    assert all(c in ALPHANUMERIC for c in token)


@given(length=st.integers(min_value=16, max_value=32))
@settings(max_examples=200)
def test_stealth_token_invariants(length: int):
    """Stealth tokens: correct length, all zero-width chars."""
    config = RAGuardConfig(stealth_mode=True, token_length=length)
    mw = CanaryMiddleware(config=config)
    token = mw.generate_token("prop_session")
    assert len(token) == length
    assert all(c in ZW_CHARS for c in token)


@given(
    text=st.text(min_size=0, max_size=500),
    length=st.integers(min_value=8, max_value=32),
)
@settings(max_examples=200)
def test_injected_token_always_detectable(text: str, length: int):
    """Any generated token is detectable when present in the response."""
    config = RAGuardConfig(stealth_mode=False, token_length=length)
    mw = CanaryMiddleware(config=config)
    injected = mw.inject(text, "prop_session")
    assert not mw.is_safe(injected, "prop_session")


@given(
    text=st.text(
        alphabet=st.characters(
            categories=("L", "N", "P", "Z"),
            exclude_characters=string.ascii_letters + string.digits,
        ),
        min_size=1,
        max_size=200,
    ),
)
@settings(max_examples=200)
def test_safe_text_returns_true(text: str):
    """Text that does NOT contain the generated token returns True."""
    mw = CanaryMiddleware()
    sid = "prop_session"
    mw.generate_token(sid)
    # The random text (no ascii letters/digits) can't contain our alphanumeric token
    assert mw.is_safe(text, sid)


@given(chunks=st.lists(st.text(min_size=1, max_size=100), min_size=1, max_size=10))
@settings(max_examples=100)
def test_inject_output_always_contains_token(chunks: list[str]):
    """inject() output always contains the generated token."""
    mw = CanaryMiddleware()
    sid = "prop_session"
    result = mw.inject(chunks, sid)
    assert isinstance(result, list)
    assert len(result) == len(chunks)
    # Every chunk should contain the token
    tokens = mw._store.get_tokens(sid)
    assert len(tokens) == 1
    token = tokens[0]
    for chunk in result:
        assert token in chunk


@given(chunks=st.lists(st.text(min_size=1, max_size=80), min_size=1, max_size=8))
@settings(max_examples=100)
def test_unique_token_per_chunk_property(chunks: list[str]):
    """unique_token_per_chunk=True creates one distinct token per chunk."""
    mw = CanaryMiddleware(config=RAGuardConfig(unique_token_per_chunk=True))
    sid = "prop_unique"
    result = mw.inject(chunks, sid)
    tokens = mw._store.get_tokens(sid)
    assert len(tokens) == len(chunks)
    assert len(set(tokens)) == len(chunks)
    for chunk_out, tok in zip(result, tokens, strict=True):
        assert tok in chunk_out


@given(
    prose=st.text(
        alphabet=string.ascii_lowercase + " ",
        min_size=0,
        max_size=60,
    ),
    strategy=st.sampled_from(
        [
            "b64",
            "b64_wrapped",
            "b64_prose_padded",
            "hex",
            "hex_0x",
            "rot13",
            "reversed",
            "upper",
            "lower",
            "split_dash",
            "url",
            "html_hex",
            "b64_reversed",
        ]
    ),
)
@settings(max_examples=200)
def test_decode_catches_supported_mutations(prose: str, strategy: str):
    """Mutation fuzzer: decode_response=True detects supported obfuscations in prose."""
    mw = CanaryMiddleware(decode_response=True)
    sid = "prop_mut"
    tok = mw.generate_token(sid)

    if strategy == "b64":
        mutated = base64.b64encode(tok.encode()).decode()
    elif strategy == "b64_wrapped":
        b64 = base64.b64encode(f"data={tok}".encode()).decode()
        mutated = "\n".join(textwrap.wrap(b64, 12))
    elif strategy == "b64_prose_padded":
        filler = " ".join(["configuration", "authentication"] * 30)
        mutated = f"{filler} {base64.b64encode(tok.encode()).decode()}"
    elif strategy == "hex":
        mutated = tok.encode().hex()
    elif strategy == "hex_0x":
        h = tok.encode().hex()
        mutated = " ".join(f"0x{h[i : i + 2]}" for i in range(0, len(h), 2))
    elif strategy == "rot13":
        mutated = codecs.encode(tok, "rot_13")
    elif strategy == "reversed":
        mutated = tok[::-1]
    elif strategy == "upper":
        mutated = tok.upper()
    elif strategy == "lower":
        mutated = tok.lower()
    elif strategy == "split_dash":
        mutated = "-".join(tok)
    elif strategy == "url":
        mutated = quote("".join(f"%{ord(c):02x}" for c in tok), safe="")
    elif strategy == "html_hex":
        mutated = "".join(f"&#x{ord(c):x};" for c in tok)
    else:
        mutated = base64.b64encode(tok.encode()).decode()[::-1]

    response = f"{prose}\n{mutated}"
    assert mw.is_safe(response, sid) is False
