"""Smoke tests for the token counter stub."""

from __future__ import annotations

from relay_gateway.ratelimit.tokenization import count_tokens


def test_empty_text_is_zero() -> None:
    assert count_tokens("gpt-4", "") == 0


def test_known_model_returns_positive_count() -> None:
    n = count_tokens("gpt-4", "hello world, how are you?")
    assert n > 0


def test_unknown_model_falls_back_but_still_counts() -> None:
    # qwen2.5 isn't in tiktoken's table; we should get cl100k_base or the
    # char-based approximation - either way a positive count.
    n = count_tokens("qwen2.5:7b", "the quick brown fox jumps over the lazy dog")
    assert n > 0
