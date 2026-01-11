"""Tests for the token counter."""

from __future__ import annotations

from relay_gateway.ratelimit import tokenization
from relay_gateway.ratelimit.tokenization import count_request_tokens, count_tokens
from relay_gateway.schemas.openai import (
    ChatCompletionRequest,
    ChatMessage,
    CompletionRequest,
    EmbeddingsRequest,
)


def test_empty_text_is_zero() -> None:
    assert count_tokens("gpt-4", "") == 0


def test_known_model_returns_positive_count() -> None:
    n = count_tokens("gpt-4", "hello world, how are you?")
    assert n > 0


def test_unknown_model_falls_back_but_still_counts() -> None:
    n = count_tokens("qwen2.5:7b", "the quick brown fox jumps over the lazy dog")
    assert n > 0


def test_counter_is_cached_per_model() -> None:
    # Force a fresh cache so we can detect it being populated.
    tokenization._counter_cache.clear()
    count_tokens("gpt-4o-mini", "hi")
    assert "gpt-4o-mini" in tokenization._counter_cache
    cached = tokenization._counter_cache["gpt-4o-mini"]
    count_tokens("gpt-4o-mini", "hi again")
    # Same callable instance - we didn't rebuild it.
    assert tokenization._counter_cache["gpt-4o-mini"] is cached


def test_count_request_tokens_chat() -> None:
    req = ChatCompletionRequest(
        model="gpt-4",
        messages=[
            ChatMessage(role="user", content="hello"),
            ChatMessage(role="assistant", content="world"),
        ],
    )
    assert count_request_tokens(req) > 0


def test_count_request_tokens_chat_handles_content_blocks() -> None:
    req = ChatCompletionRequest(
        model="gpt-4",
        messages=[
            ChatMessage(
                role="user",
                content=[
                    {"type": "text", "text": "describe this image"},
                    {"type": "image_url", "image_url": {"url": "data:..."}},
                ],
            )
        ],
    )
    # Image url is ignored; we still count the text portion.
    assert count_request_tokens(req) > 0


def test_count_request_tokens_completion_string() -> None:
    req = CompletionRequest(model="gpt-4", prompt="please complete this")
    assert count_request_tokens(req) > 0


def test_count_request_tokens_completion_token_ids() -> None:
    req = CompletionRequest(model="gpt-4", prompt=[1, 2, 3, 4, 5])
    # Token-id prompts pass through the synthetic-string approximation.
    assert count_request_tokens(req) > 0


def test_count_request_tokens_embeddings_list() -> None:
    req = EmbeddingsRequest(model="text-embedding-3-small", input=["hi", "there"])
    assert count_request_tokens(req) > 0
