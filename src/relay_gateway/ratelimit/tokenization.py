"""Token counting for TPM enforcement.

Resolution order, per model:
    1. ``tiktoken.encoding_for_model(model)`` - exact match for OpenAI models.
    2. ``tiktoken.get_encoding("cl100k_base")`` - decent approximation for
       most chat-tuned models (Llama-3, Qwen, etc) since their BPE tables
       are similar enough at the granularity we care about.
    3. ``transformers.AutoTokenizer.from_pretrained(model)`` - exact for HF
       hub models when the optional ``[hf]`` extra is installed. The first
       call downloads the tokenizer; we cache per-model so subsequent calls
       are cheap.
    4. ``len(text) // 4`` - dumb fallback so we never fail open silently.

We also expose ``count_request_tokens`` for the typed gateway requests.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from typing import Any

from relay_gateway.schemas.openai import (
    ChatCompletionRequest,
    ChatMessage,
    CompletionRequest,
    EmbeddingsRequest,
)

_FALLBACK_CHARS_PER_TOKEN = 4

# Per-model cache of ``(text) -> int`` counters. Populated lazily on first use
# and shared process-wide; tokenizers are immutable so a plain dict + lock is
# enough.
_counter_cache: dict[str, Callable[[str], int]] = {}
_cache_lock = threading.Lock()


def _approx(text: str) -> int:
    return max(1, len(text) // _FALLBACK_CHARS_PER_TOKEN)


def _try_tiktoken(model: str) -> Callable[[str], int] | None:
    try:
        import tiktoken
    except ImportError:
        return None
    try:
        enc = tiktoken.encoding_for_model(model)
    except KeyError:
        try:
            enc = tiktoken.get_encoding("cl100k_base")
        except Exception:
            return None
    except Exception:
        return None
    return lambda s: len(enc.encode(s))


def _try_transformers(model: str) -> Callable[[str], int] | None:
    try:
        from transformers import AutoTokenizer  # pyright: ignore[reportMissingImports]
    except ImportError:
        return None
    try:
        tok = AutoTokenizer.from_pretrained(model)
    except Exception:
        return None
    return lambda s: len(tok.encode(s, add_special_tokens=False))


def _resolve_counter(model: str) -> Callable[[str], int]:
    with _cache_lock:
        cached = _counter_cache.get(model)
        if cached is not None:
            return cached
    counter = _try_tiktoken(model) or _try_transformers(model) or _approx
    with _cache_lock:
        _counter_cache.setdefault(model, counter)
        return _counter_cache[model]


def count_tokens(model: str, text: str) -> int:
    """Best-effort token count for ``text`` under ``model``.

    Never raises; on any error falls back to a 1-token-per-4-chars estimate.
    """
    if not text:
        return 0
    try:
        return _resolve_counter(model)(text)
    except Exception:
        return _approx(text)


def _flatten_message_content(content: str | list[dict[str, Any]] | None) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    parts: list[str] = []
    for block in content:
        if block.get("type") == "text":
            parts.append(str(block.get("text", "")))
    return "\n".join(parts)


def _chat_text(messages: list[ChatMessage]) -> str:
    return "\n".join(_flatten_message_content(m.content) for m in messages)


def _completion_text(prompt: str | list[str] | list[int] | list[list[int]]) -> str:
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, list) and prompt and isinstance(prompt[0], str):
        return "\n".join(p for p in prompt if isinstance(p, str))
    # Token-id prompts: each int is already a token, return that count via a
    # synthetic string. The caller only uses the resulting count, so we
    # pre-stringify with the right length.
    if isinstance(prompt, list) and prompt and isinstance(prompt[0], int):
        return "x" * (len(prompt) * _FALLBACK_CHARS_PER_TOKEN)
    if isinstance(prompt, list) and prompt and isinstance(prompt[0], list):
        total = sum(len(p) for p in prompt if isinstance(p, list))
        return "x" * (total * _FALLBACK_CHARS_PER_TOKEN)
    return ""


def _embedding_text(input_: str | list[str] | list[int] | list[list[int]]) -> str:
    return _completion_text(input_)


def count_request_tokens(
    request: ChatCompletionRequest | CompletionRequest | EmbeddingsRequest,
) -> int:
    """Estimate input token cost for a typed gateway request."""
    if isinstance(request, ChatCompletionRequest):
        return count_tokens(request.model, _chat_text(request.messages))
    if isinstance(request, CompletionRequest):
        return count_tokens(request.model, _completion_text(request.prompt))
    return count_tokens(request.model, _embedding_text(request.input))
