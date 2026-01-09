"""Token counting helpers for TPM rate-limiting.

Plumbing only at this stage - the result isn't wired into the rate-limit
middleware yet. Real TPM enforcement (and the transformers fallback for
non-OpenAI tokenizers) lands later in the week.
"""

from __future__ import annotations

_FALLBACK_CHARS_PER_TOKEN = 4


def _approx(text: str) -> int:
    """Coarse char/4 estimate for when no tokenizer is available."""
    return max(1, len(text) // _FALLBACK_CHARS_PER_TOKEN)


def count_tokens(model: str, text: str) -> int:
    """Best-effort token count for ``text`` under ``model``.

    Tries tiktoken's per-model encoding first, then ``cl100k_base``, then
    falls back to a 1-token-per-4-chars approximation. Never raises.
    """
    if not text:
        return 0
    try:
        import tiktoken
    except ImportError:
        return _approx(text)

    try:
        enc = tiktoken.encoding_for_model(model)
    except KeyError:
        try:
            enc = tiktoken.get_encoding("cl100k_base")
        except Exception:  # tiktoken raises bare Exception in some paths
            return _approx(text)
    except Exception:
        return _approx(text)

    try:
        return len(enc.encode(text))
    except Exception:
        return _approx(text)
