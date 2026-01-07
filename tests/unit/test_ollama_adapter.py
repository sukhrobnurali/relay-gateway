"""Unit tests for OllamaBackend translation + IO."""

from __future__ import annotations

import pytest
import respx
from httpx import Response

from relay_gateway.backends.ollama import OllamaBackend
from relay_gateway.config import BackendConfig
from relay_gateway.schemas.openai import (
    ChatCompletionRequest,
    ChatMessage,
    EmbeddingsRequest,
)


def _backend() -> OllamaBackend:
    cfg = BackendConfig(type="ollama", base_url="http://ollama:11434")  # type: ignore[arg-type]
    return OllamaBackend("ollama", cfg)


def test_options_map_openai_params_to_ollama() -> None:
    b = _backend()
    req = ChatCompletionRequest(
        model="m",
        messages=[ChatMessage(role="user", content="x")],
        temperature=0.7,
        top_p=0.9,
        max_tokens=128,
        stop=["END"],
        seed=42,
        presence_penalty=0.1,
        frequency_penalty=-0.1,
    )
    opts = b._build_options(req)
    assert opts == {
        "temperature": 0.7,
        "top_p": 0.9,
        "stop": ["END"],
        "num_predict": 128,
        "seed": 42,
        "presence_penalty": 0.1,
        "frequency_penalty": -0.1,
    }


def test_options_omits_unset_fields() -> None:
    b = _backend()
    req = ChatCompletionRequest(model="m", messages=[ChatMessage(role="user", content="x")])
    assert b._build_options(req) == {}


def test_message_translation_passes_string_content_through() -> None:
    b = _backend()
    out = b._message_to_ollama(ChatMessage(role="user", content="hi"))
    assert out == {"role": "user", "content": "hi"}


def test_message_translation_concatenates_text_blocks_and_extracts_images() -> None:
    b = _backend()
    msg = ChatMessage(
        role="user",
        content=[
            {"type": "text", "text": "what is this"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,abc"}},
            {"type": "text", "text": "in detail"},
        ],
    )
    out = b._message_to_ollama(msg)
    assert out["content"] == "what is this\nin detail"
    assert out["images"] == ["data:image/png;base64,abc"]


def test_usage_reconstruction_from_ollama_payload() -> None:
    u = OllamaBackend._usage_from_ollama({"prompt_eval_count": 12, "eval_count": 34})
    assert u.prompt_tokens == 12
    assert u.completion_tokens == 34
    assert u.total_tokens == 46


def test_usage_handles_missing_counts() -> None:
    u = OllamaBackend._usage_from_ollama({})
    assert u.total_tokens == 0


@respx.mock
@pytest.mark.asyncio
async def test_chat_completion_round_trip() -> None:
    route = respx.post("http://ollama:11434/api/chat").mock(
        return_value=Response(
            200,
            json={
                "model": "qwen2.5:7b",
                "message": {"role": "assistant", "content": "the sky is blue"},
                "done": True,
                "done_reason": "stop",
                "prompt_eval_count": 5,
                "eval_count": 4,
            },
        )
    )
    b = _backend()
    req = ChatCompletionRequest(
        model="qwen2.5",
        messages=[ChatMessage(role="user", content="why is the sky blue?")],
    )
    resp = await b.chat_completion(req, "qwen2.5:7b")
    await b.aclose()

    assert route.called
    sent = route.calls[0].request
    assert b'"model":"qwen2.5:7b"' in sent.content
    assert b'"stream":false' in sent.content
    assert resp.choices[0].message.content == "the sky is blue"
    assert resp.choices[0].finish_reason == "stop"
    assert resp.usage is not None
    assert resp.usage.total_tokens == 9


@respx.mock
@pytest.mark.asyncio
async def test_embeddings_round_trip() -> None:
    respx.post("http://ollama:11434/api/embed").mock(
        return_value=Response(
            200,
            json={
                "model": "nomic-embed-text",
                "embeddings": [[0.1, 0.2, 0.3]],
                "prompt_eval_count": 3,
            },
        )
    )
    b = _backend()
    resp = await b.embeddings(
        EmbeddingsRequest(model="nomic", input="hello"),
        upstream_model="nomic-embed-text",
    )
    await b.aclose()
    assert resp.data[0].embedding == [0.1, 0.2, 0.3]
    assert resp.usage.prompt_tokens == 3


@respx.mock
@pytest.mark.asyncio
async def test_health_returns_false_on_connect_error() -> None:
    import httpx

    respx.get("http://ollama:11434/api/tags").mock(side_effect=httpx.ConnectError("boom"))
    b = _backend()
    ok = await b.health()
    await b.aclose()
    assert ok is False


@respx.mock
@pytest.mark.asyncio
async def test_list_models_extracts_names() -> None:
    respx.get("http://ollama:11434/api/tags").mock(
        return_value=Response(
            200,
            json={"models": [{"name": "qwen2.5:7b"}, {"name": "nomic-embed-text"}]},
        )
    )
    b = _backend()
    names = await b.list_models()
    await b.aclose()
    assert names == ["qwen2.5:7b", "nomic-embed-text"]
