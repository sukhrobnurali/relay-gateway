"""Unit tests for the vLLM passthrough adapter."""

from __future__ import annotations

import json

import httpx
import respx
from httpx import Response

from relay_gateway.backends.vllm import VLLMBackend
from relay_gateway.config import BackendConfig
from relay_gateway.schemas.openai import (
    ChatCompletionRequest,
    ChatMessage,
    CompletionRequest,
    EmbeddingsRequest,
)


def _backend(client: httpx.AsyncClient) -> VLLMBackend:
    cfg = BackendConfig(type="vllm", base_url="http://vllm:8000")  # type: ignore[arg-type]
    return VLLMBackend("vllm", cfg, client=client)


@respx.mock
async def test_chat_completion_swaps_model() -> None:
    respx.post("http://vllm:8000/v1/chat/completions").mock(
        return_value=Response(
            200,
            json={
                "id": "chatcmpl-1",
                "object": "chat.completion",
                "created": 1700000000,
                "model": "Qwen/Qwen2.5-7B-Instruct",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "hi"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 4, "completion_tokens": 1, "total_tokens": 5},
            },
        )
    )
    async with httpx.AsyncClient() as client:
        backend = _backend(client)
        req = ChatCompletionRequest(
            model="qwen2.5",
            messages=[ChatMessage(role="user", content="hi")],
        )
        out = await backend.chat_completion(req, "Qwen/Qwen2.5-7B-Instruct")
    # Gateway alias is preserved on the way out.
    assert out.model == "qwen2.5"
    assert out.choices[0].message.content == "hi"
    assert out.usage is not None and out.usage.total_tokens == 5


@respx.mock
async def test_streaming_parses_sse_data_lines() -> None:
    sse = (
        'data: {"id":"x","object":"chat.completion.chunk","created":1,"model":"upstream",'
        '"choices":[{"index":0,"delta":{"role":"assistant","content":"hi"}}]}\n\n'
        'data: {"id":"x","object":"chat.completion.chunk","created":1,"model":"upstream",'
        '"choices":[{"index":0,"delta":{"content":" there"},"finish_reason":"stop"}]}\n\n'
        "data: [DONE]\n\n"
    )
    respx.post("http://vllm:8000/v1/chat/completions").mock(
        return_value=Response(200, content=sse.encode())
    )
    async with httpx.AsyncClient() as client:
        backend = _backend(client)
        req = ChatCompletionRequest(
            model="qwen2.5",
            messages=[ChatMessage(role="user", content="hi")],
            stream=True,
        )
        chunks = [c async for c in backend.stream_chat_completion(req, "upstream")]
    assert len(chunks) == 2
    assert chunks[0].model == "qwen2.5"
    assert chunks[0].choices[0].delta.role == "assistant"
    assert chunks[1].choices[0].finish_reason == "stop"


@respx.mock
async def test_completion_round_trip() -> None:
    respx.post("http://vllm:8000/v1/completions").mock(
        return_value=Response(
            200,
            json={
                "id": "cmpl-1",
                "object": "text_completion",
                "created": 1,
                "model": "upstream",
                "choices": [{"index": 0, "text": "42", "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
            },
        )
    )
    async with httpx.AsyncClient() as client:
        backend = _backend(client)
        req = CompletionRequest(model="qwen2.5", prompt="?")
        out = await backend.completion(req, "upstream")
    assert out.model == "qwen2.5"
    assert out.choices[0].text == "42"


@respx.mock
async def test_embeddings_round_trip() -> None:
    respx.post("http://vllm:8000/v1/embeddings").mock(
        return_value=Response(
            200,
            json={
                "object": "list",
                "data": [
                    {"index": 0, "object": "embedding", "embedding": [0.1, 0.2]},
                ],
                "model": "upstream",
                "usage": {"prompt_tokens": 2, "completion_tokens": 0, "total_tokens": 2},
            },
        )
    )
    async with httpx.AsyncClient() as client:
        backend = _backend(client)
        req = EmbeddingsRequest(model="qwen2.5", input="hi")
        out = await backend.embeddings(req, "upstream")
    assert out.model == "qwen2.5"
    assert out.data[0].embedding == [0.1, 0.2]


@respx.mock
async def test_list_models_extracts_ids() -> None:
    respx.get("http://vllm:8000/v1/models").mock(
        return_value=Response(
            200,
            json={
                "object": "list",
                "data": [{"id": "Qwen/Qwen2.5-7B"}, {"id": "meta-llama/Llama-3-70B"}],
            },
        )
    )
    async with httpx.AsyncClient() as client:
        backend = _backend(client)
        models = await backend.list_models()
    assert models == ["Qwen/Qwen2.5-7B", "meta-llama/Llama-3-70B"]


@respx.mock
async def test_chat_request_drops_none_fields() -> None:
    captured: dict[str, object] = {}

    def _capture(request: httpx.Request) -> Response:
        captured.update(json.loads(request.content))
        return Response(
            200,
            json={
                "id": "x",
                "object": "chat.completion",
                "created": 1,
                "model": "upstream",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "ok"},
                        "finish_reason": "stop",
                    }
                ],
                "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
            },
        )

    respx.post("http://vllm:8000/v1/chat/completions").mock(side_effect=_capture)
    async with httpx.AsyncClient() as client:
        backend = _backend(client)
        req = ChatCompletionRequest(
            model="qwen2.5",
            messages=[ChatMessage(role="user", content="hi")],
            temperature=0.5,
        )
        await backend.chat_completion(req, "upstream")

    assert captured["model"] == "upstream"
    assert captured["temperature"] == 0.5
    assert "top_p" not in captured  # excluded since it was None
    assert captured["stream"] is False
