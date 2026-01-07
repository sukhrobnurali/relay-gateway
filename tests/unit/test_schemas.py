"""Tests for the OpenAI-shaped Pydantic schemas."""

from __future__ import annotations

import pytest

from relay_gateway.schemas.openai import (
    ChatCompletionChunk,
    ChatCompletionDelta,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    EmbeddingObject,
    EmbeddingsResponse,
    ToolCall,
    ToolDefinition,
    Usage,
)


def test_chat_request_minimum_fields() -> None:
    req = ChatCompletionRequest(
        model="gpt-4o",
        messages=[ChatMessage(role="user", content="hi")],
    )
    assert req.stream is False
    assert req.temperature is None


def test_chat_request_temperature_range_enforced() -> None:
    with pytest.raises(ValueError, match="less than or equal to 2"):
        ChatCompletionRequest(
            model="x",
            messages=[ChatMessage(role="user", content="hi")],
            temperature=2.5,
        )


def test_chat_request_extra_fields_allowed_for_forward_compat() -> None:
    # OpenAI ships new fields - we must not 422 on them.
    req = ChatCompletionRequest.model_validate(
        {
            "model": "x",
            "messages": [{"role": "user", "content": "hi"}],
            "some_brand_new_field": True,
        }
    )
    assert req.model == "x"


def test_message_with_content_blocks() -> None:
    msg = ChatMessage(
        role="user",
        content=[
            {"type": "text", "text": "what's in this image?"},
            {"type": "image_url", "image_url": {"url": "data:image/png;base64,xxx"}},
        ],
    )
    assert isinstance(msg.content, list)
    assert msg.content[0]["type"] == "text"


def test_tool_call_round_trip() -> None:
    tc = ToolCall(
        id="call_1",
        function={"name": "get_weather", "arguments": '{"city": "Tashkent"}'},  # type: ignore[arg-type]
    )
    data = tc.model_dump()
    assert data["type"] == "function"
    assert data["function"]["name"] == "get_weather"


def test_tool_definition_passthrough() -> None:
    t = ToolDefinition(function={"name": "f", "parameters": {"type": "object"}})
    assert t.type == "function"


def test_chat_response_auto_id_and_created() -> None:
    r = ChatCompletionResponse(
        model="x",
        choices=[],
    )
    assert r.id.startswith("chatcmpl-")
    assert r.created > 0


def test_chunk_delta_partial() -> None:
    c = ChatCompletionChunk(
        id="x",
        created=1,
        model="m",
        choices=[
            {"index": 0, "delta": ChatCompletionDelta(content="hel")},  # type: ignore[list-item]
        ],
    )
    assert c.choices[0].delta.content == "hel"


def test_embeddings_response_shape() -> None:
    r = EmbeddingsResponse(
        data=[EmbeddingObject(index=0, embedding=[0.1, 0.2])],
        model="m",
        usage=Usage(prompt_tokens=3, total_tokens=3),
    )
    assert r.object == "list"
    assert r.data[0].object == "embedding"
