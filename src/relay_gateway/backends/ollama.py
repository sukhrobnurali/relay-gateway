"""Ollama backend adapter.

Translates between the OpenAI request/response shapes the gateway speaks
internally and Ollama's native ``/api/chat``, ``/api/generate``, ``/api/embed``
endpoints. See https://github.com/ollama/ollama/blob/main/docs/api.md.

The shapes overlap mostly but not entirely:
    * Ollama uses ``options`` for sampling params (temperature, top_p, stop, ...)
    * ``max_tokens`` -> ``options.num_predict``
    * Ollama returns ``message`` (singular) and a final-chunk ``done=true`` with
      duration/eval-count fields used to reconstruct OpenAI ``usage``.
"""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator
from typing import Any

import httpx

from relay_gateway.config import BackendConfig
from relay_gateway.schemas.openai import (
    ChatCompletionChoice,
    ChatCompletionChunk,
    ChatCompletionChunkChoice,
    ChatCompletionDelta,
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatMessage,
    CompletionRequest,
    CompletionResponse,
    EmbeddingObject,
    EmbeddingsRequest,
    EmbeddingsResponse,
    Usage,
)


class OllamaBackend:
    """Adapter for an Ollama server."""

    name: str
    config: BackendConfig

    def __init__(
        self,
        name: str,
        config: BackendConfig,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self.name = name
        self.config = config
        self._client = client or httpx.AsyncClient(timeout=config.timeout)
        self._owns_client = client is None

    @property
    def base_url(self) -> str:
        return str(self.config.base_url).rstrip("/")

    # -- chat ---------------------------------------------------------------

    def _build_options(self, req: ChatCompletionRequest | CompletionRequest) -> dict[str, Any]:
        opts: dict[str, Any] = {}
        if req.temperature is not None:
            opts["temperature"] = req.temperature
        if req.top_p is not None:
            opts["top_p"] = req.top_p
        if req.stop is not None:
            opts["stop"] = [req.stop] if isinstance(req.stop, str) else req.stop
        if isinstance(req, ChatCompletionRequest):
            n = req.max_completion_tokens or req.max_tokens
        else:
            n = req.max_tokens
        if n is not None:
            opts["num_predict"] = n
        if isinstance(req, ChatCompletionRequest):
            if req.seed is not None:
                opts["seed"] = req.seed
            if req.presence_penalty is not None:
                opts["presence_penalty"] = req.presence_penalty
            if req.frequency_penalty is not None:
                opts["frequency_penalty"] = req.frequency_penalty
        return opts

    @staticmethod
    def _message_to_ollama(msg: ChatMessage) -> dict[str, Any]:
        # Ollama supports content as string only; for content blocks we
        # concatenate text parts. Multimodal blocks pass through the `images`
        # array (translated below for image_url blocks).
        out: dict[str, Any] = {"role": msg.role}
        images: list[str] = []
        if isinstance(msg.content, str):
            out["content"] = msg.content
        elif isinstance(msg.content, list):
            text_parts: list[str] = []
            for block in msg.content:
                btype = block.get("type")
                if btype == "text":
                    text_parts.append(str(block.get("text", "")))
                elif btype == "image_url":
                    url = block.get("image_url", {})
                    if isinstance(url, dict) and "url" in url:
                        images.append(url["url"])
            out["content"] = "\n".join(text_parts)
        else:
            out["content"] = ""
        if images:
            out["images"] = images
        if msg.tool_calls:
            out["tool_calls"] = [tc.model_dump() for tc in msg.tool_calls]
        return out

    def _build_chat_payload(
        self,
        request: ChatCompletionRequest,
        upstream_model: str,
        *,
        stream: bool,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": upstream_model,
            "messages": [self._message_to_ollama(m) for m in request.messages],
            "stream": stream,
        }
        opts = self._build_options(request)
        if opts:
            body["options"] = opts
        if request.tools:
            body["tools"] = [t.model_dump() for t in request.tools]
        if request.response_format and request.response_format.type == "json_object":
            body["format"] = "json"
        elif request.response_format and request.response_format.type == "json_schema":
            body["format"] = (request.response_format.json_schema or {}).get("schema") or "json"
        return body

    @staticmethod
    def _usage_from_ollama(payload: dict[str, Any]) -> Usage:
        prompt = int(payload.get("prompt_eval_count", 0) or 0)
        completion = int(payload.get("eval_count", 0) or 0)
        return Usage(
            prompt_tokens=prompt,
            completion_tokens=completion,
            total_tokens=prompt + completion,
        )

    @staticmethod
    def _finish_reason(done_reason: str | None) -> str | None:
        # Ollama uses "stop" or "length" similarly to OpenAI; "load" / None
        # mean "still going" or unknown.
        if done_reason in {"stop", "length"}:
            return done_reason
        return "stop" if done_reason else None

    async def chat_completion(
        self,
        request: ChatCompletionRequest,
        upstream_model: str,
    ) -> ChatCompletionResponse:
        body = self._build_chat_payload(request, upstream_model, stream=False)
        resp = await self._client.post(f"{self.base_url}/api/chat", json=body)
        resp.raise_for_status()
        data = resp.json()
        message_data = data.get("message", {}) or {}
        msg = ChatMessage(
            role=message_data.get("role", "assistant"),
            content=message_data.get("content", ""),
            tool_calls=message_data.get("tool_calls"),
        )
        return ChatCompletionResponse(
            id=f"chatcmpl-{uuid.uuid4().hex[:24]}",
            created=int(time.time()),
            model=request.model,
            choices=[
                ChatCompletionChoice(
                    index=0,
                    message=msg,
                    finish_reason=self._finish_reason(data.get("done_reason")),  # type: ignore[arg-type]
                )
            ],
            usage=self._usage_from_ollama(data),
        )

    async def stream_chat_completion(
        self,
        request: ChatCompletionRequest,
        upstream_model: str,
    ) -> AsyncIterator[ChatCompletionChunk]:
        """Stream chat completion chunks. Ollama emits NDJSON; we translate
        each line to one OpenAI ``chat.completion.chunk``."""
        body = self._build_chat_payload(request, upstream_model, stream=True)
        chunk_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
        created = int(time.time())
        role_emitted = False

        async with self._client.stream("POST", f"{self.base_url}/api/chat", json=body) as resp:
            resp.raise_for_status()
            async for line in resp.aiter_lines():
                if not line:
                    continue
                payload = json.loads(line)
                done = bool(payload.get("done", False))
                msg = payload.get("message") or {}

                delta_kwargs: dict[str, Any] = {}
                if not role_emitted and msg.get("role"):
                    delta_kwargs["role"] = msg["role"]
                    role_emitted = True
                if msg.get("content"):
                    delta_kwargs["content"] = msg["content"]

                choice = ChatCompletionChunkChoice(
                    index=0,
                    delta=ChatCompletionDelta(**delta_kwargs),
                    finish_reason=self._finish_reason(payload.get("done_reason"))  # type: ignore[arg-type]
                    if done
                    else None,
                )
                yield ChatCompletionChunk(
                    id=chunk_id,
                    created=created,
                    model=request.model,
                    choices=[choice],
                    usage=self._usage_from_ollama(payload) if done else None,
                )

    # -- legacy /v1/completions ---------------------------------------------

    async def completion(
        self,
        request: CompletionRequest,
        upstream_model: str,
    ) -> CompletionResponse:
        from relay_gateway.errors import InvalidRequestError
        from relay_gateway.schemas.openai import CompletionChoice

        prompt: str
        if isinstance(request.prompt, str):
            prompt = request.prompt
        elif (
            isinstance(request.prompt, list)
            and request.prompt
            and isinstance(request.prompt[0], str)
        ):
            prompt = "\n".join(p for p in request.prompt if isinstance(p, str))
        else:
            # token-id prompts: not supported by Ollama's /api/generate path
            raise InvalidRequestError(
                "token-id prompts are not supported by the ollama backend",
                code="unsupported_prompt_format",
                param="prompt",
            )

        body: dict[str, Any] = {"model": upstream_model, "prompt": prompt, "stream": False}
        opts = self._build_options(request)
        if opts:
            body["options"] = opts
        if request.stop is not None:
            opts.setdefault(
                "stop", [request.stop] if isinstance(request.stop, str) else request.stop
            )

        resp = await self._client.post(f"{self.base_url}/api/generate", json=body)
        resp.raise_for_status()
        data = resp.json()

        return CompletionResponse(
            model=request.model,
            choices=[
                CompletionChoice(
                    index=0,
                    text=data.get("response", ""),
                    finish_reason=self._finish_reason(data.get("done_reason")),  # type: ignore[arg-type]
                )
            ],
            usage=self._usage_from_ollama(data),
        )

    async def embeddings(
        self,
        request: EmbeddingsRequest,
        upstream_model: str,
    ) -> EmbeddingsResponse:
        body = {"model": upstream_model, "input": request.input}
        resp = await self._client.post(f"{self.base_url}/api/embed", json=body)
        resp.raise_for_status()
        data = resp.json()
        embeddings = data.get("embeddings", []) or []
        prompt = int(data.get("prompt_eval_count", 0) or 0)
        return EmbeddingsResponse(
            data=[EmbeddingObject(index=i, embedding=e) for i, e in enumerate(embeddings)],
            model=request.model,
            usage=Usage(prompt_tokens=prompt, total_tokens=prompt),
        )

    # -- meta ---------------------------------------------------------------

    async def list_models(self) -> list[str]:
        resp = await self._client.get(f"{self.base_url}/api/tags")
        resp.raise_for_status()
        data = resp.json()
        return [m.get("name", "") for m in data.get("models", []) if m.get("name")]

    async def health(self) -> bool:
        try:
            r = await self._client.get(f"{self.base_url}/api/tags", timeout=5.0)
            return r.status_code == 200
        except httpx.HTTPError:
            return False

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()
