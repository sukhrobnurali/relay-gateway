# Architecture

A short tour of how a request flows through `relay-gateway`, plus the
non-obvious bits.

## Request lifecycle

```
Client (OpenAI SDK)
   │
   │ HTTP, OpenAI shape
   ▼
┌─────────────────────────────────────────────┐
│         FastAPI app (Uvicorn worker)        │
│ ┌─────────┐  ┌──────────┐  ┌─────────────┐  │
│ │  Auth   │→ │RateLimit │→ │ Logging /   │  │
│ │(API key)│  │ (Redis)  │  │  Metrics    │  │
│ └─────────┘  └──────────┘  └─────────────┘  │
│       │                                     │
│       ▼                                     │
│ ┌────────────────────────────────────────┐  │
│ │  Router: model -> backend resolution   │  │
│ │  + fallback chain                      │  │
│ └────────────────────────────────────────┘  │
│       │                                     │
│       ▼                                     │
│ ┌──────────┐ ┌──────────┐ ┌──────────────┐  │
│ │ vLLM     │ │ Ollama   │ │ OpenAI       │  │
│ │ adapter  │ │ adapter  │ │ adapter      │  │
│ └──────────┘ └──────────┘ └──────────────┘  │
└───────┼──────────┼──────────────┼───────────┘
        ▼          ▼              ▼
   vLLM server  Ollama server   OpenAI API
```

Auth and rate limit live as ASGI middleware so they run for every endpoint
without per-route boilerplate. Metrics and logging are FastAPI middleware,
late in the chain, so they see final response status.

## Components

- **`config.py`** loads YAML + env vars into a Pydantic `Settings` model.
  YAML provides shape; env vars override.
- **`api/`** holds the OpenAI-compatible endpoints
  (`chat.py`, `completions.py`, `embeddings.py`, `models.py`, `health.py`).
- **`routing/router.py`** resolves the requested model to a `Backend`. Owns
  one shared `httpx.AsyncClient` so backends pool connections efficiently.
- **`backends/`** has one adapter per upstream type. Adapters speak whatever
  the upstream wants (Ollama NDJSON, vLLM OpenAI shape, OpenAI passthrough)
  and return our internal OpenAI-shaped Pydantic models.
- **`errors.py`** maps every internal error to a single OpenAI-shaped
  `{"error": {...}}` response so client SDKs handle them uniformly.

## Streaming

Streaming chat completions are the only path with non-trivial async lifetime.

1. Endpoint returns a `StreamingResponse` wrapping `_sse_chat_stream(...)`.
2. `_sse_chat_stream` consumes `Backend.stream_chat_completion(...)` -
   an `AsyncIterator[ChatCompletionChunk]`.
3. Ollama returns NDJSON; the adapter parses each line into an OpenAI
   `chat.completion.chunk`. The first chunk includes
   `delta.role = "assistant"`; subsequent chunks carry `delta.content` only;
   the terminal chunk carries `finish_reason` and `usage`.
4. Each chunk is serialized with `exclude_none=True` and prefixed with
   `data: ` per the SSE spec; the stream ends with `data: [DONE]\n\n`.
5. Between chunks we poll `request.is_disconnected()`. If the client gives
   up, we exit the generator: the upstream `httpx` `async with` cleans up
   and stops the upstream from generating further tokens.
6. Response headers include `X-Accel-Buffering: no` so reverse proxies
   (nginx in particular) flush each chunk immediately.

If the upstream raises during a stream, we emit a single OpenAI-shaped
error event in the body rather than tearing down the SSE channel mid-flight,
because most OpenAI SDKs handle that more gracefully than a connection drop.

## Error handling

Endpoints throw - they don't return error tuples. Three layers turn errors
into responses:

1. **`GatewayError` and subclasses** in `errors.py`. Each carries the HTTP
   status code, OpenAI error type, and error code it should produce. Endpoints
   raise these directly.
2. **Routing exceptions** (`ModelNotFoundError`, `BackendNotConfiguredError`)
   have dedicated handlers that produce the right OpenAI shape with stable
   error codes (`model_not_found`, `backend_not_configured`).
3. **`httpx` errors** (timeouts, connection failures, 5xx from upstream) are
   caught at the global level and reshaped to `502 upstream_error` /
   `504 timeout`.

Any unhandled exception falls through to FastAPI's default and becomes a
`500 server_error`; the structured-log middleware records it.

## Observability (planned for the next batch of commits)

- **structlog** emits one JSON line per request: `request_id`, `key_id`,
  `model`, `backend`, `latency_ms`, `tokens_in`, `tokens_out`, `status`.
- **prometheus-client** exposes `/metrics` with request count, latency
  histograms, error counters, and tokens-in/out per (model, backend, status).

## Threading and async

The gateway is single-process, async-everywhere. There is no thread pool for
work; CPU-bound steps (tokenization, hashing) are kept tiny per-request.
Heavy upstream work happens on the upstream itself; this process is mostly
moving bytes. That is the load profile we tune for.
