# Changelog

## v0.1.0 - 2026-01-12

First public release.

### What works
- OpenAI-compatible API surface: `/v1/chat/completions` (incl. streaming),
  `/v1/completions`, `/v1/embeddings`, `/v1/models`.
- Adapters for Ollama (native API), vLLM (OpenAI-compatible passthrough),
  and OpenAI cloud (passthrough with bearer auth).
- Per-model routing with declarative fallback chains.
- API-key auth with argon2 hashes and per-key model scopes.
- Per-key sliding-window rate limiting (RPM + estimated TPM) backed by
  Redis with a single-Lua-script atomic update.
- Token counting via tiktoken, with a transformers `AutoTokenizer` fallback
  behind the `[hf]` extra and a coarse char/4 default.
- Structured access logs (structlog JSON) and Prometheus `/metrics` exposition.
- Health endpoints (`/healthz`, `/readyz`) and request-id propagation.
- Docker compose stack and Kubernetes example manifests.

### Known gaps
- Streaming requests don't fail over - we can't roll back already-emitted chunks.
- TPM accounting estimates input cost only; output tokens are recorded for
  metrics but not charged to the bucket.
- `vLLM` and `OpenAI` adapters share an inheritance link; if either's API
  drifts they'll need to split.
