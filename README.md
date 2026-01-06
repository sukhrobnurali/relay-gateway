# relay-gateway

> Self-hosted-first, OpenAI-compatible gateway for vLLM, Ollama, and cloud fallback.
> Auth, rate limiting, multi-backend routing, observability — one `docker compose up`.

**Status:** WIP (v0.1.0 in progress).

## Why

Self-hosting open-source LLMs (vLLM, Ollama, TGI) almost always ends up needing
the same wrapper: an OpenAI-compatible HTTP layer, API-key auth so internal
services can call it safely, per-key rate limits, request logging, metrics,
some routing logic, and a way to fall back to a cloud provider when local is
overloaded. Most teams build this in-house, badly, every time.

`relay-gateway` is a small, opinionated, auditable distillation of that wrapper.
It is deliberately not a 100-provider gateway — it focuses on vLLM and Ollama
first, with OpenAI as a fallback target.

See [docs/landscape.md](docs/landscape.md) for how it compares to existing
options (LiteLLM, Portkey, OpenRouter, Helicone, OneAPI/NewAPI).

## Quickstart

```sh
git clone https://github.com/sukhrobnurali/relay-gateway && cd relay-gateway
docker compose -f docker/docker-compose.yml up -d
curl localhost:8080/healthz
# {"status": "ok"}
```

(Full quickstart, including an Ollama model pull and a working OpenAI Python SDK
example, is coming as features land. See [docs/architecture.md](docs/architecture.md).)

## License

Apache-2.0. See [LICENSE](LICENSE).
