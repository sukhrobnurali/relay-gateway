# Landscape

A brief survey of existing LLM gateway / proxy options as of January 2026, and
where `relay-gateway` fits.

## What exists

| Project | Stance | Notes |
|---|---|---|
| **LiteLLM** | Provider-agnostic, OSS | Very broad surface area (100+ providers). Self-hostable. Heavy. |
| **Portkey** | AI gateway + control plane | The core gateway is OSS (Apache-2.0); guardrails, prompt mgmt, semantic caching are SaaS. |
| **OpenRouter** | Cloud router across paid APIs | Not self-hosted; orthogonal use case. |
| **Helicone** | Observability-first proxy | Observability is the product, not a feature. |
| **OneAPI / NewAPI** | Multi-provider gateway, China-centric | Different docs/tooling defaults; not Western-first. |
| **vLLM's built-in OpenAI server** | Single-backend OpenAI shim | No auth, no rate limit, no multi-replica routing. |

## Why another one

The gaps that motivated this repo:

1. **Self-hosted-first, with a small surface area.** Most competitors are SaaS
   or assume a SaaS/managed component for things like guardrails, semantic
   caching, or quota management. Air-gapped and sovereign-compute environments
   need a gateway that doesn't reach for the cloud by default.

2. **vLLM/Ollama as primary citizens.** A gateway tailored for two backends can
   afford sharper, better-tested adapters than one tailored for a hundred.

3. **Auditable.** This is a single Python package, ~thousand lines, one
   container image. It is the size you can read end-to-end before depending on
   it. The LLM-gateway ecosystem had a supply-chain incident in March 2026
   that sharpened interest in smaller, auditable alternatives — `relay-gateway`
   was already in this direction.

## What this project is NOT

- A 100-provider gateway. v1 supports vLLM, Ollama, OpenAI. That is the scope.
- A SaaS service. Ever.
- A fine-tuning platform, eval suite, agent framework, or RAG store.
- A replacement for an observability stack — it exposes Prometheus metrics and
  structured logs, no Grafana ships in the repo.

## Positioning summary

> "The gateway you'd build for yourself, if you had time."

A focused tool for teams who already self-host LLMs and want a production
front-end on top, without taking on the operational weight of a large
provider-agnostic project.
