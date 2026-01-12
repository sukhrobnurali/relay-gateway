# Configuration reference

Source of truth: the Pydantic models in `src/relay_gateway/config.py`. This
document follows them.

## Precedence

```
env vars  >  .env file  >  config.yaml  >  defaults
```

* YAML supplies shape (backends, models, keys).
* Env vars override individual leaves; useful for secrets and per-env tweaks.
* Env-var name format: `RELAY_<NESTED>__<KEY>`, e.g. `RELAY_SERVER__PORT=9000`
  overrides `server.port`.

## File location

Default: `./config.yaml`. Override with the `RELAY_CONFIG_FILE` env var or
the `config_file=` argument to `load_settings`.

## Top-level keys

| key                  | type             | default | notes |
|----------------------|------------------|---------|-------|
| `server`             | object           | (see below) | HTTP server settings. |
| `redis_url`          | string \| null   | `null`  | If unset, rate limiting is wired but inert. |
| `backends`           | map<string, BackendConfig> | `{}` | Adapter instances. |
| `models`             | map<string, ModelRoute>    | `{}` | Friendly name -> route. |
| `api_keys`           | list<APIKey>     | `[]`    | Caller credentials. |
| `default_limits`     | RateLimit \| null | `null` | Applied when a key has no `limits`. |
| `auth_enabled`       | bool             | `true`  | Disables `AuthMiddleware` when `false`. |
| `rate_limit_enabled` | bool             | `true`  | Disables `RateLimitMiddleware` when `false`. |

## `server`

| key                   | type                                | default        |
|-----------------------|-------------------------------------|----------------|
| `host`                | string                              | `"0.0.0.0"`    |
| `port`                | int (1–65535)                       | `8080`         |
| `log_level`           | `DEBUG` \| `INFO` \| `WARNING` \| `ERROR` | `"INFO"` |
| `request_id_header`   | string                              | `"X-Request-Id"` |

## `backends`

Each entry is keyed by an arbitrary name you pick (used in `models[].backend`).

| key         | type     | default | notes |
|-------------|----------|---------|-------|
| `type`      | `vllm` \| `ollama` \| `openai` | required | Selects the adapter. |
| `base_url`  | URL      | required | Trailing slash is fine; we normalise. |
| `api_key`   | string \| null | `null` | Sent as `Authorization: Bearer ...`. Required for `openai`. |
| `timeout`   | float (≥1.0)   | `300.0` | Per-request httpx timeout, in seconds. |

## `models`

Each entry is keyed by the **friendly name** clients pass in their requests.

| key             | type           | default | notes |
|-----------------|----------------|---------|-------|
| `backend`       | string         | required | Must match a key in `backends`. |
| `upstream_model`| string \| null | `null`  | If set, the upstream sees this name; otherwise the friendly name passes through. |
| `fallbacks`     | list<string>   | `[]`    | Friendly names to try on upstream failure. |

Fallback semantics: tried in order on `httpx.HTTPError` or any 5xx response.
4xx errors **do not** trigger failover (the request itself was bad). Only
non-streaming requests use fallbacks; streaming sticks to the primary.

## `api_keys`

| key      | type        | default | notes |
|----------|-------------|---------|-------|
| `name`   | string      | required | Used in logs, metrics, and rate-limit bucket keys. |
| `hash`   | string (argon2 encoded) | required | Must start with `$argon2`. Generate with `uv run python -c "from argon2 import PasswordHasher as P; print(P().hash('your-key'))"`. |
| `scopes` | list<string>| `[]`    | If non-empty, only these model aliases are allowed. |
| `limits` | RateLimit \| null | `null` | Per-key override of `default_limits`. |

## `RateLimit`

| key   | type       | default | notes |
|-------|------------|---------|-------|
| `rpm` | int (≥1)   | `null`  | Requests per minute. `null` = unlimited. |
| `tpm` | int (≥1)   | `null`  | Estimated input tokens per minute. `null` = unlimited. |

## Environment variables

| var                                | overrides              |
|------------------------------------|------------------------|
| `RELAY_CONFIG_FILE`                | path to config YAML    |
| `RELAY_SERVER__HOST`               | `server.host`          |
| `RELAY_SERVER__PORT`               | `server.port`          |
| `RELAY_SERVER__LOG_LEVEL`          | `server.log_level`     |
| `RELAY_REDIS_URL`                  | `redis_url`            |
| `RELAY_AUTH_ENABLED`               | `auth_enabled`         |
| `RELAY_RATE_LIMIT_ENABLED`         | `rate_limit_enabled`   |

Lists and maps (`backends`, `models`, `api_keys`) are best supplied via the
YAML file, not env vars.

## Worked example

```yaml
server:
  port: 8080
  log_level: INFO

redis_url: redis://redis:6379/0

backends:
  ollama-local:
    type: ollama
    base_url: http://ollama:11434
  openai-cloud:
    type: openai
    base_url: https://api.openai.com
    api_key: ${OPENAI_API_KEY}

models:
  qwen2.5:
    backend: ollama-local
    upstream_model: qwen2.5:7b
    fallbacks: [gpt-4o-mini]
  gpt-4o-mini:
    backend: openai-cloud
    upstream_model: gpt-4o-mini

api_keys:
  - name: backend-svc
    hash: $argon2id$v=19$m=65536,t=3,p=4$...
    scopes: [qwen2.5]
    limits:
      rpm: 120
      tpm: 60000

default_limits:
  rpm: 30
  tpm: 10000
```
