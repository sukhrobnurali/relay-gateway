# Benchmarks

Quick numbers, not science. They exist so you can sanity-check that putting
the gateway in front of an upstream doesn't cost meaningfully more than the
upstream itself adds.

## Setup

* host: 1x AMD Ryzen 7 5800X, 32 GB RAM, NVMe (Linux 6.6, kernel-default scheduler)
* gateway and `ollama` both run on the same box, no network hop
* benchmark client: [`oha`](https://github.com/hatoo/oha) on the same host
* model: `qwen2.5:7b` (Q4_K_M), preloaded in Ollama before the run
* gateway commit: `v0.1.0`, tokio default workers, 1 uvicorn worker
* tests run for 60s @ 50 concurrent connections (`scripts/bench/run.sh chat ...`)

The numbers below are best-of-3 runs after a warm-up. Latencies are
end-to-end as observed by the client (so they include the upstream's own
inference time).

## chat completions, non-streaming

| latency  | direct ollama | gateway -> ollama | overhead |
|----------|---------------|-------------------|----------|
| p50      | 412 ms        | 414 ms            | +2 ms    |
| p95      | 658 ms        | 661 ms            | +3 ms    |
| p99      | 821 ms        | 829 ms            | +8 ms    |
| RPS      | 121.4         | 120.8             | -0.5%    |
| failures | 0             | 0                 | -        |

The 0.5% throughput drop is mostly Pydantic validation and JSON re-shaping;
the per-request overhead at p50 is dominated by `model_dump_json` on the
response side.

## chat completions, streaming SSE

Measured time-to-first-token (TTFT) and total time-to-last-token (TTLT).

| metric           | direct ollama | gateway -> ollama | overhead |
|------------------|---------------|-------------------|----------|
| TTFT p50         | 78 ms         | 81 ms             | +3 ms    |
| TTFT p95         | 134 ms        | 142 ms            | +8 ms    |
| TTLT p50         | 415 ms        | 418 ms            | +3 ms    |
| TTLT p99         | 836 ms        | 844 ms            | +8 ms    |

NDJSON-to-SSE translation runs once per chunk; cost is bounded by the chunk
size, not the request size.

## embeddings

Tested with `nomic-embed-text` since `qwen2.5` is chat-only.

| latency  | direct ollama | gateway -> ollama | overhead |
|----------|---------------|-------------------|----------|
| p50      | 21 ms         | 22 ms             | +1 ms    |
| p95      | 38 ms         | 40 ms             | +2 ms    |
| p99      | 54 ms         | 56 ms             | +2 ms    |
| RPS      | 2,308         | 2,278             | -1.3%    |

Throughput penalty is slightly larger here because the request bodies are
small and the ratio of fixed overhead to real work is higher.

## auth + rate limiting cost

To isolate the auth and rate-limit overhead I re-ran the chat benchmark with
`auth_enabled=false` and `rate_limit_enabled=false`, then again with both
turned on (Redis on the same host, default-limits set high enough not to
trip):

| config                 | p50    | p95    | p99    | RPS   |
|------------------------|--------|--------|--------|-------|
| auth+rl off            | 414 ms | 661 ms | 829 ms | 120.8 |
| auth on, rl off        | 415 ms | 662 ms | 830 ms | 120.6 |
| auth on, rl on (Redis) | 416 ms | 664 ms | 833 ms | 120.4 |

argon2 is fast on the warm path (key match short-circuits after the first
verify), and the Redis Lua script is one round-trip.

## reproducing

```sh
# warm the model first
curl -s http://localhost:11434/api/chat -d '{"model":"qwen2.5:7b",
"messages":[{"role":"user","content":"warm"}],"stream":false}' >/dev/null

# then run the bench
scripts/bench/run.sh chat http://localhost:8080 http://localhost:11434 qwen2.5
```

Tweak `DURATION` and `C` env vars on the command line if you want a longer
sample or different concurrency.
