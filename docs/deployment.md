# Deployment

Two deployment shapes are supported out of the box: a single-VM compose stack
and a Kubernetes-friendly container image. Pick whichever matches the rest
of your infra.

## Single VM (docker compose)

The `docker/docker-compose.yml` file in this repo is the reference. It
co-launches the gateway, an Ollama instance, and a Redis for the rate
limiter:

```sh
docker compose -f docker/docker-compose.yml up -d
```

What you get:

* gateway on `:8080`
* ollama on `:11434` (also reachable from the gateway as `http://ollama:11434`)
* redis on `:6379`
* a default `config.yaml` mounted into the gateway container

Mount your own `config.yaml` over the bundled one to change models, keys,
or limits without rebuilding the image:

```yaml
services:
  relay-gateway:
    volumes:
      - ./my-config.yaml:/app/config.yaml:ro
```

## Kubernetes

Reference manifests live under [examples/k8s/](../examples/k8s/). Apply them
in order:

```sh
kubectl apply -f examples/k8s/configmap.yaml
kubectl apply -f examples/k8s/deployment.yaml
kubectl apply -f examples/k8s/service.yaml
kubectl apply -f examples/k8s/hpa.yaml
```

Notes on each:

* **`configmap.yaml`** — holds `config.yaml`. API key hashes go here too;
  put real secrets (cloud-provider keys for the `openai` backend) in a
  separate `Secret` and pull them in via env vars (`RELAY_BACKENDS__...`).
* **`deployment.yaml`** — `replicas: 2` is enough for HA. The pod has
  liveness/readiness probes pointed at `/healthz` and `/readyz`.
* **`service.yaml`** — `ClusterIP` exposing port 80 -> container 8080. Add
  an Ingress in front for external access.
* **`hpa.yaml`** — scales between 2 and 8 replicas at 70% CPU. Tune the
  thresholds for your workload; CPU is rarely the constraint when the
  request-side work is ~milliseconds.

## Sizing

The gateway itself is cheap. Per-replica characteristics:

* baseline RSS: ~120 MiB
* cold start: ~1.5 s (most of it Pydantic schema construction)
* CPU per request: a millisecond or two of validation + JSON shaping

The expensive thing in the system is whatever the gateway proxies to
(vLLM/Ollama/OpenAI). Size *those* for your workload; keep the gateway
small and run two of them so you can roll updates.

## TLS

Terminate TLS at your ingress (nginx, Traefik, ALB, ...). The gateway
speaks plain HTTP only. The `X-Accel-Buffering: no` header is set on
streaming responses so nginx doesn't buffer SSE chunks.

## Observability hookup

* Logs are JSON on stdout — point your log shipper at the container.
* `/metrics` is Prometheus exposition format; scrape with the standard
  `prometheus.io/scrape: "true"` annotations on the deployment.
* `X-Request-Id` is honoured if the client sends it, otherwise generated.
  Forward it from your ingress for end-to-end tracing.

## Upgrades

The gateway is stateless. Rolling deploys with default surge are fine:
no warm caches to drain, no in-flight stream state worth preserving past
the lifetime of an individual SSE connection.

A schema-breaking config change between minor versions will surface as a
Pydantic validation error at startup; the readiness probe stays red and
your orchestrator stops the rollout. Always run a quick `--dry-run`
parse with the new image before promoting.
