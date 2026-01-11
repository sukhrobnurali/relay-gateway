#!/usr/bin/env bash
# Tiny wrapper around oha (https://github.com/hatoo/oha) for back-to-back
# benchmarks against the gateway and the upstream it proxies.
#
# Usage:
#   scripts/bench/run.sh chat   <gateway-url> <ollama-url> <model>
#   scripts/bench/run.sh embed  <gateway-url> <ollama-url> <model>
#
# Defaults to 60s, 50 concurrent connections, no rate limit. Override with
# DURATION=30s C=20 scripts/bench/run.sh chat ...

set -euo pipefail

if ! command -v oha >/dev/null 2>&1; then
  echo "oha not found. install with: brew install oha   (or cargo install oha)" >&2
  exit 1
fi

KIND="${1:?usage: $0 chat|embed <gateway-url> <ollama-url> <model>}"
GW="${2:?gateway url, e.g. http://localhost:8080}"
UPSTREAM="${3:?ollama url, e.g. http://localhost:11434}"
MODEL="${4:?model alias, e.g. qwen2.5}"

DURATION="${DURATION:-60s}"
C="${C:-50}"

tmpdir="$(mktemp -d)"
trap 'rm -rf "$tmpdir"' EXIT

case "$KIND" in
  chat)
    cat >"$tmpdir/body.json" <<EOF
{"model":"$MODEL","messages":[{"role":"user","content":"say hi in one short sentence"}],"max_tokens":32}
EOF
    GW_PATH="/v1/chat/completions"
    UP_PATH="/api/chat"
    cat >"$tmpdir/body-up.json" <<EOF
{"model":"$MODEL","messages":[{"role":"user","content":"say hi in one short sentence"}],"options":{"num_predict":32},"stream":false}
EOF
    ;;
  embed)
    cat >"$tmpdir/body.json" <<EOF
{"model":"$MODEL","input":"the quick brown fox jumps over the lazy dog"}
EOF
    GW_PATH="/v1/embeddings"
    UP_PATH="/api/embed"
    cat >"$tmpdir/body-up.json" <<EOF
{"model":"$MODEL","input":"the quick brown fox jumps over the lazy dog"}
EOF
    ;;
  *)
    echo "unknown kind: $KIND" >&2; exit 2 ;;
esac

run_oha () {
  local label="$1" url="$2" body="$3"
  echo
  echo "=== $label ($url) ==="
  oha \
    -z "$DURATION" -c "$C" \
    -m POST -H "content-type: application/json" \
    -d "@$body" \
    "$url"
}

run_oha "gateway"  "$GW$GW_PATH"        "$tmpdir/body.json"
run_oha "upstream" "$UPSTREAM$UP_PATH"  "$tmpdir/body-up.json"
