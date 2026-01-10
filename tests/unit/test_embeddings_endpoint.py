"""End-to-end test for ``POST /v1/embeddings`` against a mocked Ollama."""

from __future__ import annotations

import respx
from fastapi.testclient import TestClient
from httpx import Response

from relay_gateway.config import BackendConfig, ModelRoute, Settings
from relay_gateway.main import create_app


def _settings() -> Settings:
    return Settings(
        auth_enabled=False,
        backends={
            "ollama": BackendConfig(type="ollama", base_url="http://ollama:11434"),  # type: ignore[arg-type]
        },
        models={
            "nomic-embed": ModelRoute(backend="ollama", upstream_model="nomic-embed-text"),
        },
    )


@respx.mock
def test_embeddings_round_trip() -> None:
    respx.post("http://ollama:11434/api/embed").mock(
        return_value=Response(
            200,
            json={
                "model": "nomic-embed-text",
                "embeddings": [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
                "prompt_eval_count": 7,
            },
        )
    )
    with TestClient(create_app(settings=_settings())) as client:
        r = client.post(
            "/v1/embeddings",
            json={"model": "nomic-embed", "input": ["hello", "world"]},
        )
    assert r.status_code == 200
    body = r.json()
    assert body["object"] == "list"
    assert body["model"] == "nomic-embed"
    assert len(body["data"]) == 2
    assert body["data"][0] == {"index": 0, "object": "embedding", "embedding": [0.1, 0.2, 0.3]}
    assert body["data"][1]["index"] == 1
    assert body["usage"] == {"prompt_tokens": 7, "completion_tokens": 0, "total_tokens": 7}


def test_embeddings_unknown_model_returns_404() -> None:
    with TestClient(create_app(settings=_settings())) as client:
        r = client.post("/v1/embeddings", json={"model": "ghost", "input": "hi"})
    assert r.status_code == 404
