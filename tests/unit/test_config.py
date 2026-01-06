"""Tests for configuration loading."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml

from relay_gateway.config import APIKey, Settings, load_settings

# A throwaway argon2 hash so the validator accepts the key in tests; this is
# never used to verify a real password.
_FAKE_ARGON2 = "$argon2id$v=19$m=65536,t=3,p=4$test$test"


def test_defaults_load_with_no_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.delenv("RELAY_CONFIG_FILE", raising=False)
    s = load_settings()
    assert s.server.port == 8080
    assert s.auth_enabled is True
    assert s.backends == {}


def test_yaml_populates_nested_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    cfg = tmp_path / "config.yaml"
    cfg.write_text(
        yaml.safe_dump(
            {
                "server": {"port": 9000},
                "backends": {
                    "local-ollama": {
                        "type": "ollama",
                        "base_url": "http://ollama:11434",
                    }
                },
                "models": {
                    "qwen2.5": {
                        "backend": "local-ollama",
                        "upstream_model": "qwen2.5:7b",
                    }
                },
            }
        )
    )
    s = load_settings(cfg)
    assert s.server.port == 9000
    assert s.backends["local-ollama"].type == "ollama"
    assert s.models["qwen2.5"].upstream_model == "qwen2.5:7b"


def test_env_overrides_yaml(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = tmp_path / "config.yaml"
    cfg.write_text(yaml.safe_dump({"server": {"port": 9000}}))
    monkeypatch.setenv("RELAY_SERVER__PORT", "9999")
    s = load_settings(cfg)
    assert s.server.port == 9999


def test_api_key_rejects_non_argon2_hash() -> None:
    with pytest.raises(ValueError, match="argon2"):
        APIKey(name="x", hash="plain-text-key")  # type: ignore[arg-type]


def test_api_key_accepts_argon2_hash() -> None:
    k = APIKey(name="x", hash=_FAKE_ARGON2)  # type: ignore[arg-type]
    assert k.hash.get_secret_value().startswith("$argon2")


def test_resolve_route_returns_none_for_unknown() -> None:
    s = Settings()
    assert s.resolve_route("nope") is None
