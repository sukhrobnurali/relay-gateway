"""Configuration: YAML for shape, env vars for overrides and secrets.

Precedence (highest first):
    env vars  >  YAML file  >  defaults

Env vars use the prefix ``RELAY_`` and ``__`` as the nested-delimiter, e.g.
``RELAY_SERVER__PORT=9000`` overrides ``server.port``.

The YAML file location is ``./config.yaml`` by default; override with the
``RELAY_CONFIG_FILE`` env var or by passing ``config_file=`` to ``load_settings``.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field, HttpUrl, SecretStr, field_validator
from pydantic_settings import (
    BaseSettings,
    PydanticBaseSettingsSource,
    SettingsConfigDict,
)

LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]


class ServerConfig(BaseModel):
    host: str = "0.0.0.0"
    port: int = Field(default=8080, ge=1, le=65535)
    log_level: LogLevel = "INFO"
    request_id_header: str = "X-Request-Id"


class BackendConfig(BaseModel):
    type: Literal["vllm", "ollama", "openai"]
    base_url: HttpUrl
    api_key: SecretStr | None = None
    timeout: float = Field(default=300.0, ge=1.0)


class ModelRoute(BaseModel):
    backend: str
    upstream_model: str | None = None
    fallbacks: list[str] = Field(default_factory=list)


class RateLimit(BaseModel):
    rpm: int | None = Field(default=None, ge=1)
    tpm: int | None = Field(default=None, ge=1)


class APIKey(BaseModel):
    name: str
    hash: SecretStr
    scopes: list[str] = Field(default_factory=list)
    limits: RateLimit | None = None

    @field_validator("hash")
    @classmethod
    def _hash_looks_like_argon2(cls, v: SecretStr) -> SecretStr:
        if not v.get_secret_value().startswith("$argon2"):
            raise ValueError("api key hash must be argon2-encoded ($argon2id$...)")
        return v


class Settings(BaseSettings):
    """Top-level gateway configuration."""

    model_config = SettingsConfigDict(
        env_prefix="RELAY_",
        env_nested_delimiter="__",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    server: ServerConfig = Field(default_factory=ServerConfig)
    redis_url: str | None = None

    backends: dict[str, BackendConfig] = Field(default_factory=dict)
    models: dict[str, ModelRoute] = Field(default_factory=dict)
    api_keys: list[APIKey] = Field(default_factory=list)
    default_limits: RateLimit | None = None

    auth_enabled: bool = True
    rate_limit_enabled: bool = True

    @classmethod
    def settings_customise_sources(
        cls,
        settings_cls: type[BaseSettings],  # noqa: ARG003
        init_settings: PydanticBaseSettingsSource,
        env_settings: PydanticBaseSettingsSource,
        dotenv_settings: PydanticBaseSettingsSource,
        file_secret_settings: PydanticBaseSettingsSource,
    ) -> tuple[PydanticBaseSettingsSource, ...]:
        # env > dotenv > YAML (passed as init_settings) > file_secret > defaults
        return (env_settings, dotenv_settings, init_settings, file_secret_settings)

    def resolve_route(self, model: str) -> ModelRoute | None:
        return self.models.get(model)


def _read_yaml(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if data is None:
        return {}
    if not isinstance(data, dict):
        raise ValueError(f"config file {path} must contain a YAML mapping at the top level")
    return data


def load_settings(config_file: Path | str | None = None) -> Settings:
    """Build Settings from YAML + env vars.

    YAML values are passed as constructor kwargs and act as defaults; env vars
    override them via ``settings_customise_sources``.
    """
    if config_file is None:
        config_file = os.environ.get("RELAY_CONFIG_FILE", "config.yaml")
    yaml_data = _read_yaml(Path(config_file))
    return Settings(**yaml_data)
