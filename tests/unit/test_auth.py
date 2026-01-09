"""Unit tests for the API-key auth primitives."""

from __future__ import annotations

import pytest
from pydantic import SecretStr

from relay_gateway.auth.api_key import (
    extract_bearer_token,
    find_matching_key,
    hash_key,
    verify_key,
)
from relay_gateway.auth.dependencies import assert_scope_allows
from relay_gateway.config import APIKey
from relay_gateway.errors import PermissionDeniedError


class TestExtractBearerToken:
    def test_none_returns_none(self) -> None:
        assert extract_bearer_token(None) is None

    def test_empty_returns_none(self) -> None:
        assert extract_bearer_token("") is None

    def test_missing_bearer_prefix_returns_none(self) -> None:
        assert extract_bearer_token("xyz") is None
        assert extract_bearer_token("Token xyz") is None

    def test_bearer_with_empty_token_returns_none(self) -> None:
        assert extract_bearer_token("Bearer ") is None
        assert extract_bearer_token("Bearer    ") is None

    def test_happy_path(self) -> None:
        assert extract_bearer_token("Bearer secret-123") == "secret-123"

    def test_case_insensitive_scheme(self) -> None:
        assert extract_bearer_token("bearer secret") == "secret"
        assert extract_bearer_token("BEARER secret") == "secret"
        assert extract_bearer_token("BeArEr secret") == "secret"

    def test_tolerates_extra_whitespace(self) -> None:
        assert extract_bearer_token("  Bearer    secret  ") == "secret"


class TestVerifyKey:
    def test_round_trip(self) -> None:
        h = hash_key("hunter2")
        assert verify_key("hunter2", h) is True

    def test_wrong_password(self) -> None:
        h = hash_key("hunter2")
        assert verify_key("hunter3", h) is False

    def test_garbage_hash(self) -> None:
        assert verify_key("hunter2", "not-an-argon2-hash") is False


def _key(name: str, plaintext: str, scopes: list[str] | None = None) -> APIKey:
    return APIKey(
        name=name,
        hash=SecretStr(hash_key(plaintext)),
        scopes=scopes or [],
    )


class TestFindMatchingKey:
    def test_returns_match(self) -> None:
        keys = [_key("alice", "alice-secret"), _key("bob", "bob-secret")]
        matched = find_matching_key("bob-secret", keys)
        assert matched is not None
        assert matched.name == "bob"

    def test_returns_none_when_no_match(self) -> None:
        keys = [_key("alice", "alice-secret")]
        assert find_matching_key("nope", keys) is None

    def test_empty_list(self) -> None:
        assert find_matching_key("anything", []) is None


class TestAssertScopeAllows:
    def test_empty_scopes_passes(self) -> None:
        k = _key("free", "x", scopes=[])
        # no exception
        assert_scope_allows(k, "any-model")

    def test_model_in_scopes_passes(self) -> None:
        k = _key("scoped", "x", scopes=["qwen2.5", "llama3"])
        assert_scope_allows(k, "qwen2.5")

    def test_model_not_in_scopes_raises(self) -> None:
        k = _key("scoped", "x", scopes=["qwen2.5"])
        with pytest.raises(PermissionDeniedError) as excinfo:
            assert_scope_allows(k, "gpt-4")
        assert excinfo.value.code == "model_access_denied"
        assert excinfo.value.param == "model"
