"""FastAPI dependencies that authenticate inbound requests by API key."""

from __future__ import annotations

from typing import Annotated

from fastapi import Header, Request

from relay_gateway.auth.api_key import extract_bearer_token, find_matching_key
from relay_gateway.config import APIKey, Settings
from relay_gateway.errors import AuthenticationError, PermissionDeniedError


def authenticate(
    request: Request,
    authorization: Annotated[str | None, Header()] = None,
) -> APIKey | None:
    """Resolve the caller's API key from the ``Authorization`` header.

    Returns:
        * ``None`` if auth is disabled in the config (requests pass through).
        * The matching ``APIKey`` on success.
    Raises:
        * ``AuthenticationError`` (HTTP 401) on missing or invalid token.
    """
    settings: Settings = request.app.state.settings
    if not settings.auth_enabled:
        return None

    token = extract_bearer_token(authorization)
    if token is None:
        raise AuthenticationError(
            "missing or malformed Authorization header",
            code="invalid_authorization_header",
        )

    matched = find_matching_key(token, settings.api_keys)
    if matched is None:
        raise AuthenticationError("invalid api key", code="invalid_api_key")

    # Stash for downstream middleware (rate limit, logging) to use.
    request.state.api_key = matched
    return matched


def assert_scope_allows(api_key: APIKey, model: str) -> None:
    """Raise ``PermissionDeniedError`` if the key cannot access ``model``.

    An empty ``scopes`` list means "no restriction". Otherwise the requested
    model must appear in the list verbatim.
    """
    if not api_key.scopes:
        return
    if model not in api_key.scopes:
        raise PermissionDeniedError(
            f"key `{api_key.name}` is not authorised for model `{model}`",
            code="model_access_denied",
            param="model",
        )
