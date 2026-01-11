"""Auth-related helpers used outside the AuthMiddleware path."""

from __future__ import annotations

from relay_gateway.config import APIKey
from relay_gateway.errors import PermissionDeniedError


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
