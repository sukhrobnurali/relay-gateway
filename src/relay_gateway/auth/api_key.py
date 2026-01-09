"""API-key handling: argon2 hashing, verification, and lookup.

Keys are stored as argon2 hashes in the config. To verify an inbound bearer
token we walk the configured key list and call ``argon2.PasswordHasher.verify``
on each hash. That is O(n) and each verify is intentionally slow (~50 ms),
which is fine for tens of keys; for hundreds, switch to a key-id prefix scheme
so we can index by keyid before doing the expensive verify.
"""

from __future__ import annotations

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError, VerifyMismatchError

from relay_gateway.config import APIKey

_ph = PasswordHasher()


def hash_key(plaintext: str) -> str:
    """Hash ``plaintext`` with argon2id; returns the encoded hash string."""
    return _ph.hash(plaintext)


def verify_key(plaintext: str, encoded_hash: str) -> bool:
    """Constant-time-ish verify of ``plaintext`` against an argon2 encoded hash."""
    try:
        return _ph.verify(encoded_hash, plaintext)
    except (VerifyMismatchError, VerificationError, InvalidHashError):
        return False


def find_matching_key(plaintext: str, keys: list[APIKey]) -> APIKey | None:
    """Return the configured ``APIKey`` whose hash matches ``plaintext``, else ``None``."""
    for k in keys:
        if verify_key(plaintext, k.hash.get_secret_value()):
            return k
    return None


def extract_bearer_token(authorization_header: str | None) -> str | None:
    """Pull the token out of ``Authorization: Bearer <token>``.

    Returns ``None`` if the header is missing or malformed. Tolerates extra
    whitespace and case-insensitive ``Bearer``.
    """
    if not authorization_header:
        return None
    parts = authorization_header.strip().split(maxsplit=1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return None
    token = parts[1].strip()
    return token or None
