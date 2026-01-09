"""Redis client lifecycle for the rate limiter.

Centralising the connection here keeps the limiter free of construction
concerns and makes it easy to swap the backing store (or fake it in tests).
"""

from __future__ import annotations

import redis.asyncio as redis


def make_redis_client(url: str, *, max_connections: int = 32) -> redis.Redis:
    """Build an async Redis client suitable for the rate-limit hot path."""
    pool = redis.ConnectionPool.from_url(
        url,
        max_connections=max_connections,
        decode_responses=False,
    )
    return redis.Redis.from_pool(pool)
