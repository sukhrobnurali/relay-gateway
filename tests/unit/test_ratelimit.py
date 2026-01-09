"""Unit tests for the Redis-backed sliding-window limiter.

Uses ``fakeredis.aioredis.FakeRedis`` to exercise the Lua script end-to-end
without a real Redis. fakeredis emulates the ZSET commands the script needs
(ZREMRANGEBYSCORE, ZCARD, ZRANGE, ZADD, PEXPIRE) plus EVAL/EVALSHA.
"""

from __future__ import annotations

import asyncio

import fakeredis.aioredis
import pytest

from relay_gateway.ratelimit.sliding_window import SlidingWindowLimiter, retry_after_seconds


@pytest.fixture
async def limiter() -> SlidingWindowLimiter:
    client = fakeredis.aioredis.FakeRedis()
    return SlidingWindowLimiter(client)


async def test_under_limit_allowed(limiter: SlidingWindowLimiter) -> None:
    for i in range(1, 4):
        allowed, current, retry_ms = await limiter.consume(
            "rl:test:rpm", limit=5, window_ms=10_000
        )
        assert allowed is True
        assert current == i
        assert retry_ms == 0


async def test_at_limit_denies_with_positive_retry_after(
    limiter: SlidingWindowLimiter,
) -> None:
    for _ in range(5):
        allowed, _, _ = await limiter.consume("rl:test:rpm", limit=5, window_ms=10_000)
        assert allowed is True

    allowed, current, retry_ms = await limiter.consume(
        "rl:test:rpm", limit=5, window_ms=10_000
    )
    assert allowed is False
    assert current == 5
    # off-by-one fix: retry_after must be at least 1 ms so callers don't
    # spin-retry the boundary.
    assert retry_ms >= 1


async def test_window_expiry_releases_budget(limiter: SlidingWindowLimiter) -> None:
    window_ms = 200
    for _ in range(3):
        allowed, _, _ = await limiter.consume(
            "rl:test:rpm", limit=3, window_ms=window_ms
        )
        assert allowed is True

    blocked, _, _ = await limiter.consume(
        "rl:test:rpm", limit=3, window_ms=window_ms
    )
    assert blocked is False

    # Wait past the window so the first entries get evicted on the next call.
    await asyncio.sleep((window_ms + 50) / 1000)

    allowed, current, _ = await limiter.consume(
        "rl:test:rpm", limit=3, window_ms=window_ms
    )
    assert allowed is True
    assert current == 1


async def test_buckets_are_isolated(limiter: SlidingWindowLimiter) -> None:
    for _ in range(2):
        ok, _, _ = await limiter.consume("rl:a:rpm", limit=2, window_ms=10_000)
        assert ok is True
    denied, _, _ = await limiter.consume("rl:a:rpm", limit=2, window_ms=10_000)
    assert denied is False
    # Different bucket still has full budget.
    ok, current, _ = await limiter.consume("rl:b:rpm", limit=2, window_ms=10_000)
    assert ok is True
    assert current == 1


async def test_cost_greater_than_one(limiter: SlidingWindowLimiter) -> None:
    allowed, current, _ = await limiter.consume(
        "rl:test:tpm", limit=10, window_ms=10_000, cost=4
    )
    assert allowed is True
    assert current == 4

    allowed, current, _ = await limiter.consume(
        "rl:test:tpm", limit=10, window_ms=10_000, cost=7
    )
    assert allowed is False
    # current didn't move because we rejected the request whole.
    assert current == 4


def test_retry_after_seconds_rounds_up() -> None:
    assert retry_after_seconds(1) == 1
    assert retry_after_seconds(999) == 1
    assert retry_after_seconds(1000) == 1
    assert retry_after_seconds(1001) == 2
    assert retry_after_seconds(0) == 1
    assert retry_after_seconds(-5) == 1
