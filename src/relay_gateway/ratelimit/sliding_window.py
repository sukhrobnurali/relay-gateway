"""Sliding-window-log rate limiter backed by Redis.

The Lua script stores one ZSET per bucket. Each entry's score is the timestamp
of the request. On every call we:

    1. evict entries older than ``now - window``
    2. count remaining entries
    3. if ``current + cost <= limit`` add ``cost`` entries and return
       ``(allowed=1, current+cost, 0)``
    4. otherwise return ``(allowed=0, current, retry_after_ms)``

The whole thing runs server-side as one atomic Redis call - no double-counting
under concurrent requests.
"""

from __future__ import annotations

import math
import time

import redis.asyncio as redis

_LUA_SCRIPT = """
local key = KEYS[1]
local now = tonumber(ARGV[1])
local window = tonumber(ARGV[2])
local limit = tonumber(ARGV[3])
local cost = tonumber(ARGV[4])

redis.call('ZREMRANGEBYSCORE', key, 0, now - window)

local current = tonumber(redis.call('ZCARD', key))
if current + cost > limit then
    local earliest = redis.call('ZRANGE', key, 0, 0, 'WITHSCORES')
    -- floor at 1ms: a client retrying exactly when earliest expires races
    -- the next ZREMRANGEBYSCORE and gets denied a second time.
    local retry_after = 1
    if #earliest >= 2 then
        retry_after = (tonumber(earliest[2]) + window) - now + 1
        if retry_after < 1 then retry_after = 1 end
    end
    return {0, current, retry_after}
end

for i = 1, cost do
    local member = tostring(now) .. ':' .. tostring(i) .. ':' .. tostring(math.random())
    redis.call('ZADD', key, now, member)
end
redis.call('PEXPIRE', key, window)
return {1, current + cost, 0}
"""


class SlidingWindowLimiter:
    """Lua-backed sliding window over a Redis ZSET bucket."""

    def __init__(self, client: redis.Redis) -> None:
        self._client = client
        self._sha: str | None = None

    async def _ensure_script(self) -> str:
        if self._sha is None:
            result = await self._client.script_load(_LUA_SCRIPT)
            # redis-py returns bytes when decode_responses=False, str otherwise.
            self._sha = result.decode() if isinstance(result, bytes) else str(result)
        return self._sha

    async def consume(
        self,
        bucket_key: str,
        *,
        limit: int,
        window_ms: int,
        cost: int = 1,
    ) -> tuple[bool, int, int]:
        """Try to consume ``cost`` units from ``bucket_key``.

        Returns ``(allowed, current_count, retry_after_ms)``.
        ``retry_after_ms`` is meaningful only when ``allowed`` is ``False``;
        callers should round up to whole seconds for ``Retry-After``.
        """
        sha = await self._ensure_script()
        now_ms = int(time.time() * 1000)
        result = await self._client.evalsha(  # type: ignore[misc]
            sha,
            1,
            bucket_key,
            str(now_ms),
            str(window_ms),
            str(limit),
            str(cost),
        )
        # redis-py returns ints/bytes; coerce defensively
        allowed = int(result[0]) == 1
        current = int(result[1])
        retry_ms = int(result[2])
        return allowed, current, retry_ms


def retry_after_seconds(retry_after_ms: int) -> int:
    """Round-up milliseconds to whole seconds for the ``Retry-After`` header."""
    if retry_after_ms <= 0:
        return 1
    return math.ceil(retry_after_ms / 1000.0)
