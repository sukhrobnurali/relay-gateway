"""OpenAI cloud backend adapter.

OpenAI's API is the reference shape every other backend mimics, so almost
everything is a passthrough. The only meaningful divergence from
``VLLMBackend`` is the ``api_key`` header (always required) and that there's
no ``/health`` endpoint - we treat a successful ``/v1/models`` call as the
health signal.
"""

from __future__ import annotations

import httpx

from relay_gateway.backends.vllm import VLLMBackend


class OpenAIBackend(VLLMBackend):
    """Adapter for the public OpenAI cloud API (or any compatible drop-in)."""

    async def health(self) -> bool:
        try:
            r = await self._client.get(
                f"{self.base_url}/v1/models",
                headers=self._headers(),
                timeout=5.0,
            )
            return r.status_code == 200
        except httpx.HTTPError:
            return False
