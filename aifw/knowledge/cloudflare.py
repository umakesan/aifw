"""Cloudflare Workers AI embeddings that send through a guarded HTTP client."""

from typing import Any

import httpx
from langchain_cloudflare.embeddings import CloudflareWorkersAIEmbeddings
from pydantic import PrivateAttr


class GuardedCloudflareEmbeddings(CloudflareWorkersAIEmbeddings):
    """Replace the connector's own `requests` and `httpx` sends with given clients."""

    _client: httpx.Client | None = PrivateAttr(default=None)
    _async_client: httpx.AsyncClient | None = PrivateAttr(default=None)

    def __init__(
        self,
        *,
        client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
        **settings: Any,
    ):
        super().__init__(**settings)
        self._client = client
        self._async_client = async_client

    def _batches(self, texts: list[str]) -> list[list[str]]:
        if self.strip_new_lines:
            texts = [text.replace("\n", " ") for text in texts]
        size = self.batch_size
        return [texts[start : start + size] for start in range(0, len(texts), size)]

    def _vectors(self, response: httpx.Response, batch: list[str]) -> list[list[float]]:
        response.raise_for_status()
        vectors = self._extract_embeddings(response.json()["result"])
        if len(vectors) != len(batch):
            raise ValueError("An embedding batch does not cover its passages")
        return vectors

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if self._client is None:
            raise RuntimeError("A guarded client is required for a sync send")
        return [
            vector
            for batch in self._batches(texts)
            for vector in self._vectors(
                self._client.post(
                    self._inference_url,
                    headers=self.headers,
                    json=self._embed_payload(batch),
                ),
                batch,
            )
        ]

    def embed_query(self, text: str) -> list[float]:
        return self.embed_documents([text])[0]

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        if self._async_client is None:
            raise RuntimeError("A guarded client is required for an async send")
        vectors: list[list[float]] = []
        for batch in self._batches(texts):
            response = await self._async_client.post(
                self._inference_url,
                headers=self.headers,
                json=self._embed_payload(batch),
            )
            vectors += self._vectors(response, batch)
        return vectors

    async def aembed_query(self, text: str) -> list[float]:
        return (await self.aembed_documents([text]))[0]
