"""The local default embedding model and guarded outside embedding routes."""

from pathlib import Path

import httpx
from langchain_core.embeddings import Embeddings

from aifw.core.models import ModelRoute
from aifw.policy import (
    Denied,
    GuardedAsyncTransport,
    GuardedTransport,
    Policy,
    PolicyDenied,
)


class LocalE5Embeddings(Embeddings):
    model_name = "intfloat/multilingual-e5-base"

    def __init__(self, path: Path, revision: str):
        from sentence_transformers import SentenceTransformer

        if not path.is_dir() or not revision.strip():
            raise ValueError(
                "A staged E5 model directory and a known revision are required"
            )
        self.revision = revision
        self.encoder = SentenceTransformer(
            str(path), local_files_only=True, trust_remote_code=False
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self.encoder.encode(
            ["passage: " + text for text in texts], normalize_embeddings=True
        ).tolist()

    def embed_query(self, text: str) -> list[float]:
        return self.encoder.encode("query: " + text, normalize_embeddings=True).tolist()


class RemoteEmbeddings(Embeddings):
    """Embed through a configured outside route with one guarded client per call.

    `replay` stands in for the network behind the send gate in tests.
    """

    def __init__(
        self,
        config: ModelRoute,
        policy: Policy,
        *,
        data_class: str = "knowledge",
        replay: httpx.MockTransport | None = None,
    ):
        if config.provider not in {"cloudflare", "openai", "vercel"}:
            raise ValueError(f"Unknown embeddings provider: {config.provider}")
        if config.api_key is None or not config.api_key.get_secret_value():
            raise ValueError(f"A configured key is required for {config.provider}")
        if config.provider == "cloudflare" and not config.account_id:
            raise ValueError("Cloudflare requires an account ID")
        self.config = config
        self.policy = policy
        self.data_class = data_class
        self.replay = replay

    def _endpoint(self) -> str:
        service = self.config.service
        route = self.policy.routes.get(service)
        if route is None:
            raise PolicyDenied(Denied(service, "unknown_service"))
        self.policy.authorize(service, self.data_class, route.endpoint)
        return route.endpoint

    def _client(self) -> httpx.Client:
        return httpx.Client(
            transport=GuardedTransport(
                self.policy, self.config.service, self.data_class, self.replay
            ),
            timeout=self.config.timeout_seconds,
            trust_env=False,
            follow_redirects=False,
        )

    def _async_client(self) -> httpx.AsyncClient:
        return httpx.AsyncClient(
            transport=GuardedAsyncTransport(
                self.policy, self.config.service, self.data_class, self.replay
            ),
            timeout=self.config.timeout_seconds,
            trust_env=False,
            follow_redirects=False,
        )

    def _connector(
        self,
        endpoint: str,
        *,
        client: httpx.Client | None = None,
        async_client: httpx.AsyncClient | None = None,
    ) -> Embeddings:
        if self.config.provider == "cloudflare":
            from aifw.knowledge.cloudflare import GuardedCloudflareEmbeddings

            return GuardedCloudflareEmbeddings(
                client=client,
                async_client=async_client,
                account_id=self.config.account_id,
                api_token=self.config.api_key,
                model_name=self.config.model,
                api_base_url=endpoint.rstrip("/") + "/accounts",
                ai_gateway=None,
            )
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=self.config.model,
            api_key=self.config.api_key,
            base_url=endpoint,
            check_embedding_ctx_length=False,
            max_retries=0,
            http_client=client,
            http_async_client=async_client,
        )

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        endpoint = self._endpoint()
        with self._client() as client:
            return self._connector(endpoint, client=client).embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        endpoint = self._endpoint()
        with self._client() as client:
            return self._connector(endpoint, client=client).embed_query(text)

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        endpoint = self._endpoint()
        async with self._async_client() as client:
            connector = self._connector(endpoint, async_client=client)
            return await connector.aembed_documents(texts)

    async def aembed_query(self, text: str) -> list[float]:
        endpoint = self._endpoint()
        async with self._async_client() as client:
            connector = self._connector(endpoint, async_client=client)
            return await connector.aembed_query(text)
