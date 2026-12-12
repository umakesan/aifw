"""The default local, revision-pinned multilingual embedding model."""

from pathlib import Path

from langchain_core.embeddings import Embeddings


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


def remote_embeddings(model, service, key, policy, *, data_class="knowledge"):
    """Bind Cloudflare or Vercel's OpenAI-compatible embedding route."""
    import httpx
    from langchain_openai import OpenAIEmbeddings

    from aifw.policy import GuardedAsyncTransport, GuardedTransport

    route = policy.routes[service]
    policy.authorize(service, data_class, route.endpoint)
    return OpenAIEmbeddings(
        model=model,
        api_key=key,
        base_url=route.endpoint,
        check_embedding_ctx_length=False,
        max_retries=0,
        http_client=httpx.Client(
            transport=GuardedTransport(policy, service, data_class),
            trust_env=False,
            follow_redirects=False,
            timeout=30,
        ),
        http_async_client=httpx.AsyncClient(
            transport=GuardedAsyncTransport(policy, service, data_class),
            trust_env=False,
            follow_redirects=False,
            timeout=30,
        ),
    )
