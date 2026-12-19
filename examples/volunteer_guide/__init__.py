"""Made-up English and Tamil volunteer guide passages."""

from langchain_core.embeddings import Embeddings

from quest_framework.core.contracts import PageQuote
from quest_framework.documents import SourceRef
from quest_framework.knowledge import ProposedAnswer, SupportVerdict
from examples.replay import replay_router

ENGLISH = "To add a case update, open the case and choose Add update."
TAMIL = "வழக்கைப் புதுப்பிக்க, வழக்கைத் திறந்து புதுப்பிப்பைச் சேர்க்கவும்."
OTHER_CASE = "This made-up private case update is visible to its assigned volunteer."


class FixtureGuideReader:
    def read(self, source: SourceRef) -> tuple[PageQuote, ...]:
        return (
            PageQuote(
                document_id=source.reference, page=1, quote=source.payload.decode()
            ),
        )


class FixtureGuideEmbeddings(Embeddings):
    """Stable meanings for the local Postgres fixture."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        if "புதுப்பி" in text:
            return [0.0, 1.0, 0.0]
        if "case update" in text.lower():
            return [1.0, 0.0, 0.0]
        return [0.0, 0.0, 1.0]


def guide_model(
    text: str | None,
    passage_id: str = "volunteer-guide-en:1",
    *,
    supported: bool = True,
):
    """Replay the answer model and the separate support check."""
    fixture = {"answers_question": text is not None, "claims": []}
    if text is not None:
        fixture["claims"] = [
            {"sentence": text, "passage_id": passage_id, "quote": text}
        ]
    return replay_router(
        {
            "knowledge.answer": (ProposedAnswer, fixture),
            "knowledge.support": (SupportVerdict, {"supported": supported}),
        }
    )
