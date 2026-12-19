"""Bind tools to the product's trusted case before an agent can use them."""

from collections.abc import Callable
from typing import Any

from langchain_core.tools import StructuredTool

from quest_framework.core.contracts import Scope
from quest_framework.documents import Draft
from quest_framework.knowledge import Knowledge

ScopedRead = Callable[[Scope, str], Draft[Any]]


def tools_for(
    scope: Scope,
    knowledge: Knowledge,
    inspect_asset: ScopedRead,
    extract_document: ScopedRead,
) -> list[StructuredTool]:
    def ask(question: str) -> dict[str, Any]:
        """Answer a question from the approved guide and this case's records."""
        return knowledge.ask(scope, question).model_dump(mode="json")

    def inspect(asset_id: str) -> dict[str, Any]:
        """Read a printed photo that belongs to the assigned case."""
        return inspect_asset(scope, asset_id).model_dump(mode="json")

    def extract(document_id: str) -> dict[str, Any]:
        """Read a document that belongs to the assigned case."""
        return extract_document(scope, document_id).model_dump(mode="json")

    return [
        StructuredTool.from_function(function) for function in (ask, inspect, extract)
    ]
