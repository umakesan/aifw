"""Bind tools to the product's trusted case before an agent can use them."""

from collections.abc import Callable

from langchain_core.tools import StructuredTool

from aifw.core.contracts import Scope
from aifw.knowledge import Knowledge


def tools_for(
    scope: Scope,
    knowledge: Knowledge,
    inspect_asset: Callable[[Scope, str], object],
    extract_document: Callable[[Scope, str], object],
) -> list[StructuredTool]:
    def ask(question: str) -> dict:
        """Answer a question from the approved guide and this case's records."""
        return knowledge.ask(scope, question).model_dump(mode="json")

    def inspect(asset_id: str) -> object:
        """Read a printed photo that belongs to the assigned case."""
        return inspect_asset(scope, asset_id)

    def extract(document_id: str) -> object:
        """Read a document that belongs to the assigned case."""
        return extract_document(scope, document_id)

    return [
        StructuredTool.from_function(function) for function in (ask, inspect, extract)
    ]
