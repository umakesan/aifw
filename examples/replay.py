"""Replay a synthetic structured AI response through LangChain's parser."""

from collections.abc import Callable
from pathlib import Path
from typing import Any

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from pydantic import BaseModel

from quest_framework.core.models import ModelRouter
from quest_framework.core.settings import Installation, load_installation

SETTINGS = Path(__file__).resolve().parent / "settings"


class RecordedChat(GenericFakeChatModel):
    def bind_tools(self, tools, **kwargs):
        return self.bind(tools=tools, **kwargs)


def recorded(
    schema: type[BaseModel], fields: dict[str, Any]
) -> Callable[[], RecordedChat]:
    def build() -> RecordedChat:
        message = AIMessage(
            content="",
            tool_calls=[
                {"name": schema.__name__, "args": fields, "id": "synthetic-fixture"}
            ],
        )
        return RecordedChat(messages=iter([message]))

    return build


def replay_installation(
    recordings: dict[str, tuple[type[BaseModel], dict[str, Any]]] | None = None,
) -> Installation:
    """Load the examples' installation with one recorded answer per purpose."""
    return load_installation(
        SETTINGS / "replay.toml",
        secrets={},
        replay={
            purpose: recorded(schema, fields)
            for purpose, (schema, fields) in (recordings or {}).items()
        },
    )


def replay_router(
    recordings: dict[str, tuple[type[BaseModel], dict[str, Any]]],
) -> ModelRouter:
    return replay_installation(recordings).models
