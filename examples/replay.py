"""Replay a synthetic structured AI response through LangChain's parser."""

from collections.abc import Callable
from typing import Any

from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage
from pydantic import BaseModel

from aifw.core.models import ModelRouter, Selection
from aifw.policy import Policy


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


def replay_router(
    recordings: dict[str, tuple[type[BaseModel], dict[str, Any]]],
) -> ModelRouter:
    return ModelRouter(
        Policy({}, {}),
        {},
        {name: Selection(name) for name in recordings},
        replay={
            name: recorded(schema, fields)
            for name, (schema, fields) in recordings.items()
        },
    )
