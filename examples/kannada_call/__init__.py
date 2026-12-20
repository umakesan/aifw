"""Made-up Kannada call fixtures for the two voice modes."""

from pydantic import BaseModel

from quest_framework.documents import DocumentType
from quest_framework.documents.extraction import Candidates
from quest_framework.voice import CallPlan
from examples.replay import replay_router

CALLER = "ನನ್ನ ಹೆಸರು ಕಿರಣ"


class Feedback(BaseModel):
    teacher: str


def plan() -> CallPlan[Feedback]:
    return CallPlan(
        "kn-IN",
        DocumentType("teacher-feedback", Feedback, "Select the teacher's name."),
        "Collect feedback for an invented school event.",
    )


def note_models(location: int = 0):
    return replay_router(
        {
            "voice.notes": (
                Candidates,
                {
                    "fields": {
                        "teacher": {
                            "location": location,
                            "value": "ಕಿರಣ",
                            "source_value": "ಕಿರಣ",
                        }
                    }
                },
            )
        }
    )
