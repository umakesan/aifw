"""Content-free failures that may cross into logs, checkpoints and traces.

Their message is a fixed code. They never carry a cause or context, so
customer text in the original error cannot travel with them.
"""

from typing import Literal

StepFailure = Literal[
    "policy_denied",
    "limit_reached",
    "model_output_invalid",
    "source_changed",
    "transient",
    "reader_failed",
    "failed",
]


class ModelOutputInvalid(ValueError):
    """The model's answer did not decode into the requested schema."""

    def __init__(self) -> None:
        super().__init__("model_output_invalid")


class StepFailed(RuntimeError):
    """A durable job step failed; `retryable` says whether a rerun may succeed."""

    def __init__(self, kind: StepFailure, *, retryable: bool = False) -> None:
        super().__init__(kind)
        self.kind = kind
        self.retryable = retryable

    def __reduce__(self):
        return _rebuild, (self.kind, self.retryable)


def _rebuild(kind: StepFailure, retryable: bool) -> "StepFailed":
    return StepFailed(kind, retryable=retryable)
