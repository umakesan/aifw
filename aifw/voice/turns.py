"""Place call turns on the caller's audio clock instead of wall-clock time."""

from dataclasses import dataclass, field

from aifw.voice import Speaker, Turn


@dataclass
class _Span:
    speaker: Speaker
    start_ms: float
    end_ms: float | None = None
    text: list[str] = field(default_factory=list)


class TurnClock:
    """Measure call time as the amount of caller audio received so far.

    Voice activity marks arrive `confirm_secs` after the speech edge they
    confirm, so the caller's turn edges move back by that much.
    """

    def __init__(self) -> None:
        self.heard_ms = 0.0
        self._spans: list[_Span] = []
        self._onset_ms: float | None = None
        self._offset_ms: float | None = None

    def hear(self, num_frames: int, sample_rate: int) -> None:
        self.heard_ms += num_frames * 1000 / sample_rate

    def _before(self, confirm_secs: float) -> float:
        return max(0.0, self.heard_ms - confirm_secs * 1000)

    def _latest(self, speaker: Speaker) -> _Span | None:
        return next(
            (span for span in reversed(self._spans) if span.speaker == speaker), None
        )

    def _open(self, speaker: Speaker) -> _Span | None:
        span = self._latest(speaker)
        return span if span is not None and span.end_ms is None else None

    def speech_started(self, confirm_secs: float) -> None:
        if self._open("caller") is not None:
            self._offset_ms = None
        elif self._onset_ms is None:
            self._onset_ms = self._before(confirm_secs)

    def speech_stopped(self, confirm_secs: float) -> None:
        if self._open("caller") is not None:
            self._offset_ms = self._before(confirm_secs)
        else:
            self._onset_ms = None

    def started(self, speaker: Speaker) -> None:
        if self._open(speaker) is not None:
            return
        start = self.heard_ms
        if speaker == "caller" and self._onset_ms is not None:
            start, self._onset_ms = self._onset_ms, None
        self._spans.append(_Span(speaker, start))

    def stopped(self, speaker: Speaker) -> None:
        span = self._open(speaker)
        if span is None:
            return
        end = self.heard_ms
        if speaker == "caller" and self._offset_ms is not None:
            end, self._offset_ms = self._offset_ms, None
        span.end_ms = max(span.start_ms, end)

    def said(self, speaker: Speaker, text: str) -> None:
        """Give the text to the speaker's latest turn, open or closed."""
        if not text.strip():
            return
        span = self._latest(speaker)
        if span is None:
            span = _Span(speaker, self.heard_ms, self.heard_ms)
            self._spans.append(span)
        span.text.append(text)

    def turns(self) -> tuple[Turn, ...]:
        return tuple(
            Turn(
                speaker=span.speaker,
                start_ms=round(span.start_ms),
                end_ms=round(self.heard_ms if span.end_ms is None else span.end_ms),
                text=" ".join(span.text),
            )
            for span in sorted(self._spans, key=lambda span: span.start_ms)
            if span.text
        )
