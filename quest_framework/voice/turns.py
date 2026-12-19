"""Place call turns on the call's audio timeline."""

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from time import monotonic

from quest_framework.voice import Speaker, Turn


@dataclass
class _Span:
    speaker: Speaker
    start_ms: float
    end_ms: float | None = None
    text: list[str] = field(default_factory=list)
    audio_end_ms: float | None = None


@dataclass
class _Sound:
    start_ms: float
    end_ms: float
    loud: bool


# Phone line noise stays below -50 dBFS; speech rises above it.
_SOUND_LEVEL = 10 ** (-50 / 20)
# A quieter stretch shorter than this is a pause inside speech, such as
# between words, so the sound on either side of it is one stretch.
_PAUSE_MS = 100.0
# Sound that began longer than this before a voice activity mark is line
# noise rather than the speech the mark confirmed.
_SEARCH_MS = 500.0
_KEPT_MS = 2000.0


@dataclass
class _RealtimeItem:
    start_ms: int | None = None
    end_ms: int | None = None
    text: str = ""


class TurnClock:
    """Measure call time as the amount of caller audio received so far.

    Voice activity marks arrive `confirm_secs` after the speech edge they
    confirm, or later while the detector catches up with the audio, so the
    caller's turn edges move back by that much and then to the edges of the
    sound the mark confirmed, when the audio's loudness is known. Outgoing
    audio is placed where the phone transport wrote it, on a clock that
    starts with the first caller audio, so a quiet pause in a reply stays on
    the timeline even when no caller audio arrives during it.
    """

    def __init__(self, now: Callable[[], float] = monotonic) -> None:
        self._now = now
        self._first_heard: float | None = None
        self.heard_ms = 0.0
        self._spans: list[_Span] = []
        self._sounds: deque[_Sound] = deque()
        self._onset_ms: float | None = None
        self._unplaced: _Span | None = None
        self._offset_ms: float | None = None
        self._playback_end_ms = 0.0
        self._realtime: dict[str, _RealtimeItem] = {}

    def begin(self) -> None:
        """Start the call clock now, unless it has started already."""
        if self._first_heard is None:
            self._first_heard = self._now()

    def hear(
        self, num_frames: int, sample_rate: int, level: float | None = None
    ) -> None:
        """Count caller audio; `level` is its RMS as a fraction of full scale."""
        self.begin()
        start = self.heard_ms
        self.heard_ms += num_frames * 1000 / sample_rate
        if level is None:
            self._sounds.clear()
            return
        self._sounds.append(_Sound(start, self.heard_ms, level >= _SOUND_LEVEL))
        while self._sounds[0].end_ms < self.heard_ms - _KEPT_MS:
            self._sounds.popleft()

    def call_ms(self) -> float:
        """Call time now, on the clock that starts with the first caller audio."""
        if self._first_heard is None:
            return 0.0
        return (self._now() - self._first_heard) * 1000

    def sent(self, num_frames: int, sample_rate: int, at_ms: float) -> None:
        """Place reply audio that the phone socket took at call time `at_ms`.

        The transport may write a frame before the previous one has played,
        so a frame starts no earlier than the end of the audio before it.
        """
        duration = num_frames * 1000 / sample_rate
        span = self._open("assistant")
        if span is None:
            start = max(self.heard_ms, self._playback_end_ms, at_ms)
            span = _Span("assistant", start)
            self._spans.append(span)
        start = (
            span.start_ms
            if span.audio_end_ms is None
            else max(span.audio_end_ms, at_ms)
        )
        span.audio_end_ms = start + duration
        self._playback_end_ms = span.audio_end_ms

    def live_started(self, item_id: str, offset_ms: int) -> None:
        self._realtime.setdefault(item_id, _RealtimeItem()).start_ms = offset_ms

    def live_stopped(self, item_id: str, offset_ms: int) -> None:
        self._realtime.setdefault(item_id, _RealtimeItem()).end_ms = offset_ms

    def live_said(self, item_id: str, text: str) -> None:
        self._realtime.setdefault(item_id, _RealtimeItem()).text = text

    def _before(self, confirm_secs: float) -> float:
        return max(0.0, self.heard_ms - confirm_secs * 1000)

    def _stretches(self) -> list[tuple[float, float]]:
        """Loud stretches of the kept caller audio, oldest first."""
        stretches: list[tuple[float, float]] = []
        for sound in self._sounds:
            if not sound.loud:
                continue
            if stretches and sound.start_ms - stretches[-1][1] < _PAUSE_MS:
                stretches[-1] = (stretches[-1][0], sound.end_ms)
            else:
                stretches.append((sound.start_ms, sound.end_ms))
        return stretches

    def _sound_start(self, mark_ms: float) -> float:
        """Where the sound at `mark_ms`, or the next sound after it, began."""
        for start, end in self._stretches():
            if end <= mark_ms:
                continue
            # Sound running into the oldest kept audio may have begun before it.
            if start < mark_ms - _SEARCH_MS or 0 < start <= self._sounds[0].start_ms:
                break
            return start
        return mark_ms

    def _sound_end(self, mark_ms: float) -> float:
        """Where the last sound that began by `mark_ms` ended."""
        ends = [end for start, end in self._stretches() if start <= mark_ms]
        if not ends or ends[-1] >= self.heard_ms:
            return mark_ms
        return ends[-1]

    def _latest(self, speaker: Speaker) -> _Span | None:
        return next(
            (span for span in reversed(self._spans) if span.speaker == speaker), None
        )

    def _open(self, speaker: Speaker) -> _Span | None:
        span = self._latest(speaker)
        return span if span is not None and span.end_ms is None else None

    def speech_started(self, confirm_secs: float) -> None:
        span = self._open("caller")
        if span is not None:
            self._offset_ms = None
            if span is self._unplaced:
                onset = self._sound_start(self._before(confirm_secs))
                span.start_ms = min(span.start_ms, onset)
            self._unplaced = None
        elif self._onset_ms is None:
            self._onset_ms = self._sound_start(self._before(confirm_secs))

    def speech_stopped(self, confirm_secs: float) -> None:
        if self._open("caller") is not None:
            self._offset_ms = self._sound_end(self._before(confirm_secs))
        else:
            self._onset_ms = None

    def started(self, speaker: Speaker) -> None:
        if self._open(speaker) is not None:
            return
        start = self.heard_ms
        if speaker == "assistant":
            start = max(start, self._playback_end_ms)
        span = _Span(speaker, start)
        if speaker == "caller":
            if self._onset_ms is None:
                # The turn can open before the voice activity mark that
                # confirmed its speech reaches the clock; the mark places it.
                self._unplaced = span
            else:
                span.start_ms, self._onset_ms = self._onset_ms, None
        self._spans.append(span)

    def stopped(self, speaker: Speaker) -> None:
        span = self._open(speaker)
        if span is None:
            return
        end = self.heard_ms
        if speaker == "assistant":
            end = span.start_ms if span.audio_end_ms is None else span.audio_end_ms
        elif self._offset_ms is not None:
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
        turns = [
            Turn(
                speaker=span.speaker,
                start_ms=round(span.start_ms),
                end_ms=round(
                    span.end_ms
                    if span.end_ms is not None
                    else self.heard_ms
                    if span.speaker == "caller"
                    else span.audio_end_ms or span.start_ms
                ),
                text=" ".join(span.text),
            )
            for span in self._spans
            if span.text
        ]
        turns.extend(
            Turn(
                speaker="caller",
                start_ms=item.start_ms,
                end_ms=item.end_ms,
                text=item.text,
            )
            for item in self._realtime.values()
            if item.start_ms is not None
            and item.end_ms is not None
            and 0 <= item.start_ms < item.end_ms
            and item.text.strip()
        )
        return tuple(sorted(turns, key=lambda turn: turn.start_ms))
