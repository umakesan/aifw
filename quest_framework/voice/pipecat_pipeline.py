"""Wire Pipecat's two call modes to route-checked socket boundaries."""

import asyncio
import threading
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager, suppress
from typing import Any, cast

import numpy as np
from loguru import logger
from pipecat.frames.frames import (
    BotStoppedSpeakingFrame,
    EndFrame,
    Frame,
    InputAudioRawFrame,
    InterruptionFrame,
    MetricsFrame,
    OutputAudioRawFrame,
    VADUserStartedSpeakingFrame,
    VADUserStoppedSpeakingFrame,
)
from pipecat.metrics.metrics import (
    LLMUsageMetricsData,
    STTUsageMetricsData,
    TTSUsageMetricsData,
)
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.processors.frame_processor import FrameDirection, FrameProcessor
from pipecat.serializers.exotel import ExotelFrameSerializer
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketInputTransport,
    FastAPIWebsocketOutputTransport,
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)
from pipecat.turns.user_start.vad_user_turn_start_strategy import (
    VADUserTurnStartStrategy,
)
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner
from websockets.asyncio.client import connect

from quest_framework.core.usage import CallUsage
from quest_framework.voice import CallRecord, VoiceSession
from quest_framework.voice.turns import TurnClock


class _NoRedirectConnection(connect):
    def process_redirect(self, exc: Exception) -> Exception:
        return exc


class _CheckedSocket:
    def __init__(self, socket: Any, authorize: Callable[[], None]):
        self._socket = socket
        self._authorize = authorize
        self.on_sent: Callable[[], None] | None = None
        """Called once, after the next send that the socket completes."""

    def _sent(self) -> None:
        mark, self.on_sent = self.on_sent, None
        if mark is not None:
            mark()

    def __getattr__(self, name: str):
        return getattr(self._socket, name)

    def __aiter__(self):
        return self._socket.__aiter__()

    async def send(self, message, *args, **kwargs):
        self._authorize()
        return await self._socket.send(message, *args, **kwargs)

    async def send_text(self, message: str):
        self._authorize()
        result = await self._socket.send_text(message)
        self._sent()
        return result

    async def send_bytes(self, message: bytes):
        self._authorize()
        result = await self._socket.send_bytes(message)
        self._sent()
        return result

    async def accept(self, *args, **kwargs):
        self._authorize()
        return await self._socket.accept(*args, **kwargs)

    async def ping(self, *args, **kwargs):
        self._authorize()
        return await self._socket.ping(*args, **kwargs)


async def _provider_socket(
    url: str, authorize, report: CallUsage | None = None, **options
) -> _CheckedSocket:
    """Open a checked provider socket; from then on its service may bill."""
    authorize(url)
    socket = await _NoRedirectConnection(
        url, proxy=None, open_timeout=10, close_timeout=2, ping_interval=None, **options
    )
    if report is not None:
        report.reply(None)
    return _CheckedSocket(socket, lambda: authorize(url))


def _level(pcm: bytes) -> float:
    """RMS of 16-bit PCM as a fraction of full scale."""
    samples = np.frombuffer(pcm, dtype="<i2").astype(np.float64)
    return float(np.sqrt(np.mean(samples**2))) / 32768 if samples.size else 0.0


class _AudioClock(FrameProcessor):
    """Count caller audio as it enters and note voice activity on that count."""

    def __init__(self, clock: TurnClock):
        super().__init__()
        self.clock = clock

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if isinstance(frame, InputAudioRawFrame):
            self.clock.hear(frame.num_frames, frame.sample_rate, _level(frame.audio))
        elif direction == FrameDirection.UPSTREAM:
            if isinstance(frame, VADUserStartedSpeakingFrame):
                self.clock.speech_started(frame.start_secs)
            elif isinstance(frame, VADUserStoppedSpeakingFrame):
                self.clock.speech_stopped(frame.stop_secs)
        await self.push_frame(frame, direction)


class _TimedOutput(FastAPIWebsocketOutputTransport):
    """Place each reply frame on the call timeline when the phone socket takes it.

    `write_audio_frame` sends the frame, then sleeps to pace playback, and the
    frame moves on only after that sleep, so a later processor sees it late.
    The send itself can also wait, for example while the resampler starts.
    Pipecat also absorbs a failed send and reports an empty payload as written.
    So the position is taken when the socket completes the frame's send.
    """

    def __init__(self, *args, clock: TurnClock, socket: _CheckedSocket, **kwargs):
        super().__init__(*args, **kwargs)
        self._clock = clock
        self._socket = socket

    async def _write_frame(self, frame: Frame) -> bool:
        if not isinstance(frame, OutputAudioRawFrame):
            return await super()._write_frame(frame)

        def place() -> None:
            self._clock.sent(frame.num_frames, frame.sample_rate, self._clock.call_ms())

        self._socket.on_sent = place
        try:
            return await super()._write_frame(frame)
        finally:
            self._socket.on_sent = None


class _TimedInput(FastAPIWebsocketInputTransport):
    """Start the call clock when the phone socket delivers the first caller audio.

    Reply positions are taken at the output socket, so the clock starts at the
    input socket, before the transport's own audio queue.
    """

    def __init__(self, *args, clock: TurnClock, **kwargs):
        super().__init__(*args, **kwargs)
        self._clock = clock

    async def push_audio_frame(self, frame: InputAudioRawFrame):
        self._clock.begin()
        await super().push_audio_frame(frame)


class _PhoneTransport(FastAPIWebsocketTransport):
    def __init__(
        self,
        websocket: _CheckedSocket,
        params: FastAPIWebsocketParams,
        clock: TurnClock,
    ):
        super().__init__(cast(Any, websocket), params)
        self._input = _TimedInput(
            self, self._client, self._params, name=self._input_name, clock=clock
        )
        self._output = _TimedOutput(
            self,
            self._client,
            self._params,
            name=self._output_name,
            clock=clock,
            socket=websocket,
        )


class _ReplyEnd(FrameProcessor):
    def __init__(self, clock: TurnClock):
        super().__init__()
        self.clock = clock

    async def process_frame(self, frame: Frame, direction: FrameDirection):
        await super().process_frame(frame, direction)
        if direction == FrameDirection.DOWNSTREAM and isinstance(
            frame, BotStoppedSpeakingFrame
        ):
            self.clock.stopped("assistant")
        await self.push_frame(frame, direction)


_PIPECAT = "pipecat."


def _pipecat_switches() -> list[tuple[str, bool]]:
    """The host's Loguru switches that decide whether Pipecat logs."""
    # Loguru has no public reader for what enable and disable set. Its core
    # keeps (dotted prefix, enabled) pairs, deepest first, under its lock.
    core = cast(Any, logger)._core
    with core.lock:
        return [
            (name, enabled)
            for name, enabled in core.activation_list
            if name.startswith(_PIPECAT) or _PIPECAT.startswith(name)
        ]


def _restore_pipecat(switches: list[tuple[str, bool]]) -> None:
    """Set Pipecat's logging back to `switches`, through Loguru's own calls."""
    on = next(
        (enabled for name, enabled in switches if _PIPECAT.startswith(name)), True
    )
    (logger.enable if on else logger.disable)("pipecat")
    # A module's switch is kept only where it differs from its parent's, so
    # parents go first.
    for name, enabled in sorted(switches, key=lambda switch: switch[0].count(".")):
        if name.startswith(_PIPECAT) and name != _PIPECAT:
            (logger.enable if enabled else logger.disable)(name[:-1])


class _QuietPipecat:
    """Silence Pipecat's logs, which can hold the caller's words, during calls.

    Loguru has no per-call switch, so the silence lasts while any call runs.
    When the last call ends, Pipecat logs again only where the host had
    let it log before the first call began.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._calls = 0
        self._host: list[tuple[str, bool]] = []

    @contextmanager
    def during_call(self) -> Iterator[None]:
        with self._lock:
            if self._calls == 0:
                self._host = _pipecat_switches()
                logger.disable("pipecat")
            self._calls += 1
        try:
            yield
        finally:
            with self._lock:
                self._calls -= 1
                if self._calls == 0:
                    _restore_pipecat(self._host)


_QUIET = _QuietPipecat()


def _complete(usage) -> bool:
    """Pipecat reads an absent count as 0, so only a full, consistent report counts."""
    if usage is None:
        return False
    counts = (usage.input_tokens, usage.output_tokens, usage.total_tokens)
    return all(type(count) is int and count >= 0 for count in counts) and (
        counts[2] == counts[0] + counts[1]
    )


def _live(session: VoiceSession, clock: TurnClock, report: CallUsage | None = None):
    from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService

    endpoint, authorize = session.make_authorizer(
        session.settings.live_service, "call_audio"
    )
    key = session.settings.realtime_key
    if key is None:
        raise ValueError("A configured Realtime key is required")

    class Live(OpenAIRealtimeLLMService):
        unreported: set[str]
        """Responses the provider started and has not yet reported usage for."""

        async def _handle_evt_response_created(self, evt):
            self.unreported.add(evt.response.id or "")
            await super()._handle_evt_response_created(evt)

        async def _handle_evt_audio_delta(self, evt):
            self.unreported.add(evt.response_id or "")
            await super()._handle_evt_audio_delta(evt)

        async def _handle_evt_response_done(self, evt):
            if _complete(evt.response.usage):
                self.unreported.discard(evt.response.id or "")
            await super()._handle_evt_response_done(evt)

        async def _handle_evt_speech_started(self, evt):
            clock.live_started(evt.item_id, evt.audio_start_ms)
            await super()._handle_evt_speech_started(evt)

        async def _handle_evt_speech_stopped(self, evt):
            clock.live_stopped(evt.item_id, evt.audio_end_ms)
            await super()._handle_evt_speech_stopped(evt)

        async def handle_evt_input_audio_transcription_completed(self, evt):
            clock.live_said(evt.item_id, evt.transcript)
            await super().handle_evt_input_audio_transcription_completed(evt)

        async def _receive_task_handler(self):
            # An error event, a closed socket or a broken connection ends the
            # receive loop for good, so the call cannot go on. Cancellation
            # still propagates.
            with suppress(Exception):
                await super()._receive_task_handler()
            if not self._disconnecting:
                await self.push_error("realtime_receive_ended", fatal=True)

        async def _connect(self):
            if self._websocket is None:
                self._websocket = await _provider_socket(
                    self.base_url,
                    authorize,
                    report,
                    additional_headers=await self._auth_headers(),
                )
                self._receive_task = self.create_task(self._receive_task_handler())

    live = Live(
        api_key=key.get_secret_value(),
        base_url=endpoint,
        settings=Live.Settings(
            model=session.settings.realtime_model,
            system_instruction=f"Reply in {session.plan.language}. {session.plan.instructions}",
        ),
    )
    live.unreported = set()
    return live


def _step(session: VoiceSession, usage: Mapping[str, CallUsage]):
    from pipecat.audio.vad.silero import SileroVADAnalyzer
    from pipecat.audio.vad.vad_analyzer import VADParams
    from pipecat.processors.frameworks.langchain import LangchainProcessor
    from pipecat.services.sarvam.stt import SarvamRealtimeSTTService
    from pipecat.services.sarvam.tts import SarvamTTSService
    from pipecat.transcriptions.language import Language

    stt_url, check_stt = session.make_authorizer(
        session.settings.stt_service, "call_audio"
    )
    tts_url, check_tts = session.make_authorizer(
        session.settings.tts_service, "call_text"
    )
    key = session.settings.sarvam_key
    if key is None:
        raise ValueError("A configured Sarvam key is required")

    class STT(SarvamRealtimeSTTService):
        async def _websocket_connect(self, uri, **kwargs):
            return await _provider_socket(
                uri, check_stt, usage.get("voice.stt"), **kwargs
            )

    class TTS(SarvamTTSService):
        """Pass an interruption on to the phone before replacing the provider socket.

        When the caller interrupts the reply, Pipecat drops the reply's audio,
        stops reading the Sarvam socket, closes it and opens a new one, and only
        then passes the interruption on, so the caller would keep hearing the
        reply while Sarvam answers the close and the new connection. The
        interruption goes on once the old socket can deliver no more audio,
        before the close.
        """

        _interruption: InterruptionFrame | None = None
        _passed_on: InterruptionFrame | None = None

        async def _websocket_connect(self, uri, **kwargs):
            return await _provider_socket(
                uri, check_tts, usage.get("voice.tts"), **kwargs
            )

        async def process_frame(self, frame: Frame, direction: FrameDirection):
            if not (
                isinstance(frame, InterruptionFrame)
                and direction == FrameDirection.DOWNSTREAM
            ):
                await super().process_frame(frame, direction)
                return
            self._interruption = frame
            try:
                await super().process_frame(frame, direction)
            finally:
                self._interruption = self._passed_on = None

        async def _disconnect_websocket(self):
            # Sarvam's _disconnect has already cancelled the socket's receive task.
            frame, self._interruption = self._interruption, None
            if frame is not None:
                self._passed_on = frame
                await super().push_frame(frame, FrameDirection.DOWNSTREAM)
            await super()._disconnect_websocket()

        async def push_frame(
            self, frame: Frame, direction: FrameDirection = FrameDirection.DOWNSTREAM
        ):
            if frame is not self._passed_on:
                await super().push_frame(frame, direction)

    language = Language(session.plan.language)
    stt = STT(
        api_key=key.get_secret_value(),
        base_url=stt_url,
        endpointing="manual",
        settings=STT.Settings(
            language=language, model=session.settings.sarvam_stt_model
        ),
    )
    tts = TTS(
        api_key=key.get_secret_value(),
        url=tts_url,
        settings=TTS.Settings(
            language=language, model=session.settings.sarvam_tts_model
        ),
    )

    def messages(payload: dict[str, str]):
        return [
            (
                "system",
                f"Reply in {session.plan.language}. {session.plan.instructions}",
            ),
            ("human", payload["input"]),
        ]

    reply = session.models.chat_model("voice.reply", "call_text", prepare=messages)
    # A caller who talks over the reply must silence it within 300 ms.
    # Pipecat's volume gate reads a 400 ms loudness window and Silero adds a
    # frame or two, so speech is confirmed on Silero's confidence alone after
    # two 32 ms frames.
    vad = SileroVADAnalyzer(params=VADParams(start_secs=0.064, min_volume=0.0))
    return stt, vad, LangchainProcessor(reply), tts


def _collect_usage(service: FrameProcessor, report: CallUsage) -> None:
    @service.event_handler("on_before_push_frame")
    async def on_frame(processor, frame):
        if not isinstance(frame, MetricsFrame):
            return
        for metric in frame.data:
            if metric.processor != processor.name:
                continue
            if isinstance(metric, LLMUsageMetricsData):
                report.add_tokens(
                    metric.value.prompt_tokens, metric.value.completion_tokens
                )
            elif isinstance(metric, STTUsageMetricsData):
                report.add_audio(metric.value.audio_seconds)
            elif isinstance(metric, TTSUsageMetricsData):
                report.add_characters(metric.value)


async def drive_call(worker: PipelineWorker, seconds: float) -> bool:
    """Run the call's worker; True unless it ended cleanly before the deadline.

    A clean end is an EndFrame that reached the end of the pipeline with no
    fatal error and no setup, start or idle timeout. Pipecat's runner absorbs
    the cancellation that the deadline sends and reports errors and timeouts
    through events, so none of them surfaces as an error here. Cancellation
    by the caller still propagates.
    """
    failed = False
    ended = False

    @worker.event_handler("on_pipeline_error")
    async def on_error(worker, frame):
        nonlocal failed
        failed = failed or bool(getattr(frame, "fatal", False))

    async def on_timeout(worker, *frame):
        nonlocal failed
        failed = True

    for event in ("on_setup_timeout", "on_pipeline_timeout", "on_idle_timeout"):
        worker.add_event_handler(event, on_timeout)

    @worker.event_handler("on_pipeline_finished")
    async def on_finished(worker, frame):
        nonlocal ended
        ended = ended or isinstance(frame, EndFrame)

    deadline = asyncio.timeout(seconds)
    try:
        async with deadline:
            runner = WorkerRunner(handle_sigint=False)
            await runner.add_workers(worker)
            await runner.run()
    except (TimeoutError, ConnectionError):
        await worker.cancel(reason="voice_session_ended")
        return True
    task = asyncio.current_task()
    if task is not None and task.cancelling() and not deadline.expired():
        raise asyncio.CancelledError
    return deadline.expired() or failed or not ended


async def run_call(session: VoiceSession, usage: Mapping[str, CallUsage]) -> CallRecord:
    with _QUIET.during_call():
        return await _run_call(session, usage)


async def _run_call(
    session: VoiceSession, usage: Mapping[str, CallUsage]
) -> CallRecord:
    line = session.line

    def authorize_phone() -> None:
        session.policy.authorize(line.service, "call_audio", line.peer_endpoint)

    clock = TurnClock()
    transport = _PhoneTransport(
        _CheckedSocket(line.websocket, authorize_phone),
        FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            serializer=ExotelFrameSerializer(line.stream_id, call_sid=line.session_id),
        ),
        clock,
    )
    context = LLMContext()
    heard = _AudioClock(clock)
    live = None
    if session.settings.mode == "live":
        aggregators = LLMContextAggregatorPair(context, realtime_service_mode=True)
        live = _live(session, clock, usage.get("voice.live"))
        if usage:
            _collect_usage(live, usage["voice.live"])
        processors = [transport.input(), heard, aggregators.user(), live]
    else:
        stt, vad, reply, tts = _step(session, usage)
        if usage:
            _collect_usage(stt, usage["voice.stt"])
            _collect_usage(tts, usage["voice.tts"])
        aggregators = LLMContextAggregatorPair(
            context,
            user_params=LLMUserAggregatorParams(
                vad_analyzer=vad,
                user_turn_strategies=UserTurnStrategies(
                    start=[VADUserTurnStartStrategy()]
                ),
            ),
        )
        processors = [transport.input(), heard, stt, aggregators.user(), reply, tts]

    if session.settings.mode == "step":

        @aggregators.user().event_handler("on_user_turn_started")
        async def user_started(aggregator, strategy):
            clock.started("caller")

        @aggregators.user().event_handler("on_user_turn_stopped")
        async def user_stopped(aggregator, strategy, message):
            clock.stopped("caller")

        @aggregators.user().event_handler("on_user_turn_message_added")
        async def user_said(aggregator, message):
            clock.said("caller", message.content or "")

    @aggregators.assistant().event_handler("on_assistant_turn_stopped")
    async def assistant_stopped(aggregator, message):
        clock.said("assistant", message.content or "")

    pipeline = Pipeline(
        [
            *processors,
            transport.output(),
            _ReplyEnd(clock),
            aggregators.assistant(),
        ]
    )
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(
            audio_in_sample_rate=16000,
            audio_out_sample_rate=24000,
            enable_usage_metrics=bool(usage),
        ),
        enable_tracing=False,
    )
    disconnected = False

    @transport.event_handler("on_client_disconnected")
    async def on_disconnect(transport, websocket):
        nonlocal disconnected
        disconnected = True
        await worker.queue_frame(EndFrame())

    try:
        failed = await drive_call(worker, session.settings.max_call_seconds)
    finally:
        # Also on cancellation, before the metered scope settles the call.
        if live is not None and live.unreported and usage:
            usage["voice.live"].unreported()
    return CallRecord(
        session_id=line.session_id,
        mode=session.settings.mode,
        turns=clock.turns(),
        ended="failed" if failed else "caller_hung_up" if disconnected else "goodbye",
    )
