"""Wire Pipecat's two call modes to route-checked socket boundaries."""

import asyncio
from collections.abc import Callable
from datetime import UTC, datetime
from typing import Any, Literal, cast

from langchain_core.runnables import RunnableLambda
from loguru import logger
from pipecat.frames.frames import EndFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.worker import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.serializers.exotel import ExotelFrameSerializer
from pipecat.transports.websocket.fastapi import (
    FastAPIWebsocketParams,
    FastAPIWebsocketTransport,
)
from pipecat.turns.user_start.vad_user_turn_start_strategy import (
    VADUserTurnStartStrategy,
)
from pipecat.turns.user_turn_strategies import UserTurnStrategies
from pipecat.workers.runner import WorkerRunner
from websockets.asyncio.client import connect

from aifw.voice import CallRecord, Turn, VoiceSession


class _NoRedirectConnection(connect):
    def process_redirect(self, exc: Exception) -> Exception:
        return exc


class _CheckedSocket:
    def __init__(self, socket: Any, authorize: Callable[[], None]):
        self._socket = socket
        self._authorize = authorize

    def __getattr__(self, name: str):
        return getattr(self._socket, name)

    def __aiter__(self):
        return self._socket.__aiter__()

    async def send(self, message, *args, **kwargs):
        self._authorize()
        return await self._socket.send(message, *args, **kwargs)

    async def send_text(self, message: str):
        self._authorize()
        return await self._socket.send_text(message)

    async def send_bytes(self, message: bytes):
        self._authorize()
        return await self._socket.send_bytes(message)

    async def accept(self, *args, **kwargs):
        self._authorize()
        return await self._socket.accept(*args, **kwargs)

    async def ping(self, *args, **kwargs):
        self._authorize()
        return await self._socket.ping(*args, **kwargs)


async def _provider_socket(url: str, authorize, **options) -> _CheckedSocket:
    authorize(url)
    socket = await _NoRedirectConnection(
        url, proxy=None, open_timeout=10, close_timeout=2, ping_interval=None, **options
    )
    return _CheckedSocket(socket, lambda: authorize(url))


def _live(session: VoiceSession):
    from pipecat.services.openai.realtime.llm import OpenAIRealtimeLLMService

    endpoint, authorize = session.make_authorizer(
        session.settings.live_service, "call_audio"
    )
    key = session.settings.realtime_key
    if key is None:
        raise ValueError("A configured Realtime key is required")

    class Live(OpenAIRealtimeLLMService):
        async def _connect(self):
            if self._websocket is None:
                self._websocket = await _provider_socket(
                    self.base_url,
                    authorize,
                    additional_headers=await self._auth_headers(),
                )
                self._receive_task = self.create_task(self._receive_task_handler())

    return Live(
        api_key=key.get_secret_value(),
        base_url=endpoint,
        settings=Live.Settings(
            model=session.settings.realtime_model,
            system_instruction=f"Reply in {session.plan.language}. {session.plan.instructions}",
        ),
    )


def _step(session: VoiceSession):
    from pipecat.audio.vad.silero import SileroVADAnalyzer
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
            return await _provider_socket(uri, check_stt, **kwargs)

    class TTS(SarvamTTSService):
        async def _websocket_connect(self, uri, **kwargs):
            return await _provider_socket(uri, check_tts, **kwargs)

    language = Language(session.plan.language)
    stt = STT(
        api_key=key.get_secret_value(),
        base_url=stt_url,
        endpointing="manual",
        settings=STT.Settings(language=language, model="saaras:v4"),
    )
    tts = TTS(
        api_key=key.get_secret_value(),
        url=tts_url,
        settings=TTS.Settings(language=language, model="bulbul:v3"),
    )

    def messages(payload: dict[str, str]):
        return [
            (
                "system",
                f"Reply in {session.plan.language}. {session.plan.instructions}",
            ),
            ("human", payload["input"]),
        ]

    reply = RunnableLambda(messages) | session.models.chat_model(
        "voice.reply", "call_text"
    )
    return stt, SileroVADAnalyzer(), LangchainProcessor(reply), tts


async def run_call(session: VoiceSession) -> CallRecord:
    # Pipecat DEBUG logging may include incoming text, so keep it out of framework records.
    logger.disable("pipecat")

    line = session.line

    def authorize_phone() -> None:
        session.policy.authorize(line.service, "call_audio", line.peer_endpoint)

    transport = FastAPIWebsocketTransport(
        cast(Any, _CheckedSocket(line.websocket, authorize_phone)),
        FastAPIWebsocketParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            serializer=ExotelFrameSerializer(line.stream_id, call_sid=line.session_id),
        ),
    )
    context = LLMContext()
    if session.settings.mode == "live":
        aggregators = LLMContextAggregatorPair(context, realtime_service_mode=True)
        processors = [transport.input(), aggregators.user(), _live(session)]
    else:
        stt, vad, reply, tts = _step(session)
        aggregators = LLMContextAggregatorPair(
            context,
            user_params=LLMUserAggregatorParams(
                vad_analyzer=vad,
                user_turn_strategies=UserTurnStrategies(
                    start=[VADUserTurnStartStrategy()]
                ),
            ),
        )
        processors = [transport.input(), stt, aggregators.user(), reply, tts]

    started_at = datetime.now(UTC)
    turns: list[Turn] = []

    def capture(message, speaker: Literal["caller", "assistant"]) -> None:
        if not message.content or not message.content.strip():
            return
        try:
            turn_started = datetime.fromisoformat(message.timestamp)
        except (TypeError, ValueError):
            return
        if turn_started.tzinfo is None:
            turn_started = turn_started.replace(tzinfo=UTC)
        start_ms = max(0, round((turn_started - started_at).total_seconds() * 1000))
        end_ms = max(
            start_ms + 1, round((datetime.now(UTC) - started_at).total_seconds() * 1000)
        )
        turns.append(
            Turn(
                speaker=speaker, start_ms=start_ms, end_ms=end_ms, text=message.content
            )
        )

    @aggregators.user().event_handler("on_user_turn_message_added")
    async def user_turn(aggregator, message):
        capture(message, "caller")

    @aggregators.assistant().event_handler("on_assistant_turn_stopped")
    async def assistant_turn(aggregator, message):
        capture(message, "assistant")

    pipeline = Pipeline([*processors, transport.output(), aggregators.assistant()])
    worker = PipelineWorker(
        pipeline,
        params=PipelineParams(audio_in_sample_rate=16000, audio_out_sample_rate=24000),
        enable_tracing=False,
    )
    disconnected = False

    @transport.event_handler("on_client_disconnected")
    async def on_disconnect(transport, websocket):
        nonlocal disconnected
        disconnected = True
        await worker.queue_frame(EndFrame())

    failed = False
    try:
        async with asyncio.timeout(session.settings.max_call_seconds):
            runner = WorkerRunner(handle_sigint=False)
            await runner.add_workers(worker)
            await runner.run()
    except (TimeoutError, ConnectionError):
        failed = True
        await worker.cancel(reason="voice_session_ended")
    return CallRecord(
        session_id=line.session_id,
        mode=session.settings.mode,
        turns=tuple(sorted(turns, key=lambda turn: turn.start_ms)),
        ended="failed" if failed else "caller_hung_up" if disconnected else "goodbye",
    )
