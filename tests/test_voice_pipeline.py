"""Exercise the real Pipecat pipelines against task-local provider stand-ins."""

import asyncio
import base64
import contextlib
import json
import os
import socket
import subprocess
import unittest
from io import BytesIO
from time import perf_counter
from types import FunctionType
from wave import open as wave_open

from examples.kannada_call import CALLER, plan

REPLY = "ಇದು ಕೇವಲ ಒಂದು ಕಲ್ಪಿತ ಉತ್ತರ."


def _speech(text: str, sample_rate: int) -> bytes:
    import audioop

    wav = subprocess.check_output(["espeak-ng", "--stdout", "-v", "kn", text])
    with wave_open(BytesIO(wav), "rb") as voice:
        width, channels, rate, frames, _, _ = voice.getparams()
        pcm = audioop.ratecv(
            voice.readframes(frames), width, channels, rate, sample_rate, None
        )[0]
    stride = sample_rate // 50 * 2
    voiced = [
        offset
        for offset in range(0, len(pcm), stride)
        if audioop.rms(pcm[offset : offset + stride], 2) > 300
    ]
    return pcm[voiced[0] : voiced[-1] + stride] if voiced else pcm


def _encode(audio: bytes) -> str:
    return base64.b64encode(audio).decode("ascii")


@unittest.skipUnless(
    os.getenv("QUEST_RUN_VOICE") == "1", "Requires the isolated Linux voice runner"
)
class VoicePipelineTest(unittest.IsolatedAsyncioTestCase):
    async def _run(self, mode: str, *, cut_off: bool = False):
        import audioop

        import uvicorn
        from fastapi import FastAPI, WebSocket, WebSocketDisconnect
        from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
        from langchain_core.messages import AIMessage
        from pydantic import SecretStr
        from test_voice import RecordingSink
        from websockets.asyncio.client import connect

        from quest_framework.core.models import ModelRoute, ModelRouter, Selection
        from quest_framework.core.usage import Price, UsageMeter
        from quest_framework.policy import DataRule, Policy, Route
        from quest_framework.voice import PhoneLine, VoiceSession, VoiceSettings

        app = FastAPI()
        listen = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listen.bind(("127.0.0.1", 0))
        address = f"ws://127.0.0.1:{listen.getsockname()[1]}"
        listen.listen()
        reply_audio = _speech("ಇದು ಕೇವಲ ಒಂದು ಕಲ್ಪಿತ ಉತ್ತರ", 24000) * 5
        speech = _speech("ನನ್ನ ಹೆಸರು ಕಿರಣ", 8000)
        more_speech = _speech("ಒಂದು ನಿಮಿಷ ದಯವಿಟ್ಟು", 8000)
        reports: list[float] = []
        media_ms: list[float] = []
        first_sent: list[float] = []
        cleared: list[float] = []
        results = []
        stt_events: list[str] = []
        tts_events: list[str] = []

        @app.websocket("/realtime")
        async def realtime(ws: WebSocket):
            await ws.accept()
            counter = 0
            speaking = False
            quiet = 0
            turn = 0
            response: asyncio.Task | None = None

            async def send(event_type, **fields):
                nonlocal counter
                counter += 1
                await ws.send_json(
                    {"type": event_type, "event_id": f"synthetic-{counter}", **fields}
                )

            async def reply():
                await send("response.created", response={"id": "r1"})
                await send(
                    "response.output_audio_transcript.delta",
                    response_id="r1",
                    item_id="assistant",
                    output_index=0,
                    content_index=0,
                    delta=REPLY,
                )
                for offset in range(0, len(reply_audio), 960):
                    await send(
                        "response.output_audio.delta",
                        response_id="r1",
                        item_id="assistant",
                        output_index=0,
                        content_index=0,
                        delta=_encode(reply_audio[offset : offset + 960]),
                    )
                    await asyncio.sleep(0.02)

            await send("session.created", session={"type": "realtime"})
            try:
                async for data in ws.iter_json():
                    if data["type"] == "session.update":
                        await send("session.updated", session={"type": "realtime"})
                    elif data["type"] == "input_audio_buffer.append":
                        voiced = audioop.rms(base64.b64decode(data["audio"]), 2) > 300
                        quiet = 0 if voiced else quiet + 1
                        if voiced and not speaking:
                            speaking = True
                            turn += 1
                            interrupted = response is not None and not response.done()
                            if interrupted:
                                response.cancel()
                            await send(
                                "input_audio_buffer.speech_started",
                                audio_start_ms=80 if turn == 1 else 2500,
                                item_id=f"caller-{turn}",
                            )
                            if interrupted:
                                await send(
                                    "response.done",
                                    response={
                                        "id": "r1",
                                        "status": "cancelled",
                                        "usage": {
                                            "input_tokens": 12,
                                            "output_tokens": 3,
                                            "total_tokens": 15,
                                        },
                                    },
                                )
                                if cut_off:
                                    # A second response starts and the call
                                    # ends before its usage arrives.
                                    await send(
                                        "response.created", response={"id": "r2"}
                                    )
                        if speaking and quiet >= 10:
                            speaking = False
                            await send(
                                "input_audio_buffer.speech_stopped",
                                audio_end_ms=500 if turn == 1 else 3000,
                                item_id=f"caller-{turn}",
                            )
                            await send(
                                "conversation.item.input_audio_transcription.completed",
                                item_id=f"caller-{turn}",
                                content_index=0,
                                transcript=CALLER,
                            )
                            if response is None:
                                response = asyncio.create_task(reply())
            except WebSocketDisconnect:
                pass
            finally:
                if response is not None:
                    response.cancel()
                    with contextlib.suppress(asyncio.CancelledError, RuntimeError):
                        await response

        @app.websocket("/stt")
        async def stt(ws: WebSocket):
            await ws.accept()
            await ws.send_json({"event": "session.begin", "request_id": "synthetic"})
            async for data in ws.iter_json():
                stt_events.append(data.get("event", ""))
                if data.get("event") == "speech_end":
                    await ws.send_json(
                        # Sarvam's realtime final names its words `text` and, for a
                        # fixed language_code, sends no language field.
                        {
                            "event": "transcript.final",
                            "utterance_idx": stt_events.count("speech_end") - 1,
                            "text": CALLER,
                        }
                    )
                elif data.get("event") == "ping":
                    await ws.send_json({"event": "pong"})

        @app.websocket("/tts")
        async def tts(ws: WebSocket):
            await ws.accept()
            try:
                async for data in ws.iter_json():
                    tts_events.append(data.get("type", ""))
                    if data.get("type") == "text" and tts_events.count("text") == 1:
                        for offset in range(0, len(reply_audio), 960):
                            await ws.send_json(
                                {
                                    "type": "audio",
                                    "data": {
                                        "audio": _encode(
                                            reply_audio[offset : offset + 960]
                                        )
                                    },
                                }
                            )
                            await asyncio.sleep(0.02)
                        await ws.send_json(
                            {"type": "event", "data": {"event_type": "final"}}
                        )
            except (RuntimeError, WebSocketDisconnect):
                pass

        names = {
            "exotel": "/phone",
            "realtime": "/realtime",
            "sarvam-stt": "/stt",
            "sarvam-tts": "/tts",
            "model": "/model",
        }
        rules = DataRule(services=set(names), countries={"local"}, max_keep_days=0)
        policy = Policy(
            {
                key: Route(
                    service=key,
                    endpoint=address + suffix,
                    countries={"local"},
                    keeps_data_days=0,
                )
                for key, suffix in names.items()
            },
            {"call_audio": rules, "call_text": rules},
        )
        sink = RecordingSink()
        models = ModelRouter(
            policy,
            {"fixture": ModelRoute("openai", "model", "synthetic")},
            {"voice.reply": Selection("fixture")},
            {
                "fixture": lambda: GenericFakeChatModel(
                    messages=iter([AIMessage(content="ಇದು ಕೇವಲ ಒಂದು ಕಲ್ಪಿತ ಉತ್ತರ.")])
                ),
            },
            meter=UsageMeter(
                "synthetic-voice", sink, prices={"realtime": Price(1000, 2000, 100)}
            ),
        )

        @app.websocket("/phone")
        async def phone(ws: WebSocket):
            await ws.accept()
            session = VoiceSession(
                PhoneLine(ws, "synthetic-call", "synthetic-stream", address + "/phone"),
                plan(),
                policy,
                models,
                VoiceSettings(
                    mode=mode,
                    realtime_key=SecretStr("fixture"),
                    sarvam_key=SecretStr("fixture"),
                    max_call_seconds=12,
                ),
            )
            results.append(await session.run())

        server = uvicorn.Server(
            uvicorn.Config(app, log_level="warning", access_log=False)
        )
        server_task = asyncio.create_task(server.serve(sockets=[listen]))
        try:
            async with asyncio.timeout(20):
                while not server.started:
                    await asyncio.sleep(0.01)

                # The phone runs on its own thread and event loop, so its
                # send and receive times do not wait on the server's loop.
                async def phone_call():
                    async with connect(address + "/phone", proxy=None) as phone_client:

                        async def receive():
                            async for message in phone_client:
                                event = json.loads(message)
                                if event["event"] == "media":
                                    reports.append(perf_counter())
                                    # Exotel media is 8 kHz 16-bit audio.
                                    payload = event["media"]["payload"]
                                    media_ms.append(len(base64.b64decode(payload)) / 16)
                                elif event["event"] == "clear":
                                    cleared.append(perf_counter())

                        async def send(audio: bytes):
                            for offset in range(0, len(audio), 320):
                                if not first_sent:
                                    first_sent.append(perf_counter())
                                await phone_client.send(
                                    json.dumps(
                                        {
                                            "event": "media",
                                            "stream_sid": "synthetic-stream",
                                            "media": {
                                                "payload": _encode(
                                                    audio[offset : offset + 320]
                                                )
                                            },
                                        }
                                    )
                                )
                                await asyncio.sleep(0.02)

                        receiver = asyncio.create_task(receive())
                        try:
                            await asyncio.sleep(0.45)
                            await send(speech)
                            end_of_turn = perf_counter()
                            for _ in range(8):
                                await send(bytes(3200))
                                if reports:
                                    break
                            for _ in range(300):
                                if reports:
                                    break
                                await asyncio.sleep(0.01)
                            self.assertTrue(
                                reports,
                                f"No reply. Sarvam events {stt_events} and {tts_events}",
                            )
                            self.assertGreaterEqual(reports[0], end_of_turn - 0.02)
                            interruption = perf_counter()
                            await send(more_speech)
                            await asyncio.sleep(0.3)
                            self.assertTrue(
                                cleared, f"{mode} never cleared outgoing audio"
                            )
                            clear = next(
                                (event for event in cleared if event >= interruption),
                                None,
                            )
                            self.assertIsNotNone(
                                clear, f"{mode} never cleared after the second turn"
                            )
                            self.assertLessEqual(clear - interruption, 0.3)
                            self.assertLessEqual(max(reports), clear + 0.03)
                            print(
                                f"{mode}: reply begins after the turn and clears in {(clear - interruption) * 1000:.0f} ms"
                            )
                        finally:
                            receiver.cancel()
                            with contextlib.suppress(asyncio.CancelledError):
                                await receiver

                await asyncio.to_thread(asyncio.run, phone_call())
                async with asyncio.timeout(4):
                    while not results:
                        await asyncio.sleep(0.01)
                self.assertEqual(results[0].mode, mode)
                usage = {row.part: row for row in sink.rows}
                assistant = next(
                    turn for turn in results[0].turns if turn.speaker == "assistant"
                )
                # The reply turn sits where the phone line got its audio,
                # within one 20 ms frame.
                start = (reports[0] - first_sent[0]) * 1000
                end = (max(reports) - first_sent[0]) * 1000 + media_ms[-1]
                print(
                    f"{mode}: reply turn {assistant.start_ms}-{assistant.end_ms} ms, "
                    f"phone heard {start:.0f}-{end:.0f} ms"
                )
                self.assertAlmostEqual(assistant.start_ms, start, delta=20)
                self.assertAlmostEqual(assistant.end_ms, end, delta=20)
                if mode == "live":
                    row = usage["voice.live"]
                    self.assertEqual(
                        (row.input_tokens, row.output_tokens, row.cost_paise),
                        (None, None, None) if cut_off else (12, 3, 18),
                    )
                    caller = next(
                        turn for turn in results[0].turns if turn.speaker == "caller"
                    )
                    self.assertEqual(
                        (caller.start_ms, caller.end_ms, caller.text), (80, 500, CALLER)
                    )
                else:
                    self.assertGreater(usage["voice.stt"].audio_seconds, 0)
                    self.assertGreater(usage["voice.tts"].characters, 0)
                    self.assertIn("voice.reply", usage)
        finally:
            server.should_exit = True
            await asyncio.wait_for(server_task, 6)
            listen.close()

    def test_step_services_use_the_settings_file_models(self):
        from test_voice import step_voice

        from quest_framework.core.models import ModelRoute, ModelRouter, Selection
        from quest_framework.policy import DataRule, Policy, Route
        from quest_framework.voice import PhoneLine, VoiceSession
        from quest_framework.voice.pipecat_pipeline import _step

        endpoints = {
            "sarvam-stt": "ws://127.0.0.1:9/stt",
            "sarvam-tts": "ws://127.0.0.1:9/tts",
            "model": "http://127.0.0.1:9/model",
        }
        rules = DataRule(services=set(endpoints), countries={"local"}, max_keep_days=0)
        policy = Policy(
            {
                name: Route(
                    service=name,
                    endpoint=endpoint,
                    countries={"local"},
                    keeps_data_days=0,
                )
                for name, endpoint in endpoints.items()
            },
            {"call_audio": rules, "call_text": rules},
        )
        models = ModelRouter(
            policy,
            {"fixture": ModelRoute("openai", "model", "synthetic")},
            {"voice.reply": Selection("fixture")},
        )
        line = PhoneLine(object(), "synthetic-call", "synthetic-stream", "ws://phone")
        voice = step_voice("saaras:v3-realtime", "bulbul:v3-beta")
        stt, _, _, tts = _step(VoiceSession(line, plan(), policy, models, voice), {})
        self.assertEqual(
            (stt.settings.model, tts.settings.model),
            ("saaras:v3-realtime", "bulbul:v3-beta"),
        )

    def test_pipecat_logs_return_when_the_last_call_ends(self):
        from loguru import logger

        from quest_framework.voice.pipecat_pipeline import _QUIET

        records: list[str] = []
        sink = logger.add(records.append, level="DEBUG", filter="pipecat")
        log = FunctionType(
            (lambda text: pipecat_logger.debug(text)).__code__,  # noqa: F821
            {"__name__": "pipecat.synthetic", "pipecat_logger": logger},
        )

        try:
            with _QUIET.during_call():
                with _QUIET.during_call():
                    log("made-up words in a nested call")
                log("made-up words in the outer call")
            log("made-up line after the calls")
        finally:
            logger.remove(sink)
        self.assertEqual(
            [record.record["message"] for record in records],
            ["made-up line after the calls"],
        )

    def test_pipecat_logs_stay_where_the_host_switched_them_off(self):
        from loguru import logger

        from quest_framework.voice.pipecat_pipeline import _QUIET

        records: list[str] = []
        sink = logger.add(records.append, level="DEBUG", filter="pipecat")

        def logger_in(module):
            return FunctionType(
                (lambda text: pipecat_logger.debug(text)).__code__,  # noqa: F821
                {"__name__": module, "pipecat_logger": logger},
            )

        transport, service = (
            logger_in("pipecat.transports.synthetic"),
            logger_in("pipecat.services.synthetic"),
        )
        try:
            for switched_off in ("pipecat", "pipecat.services"):
                with self.subTest(switched_off=switched_off):
                    records.clear()
                    logger.disable(switched_off)
                    try:
                        with _QUIET.during_call():
                            service("made-up words in the call")
                        transport("made-up transport line after the call")
                        service("made-up service line after the call")
                    finally:
                        logger.enable(switched_off)
                    self.assertEqual(
                        [record.record["message"] for record in records],
                        []
                        if switched_off == "pipecat"
                        else ["made-up transport line after the call"],
                    )
        finally:
            logger.remove(sink)

    async def test_deadline_and_fatal_error_end_the_call_as_failed(self):
        from pipecat.frames.frames import EndFrame, StartFrame
        from pipecat.pipeline.pipeline import Pipeline
        from pipecat.pipeline.worker import PipelineWorker
        from pipecat.processors.frame_processor import FrameProcessor

        from quest_framework.voice.pipecat_pipeline import drive_call

        class FailsOnStart(FrameProcessor):
            async def process_frame(self, frame, direction):
                await super().process_frame(frame, direction)
                await self.push_frame(frame, direction)
                if isinstance(frame, StartFrame):
                    await self.push_error("synthetic failure", fatal=True)

        self.assertTrue(await drive_call(PipelineWorker(Pipeline([])), 0.3))
        self.assertTrue(await drive_call(PipelineWorker(Pipeline([FailsOnStart()])), 5))
        ending = PipelineWorker(Pipeline([]))
        await ending.queue_frame(EndFrame())
        self.assertFalse(await drive_call(ending, 5))

    async def test_pipecat_timeouts_end_the_call_as_failed(self):
        from pipecat.frames.frames import StartFrame
        from pipecat.pipeline.pipeline import Pipeline
        from pipecat.pipeline.worker import PipelineWorker
        from pipecat.processors.frame_processor import FrameProcessor

        from quest_framework.voice.pipecat_pipeline import drive_call

        class HoldsStart(FrameProcessor):
            async def process_frame(self, frame, direction):
                await super().process_frame(frame, direction)
                if isinstance(frame, StartFrame):
                    await asyncio.sleep(30)
                await self.push_frame(frame, direction)

        class HoldsSetup(FrameProcessor):
            async def setup(self, setup):
                await super().setup(setup)
                await asyncio.sleep(30)

        workers = {
            "start": PipelineWorker(Pipeline([HoldsStart()]), start_timeout_secs=0.2),
            "setup": PipelineWorker(Pipeline([HoldsSetup()]), setup_timeout_secs=0.2),
            "idle": PipelineWorker(Pipeline([]), idle_timeout_secs=0.2),
        }
        for name, worker in workers.items():
            with self.subTest(timeout=name):
                began = perf_counter()
                self.assertTrue(await drive_call(worker, 20))
                self.assertLess(perf_counter() - began, 15)

    async def _live_alone(self, events, *, close: bool = False):
        """Run the Live service against a provider stand-in, then hang up."""
        from pipecat.frames.frames import EndFrame
        from pipecat.pipeline.pipeline import Pipeline
        from pipecat.pipeline.worker import PipelineWorker
        from pydantic import SecretStr
        from websockets.asyncio.server import serve

        from quest_framework.core.models import ModelRouter
        from quest_framework.policy import DataRule, Policy, Route
        from quest_framework.voice import PhoneLine, VoiceSession, VoiceSettings
        from quest_framework.voice.pipecat_pipeline import _live, drive_call
        from quest_framework.voice.turns import TurnClock

        sent = asyncio.Event()

        async def provider(ws):
            created = {"type": "session.created", "session": {"type": "realtime"}}
            for number, event in enumerate([created, *events]):
                await ws.send(json.dumps({"event_id": f"synthetic-{number}", **event}))
            sent.set()
            if not close:
                await ws.wait_closed()

        async with serve(provider, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            route = Route(
                service="realtime",
                endpoint=f"ws://127.0.0.1:{port}/realtime",
                countries={"local"},
                keeps_data_days=0,
            )
            rule = DataRule(services={"realtime"}, countries={"local"}, max_keep_days=0)
            policy = Policy({"realtime": route}, {"call_audio": rule})
            session = VoiceSession(
                PhoneLine(object(), "synthetic-call", "synthetic-stream", "ws://phone"),
                plan(),
                policy,
                ModelRouter(policy, {}, {}),
                VoiceSettings(realtime_key=SecretStr("fixture"), max_call_seconds=10),
            )
            live = _live(session, TurnClock())
            worker = PipelineWorker(Pipeline([live]))

            async def hang_up():
                await sent.wait()
                await asyncio.sleep(0.3)
                await worker.queue_frame(EndFrame())

            hanging = asyncio.create_task(hang_up())
            try:
                failed = await drive_call(worker, 10)
            finally:
                hanging.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await hanging
        return failed, live.unreported

    async def test_terminal_realtime_receive_failure_ends_the_call_as_failed(self):
        error = {
            "type": "error",
            "error": {
                "type": "server_error",
                "code": "synthetic",
                "message": "made-up",
            },
        }
        self.assertEqual(await self._live_alone([]), (False, set()))
        self.assertTrue((await self._live_alone([error]))[0])
        self.assertTrue((await self._live_alone([], close=True))[0])

    async def test_a_response_without_its_usage_report_stays_unreported(self):
        created = {"type": "response.created", "response": {"id": "r2"}}
        done = {
            "type": "response.done",
            "response": {
                "id": "r2",
                "status": "completed",
                "usage": {"input_tokens": 1, "output_tokens": 1, "total_tokens": 2},
            },
        }
        cut_off = {"type": "response.done", "response": {"id": "r2"}}
        self.assertEqual((await self._live_alone([created]))[1], {"r2"})
        self.assertEqual((await self._live_alone([created, cut_off]))[1], {"r2"})
        self.assertEqual((await self._live_alone([created, done]))[1], set())
        for counts in (
            {"output_tokens": 1, "total_tokens": 1},
            {"input_tokens": 1, "output_tokens": 1, "total_tokens": 5},
        ):
            partial = {
                "type": "response.done",
                "response": {"id": "r2", "status": "completed", "usage": counts},
            }
            with self.subTest(counts=counts):
                self.assertEqual(
                    (await self._live_alone([created, partial]))[1], {"r2"}
                )

    async def test_a_cancelled_call_with_a_response_open_settles_at_the_bound(self):
        from datetime import UTC, datetime
        from unittest.mock import patch

        from pydantic import SecretStr

        from quest_framework.core.models import ModelRouter
        from quest_framework.core.usage import CallUsage, Price
        from quest_framework.policy import DataRule, Policy, Route
        from quest_framework.voice import (
            PhoneLine,
            VoiceSession,
            VoiceSettings,
            pipecat_pipeline,
        )

        route = Route(
            service="realtime",
            endpoint="ws://127.0.0.1:9/realtime",
            countries={"local"},
            keeps_data_days=0,
        )
        rule = DataRule(services={"realtime"}, countries={"local"}, max_keep_days=0)
        policy = Policy({"realtime": route}, {"call_audio": rule})
        session = VoiceSession(
            PhoneLine(object(), "synthetic-call", "synthetic-stream", "ws://phone"),
            plan(),
            policy,
            ModelRouter(policy, {}, {}),
            VoiceSettings(realtime_key=SecretStr("fixture"), max_call_seconds=10),
        )
        services = []
        real_live = pipecat_pipeline._live

        def capture(*args):
            services.append(real_live(*args))
            return services[-1]

        async def cancelled(worker, seconds):
            services[0].unreported.add("r9")
            raise asyncio.CancelledError

        usage = {"voice.live": CallUsage()}
        usage["voice.live"].add_tokens(12, 3)
        with (
            patch.object(pipecat_pipeline, "_live", capture),
            patch.object(pipecat_pipeline, "drive_call", cancelled),
            self.assertRaises(asyncio.CancelledError),
        ):
            await pipecat_pipeline._run_call(session, usage)
        report = usage["voice.live"].report(
            "fixture", "voice.live", "realtime", datetime.now(UTC), Price(1, 1, 50)
        )
        self.assertIsNone(report.cost_paise)

    async def test_only_reply_audio_the_phone_socket_took_is_on_the_timeline(self):
        from unittest.mock import Mock

        from pipecat.frames.frames import OutputAudioRawFrame
        from pipecat.serializers.base_serializer import FrameSerializer
        from pipecat.transports.websocket.fastapi import FastAPIWebsocketParams
        from starlette.websockets import WebSocketState

        from quest_framework.voice.pipecat_pipeline import (
            _CheckedSocket,
            _PhoneTransport,
        )
        from quest_framework.voice.turns import TurnClock

        class Payload(FrameSerializer):
            def __init__(self, payload):
                super().__init__()
                self.payload = payload

            async def serialize(self, frame):
                return self.payload

            async def deserialize(self, data):
                return None

        class Phone:
            client_state = application_state = WebSocketState.CONNECTED

            def __init__(self, fails: bool):
                self.fails = fails

            async def send_text(self, message):
                if self.fails:
                    raise RuntimeError("synthetic closed socket")

        frame = OutputAudioRawFrame(
            audio=b"\0" * 640, sample_rate=16000, num_channels=1
        )
        for fails, payload, placed in (
            (False, "media", 1),
            (True, "media", 0),
            (False, None, 0),
        ):
            with self.subTest(fails=fails, payload=payload):
                clock = TurnClock()
                clock.sent = Mock(wraps=clock.sent)
                transport = _PhoneTransport(
                    _CheckedSocket(Phone(fails), lambda: None),
                    FastAPIWebsocketParams(
                        audio_out_enabled=True, serializer=Payload(payload)
                    ),
                    clock,
                )
                await transport.output()._write_frame(frame)
                self.assertEqual(clock.sent.call_count, placed)

    async def test_each_service_may_be_billed_once_its_own_socket_opens(self):
        from websockets.asyncio.server import serve

        from quest_framework.core.usage import CallUsage
        from quest_framework.voice.pipecat_pipeline import _provider_socket

        async def provider(ws):
            await ws.wait_closed()

        async with serve(provider, "127.0.0.1", 0) as server:
            port = server.sockets[0].getsockname()[1]
            opened, other = CallUsage(), CallUsage()
            socket = await _provider_socket(
                f"ws://127.0.0.1:{port}/realtime", lambda url: None, opened
            )
            await socket.close()
        self.assertTrue(opened.may_be_billed)
        self.assertFalse(other.may_be_billed)
        refused = CallUsage()
        with self.assertRaises(OSError):
            await _provider_socket(
                f"ws://127.0.0.1:{port}/sarvam", lambda url: None, refused
            )
        self.assertFalse(refused.may_be_billed)

    async def test_realtime_turn_and_interruption(self):
        await self._run("live")

    async def test_realtime_response_cut_off_by_the_call_end_settles_at_the_bound(
        self,
    ):
        await self._run("live", cut_off=True)

    async def test_step_turn_and_interruption(self):
        await self._run("step")
