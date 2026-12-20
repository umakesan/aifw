"""Loopback Kannada caller and recorded provider protocols from the Pipecat fixture.

The phone supplies known PCM. The Realtime stand-in timestamps speech on its
received 24 kHz stream. The independent note oracle uses the phone's 8 kHz PCM.
"""

import asyncio
import base64
import contextlib
import json
import socket
from dataclasses import asdict, dataclass
from time import perf_counter

from test_voice_pipeline import REPLY, _encode, _speech

from examples.kannada_call import CALLER, plan
from quest_framework.policy import Policy


class ObservedPolicy(Policy):
    def __init__(self, *args):
        super().__init__(*args)
        self.admitted = []

    def authorize(self, service, data_class, url):
        route = super().authorize(service, data_class, url)
        self.admitted.append((service, data_class))
        return route


@dataclass
class CallObservation:
    record: object
    media: list
    clears: list
    playback: list
    caller_stopped: float
    interruption: float
    name_span: tuple
    admitted: list
    usage: list


async def place_call(mode):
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
    from quest_framework.policy import DataRule, Route
    from quest_framework.voice import PhoneLine, VoiceSession, VoiceSettings

    app = FastAPI()
    listen = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    listen.bind(("127.0.0.1", 0))
    address = f"ws://127.0.0.1:{listen.getsockname()[1]}"
    listen.listen()
    reply_audio = _speech("ಇದು ಕೇವಲ ಒಂದು ಕಲ್ಪಿತ ಉತ್ತರ", 24000) * 5
    speech = _speech(CALLER, 8000)
    more_speech = _speech("ಒಂದು ನಿಮಿಷ ದಯವಿಟ್ಟು", 8000)
    reports: list[float] = []
    cleared: list[float] = []
    playback = []
    results = []
    stt_events: list[str] = []
    tts_events: list[str] = []

    @app.websocket("/realtime")
    async def realtime(ws: WebSocket):
        await ws.accept()
        samples = 0
        voiced_end = 0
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
                    pcm = base64.b64decode(data["audio"])
                    frame_start = round(samples / 24)
                    samples += len(pcm) // 2
                    voiced = audioop.rms(pcm, 2) > 300
                    if voiced:
                        voiced_end = round(samples / 24)
                    quiet = 0 if voiced else quiet + 1
                    if voiced and not speaking:
                        speaking = True
                        turn += 1
                        interrupted = response is not None and not response.done()
                        if interrupted:
                            response.cancel()
                        await send(
                            "input_audio_buffer.speech_started",
                            audio_start_ms=frame_start,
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
                    if speaking and quiet >= 10:
                        speaking = False
                        await send(
                            "input_audio_buffer.speech_stopped",
                            audio_end_ms=voiced_end,
                            item_id=f"caller-{turn}",
                        )
                        await send(
                            "conversation.item.input_audio_transcription.completed",
                            item_id=f"caller-{turn}",
                            content_index=0,
                            transcript=CALLER if turn == 1 else "ಒಂದು ನಿಮಿಷ ದಯವಿಟ್ಟು",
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
                                    "audio": _encode(reply_audio[offset : offset + 960])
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
    policy = ObservedPolicy(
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

    server = uvicorn.Server(uvicorn.Config(app, log_level="warning", access_log=False))
    server_task = asyncio.create_task(server.serve(sockets=[listen]))
    try:
        async with asyncio.timeout(20):
            while not server.started:
                await asyncio.sleep(0.01)

            async def phone_call():
                async with connect(address + "/phone", proxy=None) as phone_client:

                    async def receive():
                        async for message in phone_client:
                            event = json.loads(message)
                            if event["event"] == "media":
                                reports.append(perf_counter())
                                pcm = base64.b64decode(event["media"]["payload"])
                                duration = len(pcm) / 16000  # Exotel mono 8 kHz PCM16
                                playback.append((duration, audioop.rms(pcm, 2)))
                            elif event["event"] == "clear":
                                cleared.append(perf_counter())

                    async def send(audio: bytes):
                        for offset in range(0, len(audio), 320):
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
                        await send(bytes(3200))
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

                        interruption = perf_counter()
                        await send(more_speech)
                        await asyncio.sleep(0.3)
                    finally:
                        receiver.cancel()
                        with contextlib.suppress(asyncio.CancelledError):
                            await receiver
                return end_of_turn, interruption

            end_of_turn, interruption = await asyncio.to_thread(
                asyncio.run, phone_call()
            )
            async with asyncio.timeout(4):
                while not results:
                    await asyncio.sleep(0.01)
            from .records import ACTIVE

            audit = ACTIVE.get()
            if audit is not None:
                for row in sink.rows:
                    audit.inspect("voice usage", asdict(row))
            return CallObservation(
                results[0],
                reports,
                cleared,
                playback,
                end_of_turn,
                interruption,
                (200, 200 + round(len(speech) / 16)),
                policy.admitted,
                sink.rows,
            )
    finally:
        server.should_exit = True
        await asyncio.wait_for(server_task, 6)
        listen.close()
