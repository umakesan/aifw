import asyncio
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from pydantic import SecretStr

from aifw.core.contracts import CallMoment
from aifw.core.models import ModelRouter
from aifw.core.settings import load_installation
from aifw.core.usage import LimitReached, UsageMeter
from aifw.policy import DataRule, Policy, PolicyDenied, Route
from aifw.voice import (
    CallRecord,
    PhoneLine,
    Turn,
    VoiceSession,
    VoiceSettings,
    call_notes,
)
from aifw.voice.turns import TurnClock
from examples.vismaye_call import CALLER, note_models, plan

PHONE = "wss://phone.invalid/stream"
FRAME_MS = 20
STEP_SETTINGS = """
product = "synthetic-voice"

[voice]
mode = "step"
sarvam_key_name = "SARVAM_API_KEY"
sarvam_stt_model = "{stt}"
sarvam_tts_model = "{tts}"
"""


def step_voice(stt: str, tts: str):
    with TemporaryDirectory() as folder:
        path = Path(folder) / "voice.toml"
        path.write_text(STEP_SETTINGS.format(stt=stt, tts=tts), encoding="utf-8")
        return load_installation(
            path, secrets={"SARVAM_API_KEY": SecretStr("made-up")}
        ).voice


class FixtureCallAudio:
    """Feed 20 ms phone frames to a turn clock, as the pipeline's audio clock does."""

    def __init__(self, sample_rate: int):
        self.sample_rate = sample_rate
        self.clock = TurnClock()

    def play_until(self, position_ms: int) -> None:
        while self.clock.heard_ms < position_ms:
            self.clock.hear(self.sample_rate * FRAME_MS // 1000, self.sample_rate)


def live_policy(realtime_country: str) -> Policy:
    routes = {
        "exotel": Route(
            service="exotel", endpoint=PHONE, countries={"IN"}, keeps_data_days=0
        ),
        "realtime": Route(
            service="realtime",
            endpoint="wss://voice.invalid/live",
            countries={realtime_country},
            keeps_data_days=0,
        ),
    }
    rule = DataRule(services=set(routes), countries={"IN"}, max_keep_days=0)
    return Policy(routes, {"call_audio": rule})


class RecordingSink:
    def __init__(self):
        self.finished: list[tuple[str, str, str]] = []

    def reserve(self, key, product, month, upper_paise, limit_paise) -> bool:
        return True

    def finish(self, key, month, usage) -> None:
        self.finished.append((usage.part, usage.service, usage.outcome))


class VoiceContractTest(unittest.TestCase):
    def test_default_live_policy_denies_before_loading_media_runtime(self):
        line = PhoneLine(object(), "synthetic-session", "synthetic-stream", PHONE)
        session = VoiceSession(line, plan(), live_policy("US"), note_models())
        with self.assertRaises(PolicyDenied) as denial:
            asyncio.run(session.run())
        self.assertEqual(denial.exception.denial.reason, "country_denied")

    def test_capped_call_without_a_voice_price_is_refused_before_connecting(self):
        sink = RecordingSink()
        policy = live_policy("IN")
        meter = UsageMeter("synthetic-voice", sink, limit_paise=100)
        line = PhoneLine(object(), "synthetic-session", "synthetic-stream", PHONE)
        session = VoiceSession(
            line, plan(), policy, ModelRouter(policy, {}, {}, meter=meter)
        )
        with self.assertRaises(LimitReached):
            asyncio.run(session.run())
        self.assertEqual(sink.finished, [("voice.live", "realtime", "limit_reached")])

    def test_call_notes_locate_the_original_time_and_text(self):
        for mode in ("live", "step"):
            record = CallRecord(
                session_id="synthetic-session",
                mode=mode,
                ended="caller_hung_up",
                turns=(Turn(speaker="caller", start_ms=400, end_ms=900, text=CALLER),),
            )
            draft = call_notes(record, plan(), note_models())
            field = draft.fields["teacher"]
            self.assertEqual(field.value, "ಕಿರಣ")
            self.assertEqual(
                field.proofs,
                (
                    CallMoment(
                        session_id="synthetic-session",
                        start_ms=400,
                        end_ms=900,
                        quote=CALLER,
                    ),
                ),
            )

    def test_note_times_come_from_the_call_audio_position(self):
        speech, confirm_start, confirm_stop = (400, 900), 0.2, 0.8
        for sample_rate in (8000, 16000):
            with self.subTest(sample_rate=sample_rate):
                call = FixtureCallAudio(sample_rate)
                call.play_until(speech[0] + confirm_start * 1000)
                call.clock.speech_started(confirm_start)
                call.clock.started("caller")
                call.play_until(speech[1] + confirm_stop * 1000)
                call.clock.speech_stopped(confirm_stop)
                call.play_until(2300)
                call.clock.said("caller", CALLER)
                call.clock.stopped("caller")
                call.clock.started("assistant")
                call.play_until(3100)
                call.clock.said("assistant", "ಧನ್ಯವಾದಗಳು")
                call.clock.stopped("assistant")
                record = CallRecord(
                    session_id="synthetic-session",
                    mode="step",
                    ended="caller_hung_up",
                    turns=call.clock.turns(),
                )
                self.assertEqual(
                    [turn.speaker for turn in record.turns], ["caller", "assistant"]
                )
                (moment,) = (
                    call_notes(record, plan(), note_models()).fields["teacher"].proofs
                )
                self.assertIsInstance(moment, CallMoment)
                self.assertEqual(moment.quote, CALLER)
                self.assertAlmostEqual(moment.start_ms, speech[0], delta=FRAME_MS)
                self.assertAlmostEqual(moment.end_ms, speech[1], delta=FRAME_MS)
                assistant = record.turns[1]
                self.assertAlmostEqual(assistant.start_ms, 2300, delta=FRAME_MS)
                self.assertAlmostEqual(assistant.end_ms, 3100, delta=FRAME_MS)

    def test_sarvam_model_ids_come_from_the_settings_file(self):
        voice = step_voice("saaras:v3-realtime", "bulbul:v3-beta")
        self.assertNotEqual(
            (VoiceSettings().sarvam_stt_model, VoiceSettings().sarvam_tts_model),
            ("saaras:v3-realtime", "bulbul:v3-beta"),
        )
        self.assertEqual(
            (voice.sarvam_stt_model, voice.sarvam_tts_model),
            ("saaras:v3-realtime", "bulbul:v3-beta"),
        )
