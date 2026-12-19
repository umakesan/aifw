import asyncio
import sys
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from pydantic import SecretStr

from examples.kannada_call import CALLER, note_models, plan
from quest_framework.core.contracts import CallMoment
from quest_framework.core.models import ModelRouter
from quest_framework.core.settings import load_installation
from quest_framework.core.usage import LimitReached, Price, UsageMeter
from quest_framework.policy import DataRule, Policy, PolicyDenied, Route
from quest_framework.voice import (
    CallRecord,
    PhoneLine,
    Turn,
    VoiceSession,
    VoiceSettings,
    call_notes,
)
from quest_framework.voice.turns import TurnClock

PHONE = "wss://phone.invalid/stream"
FRAME_MS = 20
STEP_SETTINGS = """
product = "synthetic-voice"

[routes.sarvam-stt]
service = "sarvam-stt"
endpoint = "wss://speech.invalid/stt"
countries = ["IN"]
keeps_data_days = 0

[routes.sarvam-tts]
service = "sarvam-tts"
endpoint = "wss://speech.invalid/tts"
countries = ["IN"]
keeps_data_days = 0

[routes.model]
service = "model"
endpoint = "http://127.0.0.1:9/model"
countries = ["local"]
keeps_data_days = 0

[models.fixture]
provider = "replay"
service = "model"
model = "synthetic"

[purposes."voice.reply"]
primary = "fixture"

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

    def play_until(self, position_ms: int, level: float | None = None) -> None:
        while self.clock.heard_ms < position_ms:
            self.clock.hear(
                self.sample_rate * FRAME_MS // 1000, self.sample_rate, level
            )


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
        self.rows = []
        self.threads = []

    def reserve(self, key, product, month, upper_paise, limit_paise) -> bool:
        self.threads.append(threading.get_ident())
        return True

    def finish(self, key, month, usage) -> None:
        self.rows.append(usage)
        self.threads.append(threading.get_ident())
        self.finished.append((usage.part, usage.service, usage.outcome))


def live_session(sink):
    policy = live_policy("IN")
    meter = UsageMeter(
        "synthetic-voice", sink, prices={"realtime": Price(1000, 2000, 100)}
    )
    line = PhoneLine(object(), "synthetic-session", "synthetic-stream", PHONE)
    return VoiceSession(line, plan(), policy, ModelRouter(policy, {}, {}, meter=meter))


def pipeline(run_call):
    return patch.dict(
        sys.modules,
        {"quest_framework.voice.pipecat_pipeline": SimpleNamespace(run_call=run_call)},
    )


class VoiceAccountingTest(unittest.IsolatedAsyncioTestCase):
    async def test_session_policy_must_be_the_router_policy(self):
        policy = live_policy("IN")
        line = PhoneLine(object(), "synthetic-session", "synthetic-stream", PHONE)
        router = ModelRouter(live_policy("IN"), {}, {})
        with self.assertRaises(ValueError):
            VoiceSession(line, plan(), policy, router)

    async def test_returned_failure_settles_as_failed(self):
        sink = RecordingSink()
        partial = CallRecord(session_id="synthetic", mode="live", ended="failed")

        async def fail(session, usage=None):
            return partial

        with pipeline(fail):
            self.assertIs(await live_session(sink).run(), partial)
        self.assertEqual(sink.finished, [("voice.live", "realtime", "failed")])
        self.assertIsNone(sink.rows[0].cost_paise)
        # The pipeline never started, so no service received anything.
        self.assertFalse(sink.rows[0].may_be_billed)

    async def test_realtime_reports_accumulate_even_on_failure(self):
        sink = RecordingSink()

        async def call(session, usage=None):
            if usage:
                usage["voice.live"].add_tokens(4, 2)
                usage["voice.live"].add_tokens(6, 3)
            return CallRecord(session_id="synthetic", mode="live", ended="failed")

        with pipeline(call):
            await live_session(sink).run()
        (row,) = sink.rows
        self.assertEqual(
            (row.input_tokens, row.output_tokens, row.cost_paise, row.outcome),
            (10, 5, 20, "failed"),
        )

    async def test_sarvam_counts_seconds_and_characters_per_service(self):
        sink = RecordingSink()
        prices = {
            "stt": Price(0, 0, 100, paise_per_audio_second=3),
            "tts": Price(0, 0, 100, paise_per_thousand_characters=250),
        }
        meter = UsageMeter("synthetic-voice", sink, prices=prices)
        async with (
            meter.ameasure("voice.stt", "stt") as stt,
            meter.ameasure("voice.tts", "tts") as tts,
        ):
            stt.add_audio(0.75)
            stt.add_audio(0.5)
            tts.add_characters(5)
            tts.add_characters(3)
        rows = {row.part: row for row in sink.rows}
        self.assertEqual(
            (rows["voice.stt"].audio_seconds, rows["voice.stt"].cost_paise), (1.25, 4)
        )
        self.assertEqual(
            (rows["voice.tts"].characters, rows["voice.tts"].cost_paise), (8, 2)
        )
        self.assertTrue(
            all(
                row.input_tokens is None and row.output_tokens is None
                for row in sink.rows
            )
        )

    async def test_cancellation_during_finish_drains_the_settlement(self):
        started = threading.Event()
        release = threading.Event()

        class Waiting(RecordingSink):
            def finish(self, *args):
                started.set()
                release.wait(timeout=2)
                super().finish(*args)

        async def call(session, usage):
            usage["voice.live"].add_tokens(5, 2)
            return CallRecord(session_id="synthetic", mode="live", ended="goodbye")

        sink = Waiting()
        with pipeline(call):
            task = asyncio.create_task(live_session(sink).run())
            self.assertTrue(await asyncio.to_thread(started.wait, 2))
            task.cancel()
            await asyncio.sleep(0)
            self.assertFalse(task.done())
            release.set()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertEqual(sink.finished, [("voice.live", "realtime", "ok")])
        self.assertEqual(sink.rows[0].cost_paise, 9)

    async def test_voice_accounting_runs_off_the_event_loop(self):
        sink = RecordingSink()

        async def call(session, usage=None):
            return CallRecord(session_id="synthetic", mode="live", ended="goodbye")

        with pipeline(call):
            await live_session(sink).run()
        self.assertEqual(len(sink.threads), 2)
        self.assertNotIn(threading.get_ident(), sink.threads)

    async def test_cancellation_during_reserve_cannot_orphan_the_call(self):
        started = threading.Event()
        release = threading.Event()

        class Waiting(RecordingSink):
            def reserve(self, *args):
                started.set()
                release.wait(timeout=2)
                return super().reserve(*args)

        sink = Waiting()
        sent = []

        async def call(session, usage=None):
            sent.append(True)
            return CallRecord(session_id="synthetic", mode="live", ended="goodbye")

        with pipeline(call):
            task = asyncio.create_task(live_session(sink).run())
            self.assertTrue(await asyncio.to_thread(started.wait, 2))
            task.cancel()
            release.set()
            with self.assertRaises(asyncio.CancelledError):
                await task
        self.assertEqual(sent, [])
        self.assertEqual(sink.finished, [("voice.live", "realtime", "failed")])


class VoiceContractTest(unittest.TestCase):
    def test_old_voice_settings_positional_keys_still_bind(self):
        realtime, sarvam = SecretStr("fake realtime"), SecretStr("fake sarvam")
        settings = VoiceSettings(
            "step", "live", "model", realtime, "stt", "tts", sarvam, 12
        )
        self.assertEqual((settings.sarvam_key, settings.max_call_seconds), (sarvam, 12))

    def test_reply_duration_uses_audio_sent_after_the_caller_stops(self):
        clock = FixtureCallAudio(16000).clock
        clock.hear(16000, 16000)
        clock.started("assistant")
        clock.sent(24000, 24000, at_ms=0)
        clock.said("assistant", "made-up reply")
        clock.stopped("assistant")
        (turn,) = clock.turns()
        self.assertEqual((turn.start_ms, turn.end_ms), (1000, 2000))

    def test_quiet_gaps_in_outgoing_audio_stay_on_the_timeline(self):
        clock = FixtureCallAudio(16000).clock
        clock.hear(16000, 16000)
        clock.sent(12000, 24000, at_ms=1000)
        # The transport writes one frame ahead; it plays after the first.
        clock.sent(12000, 24000, at_ms=1000)
        # No caller audio arrives while the reply pauses, then resumes.
        clock.sent(12000, 24000, at_ms=2500)
        clock.said("assistant", "made-up reply")
        clock.stopped("assistant")
        clock.sent(12000, 24000, at_ms=3500)
        clock.said("assistant", "made-up second reply")
        clock.stopped("assistant")
        self.assertEqual(
            [(turn.start_ms, turn.end_ms) for turn in clock.turns()],
            [(1000, 3000), (3500, 4000)],
        )

    def test_delayed_realtime_items_keep_provider_offsets_and_transcript(self):
        clock = FixtureCallAudio(16000).clock
        clock.hear(16000, 16000)
        clock.live_started("first", 15)
        clock.live_stopped("first", 200)
        clock.live_started("second", 400)
        clock.live_said("second", "second")
        clock.live_said("first", "first")
        clock.live_stopped("second", 800)
        self.assertEqual(
            [(turn.text, turn.start_ms, turn.end_ms) for turn in clock.turns()],
            [("first", 15, 200), ("second", 400, 800)],
        )

    def test_default_live_policy_denies_before_loading_media_runtime(self):
        line = PhoneLine(object(), "synthetic-session", "synthetic-stream", PHONE)
        policy = live_policy("US")
        session = VoiceSession(line, plan(), policy, ModelRouter(policy, {}, {}))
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
                call.clock.sent(19200, 24000, at_ms=0)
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

    def test_late_voice_marks_place_the_turn_at_the_caller_sound(self):
        # Speech and pauses as Silero hears them: confident a frame or two
        # after the sound begins, still confident a frame after it ends, and
        # its marks reach the clock after more audio has been counted.
        speech, quiet, loud = (400, 1300), 10**-4, 0.1
        call = FixtureCallAudio(16000)
        call.play_until(speech[0], quiet)
        call.play_until(560, loud)
        call.clock.started("caller")
        call.play_until(700, loud)
        call.clock.speech_started(0.064)
        call.play_until(800, quiet)
        call.play_until(speech[1], loud)
        call.play_until(1620, quiet)
        call.clock.speech_stopped(0.2)
        call.play_until(2000, quiet)
        call.clock.said("caller", CALLER)
        call.clock.stopped("caller")
        (turn,) = call.clock.turns()
        self.assertEqual((turn.start_ms, turn.end_ms), speech)

    def test_voice_marks_keep_their_place_when_line_noise_never_stops(self):
        call = FixtureCallAudio(16000)
        call.play_until(1500, 0.1)
        call.clock.speech_started(0.2)
        call.clock.started("caller")
        call.play_until(2500, 0.1)
        call.clock.speech_stopped(0.2)
        call.clock.said("caller", CALLER)
        call.clock.stopped("caller")
        (turn,) = call.clock.turns()
        self.assertEqual((turn.start_ms, turn.end_ms), (1300, 2300))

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
