import asyncio
import unittest

from aifw.core.contracts import CallMoment
from aifw.core.models import ModelRouter
from aifw.core.usage import LimitReached, UsageMeter
from aifw.policy import DataRule, Policy, PolicyDenied, Route
from aifw.voice import CallRecord, PhoneLine, Turn, VoiceSession, call_notes
from examples.vismaye_call import CALLER, note_models, plan

PHONE = "wss://phone.invalid/stream"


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
