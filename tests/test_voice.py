import asyncio
import unittest

from aifw.core.contracts import CallMoment
from aifw.policy import DataRule, Policy, PolicyDenied, Route
from aifw.voice import CallRecord, PhoneLine, Turn, VoiceSession, call_notes
from examples.vismaye_call import CALLER, note_models, plan


class VoiceContractTest(unittest.TestCase):
    def test_default_live_policy_denies_before_loading_media_runtime(self):
        phone = "wss://phone.invalid/stream"
        routes = {
            "exotel": Route(
                service="exotel", endpoint=phone, countries={"IN"}, keeps_data_days=0
            ),
            "realtime": Route(
                service="realtime",
                endpoint="wss://voice.invalid/live",
                countries={"US"},
                keeps_data_days=0,
            ),
        }
        rule = DataRule(services=set(routes), countries={"IN"}, max_keep_days=0)
        line = PhoneLine(object(), "synthetic-session", "synthetic-stream", phone)
        session = VoiceSession(
            line, plan(), Policy(routes, {"call_audio": rule}), note_models()
        )
        with self.assertRaises(PolicyDenied) as denial:
            asyncio.run(session.run())
        self.assertEqual(denial.exception.denial.reason, "country_denied")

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
