"""Caller-observable timing and source cues for the Kannada fixture."""

import os
import unittest

from examples.kannada_call import CALLER, note_models, plan
from quest_framework.voice import call_notes

from .phone import place_call


@unittest.skipUnless(
    os.getenv("QUEST_RUN_VOICE") == "1", "Requires the isolated Linux voice runner"
)
class Voice(unittest.IsolatedAsyncioTestCase):
    async def test_uat_7_1(self):
        """UAT-7.1 Given a made-up Kannada call, when the caller stops talking, then the reply starts; when the caller talks over the reply, then the reply stops."""
        for mode in ("live", "step"):
            with self.subTest(mode=mode):
                call = await place_call(mode)

                self.assertTrue(call.media, f"{mode}: no reply")
                self.assertGreaterEqual(call.media[0], call.caller_stopped - 0.02)
                self.assertLess(call.media[0], call.interruption)
                until = call.media[0]
                playing = []
                for sent, (duration, energy) in zip(
                    call.media, call.playback, strict=True
                ):
                    if sent > call.interruption:
                        break
                    until = max(until, sent) + duration
                    playing.append(energy)
                self.assertGreater(max(playing), 0, "reply contained only silence")
                self.assertGreaterEqual(
                    until + 0.020,
                    call.interruption,
                    "reply already ended before barge-in",
                )
                clears = [t for t in call.clears if t >= call.interruption]
                self.assertTrue(clears, f"{mode}: no clear after interruption")
                print(
                    f"{mode}: reply delay {call.media[0] - call.caller_stopped:.3f}s, interruption to clear {clears[0] - call.interruption:.3f}s"
                )
                self.assertLessEqual(clears[0] - call.interruption, 0.300)
                self.assertLessEqual(max(call.media), clears[0] + 0.030)

    async def test_uat_13_1(self):
        """UAT-13.1 Given the same call, when the call ends, then each noted answer shows the moment in the call it came from."""
        for mode in ("live", "step"):
            with self.subTest(mode=mode):
                call = await place_call(mode)
                record = call.record
                self.assertNotEqual(record.ended, "failed")
                spoken = [
                    t for t in record.turns if t.text.strip() and t.end_ms > t.start_ms
                ]
                index = next(
                    i
                    for i, t in enumerate(spoken)
                    if t.speaker == "caller" and t.text == CALLER
                )

                notes = call_notes(record, plan(), note_models(index))

                self.assertEqual(set(notes.fields), {"teacher"})
                field = notes.fields["teacher"]
                self.assertEqual(field.value, "ಕಿರಣ")
                self.assertEqual(len(field.proofs), 1)
                cue = field.proofs[0]
                self.assertEqual(cue.session_id, record.session_id)
                self.assertEqual(cue.quote, spoken[index].text)
                self.assertIn(field.raw, cue.quote)
                self.assertEqual(
                    (cue.start_ms, cue.end_ms),
                    (spoken[index].start_ms, spoken[index].end_ms),
                )
                print(
                    f"{mode}: noted {cue.start_ms}..{cue.end_ms} ms, phone sent name at {call.name_span} ms"
                )
                for observed, wanted in zip(
                    (cue.start_ms, cue.end_ms), call.name_span, strict=True
                ):
                    self.assertAlmostEqual(observed, wanted, delta=20)
