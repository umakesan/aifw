# Voice

Drive a synthetic Kannada call through the loopback Pipecat pipeline and check when it speaks, stops and locates the caller's words.

## Sub-features

- Realtime and Sarvam step mode expose their interruption behavior.
- Notes retain their location on the call timeline.

## How to get to it (user POV)

Use the Python Voice session entry point and note extractor with the made-up phone and provider fixtures.

## Driving it with the fixture runner

Preconditions: Use a compatible Linux runner with the Voice and service extras and `espeak-ng`.

- Call and notes proof: `QUEST_RUN_VOICE=1 python scripts/prove.py --require-all --pattern 'test_voice*.py'`. Capture the separate Live and step results and the reported interruption timing.

## Gotchas

Sarvam step mode can miss the interruption assertion. Report it with its evidence. The known shared Pipecat logging issue requires separate security review.
