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

Step mode confirms the caller's speech on Silero's confidence over two 32 ms frames, without Pipecat's volume gate, so it clears the reply in about 100-230 ms on the fixture against the 300 ms limit. A slow or shared runner narrows that margin; report a miss with its printed timing line.

Pipecat logs stay off while any call runs and afterwards return only where the host had them on before the first call. UAT-14.1 checks that no Pipecat line reaches the framework records when the host has them off.
