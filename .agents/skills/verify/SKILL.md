---
name: verify
description: Verify the Quest Framework Python library and loopback API against synthetic document, Knowledge, Voice, policy and LangGraph fixtures.
---

# Verify Quest Framework

## Launch

Run from the repository root in the prepared Python 3.11.5+ environment. The library's Python entry points need no server. Use the fixture runner in [the feature map](features/README.md). Start the HTTP example only for the TypeScript journey. It creates fresh in-memory jobs each time it starts.

## Doctor

Run `python -c 'import quest_framework; print(quest_framework.__file__)'` and confirm it points into this checkout. Confirm that the relevant optional dependency and the fixture prerequisite named in the feature map are present before claiming a result. Use only staged assets. Use an isolated synthetic pgvector database for PostgreSQL checks and a compatible Linux runner with `espeak-ng` for Voice.

## Drive

Follow the command for the feature you are proving. The tests drive the public extraction, policy, retrieval, voice and job entry points. The Node journey uses the generated client against a real server on loopback. Use `--require-all` with a prepared runner so a skipped test makes the command fail. To rerun a single fixture, pass its full unittest ID to `python scripts/prove.py --require-all --test`.

## Evidence

Capture the checked-out commit, command, exit code, stdout and stderr in the run's evidence folder outside the worktree. Record the literal result and the number of blocked outside connections. For HTTP also capture the returned value, proof and response to the other case. Record known failures and incomplete runs with their evidence.

## Cleanup

Stop only the HTTP process started for the current proof, then confirm its port closed. End the isolated test runner and keep the evidence. The PostgreSQL proof creates and removes its own test schemas.
