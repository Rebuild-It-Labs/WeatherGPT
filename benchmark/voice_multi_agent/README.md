# Voice multi-agent benchmarks

Benchmarks for a real-time voice system built from VAD, speech-to-text, an LLM router with specialist agents (and tools), and text-to-speech.

| Script | What it tests |
|---|---|
| `test_voice_to_voice_latency.py` | End-to-end turnaround from the **end of user speech to the first byte of agent audio**, with a per-stage breakdown (VAD, STT, LLM, TTS) and Word Error Rate (WER) |
| `test_agent_handoff.py` | Multi-turn scenarios: agent routing accuracy, handoff accuracy, tool-call execution, context retention across handoffs, handoff latency overhead |
| `test_interruption_handling.py` | Barge-in (cancel time, recovery time, stale audio), background-noise robustness (WER and false barge-ins by SNR), multi-session concurrency (latency, failures, context bleed) |

`sample_audio/` holds `generate_samples.py`, which creates the WAV fixtures. No audio files are shipped.

All scripts run with the **Python standard library only** in mock mode. Live mode needs `websockets`.

## Metrics tracked and what "good" looks like

| Metric | Default threshold | Flag |
|---|---|---|
| Turnaround p50 | **< 800 ms** | `--target-ms` |
| Turnaround p95 | <= 1000 ms | `--p95-ms` |
| Turns under 800 ms | >= 80 % | `--min-under-target-pct` |
| WER (clean audio) | <= 10 % | `--max-wer-pct` |
| Agent routing accuracy | >= 90 % | `--min-routing-pct` |
| Tool-call accuracy | >= 90 % | `--min-tool-pct` |
| Context retention after handoff | >= 90 % | `--min-context-pct` |
| Barge-in cancel p95 (speech onset to agent audio stops) | <= 300 ms | `--max-cancel-ms` |
| Barge-in recovery p95 (end of interruption to new first audio) | <= 1000 ms | `--max-recovery-ms` |
| Stale audio after cancel p95 | <= 150 ms | `--max-stale-ms` |
| WER at 10 dB SNR | <= 25 % | `--max-wer-noisy-pct` |
| False barge-in rate (noise only, SNR >= 10 dB) | <= 5 % | `--max-false-barge-pct` |
| Concurrent-session turnaround p95 | <= 1200 ms | `--max-conc-p95-ms` |
| Cross-session context bleed | 0 | |
| Own-context recall misses under load | <= 25 % | `--max-recall-miss-pct` |

Human conversation has gaps of roughly 200 to 500 ms, so a turnaround under about 800 ms feels natural. The thresholds are starting points; set them from your product requirements.

## Prerequisites and setup

```bash
cd benchmark/voice_multi_agent
python3 -m venv .venv
source .venv/bin/activate              # Windows: .venv\Scripts\activate

pip install -r requirements.txt        # websockets (live mode), jiwer, numpy, soundfile, pytest
```

Mock mode needs none of these. Optional system tools for test audio:

```bash
sudo apt install ffmpeg espeak-ng      # macOS: brew install ffmpeg espeak
```

## Test audio (`sample_audio/`)

```bash
python sample_audio/generate_samples.py --list                 # utterance ids, texts and expected agents
python sample_audio/generate_samples.py                        # tone placeholders, no dependencies
python sample_audio/generate_samples.py --engine espeak        # intelligible speech (espeak-ng)
python sample_audio/generate_samples.py --engine piper --piper-model en_US-lessac-medium.onnx
```

It writes 12 utterance WAVs (16 kHz, 16-bit, mono), two noise WAVs and `manifest.json`.

* **Tone files are not speech.** They are fine for latency and VAD timing, but a real STT will return garbage, so WER is meaningless.
* For meaningful WER use `--engine espeak`, `piper`, or **record real speech**: save `<utterance_id>.wav` files into `sample_audio/` (ids come from `--list`).
* Other sample rates are accepted but resampled naively; 16 kHz mono 16-bit is recommended.
* The scripts add background noise at a chosen SNR themselves (`mix_noise`), so you do not need noisy recordings.

## Live protocol (WebSocket)

Live mode expects a WebSocket endpoint (`VOICE_WS_URL`) that speaks this protocol. If yours differs, adapt `LiveSession` in
`test_voice_to_voice_latency.py` (all three scripts use it).

**Client to server**

* Binary frames: 16 kHz, 16-bit, mono PCM, 20 ms per frame, paced in real time (`--no-realtime` sends faster, only valid if your VAD does not depend on wall-clock timing).
* Text input for routing tests: `{"type": "user_text", "text": "..."}`.
* Optional `Authorization: Bearer <VOICE_API_KEY>` header on connect.

**Server to client**

* Binary frames: TTS audio. The time of the first one ends the turnaround measurement.
* JSON events (all optional, but richer events give richer reports):

| Event | Fields | Used for |
|---|---|---|
| `vad_end` | | VAD stage time |
| `transcript` | `role` (`user`/`assistant`), `text`, `final` | STT stage time, WER, context-retention checks |
| `agent` | `name` | routing and handoff accuracy |
| `tool_call` | `name` | tool-call accuracy |
| `llm_first_token` | | LLM stage time |
| `tts_cancelled` | | barge-in cancel time and false-barge-in detection |
| `turn_end` | | end of a turn |

Turnaround is measured on the client: the moment the last speech frame is sent to the first audio byte received.
Stage times are the gaps between those events, so they include network time.

## Configuration

Values come from `benchmark/.env` (copy `../.env.example`), the environment, or flags (flags win).

| Setting | Env var | Flag |
|---|---|---|
| WebSocket endpoint | `VOICE_WS_URL` | `--url` |
| API key | `VOICE_API_KEY` | `--api-key` |
| Audio fixtures folder | `VOICE_AUDIO_DIR` | `--audio-dir` |
| Results folder | `RESULTS_DIR` | `--output` |

Other flags: `--iterations`, `--concurrency`, `--timeout`, `--no-realtime`, `--audio` (handoff test: use audio instead of text), `--rounds` (interruption test), `--mock`, `--live`.

If `--url` is not reachable and neither `--mock` nor `--live` is given, scripts fall back to mock mode and say so.

## How to run

```bash
# Mock mode: no server, no audio hardware
python test_voice_to_voice_latency.py --mock
python test_agent_handoff.py --mock
python test_interruption_handling.py --mock
python test_interruption_handling.py --mock --concurrency 32       # watch the simulated system saturate

# Live system
python sample_audio/generate_samples.py --engine espeak
python test_voice_to_voice_latency.py --url ws://localhost:8765/voice --iterations 30
python test_voice_to_voice_latency.py --url ws://localhost:8765/voice --iterations 60 --concurrency 4
python test_agent_handoff.py          --url ws://localhost:8765/voice --iterations 10           # text turns (isolates routing from STT)
python test_agent_handoff.py          --url ws://localhost:8765/voice --iterations 10 --audio   # full audio path
python test_interruption_handling.py  --url ws://localhost:8765/voice --iterations 20 --concurrency 8

# The whole domain
for t in test_voice_to_voice_latency test_agent_handoff test_interruption_handling; do python $t.py --url ws://localhost:8765/voice; done

# Unit tests (WER, smoke tests)
pytest -q .
```

### Notes on what mock mode means

Mock mode is a **virtual-time simulation** of the pipeline (no real audio is processed and nothing sleeps), with a synthetic noise model and
simple keyword routing. It validates the tooling and graders. **It says nothing about your system**; results are labelled `"mode": "mock"`.
Because the simulated speech recognizer makes random word errors, a few mock runs with unusual seeds can fail the context-retention check. That is the intended behaviour of the noise model.

Live-mode notes:

* The latency test measures one session at a time per `--concurrency` slot; a new connection is opened per turn.
* Barge-in is detected by audio going quiet (or a `tts_cancelled` event). If your server emits `tts_cancelled`, results are more precise.
* Live code paths were exercised against a scripted fake server during development, not against a production voice stack, so expect to adapt `LiveSession` to your protocol.

## Reading the results

Each script prints summary tables and writes `benchmark/results/voice_multi_agent_<test>_<timestamp>.json` plus a row in `results/all_results.csv`.

```bash
python ../shared/report_generator.py --domain voice_multi_agent      # -> results/report.md, report.html, report.json
```

Exit code is `0` when all checks pass and `1` otherwise.
