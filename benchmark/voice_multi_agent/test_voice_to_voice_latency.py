#!/usr/bin/env python3
"""
Voice-to-voice latency benchmark: end of user speech -> first byte of agent audio.

Pipeline measured:   VAD end-of-speech -> STT final transcript -> LLM first token -> TTS first audio byte
Headline metrics:    total turnaround p50/p95/p99 (target < 800 ms), per-stage breakdown, Word Error Rate (WER).

This file also hosts the pieces shared by the other two voice scripts (they import from here):
  * ``MockVoiceAgent``  - deterministic multi-agent voice system with *virtual* timing (no sleeping, no network)
  * ``LiveSession``     - WebSocket client for a real voice system (needs ``pip install websockets``)
  * ``wer()``, WAV helpers, utterance bank, noise mixing

Live WebSocket protocol (see README for details):
    client -> server : binary frames of 16 kHz / 16-bit / mono PCM (20 ms each), or JSON {"type":"user_text","text":...}
    server -> client : JSON events  vad_end | transcript(final) | llm_first_token | agent | tool_call | tts_start |
                                    tts_cancelled | turn_end     and binary frames = TTS audio

Run:
    python test_voice_to_voice_latency.py --mock
    python test_voice_to_voice_latency.py --url ws://localhost:8765/voice --iterations 30
    python test_voice_to_voice_latency.py --url ws://localhost:8765/voice --audio-dir sample_audio
"""
from __future__ import annotations

import argparse
import array
import asyncio
import json
import math
import os
import random
import re
import sys
import time
import wave
import zlib
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from logger import (add_common_args, check, exit_code, format_table, latency_stats,  # noqa: E402
                    make_result, report)

DOMAIN = "voice_multi_agent"
TEST_NAME = "voice_to_voice_latency"
HERE = Path(__file__).resolve().parent
SAMPLE_RATE = 16000
TARGET_MS = 800.0

# (utterance id, spoken text, agent/intent that should handle it)
UTTERANCES: List[Tuple[str, str, str]] = [
    ("forecast_hyderabad", "Will it rain in Hyderabad tomorrow", "forecast"),
    ("forecast_chennai", "What is the maximum temperature in Chennai today", "forecast"),
    ("forecast_mumbai", "What is the wind speed and humidity in Mumbai", "forecast"),
    ("alert_heatwave", "Is there a heatwave warning for my district", "alert"),
    ("alert_cyclone", "Check if there is any cyclone alert in Visakhapatnam", "alert"),
    ("alert_flood", "Are there any heavy rain warnings active today", "alert"),
    ("climate_vizag", "What was the usual October rainfall in Vizag", "climate"),
    ("climate_delhi", "What is the normal January minimum temperature in Delhi", "climate"),
    ("climate_bengaluru", "How much rainfall does Bengaluru normally get in August", "climate"),
    ("explain_yellow", "Explain what a yellow alert means", "explain"),
    ("explain_nowcast", "What is a weather nowcast", "explain"),
    ("general_hello", "Hello can you help me with the weather", "general"),
]

# --------------------------------------------------------------------------- #
# Text / audio helpers
# --------------------------------------------------------------------------- #
def _words(s: str) -> List[str]:
    return re.sub(r"[^\w\s']", " ", s.lower()).split()


def wer(reference: str, hypothesis: str) -> float:
    """Word error rate = (S + D + I) / N via Levenshtein distance. Uses `jiwer` when installed."""
    try:
        import jiwer  # type: ignore
        return float(jiwer.wer(" ".join(_words(reference)), " ".join(_words(hypothesis)) or " "))
    except Exception:
        pass
    r, h = _words(reference), _words(hypothesis)
    if not r:
        return 0.0 if not h else 1.0
    prev = list(range(len(h) + 1))
    for i, rw in enumerate(r, 1):
        cur = [i]
        for j, hw in enumerate(h, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (rw != hw)))
        prev = cur
    return prev[-1] / len(r)


def read_wav_pcm16(path: Path) -> bytes:
    """Read a WAV file as 16 kHz mono PCM16 bytes (stdlib only; resamples/mixes down naively)."""
    with wave.open(str(path), "rb") as w:
        ch, width, rate, n = w.getnchannels(), w.getsampwidth(), w.getframerate(), w.getnframes()
        raw = w.readframes(n)
    if width != 2:
        raise ValueError(f"{path.name}: expected 16-bit PCM, got {width * 8}-bit")
    samples = array.array("h")
    samples.frombytes(raw)
    if ch > 1:
        samples = array.array("h", samples[::ch])
    if rate != SAMPLE_RATE:
        ratio = rate / SAMPLE_RATE
        samples = array.array("h", (samples[min(len(samples) - 1, int(i * ratio))] for i in range(int(len(samples) / ratio))))
    return samples.tobytes()


def synth_speech_like(text: str, seed: int = 0) -> bytes:
    """Synthetic 'speech' (tone bursts per word with gaps). NOT intelligible: only for timing / VAD tests."""
    rng = random.Random(zlib.crc32(text.encode()) + seed)
    out = array.array("h")
    for w in _words(text):
        f0 = rng.uniform(110, 220)
        dur = 0.12 + 0.04 * len(w)
        for i in range(int(dur * SAMPLE_RATE)):
            t = i / SAMPLE_RATE
            env = min(1.0, i / 400, (int(dur * SAMPLE_RATE) - i) / 400)
            v = sum(math.sin(2 * math.pi * f0 * k * t) / k for k in (1, 2, 3))
            out.append(int(9000 * env * v / 1.8))
        out.extend([0] * int(0.06 * SAMPLE_RATE))
    return out.tobytes()


def mix_noise(pcm: bytes, snr_db: float, seed: int = 0) -> bytes:
    """Add white Gaussian noise at the requested SNR (dB)."""
    s = array.array("h")
    s.frombytes(pcm)
    if not s:
        return pcm
    power = sum(x * x for x in s) / len(s) or 1.0
    sigma = math.sqrt(power / (10 ** (snr_db / 10.0)))
    rng = random.Random(seed)
    return array.array("h", (max(-32768, min(32767, int(x + rng.gauss(0, sigma)))) for x in s)).tobytes()


def pcm_duration_s(pcm: bytes) -> float:
    return len(pcm) / 2 / SAMPLE_RATE


# --------------------------------------------------------------------------- #
# Mock multi-agent voice system (deterministic, virtual time)
# --------------------------------------------------------------------------- #
ROUTES = {
    "forecast": {"rain", "temperature", "wind", "humidity", "forecast", "tomorrow", "weather"},
    "alert": {"warning", "warnings", "alert", "alerts", "heatwave", "cyclone", "flood", "severe"},
    "climate": {"usual", "normal", "normally", "october", "january", "august", "rainfall", "climate", "historical"},
    "explain": {"explain", "means", "meaning", "yellow", "orange", "red", "nowcast"},
}
TOOLS = {"forecast": ("get_forecast", {"rain", "temperature", "wind", "humidity", "forecast", "tomorrow"}),
         "alert": ("get_alerts", {"warning", "warnings", "alert", "alerts", "heatwave", "cyclone"}),
         "climate": ("get_climate_normal", {"usual", "normal", "normally", "rainfall", "climate"})}


@dataclass
class Turn:
    transcript: str
    agent: str
    tool_calls: List[str]
    reply: str
    vad_ms: float
    stt_ms: float
    llm_ms: float
    tts_ms: float
    net_ms: float
    error: Optional[str] = None
    handoff: bool = False

    @property
    def total_ms(self) -> float:
        return self.vad_ms + self.stt_ms + self.llm_ms + self.tts_ms + self.net_ms


@dataclass
class MockSession:
    agent: str = "general"
    memory: Dict[str, str] = field(default_factory=dict)
    history: List[str] = field(default_factory=list)


class MockVoiceAgent:
    """Deterministic stand-in for a STT -> router -> specialist agent -> TTS voice system."""

    def __init__(self, seed: int = 1234, snr_db: Optional[float] = None, active_sessions: int = 1,
                 capacity: int = 16):
        self.rng = random.Random(seed)
        self.snr_db = snr_db
        self.load = 1.0 + 0.05 * max(0, active_sessions - 4)
        self.over = max(0, active_sessions - capacity)
        self.capacity = capacity

    # -- noise model --------------------------------------------------------- #
    def word_error_prob(self) -> float:
        base = 0.03
        if self.snr_db is None:
            return base
        return min(0.9, base + 0.25 * 10 ** (-self.snr_db / 20.0))

    def false_barge_in_prob(self) -> float:
        if self.snr_db is None:
            return 0.005
        return min(0.6, 0.005 + 0.12 * 10 ** (-(self.snr_db - 3) / 15.0) / 4)

    def _g(self, mu: float, sd: float) -> float:
        v = max(mu * 0.4, self.rng.gauss(mu, sd)) * self.load
        return v * 1.8 if self.rng.random() < 0.02 else v  # occasional slow turn

    # -- speech recognition ---------------------------------------------------- #
    def transcribe(self, text: str) -> str:
        p, out = self.word_error_prob(), []
        for w in text.split():
            r = self.rng.random()
            if r < p * 0.5:
                out.append(self.rng.choice(["uh", "the", "a", "and"]))   # substitution
            elif r < p * 0.8:
                continue                                                  # deletion
            elif r < p:
                out += [w, self.rng.choice(["uh", "the", "um"])]          # insertion
            else:
                out.append(w)
        return " ".join(out)

    # -- routing + tools ------------------------------------------------------- #
    @staticmethod
    def route(transcript: str, current: str) -> str:
        ws = set(_words(transcript))
        scores = {a: len(ws & kw) for a, kw in ROUTES.items()}
        best = max(scores, key=lambda a: scores[a])
        if scores[best] > 0:
            return best
        if {"hours", "hello", "thank", "thanks", "help"} & ws:
            return "general"
        return current  # no signal -> stay with the current agent (context retention)

    def respond(self, text: str, session: Optional[MockSession] = None) -> Turn:
        session = session if session is not None else MockSession()
        if self.over and self.rng.random() < min(0.9, 0.08 * self.over):
            return Turn("", session.agent, [], "", 0, 0, 0, 0, 0, error="overloaded: session rejected")
        vad, stt = self._g(110, 15), self._g(140, 30)
        transcript = self.transcribe(text)
        prev = session.agent
        agent = self.route(transcript, prev)
        session.agent = agent
        handoff = agent != prev
        llm = self._g(230, 50) + (45.0 * self.load if handoff else 0.0)   # routing hop costs extra
        tts, net = self._g(110, 25), self._g(20, 5)
        ws = set(_words(transcript))
        tools: List[str] = []
        if agent in TOOLS and ws & TOOLS[agent][1]:
            tools.append(TOOLS[agent][0])
            llm += 60 * self.load                                           # tool round-trip
        m = re.search(r"(?:order number|station code) is (\d+)", transcript.lower())
        if m:
            session.memory["session_code"] = m.group(1)
        reply = f"[{agent}] I can help with that."
        asks_code = ("again" in transcript.lower() or "what" in ws) and bool({"order", "station"} & ws)
        if asks_code:
            code = session.memory.get("session_code", "unknown")
            reply = f"[{agent}] Your code is {code}."
        session.history.append(transcript)
        return Turn(transcript, agent, tools, reply, vad, stt, llm, tts, net, handoff=handoff)


# --------------------------------------------------------------------------- #
# Live WebSocket session (shared)
# --------------------------------------------------------------------------- #
class LiveSession:
    """Async WebSocket client. Usage: ``async with LiveSession(url) as s: turn = await s.speak(pcm)``."""

    def __init__(self, url: str, api_key: Optional[str] = None, timeout: float = 15.0, realtime: bool = True):
        self.url, self.api_key, self.timeout, self.realtime = url, api_key, timeout, realtime
        self.ws: Any = None
        self.events: List[Tuple[float, Dict[str, Any]]] = []

    async def __aenter__(self) -> "LiveSession":
        try:
            import websockets  # type: ignore
        except ImportError:
            raise SystemExit("Live mode needs the websockets package: pip install websockets")
        headers = {"Authorization": f"Bearer {self.api_key}"} if self.api_key else None
        try:
            self.ws = await websockets.connect(self.url, additional_headers=headers, max_size=None)
        except TypeError:  # websockets < 14
            self.ws = await websockets.connect(self.url, extra_headers=headers, max_size=None)
        return self

    async def __aexit__(self, *exc: Any) -> None:
        if self.ws is not None:
            await self.ws.close()

    async def _collect(self, stop_on: Tuple[str, ...], stop_after_audio: bool, timeout: float,
                       t_ref: List[float]) -> Dict[str, Any]:
        """Receive until one of ``stop_on`` events arrives. Returns timestamps relative to perf_counter."""
        out: Dict[str, Any] = {"events": [], "first_audio": None, "audio_bytes": 0, "last_audio": None}
        end = time.perf_counter() + timeout
        while time.perf_counter() < end:
            try:
                msg = await asyncio.wait_for(self.ws.recv(), timeout=max(0.05, end - time.perf_counter()))
            except asyncio.TimeoutError:
                break
            now = time.perf_counter()
            if isinstance(msg, (bytes, bytearray)):
                if out["first_audio"] is None:
                    out["first_audio"] = now
                out["audio_bytes"] += len(msg)
                out["last_audio"] = now
                if stop_after_audio:
                    break
                continue
            try:
                ev = json.loads(msg)
            except ValueError:
                continue
            ev["_t"] = now
            out["events"].append(ev)
            if ev.get("type") in stop_on:
                break
        return out

    async def send_pcm(self, pcm: bytes, frame_ms: int = 20, realtime: Optional[bool] = None) -> float:
        """Stream PCM in ``frame_ms`` frames (paced in real time). Returns perf_counter() when the last frame left."""
        realtime = self.realtime if realtime is None else realtime
        step = SAMPLE_RATE * 2 * frame_ms // 1000
        t0 = time.perf_counter()
        for i in range(0, len(pcm), step):
            await self.ws.send(pcm[i:i + step])
            if realtime:
                target = t0 + (i + step) / (SAMPLE_RATE * 2)
                await asyncio.sleep(max(0.0, target - time.perf_counter()))
        return time.perf_counter()

    async def speak(self, pcm: bytes, tail_ms: int = 800, wait_full_turn: bool = True) -> Dict[str, Any]:
        """Send one utterance (+ trailing silence) and measure turnaround to first audio byte."""
        await self.send_pcm(pcm)
        t_end = time.perf_counter()
        await self.send_pcm(b"\x00\x00" * (SAMPLE_RATE * tail_ms // 1000))
        got = await self._collect(("turn_end",) if wait_full_turn else (), not wait_full_turn, self.timeout, [t_end])
        return self.summarize(got, t_end)

    async def say_text(self, text: str, wait: float = 15.0) -> Dict[str, Any]:
        t0 = time.perf_counter()
        await self.ws.send(json.dumps({"type": "user_text", "text": text}))
        got = await self._collect(("turn_end",), False, wait, [t0])
        return self.summarize(got, t0)

    @staticmethod
    def summarize(got: Dict[str, Any], t_end: float) -> Dict[str, Any]:
        ev = got["events"]

        def first(kind: str, pred: Any = None) -> Optional[float]:
            for e in ev:
                if e.get("type") == kind and (pred is None or pred(e)):
                    return e["_t"]
            return None

        t_vad = first("vad_end")
        t_stt = first("transcript", lambda e: e.get("final", True) and e.get("role", "user") == "user")
        t_llm = first("llm_first_token")
        t_audio = got["first_audio"]
        transcript = next((e.get("text", "") for e in ev if e.get("type") == "transcript"
                           and e.get("role", "user") == "user"), "")
        agent = next((e.get("name") or e.get("agent") for e in reversed(ev) if e.get("type") == "agent"), None)
        tools = [e.get("name") for e in ev if e.get("type") == "tool_call"]
        reply = next((e.get("text", "") for e in ev if e.get("type") == "transcript" and e.get("role") == "assistant"), "")
        stages: Dict[str, Optional[float]] = {}
        prev = t_end
        for key, t in (("vad", t_vad), ("stt", t_stt), ("llm", t_llm), ("tts", t_audio)):
            if t is not None:
                stages[key] = max(0.0, (t - prev) * 1000.0)
                prev = t
        return {"turnaround_ms": (t_audio - t_end) * 1000.0 if t_audio else None, "stages": stages,
                "transcript": transcript, "agent": agent, "tools": tools, "reply": reply,
                "audio_bytes": got["audio_bytes"], "events": ev, "got": got, "t_end": t_end}


# --------------------------------------------------------------------------- #
# Benchmark
# --------------------------------------------------------------------------- #
def load_audio_bank(audio_dir: Path) -> Dict[str, bytes]:
    bank = {}
    for uid, _, _ in UTTERANCES:
        p = audio_dir / f"{uid}.wav"
        if p.is_file():
            bank[uid] = read_wav_pcm16(p)
    return bank


async def run_live(args: argparse.Namespace) -> Tuple[List[Dict[str, Any]], List[str]]:
    notes: List[str] = []
    bank = load_audio_bank(Path(args.audio_dir)) if args.audio_dir else {}
    if not bank:
        notes.append("No WAV files found in --audio-dir: using synthetic tone 'speech' (not intelligible, WER is not meaningful). "
                     "Run sample_audio/generate_samples.py --engine espeak (or add real recordings).")
    rows: List[Dict[str, Any]] = []
    sem = asyncio.Semaphore(max(1, args.concurrency))

    async def one(i: int) -> None:
        uid, text, agent = UTTERANCES[i % len(UTTERANCES)]
        pcm = bank.get(uid) or synth_speech_like(text)
        async with sem:
            try:
                async with LiveSession(args.url, args.api_key, args.timeout, not args.no_realtime) as s:
                    res = await s.speak(pcm)
                res.pop("events"), res.pop("got")
                rows.append({"id": uid, "ref": text, "expected_agent": agent, **res})
            except Exception as exc:  # network failures are data, not crashes
                rows.append({"id": uid, "ref": text, "expected_agent": agent, "error": f"{type(exc).__name__}: {exc}",
                             "turnaround_ms": None, "stages": {}, "transcript": "", "agent": None})

    await asyncio.gather(*[one(i) for i in range(args.iterations)])
    return rows, notes


def run_mock(args: argparse.Namespace) -> Tuple[List[Dict[str, Any]], List[str]]:
    agent = MockVoiceAgent(args.seed, active_sessions=args.concurrency)
    rows = []
    for i in range(args.iterations):
        uid, text, expected = UTTERANCES[i % len(UTTERANCES)]
        t = agent.respond(text, MockSession())
        rows.append({"id": uid, "ref": text, "expected_agent": expected, "turnaround_ms": t.total_ms if not t.error else None,
                     "stages": {"vad": t.vad_ms, "stt": t.stt_ms, "llm": t.llm_ms, "tts": t.tts_ms + t.net_ms},
                     "transcript": t.transcript, "agent": t.agent, "error": t.error})
    return rows, ["Mock mode: virtual-time simulation of VAD -> STT -> LLM -> TTS (no real audio is processed)."]


def run(args: argparse.Namespace) -> Dict[str, Any]:
    live = bool(args.live) or (bool(args.url) and not args.mock and _ws_reachable(args.url))
    if not live and not args.mock:
        print("[bench] voice WebSocket not reachable -> falling back to MOCK mode "
              "(use --live to force live mode, --mock to silence this)", file=sys.stderr)
    mode = "live" if live else "mock"
    rows, notes = asyncio.run(run_live(args)) if live else run_mock(args)

    ok = [r for r in rows if r.get("turnaround_ms") is not None]
    errors = len(rows) - len(ok)
    lat = [r["turnaround_ms"] for r in ok]
    stats = latency_stats(lat)
    stage_names = ["vad", "stt", "llm", "tts"]
    stage_stats = {s: latency_stats([r["stages"][s] for r in ok if r["stages"].get(s) is not None]) for s in stage_names}
    wers = [wer(r["ref"], r["transcript"]) for r in ok if r.get("transcript") is not None]
    mean_wer = 100.0 * sum(wers) / len(wers) if wers else None
    under = 100.0 * sum(1 for v in lat if v < TARGET_MS) / len(lat) if lat else 0.0
    dur = sum(lat) / 1000.0 / max(1, args.concurrency) if lat else 0.0  # busy time / parallel sessions
    if errors:
        notes.append(f"{errors} turn(s) failed; first error: {next(r['error'] for r in rows if r.get('error'))}")

    if not args.quiet:
        print("\nStage breakdown (ms)")
        print(format_table(["stage", "p50", "p95", "p99"],
                           [[s, stage_stats[s]["p50"], stage_stats[s]["p95"], stage_stats[s]["p99"]] for s in stage_names]))
    checks = [
        check(f"turnaround p50 (< {TARGET_MS:.0f} ms target)", stats["p50"], "<=", args.target_ms, "ms"),
        check("turnaround p95", stats["p95"], "<=", args.p95_ms, "ms"),
        check("turns under target", under, ">=", args.min_under_target_pct, "%"),
        check("word error rate", mean_wer, "<=", args.max_wer_pct, "%"),
        check("failed turns", errors, "==", 0),
    ]
    result = make_result(
        DOMAIN, TEST_NAME, latencies_ms=lat, throughput=len(ok) / dur if dur else 0.0, throughput_unit="turns/s",
        mode=mode, checks=checks, notes=notes,
        metrics={"turns": len(rows), "failed": errors, "wer_pct": mean_wer, "pct_under_800ms": under,
                 "stage_p50_ms": {s: stage_stats[s]["p50"] for s in stage_names},
                 "stage_p95_ms": {s: stage_stats[s]["p95"] for s in stage_names}},
        params={"url": args.url if mode == "live" else "mock", "iterations": args.iterations,
                "concurrency": args.concurrency, "target_ms": args.target_ms},
    )
    return report(result, args.output, args.quiet)


def _ws_reachable(url: str) -> bool:
    import socket
    from urllib.parse import urlparse
    u = urlparse(url)
    try:
        with socket.create_connection((u.hostname or "localhost", u.port or (443 if u.scheme == "wss" else 80)), timeout=1.5):
            return True
    except OSError:
        return False


def add_voice_args(ap: argparse.ArgumentParser, **kw: Any) -> None:
    add_common_args(ap, url_env="VOICE_WS_URL", default_url="ws://localhost:8765/voice", **kw)
    ap.add_argument("--api-key", default=os.environ.get("VOICE_API_KEY"), help="Bearer token sent on connect (env: VOICE_API_KEY)")
    ap.add_argument("--audio-dir", default=os.environ.get("VOICE_AUDIO_DIR") or str(HERE / "sample_audio"),
                    help="Folder with <utterance_id>.wav files (default: sample_audio/)")
    ap.add_argument("--timeout", type=float, default=15.0, help="Seconds to wait for a response per turn")
    ap.add_argument("--no-realtime", action="store_true",
                    help="Live: stream audio as fast as possible instead of paced at real time (faster, but only valid "
                         "if your server's VAD does not depend on wall-clock timing)")


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Voice-to-voice latency: VAD -> STT -> LLM -> TTS first audio byte, plus WER.")
    add_voice_args(ap, default_concurrency=1, default_iterations=36)
    ap.add_argument("--target-ms", type=float, default=TARGET_MS, help="Pass threshold: p50 turnaround (default 800 ms)")
    ap.add_argument("--p95-ms", type=float, default=1000.0, help="Pass threshold: p95 turnaround (default 1000 ms)")
    ap.add_argument("--min-under-target-pct", type=float, default=80.0, help="Pass threshold: %% of turns < target (default 80)")
    ap.add_argument("--max-wer-pct", type=float, default=10.0, help="Pass threshold: mean WER %% (default 10)")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    return exit_code(run(build_parser().parse_args(argv)))


def test_wer():  # pragma: no cover
    assert wer("the cat sat", "the cat sat") == 0.0
    assert abs(wer("the cat sat down", "the cat sit") - 0.5) < 1e-9


def test_smoke_mock(tmp_path):  # pragma: no cover
    res = run(build_parser().parse_args(["--mock", "--iterations", "12", "--output", str(tmp_path), "--quiet"]))
    assert res["metrics"]["turns"] == 12


if __name__ == "__main__":
    sys.exit(main())
