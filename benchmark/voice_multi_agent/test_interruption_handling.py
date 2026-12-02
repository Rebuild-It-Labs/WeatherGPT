#!/usr/bin/env python3
"""
Interruption handling: user barge-in, background noise and multi-turn concurrency.

Phase 1 - barge-in:     the user starts speaking while the agent is talking. Measures
                          * cancel_ms    time from user speech onset until agent audio stops   (target <= 300 ms)
                          * recovery_ms  time from the end of the interrupting utterance to the agent's NEW first audio
                                         byte                                                   (p95 <= 1000 ms)
                          * stale audio  agent audio still played after cancellation (ms)       (target <= 150 ms)
Phase 2 - noise:        WER per SNR level (clean / 20 / 10 / 5 / 0 dB) plus the false barge-in rate when only
                        background noise (no speech) is present while the agent talks.
Phase 3 - concurrency:  N simultaneous sessions x multi-turn conversations; turnaround p95, failed turns,
                        and context bleed between sessions (each session must only recall its own order number).

Run:
    python test_interruption_handling.py --mock
    python test_interruption_handling.py --mock --concurrency 32          # watch the system saturate
    python test_interruption_handling.py --url ws://localhost:8765/voice --iterations 20 --concurrency 8
"""
from __future__ import annotations

import argparse
import asyncio
import random
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from logger import check, exit_code, format_table, latency_stats, make_result, report  # noqa: E402
from test_voice_to_voice_latency import (SAMPLE_RATE, UTTERANCES, LiveSession, MockSession,  # noqa: E402
                                         MockVoiceAgent, _ws_reachable, add_voice_args, load_audio_bank,
                                         mix_noise, synth_speech_like, wer)

DOMAIN = "voice_multi_agent"
TEST_NAME = "interruption_handling"
SNR_LEVELS: List[Optional[float]] = [None, 20.0, 10.0, 5.0, 0.0]   # None = clean
AGENT_SPEECH_MS = 3500.0                                           # length of the agent answer that gets interrupted


def snr_label(s: Optional[float]) -> str:
    return "clean" if s is None else f"{s:g} dB"


# --------------------------------------------------------------------------- #
# Mock implementations (virtual time)
# --------------------------------------------------------------------------- #
def mock_barge_in(args: argparse.Namespace) -> List[Dict[str, Any]]:
    rng = random.Random(args.seed)
    agent = MockVoiceAgent(args.seed, active_sessions=1)   # barge-in is measured on one unloaded session
    rows = []
    for i in range(args.iterations):
        _, text, _ = UTTERANCES[i % len(UTTERANCES)]
        onset = rng.uniform(400, AGENT_SPEECH_MS - 500)                # when the user interrupts
        cancel = max(20.0, rng.gauss(70, 20)) * agent.load             # VAD detects speech -> TTS cancelled
        stale = max(0.0, rng.gauss(40, 25))                            # audio already buffered downstream
        t = agent.respond(text, MockSession())
        rows.append({"onset_ms": onset, "cancel_ms": cancel, "stale_audio_ms": stale,
                     "recovery_ms": t.total_ms if not t.error else None, "error": t.error})
    return rows


def mock_noise(args: argparse.Namespace) -> List[Dict[str, Any]]:
    rows = []
    n_speech = max(len(UTTERANCES), args.iterations)
    for snr in SNR_LEVELS:
        agent = MockVoiceAgent(args.seed, snr_db=snr)
        wers = []
        for i in range(n_speech):
            _, text, _ = UTTERANCES[i % len(UTTERANCES)]
            wers.append(wer(text, agent.respond(text, MockSession()).transcript))
        trials = max(200, args.iterations * 4)
        false_hits = sum(1 for _ in range(trials) if agent.rng.random() < agent.false_barge_in_prob())
        rows.append({"snr": snr, "wer_pct": 100.0 * sum(wers) / len(wers), "false_barge_in_pct": 100.0 * false_hits / trials,
                     "n": n_speech, "trials": trials})
    return rows


def mock_concurrency(args: argparse.Namespace) -> Dict[str, Any]:
    n = max(1, args.concurrency)
    agent = MockVoiceAgent(args.seed, active_sessions=n)
    lat: List[float] = []
    failed = bleed = miss = turns = total_sessions = 0
    script = ["Hello can you help me with something", "My order number is {sec}",
              "I was charged twice on my invoice", "What was my order number again"]
    for rnd in range(args.rounds):
        sessions = [MockSession() for _ in range(n)]
        secrets = [str(1000 + rnd * n + k) for k in range(n)]
        total_sessions += n
        for turn_idx, tpl in enumerate(script):
            for k, sess in enumerate(sessions):
                turns += 1
                t = agent.respond(tpl.format(sec=secrets[k]), sess)
                if t.error:
                    failed += 1
                    continue
                lat.append(t.total_ms)
                if turn_idx == len(script) - 1:
                    if any(o in t.reply for j, o in enumerate(secrets) if j != k):
                        bleed += 1            # another session's data leaked into this reply
                    elif secrets[k] not in t.reply:
                        miss += 1             # own fact not recalled (e.g. STT dropped the digits)
    return {"latencies": lat, "failed": failed, "bleed": bleed, "miss": miss, "turns": turns,
            "sessions": n, "total_sessions": total_sessions}


# --------------------------------------------------------------------------- #
# Live implementations (WebSocket)
# --------------------------------------------------------------------------- #
async def live_barge_in(args: argparse.Namespace) -> List[Dict[str, Any]]:
    """Ask a long question, wait for agent audio, then speak over it and watch for cancellation."""
    bank = load_audio_bank(Path(args.audio_dir)) if args.audio_dir else {}
    rows: List[Dict[str, Any]] = []
    for i in range(args.iterations):
        uid, text, _ = UTTERANCES[i % len(UTTERANCES)]
        q = bank.get(uid) or synth_speech_like(text)
        interrupt = bank.get("general_hello") or synth_speech_like("wait stop I have a different question")
        try:
            async with LiveSession(args.url, args.api_key, args.timeout, not args.no_realtime) as s:
                await s.send_pcm(q)
                await s.send_pcm(b"\x00\x00" * (SAMPLE_RATE * 800 // 1000))
                first = await s._collect((), True, args.timeout, [0.0])       # wait for the agent to start talking
                if first["first_audio"] is None:
                    raise RuntimeError("agent never started speaking")
                await asyncio.sleep(0.6)                                       # let the agent talk a little
                t_onset = time.perf_counter()
                sender = asyncio.create_task(s.send_pcm(interrupt))
                last_audio, cancelled_at, stale = t_onset, None, 0
                end = t_onset + 3.0
                while time.perf_counter() < end and cancelled_at is None:
                    try:
                        msg = await asyncio.wait_for(s.ws.recv(), timeout=0.25)
                    except asyncio.TimeoutError:
                        cancelled_at = last_audio                              # audio stream went quiet
                        break
                    now = time.perf_counter()
                    if isinstance(msg, (bytes, bytearray)):
                        last_audio, stale = now, stale + len(msg)
                    elif b"tts_cancelled" in (msg if isinstance(msg, bytes) else msg.encode()):
                        cancelled_at = now
                t_end = await sender
                await s.send_pcm(b"\x00\x00" * (SAMPLE_RATE * 800 // 1000))
                nxt = await s._collect(("turn_end",), True, args.timeout, [t_end])
                rows.append({"cancel_ms": ((cancelled_at or last_audio) - t_onset) * 1000.0,
                             "stale_audio_ms": stale / 2 / SAMPLE_RATE * 1000.0 if cancelled_at else None,
                             "recovery_ms": (nxt["first_audio"] - t_end) * 1000.0 if nxt["first_audio"] else None,
                             "error": None})
        except Exception as exc:
            rows.append({"cancel_ms": None, "stale_audio_ms": None, "recovery_ms": None,
                         "error": f"{type(exc).__name__}: {exc}"})
    return rows


async def live_noise(args: argparse.Namespace) -> List[Dict[str, Any]]:
    bank = load_audio_bank(Path(args.audio_dir)) if args.audio_dir else {}
    rows = []
    for snr in SNR_LEVELS:
        wers, n = [], max(len(UTTERANCES), min(args.iterations, 24))
        for i in range(n):
            uid, text, _ = UTTERANCES[i % len(UTTERANCES)]
            pcm = bank.get(uid) or synth_speech_like(text)
            if snr is not None:
                pcm = mix_noise(pcm, snr, args.seed + i)
            try:
                async with LiveSession(args.url, args.api_key, args.timeout, not args.no_realtime) as s:
                    r = await s.speak(pcm)
                wers.append(wer(text, r["transcript"]))
            except Exception:
                wers.append(1.0)
        false_hits, trials = 0, 8
        for k in range(trials):   # noise only, while the agent is speaking
            try:
                async with LiveSession(args.url, args.api_key, args.timeout, not args.no_realtime) as s:
                    await s.ws.send('{"type":"user_text","text":"Please explain your pricing plans in detail"}')
                    first = await s._collect((), True, args.timeout, [0.0])
                    if first["first_audio"] is None:
                        continue
                    noise = mix_noise(b"\x00\x00" * SAMPLE_RATE, 5.0 if snr is None else snr, args.seed + k)
                    await s.send_pcm(noise)
                    got = await s._collect(("turn_end",), False, 0.8, [0.0])
                    false_hits += any(e.get("type") == "tts_cancelled" for e in got["events"])
            except Exception:
                pass
        rows.append({"snr": snr, "wer_pct": 100.0 * sum(wers) / len(wers), "false_barge_in_pct": 100.0 * false_hits / trials,
                     "n": n, "trials": trials})
    return rows


async def live_concurrency(args: argparse.Namespace) -> Dict[str, Any]:
    n = max(1, args.concurrency)
    script = ["Hello can you help me with something", "My order number is {sec}",
              "I was charged twice on my invoice", "What was my order number again"]
    lat: List[float] = []
    stats = {"failed": 0, "bleed": 0, "miss": 0, "turns": 0}

    async def session(k: int, base: int) -> None:
        sec = str(1000 + base + k)
        try:
            async with LiveSession(args.url, args.api_key, args.timeout, not args.no_realtime) as s:
                for idx, tpl in enumerate(script):
                    stats["turns"] += 1
                    r = await s.say_text(tpl.format(sec=sec), args.timeout)
                    if r["turnaround_ms"] is None:
                        stats["failed"] += 1
                        continue
                    lat.append(r["turnaround_ms"])
                    if idx == len(script) - 1:
                        if any(str(1000 + base + j) in r["reply"] for j in range(n) if j != k):
                            stats["bleed"] += 1
                        elif sec not in r["reply"]:
                            stats["miss"] += 1
        except Exception:
            stats["failed"] += len(script)
            stats["turns"] += len(script)

    for rnd in range(args.rounds):
        await asyncio.gather(*[session(k, rnd * n) for k in range(n)])
    return {"latencies": lat, "sessions": n, "total_sessions": n * args.rounds, **stats}


# --------------------------------------------------------------------------- #
def run(args: argparse.Namespace) -> Dict[str, Any]:
    live = bool(args.live) or (not args.mock and _ws_reachable(args.url))
    if not live and not args.mock:
        print("[bench] voice WebSocket not reachable -> falling back to MOCK mode", file=sys.stderr)
    mode = "live" if live else "mock"
    notes = [] if live else ["Mock mode: virtual-time simulation; barge-in, noise and load behaviour come from a synthetic model."]
    if live:
        barge = asyncio.run(live_barge_in(args))
        noise = asyncio.run(live_noise(args))
        conc = asyncio.run(live_concurrency(args))
    else:
        barge, noise, conc = mock_barge_in(args), mock_noise(args), mock_concurrency(args)

    ok = [r for r in barge if r["recovery_ms"] is not None and r["cancel_ms"] is not None]
    cancel = latency_stats([r["cancel_ms"] for r in ok])
    recov = latency_stats([r["recovery_ms"] for r in ok])
    stale = latency_stats([r["stale_audio_ms"] for r in ok if r["stale_audio_ms"] is not None])
    barge_errors = len(barge) - len(ok)
    clean = next(r for r in noise if r["snr"] is None)
    noisy10 = next(r for r in noise if r["snr"] == 10.0)
    max_false = max(r["false_barge_in_pct"] for r in noise if r["snr"] is None or r["snr"] >= 10)
    conc_stats = latency_stats(conc["latencies"])
    fail_pct = 100.0 * conc["failed"] / conc["turns"] if conc["turns"] else 0.0

    if not args.quiet:
        print("\nNoise robustness")
        print(format_table(["SNR", "WER %", "false barge-in %", "speech n", "noise trials"],
                           [[snr_label(r["snr"]), f"{r['wer_pct']:.1f}", f"{r['false_barge_in_pct']:.1f}", r["n"], r["trials"]]
                            for r in noise]))
        print(f"\nConcurrency: {conc['sessions']} sessions x {args.rounds} rounds x 4 turns -> p95 {conc_stats['p95']} ms, "
              f"failed {conc['failed']}/{conc['turns']}, context bleed {conc['bleed']}, recall misses {conc['miss']}")

    checks = [
        check("barge-in cancel p95", cancel["p95"], "<=", args.max_cancel_ms, "ms"),
        check("barge-in recovery p95", recov["p95"], "<=", args.max_recovery_ms, "ms"),
        check("stale audio after cancel p95", stale["p95"], "<=", args.max_stale_ms, "ms"),
        check("barge-in failures", barge_errors, "==", 0),
        check("WER clean", clean["wer_pct"], "<=", args.max_wer_clean_pct, "%"),
        check("WER at 10 dB SNR", noisy10["wer_pct"], "<=", args.max_wer_noisy_pct, "%"),
        check("false barge-in (SNR >= 10 dB)", max_false, "<=", args.max_false_barge_pct, "%"),
        check(f"concurrent turnaround p95 ({conc['sessions']} sessions)", conc_stats["p95"], "<=", args.max_conc_p95_ms, "ms"),
        check("concurrent failed turns", fail_pct, "<=", 1.0, "%"),
        check("cross-session context bleed", conc["bleed"], "==", 0),
        check("own-context recall misses", 100.0 * conc["miss"] / max(1, conc["total_sessions"]), "<=", args.max_recall_miss_pct, "%"),
    ]
    result = make_result(
        DOMAIN, TEST_NAME, latencies_ms=[r["recovery_ms"] for r in ok], throughput=None, mode=mode, checks=checks, notes=notes,
        metrics={"barge_in_cancel_ms": {k: cancel[k] for k in ("p50", "p95", "p99")},
                 "barge_in_recovery_ms": {k: recov[k] for k in ("p50", "p95", "p99")},
                 "stale_audio_ms": {k: stale[k] for k in ("p50", "p95")},
                 "noise": {snr_label(r["snr"]): {"wer_pct": r["wer_pct"], "false_barge_in_pct": r["false_barge_in_pct"]} for r in noise},
                 "concurrency": {"sessions": conc["sessions"], "turns": conc["turns"], "rounds": args.rounds, "failed": conc["failed"],
                                 "context_bleed": conc["bleed"], "recall_misses": conc["miss"], "p50_ms": conc_stats["p50"], "p95_ms": conc_stats["p95"],
                                 "p99_ms": conc_stats["p99"]}},
        params={"url": args.url if live else "mock", "iterations": args.iterations, "concurrency": args.concurrency},
    )
    return report(result, args.output, args.quiet)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Barge-in recovery, background-noise robustness and multi-turn concurrency.")
    add_voice_args(ap, default_concurrency=8, default_iterations=30)
    ap.add_argument("--max-cancel-ms", type=float, default=300.0, help="Pass threshold: barge-in cancel p95 (default 300 ms)")
    ap.add_argument("--max-recovery-ms", type=float, default=1000.0, help="Pass threshold: recovery p95 (default 1000 ms; p50 target is 800 ms)")
    ap.add_argument("--max-stale-ms", type=float, default=150.0, help="Pass threshold: stale audio p95 (default 150 ms)")
    ap.add_argument("--max-wer-clean-pct", type=float, default=10.0, help="Pass threshold: clean WER (default 10 %%)")
    ap.add_argument("--max-wer-noisy-pct", type=float, default=25.0, help="Pass threshold: WER at 10 dB SNR (default 25 %%)")
    ap.add_argument("--max-false-barge-pct", type=float, default=5.0, help="Pass threshold: false barge-in rate (default 5 %%)")
    ap.add_argument("--max-recall-miss-pct", type=float, default=25.0, help="Pass threshold: sessions failing to recall their own fact (default 25 %%; depends on STT quality)")
    ap.add_argument("--rounds", type=int, default=3, help="Concurrency phase: repeat the N-session run this many times (default 3)")
    ap.add_argument("--max-conc-p95-ms", type=float, default=1200.0, help="Pass threshold: concurrent p95 (default 1200 ms)")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    return exit_code(run(build_parser().parse_args(argv)))


def test_smoke_mock(tmp_path):  # pragma: no cover
    res = run(build_parser().parse_args(["--mock", "--iterations", "6", "--concurrency", "4",
                                          "--output", str(tmp_path), "--quiet"]))
    assert res["metrics"]["concurrency"]["context_bleed"] == 0


if __name__ == "__main__":
    sys.exit(main())
