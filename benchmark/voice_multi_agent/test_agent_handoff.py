#!/usr/bin/env python3
"""
Multi-agent handoff benchmark: routing accuracy, context retention and tool-call execution.

Each scenario is a multi-turn conversation. For every turn the expected specialist agent, the expected tool
calls and (optionally) a fact that must appear in the reply are known, so everything is graded automatically.

Metrics
  * Agent routing accuracy (%)        - turns answered by the expected agent
  * Handoff accuracy (%)              - turns where the agent *changed* and the new agent was the expected one
  * Tool-call accuracy (%)            - exact match of the set of tools executed on the turn
  * Context retention (%)             - facts given earlier (e.g. an order number) recalled after a handoff
  * Handoff latency overhead (ms)     - extra turnaround on handoff turns vs. non-handoff turns

Input modes (live): text (default; isolates routing from STT) or --audio (uses sample_audio/*.wav via the full voice path).

Run:
    python test_agent_handoff.py --mock
    python test_agent_handoff.py --url ws://localhost:8765/voice --iterations 20
    python test_agent_handoff.py --url ws://localhost:8765/voice --audio
"""
from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from logger import check, exit_code, format_table, make_result, report  # noqa: E402
from test_voice_to_voice_latency import (LiveSession, MockSession, MockVoiceAgent,  # noqa: E402
                                         _ws_reachable, add_voice_args, synth_speech_like)

DOMAIN = "voice_multi_agent"
TEST_NAME = "agent_handoff"

SCENARIOS: List[Dict[str, Any]] = [
    {"id": "forecast_to_alert", "turns": [
        {"say": "Will it rain in Hyderabad tomorrow", "agent": "forecast", "tools": ["get_forecast"]},
        {"say": "My station code is 4821", "agent": "forecast", "tools": []},
        {"say": "Is there a heatwave warning for my district", "agent": "alert", "tools": ["get_alerts"]},
        {"say": "What was my station code again", "agent": "alert", "tools": [], "reply_has": "4821"},
    ]},
    {"id": "climate_to_forecast", "turns": [
        {"say": "What was the usual October rainfall in Vizag", "agent": "climate", "tools": ["get_climate_normal"]},
        {"say": "My station code is 9077", "agent": "climate", "tools": []},
        {"say": "What is the maximum temperature in Chennai today", "agent": "forecast", "tools": ["get_forecast"]},
        {"say": "What was my station code again", "agent": "forecast", "tools": [], "reply_has": "9077"},
    ]},
    {"id": "alert_to_explain", "turns": [
        {"say": "Check if there is any cyclone alert in Visakhapatnam", "agent": "alert", "tools": ["get_alerts"]},
        {"say": "Explain what a yellow alert means", "agent": "explain", "tools": []},
        {"say": "Thank you that is all for today", "agent": "general", "tools": []},
    ]},
    {"id": "general_to_forecast", "turns": [
        {"say": "Hello can you help me with something", "agent": "general", "tools": []},
        {"say": "What is the wind speed and humidity in Mumbai", "agent": "forecast", "tools": ["get_forecast"]},
        {"say": "My station code is 1234", "agent": "forecast", "tools": []},
        {"say": "Are there any cyclone warnings active right now", "agent": "alert", "tools": ["get_alerts"]},
        {"say": "What was my station code again", "agent": "alert", "tools": [], "reply_has": "1234"},
    ]},
]


def _mock_play(scn: Dict[str, Any], agent: MockVoiceAgent) -> List[Dict[str, Any]]:
    sess, out = MockSession(), []
    for turn in scn["turns"]:
        t = agent.respond(turn["say"], sess)
        out.append({"agent": t.agent, "tools": t.tool_calls, "reply": t.reply, "ms": t.total_ms,
                    "handoff": t.handoff, "error": t.error})
    return out


async def _live_play(scn: Dict[str, Any], args: argparse.Namespace) -> List[Dict[str, Any]]:
    out: List[Dict[str, Any]] = []
    prev_agent: Optional[str] = None
    try:
        async with LiveSession(args.url, args.api_key, args.timeout, not args.no_realtime) as s:
            for turn in scn["turns"]:
                if args.audio:
                    r = await s.speak(synth_speech_like(turn["say"]))
                else:
                    r = await s.say_text(turn["say"], args.timeout)
                agent = r["agent"]
                out.append({"agent": agent, "tools": [t for t in r["tools"] if t], "reply": r["reply"],
                            "ms": r["turnaround_ms"] or 0.0, "handoff": prev_agent is not None and agent != prev_agent,
                            "error": None if agent else "no agent event received"})
                prev_agent = agent
    except Exception as exc:
        while len(out) < len(scn["turns"]):
            out.append({"agent": None, "tools": [], "reply": "", "ms": 0.0, "handoff": False,
                        "error": f"{type(exc).__name__}: {exc}"})
    return out


def run(args: argparse.Namespace) -> Dict[str, Any]:
    live = bool(args.live) or (not args.mock and _ws_reachable(args.url))
    if not live and not args.mock:
        print("[bench] voice WebSocket not reachable -> falling back to MOCK mode", file=sys.stderr)
    mode = "live" if live else "mock"
    notes = [] if live else ["Mock mode: simulated router/agents/tools with ~3% STT word errors."]

    rounds = max(1, args.iterations)
    played: List[Dict[str, Any]] = []   # flat list of per-turn records with expectations
    agent_sim = MockVoiceAgent(args.seed, active_sessions=args.concurrency)
    for r in range(rounds):
        for scn in SCENARIOS:
            res = asyncio.run(_live_play(scn, args)) if live else _mock_play(scn, agent_sim)
            for turn, got in zip(scn["turns"], res):
                played.append({"scenario": scn["id"], "say": turn["say"], "exp_agent": turn["agent"],
                               "exp_tools": sorted(turn["tools"]), "reply_has": turn.get("reply_has"), **got})

    total = len(played)
    errors = sum(1 for p in played if p["error"])
    route_ok = sum(1 for p in played if p["agent"] == p["exp_agent"])
    tool_ok = sum(1 for p in played if sorted(p["tools"]) == p["exp_tools"])
    hand_exp = [p for p in played if p["exp_agent"] != _prev_expected(played, p)]
    hand_ok = sum(1 for p in hand_exp if p["agent"] == p["exp_agent"])
    ctx = [p for p in played if p["reply_has"]]
    ctx_ok = sum(1 for p in ctx if p["reply_has"] in (p["reply"] or ""))
    tp = sum(len(set(p["tools"]) & set(p["exp_tools"])) for p in played)
    tool_calls = sum(len(p["tools"]) for p in played)
    tool_expected = sum(len(p["exp_tools"]) for p in played)

    pct = lambda n, d: 100.0 * n / d if d else 100.0  # noqa: E731
    route_acc, tool_acc, ctx_acc = pct(route_ok, total), pct(tool_ok, total), pct(ctx_ok, len(ctx))
    hand_acc = pct(hand_ok, len(hand_exp))
    hand_ms = [p["ms"] for p in played if p["handoff"] and p["ms"]]
    base_ms = [p["ms"] for p in played if not p["handoff"] and p["ms"]]
    overhead = (sum(hand_ms) / len(hand_ms) - sum(base_ms) / len(base_ms)) if hand_ms and base_ms else None
    lat = [p["ms"] for p in played if p["ms"]]

    per_scn = {}
    for scn in SCENARIOS:
        ps = [p for p in played if p["scenario"] == scn["id"]]
        per_scn[scn["id"]] = {"routing_pct": pct(sum(p["agent"] == p["exp_agent"] for p in ps), len(ps)),
                              "tools_pct": pct(sum(sorted(p["tools"]) == p["exp_tools"] for p in ps), len(ps))}
    if not args.quiet:
        print("\nPer-scenario accuracy")
        print(format_table(["scenario", "routing %", "tool-call %"],
                           [[k, f"{v['routing_pct']:.1f}", f"{v['tools_pct']:.1f}"] for k, v in per_scn.items()]))
        misses = [p for p in played if p["agent"] != p["exp_agent"]][:5]
        for m in misses:
            print(f"  misroute: {m['say']!r} -> {m['agent']} (expected {m['exp_agent']})")

    checks = [
        check("agent routing accuracy", route_acc, ">=", args.min_routing_pct, "%"),
        check("handoff accuracy", hand_acc, ">=", args.min_routing_pct, "%"),
        check("tool-call accuracy", tool_acc, ">=", args.min_tool_pct, "%"),
        check("context retention", ctx_acc, ">=", args.min_context_pct, "%"),
        check("failed turns", errors, "==", 0),
    ]
    result = make_result(
        DOMAIN, TEST_NAME, latencies_ms=lat, throughput=None, mode=mode, checks=checks, notes=notes,
        metrics={"turns": total, "scenarios": len(SCENARIOS), "rounds": rounds, "routing_accuracy_pct": route_acc,
                 "handoff_accuracy_pct": hand_acc, "tool_call_accuracy_pct": tool_acc,
                 "tool_precision_pct": pct(tp, tool_calls), "tool_recall_pct": pct(tp, tool_expected),
                 "context_retention_pct": ctx_acc, "handoff_latency_overhead_ms": overhead,
                 "failed_turns": errors, "per_scenario": per_scn},
        params={"url": args.url if live else "mock", "rounds": rounds, "input": "audio" if args.audio else "text"},
    )
    return report(result, args.output, args.quiet)


def _prev_expected(played: List[Dict[str, Any]], p: Dict[str, Any]) -> Optional[str]:
    """Expected agent of the previous turn in the same scenario round (None for the first turn)."""
    idx = played.index(p)
    if idx == 0 or played[idx - 1]["scenario"] != p["scenario"] or p["say"] == _first_say(p["scenario"]):
        return None
    return played[idx - 1]["exp_agent"]


def _first_say(scenario_id: str) -> str:
    return next(s["turns"][0]["say"] for s in SCENARIOS if s["id"] == scenario_id)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Multi-agent routing accuracy, context retention and tool-call execution.")
    add_voice_args(ap, default_concurrency=1, default_iterations=5)
    ap.add_argument("--audio", action="store_true", help="Live: send audio (full STT path) instead of text turns")
    ap.add_argument("--min-routing-pct", type=float, default=90.0, help="Pass threshold: routing accuracy (default 90)")
    ap.add_argument("--min-tool-pct", type=float, default=90.0, help="Pass threshold: tool-call accuracy (default 90)")
    ap.add_argument("--min-context-pct", type=float, default=90.0, help="Pass threshold: context retention (default 90)")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    return exit_code(run(build_parser().parse_args(argv)))


def test_smoke_mock(tmp_path):  # pragma: no cover
    res = run(build_parser().parse_args(["--mock", "--iterations", "2", "--output", str(tmp_path), "--quiet"]))
    assert res["metrics"]["turns"] == 2 * sum(len(s["turns"]) for s in SCENARIOS)


if __name__ == "__main__":
    sys.exit(main())
