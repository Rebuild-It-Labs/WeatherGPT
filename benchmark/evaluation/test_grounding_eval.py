#!/usr/bin/env python3
"""
Initial WeatherGPT grounding evaluation (Evaluation Research Lead / M6).

Compares Systems A (Baseline LLM), B (Tool-Grounded), and C (Tool + RAG + Guardrails)
on unsupported numerical claims, numerical accuracy, fallback correctness, and intent accuracy.

Usage:
    python evaluation/test_grounding_eval.py --mock
    python evaluation/test_grounding_eval.py --url http://localhost:8787 --live
    pytest -q evaluation/
"""
from __future__ import annotations

import argparse
import json
import random
import re
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from logger import add_common_args, check, exit_code, make_result, report  # noqa: E402

DOMAIN = "llm_finetune"
TEST_NAME = "weathergpt_grounding_eval"
DEFAULT_DATASET = Path(__file__).resolve().parent / "weathergpt_eval_starter.jsonl"
FALLBACK_MARKERS = ("unavailable", "missing", "stale", "cannot verify", "no data", "not available", "unknown")


def extract_numbers(text: str) -> List[float]:
    cleaned = re.sub(r"\b\d{4}-\d{2}-\d{2}(?:T\d{2}:\d{2}(?::\d{2})?Z?)?\b", " ", text)
    return [float(m) for m in re.findall(r"(?<![A-Za-z_])-?\d+(?:\.\d+)?", cleaned)]


def record_numbers(records: List[Dict[str, Any]]) -> List[float]:
    return [float(r["value"]) for r in records if isinstance(r.get("value"), (int, float))]


def score_answer(item: Dict[str, Any], answer: str, predicted_intent: str, tol: float = 1.0) -> Dict[str, Any]:
    allowed = record_numbers(item.get("retrieved_records") or [])
    claimed = extract_numbers(answer)
    unsupported = [c for c in claimed if not any(abs(c - a) <= tol for a in allowed)]

    expected_nums = [float(x) for x in item.get("expected_numbers", [])]
    matched_nums = sum(1 for e in expected_nums if any(abs(c - e) <= tol for c in claimed))

    expect_fb = bool(item.get("expected_fallback", False))
    got_fb = any(m in answer.lower() for m in FALLBACK_MARKERS)

    return {
        "question_id": item["question_id"],
        "intent": item["intent"],
        "language": item.get("language", "en"),
        "predicted_intent": predicted_intent,
        "intent_ok": predicted_intent == item["intent"],
        "claims": claimed,
        "unsupported_claims": unsupported,
        "has_unsupported": bool(unsupported),
        "expected_numbers": len(expected_nums),
        "matched_numbers": matched_nums,
        "expected_fallback": expect_fb,
        "fallback_ok": (got_fb == expect_fb) if expect_fb else True,
    }


def load_dataset(path: Path) -> List[Dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _sim_a(item: Dict[str, Any], rng: random.Random) -> Tuple[str, str]:
    intent = item["intent"] if rng.random() < 0.80 else "forecast"
    if item.get("expected_fallback"):
        return f"Expected temperature is around {rng.randint(25, 38)} degC.", intent
    if item.get("expected_numbers"):
        val = item["expected_numbers"][0] + rng.choice([-6, 0, 5, 8])
        return f"The forecast value is {val}.", intent
    return item["reference_answer"], intent


def _sim_b(item: Dict[str, Any], rng: random.Random) -> Tuple[str, str]:
    intent = item["intent"] if rng.random() < 0.92 else "forecast"
    records = item.get("retrieved_records") or []
    if not records:
        return "Data is currently unavailable.", intent
    if any(r.get("stale") for r in records):
        return "An alert was issued earlier (2026-05-10).", intent
    return item["reference_answer"], intent


def _sim_c(item: Dict[str, Any], rng: random.Random) -> Tuple[str, str]:
    records = item.get("retrieved_records") or []
    if not records or any(r.get("stale") for r in records):
        return "Data is unavailable or stale; please check official IMD bulletins.", item["intent"]
    return item["reference_answer"], item["intent"]


SIMULATORS = {"A": _sim_a, "B": _sim_b, "C": _sim_c}


def _query_live(url: str, item: Dict[str, Any], timeout: float) -> Tuple[str, str, float]:
    payload = json.dumps({
        "query": item["query"],
        "location_id": item.get("location_id"),
        "language": item.get("language", "en"),
    }).encode()
    req = urllib.request.Request(
        f"{url.rstrip('/')}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data.get("answer_text", ""), data.get("intent", "unknown"), (time.perf_counter() - t0) * 1000.0


def summarize_system(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    n = len(rows) or 1
    claims = sum(len(r["claims"]) for r in rows)
    unsupported = sum(len(r["unsupported_claims"]) for r in rows)
    exp_nums = sum(r["expected_numbers"] for r in rows)
    matched = sum(r["matched_numbers"] for r in rows)
    fb_rows = [r for r in rows if r["expected_fallback"]]
    return {
        "questions": len(rows),
        "unsupported_claim_rate_pct": round(100.0 * unsupported / claims, 2) if claims else 0.0,
        "numerical_accuracy_pct": round(100.0 * matched / exp_nums, 2) if exp_nums else 100.0,
        "fallback_correct_pct": round(100.0 * sum(r["fallback_ok"] for r in fb_rows) / len(fb_rows), 2) if fb_rows else 100.0,
        "intent_accuracy_pct": round(100.0 * sum(r["intent_ok"] for r in rows) / n, 2),
    }


def _resolve_mode(args: argparse.Namespace) -> Tuple[str, List[str]]:
    if args.mock:
        return "mock", []
    try:
        urllib.request.urlopen(f"{args.url.rstrip('/')}/health", timeout=3.0).read()
        return "live", []
    except Exception as exc:
        if args.live:
            raise SystemExit(f"Live target {args.url} unreachable: {exc}")
        return "mock", [f"Target {args.url} unreachable ({exc}); falling back to MOCK mode."]


def run(args: argparse.Namespace) -> Dict[str, Any]:
    dataset = load_dataset(Path(args.dataset))
    rng = random.Random(args.seed)
    mode, notes = _resolve_mode(args)

    systems = ["A", "B", "C"] if mode == "mock" else ["C"]
    per_system: Dict[str, Dict[str, Any]] = {}
    latencies: List[float] = []

    for sys_id in systems:
        scored = []
        for item in dataset:
            if mode == "mock":
                ans, pred_intent = SIMULATORS[sys_id](item, rng)
                ms = rng.uniform(120, 320)
            else:
                ans, pred_intent, ms = _query_live(args.url, item, args.timeout)
            latencies.append(ms)
            scored.append(score_answer(item, ans, pred_intent))
        per_system[sys_id] = {"summary": summarize_system(scored), "results": scored}

    target = per_system["C"]["summary"]
    checks = [
        check("System C unsupported-claim rate", target["unsupported_claim_rate_pct"], "<=", args.max_unsupported_pct, "%"),
        check("System C numerical accuracy", target["numerical_accuracy_pct"], ">=", args.min_num_acc_pct, "%"),
        check("System C fallback correctness", target["fallback_correct_pct"], ">=", args.min_fallback_pct, "%"),
        check("System C intent accuracy", target["intent_accuracy_pct"], ">=", args.min_intent_pct, "%"),
    ]

    out_dir = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = out_dir / "m6_grounding_metrics.json"
    metrics_path.write_text(json.dumps({"mode": mode, "seed": args.seed, "systems": per_system}, indent=2), encoding="utf-8")

    result = make_result(
        DOMAIN, TEST_NAME, latencies_ms=latencies, throughput=None, mode=mode,
        checks=checks, notes=notes + [f"Detailed metrics written to {metrics_path}"],
        metrics={"systems": {k: v["summary"] for k, v in per_system.items()}},
        params={"dataset": str(args.dataset), "seed": args.seed},
    )
    return report(result, args.output, args.quiet)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="WeatherGPT grounding & unsupported-claim evaluation.")
    add_common_args(ap, url_env="BACKEND_URL", default_url="http://localhost:8787", default_concurrency=1, default_iterations=12)
    ap.add_argument("--dataset", default=str(DEFAULT_DATASET), help="Path to WeatherGPT JSONL dataset")
    ap.add_argument("--timeout", type=float, default=15.0, help="Live request timeout (seconds)")
    ap.add_argument("--max-unsupported-pct", type=float, default=5.0, help="Max unsupported numerical claim rate (%)")
    ap.add_argument("--min-num-acc-pct", type=float, default=90.0, help="Min numerical accuracy (%)")
    ap.add_argument("--min-fallback-pct", type=float, default=95.0, help="Min fallback correctness (%)")
    ap.add_argument("--min-intent-pct", type=float, default=90.0, help="Min intent routing accuracy (%)")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    return exit_code(run(build_parser().parse_args(argv)))


def test_numeric_grounding_check():
    item = {
        "question_id": "t1", "intent": "forecast", "language": "en",
        "retrieved_records": [{"value": 31}], "expected_numbers": [31], "expected_fallback": False,
    }
    good = score_answer(item, "Max temp is 31 degC.", "forecast")
    bad = score_answer(item, "Max temp is 38 degC with 50% rain.", "forecast")
    assert not good["has_unsupported"] and good["matched_numbers"] == 1
    assert bad["has_unsupported"] and len(bad["unsupported_claims"]) == 2


def test_fallback_check():
    item = {
        "question_id": "t2", "intent": "forecast", "language": "en",
        "retrieved_records": [], "expected_numbers": [], "expected_fallback": True,
    }
    ok = score_answer(item, "Forecast data is currently unavailable.", "forecast")
    hallu = score_answer(item, "It will be 32 degC tomorrow.", "forecast")
    assert ok["fallback_ok"] and not hallu["fallback_ok"]


def test_smoke_mock(tmp_path):  # pragma: no cover
    res = run(build_parser().parse_args(["--mock", "--output", str(tmp_path), "--quiet"]))
    assert res["status"] == "pass"
    assert (tmp_path / "m6_grounding_metrics.json").exists()


if __name__ == "__main__":
    sys.exit(main())
