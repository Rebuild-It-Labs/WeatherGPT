#!/usr/bin/env python3
"""
Task-accuracy evaluation: fine-tuned model vs. base model on ``eval_dataset.jsonl``.

Metrics (per model, overall and per ``domain_tag``):
  * exact match      - normalized string match (JSON answers are compared structurally)
  * token F1         - bag-of-words overlap
  * ROUGE-L (F1)     - longest-common-subsequence overlap
  * BLEU-4           - smoothed sentence BLEU
  * LLM-as-a-judge   - optional 1-5 rubric score (--judge)

The headline number is the **accuracy delta** (fine-tuned minus base) per metric.

Run:
    python test_task_accuracy.py --mock
    python test_task_accuracy.py --api-url http://localhost:8000/v1 --model my-finetuned --base-model meta-llama/Llama-3.1-8B-Instruct
    python test_task_accuracy.py --backend hf --model ./ft --base-model meta-llama/Llama-3.1-8B-Instruct --judge
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sys
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from logger import check, exit_code, format_table, latency_stats, make_result, report  # noqa: E402
from test_inference_speed import (GenResult, OpenAIClient, add_llm_args, build_client,  # noqa: E402
                                  load_dataset, resolve_backend)

DOMAIN = "llm_finetune"
TEST_NAME = "task_accuracy"
METRICS = ["exact_match", "token_f1", "rouge_l", "bleu"]


# --------------------------------------------------------------------------- #
# Text metrics (no external libraries; `rouge-score` / `sacrebleu` give comparable numbers)
# --------------------------------------------------------------------------- #
def normalize(s: str) -> str:
    s = s.lower().strip()
    s = re.sub(r"[^\w\s]", " ", s)
    return re.sub(r"\s+", " ", s).strip()


def tokens(s: str) -> List[str]:
    n = normalize(s)
    return n.split() if n else []


def extract_json(text: str) -> Optional[Any]:
    """Lenient JSON extraction: strips code fences / surrounding prose. Returns None when impossible."""
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.I).strip()
    try:
        return json.loads(t)
    except ValueError:
        pass
    for open_c, close_c in (("{", "}"), ("[", "]")):
        a, b = t.find(open_c), t.rfind(close_c)
        if a != -1 and b > a:
            try:
                return json.loads(t[a:b + 1])
            except ValueError:
                continue
    return None


def exact_match(pred: str, gold: str) -> float:
    try:
        gold_obj = json.loads(gold)
        if isinstance(gold_obj, (dict, list)):
            return float(extract_json(pred) == gold_obj)
    except ValueError:
        pass
    return float(normalize(pred) == normalize(gold))


def token_f1(pred: str, gold: str) -> float:
    p, g = Counter(tokens(pred)), Counter(tokens(gold))
    overlap = sum((p & g).values())
    if not overlap:
        return 0.0
    prec, rec = overlap / sum(p.values()), overlap / sum(g.values())
    return 2 * prec * rec / (prec + rec)


def rouge_l(pred: str, gold: str) -> float:
    a, b = tokens(pred), tokens(gold)
    if not a or not b:
        return 0.0
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[j - 1]))
        prev = cur
    lcs = prev[-1]
    if not lcs:
        return 0.0
    prec, rec = lcs / len(a), lcs / len(b)
    return 2 * prec * rec / (prec + rec)


def bleu(pred: str, gold: str, max_n: int = 4) -> float:
    h, r = tokens(pred), tokens(gold)
    if not h or not r:
        return 0.0
    n_max = min(max_n, len(h), len(r))
    log_sum = 0.0
    for n in range(1, n_max + 1):
        hn = Counter(tuple(h[i:i + n]) for i in range(len(h) - n + 1))
        rn = Counter(tuple(r[i:i + n]) for i in range(len(r) - n + 1))
        match = sum((hn & rn).values())
        log_sum += math.log((match + 1) / (sum(hn.values()) + 1))  # add-one smoothing
    bp = 1.0 if len(h) >= len(r) else math.exp(1 - len(r) / len(h))
    return bp * math.exp(log_sum / n_max)


METRIC_FUNCS = {"exact_match": exact_match, "token_f1": token_f1, "rouge_l": rouge_l, "bleu": bleu}

JUDGE_RUBRIC = (
    "You are a strict grader. Compare the CANDIDATE answer with the REFERENCE answer for the TASK.\n"
    "Score 1-5 (5 = equivalent and correct, 3 = partially correct, 1 = wrong or irrelevant).\n"
    "Reply with a single digit only.\n\nTASK: {prompt}\nREFERENCE: {expected}\nCANDIDATE: {pred}\nSCORE:"
)


def judge_score(judge_client: Any, prompt: str, expected: str, pred: str) -> Optional[float]:
    res = judge_client.generate(JUDGE_RUBRIC.format(prompt=prompt, expected=expected, pred=pred), 4, 0.0, {})
    m = re.search(r"[1-5]", res.text or "")
    return float(m.group()) if m else None


# --------------------------------------------------------------------------- #
def evaluate(client: Any, rows: List[Dict[str, Any]], args: argparse.Namespace, backend: str,
             judge_client: Any = None) -> Dict[str, Any]:
    def one(item: Tuple[int, Dict[str, Any]]) -> Dict[str, Any]:
        i, row = item
        kind = "json" if row.get("domain_tag") == "json_extraction" else "text"
        res: GenResult = client.generate(row["prompt"], args.max_tokens, args.temperature,
                                         {"gold": row["expected_output"], "kind": kind, "run": 0})
        pred = res.text if not res.error else ""
        rec = {"domain": row.get("domain_tag", "all"), "latency_ms": res.total_ms, "error": res.error,
               "n_tokens": res.n_tokens, "pred": pred, "expected": row["expected_output"]}
        for name, fn in METRIC_FUNCS.items():
            rec[name] = fn(pred, row["expected_output"])
        if judge_client is not None:
            rec["judge"] = (1 + 4 * rec["rouge_l"]) if judge_client == "heuristic" else \
                judge_score(judge_client, row["prompt"], row["expected_output"], pred)
        return rec

    t0 = time.perf_counter()
    items = list(enumerate(rows))
    if backend == "openai" and args.concurrency > 1:
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            recs = list(ex.map(one, items))
    else:
        recs = [one(it) for it in items]
    wall = time.perf_counter() - t0
    if backend == "mock":
        wall = sum(r["latency_ms"] for r in recs) / 1000.0
    return {"records": recs, "wall": wall}


def aggregate(records: List[Dict[str, Any]]) -> Dict[str, Dict[str, Optional[float]]]:
    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in records:
        groups[r["domain"]].append(r)
        groups["ALL"].append(r)
    out = {}
    names = METRICS + (["judge"] if any("judge" in r for r in records) else [])
    for dom, rs in groups.items():
        agg: Dict[str, Optional[float]] = {"n": len(rs)}
        for m in names:
            vals = [r[m] for r in rs if r.get(m) is not None]
            agg[m] = sum(vals) / len(vals) if vals else None
        out[dom] = agg
    return out


def run(args: argparse.Namespace) -> Dict[str, Any]:
    backend = resolve_backend(args)
    mode = "mock" if backend == "mock" else "live"
    rows = load_dataset(args.dataset, args.limit)
    notes: List[str] = []

    ft_client = build_client(args, "finetuned", backend)
    base_client = None if args.skip_base else build_client(args, "base", backend)

    judge_client: Any = None
    if args.judge:
        if backend == "mock":
            judge_client = "heuristic"
            notes.append("Mock mode: judge score is a heuristic (1 + 4*ROUGE-L), not a real LLM judge.")
        elif args.judge_url:
            judge_client = OpenAIClient(args.judge_url, args.judge_model, args.judge_api_key or args.api_key)
        else:
            notes.append("--judge ignored: set --judge-url / JUDGE_API_URL to an OpenAI-compatible judge model.")

    ft = evaluate(ft_client, rows, args, backend, judge_client)
    base = evaluate(base_client, rows, args, backend, judge_client) if base_client else None
    ft_agg = aggregate(ft["records"])
    base_agg = aggregate(base["records"]) if base else None

    table_rows = []
    for dom in sorted(ft_agg, key=lambda d: (d == "ALL", d)):
        f = ft_agg[dom]
        row = [dom, f["n"]]
        for m in ("exact_match", "rouge_l"):
            fv = f[m]
            bv = base_agg[dom][m] if base_agg else None
            row += [f"{fv:.3f}", f"{bv:.3f}" if bv is not None else "-",
                    f"{fv - bv:+.3f}" if bv is not None else "-"]
        table_rows.append(row)
    if not args.quiet:
        print("\nFine-tuned vs base (per domain)")
        print(format_table(["domain", "n", "FT EM", "base EM", "dEM", "FT R-L", "base R-L", "dR-L"], table_rows))

    deltas: Dict[str, Dict[str, Optional[float]]] = {}
    if base_agg:
        for dom in ft_agg:
            deltas[dom] = {m: (ft_agg[dom][m] - base_agg[dom][m]) if ft_agg[dom][m] is not None and
                           base_agg[dom][m] is not None else None for m in METRICS}
    overall = ft_agg["ALL"]
    checks = [
        check("fine-tuned exact match", overall["exact_match"], ">=", args.min_em),
        check("fine-tuned ROUGE-L", overall["rouge_l"], ">=", args.min_rouge),
    ]
    if base_agg:
        checks.append(check("ROUGE-L delta vs base", deltas["ALL"]["rouge_l"], ">=", args.min_delta))
        checks.append(check("exact-match delta vs base", deltas["ALL"]["exact_match"], ">=", args.min_delta))
    errors = sum(1 for r in ft["records"] if r["error"])
    checks.append(check("failed requests (fine-tuned)", errors, "==", 0))

    lat = [r["latency_ms"] for r in ft["records"] if not r["error"]]
    result = make_result(
        DOMAIN, TEST_NAME, latencies_ms=lat, throughput=len(rows) / ft["wall"] if ft["wall"] else 0.0,
        throughput_unit="examples/s", mode=mode, checks=checks, notes=notes,
        metrics={
            "backend": backend, "examples": len(rows),
            "finetuned": ft_agg, "base": base_agg, "delta_finetuned_minus_base": deltas or None,
            "worst_examples_finetuned": [
                {"domain": r["domain"], "expected": r["expected"][:80], "pred": r["pred"][:80],
                 "rouge_l": round(r["rouge_l"], 3)}
                for r in sorted(ft["records"], key=lambda r: r["rouge_l"])[:3]],
        },
        params={"backend": backend, "model": args.model, "base_model": None if args.skip_base else args.base_model,
                "dataset": os.path.basename(args.dataset), "judge": bool(args.judge)},
    )
    return report(result, args.output, args.quiet)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Fine-tuned vs base task accuracy (EM, F1, ROUGE-L, BLEU, LLM judge).")
    add_llm_args(ap, default_concurrency=4, default_iterations=0)
    ap.add_argument("--skip-base", action="store_true", help="Evaluate only the fine-tuned model (no delta)")
    ap.add_argument("--judge", action="store_true", help="Add an LLM-as-a-judge 1-5 score")
    ap.add_argument("--judge-url", default=os.environ.get("JUDGE_API_URL"), help="Judge server base URL (env: JUDGE_API_URL)")
    ap.add_argument("--judge-model", default=os.environ.get("JUDGE_MODEL", "judge"), help="Judge model name (env: JUDGE_MODEL)")
    ap.add_argument("--judge-api-key", default=os.environ.get("JUDGE_API_KEY"), help="Judge API key (env: JUDGE_API_KEY)")
    ap.add_argument("--min-em", type=float, default=0.5, help="Pass threshold: fine-tuned exact match (default 0.5)")
    ap.add_argument("--min-rouge", type=float, default=0.5, help="Pass threshold: fine-tuned ROUGE-L (default 0.5)")
    ap.add_argument("--min-delta", type=float, default=0.0, help="Pass threshold: fine-tuned minus base (default 0.0)")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    return exit_code(run(build_parser().parse_args(argv)))


def test_metrics():  # pragma: no cover
    assert exact_match('```json\n{"a": 1}\n```', '{"a": 1}') == 1.0
    assert exact_match("Yes.", "yes") == 1.0
    assert abs(rouge_l("the cat sat", "the cat sat down") - 0.857) < 0.01
    assert bleu("a b c d e", "a b c d e") > 0.9


def test_smoke_mock(tmp_path):  # pragma: no cover
    res = run(build_parser().parse_args(["--mock", "--output", str(tmp_path), "--quiet", "--judge"]))
    assert res["metrics"]["delta_finetuned_minus_base"]["ALL"]["rouge_l"] is not None


if __name__ == "__main__":
    sys.exit(main())
