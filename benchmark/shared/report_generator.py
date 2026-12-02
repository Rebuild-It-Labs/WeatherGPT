#!/usr/bin/env python3
"""
Aggregate benchmark results from all four domains into one summary report.

Reads every ``*.json`` result written by the benchmark scripts from
``benchmark/results/`` and produces:

  * a console summary table
  * ``report.md``    - Markdown report (good for PRs / READMEs)
  * ``report.html``  - standalone HTML report (open in a browser)
  * ``report.json``  - machine readable aggregate

Usage::

    python shared/report_generator.py                 # latest run of each test
    python shared/report_generator.py --all           # include every historical run
    python shared/report_generator.py --domain backend --format md
    python shared/report_generator.py --results-dir /path/to/results
"""
from __future__ import annotations

import argparse
import html
import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent))
from logger import DEFAULT_RESULTS_DIR, format_table  # noqa: E402

DOMAIN_ORDER = ["frontend", "backend", "llm_finetune", "voice_multi_agent"]
GENERATED = {"report.json"}


def load_results(results_dir: Path) -> List[Dict[str, Any]]:
    results = []
    for p in sorted(results_dir.glob("*.json")):
        if p.name in GENERATED:
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            print(f"[report] skipping unreadable file {p.name}", file=sys.stderr)
            continue
        if isinstance(data, dict) and "domain" in data and "test_name" in data:
            data["_file"] = p.name
            results.append(data)
    return results


def latest_only(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    best: Dict[tuple, Dict[str, Any]] = {}
    for r in results:
        key = (r["domain"], r["test_name"], r.get("mode"))
        if key not in best or r["timestamp"] >= best[key]["timestamp"]:
            best[key] = r
    return list(best.values())


def sort_results(results: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    def key(r):
        d = r["domain"]
        return (DOMAIN_ORDER.index(d) if d in DOMAIN_ORDER else 99, r["test_name"], r["timestamp"])
    return sorted(results, key=key)


def fmt(v: Any, digits: int = 1) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:,.{digits}f}"
    return str(v)


def summarize(results: List[Dict[str, Any]]) -> Dict[str, Any]:
    per_domain: Dict[str, Dict[str, int]] = {}
    for r in results:
        d = per_domain.setdefault(r["domain"], {"total": 0, "pass": 0, "fail": 0, "error": 0})
        d["total"] += 1
        d[r["status"] if r["status"] in d else "error"] += 1
    total = len(results)
    passed = sum(1 for r in results if r["status"] == "pass")
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "total_tests": total,
        "passed": passed,
        "pass_rate_pct": round(100.0 * passed / total, 1) if total else None,
        "per_domain": per_domain,
        "mock_runs": sum(1 for r in results if r.get("mode") == "mock"),
    }


def console_table(results: List[Dict[str, Any]]) -> str:
    rows = [[r["domain"], r["test_name"], r.get("mode", "-"), fmt(r.get("p50_ms")), fmt(r.get("p95_ms")),
             fmt(r.get("p99_ms")), f"{fmt(r.get('throughput'))} {r.get('throughput_unit', '')}".strip(),
             r["status"].upper()] for r in results]
    return format_table(["domain", "test", "mode", "p50 ms", "p95 ms", "p99 ms", "throughput", "status"], rows)


def to_markdown(results: List[Dict[str, Any]], summary: Dict[str, Any]) -> str:
    lines = ["# Benchmark Report", "",
             f"_Generated {summary['generated_at']}_", "",
             f"**{summary['passed']} / {summary['total_tests']} tests passed** "
             f"({fmt(summary['pass_rate_pct'])}%)"]
    if summary["mock_runs"]:
        lines.append(f"\n> {summary['mock_runs']} result(s) came from **mock mode** (synthetic targets). "
                     "Re-run with `--live` against real systems for real numbers.")
    lines += ["", "## Overview", "",
              "| Domain | Test | Mode | p50 (ms) | p95 (ms) | p99 (ms) | Throughput | Status |",
              "|---|---|---|---:|---:|---:|---:|:---:|"]
    for r in results:
        lines.append(f"| {r['domain']} | {r['test_name']} | {r.get('mode', '-')} | {fmt(r.get('p50_ms'))} | "
                     f"{fmt(r.get('p95_ms'))} | {fmt(r.get('p99_ms'))} | "
                     f"{fmt(r.get('throughput'))} {r.get('throughput_unit', '')} | "
                     f"{'PASS' if r['status'] == 'pass' else r['status'].upper()} |")
    for domain in sorted({r["domain"] for r in results},
                         key=lambda d: DOMAIN_ORDER.index(d) if d in DOMAIN_ORDER else 99):
        lines += ["", f"## {domain}"]
        for r in [x for x in results if x["domain"] == domain]:
            lines += ["", f"### {r['test_name']} ({r.get('mode', '-')}, {r['timestamp']})", ""]
            if r["checks"]:
                lines += ["| Check | Value | Threshold | Result |", "|---|---:|---:|:---:|"]
                for c in r["checks"]:
                    lines.append(f"| {c['name']} | {fmt(c['value'], 2)} {c['unit']} | "
                                 f"{c['op']} {c['threshold']} {c['unit']} | "
                                 f"{'PASS' if c['passed'] else 'FAIL'} |")
            for n in r.get("notes", []):
                lines.append(f"\n> {n}")
    return "\n".join(lines) + "\n"


def to_html(results: List[Dict[str, Any]], summary: Dict[str, Any]) -> str:
    esc = html.escape
    rows = []
    for r in results:
        cls = {"pass": "ok", "fail": "bad"}.get(r["status"], "warn")
        rows.append(
            f"<tr><td>{esc(r['domain'])}</td><td>{esc(r['test_name'])}</td><td>{esc(str(r.get('mode', '-')))}</td>"
            f"<td class=n>{fmt(r.get('p50_ms'))}</td><td class=n>{fmt(r.get('p95_ms'))}</td>"
            f"<td class=n>{fmt(r.get('p99_ms'))}</td>"
            f"<td class=n>{fmt(r.get('throughput'))} {esc(r.get('throughput_unit', ''))}</td>"
            f"<td class={cls}>{esc(r['status'].upper())}</td></tr>")
    detail = []
    for r in results:
        if not r["checks"]:
            continue
        crow = "".join(
            f"<tr><td>{esc(c['name'])}</td><td class=n>{fmt(c['value'], 2)} {esc(c['unit'])}</td>"
            f"<td class=n>{esc(c['op'])} {c['threshold']} {esc(c['unit'])}</td>"
            f"<td class={'ok' if c['passed'] else 'bad'}>{'PASS' if c['passed'] else 'FAIL'}</td></tr>"
            for c in r["checks"])
        detail.append(f"<h3>{esc(r['domain'])} / {esc(r['test_name'])}</h3>"
                      f"<table><tr><th>Check<th>Value<th>Threshold<th>Result</tr>{crow}</table>")
    mock = (f"<p class=warn>{summary['mock_runs']} result(s) came from mock mode (synthetic targets).</p>"
            if summary["mock_runs"] else "")
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>Benchmark Report</title>
<style>body{{font:14px system-ui,sans-serif;margin:2rem auto;max-width:1000px;padding:0 1rem;color:#222}}
table{{border-collapse:collapse;width:100%;margin:.5rem 0 1.5rem}}th,td{{border:1px solid #ddd;padding:6px 10px;text-align:left}}
th{{background:#f4f4f4}}.n{{text-align:right;font-variant-numeric:tabular-nums}}
.ok{{color:#0a7d2c;font-weight:600}}.bad{{color:#c0172b;font-weight:600}}.warn{{color:#b26a00}}</style></head><body>
<h1>Benchmark Report</h1><p>Generated {esc(summary['generated_at'])} &middot;
<b>{summary['passed']} / {summary['total_tests']}</b> tests passed ({fmt(summary['pass_rate_pct'])}%)</p>{mock}
<table><tr><th>Domain<th>Test<th>Mode<th>p50 ms<th>p95 ms<th>p99 ms<th>Throughput<th>Status</tr>{''.join(rows)}</table>
{''.join(detail)}</body></html>"""


def main(argv: List[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Aggregate benchmark results into a summary report.")
    ap.add_argument("--results-dir", default=str(DEFAULT_RESULTS_DIR), help="Directory containing result JSON files")
    ap.add_argument("--all", action="store_true", help="Include every run, not just the latest per test")
    ap.add_argument("--domain", choices=DOMAIN_ORDER, help="Only include one domain")
    ap.add_argument("--format", default="md,html,json", help="Comma list of: md, html, json (default: all)")
    ap.add_argument("--quiet", action="store_true", help="Do not print the console table")
    args = ap.parse_args(argv)

    rdir = Path(args.results_dir)
    results = load_results(rdir) if rdir.is_dir() else []
    if args.domain:
        results = [r for r in results if r["domain"] == args.domain]
    if not args.all:
        results = latest_only(results)
    results = sort_results(results)
    if not results:
        print(f"No result files found in {rdir}. Run some benchmarks first "
              f"(e.g. `python backend/test_load_throughput.py --mock`).")
        return 1

    summary = summarize(results)
    if not args.quiet:
        print(console_table(results))
        print(f"\n{summary['passed']}/{summary['total_tests']} passed ({fmt(summary['pass_rate_pct'])}%)")
        if summary["mock_runs"]:
            print(f"note: {summary['mock_runs']} result(s) are from mock mode (synthetic).")

    formats = {f.strip() for f in args.format.split(",") if f.strip()}
    written = []
    if "md" in formats:
        (rdir / "report.md").write_text(to_markdown(results, summary), encoding="utf-8")
        written.append("report.md")
    if "html" in formats:
        (rdir / "report.html").write_text(to_html(results, summary), encoding="utf-8")
        written.append("report.html")
    if "json" in formats:
        clean = [{k: v for k, v in r.items() if k != "_file"} for r in results]
        (rdir / "report.json").write_text(json.dumps({"summary": summary, "results": clean}, indent=2),
                                          encoding="utf-8")
        written.append("report.json")
    print("Wrote: " + ", ".join(str(rdir / w) for w in written))
    return 0 if summary["passed"] == summary["total_tests"] else 2


if __name__ == "__main__":
    sys.exit(main())
