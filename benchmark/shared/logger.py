"""
Standardized result logger and metrics formatter for the benchmark suite.

Every benchmark script in every domain uses this module so that results share
one schema, one console format and one output location (``benchmark/results``).

Result schema (one JSON file per test run)::

    {
      "timestamp": "2026-01-01T12:00:00+00:00",
      "domain": "backend",
      "test_name": "load_throughput",
      "mode": "mock" | "live",
      "p50_ms": 12.3, "p95_ms": 30.1, "p99_ms": 55.0,     # primary latency
      "throughput": 812.4, "throughput_unit": "req/s",
      "status": "pass" | "fail" | "error",
      "latency": {count, min, mean, p50, p95, p99, max},
      "checks": [{name, value, op, threshold, unit, passed}],
      "metrics": {...domain specific...},
      "params": {...CLI parameters...},
      "notes": [...]
    }

Besides the JSON file, each run appends one row to ``results/all_results.csv``.

Only the Python standard library is required.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

BENCH_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_RESULTS_DIR = BENCH_ROOT / "results"

CSV_COLUMNS = [
    "timestamp", "domain", "test_name", "mode", "p50_ms", "p95_ms", "p99_ms",
    "throughput", "throughput_unit", "status", "checks_passed", "checks_total", "file",
]


# --------------------------------------------------------------------------- #
# Environment / CLI helpers
# --------------------------------------------------------------------------- #
def load_env(path: Optional[str] = None) -> None:
    """Load KEY=VALUE pairs from ``benchmark/.env`` (or ``path``) into os.environ.

    Existing environment variables always win, so shell exports override .env.
    """
    p = Path(path) if path else BENCH_ROOT / ".env"
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key, value = key.strip(), value.strip()
        if value[:1] in ("'", '"') and value[-1:] == value[:1] and len(value) >= 2:
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].strip()
        os.environ.setdefault(key, value)


def _peek_env_file(argv: Optional[Sequence[str]]) -> Optional[str]:
    argv = list(argv) if argv is not None else sys.argv[1:]
    for i, a in enumerate(argv):
        if a == "--env-file" and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--env-file="):
            return a.split("=", 1)[1]
    return None


def env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except (TypeError, ValueError):
        return default


def env_int(name: str, default: int) -> int:
    try:
        return int(float(os.environ.get(name, default)))
    except (TypeError, ValueError):
        return default


def add_common_args(
    parser: argparse.ArgumentParser,
    *,
    url_env: Optional[str] = None,
    default_url: Optional[str] = None,
    default_concurrency: int = 10,
    default_iterations: int = 100,
    argv: Optional[Sequence[str]] = None,
    with_url: bool = True,
) -> argparse.ArgumentParser:
    """Add the flags shared by every benchmark script.

    ``--url``, ``--concurrency``, ``--iterations``, ``--output`` plus
    ``--mock`` / ``--live`` / ``--env-file`` / ``--seed`` / ``--quiet``.
    Defaults come from ``benchmark/.env`` / environment where available.
    """
    load_env(_peek_env_file(argv))
    if with_url:
        parser.add_argument(
            "--url",
            default=os.environ.get(url_env, default_url) if url_env else default_url,
            help=f"Target URL (env: {url_env or 'n/a'}; default: {default_url})",
        )
    parser.add_argument("--concurrency", type=int, default=default_concurrency,
                        help="Parallel workers / sessions (default: %(default)s)")
    parser.add_argument("--iterations", type=int, default=default_iterations,
                        help="Number of iterations / requests (default: %(default)s)")
    parser.add_argument("--output", default=os.environ.get("RESULTS_DIR") or str(DEFAULT_RESULTS_DIR),
                        help="Directory for JSON results (default: benchmark/results)")
    parser.add_argument("--mock", action="store_true",
                        help="Force mock mode (synthetic target, no live servers needed)")
    parser.add_argument("--live", action="store_true",
                        help="Force live mode (fail instead of falling back to mock)")
    parser.add_argument("--env-file", default=None, help="Alternative .env file to load")
    parser.add_argument("--seed", type=int, default=env_int("BENCH_SEED", 1234),
                        help="Random seed for mock data (default: %(default)s)")
    parser.add_argument("--quiet", action="store_true", help="Suppress the console summary table")
    return parser


def http_probe(url: Optional[str], timeout: float = 1.5) -> bool:
    """Return True if ``url`` answers any HTTP response (even 404/500)."""
    if not url:
        return False
    try:
        req = urllib.request.Request(url, method="GET")
        with urllib.request.urlopen(req, timeout=timeout):
            return True
    except urllib.error.HTTPError:
        return True
    except Exception:
        return False


def resolve_mode(args: argparse.Namespace, probe: Optional[Callable[[], bool]] = None,
                 what: str = "target") -> str:
    """Decide between ``"mock"`` and ``"live"``.

    --mock forces mock, --live forces live. Otherwise the probe decides and we
    fall back to mock (with a warning on stderr) when the target is unreachable.
    """
    if getattr(args, "mock", False):
        return "mock"
    if getattr(args, "live", False):
        return "live"
    if probe is not None and probe():
        return "live"
    print(f"[bench] {what} not reachable -> falling back to MOCK mode "
          f"(use --live to force live mode, --mock to silence this)", file=sys.stderr)
    return "mock"


# --------------------------------------------------------------------------- #
# Statistics
# --------------------------------------------------------------------------- #
def percentile(values: Sequence[float], pct: float) -> float:
    """Linear-interpolated percentile (same convention as numpy default)."""
    vals = sorted(v for v in values if v is not None and not (isinstance(v, float) and math.isnan(v)))
    if not vals:
        return float("nan")
    if len(vals) == 1:
        return float(vals[0])
    k = (len(vals) - 1) * pct / 100.0
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return float(vals[int(k)])
    return float(vals[lo] + (vals[hi] - vals[lo]) * (k - lo))


def _num(x: Any, digits: int = 3) -> Any:
    if isinstance(x, float):
        if math.isnan(x) or math.isinf(x):
            return None
        return round(x, digits)
    return x


def latency_stats(values: Optional[Sequence[float]]) -> Dict[str, Any]:
    """count/min/mean/p50/p95/p99/max for a list of latencies (ms)."""
    vals = [float(v) for v in (values or []) if v is not None]
    if not vals:
        return {"count": 0, "min": None, "mean": None, "p50": None, "p95": None,
                "p99": None, "max": None}
    return {
        "count": len(vals),
        "min": _num(min(vals)),
        "mean": _num(sum(vals) / len(vals)),
        "p50": _num(percentile(vals, 50)),
        "p95": _num(percentile(vals, 95)),
        "p99": _num(percentile(vals, 99)),
        "max": _num(max(vals)),
    }


_OPS = {
    "<=": lambda a, b: a <= b, ">=": lambda a, b: a >= b,
    "<": lambda a, b: a < b, ">": lambda a, b: a > b, "==": lambda a, b: a == b,
}


def check(name: str, value: Any, op: str, threshold: float, unit: str = "") -> Dict[str, Any]:
    """Build a pass/fail check entry. ``None``/NaN values always fail."""
    ok = False
    if isinstance(value, (int, float)) and not (isinstance(value, float) and math.isnan(value)):
        ok = bool(_OPS[op](value, threshold))
    return {"name": name, "value": _num(value, 4), "op": op, "threshold": threshold,
            "unit": unit, "passed": ok}


# --------------------------------------------------------------------------- #
# Result construction / persistence
# --------------------------------------------------------------------------- #
def make_result(
    domain: str,
    test_name: str,
    *,
    latencies_ms: Optional[Sequence[float]] = None,
    latency: Optional[Dict[str, Any]] = None,
    throughput: Optional[float] = None,
    throughput_unit: str = "req/s",
    metrics: Optional[Dict[str, Any]] = None,
    checks: Optional[List[Dict[str, Any]]] = None,
    mode: str = "live",
    params: Optional[Dict[str, Any]] = None,
    notes: Optional[List[str]] = None,
    status: Optional[str] = None,
) -> Dict[str, Any]:
    """Assemble a result dict. ``status`` defaults to pass/fail from ``checks``."""
    lat = latency if latency is not None else latency_stats(latencies_ms)
    checks = checks or []
    if status is None:
        status = "pass" if all(c["passed"] for c in checks) else "fail"
    return {
        "timestamp": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "domain": domain,
        "test_name": test_name,
        "mode": mode,
        "p50_ms": lat.get("p50"),
        "p95_ms": lat.get("p95"),
        "p99_ms": lat.get("p99"),
        "throughput": _num(throughput),
        "throughput_unit": throughput_unit,
        "status": status,
        "latency": lat,
        "checks": checks,
        "metrics": _clean(metrics or {}),
        "params": _clean(params or {}),
        "notes": notes or [],
    }


def _clean(obj: Any) -> Any:
    """Make nested structures JSON-safe (NaN -> None, round floats)."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if isinstance(obj, float):
        return _num(obj, 4)
    if isinstance(obj, (str, int, bool)) or obj is None:
        return obj
    return str(obj)


def save_result(result: Dict[str, Any], output_dir: Optional[str] = None) -> Path:
    """Write the JSON file and append a row to ``all_results.csv``."""
    out = Path(output_dir) if output_dir else DEFAULT_RESULTS_DIR
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f")
    path = out / f"{result['domain']}_{result['test_name']}_{stamp}.json"
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")

    csv_path = out / "all_results.csv"
    new_file = not csv_path.exists()
    passed = sum(1 for c in result["checks"] if c["passed"])
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        if new_file:
            writer.writerow(CSV_COLUMNS)
        writer.writerow([
            result["timestamp"], result["domain"], result["test_name"], result["mode"],
            result["p50_ms"], result["p95_ms"], result["p99_ms"], result["throughput"],
            result["throughput_unit"], result["status"], passed, len(result["checks"]), path.name,
        ])
    return path


# --------------------------------------------------------------------------- #
# Console formatting
# --------------------------------------------------------------------------- #
def format_table(headers: Sequence[str], rows: Iterable[Sequence[Any]]) -> str:
    rows = [["-" if c is None else str(c) for c in r] for r in rows]
    widths = [len(h) for h in headers]
    for r in rows:
        for i, c in enumerate(r):
            widths[i] = max(widths[i], len(c))
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    fmt = "| " + " | ".join("{:<" + str(w) + "}" for w in widths) + " |"
    lines = [sep, fmt.format(*headers), sep]
    lines += [fmt.format(*r) for r in rows]
    lines.append(sep)
    return "\n".join(lines)


def _fmt(v: Any) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:,.2f}"
    return str(v)


def print_summary(result: Dict[str, Any], file: Any = None) -> None:
    """Pretty-print one result: headline, latency, checks and key metrics."""
    out = file or sys.stdout
    badge = {"pass": "PASS", "fail": "FAIL", "error": "ERROR"}.get(result["status"], result["status"])
    title = f" {result['domain']} / {result['test_name']}  [{result['mode']}]  -> {badge} "
    print("\n" + "=" * max(len(title), 60), file=out)
    print(title, file=out)
    print("=" * max(len(title), 60), file=out)
    lat = result.get("latency") or {}
    if lat.get("count"):
        print(format_table(
            ["samples", "min", "mean", "p50", "p95", "p99", "max"],
            [[lat["count"], _fmt(lat["min"]), _fmt(lat["mean"]), _fmt(lat["p50"]),
              _fmt(lat["p95"]), _fmt(lat["p99"]), _fmt(lat["max"])]]), file=out)
        print("(latency in ms)", file=out)
    if result.get("throughput") is not None:
        print(f"Throughput: {_fmt(result['throughput'])} {result['throughput_unit']}", file=out)
    if result["checks"]:
        print(format_table(
            ["check", "value", "threshold", "result"],
            [[c["name"], f"{_fmt(c['value'])} {c['unit']}".strip(),
              f"{c['op']} {c['threshold']} {c['unit']}".strip(),
              "PASS" if c["passed"] else "FAIL"] for c in result["checks"]]), file=out)
    flat = [(k, v) for k, v in result["metrics"].items() if not isinstance(v, (dict, list))]
    if flat:
        print(format_table(["metric", "value"], [[k, _fmt(v)] for k, v in flat]), file=out)
    for k, v in result["metrics"].items():
        if isinstance(v, dict) and v and all(not isinstance(x, (dict, list)) for x in v.values()):
            print(f"{k}: " + ", ".join(f"{a}={_fmt(b)}" for a, b in v.items()), file=out)
    for n in result.get("notes", []):
        print(f"note: {n}", file=out)


def report(result: Dict[str, Any], output_dir: Optional[str] = None, quiet: bool = False) -> Dict[str, Any]:
    """Print the summary (unless quiet), save JSON/CSV and print where it went."""
    if not quiet:
        print_summary(result)
    path = save_result(result, output_dir)
    try:
        shown = path.relative_to(Path.cwd())
    except ValueError:
        shown = path
    print(f"\nSaved: {shown}")
    result["_file"] = str(path)
    return result


def exit_code(result: Dict[str, Any]) -> int:
    return 0 if result["status"] == "pass" else 1
