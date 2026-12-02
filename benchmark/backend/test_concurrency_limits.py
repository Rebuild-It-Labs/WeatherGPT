#!/usr/bin/env python3
"""
Backend stress test for rate limiting, payload validation and memory leaks.

Phase 1 - rate limiting:  burst of requests; expects HTTP 429 (ideally with a Retry-After header).
Phase 2 - payload validation:  malformed / oversized / wrongly typed bodies must be rejected with a 4xx,
          never a 5xx, hang or dropped connection.
Phase 3 - memory leak:  sustained traffic while sampling the server process RSS; reports total growth
          and slope (MB/min).  Needs --server-pid for live servers (psutil recommended);
          in mock mode the in-process mock server is sampled.

Run:
    python test_concurrency_limits.py --mock
    python test_concurrency_limits.py --url http://localhost:8000 --server-pid 12345 --leak-duration 60
    python test_concurrency_limits.py --url http://localhost:8000 --no-expect-rate-limit
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from logger import (add_common_args, check, exit_code, format_table, http_probe,  # noqa: E402
                    make_result, report, resolve_mode)
from test_load_throughput import HttpClient, MockBackendServer  # noqa: E402

DOMAIN = "backend"
TEST_NAME = "concurrency_limits"
JSON_H = {"Content-Type": "application/json"}


# --------------------------------------------------------------------------- #
# Memory helper
# --------------------------------------------------------------------------- #
def rss_mb(pid: int) -> Optional[float]:
    try:
        import psutil  # type: ignore
        return psutil.Process(pid).memory_info().rss / (1024 * 1024)
    except ImportError:
        pass
    except Exception:
        return None
    try:  # Linux fallback
        with open(f"/proc/{pid}/statm") as fh:
            pages = int(fh.read().split()[1])
        return pages * os.sysconf("SC_PAGE_SIZE") / (1024 * 1024)
    except Exception:
        return None


# --------------------------------------------------------------------------- #
# Phase 1: rate limiting
# --------------------------------------------------------------------------- #
def phase_rate_limit(url: str, path: str, burst: int, concurrency: int, timeout: float) -> Dict[str, Any]:
    counts: Dict[int, int] = {}
    retry_after = [0]
    lat: List[float] = []
    lock = threading.Lock()
    remaining = [burst]

    def worker():
        c = HttpClient(url, timeout)
        while True:
            with lock:
                if remaining[0] <= 0:
                    break
                remaining[0] -= 1
            status, hdrs, _, ms = c.request("GET", path)
            with lock:
                counts[status] = counts.get(status, 0) + 1
                lat.append(ms)
                if status == 429 and "retry-after" in hdrs:
                    retry_after[0] += 1
        c.close()

    t0 = time.perf_counter()
    ts = [threading.Thread(target=worker) for _ in range(concurrency)]
    [t.start() for t in ts]
    [t.join() for t in ts]
    wall = time.perf_counter() - t0
    n429 = counts.get(429, 0)
    return {"counts": counts, "limited": n429, "retry_after_hdr": retry_after[0],
            "burst_rps": burst / wall if wall else 0.0, "latencies": lat,
            "server_errors": sum(v for k, v in counts.items() if k >= 500 or k == 0)}


# --------------------------------------------------------------------------- #
# Phase 2: payload validation
# --------------------------------------------------------------------------- #
def validation_cases(max_body: int) -> List[Tuple[str, bytes, Dict[str, str], Tuple[int, ...]]]:
    ok = lambda o: json.dumps(o).encode()  # noqa: E731
    big = b'{"query":"' + b"x" * (max_body + 200_000) + b'","language":"en"}'
    return [
        ("valid payload", ok({"query": "Will it rain in Hyderabad tomorrow?", "language": "en"}), JSON_H, (200, 201)),
        ("invalid JSON syntax", b'{"query": "x", language: }', JSON_H, (400, 422)),
        ("empty body", b"", JSON_H, (400, 422)),
        ("JSON array instead of object", b"[1,2,3]", JSON_H, (400, 422)),
        ("missing required field", ok({"language": "en"}), JSON_H, (400, 422)),
        ("wrong type (query is number)", ok({"query": 12345, "language": "en"}), JSON_H, (400, 422)),
        ("empty query string", ok({"query": "", "language": "en"}), JSON_H, (400, 422)),
        ("null query", ok({"query": None, "language": "en"}), JSON_H, (400, 422)),
        ("oversized query field (600 chars)", ok({"query": "a" * 600, "language": "en"}), JSON_H, (400, 413, 422)),
        ("oversized body", big, JSON_H, (400, 413, 422)),
        ("SQL-injection-like string", ok({"query": "Hyderabad'; DROP TABLE weather;--", "language": "en"}), JSON_H,
         (200, 201, 400, 422)),
        ("unicode / Indic script query", ok({"query": "హైదరాబాద్ లో వర్షం పడుతుందా? 🌧️", "language": "te"}), JSON_H, (200, 201, 400, 422)),
        ("deeply nested JSON", b'{"query":' + b"[" * 2000 + b"]" * 2000 + b',"language":"en"}', JSON_H, (400, 422)),
        ("invalid UTF-8 bytes", b'{"query":"\xff\xfe","language":"en"}', JSON_H, (400, 422)),
    ]


def phase_validation(url: str, path: str, max_body: int, timeout: float) -> Dict[str, Any]:
    c = HttpClient(url, timeout)
    rows, passed, five_xx = [], 0, 0
    cases = validation_cases(max_body)
    for name, body, hdrs, expected in cases:
        status, _, _, ms = c.request("POST", path, body, hdrs)
        # rate limiting (429) is not a validation verdict -> retry once after a pause
        if status == 429:
            time.sleep(1.1)
            status, _, _, ms = c.request("POST", path, body, hdrs)
        ok = status in expected
        passed += ok
        five_xx += status >= 500 or status == 0
        rows.append({"case": name, "status": status, "expected": "/".join(map(str, expected)),
                     "ok": ok, "ms": round(ms, 2)})
    c.close()
    return {"rows": rows, "passed": passed, "total": len(cases), "server_errors": five_xx}


# --------------------------------------------------------------------------- #
# Phase 3: memory leak / sustained load
# --------------------------------------------------------------------------- #
def phase_leak(url: str, concurrency: int, duration: float, pid: Optional[int], timeout: float,
               get_path: str = "/api/items", post_path: str = "/api/items") -> Dict[str, Any]:
    stop = time.perf_counter() + duration
    lat: List[float] = []
    statuses: Dict[int, int] = {}
    lock = threading.Lock()
    samples: List[Tuple[float, float]] = []

    def worker(i: int):
        c = HttpClient(url, timeout)
        n = 0
        local, st = [], {}
        while time.perf_counter() < stop:
            n += 1
            if n % 5 == 0:
                status, _, _, ms = c.request("POST", post_path, json.dumps(
                    {"name": f"leak-{i}-{n}", "price": 1.5, "tags": ["x"] * 20}).encode(), JSON_H)
            else:
                status, _, _, ms = c.request("GET", get_path)
            local.append(ms)
            st[status] = st.get(status, 0) + 1
        c.close()
        with lock:
            lat.extend(local)
            for k, v in st.items():
                statuses[k] = statuses.get(k, 0) + v

    def sampler():
        t0 = time.perf_counter()
        while time.perf_counter() < stop:
            m = rss_mb(pid) if pid else None
            if m is not None:
                samples.append((time.perf_counter() - t0, m))
            time.sleep(max(0.1, min(1.0, duration / 20)))

    t0 = time.perf_counter()
    ts = [threading.Thread(target=worker, args=(i,)) for i in range(concurrency)]
    ts.append(threading.Thread(target=sampler))
    [t.start() for t in ts]
    [t.join() for t in ts]
    wall = time.perf_counter() - t0

    growth = slope = None
    if len(samples) >= 6:
        third = max(2, len(samples) // 3)
        first = sum(m for _, m in samples[:third]) / third
        last = sum(m for _, m in samples[-third:]) / third
        growth = last - first
        # least-squares slope (MB/s -> MB/min)
        n = len(samples)
        mx = sum(t for t, _ in samples) / n
        my = sum(m for _, m in samples) / n
        den = sum((t - mx) ** 2 for t, _ in samples) or 1.0
        slope = sum((t - mx) * (m - my) for t, m in samples) / den * 60.0
    total = sum(statuses.values())
    return {"latencies": lat, "rps": total / wall if wall else 0.0, "statuses": statuses,
            "growth_mb": growth, "slope_mb_min": slope, "rss_start": samples[0][1] if samples else None,
            "rss_end": samples[-1][1] if samples else None, "samples": len(samples), "total": total}


# --------------------------------------------------------------------------- #
def run(args: argparse.Namespace) -> Dict[str, Any]:
    mode = resolve_mode(args, lambda: http_probe(args.url.rstrip("/") + "/health"), what=f"API {args.url}")
    servers: List[MockBackendServer] = []
    notes: List[str] = []
    pid = args.server_pid
    if mode == "mock":
        limited = MockBackendServer(error_rate=0.0, rate_limit_per_sec=60, seed=args.seed)
        plain = MockBackendServer(error_rate=0.0, seed=args.seed + 1)
        servers = [limited, plain]
        url_rl, url_plain = limited.start(), plain.start()
        pid = os.getpid()
        notes.append("Mock mode: two in-process mock servers (one rate limited at 60 req/s/client, one plain). "
                     "RSS is sampled from this process, so it also contains the load generator.")
    else:
        url_rl = url_plain = args.url
    try:
        rl = phase_rate_limit(url_rl, args.rate_path, args.burst, args.concurrency, args.timeout)
        time.sleep(1.1)  # let the rate-limit window reset before validation probes
        val = phase_validation(url_plain, args.post_path, args.max_body_bytes, args.timeout)
        leak = phase_leak(url_plain, args.concurrency, args.leak_duration, pid, args.timeout, args.rate_path, args.post_path)
    finally:
        for s in servers:
            s.stop()

    checks = []
    if args.expect_rate_limit:
        checks.append(check("rate limiting enforced (429s seen)", rl["limited"], ">=", 1, "responses"))
        checks.append(check("429 responses with Retry-After", rl["retry_after_hdr"], ">=", 1, "responses"))
    checks.append(check("burst caused no 5xx / network errors", rl["server_errors"], "==", 0, ""))
    checks.append(check("payload validation cases passed", 100.0 * val["passed"] / val["total"], ">=", 100.0, "%"))
    checks.append(check("5xx on malformed payloads", val["server_errors"], "==", 0, ""))
    if leak["growth_mb"] is not None:
        checks.append(check("RSS growth under sustained load", leak["growth_mb"], "<=", args.max_rss_growth_mb, "MB"))
    else:
        notes.append("Memory-leak check skipped: pass --server-pid <PID> (and `pip install psutil`) to sample the server RSS.")

    if not args.quiet:
        print("\nPayload validation")
        print(format_table(["case", "status", "expected", "ok"],
                           [[r["case"], r["status"], r["expected"], "PASS" if r["ok"] else "FAIL"] for r in val["rows"]]))

    result = make_result(
        DOMAIN, TEST_NAME, latencies_ms=leak["latencies"], throughput=leak["rps"], throughput_unit="req/s (sustained)",
        mode=mode, checks=checks, notes=notes,
        metrics={
            "rate_limit_burst_requests": args.burst, "rate_limit_burst_rps": rl["burst_rps"],
            "rate_limit_status_counts": {str(k): v for k, v in sorted(rl["counts"].items())},
            "rate_limit_retry_after_headers": rl["retry_after_hdr"],
            "validation_passed": val["passed"], "validation_total": val["total"],
            "validation_failures": [r for r in val["rows"] if not r["ok"]],
            "leak_duration_s": args.leak_duration, "rss_start_mb": leak["rss_start"], "rss_end_mb": leak["rss_end"],
            "rss_growth_mb": leak["growth_mb"], "rss_slope_mb_per_min": leak["slope_mb_min"],
            "sustained_status_counts": {str(k): v for k, v in sorted(leak["statuses"].items())},
        },
        params={"url": args.url if mode == "live" else "mock", "concurrency": args.concurrency,
                "burst": args.burst, "leak_duration": args.leak_duration, "server_pid": pid},
    )
    return report(result, args.output, args.quiet)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Rate-limit, payload-validation and memory-leak stress test.")
    add_common_args(ap, url_env="BACKEND_URL", default_url="http://localhost:8000", default_concurrency=16,
                    default_iterations=0)
    ap.add_argument("--burst", type=int, default=300, help="Requests fired in the rate-limit burst (default 300)")
    ap.add_argument("--rate-path", default="/api/locations", help="Endpoint for the rate-limit burst")
    ap.add_argument("--post-path", default="/api/chat", help="Endpoint accepting JSON POSTs for validation probes")
    ap.add_argument("--max-body-bytes", type=int, default=1_000_000, help="Server's body limit (used to size the oversized probe)")
    ap.add_argument("--leak-duration", type=float, default=8.0, help="Seconds of sustained load for the leak phase (default 8; use 60+ for real runs)")
    ap.add_argument("--server-pid", type=int, default=int(os.environ.get("SERVER_PID", 0)) or None,
                    help="PID of the server process to sample RSS from (env: SERVER_PID)")
    ap.add_argument("--max-rss-growth-mb", type=float, default=50.0, help="Pass threshold: RSS growth (default 50 MB)")
    ap.add_argument("--no-expect-rate-limit", dest="expect_rate_limit", action="store_false",
                    help="Do not fail if the API has no rate limiting")
    ap.add_argument("--timeout", type=float, default=10.0, help="Per-request timeout (seconds)")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    return exit_code(run(build_parser().parse_args(argv)))


def test_smoke_mock(tmp_path):  # pragma: no cover
    res = run(build_parser().parse_args(["--mock", "--burst", "150", "--concurrency", "4", "--leak-duration", "2",
                                          "--output", str(tmp_path), "--quiet"]))
    assert res["metrics"]["validation_total"] == 14


if __name__ == "__main__":
    sys.exit(main())
