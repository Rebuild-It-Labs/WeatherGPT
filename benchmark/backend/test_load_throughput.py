#!/usr/bin/env python3
"""
Backend load / throughput benchmark.

Measures requests-per-second (RPS), p50/p95/p99 latency, HTTP status breakdown
and error rate against a REST API under configurable concurrency.

Works with **zero third-party packages** (threads + ``http.client`` with
keep-alive connections). If the target is not reachable it automatically
starts a built-in mock API server (see ``MockBackendServer``) so the script
runs out of the box.

Run:
    python test_load_throughput.py --mock
    python test_load_throughput.py --url http://localhost:8000 --concurrency 50 --iterations 5000
    python test_load_throughput.py --url http://localhost:8000 --duration 30

Locust users can also run this file directly as a locustfile:
    locust -f test_load_throughput.py --host http://localhost:8000
"""
from __future__ import annotations

import argparse
import http.client
import json
import random
import socket
import sys
import threading
import time
from collections import Counter, deque
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from logger import (add_common_args, check, exit_code, http_probe, make_result,  # noqa: E402
                    report, resolve_mode)

DOMAIN = "backend"
TEST_NAME = "load_throughput"


# --------------------------------------------------------------------------- #
# Reusable HTTP client (also imported by test_concurrency_limits.py)
# --------------------------------------------------------------------------- #
class HttpClient:
    """Tiny keep-alive HTTP client that returns (status, headers, body, latency_ms).

    ``status`` is 0 when the request failed at the network level.
    """

    def __init__(self, base_url: str, timeout: float = 10.0):
        u = urlparse(base_url)
        self.scheme = u.scheme or "http"
        self.host = u.hostname or "localhost"
        self.port = u.port or (443 if self.scheme == "https" else 80)
        self.prefix = u.path.rstrip("/")
        self.timeout = timeout
        self.conn: Optional[http.client.HTTPConnection] = None

    def _connect(self) -> http.client.HTTPConnection:
        cls = http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection
        return cls(self.host, self.port, timeout=self.timeout)

    def close(self) -> None:
        if self.conn is not None:
            try:
                self.conn.close()
            except Exception:
                pass
            self.conn = None

    def request(self, method: str, path: str, body: Optional[bytes] = None,
                headers: Optional[Dict[str, str]] = None) -> Tuple[int, Dict[str, str], bytes, float]:
        hdrs = {"Accept": "application/json"}
        if headers:
            hdrs.update(headers)
        t0 = time.perf_counter()
        try:
            if self.conn is None:
                self.conn = self._connect()
            self.conn.request(method, self.prefix + path, body=body, headers=hdrs)
            resp = self.conn.getresponse()
            data = resp.read()
            ms = (time.perf_counter() - t0) * 1000.0
            if resp.getheader("Connection", "").lower() == "close":
                self.close()
            return resp.status, {k.lower(): v for k, v in resp.getheaders()}, data, ms
        except (OSError, http.client.HTTPException):
            self.close()
            return 0, {}, b"", (time.perf_counter() - t0) * 1000.0


def status_bucket(status: int) -> str:
    return "conn_error" if status == 0 else f"{status // 100}xx"


# --------------------------------------------------------------------------- #
# Built-in mock API (used when no live server is reachable)
# --------------------------------------------------------------------------- #
class MockBackendServer:
    """In-process mock REST API.

    Routes: GET /health, GET /api/items, GET /api/items/<id>, POST /api/items.
    Simulates latency (with a heavy tail), random 503s, per-client rate limiting
    (429 + Retry-After), strict payload validation (400/413/422).
    """

    def __init__(self, latency_ms: Tuple[float, float] = (2.0, 8.0), error_rate: float = 0.002,
                 rate_limit_per_sec: Optional[int] = None, max_body_bytes: int = 1_000_000,
                 host: str = "127.0.0.1", port: int = 0, seed: Optional[int] = None):
        self.latency_ms = latency_ms
        self.error_rate = error_rate
        self.rate_limit = rate_limit_per_sec
        self.max_body = max_body_bytes
        self.host, self.port = host, port
        self.rng = random.Random(seed)
        self._hits: Dict[str, deque] = {}
        self._lock = threading.Lock()
        self._server: Optional[ThreadingHTTPServer] = None
        self.url = ""

    # -- helpers ----------------------------------------------------------- #
    def _rate_limited(self, client: str) -> bool:
        if not self.rate_limit:
            return False
        now = time.monotonic()
        with self._lock:
            q = self._hits.setdefault(client, deque())
            while q and now - q[0] > 1.0:
                q.popleft()
            if len(q) >= self.rate_limit:
                return True
            q.append(now)
            return False

    def _sleep(self) -> None:
        with self._lock:
            lat = self.rng.uniform(*self.latency_ms)
            if self.rng.random() < 0.01:  # 1% slow tail
                lat *= 8
        time.sleep(lat / 1000.0)

    def _fail(self) -> bool:
        with self._lock:
            return self.rng.random() < self.error_rate

    # -- lifecycle --------------------------------------------------------- #
    def start(self) -> str:
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            disable_nagle_algorithm = True  # avoid 40 ms delayed-ACK stalls on header/body split writes

            def log_message(self, *a, **k):  # silence
                pass

            def _send(self, code: int, obj: Any, extra: Optional[Dict[str, str]] = None) -> None:
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                for k, v in (extra or {}).items():
                    self.send_header(k, v)
                self.end_headers()
                self.wfile.write(body)

            def _gate(self) -> bool:
                if outer._rate_limited(self.client_address[0]):
                    self._send(429, {"error": "rate_limited"}, {"Retry-After": "1"})
                    return True
                return False

            def do_GET(self):  # noqa: N802
                if self.path.startswith("/health"):
                    return self._send(200, {"status": "ok"})
                if self._gate():
                    return
                outer._sleep()
                if outer._fail():
                    return self._send(503, {"error": "unavailable"})
                path = self.path.split("?", 1)[0]
                if path == "/api/locations":
                    locs = [{"location_id": f"IN-LOC-{i:02d}", "name": f"City-{i}", "state": "TS"} for i in range(30)]
                    return self._send(200, {"locations": locs})
                if path.startswith("/api/weather/"):
                    loc = path.rsplit("/", 1)[1]
                    return self._send(200, {"location_id": loc, "tmax": 31.0, "unit": "degC", "source": "IMD"})
                if path == "/api/alerts":
                    return self._send(200, {"alerts": []})
                if path == "/api/items":
                    return self._send(200, {"items": [{"id": i, "name": f"item-{i}", "price": i * 1.5}
                                                      for i in range(20)]})
                if path.startswith("/api/items/"):
                    iid = path.rsplit("/", 1)[1]
                    if not iid.isdigit():
                        return self._send(400, {"error": "bad id"})
                    return self._send(200, {"id": int(iid), "name": f"item-{iid}", "price": int(iid) * 1.5})
                return self._send(404, {"error": "not found"})

            def do_POST(self):  # noqa: N802
                length = int(self.headers.get("Content-Length") or 0)
                remaining = length
                chunks: List[bytes] = []
                while remaining > 0:  # always drain so keep-alive stays in sync
                    chunk = self.rfile.read(min(65536, remaining))
                    if not chunk:
                        break
                    remaining -= len(chunk)
                    if length <= outer.max_body:
                        chunks.append(chunk)
                if self._gate():
                    return
                if length > outer.max_body:
                    return self._send(413, {"error": "payload too large"})
                outer._sleep()
                if outer._fail():
                    return self._send(503, {"error": "unavailable"})
                req_path = self.path.split("?", 1)[0]
                if req_path not in ("/api/items", "/api/chat"):
                    return self._send(404, {"error": "not found"})
                try:
                    data = json.loads(b"".join(chunks).decode("utf-8"))
                except (ValueError, UnicodeDecodeError, RecursionError):
                    return self._send(400, {"error": "invalid json"})
                if not isinstance(data, dict):
                    return self._send(422, {"error": "body must be an object"})
                if req_path == "/api/chat":
                    query = data.get("query")
                    lang = data.get("language", "en")
                    if not isinstance(query, str) or not 1 <= len(query) <= 500:
                        return self._send(422, {"error": "query must be 1-500 chars"})
                    if not isinstance(lang, str) or len(lang) > 10:
                        return self._send(422, {"error": "invalid language"})
                    return self._send(200, {"answer_text": "Max temp 31 degC (IMD).", "intent": "forecast", "evidence": []})
                name, price = data.get("name"), data.get("price")
                if not isinstance(name, str) or not 1 <= len(name) <= 100:
                    return self._send(422, {"error": "name must be 1-100 chars"})
                if isinstance(price, bool) or not isinstance(price, (int, float)) or price < 0:
                    return self._send(422, {"error": "price must be a non-negative number"})
                return self._send(201, {"id": random.randint(1, 10**6), "name": name, "price": price})

        class Server(ThreadingHTTPServer):
            daemon_threads = True
            request_queue_size = 512

        self._server = Server((self.host, self.port), Handler)
        self.port = self._server.server_address[1]
        threading.Thread(target=self._server.serve_forever, daemon=True).start()
        self.url = f"http://{self.host}:{self.port}"
        return self.url

    def stop(self) -> None:
        if self._server:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


# --------------------------------------------------------------------------- #
# Load generator
# --------------------------------------------------------------------------- #
def build_request(rng: random.Random, post_ratio: float,
                  paths: Optional[Dict[str, str]] = None) -> Tuple[str, str, Optional[bytes], Dict[str, str]]:
    """Pick the next request: POST (post_ratio), GET one item/location (25% of reads) or GET the list."""
    p = {"list": "/api/locations", "item": "/api/weather/{id}", "post": "/api/chat", **(paths or {})}
    r = rng.random()
    if r < post_ratio:
        if p["post"].endswith("/chat"):
            cities = ["IN-TS-HYD", "IN-TN-CHN", "IN-MH-MUM", "IN-DL-DEL", "IN-KA-BLR"]
            body = json.dumps({"query": "Will it rain tomorrow?", "location_id": rng.choice(cities), "language": "en"}).encode()
        else:
            body = json.dumps({"name": f"bench-{rng.randint(1, 10**6)}", "price": round(rng.uniform(1, 500), 2)}).encode()
        return "POST", p["post"], body, {"Content-Type": "application/json"}
    if r < post_ratio + (1 - post_ratio) * 0.25:
        return "GET", p["item"].replace("{id}", str(rng.randint(1, 30))), None, {}
    return "GET", p["list"], None, {}


def run_load(url: str, concurrency: int, iterations: int, duration: float, warmup: int,
             post_ratio: float, seed: int, timeout: float, paths: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    paths = paths or {}
    lock = threading.Lock()
    state = {"issued": 0}
    lat: List[float] = []
    statuses: Counter = Counter()
    deadline = [0.0]

    def next_ticket() -> bool:
        with lock:
            if duration > 0:
                return time.perf_counter() < deadline[0]
            if state["issued"] >= iterations:
                return False
            state["issued"] += 1
            return True

    def worker(idx: int, record: bool):
        rng = random.Random(seed * 1000 + idx)
        client = HttpClient(url, timeout=timeout)
        local_lat, local_st = [], Counter()
        while next_ticket():
            method, path, body, hdrs = build_request(rng, post_ratio, paths)
            status, _, _, ms = client.request(method, path, body, hdrs)
            local_lat.append(ms)
            local_st[status] += 1
        client.close()
        if record:
            with lock:
                lat.extend(local_lat)
                statuses.update(local_st)

    # warmup (not recorded)
    if warmup > 0:
        c = HttpClient(url, timeout=timeout)
        for _ in range(warmup):
            c.request("GET", paths.get("list", "/api/items"))
        c.close()

    deadline[0] = time.perf_counter() + duration
    t0 = time.perf_counter()
    threads = [threading.Thread(target=worker, args=(i, True)) for i in range(concurrency)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = time.perf_counter() - t0
    return {"latencies": lat, "statuses": statuses, "wall": wall}


def run(args: argparse.Namespace) -> Dict[str, Any]:
    server: Optional[MockBackendServer] = None
    mode = resolve_mode(args, lambda: http_probe(args.url.rstrip("/") + args.health_path), what=f"API {args.url}")
    notes: List[str] = []
    url = args.url
    if mode == "mock":
        server = MockBackendServer(seed=args.seed)
        url = server.start()
        notes.append(f"Mock mode: measured against the built-in mock API at {url} (synthetic latency 2-8 ms).")
    try:
        paths = {"list": args.list_path, "item": args.item_path, "post": args.post_path} if mode == "live" else None
        out = run_load(url, args.concurrency, args.iterations, args.duration, args.warmup,
                       args.post_ratio, args.seed, args.timeout, paths)
    finally:
        if server:
            server.stop()

    lat, statuses, wall = out["latencies"], out["statuses"], out["wall"]
    total = sum(statuses.values())
    buckets: Counter = Counter()
    for s, n in statuses.items():
        buckets[status_bucket(s)] += n
    errors = buckets.get("5xx", 0) + buckets.get("conn_error", 0)
    error_rate = 100.0 * errors / total if total else 100.0
    rps = total / wall if wall > 0 else 0.0
    from logger import latency_stats
    stats = latency_stats(lat)
    checks = [
        check("p99 latency", stats["p99"], "<=", args.p99_ms, "ms"),
        check("error rate (5xx + network)", error_rate, "<=", args.max_error_pct, "%"),
        check("throughput", rps, ">=", args.min_rps, "req/s"),
    ]
    result = make_result(
        DOMAIN, TEST_NAME, latencies_ms=lat, throughput=rps, throughput_unit="req/s", mode=mode,
        checks=checks, notes=notes,
        metrics={
            "total_requests": total,
            "duration_s": round(wall, 3),
            "error_rate_pct": error_rate,
            "status_breakdown": {status_bucket(s) if s == 0 else str(s): n for s, n in sorted(statuses.items())},
            "status_class_breakdown": dict(buckets),
        },
        params={"url": url if mode == "live" else "mock", "concurrency": args.concurrency,
                "iterations": args.iterations, "duration": args.duration, "post_ratio": args.post_ratio},
    )
    return report(result, args.output, args.quiet)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Backend load & throughput benchmark (RPS, p50/p95/p99, status breakdown).")
    add_common_args(ap, url_env="BACKEND_URL", default_url="http://localhost:8000",
                    default_concurrency=20, default_iterations=2000)
    ap.add_argument("--duration", type=float, default=0.0, help="Run for N seconds instead of --iterations")
    ap.add_argument("--warmup", type=int, default=20, help="Warm-up requests (not recorded)")
    ap.add_argument("--post-ratio", type=float, default=0.1, help="Fraction of POST requests (default 0.1)")
    ap.add_argument("--list-path", default="/api/locations", help="GET endpoint returning a list (default /api/locations)")
    ap.add_argument("--item-path", default="/api/weather/{id}", help="GET endpoint for one location; {id} is replaced (default /api/weather/{id})")
    ap.add_argument("--post-path", default="/api/chat", help="POST endpoint receiving JSON (default /api/chat)")
    ap.add_argument("--health-path", default="/health", help="Path used to probe whether the target is up")
    ap.add_argument("--timeout", type=float, default=10.0, help="Per-request timeout in seconds")
    ap.add_argument("--p99-ms", type=float, default=500.0, help="Pass threshold: p99 latency (default 500 ms)")
    ap.add_argument("--max-error-pct", type=float, default=1.0, help="Pass threshold: error rate %% (default 1)")
    ap.add_argument("--min-rps", type=float, default=50.0, help="Pass threshold: minimum RPS (default 50)")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return exit_code(run(args))


# --------------------------------------------------------------------------- #
# pytest smoke test + optional Locust user
# --------------------------------------------------------------------------- #
def test_smoke_mock(tmp_path):  # pragma: no cover - exercised by pytest
    res = run(build_parser().parse_args(["--mock", "--iterations", "60", "--concurrency", "4",
                                          "--warmup", "2", "--output", str(tmp_path), "--quiet"]))
    assert res["status"] in ("pass", "fail") and res["metrics"]["total_requests"] == 60


if "locust" in sys.modules:  # only when loaded by `locust -f`
    from locust import HttpUser, between, task  # type: ignore

    class ApiUser(HttpUser):
        wait_time = between(0.0, 0.1)

        @task(7)
        def list_items(self):
            self.client.get("/api/items")

        @task(2)
        def get_item(self):
            self.client.get(f"/api/items/{random.randint(1, 1000)}", name="/api/items/[id]")

        @task(1)
        def create_item(self):
            self.client.post("/api/items", json={"name": f"bench-{random.randint(1, 10**6)}", "price": 9.99})


if __name__ == "__main__":
    sys.exit(main())
