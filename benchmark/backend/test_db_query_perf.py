#!/usr/bin/env python3
"""
Database read/write, connection-pool and query-execution benchmark.

Phases (each reports p50/p95/p99 latency and QPS):
  1. point_read   - SELECT by primary key
  2. range_query  - indexed range scan + ORDER BY + LIMIT
  3. aggregate    - GROUP BY aggregation over the table
  4. insert       - single-row INSERT + COMMIT
  5. update       - single-row UPDATE + COMMIT
  6. mixed        - 80% reads / 20% writes under full concurrency (headline numbers)

Connection-pool behaviour is measured through ``pool_wait`` (time spent waiting
to acquire a connection) so you can see saturation when --concurrency exceeds
--pool-size.

Databases:
  * SQLite  (default, stdlib, no setup):   --db-url sqlite:///:memory:   or sqlite:////tmp/bench.db
  * Postgres (needs `pip install psycopg[binary]`):  --db-url postgresql://user:pass@localhost:5432/dbname

The benchmark creates (and drops) its own uniquely named table, so existing data is never touched.

Run:
    python test_db_query_perf.py --mock
    python test_db_query_perf.py --db-url postgresql://bench:bench@localhost/bench --concurrency 32 --pool-size 16
    pytest test_db_query_perf.py --benchmark-only        # pytest-benchmark micro-benchmarks (SQLite)
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import queue
import random
import sqlite3
import sys
import tempfile
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from logger import (add_common_args, check, exit_code, latency_stats, make_result,  # noqa: E402
                    report)

DOMAIN = "backend"
TEST_NAME = "db_query_perf"


# --------------------------------------------------------------------------- #
# Dialects + pool
# --------------------------------------------------------------------------- #
class Dialect:
    def __init__(self, name: str, ph: str, connect: Callable[[], Any], create_sql: str, cleanup: Callable[[], None]):
        self.name, self.ph, self.connect, self.create_sql, self.cleanup = name, ph, connect, create_sql, cleanup


def make_dialect(db_url: str, table: str) -> Dialect:
    if db_url.startswith("sqlite"):
        path = db_url.split("sqlite:///", 1)[1] if "sqlite:///" in db_url else ""
        tmp: Optional[str] = None
        if path in ("", ":memory:"):
            fd, tmp = tempfile.mkstemp(prefix="bench_db_", suffix=".sqlite")
            os.close(fd)
            path = tmp  # real file so that several pooled connections share one DB

        def connect() -> sqlite3.Connection:
            c = sqlite3.connect(path, timeout=10, check_same_thread=False, isolation_level=None)
            c.execute("PRAGMA journal_mode=WAL")
            c.execute("PRAGMA synchronous=NORMAL")
            return c

        def cleanup() -> None:
            if tmp:
                for suffix in ("", "-wal", "-shm"):
                    try:
                        os.remove(tmp + suffix)
                    except OSError:
                        pass

        create = (f"CREATE TABLE {table} (id INTEGER PRIMARY KEY AUTOINCREMENT, name TEXT NOT NULL, "
                  f"category INTEGER NOT NULL, value REAL NOT NULL, created_at REAL NOT NULL)")
        return Dialect("sqlite", "?", connect, create, cleanup)

    if db_url.startswith(("postgres://", "postgresql://")):
        try:
            import psycopg  # type: ignore
        except ImportError:
            raise SystemExit("PostgreSQL needs psycopg: pip install 'psycopg[binary]'")

        def connect():
            c = psycopg.connect(db_url, autocommit=True)
            return c

        create = (f"CREATE TABLE {table} (id SERIAL PRIMARY KEY, name TEXT NOT NULL, "
                  f"category INTEGER NOT NULL, value DOUBLE PRECISION NOT NULL, created_at DOUBLE PRECISION NOT NULL)")
        return Dialect("postgresql", "%s", connect, create, lambda: None)

    raise SystemExit(f"Unsupported --db-url scheme: {db_url!r} (use sqlite:/// or postgresql://)")


class Pool:
    """Minimal blocking connection pool that records acquire-wait time."""

    def __init__(self, factory: Callable[[], Any], size: int):
        self.q: "queue.Queue[Any]" = queue.Queue()
        self.size = size
        self.waits: List[float] = []
        self._lock = threading.Lock()
        for _ in range(size):
            self.q.put(factory())

    def acquire(self) -> Any:
        t0 = time.perf_counter()
        conn = self.q.get()
        w = (time.perf_counter() - t0) * 1000.0
        with self._lock:
            self.waits.append(w)
        return conn

    def release(self, conn: Any) -> None:
        self.q.put(conn)

    def close(self) -> None:
        while not self.q.empty():
            try:
                self.q.get_nowait().close()
            except Exception:
                pass


# --------------------------------------------------------------------------- #
# Benchmark phases
# --------------------------------------------------------------------------- #
def run_phase(pool: Pool, workers: int, total_ops: int, op: Callable[[Any, random.Random], None],
              seed: int) -> Dict[str, Any]:
    lat: List[float] = []
    errors = [0]
    lock = threading.Lock()
    counter = [0]

    def worker(idx: int):
        rng = random.Random(seed + idx)
        local: List[float] = []
        err = 0
        while True:
            with lock:
                if counter[0] >= total_ops:
                    break
                counter[0] += 1
            conn = pool.acquire()
            t0 = time.perf_counter()
            try:
                op(conn, rng)
            except Exception:
                err += 1
            finally:
                local.append((time.perf_counter() - t0) * 1000.0)
                pool.release(conn)
        with lock:
            lat.extend(local)
            errors[0] += err

    t0 = time.perf_counter()
    ts = [threading.Thread(target=worker, args=(i,)) for i in range(workers)]
    for t in ts:
        t.start()
    for t in ts:
        t.join()
    wall = time.perf_counter() - t0
    return {"latencies": lat, "errors": errors[0], "qps": len(lat) / wall if wall > 0 else 0.0, "wall": wall}


def run(args: argparse.Namespace) -> Dict[str, Any]:
    table = f"bench_items_{uuid.uuid4().hex[:8]}"
    db_url = args.db_url or "sqlite:///:memory:"
    mode = "live" if (args.live or (not args.mock and not db_url.startswith("sqlite"))) else "mock"
    if args.mock:
        db_url = "sqlite:///:memory:"
    dialect = make_dialect(db_url, table)
    ph = dialect.ph
    notes: List[str] = []
    if mode == "mock":
        notes.append("Mock mode: ran against a temporary local SQLite database (WAL). "
                     "Pass --db-url postgresql://... to benchmark a real server.")

    setup = dialect.connect()
    setup.execute(dialect.create_sql)
    setup.execute(f"CREATE INDEX {table}_cat ON {table}(category, created_at)")
    rng0 = random.Random(args.seed)
    now = time.time()
    rows = [(f"seed-{i}", rng0.randint(0, 99), rng0.random() * 1000, now - rng0.random() * 86400)
            for i in range(args.rows)]
    if dialect.name == "sqlite":
        setup.execute("BEGIN")
        setup.executemany(f"INSERT INTO {table}(name, category, value, created_at) VALUES ({ph},{ph},{ph},{ph})", rows)
        setup.execute("COMMIT")
    else:
        cur = setup.cursor()
        cur.executemany(f"INSERT INTO {table}(name, category, value, created_at) VALUES ({ph},{ph},{ph},{ph})", rows)
    setup.close()

    pool = Pool(dialect.connect, args.pool_size)
    n = args.iterations
    max_id = args.rows

    def fetch(conn, sql, params=()):
        cur = conn.cursor()
        cur.execute(sql, params)
        out = cur.fetchall()
        cur.close()
        return out

    def op_point(conn, rng):
        fetch(conn, f"SELECT id, name, value FROM {table} WHERE id = {ph}", (rng.randint(1, max_id),))

    def op_range(conn, rng):
        fetch(conn, f"SELECT id, value FROM {table} WHERE category = {ph} ORDER BY created_at DESC LIMIT 50",
              (rng.randint(0, 99),))

    def op_agg(conn, rng):
        fetch(conn, f"SELECT category, COUNT(*), AVG(value) FROM {table} GROUP BY category")

    def op_insert(conn, rng):
        cur = conn.cursor()
        cur.execute(f"INSERT INTO {table}(name, category, value, created_at) VALUES ({ph},{ph},{ph},{ph})",
                    (f"new-{rng.randint(0, 10**9)}", rng.randint(0, 99), rng.random() * 1000, time.time()))
        cur.close()

    def op_update(conn, rng):
        cur = conn.cursor()
        cur.execute(f"UPDATE {table} SET value = value + 1 WHERE id = {ph}", (rng.randint(1, max_id),))
        cur.close()

    def op_mixed(conn, rng):
        r = rng.random()
        if r < 0.65:
            op_point(conn, rng)
        elif r < 0.80:
            op_range(conn, rng)
        elif r < 0.90:
            op_insert(conn, rng)
        else:
            op_update(conn, rng)

    workers = max(1, args.concurrency)
    phases = [("point_read", op_point, n), ("range_query", op_range, max(1, n // 2)),
              ("aggregate", op_agg, max(1, n // 10)), ("insert", op_insert, n),
              ("update", op_update, n), ("mixed", op_mixed, n * 2)]
    phase_metrics: Dict[str, Dict[str, Any]] = {}
    raw: Dict[str, Dict[str, Any]] = {}
    try:
        run_phase(pool, workers, min(50, n), op_point, args.seed)  # warmup
        pool.waits.clear()
        for name, op, count in phases:
            if name == "mixed":
                pool.waits.clear()
            r = run_phase(pool, workers, count, op, args.seed)
            raw[name] = r
            s = latency_stats(r["latencies"])
            phase_metrics[name] = {"p50_ms": s["p50"], "p95_ms": s["p95"], "p99_ms": s["p99"],
                                   "qps": round(r["qps"], 1), "errors": r["errors"]}
        wait_stats = latency_stats(pool.waits)
    finally:
        pool.close()
        try:
            c = dialect.connect()
            c.execute(f"DROP TABLE IF EXISTS {table}")
            c.close()
        except Exception:
            pass
        dialect.cleanup()

    mixed = raw["mixed"]
    total_errors = sum(p["errors"] for p in phase_metrics.values())
    reads_p99 = phase_metrics["point_read"]["p99_ms"]
    writes_p99 = phase_metrics["insert"]["p99_ms"]
    checks = [
        check("point-read p99", reads_p99, "<=", args.read_p99_ms, "ms"),
        check("insert p99", writes_p99, "<=", args.write_p99_ms, "ms"),
        check("pool wait p95 (mixed)", wait_stats["p95"], "<=", args.pool_wait_p95_ms, "ms"),
        check("query errors", total_errors, "==", 0, ""),
    ]
    result = make_result(
        DOMAIN, TEST_NAME, latencies_ms=mixed["latencies"], throughput=mixed["qps"], throughput_unit="queries/s",
        mode=mode, checks=checks, notes=notes,
        metrics={"dialect": dialect.name, "rows_seeded": args.rows, "pool_size": args.pool_size,
                 "workers": workers, "pool_wait_p50_ms": wait_stats["p50"], "pool_wait_p95_ms": wait_stats["p95"],
                 "pool_wait_p99_ms": wait_stats["p99"], "phases": phase_metrics},
        params={"db_url": db_url if mode == "live" else "sqlite (temp)", "iterations": n,
                "concurrency": workers, "pool_size": args.pool_size, "rows": args.rows},
    )
    if not args.quiet:
        from logger import format_table
        print("\nPer-phase results")
        print(format_table(["phase", "p50 ms", "p95 ms", "p99 ms", "QPS", "errors"],
                           [[k, v["p50_ms"], v["p95_ms"], v["p99_ms"], v["qps"], v["errors"]]
                            for k, v in phase_metrics.items()]))
    return report(result, args.output, args.quiet)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Database read/write, connection-pool and query benchmark.")
    add_common_args(ap, default_concurrency=8, default_iterations=1000, with_url=False)
    ap.add_argument("--db-url", default=os.environ.get("DATABASE_URL"),
                    help="sqlite:///path | sqlite:///:memory: | postgresql://user:pass@host/db (env: DATABASE_URL)")
    ap.add_argument("--pool-size", type=int, default=int(os.environ.get("DB_POOL_SIZE", 8)),
                    help="Connections in the pool (default 8). Set below --concurrency to see pool saturation.")
    ap.add_argument("--rows", type=int, default=5000, help="Rows to seed (default 5000)")
    ap.add_argument("--read-p99-ms", type=float, default=50.0, help="Pass threshold: point-read p99 (default 50 ms)")
    ap.add_argument("--write-p99-ms", type=float, default=100.0, help="Pass threshold: insert p99 (default 100 ms)")
    ap.add_argument("--pool-wait-p95-ms", type=float, default=50.0, help="Pass threshold: pool wait p95 (default 50 ms)")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    return exit_code(run(build_parser().parse_args(argv)))


# --------------------------------------------------------------------------- #
# pytest entry points
# --------------------------------------------------------------------------- #
def test_smoke_mock(tmp_path):  # pragma: no cover
    res = run(build_parser().parse_args(["--mock", "--iterations", "40", "--rows", "300", "--concurrency", "4",
                                          "--pool-size", "4", "--output", str(tmp_path), "--quiet"]))
    assert res["metrics"]["phases"]["mixed"]["errors"] == 0


if importlib.util.find_spec("pytest_benchmark") is not None:
    import pytest  # type: ignore

    @pytest.fixture(scope="module")
    def sqlite_conn():
        conn = sqlite3.connect(":memory:")
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, v REAL)")
        conn.executemany("INSERT INTO t(v) VALUES (?)", [(i * 0.5,) for i in range(10000)])
        yield conn
        conn.close()

    def test_pytest_benchmark_point_read(benchmark, sqlite_conn):
        benchmark(lambda: sqlite_conn.execute("SELECT v FROM t WHERE id = ?", (5000,)).fetchone())

    def test_pytest_benchmark_aggregate(benchmark, sqlite_conn):
        benchmark(lambda: sqlite_conn.execute("SELECT COUNT(*), AVG(v) FROM t").fetchone())


if __name__ == "__main__":
    sys.exit(main())
