#!/usr/bin/env python3
"""
LLM inference-speed benchmark: Time-to-First-Token (TTFT), Inter-Token Latency (ITL),
decode throughput (tokens/s) and GPU VRAM usage.

This file also hosts the model clients shared by the other two LLM scripts
(``test_task_accuracy.py`` and ``test_structured_output.py`` import from here):

  * ``mock``    - deterministic synthetic model with virtual timing (no GPU, no server, no packages)
  * ``openai``  - any OpenAI-compatible streaming server (vLLM, TGI, llama.cpp, Ollama, ...)
  * ``hf``      - Hugging Face Transformers in-process (needs torch + transformers)

Backend selection: ``--backend auto`` (default) uses ``openai`` when --api-url answers, otherwise ``mock``.

Run:
    python test_inference_speed.py --mock
    python test_inference_speed.py --backend openai --api-url http://localhost:8000/v1 --model my-finetuned --concurrency 8 --iterations 64
    python test_inference_speed.py --backend hf --model ./checkpoints/my-finetuned --iterations 20
"""
from __future__ import annotations

import argparse
import http.client
import json
import os
import random
import subprocess
import sys
import threading
import time
import zlib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
from logger import (add_common_args, check, exit_code, http_probe, latency_stats,  # noqa: E402
                    make_result, report)

DOMAIN = "llm_finetune"
TEST_NAME = "inference_speed"
HERE = Path(__file__).resolve().parent


# --------------------------------------------------------------------------- #
# Generation result + clients
# --------------------------------------------------------------------------- #
@dataclass
class GenResult:
    text: str
    ttft_ms: float
    itl_ms: List[float] = field(default_factory=list)
    n_tokens: int = 0
    total_ms: float = 0.0
    error: Optional[str] = None

    @property
    def decode_tps(self) -> Optional[float]:
        s = sum(self.itl_ms)
        return (len(self.itl_ms) / (s / 1000.0)) if s > 0 else None


LOREM = ("the model processes each request token by token while the scheduler batches work across "
         "available accelerators and returns a streamed answer to the caller").split()

MOCK_PROFILES = {
    # quality = probability that the mock answers a task correctly (used by accuracy / structured tests)
    "finetuned": {"quality": 0.90, "ttft": (140.0, 25.0), "itl": (14.0, 3.0), "vram_mb": 15360.0, "salt": 0x51},
    "base": {"quality": 0.55, "ttft": (135.0, 25.0), "itl": (14.0, 3.0), "vram_mb": 15360.0, "salt": 0xA7},
}
WRONG_ANSWERS = ["I'm not sure about that.", "That depends on your situation.", "Please contact support for details.",
                 "Could you provide more information?"]


def corrupt_text(gold: str, rng: random.Random) -> str:
    words = gold.split()
    if len(words) <= 2 or rng.random() < 0.35:
        return rng.choice(WRONG_ANSWERS)
    kept = [w for w in words if rng.random() > 0.3] or words[:1]
    return " ".join(kept)


def corrupt_json(gold: str, rng: random.Random) -> str:
    mode = rng.choice(["fence", "missing_key", "extra_text", "wrong_type", "truncate"])
    try:
        obj = json.loads(gold)
    except ValueError:
        return gold[:-2]
    if mode == "fence":
        return f"```json\n{gold}\n```"
    if mode == "extra_text":
        return f"Sure! Here is the JSON you asked for: {gold}"
    if mode == "truncate":
        return gold[: max(1, len(gold) - 3)]
    if isinstance(obj, dict) and obj:
        key = rng.choice(list(obj))
        if mode == "missing_key":
            obj.pop(key)
        else:  # wrong_type
            obj[key] = [obj[key]] if not isinstance(obj[key], list) else str(obj[key])
        return json.dumps(obj)
    return gold[:-1]


def estimate_tokens(text: str) -> int:
    return max(1, int(round(len(text.split()) * 1.3)))


class MockClient:
    """Deterministic synthetic model. Same prompt + role + seed -> same answer and timings.

    Pass ``meta={"gold": str, "kind": "text|json", "bad": str}`` so the mock can produce a correct
    or a degraded answer; real clients ignore ``meta``. Timing is *virtual* (no sleeping).
    """
    name = "mock"

    def __init__(self, role: str = "finetuned", seed: int = 1234, model: Optional[str] = None):
        self.role = role if role in MOCK_PROFILES else "finetuned"
        self.profile = MOCK_PROFILES[self.role]
        self.seed = seed
        self.model = model or f"mock-{self.role}"

    def generate(self, prompt: str, max_tokens: int = 128, temperature: float = 0.0,
                 meta: Optional[Dict[str, Any]] = None) -> GenResult:
        meta = meta or {}
        key = zlib.crc32(prompt.encode()) ^ (self.seed * 2654435761 & 0xFFFFFFFF) ^ self.profile["salt"] \
            ^ (meta.get("run", 0) * 7919)
        rng = random.Random(key)
        gold = meta.get("gold")
        if gold is None:
            n = rng.randint(24, max(25, min(max_tokens, 120)))
            text = " ".join(rng.choice(LOREM) for _ in range(int(n / 1.3)))
        elif rng.random() < self.profile["quality"]:
            text = gold
        elif meta.get("bad") is not None:
            text = meta["bad"]
        elif meta.get("kind") == "json":
            text = corrupt_json(gold, rng)
        else:
            text = corrupt_text(gold, rng)
        words = text.split()
        n_tok = estimate_tokens(text)
        if n_tok > max_tokens:
            words = words[: max(1, int(max_tokens / 1.3))]
            text, n_tok = " ".join(words), max_tokens
        mu, sd = self.profile["ttft"]
        ttft = max(5.0, rng.gauss(mu, sd) * (1 + len(prompt) / 4000.0))
        imu, isd = self.profile["itl"]
        itl = []
        for _ in range(max(0, n_tok - 1)):
            v = max(1.0, rng.gauss(imu, isd))
            if rng.random() < 0.02:
                v *= 4.0  # occasional scheduler hiccup
            itl.append(v)
        return GenResult(text=text, ttft_ms=ttft, itl_ms=itl, n_tokens=n_tok, total_ms=ttft + sum(itl))

    def peak_vram_mb(self) -> Optional[float]:
        return self.profile["vram_mb"]


class OpenAIClient:
    """Streaming client for any OpenAI-compatible /chat/completions endpoint (stdlib only)."""
    name = "openai"

    def __init__(self, base_url: str, model: str, api_key: Optional[str] = None, timeout: float = 120.0):
        u = urlparse(base_url)
        self.scheme, self.host = u.scheme or "http", u.hostname or "localhost"
        self.port = u.port or (443 if self.scheme == "https" else 80)
        self.prefix = u.path.rstrip("/")
        self.model, self.api_key, self.timeout = model, api_key, timeout

    def generate(self, prompt: str, max_tokens: int = 128, temperature: float = 0.0,
                 meta: Optional[Dict[str, Any]] = None) -> GenResult:
        cls = http.client.HTTPSConnection if self.scheme == "https" else http.client.HTTPConnection
        body = json.dumps({"model": self.model, "messages": [{"role": "user", "content": prompt}],
                           "max_tokens": max_tokens, "temperature": temperature, "stream": True,
                           "stream_options": {"include_usage": True}})
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        t0 = time.perf_counter()
        stamps: List[float] = []
        pieces: List[str] = []
        usage_tokens: Optional[int] = None
        try:
            conn = cls(self.host, self.port, timeout=self.timeout)
            conn.request("POST", self.prefix + "/chat/completions", body=body, headers=headers)
            resp = conn.getresponse()
            if resp.status != 200:
                err = resp.read()[:300].decode("utf-8", "replace")
                conn.close()
                return GenResult("", 0.0, error=f"HTTP {resp.status}: {err}")
            while True:
                line = resp.readline()
                if not line:
                    break
                line = line.strip()
                if not line.startswith(b"data:"):
                    continue
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    break
                obj = json.loads(payload)
                if obj.get("usage"):
                    usage_tokens = obj["usage"].get("completion_tokens")
                for ch in obj.get("choices") or []:
                    piece = (ch.get("delta") or {}).get("content") or ch.get("text") or ""
                    if piece:
                        stamps.append(time.perf_counter())
                        pieces.append(piece)
            conn.close()
        except (OSError, http.client.HTTPException, ValueError) as exc:
            return GenResult("", 0.0, error=f"{type(exc).__name__}: {exc}")
        end = time.perf_counter()
        if not stamps:
            return GenResult("", 0.0, error="empty stream")
        itl = [(b - a) * 1000.0 for a, b in zip(stamps, stamps[1:])]
        return GenResult("".join(pieces), (stamps[0] - t0) * 1000.0, itl, usage_tokens or len(stamps),
                         (end - t0) * 1000.0)

    def peak_vram_mb(self) -> Optional[float]:
        return gpu_memory_mb()


class HFClient:
    """In-process Hugging Face Transformers client with token streaming (needs torch + transformers)."""
    name = "hf"

    def __init__(self, model_path: str, use_chat_template: bool = True):
        try:
            import torch  # type: ignore
            from transformers import AutoModelForCausalLM, AutoTokenizer  # type: ignore
        except ImportError as exc:
            raise SystemExit(f"--backend hf needs torch + transformers: pip install torch transformers ({exc})")
        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(model_path)
        kwargs: Dict[str, Any] = {"torch_dtype": "auto"}
        if torch.cuda.is_available():
            kwargs["device_map"] = "auto"
        self.model = AutoModelForCausalLM.from_pretrained(model_path, **kwargs)
        self.model.eval()
        self.use_chat_template = use_chat_template and getattr(self.tok, "chat_template", None)
        self._lock = threading.Lock()
        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()

    def generate(self, prompt: str, max_tokens: int = 128, temperature: float = 0.0,
                 meta: Optional[Dict[str, Any]] = None) -> GenResult:
        from transformers import TextIteratorStreamer  # type: ignore
        text_in = prompt
        if self.use_chat_template:
            text_in = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                                   add_generation_prompt=True)
        with self._lock:  # one generation at a time on a single model instance
            inputs = self.tok(text_in, return_tensors="pt").to(self.model.device)
            streamer = TextIteratorStreamer(self.tok, skip_prompt=True, skip_special_tokens=True)
            kwargs: Dict[str, Any] = dict(**inputs, max_new_tokens=max_tokens, streamer=streamer,
                                          do_sample=temperature > 0)
            if temperature > 0:
                kwargs["temperature"] = temperature
            t0 = time.perf_counter()
            th = threading.Thread(target=self.model.generate, kwargs=kwargs)
            th.start()
            stamps, pieces = [], []
            for piece in streamer:
                if piece:
                    stamps.append(time.perf_counter())
                    pieces.append(piece)
            th.join()
            end = time.perf_counter()
        if not stamps:
            return GenResult("", 0.0, error="empty generation")
        counts = [max(1, len(self.tok.encode(p, add_special_tokens=False))) for p in pieces]
        itl: List[float] = []
        for i in range(1, len(stamps)):
            gap = (stamps[i] - stamps[i - 1]) * 1000.0
            itl.extend([gap / counts[i]] * counts[i])  # chunks can hold >1 token: spread the gap
        return GenResult("".join(pieces), (stamps[0] - t0) * 1000.0, itl, sum(counts), (end - t0) * 1000.0)

    def peak_vram_mb(self) -> Optional[float]:
        if self.torch.cuda.is_available():
            return self.torch.cuda.max_memory_allocated() / (1024 * 1024)
        return None


def gpu_memory_mb() -> Optional[float]:
    """Total used VRAM across GPUs via nvidia-smi (None when unavailable)."""
    try:
        out = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=5)
        vals = [float(x) for x in out.stdout.split() if x.strip()]
        return sum(vals) if out.returncode == 0 and vals else None
    except (OSError, ValueError, subprocess.SubprocessError):
        return None


# --------------------------------------------------------------------------- #
# Shared CLI + factory
# --------------------------------------------------------------------------- #
def add_llm_args(ap: argparse.ArgumentParser, *, default_concurrency: int = 4, default_iterations: int = 50) -> None:
    add_common_args(ap, with_url=False, default_concurrency=default_concurrency, default_iterations=default_iterations)
    ap.add_argument("--backend", choices=["auto", "mock", "openai", "hf"], default="auto",
                    help="auto: openai if --api-url answers, else mock (default)")
    ap.add_argument("--api-url", default=os.environ.get("LLM_API_URL"),
                    help="OpenAI-compatible base URL incl. /v1 (env: LLM_API_URL)")
    ap.add_argument("--api-key", default=os.environ.get("LLM_API_KEY"), help="Bearer token (env: LLM_API_KEY)")
    ap.add_argument("--model", default=os.environ.get("FINETUNED_MODEL", "finetuned"),
                    help="Fine-tuned model: served name (openai) or path / HF id (hf) (env: FINETUNED_MODEL)")
    ap.add_argument("--base-model", default=os.environ.get("BASE_MODEL", "base"),
                    help="Base model for comparisons (env: BASE_MODEL)")
    ap.add_argument("--base-api-url", default=os.environ.get("BASE_LLM_API_URL"),
                    help="Separate server for the base model (default: same as --api-url)")
    ap.add_argument("--max-tokens", type=int, default=128, help="Max new tokens per request (default 128)")
    ap.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature (default 0.0)")
    ap.add_argument("--dataset", default=str(HERE / "eval_dataset.jsonl"), help="JSONL: prompt, expected_output, domain_tag")
    ap.add_argument("--limit", type=int, default=0, help="Only use the first N dataset rows (0 = all)")


def resolve_backend(args: argparse.Namespace) -> str:
    if args.mock:
        return "mock"
    if args.backend != "auto":
        return args.backend
    if args.api_url and http_probe(args.api_url.rstrip("/") + "/models"):
        return "openai"
    if args.live:
        raise SystemExit("--live needs --api-url (OpenAI-compatible server) or --backend hf --model <path>")
    print("[bench] no reachable LLM server (--api-url) -> falling back to MOCK backend "
          "(use --backend openai|hf for real numbers)", file=sys.stderr)
    return "mock"


def build_client(args: argparse.Namespace, role: str, backend: str):
    """role: 'finetuned' or 'base'."""
    if backend == "mock":
        return MockClient(role, args.seed)
    model = args.model if role == "finetuned" else args.base_model
    if backend == "openai":
        url = args.api_url if role == "finetuned" else (args.base_api_url or args.api_url)
        if not url:
            raise SystemExit("--api-url is required for --backend openai")
        return OpenAIClient(url, model, args.api_key)
    if backend == "hf":
        return HFClient(model)
    raise SystemExit(f"unknown backend {backend}")


def load_dataset(path: str, limit: int = 0) -> List[Dict[str, Any]]:
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f"dataset not found: {p}")
    rows = [json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()]
    return rows[:limit] if limit else rows


# --------------------------------------------------------------------------- #
# Benchmark
# --------------------------------------------------------------------------- #
def run(args: argparse.Namespace) -> Dict[str, Any]:
    backend = resolve_backend(args)
    mode = "mock" if backend == "mock" else "live"
    client = build_client(args, "finetuned", backend)
    rows = load_dataset(args.dataset, args.limit)
    prompts = [r["prompt"] for r in rows]
    notes: List[str] = []

    for i in range(args.warmup):
        client.generate(prompts[i % len(prompts)], args.max_tokens, args.temperature, {"run": -1})

    jobs = [(i, prompts[i % len(prompts)]) for i in range(args.iterations)]
    results: List[GenResult] = []
    t0 = time.perf_counter()
    if backend == "openai" and args.concurrency > 1:
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            results = list(ex.map(lambda j: client.generate(j[1], args.max_tokens, args.temperature, {"run": j[0]}), jobs))
        wall = time.perf_counter() - t0
    else:
        for i, p in jobs:
            results.append(client.generate(p, args.max_tokens, args.temperature, {"run": i}))
        wall = time.perf_counter() - t0
        if backend == "mock":  # virtual time: assume perfect scaling across workers
            wall = sum(r.total_ms for r in results if not r.error) / 1000.0 / max(1, args.concurrency)
            notes.append("Mock mode: timings are synthetic (virtual clock), VRAM is a placeholder.")
        elif args.concurrency > 1:
            notes.append("hf backend serializes generations on one model instance; --concurrency was ignored.")

    good = [r for r in results if not r.error]
    errors = len(results) - len(good)
    if errors:
        notes.append(f"{errors} request(s) failed, first error: {next(r.error for r in results if r.error)}")
    ttft = [r.ttft_ms for r in good]
    itl = [v for r in good for v in r.itl_ms]
    e2e = [r.total_ms for r in good]
    tps_req = [r.decode_tps for r in good if r.decode_tps]
    total_tokens = sum(r.n_tokens for r in good)
    agg_tps = total_tokens / wall if wall > 0 else 0.0
    vram = client.peak_vram_mb()
    ttft_s, itl_s, e2e_s = latency_stats(ttft), latency_stats(itl), latency_stats(e2e)
    median_tps = sorted(tps_req)[len(tps_req) // 2] if tps_req else None

    checks = [
        check("TTFT p95", ttft_s["p95"], "<=", args.ttft_p95_ms, "ms"),
        check("ITL p95", itl_s["p95"], "<=", args.itl_p95_ms, "ms"),
        check("decode speed (median per request)", median_tps, ">=", args.min_decode_tps, "tok/s"),
        check("failed requests", errors, "==", 0, ""),
    ]
    if args.max_vram_mb and vram is not None:
        checks.append(check("peak VRAM", vram, "<=", args.max_vram_mb, "MB"))

    result = make_result(
        DOMAIN, TEST_NAME, latency=ttft_s, throughput=agg_tps, throughput_unit="tok/s (aggregate)", mode=mode,
        checks=checks, notes=notes,
        metrics={
            "backend": backend, "model": getattr(client, "model", args.model),
            "ttft_ms": {k: ttft_s[k] for k in ("p50", "p95", "p99")},
            "itl_ms": {k: itl_s[k] for k in ("mean", "p50", "p95", "p99")},
            "e2e_latency_ms": {k: e2e_s[k] for k in ("p50", "p95", "p99")},
            "decode_tok_per_s_median": median_tps,
            "aggregate_tok_per_s": agg_tps,
            "total_output_tokens": total_tokens,
            "peak_vram_mb": vram,
            "requests": len(results), "failed": errors,
        },
        params={"backend": backend, "model": args.model, "concurrency": args.concurrency,
                "iterations": args.iterations, "max_tokens": args.max_tokens, "warmup": args.warmup},
    )
    return report(result, args.output, args.quiet)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="LLM inference speed: TTFT, ITL, tokens/s, VRAM.")
    add_llm_args(ap, default_concurrency=4, default_iterations=50)
    ap.add_argument("--warmup", type=int, default=3, help="Warm-up generations (not recorded)")
    ap.add_argument("--ttft-p95-ms", type=float, default=500.0, help="Pass threshold: TTFT p95 (default 500 ms)")
    ap.add_argument("--itl-p95-ms", type=float, default=50.0, help="Pass threshold: ITL p95 (default 50 ms)")
    ap.add_argument("--min-decode-tps", type=float, default=20.0, help="Pass threshold: median decode tok/s (default 20)")
    ap.add_argument("--max-vram-mb", type=float, default=0.0, help="Optional pass threshold: peak VRAM in MB (0 = off)")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    return exit_code(run(build_parser().parse_args(argv)))


def test_smoke_mock(tmp_path):  # pragma: no cover
    res = run(build_parser().parse_args(["--mock", "--iterations", "10", "--output", str(tmp_path), "--quiet"]))
    assert res["metrics"]["requests"] == 10 and res["metrics"]["failed"] == 0


if __name__ == "__main__":
    sys.exit(main())
