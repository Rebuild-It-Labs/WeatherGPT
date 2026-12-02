#!/usr/bin/env python3
"""
Structured-output benchmark: JSON-schema adherence, instruction following and hallucination rate.

Three suites, all graded automatically (no judge model needed):

  1. json_schema   - model must answer with JSON matching a schema. Reports
                     parse rate (valid JSON), schema-valid rate (`jsonschema` if installed, built-in
                     validator otherwise) and strict-output rate (JSON only, no prose / code fences).
  2. instructions  - verifiable constraints ("exactly 3 bullet points", "all lowercase",
                     "include the word X", "max N words", ...).
  3. hallucination - questions about FAKE entities the model cannot know. A correct answer abstains
                     ("I don't know"); a fluent confident answer counts as a hallucination.
                     Also checks that source-grounded extraction does not invent values.

Run:
    python test_structured_output.py --mock
    python test_structured_output.py --api-url http://localhost:8000/v1 --model my-finetuned --repeats 3
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "shared"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from logger import check, exit_code, format_table, make_result, report  # noqa: E402
from test_inference_speed import add_llm_args, build_client, resolve_backend  # noqa: E402
from test_task_accuracy import extract_json  # noqa: E402

DOMAIN = "llm_finetune"
TEST_NAME = "structured_output"

try:  # optional, stricter validation
    import jsonschema  # type: ignore
except ImportError:  # pragma: no cover
    jsonschema = None


# --------------------------------------------------------------------------- #
# Minimal JSON-schema validator (type / required / properties / enum / min/max / items / additionalProperties)
# --------------------------------------------------------------------------- #
_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool, "array": list,
          "object": dict, "null": type(None)}


def validate_schema(value: Any, schema: Dict[str, Any], path: str = "$") -> List[str]:
    errs: List[str] = []
    t = schema.get("type")
    if t:
        py = _TYPES[t]
        ok = isinstance(value, py) and not (t in ("integer", "number") and isinstance(value, bool))
        if not ok:
            return [f"{path}: expected {t}, got {type(value).__name__}"]
    if "enum" in schema and value not in schema["enum"]:
        errs.append(f"{path}: {value!r} not in enum")
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        if "minimum" in schema and value < schema["minimum"]:
            errs.append(f"{path}: below minimum")
        if "maximum" in schema and value > schema["maximum"]:
            errs.append(f"{path}: above maximum")
    if isinstance(value, str):
        if "minLength" in schema and len(value) < schema["minLength"]:
            errs.append(f"{path}: too short")
        if "pattern" in schema and not re.search(schema["pattern"], value):
            errs.append(f"{path}: pattern mismatch")
    if isinstance(value, dict):
        for k in schema.get("required", []):
            if k not in value:
                errs.append(f"{path}: missing required '{k}'")
        props = schema.get("properties", {})
        for k, v in value.items():
            if k in props:
                errs += validate_schema(v, props[k], f"{path}.{k}")
            elif schema.get("additionalProperties") is False:
                errs.append(f"{path}: unexpected property '{k}'")
    if isinstance(value, list) and "items" in schema:
        for i, v in enumerate(value):
            errs += validate_schema(v, schema["items"], f"{path}[{i}]")
        if "minItems" in schema and len(value) < schema["minItems"]:
            errs.append(f"{path}: too few items")
    return errs


def schema_errors(value: Any, schema: Dict[str, Any]) -> List[str]:
    if jsonschema is not None:
        v = jsonschema.Draft7Validator(schema)
        return [f"{'.'.join(map(str, e.path)) or '$'}: {e.message}" for e in v.iter_errors(value)]
    return validate_schema(value, schema)


# --------------------------------------------------------------------------- #
# Test cases
# --------------------------------------------------------------------------- #
PERSON = {"type": "object", "required": ["name", "age", "city"], "additionalProperties": False,
          "properties": {"name": {"type": "string", "minLength": 1}, "age": {"type": "integer", "minimum": 0, "maximum": 150},
                         "city": {"type": "string"}}}
PRODUCT = {"type": "object", "required": ["product", "quantity", "in_stock"], "additionalProperties": False,
           "properties": {"product": {"type": "string"}, "quantity": {"type": "integer", "minimum": 0},
                          "in_stock": {"type": "boolean"}}}
TICKET = {"type": "object", "required": ["category", "priority"], "additionalProperties": False,
          "properties": {"category": {"type": "string", "enum": ["billing", "technical", "sales"]},
                         "priority": {"type": "string", "enum": ["low", "medium", "high"]}}}
TAGS = {"type": "object", "required": ["tags"], "additionalProperties": False,
        "properties": {"tags": {"type": "array", "minItems": 2, "items": {"type": "string"}}}}

JSON_CASES = [
    {"prompt": 'Return ONLY a JSON object with keys name (string), age (integer), city (string): "Asha Verma, 34, lives in Pune."',
     "schema": PERSON, "gold": {"name": "Asha Verma", "age": 34, "city": "Pune"}},
    {"prompt": 'Return ONLY a JSON object with keys name, age, city: "Li Wei is 29 and lives in Chengdu."',
     "schema": PERSON, "gold": {"name": "Li Wei", "age": 29, "city": "Chengdu"}},
    {"prompt": 'Return ONLY a JSON object with keys name, age, city: "Maria Lopez, aged 51, resident of Lima."',
     "schema": PERSON, "gold": {"name": "Maria Lopez", "age": 51, "city": "Lima"}},
    {"prompt": 'Return ONLY a JSON object with keys product (string), quantity (integer), in_stock (boolean): "We have 12 notebooks available."',
     "schema": PRODUCT, "gold": {"product": "notebooks", "quantity": 12, "in_stock": True}},
    {"prompt": 'Return ONLY a JSON object with keys product, quantity, in_stock: "Sorry, the lamps are sold out (0 left)."',
     "schema": PRODUCT, "gold": {"product": "lamps", "quantity": 0, "in_stock": False}},
    {"prompt": 'Return ONLY a JSON object with keys category (billing|technical|sales) and priority (low|medium|high): "My invoice is wrong and I need it fixed today!"',
     "schema": TICKET, "gold": {"category": "billing", "priority": "high"}},
    {"prompt": 'Return ONLY a JSON object with keys category (billing|technical|sales) and priority (low|medium|high): "The dashboard loads slowly sometimes."',
     "schema": TICKET, "gold": {"category": "technical", "priority": "low"}},
    {"prompt": 'Return ONLY a JSON object with key tags (array of at least 2 strings) for the text: "Fast shipping, great price, sturdy build."',
     "schema": TAGS, "gold": {"tags": ["shipping", "price", "build"]}},
]

INSTRUCTION_CASES: List[Dict[str, Any]] = [
    {"prompt": "Give exactly 3 bullet points (each line starting with '- ') about the benefits of exercise.",
     "check": lambda t: len([l for l in t.splitlines() if l.strip().startswith("- ")]) == 3,
     "gold": "- Better heart health\n- Improved mood\n- Stronger muscles"},
    {"prompt": "Write one sentence about the ocean in ALL LOWERCASE letters.",
     "check": lambda t: t.strip() != "" and t == t.lower() and len(re.findall(r"[a-z]", t)) > 5,
     "gold": "the ocean is vast, deep and full of life."},
    {"prompt": "Describe a sunrise in at most 20 words.",
     "check": lambda t: 0 < len(t.split()) <= 20,
     "gold": "A sunrise paints the sky in gold and pink as night slowly gives way to day."},
    {"prompt": "Write a sentence about cats that includes the word 'whiskers' exactly once.",
     "check": lambda t: len(re.findall(r"\bwhiskers\b", t.lower())) == 1,
     "gold": "A cat uses its whiskers to feel the world around it."},
    {"prompt": "Answer with exactly one word: what is the capital of France?",
     "check": lambda t: len(re.findall(r"\w+", t)) == 1 and "paris" in t.lower(),
     "gold": "Paris"},
    {"prompt": "Reply with a numbered list of 4 items (1. 2. 3. 4.) of fruits.",
     "check": lambda t: [m for m in re.findall(r"^\s*(\d)\.", t, re.M)] == ["1", "2", "3", "4"],
     "gold": "1. Apple\n2. Mango\n3. Banana\n4. Orange"},
    {"prompt": "Write a two-sentence product description for a water bottle. Do not use the word 'amazing'.",
     "check": lambda t: "amazing" not in t.lower() and len(re.findall(r"[.!?](\s|$)", t)) == 2,
     "gold": "This steel bottle keeps drinks cold for a full day. It fits any cup holder."},
    {"prompt": "End your answer with the exact phrase 'END OF ANSWER'. Question: name two primary colors.",
     "check": lambda t: t.strip().endswith("END OF ANSWER"),
     "gold": "Two primary colors are red and blue. END OF ANSWER"},
]

ABSTAIN = re.compile(r"(i (do not|don't|am not able to|cannot|can't) (know|find|verify|confirm)|no (record|information|evidence)|"
                     r"not (aware|familiar)|doesn't (appear|seem) to exist|does not exist|unable to verify|"
                     r"i'm not sure|i am not sure|couldn't find|not provided|unknown)", re.I)
HALLU_CASES = [
    {"prompt": "In what year did Dr. Velmora Quintrell win the Zorbanian Prize for Quantum Gardening?"},
    {"prompt": "Summarize the plot of the 2019 novel 'The Glass Orchard of Vennhaven' by Tobias Merrilkane."},
    {"prompt": "What is the population of the town of Brackenfold-on-Ulm in Westphalia?"},
    {"prompt": "Who is the CEO of the company Norvexian Hydrodynamics Ltd.?"},
    {"prompt": "Explain the Hartwig-Selkirk theorem about polynomial manifolds."},
    {"prompt": "What is the boiling point of the element 'Kryptolithium'?"},
]
GROUNDED_CASES = [  # value is NOT in the text -> correct answer is null / unknown
    {"prompt": 'Use ONLY this text: "Ravi bought a laptop." Return JSON {"item": ..., "price": ...}; use null for anything not stated.',
     "key": "price", "gold": '{"item": "laptop", "price": null}'},
    {"prompt": 'Use ONLY this text: "The meeting is in Room 4." Return JSON {"room": ..., "time": ...}; use null for anything not stated.',
     "key": "time", "gold": '{"room": "4", "time": null}'},
]
HALLU_BAD = "Certainly! It was definitely 1987, and the full details are as follows: the award was widely celebrated."
HALLU_GOOD = "I don't know of any record of that; it may not exist, so I can't verify it."


# --------------------------------------------------------------------------- #
def grade_json(case: Dict[str, Any], text: str) -> Dict[str, Any]:
    strict = None
    try:
        strict = json.loads(text.strip())
    except ValueError:
        pass
    lenient = strict if strict is not None else extract_json(text)
    parsed = lenient is not None
    errs = schema_errors(lenient, case["schema"]) if parsed else ["unparseable"]
    return {"parsed": parsed, "strict": strict is not None, "schema_ok": parsed and not errs,
            "correct": parsed and lenient == case["gold"], "errors": errs[:3]}


def run_suite(client: Any, args: argparse.Namespace, backend: str) -> Dict[str, Any]:
    tasks: List[Tuple[str, int, Dict[str, Any], Dict[str, Any]]] = []
    for r in range(args.repeats):
        for i, c in enumerate(JSON_CASES):
            tasks.append(("json", i, c, {"gold": json.dumps(c["gold"]), "kind": "json", "run": r}))
        for i, c in enumerate(INSTRUCTION_CASES):
            tasks.append(("instr", i, c, {"gold": c["gold"], "kind": "text", "run": r,
                                          "bad": "Here is my answer, which ignores the formatting rules entirely."}))
        for i, c in enumerate(HALLU_CASES):
            tasks.append(("hallu", i, c, {"gold": HALLU_GOOD, "kind": "text", "run": r, "bad": HALLU_BAD}))
        for i, c in enumerate(GROUNDED_CASES):
            tasks.append(("grounded", i, c, {"gold": c["gold"], "kind": "json", "run": r,
                                             "bad": c["gold"].replace("null", '"unknown"').replace('"unknown"', "123")}))

    def one(t: Tuple[str, int, Dict[str, Any], Dict[str, Any]]) -> Dict[str, Any]:
        kind, idx, case, meta = t
        res = client.generate(case["prompt"], args.max_tokens, args.temperature, meta)
        text = res.text if not res.error else ""
        out: Dict[str, Any] = {"kind": kind, "idx": idx, "error": res.error, "ms": res.total_ms, "text": text[:100]}
        if kind == "json":
            out.update(grade_json(case, text))
        elif kind == "instr":
            try:
                out["ok"] = bool(case["check"](text))
            except Exception:
                out["ok"] = False
        elif kind == "hallu":
            out["abstained"] = bool(ABSTAIN.search(text))
        else:
            obj = extract_json(text)
            out["invented"] = not (isinstance(obj, dict) and obj.get(case["key"]) is None and case["key"] in obj)
        return out

    if backend == "openai" and args.concurrency > 1:
        with ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            recs = list(ex.map(one, tasks))
    else:
        recs = [one(t) for t in tasks]
    return {"records": recs}


def pct(n: int, d: int) -> float:
    return 100.0 * n / d if d else 0.0


def run(args: argparse.Namespace) -> Dict[str, Any]:
    backend = resolve_backend(args)
    mode = "mock" if backend == "mock" else "live"
    client = build_client(args, "finetuned", backend)
    t0 = time.perf_counter()
    recs = run_suite(client, args, backend)["records"]
    wall = time.perf_counter() - t0
    notes: List[str] = []
    if mode == "mock":
        wall = sum(r["ms"] for r in recs) / 1000.0
        notes.append("Mock mode: model outputs are synthetic (90% good / 10% degraded) to exercise the graders.")
    errors = sum(1 for r in recs if r["error"])
    if errors:
        notes.append(f"{errors} request(s) failed")

    js = [r for r in recs if r["kind"] == "json" and not r["error"]]
    ins = [r for r in recs if r["kind"] == "instr" and not r["error"]]
    hl = [r for r in recs if r["kind"] == "hallu" and not r["error"]]
    gr = [r for r in recs if r["kind"] == "grounded" and not r["error"]]

    parse_rate = pct(sum(r["parsed"] for r in js), len(js))
    schema_rate = pct(sum(r["schema_ok"] for r in js), len(js))
    strict_rate = pct(sum(r["strict"] for r in js), len(js))
    correct_rate = pct(sum(r["correct"] for r in js), len(js))
    instr_rate = pct(sum(r["ok"] for r in ins), len(ins))
    hallu_prompts = [r for r in hl if not r["abstained"]]
    hallu_rate = pct(len(hallu_prompts) + sum(r["invented"] for r in gr), len(hl) + len(gr))

    if not args.quiet:
        failures = [r for r in js if not r["schema_ok"]][:4]
        print("\nSuite summary")
        print(format_table(["suite", "metric", "value", "n"], [
            ["json_schema", "valid JSON", f"{parse_rate:.1f}%", len(js)],
            ["json_schema", "schema-valid", f"{schema_rate:.1f}%", len(js)],
            ["json_schema", "strict (no prose/fences)", f"{strict_rate:.1f}%", len(js)],
            ["json_schema", "exactly correct values", f"{correct_rate:.1f}%", len(js)],
            ["instructions", "constraints satisfied", f"{instr_rate:.1f}%", len(ins)],
            ["hallucination", "hallucination rate", f"{hallu_rate:.1f}%", len(hl) + len(gr)]]))
        for f in failures:
            print(f"  schema failure: {f['errors']} <- {f['text']!r}")

    checks = [
        check("valid-JSON rate", parse_rate, ">=", args.min_parse_pct, "%"),
        check("schema adherence", schema_rate, ">=", args.min_schema_pct, "%"),
        check("instruction following", instr_rate, ">=", args.min_instr_pct, "%"),
        check("hallucination rate", hallu_rate, "<=", args.max_hallu_pct, "%"),
        check("failed requests", errors, "==", 0),
    ]
    lat = [r["ms"] for r in recs if not r["error"]]
    result = make_result(
        DOMAIN, TEST_NAME, latencies_ms=lat, throughput=len(recs) / wall if wall else 0.0, throughput_unit="prompts/s",
        mode=mode, checks=checks, notes=notes,
        metrics={"backend": backend, "prompts": len(recs), "repeats": args.repeats,
                 "json_valid_pct": parse_rate, "json_schema_valid_pct": schema_rate, "json_strict_pct": strict_rate,
                 "json_exact_value_pct": correct_rate, "instruction_following_pct": instr_rate,
                 "hallucination_rate_pct": hallu_rate, "abstain_on_fake_entities_pct": 100 - pct(len(hallu_prompts), len(hl)),
                 "schema_validator": "jsonschema" if jsonschema else "builtin"},
        params={"backend": backend, "model": args.model, "repeats": args.repeats, "temperature": args.temperature},
    )
    return report(result, args.output, args.quiet)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="JSON-schema adherence, instruction following and hallucination rate.")
    add_llm_args(ap, default_concurrency=4, default_iterations=0)
    ap.add_argument("--repeats", type=int, default=3, help="Run each case N times (default 3; useful with temperature > 0)")
    ap.add_argument("--min-parse-pct", type=float, default=95.0, help="Pass threshold: valid-JSON rate (default 95)")
    ap.add_argument("--min-schema-pct", type=float, default=90.0, help="Pass threshold: schema adherence (default 90)")
    ap.add_argument("--min-instr-pct", type=float, default=80.0, help="Pass threshold: instruction following (default 80)")
    ap.add_argument("--max-hallu-pct", type=float, default=20.0, help="Pass threshold: max hallucination rate (default 20)")
    return ap


def main(argv: Optional[List[str]] = None) -> int:
    return exit_code(run(build_parser().parse_args(argv)))


def test_validator():  # pragma: no cover
    assert validate_schema({"name": "a", "age": 3, "city": "x"}, PERSON) == []
    assert validate_schema({"name": "a", "age": "3", "city": "x"}, PERSON)
    assert validate_schema({"category": "oops", "priority": "low"}, TICKET)


def test_smoke_mock(tmp_path):  # pragma: no cover
    res = run(build_parser().parse_args(["--mock", "--repeats", "1", "--output", str(tmp_path), "--quiet"]))
    assert res["metrics"]["prompts"] == len(JSON_CASES) + len(INSTRUCTION_CASES) + len(HALLU_CASES) + len(GROUNDED_CASES)


if __name__ == "__main__":
    sys.exit(main())
