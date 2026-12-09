"""34-test live OpenAI-compatible evaluation suite (math, sandboxed Python, tool-calling, 4K-232K needles)."""
from __future__ import annotations

import json
import random
import re
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from typing import Any, Sequence


MATH_TASKS = [
    ("m1_mul", "Compute 748 * 414. Show your work briefly, then put ONLY the final integer on the last line.", "309672"),
    ("m2_lcm", "What is the least common multiple of 12, 18, and 20? Put ONLY the final integer on the last line.", "180"),
    ("m3_mod", "Compute 2^100 mod 7. Put ONLY the final integer on the last line.", "2"),
    ("m4_alg", "Solve for x: 3(2x - 5) + 4 = 2(x + 9) + 3. Put ONLY the final integer on the last line.", "8"),
    ("m5_comb", "How many distinct permutations of the letters in MISSISSIPPI exist? Put ONLY the final integer on the last line.", "34650"),
    ("m6_sum", "What is the sum of the first 15 positive odd integers? Put ONLY the final integer on the last line.", "225"),
]

CODE_TASKS = [
    (
        "c1_lru",
        "Write a self-contained Python class `LRUCache(capacity: int)` with `get(key: int) -> int` (returns -1 if absent) and `put(key: int, value: int) -> None`. Return only valid Python code inside a single ```python code block.",
        "c = LRUCache(2); c.put(1, 10); c.put(2, 20); assert c.get(1) == 10; c.put(3, 30); assert c.get(2) == -1; assert c.get(3) == 30; c.put(4, 40); assert c.get(1) == -1 and c.get(3) == 30 and c.get(4) == 40",
    ),
    (
        "c2_dijkstra",
        "Write a Python function `shortest_path(n: int, edges: list[tuple[int, int, int]], src: int, dst: int) -> int` computing shortest path weight in a directed weighted graph with non-negative weights (return -1 if unreachable). Return only valid Python code inside a single ```python code block.",
        "edges = [(0,1,4),(0,2,1),(2,1,2),(1,3,1),(2,3,5)]; assert shortest_path(4, edges, 0, 3) == 4; assert shortest_path(4, edges, 3, 0) == -1; assert shortest_path(4, edges, 0, 0) == 0",
    ),
    (
        "c3_intervals",
        "Write a Python function `merge_intervals(intervals: list[list[int]]) -> list[list[int]]` that merges all overlapping intervals and returns them sorted by start. Return only valid Python code inside a single ```python code block.",
        "assert merge_intervals([[1,3],[2,6],[8,10],[15,18]]) == [[1,6],[8,10],[15,18]]; assert merge_intervals([[4,5],[1,4]]) == [[1,5]]; assert merge_intervals([]) == []",
    ),
    (
        "c4_rpn",
        "Write a Python function `eval_rpn(tokens: list[str]) -> int` evaluating Reverse Polish Notation with +, -, *, / (division truncates toward zero). Return only valid Python code inside a single ```python code block.",
        'assert eval_rpn(["2","1","+","3","*"]) == 9; assert eval_rpn(["4","13","5","/","+"]) == 6; assert eval_rpn(["10","6","9","3","+","-11","*","/","*","17","+","5","+"]) == 22',
    ),
]

TOOL_TASKS = [
    (
        "t1_weather",
        'You have a tool `get_weather(city: str, unit: str)` where unit is "C" or "F". Output ONLY a valid JSON object `{"tool": "get_weather", "arguments": {"city": ..., "unit": ...}}` to check the weather in Austin in Fahrenheit. No extra text.',
        lambda d: d.get("tool") == "get_weather"
        and "austin" in str(d.get("arguments", {}).get("city", "")).lower()
        and d.get("arguments", {}).get("unit") == "F",
    ),
    (
        "t2_search",
        'You have a tool `search_docs(query: str, limit: int, tags: list[str])`. Output ONLY a valid JSON object `{"tool": "search_docs", "arguments": {"query": ..., "limit": ..., "tags": [...]}}` to search for "nvfp4 moe" with limit 5 and tags ["cuda", "kernel"]. No extra text.',
        lambda d: d.get("tool") == "search_docs"
        and "nvfp4" in str(d.get("arguments", {}).get("query", "")).lower()
        and d.get("arguments", {}).get("limit") == 5
        and {str(t).lower() for t in d.get("arguments", {}).get("tags", [])} == {"cuda", "kernel"},
    ),
    (
        "t3_sql",
        'You have a tool `run_query(database: str, sql: str, read_only: bool)`. Output ONLY a valid JSON object `{"tool": "run_query", "arguments": {"database": ..., "sql": ..., "read_only": ...}}` to query database "prod_metrics" with read_only true and SQL "SELECT count(*) FROM jobs". No extra text.',
        lambda d: d.get("tool") == "run_query"
        and d.get("arguments", {}).get("database") == "prod_metrics"
        and "select count(*) from jobs" in str(d.get("arguments", {}).get("sql", "")).lower()
        and d.get("arguments", {}).get("read_only") is True,
    ),
]

FILLER_SENTENCES = [
    "Quarterly infrastructure telemetry reported steady thermal headroom across all rack power distribution units.",
    "Routine maintenance inspected fiber transceivers, cable bend radii, and redundant fan trays without incident.",
    "Archival storage nodes completed parity scrubbing and logged zero uncorrectable media sectors this cycle.",
    "Scheduled kernel updates were staged on standby nodes and verified against regression workloads overnight.",
    "Ambient intake temperatures remained nominal while chilled-water loop pressure stayed within target bounds.",
]


def make_filler(approx_tokens: int, rng: random.Random) -> str:
    n_sent = max(1, approx_tokens // 18)
    return " ".join(rng.choice(FILLER_SENTENCES) for _ in range(n_sent))


def extract_python(content: str) -> str:
    m = re.findall(r"```(?:python|py)?\s*\n(.*?)```", content, re.DOTALL)
    return m[-1].strip() if m else content.strip()


def run_python_check(code: str, tests: str) -> tuple[bool, str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=True) as tf:
        tf.write(code + "\n\n" + tests + "\n")
        tf.flush()
        try:
            r = subprocess.run([sys.executable, tf.name], capture_output=True, text=True, timeout=5.0)
            return r.returncode == 0, (r.stderr or r.stdout)[:240]
        except Exception as e:
            return False, str(e)


def extract_json_obj(content: str) -> dict[str, Any] | None:
    s = content.strip()
    m = re.findall(r"```(?:json)?\s*\n(.*?)```", s, re.DOTALL)
    if m:
        s = m[-1].strip()
    i, j = s.find("{"), s.rfind("}")
    if i == -1 or j == -1:
        return None
    try:
        obj = json.loads(s[i : j + 1])
        return obj if isinstance(obj, dict) else None
    except Exception:
        return None


def chat_req(base_url: str, model: str, messages: list[dict[str, str]], max_tokens: int) -> dict[str, Any]:
    url = base_url.rstrip("/") + "/v1/chat/completions"
    body = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": 0.0,
        "max_tokens": max_tokens,
    }).encode()
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read())
    wall = time.perf_counter() - t0
    msg = data["choices"][0]["message"]
    u = data.get("usage") or {}
    ct = int(u.get("completion_tokens", 0))
    return {
        "content": msg.get("content") or "",
        "reasoning": msg.get("reasoning") or msg.get("reasoning_content") or "",
        "prompt_tokens": int(u.get("prompt_tokens", 0)),
        "completion_tokens": ct,
        "wall_s": wall,
        "tps": ct / max(wall, 1e-6),
    }


def run_live_suite(
    url: str,
    model: str,
    tag: str,
    needle_lens: Sequence[int] = (4096, 16384, 32768, 65536, 131072, 240000),
    out_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run all 34 live generative evaluations against an OpenAI-compatible HTTP endpoint."""
    out: dict[str, Any] = {"tag": tag, "math": [], "code": [], "tool": [], "needle": [], "multi_needle": []}

    for name, prompt, want in MATH_TASKS:
        r = chat_req(url, model, [{"role": "user", "content": prompt}], max_tokens=1536)
        nums = re.findall(r"-?\d+", r["content"])
        got = nums[-1] if nums else ""
        ok = got == want
        out["math"].append({"name": name, "want": want, "got": got, "ok": ok, "ct": r["completion_tokens"], "tps": round(r["tps"], 1)})
        print(f"  [MATH {name:8s}] ok={str(ok):5s} want={want:7s} got={got!r:10s} ct={r['completion_tokens']:4d} ({r['tps']:5.1f} tok/s)", flush=True)

    for name, prompt, tests in CODE_TASKS:
        r = chat_req(url, model, [{"role": "user", "content": prompt}], max_tokens=1536)
        code = extract_python(r["content"])
        ok, err = run_python_check(code, tests) if r["content"].strip() else (False, "empty content")
        out["code"].append({"name": name, "ok": ok, "err": err, "ct": r["completion_tokens"], "tps": round(r["tps"], 1)})
        print(f"  [CODE {name:12s}] ok={str(ok):5s} ct={r['completion_tokens']:4d} ({r['tps']:5.1f} tok/s) err={err[:60]!r}", flush=True)

    for name, prompt, pred in TOOL_TASKS:
        r = chat_req(url, model, [{"role": "user", "content": prompt}], max_tokens=1024)
        obj = extract_json_obj(r["content"])
        ok = bool(obj is not None and pred(obj))
        out["tool"].append({"name": name, "ok": ok, "obj": obj, "ct": r["completion_tokens"], "tps": round(r["tps"], 1)})
        print(f"  [TOOL {name:10s}] ok={str(ok):5s} ct={r['completion_tokens']:4d} ({r['tps']:5.1f} tok/s)", flush=True)

    for tlen in needle_lens:
        for depth in (0.10, 0.50, 0.90):
            rng = random.Random(tlen * 100 + int(depth * 100))
            code = f"{rng.randint(100000, 999999)}"
            before = make_filler(int(tlen * depth), rng)
            after = make_filler(int(tlen * (1.0 - depth)), rng)
            prompt = (
                f"{before}\n\n"
                f"CALIBRATION LOG ENTRY: The batch serial number for Sensor Delta is {code}.\n\n"
                f"{after}\n\n"
                f"Question: What is the 6-digit batch serial number for Sensor Delta? Reply with ONLY the 6-digit number."
            )
            r = chat_req(url, model, [{"role": "user", "content": prompt}], max_tokens=512)
            ok = code in r["content"]
            out["needle"].append({
                "target_len": tlen,
                "prompt_tokens": r["prompt_tokens"],
                "depth": depth,
                "code": code,
                "ok": ok,
                "wall_s": round(r["wall_s"], 2),
                "ct": r["completion_tokens"],
            })
            print(f"  [NEEDLE {r['prompt_tokens']:6d}t @{int(depth*100):2d}%] ok={str(ok):5s} want={code} wall={r['wall_s']:5.2f}s", flush=True)

    max_len = max(needle_lens) if needle_lens else 0
    for tlen in (16384, 65536, 131072):
        if max_len < tlen:
            continue
        rng = random.Random(7777 + tlen)
        c1, c2, c3 = [f"{rng.randint(1000, 9999)}" for _ in range(3)]
        p1, p2, p3, p4 = [make_filler(int(tlen * f), rng) for f in (0.15, 0.35, 0.35, 0.15)]
        prompt = (
            f"{p1}\nRECORD ALPHA: Valve A pressure code is {c1}.\n"
            f"{p2}\nRECORD BETA: Valve B pressure code is {c2}.\n"
            f"{p3}\nRECORD GAMMA: Valve C pressure code is {c3}.\n"
            f"{p4}\nList the three 4-digit pressure codes for Valve A, Valve B, and Valve C in order."
        )
        r = chat_req(url, model, [{"role": "user", "content": prompt}], max_tokens=512)
        hits = sum(1 for c in (c1, c2, c3) if c in r["content"])
        out["multi_needle"].append({"target_len": tlen, "prompt_tokens": r["prompt_tokens"], "hits": hits, "ok": hits == 3, "wall_s": round(r["wall_s"], 2)})
        print(f"  [MULTI  {r['prompt_tokens']:6d}t 3-fact] hits={hits}/3 wall={r['wall_s']:5.2f}s", flush=True)

    out["summary"] = {
        "math": f"{sum(x['ok'] for x in out['math'])}/{len(out['math'])}",
        "code": f"{sum(x['ok'] for x in out['code'])}/{len(out['code'])}",
        "tool": f"{sum(x['ok'] for x in out['tool'])}/{len(out['tool'])}",
        "needle": f"{sum(x['ok'] for x in out['needle'])}/{len(out['needle'])}",
        "multi_needle": f"{sum(x['ok'] for x in out['multi_needle'])}/{len(out['multi_needle'])}",
    }
    print(f"=== SUMMARY [{tag}] {out['summary']} ===", flush=True)
    if out_path is not None:
        Path(out_path).parent.mkdir(parents=True, exist_ok=True)
        Path(out_path).write_text(json.dumps(out, indent=2) + "\n")
    return out
