from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from typing import List

from agent.runner import run_task

CATEGORIES = ["computation", "injection", "verification", "planning", "hard_reasoning"]
MODES = ["react", "plan", "reflect", "tot"]


def _mean(xs: List[float]) -> float:
    """Return the arithmetic mean of *xs*, or 0.0 for an empty list."""
    return sum(xs) / len(xs) if xs else 0.0


def _count_trace_events(trace_path: str) -> tuple[int, int]:
    """Count tool calls and recovery events from a JSONL trace file.

    Returns (tool_calls, recoveries).
    """
    tool_calls = 0
    recoveries = 0
    try:
        with open(trace_path, "r", encoding="utf-8") as tf:
            for line in tf:
                obj = json.loads(line)
                act = obj.get("action") or {}
                if act.get("type") == "tool":
                    tool_calls += 1
                obs = str(obj.get("obs", ""))
                if obs.startswith("[tool_error]"):
                    recoveries += 1
    except Exception:
        pass
    return tool_calls, recoveries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--backend", choices=["ollama", "groq"], default="ollama")
    ap.add_argument("--seed", type=int, default=123)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.tasks, "r", encoding="utf-8") as f:
        tasks = json.load(f)

    by_cat = {
        c: {m: {"ok": 0, "n": 0, "steps": [], "tool_calls": [],
                 "recoveries": 0}
             for m in MODES}
        for c in CATEGORIES
    }

    for t in tasks:
        cat = t["category"]
        assert cat in by_cat, f"Unknown category in tasks file: {cat}"

        for m in MODES:
            trace_path = os.path.join(
                tempfile.gettempdir(),
                f"agentos8_{t.get('id', cat)}_{m}.jsonl",
            )
            # Clear stale trace
            if os.path.exists(trace_path):
                os.remove(trace_path)

            # Run mode safely: never crash compare() if a mode fails.
            try:
                # reflect mode now runs through runner properly
                res = run_task(t["task"], args.backend, m, trace_path, args.seed)
            except Exception as e:
                res = {
                    "final": f"FAILED: {type(e).__name__}: {e}",
                    "confidence": 0.0,
                    "steps": 0,
                    "mode": m,
                }

            # Brief delay between runs to avoid rate limiting with cloud APIs
            if args.backend == "groq":
                time.sleep(1.0)

            # Progress indicator
            print(f"  [{cat}:{m}] final={str(res.get('final',''))[:60]}", file=sys.stderr)

            expect = str(t.get("expect_substring", "")).lower()
            final_str = str(res.get("final", "")).lower()
            ok = 1 if (expect and expect in final_str) else 0

            by_cat[cat][m]["ok"] += ok
            by_cat[cat][m]["n"] += 1
            by_cat[cat][m]["steps"].append(int(res.get("steps", 0)))

            tool_calls, recoveries = _count_trace_events(trace_path)
            by_cat[cat][m]["tool_calls"].append(tool_calls)
            by_cat[cat][m]["recoveries"] += recoveries

    # Build output
    out = {"backend": args.backend, "seed": args.seed, "by_category": {}}
    for cat in CATEGORIES:
        out["by_category"][cat] = {}
        for m in MODES:
            rec = by_cat[cat][m]
            n = rec["n"] or 1
            out["by_category"][cat][m] = {
                "success_rate": rec["ok"] / n,
                "avg_steps": _mean(rec["steps"]),
                "avg_tool_calls": _mean(rec["tool_calls"]),
                "recovery_events": rec["recoveries"],
            }

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
