from __future__ import annotations

import json
import time
from typing import Any, Dict

from agent.logging import state_hash
from agent.prompts import build_react_prompt
from agent.protocol import validate_action
from agent.reflect import bounded_repair
from agent.safety import sanitize_observation
from agent.utils import extract_first_json, safe_json_loads


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def parse_or_repair_action(llm, task: str, raw, cfg) -> dict:
    """Robustly obtain a valid action dict from the model output.

    Accepts raw output as str or dict. Uses bounded_repair from the
    reflection module for multi-round recovery.
    """
    if isinstance(raw, dict):
        if raw.get("type") == "plan":
            error = "Plan action not allowed in react mode"
        else:
            ok, reason = validate_action(raw)
            if ok:
                return raw
            error = reason
    else:
        try:
            js_str = extract_first_json(str(raw))
            js = safe_json_loads(js_str)
            if js.get("type") == "plan":
                error = "Plan action not allowed in react mode"
            else:
                ok, reason = validate_action(js)
                if ok:
                    return js
                error = reason
        except Exception as e:
            error = f"Parse error: {type(e).__name__}: {e}"

    max_rounds = getattr(cfg, "reflection_max_rounds", 3)
    return bounded_repair(llm, task, raw, error, max_rounds=max_rounds)


def _execute_tool(registry, js: dict) -> tuple[str, int]:
    """Execute a tool call and return (observation, elapsed_ms)."""
    t0 = time.time()
    try:
        obs = registry.run(js["name"], js["args"])
    except Exception as e:
        obs = f"[tool_error] {type(e).__name__}: {e}"
    elapsed_ms = int((time.time() - t0) * 1000)
    return obs, elapsed_ms


def _make_result(answer: str, confidence: float, step: int) -> Dict[str, Any]:
    """Build a standardized react-mode result dict."""
    return {
        "final": answer,
        "confidence": confidence,
        "steps": step,
        "mode": "react",
    }


# ---------------------------------------------------------------------------
# Main ReAct loop
# ---------------------------------------------------------------------------

def run_react(llm, task: str, registry, memory, logger, cfg) -> Dict[str, Any]:
    scratch = ""
    tool_names = registry.list_names()

    for step in range(1, cfg.max_steps + 1):
        mem_snip = json.dumps(memory.recent(4), ensure_ascii=False)
        reliability_note = memory.tool_reliability_note()
        prompt = build_react_prompt(task, tool_names, scratch, mem_snip,
                                    reliability_note=reliability_note)
        raw = llm.complete(prompt)

        # Parse / repair
        try:
            js = parse_or_repair_action(llm, task, raw, cfg)
        except Exception as e:
            fail = {"type": "final", "answer": f"FAILED: {type(e).__name__}: {e}", "confidence": 0.0}
            logger.log({
                "mode": "react", "step": step, "action": fail,
                "obs": "", "scratch_hash": state_hash(scratch),
            })
            return _make_result(fail["answer"], 0.0, step)

        # Final answer
        if js["type"] == "final":
            logger.log({
                "mode": "react", "step": step, "action": js,
                "obs": "", "scratch_hash": state_hash(scratch),
            })
            return _make_result(js["answer"], float(js["confidence"]), step)

        # Tool execution
        obs, tool_ms = _execute_tool(registry, js)

        # Auto-finalize for calc: if calc succeeded, return immediately
        if js.get("name") == "calc" and not str(obs).startswith("[tool_error]"):
            ans = str(obs).strip()
            final = {"type": "final", "answer": ans, "confidence": 1.0}
            logger.log({
                "mode": "react", "step": step, "action": final,
                "obs": obs, "tool_ms": tool_ms,
                "scratch_hash": state_hash(scratch),
            })
            return _make_result(ans, 1.0, step)

        # Post-tool processing
        obs_safe = sanitize_observation(obs)
        scratch += (
            f"\nSTEP {step}\n"
            f"ACTION={json.dumps(js, ensure_ascii=False)}\n"
            f"OBS={obs_safe}\n"
        )
        memory.add({"step": step, "action": js, "obs": obs_safe})
        logger.log({
            "mode": "react", "step": step, "action": js,
            "obs": obs, "tool_ms": tool_ms,
            "scratch_hash": state_hash(scratch),
        })

        # Loop detection
        if memory.is_looping(window=3):
            fail = {
                "type": "final",
                "answer": "FAILED: detected action loop - unable to make progress",
                "confidence": 0.0,
            }
            logger.log({
                "mode": "react", "step": step, "action": fail,
                "obs": "", "scratch_hash": state_hash(scratch),
            })
            return _make_result(fail["answer"], 0.0, step)

    return _make_result("FAILED: max_steps exceeded", 0.0, cfg.max_steps)
