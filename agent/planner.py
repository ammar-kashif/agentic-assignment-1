from __future__ import annotations

import json
import time
from typing import Any, Dict, List

from agent.logging import state_hash
from agent.prompts import build_plan_prompt, build_react_prompt
from agent.protocol import is_valid_action, validate_action
from agent.reflect import bounded_repair
from agent.safety import sanitize_observation
from agent.utils import extract_first_json, safe_json_loads


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_plan(llm, task: str, n_steps: int) -> List[str]:
    """Ask the LLM for a plan.  Validates structure and length."""
    raw = llm.complete(build_plan_prompt(task, n_steps))
    js = safe_json_loads(extract_first_json(raw))
    if not is_valid_action(js) or js.get("type") != "plan":
        raise ValueError("Planner did not return a valid plan action")
    steps = js["steps"]

    # Tolerate minor length mismatches: truncate or pad
    if len(steps) > n_steps:
        steps = steps[:n_steps]
    while len(steps) < n_steps:
        steps.append("Verify and finalize the answer")

    return [s.strip() for s in steps]


def _execute_tool(registry, js: dict) -> tuple[str, int]:
    """Execute a tool call and return (observation, elapsed_ms)."""
    t0 = time.time()
    try:
        obs = registry.run(js["name"], js["args"])
    except Exception as e:
        obs = f"[tool_error] {type(e).__name__}: {e}"
    elapsed_ms = int((time.time() - t0) * 1000)
    return obs, elapsed_ms


def _is_calc_success(js: dict, obs: str) -> bool:
    """Check whether an action is a successful calc tool call."""
    return js.get("name") == "calc" and not str(obs).startswith("[tool_error]")


def _make_final_result(answer: str, confidence: float, step: int) -> Dict[str, Any]:
    """Build a standardized plan-mode result dict."""
    return {
        "final": answer,
        "confidence": confidence,
        "steps": step,
        "mode": "plan",
    }


# ---------------------------------------------------------------------------
# Main Plan & Execute loop
# ---------------------------------------------------------------------------

def run_plan_execute(llm, task: str, registry, memory, logger, cfg) -> Dict[str, Any]:
    scratch = ""
    tool_names = registry.list_names()

    effective_plan_steps = max(1, cfg.plan_steps)
    try:
        plan = _get_plan(llm, task, effective_plan_steps)
    except Exception:
        plan = ["Use available tools to solve the task and provide the answer"]

    replans = 0
    step_counter = 0
    max_inner_per_step = max(4, cfg.max_steps // effective_plan_steps + 1)

    plan_idx = 0
    while plan_idx < len(plan):
        step_text = plan[plan_idx]
        inner_iters = 0
        subtask = f"{task}\n\nCURRENT PLAN STEP ({plan_idx + 1}/{len(plan)}): {step_text}"

        while True:
            step_counter += 1
            inner_iters += 1

            if step_counter > cfg.max_steps:
                return _make_final_result("FAILED: max_steps exceeded", 0.0, cfg.max_steps)

            if inner_iters > max_inner_per_step:
                break

            mem_snip = json.dumps(memory.recent(4), ensure_ascii=False)
            reliability_note = memory.tool_reliability_note()
            prompt = build_react_prompt(subtask, tool_names, scratch, mem_snip,
                                        reliability_note=reliability_note)
            raw = llm.complete(prompt)

            # Parse / repair
            try:
                js_str = extract_first_json(raw)
                js = safe_json_loads(js_str)
                ok, reason = validate_action(js)
                if not ok or js.get("type") == "plan":
                    raise ValueError(reason or "Invalid action schema in plan execution")
            except Exception as e:
                try:
                    js = bounded_repair(llm, subtask, raw, str(e),
                                        max_rounds=cfg.reflection_max_rounds)
                except Exception:
                    break

            if js["type"] == "final":
                logger.log({"mode": "plan", "step": step_counter, "action": js,
                            "obs": "", "scratch_hash": state_hash(scratch)})
                return _make_final_result(js["answer"], float(js["confidence"]), step_counter)

            # Tool execution
            obs, tool_ms = _execute_tool(registry, js)
            obs_safe = sanitize_observation(obs)

            scratch += (
                f"\nPLANSTEP {plan_idx + 1}\n"
                f"ACTION={json.dumps(js, ensure_ascii=False)}\n"
                f"OBS={obs_safe}\n"
            )
            memory.add({"plan_step": plan_idx + 1, "action": js, "obs": obs_safe})
            logger.log({"mode": "plan", "step": step_counter, "action": js,
                        "obs": obs, "tool_ms": tool_ms,
                        "scratch_hash": state_hash(scratch)})

            # Auto-finalize for calc
            if _is_calc_success(js, obs):
                ans = str(obs).strip()
                final = {"type": "final", "answer": ans, "confidence": 1.0}
                logger.log({"mode": "plan", "step": step_counter, "action": final,
                            "obs": obs, "tool_ms": tool_ms,
                            "scratch_hash": state_hash(scratch)})
                return _make_final_result(ans, 1.0, step_counter)

            # Replan on tool error (bounded)
            if obs.startswith("[tool_error]") and replans < cfg.max_replans:
                replans += 1
                try:
                    plan = _get_plan(
                        llm,
                        task + "\n\nNOTE: previous plan encountered tool error; revise.",
                        effective_plan_steps,
                    )
                    plan_idx = 0
                    break
                except Exception:
                    pass

        plan_idx += 1

    # Exhausted all plan steps -- attempt a final synthesis step
    if step_counter < cfg.max_steps:
        step_counter += 1
        synthesis_task = (
            f"{task}\n\n"
            "All plan steps have been executed. Based on the evidence gathered "
            "in the scratchpad, provide the final answer now."
        )
        mem_snip = json.dumps(memory.recent(6), ensure_ascii=False)
        prompt = build_react_prompt(synthesis_task, tool_names, scratch, mem_snip)
        raw = llm.complete(prompt)
        try:
            js = safe_json_loads(extract_first_json(raw))
            ok, _ = validate_action(js)
            if ok and js.get("type") == "final":
                logger.log({"mode": "plan", "step": step_counter, "action": js,
                            "obs": "", "scratch_hash": state_hash(scratch)})
                return _make_final_result(js["answer"], float(js["confidence"]), step_counter)

            if ok and js.get("type") == "tool":
                obs, tool_ms = _execute_tool(registry, js)
                if _is_calc_success(js, obs):
                    ans = str(obs).strip()
                    final = {"type": "final", "answer": ans, "confidence": 1.0}
                    logger.log({"mode": "plan", "step": step_counter, "action": final,
                                "obs": obs, "scratch_hash": state_hash(scratch)})
                    return _make_final_result(ans, 1.0, step_counter)
        except Exception:
            pass

    return _make_final_result("FAILED: plan completed without final answer", 0.0, step_counter)
