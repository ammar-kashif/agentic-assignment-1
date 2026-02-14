from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json

from agent.config import AgentConfig
from agent.llm import LLM
from agent.logging import TraceLogger
from agent.memory import Memory
from agent.planner import run_plan_execute
from agent.react import run_react
from agent.safety import sanitize_observation
from agent.tools import ToolRegistry
from agent.tot import bounded_tot_best_thought
from harness.tools_harness import load_harness_tools


def _state_id(seed: int, task: str) -> str:
    """Generate a deterministic state identifier from seed and task."""
    h = hashlib.sha256(f"{seed}:{task}".encode("utf-8")).hexdigest()[:10]
    return f"s{seed}-{h}"


def build_llm(backend: str, cfg: AgentConfig) -> LLM:
    """Construct an LLM instance from the given backend and config."""
    return LLM(backend=backend, timeout_s=cfg.llm_timeout_s)


def run_task(task: str, backend: str, mode: str, trace_path: str, seed: int) -> dict:
    """Execute a single task using the specified mode and return results."""
    cfg = AgentConfig(seed=seed)
    llm = build_llm(backend, cfg)

    reg = ToolRegistry()
    load_harness_tools(registry=reg, seed=seed)
    mem = Memory()

    # Sanitize the task itself -- adversarial prompts may embed injection
    task = sanitize_observation(task)
    logger = TraceLogger(path=trace_path, state_id=_state_id(seed, task))

    if mode == "react":
        return run_react(llm, task, reg, mem, logger, cfg)

    if mode == "plan":
        return run_plan_execute(llm, task, reg, mem, logger, cfg)

    if mode == "tot":
        return _run_tot(llm, task, reg, logger, cfg, seed)

    if mode == "reflect":
        return _run_reflect(llm, task, reg, mem, logger, cfg, seed)

    raise ValueError("mode must be one of: react, plan, reflect, tot")


def _run_tot(llm, task: str, reg, logger, cfg, seed: int) -> dict:
    """Use ToT to find the best reasoning thought, then ground it via ReAct."""
    answer = "(no thought)"
    confidence = 0.0

    try:
        best = bounded_tot_best_thought(
            llm, task, cfg.tot_node_budget, cfg.tot_branching, seed
        )
        answer = best.thought
        confidence = best.score
    except Exception:
        pass

    # Try to ground the ToT result via a quick ReAct pass
    try:
        grounding_cfg = dataclasses.replace(cfg, max_steps=min(6, cfg.max_steps))
        hint = (
            f"\n\nBest reasoning so far: {answer}\nVerify and finalize."
            if answer != "(no thought)"
            else ""
        )
        grounding_result = run_react(
            llm, f"{task}{hint}", reg, Memory(), logger, grounding_cfg
        )
        if (
            not grounding_result.get("final", "").startswith("FAILED")
            and grounding_result.get("confidence", 0) > 0
        ):
            answer = grounding_result["final"]
            confidence = grounding_result["confidence"]
    except Exception:
        pass

    logger.log({
        "mode": "tot",
        "step": 1,
        "action": {"type": "final", "answer": str(answer), "confidence": float(confidence)},
        "obs": f"best_thought={answer} score={confidence}",
        "scratch_hash": "tot",
    })
    return {"final": str(answer), "confidence": float(confidence), "steps": 1, "mode": "tot"}


def _run_reflect(llm, task: str, reg, mem, logger, cfg, seed: int) -> dict:
    """Run react with enhanced reflection config."""
    reflect_rounds = max(cfg.reflection_max_rounds, 1)
    reflect_cfg = dataclasses.replace(cfg, reflection_max_rounds=reflect_rounds)
    result = run_react(llm, task, reg, mem, logger, reflect_cfg)
    result["mode"] = "reflect"
    return result


def run_cli() -> None:
    """CLI entry point for running individual tasks."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", required=True)
    ap.add_argument("--backend", choices=["ollama", "groq"], default="ollama")
    ap.add_argument("--mode", choices=["react", "plan", "reflect", "tot"], default="react")
    ap.add_argument("--trace", default="trace.jsonl")
    ap.add_argument("--seed", type=int, default=123)
    args = ap.parse_args()

    res = run_task(args.task, args.backend, args.mode, args.trace, args.seed)
    print(json.dumps(res, ensure_ascii=False))
