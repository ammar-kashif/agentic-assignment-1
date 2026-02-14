from __future__ import annotations

import json

from agent.prompts import build_reflection_prompt
from agent.protocol import validate_action
from agent.utils import extract_first_json, safe_json_loads


def repair_action(llm, task: str, last_output, error: str) -> dict:
    """Single-shot repair attempt.

    Called inside a bounded retry loop (see ``bounded_repair``).
    Accepts *last_output* as str or dict so callers that already
    partially parsed can hand it through.
    """
    if isinstance(last_output, dict):
        last_output = json.dumps(last_output, ensure_ascii=False)

    prompt = build_reflection_prompt(task, str(last_output), error)
    raw = llm.complete(prompt)

    try:
        js_str = extract_first_json(raw)
        js = safe_json_loads(js_str)
    except Exception as e:
        raise ValueError(f"Reflection produced unparseable output: {e}")

    ok, reason = validate_action(js)
    if not ok or js.get("type") == "plan":
        raise ValueError(f"Reflection did not return a valid tool/final action: {reason}")
    return js


def bounded_repair(llm, task: str, raw_output, error: str, max_rounds: int = 3) -> dict:
    """Try up to *max_rounds* reflection attempts to obtain a valid action.

    Each round feeds the *previous* failed output and error back into
    the reflection prompt so the model can learn from its own mistakes.
    Returns a valid action dict or raises ``ValueError`` after exhaustion.
    """
    cur = raw_output
    last_err = error

    for attempt in range(max_rounds):
        try:
            return repair_action(llm, task, cur, last_err)
        except Exception as e:
            last_err = f"Repair attempt {attempt + 1}/{max_rounds} failed: {e}"
            cur = str(cur)  # ensure string for next prompt

    raise ValueError(f"Could not repair action after {max_rounds} rounds: {last_err}")
