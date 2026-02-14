from __future__ import annotations

from typing import Any, Dict, Literal, Tuple

ActionType = Literal["tool", "final", "plan"]


def validate_action(obj: Dict[str, Any]) -> Tuple[bool, str]:
    """Return ``(True, "")`` for valid actions or ``(False, reason)``.

    Provides a human-readable explanation so the reflection module can
    use the feedback to fix invalid outputs.
    """
    if not isinstance(obj, dict):
        return False, "Action must be a JSON object (dict)"

    t = obj.get("type")
    if t is None:
        return False, "Missing required field 'type'"

    if t == "tool":
        if not isinstance(obj.get("name"), str):
            return False, "Tool action missing or non-string 'name' field"
        if not obj["name"].strip():
            return False, "Tool action 'name' is empty"
        if not isinstance(obj.get("args"), dict):
            return False, "Tool action missing or non-dict 'args' field"
        return True, ""

    if t == "final":
        if not isinstance(obj.get("answer"), str):
            return False, "Final action missing or non-string 'answer' field"
        conf = obj.get("confidence")
        if not isinstance(conf, (int, float)):
            return False, "Final action missing or non-numeric 'confidence' field"
        if not (0.0 <= float(conf) <= 1.0):
            return False, f"Final action 'confidence' must be 0.0-1.0, got {conf}"
        return True, ""

    if t == "plan":
        steps = obj.get("steps")
        if not isinstance(steps, list):
            return False, "Plan action missing or non-list 'steps' field"
        if not steps:
            return False, "Plan action 'steps' list is empty"
        for i, s in enumerate(steps):
            if not isinstance(s, str) or not s.strip():
                return False, f"Plan step {i} is not a non-empty string"
        return True, ""

    return False, f"Unknown action type '{t}'; expected 'tool', 'final', or 'plan'"


def is_valid_action(obj: Dict[str, Any]) -> bool:
    """Boolean wrapper around :func:`validate_action`."""
    ok, _ = validate_action(obj)
    return ok
