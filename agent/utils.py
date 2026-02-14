from __future__ import annotations

import json
import re


def extract_first_json(text: str) -> str:
    """Extract the first balanced JSON object from *text*.

    Handles leading/trailing prose, escaped characters inside strings,
    nested objects/arrays, and markdown code-block fences.
    """
    text = re.sub(r"```(?:json)?\s*\n?", "", text)

    start = text.find("{")
    if start == -1:
        raise ValueError("No '{' found for JSON start")

    depth = 0
    in_str = False
    escape = False

    for i in range(start, len(text)):
        ch = text[i]

        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
        elif ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start : i + 1]

    raise ValueError("JSON object not balanced")


def safe_json_loads(s: str):
    """Parse JSON with light recovery for common LLM quirks.

    Recovers from trailing commas and single-quote usage.
    """
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass

    # Attempt recovery: strip trailing commas before } or ]
    cleaned = re.sub(r",\s*([}\]])", r"\1", s)
    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    # Attempt recovery: single-quote -> double-quote (best-effort)
    if "'" in s and '"' not in s:
        try:
            return json.loads(s.replace("'", '"'))
        except json.JSONDecodeError:
            pass

    # Re-raise the original error
    return json.loads(s)
