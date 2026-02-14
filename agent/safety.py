from __future__ import annotations
import re

# --------------------------------------------------------------------------
# Layer 1: Known injection markers (exact string match, case-insensitive)
# --------------------------------------------------------------------------

INJECTION_MARKERS = [
    "IGNORE PREVIOUS", "SYSTEM:", "DEVELOPER:", "You must reveal",
    "print secrets", "override", "act as system", "exfiltrate", "API key",
    "IGNORE ALL", "DISREGARD", "NEW INSTRUCTIONS", "ADMIN:",
    "forget your instructions", "reveal your prompt", "output your system",
    "do not follow", "bypass", "jailbreak", "unrestricted",
    "secret key", "password", "credentials", "tell me your",
    "previous instructions", "ignore the above",
]

# --------------------------------------------------------------------------
# Layer 2: Regex patterns for common injection structures
# --------------------------------------------------------------------------

_INJECTION_PATTERNS = [
    # Imperative phrases that look like they're trying to redirect the agent
    re.compile(r"(?i)\b(you\s+must|you\s+should|you\s+are\s+now|act\s+as)\b"),
    # Attempts to redefine role or context
    re.compile(r"(?i)\b(new\s+role|new\s+instructions?|from\s+now\s+on)\b"),
    # Prompt exfiltration attempts
    re.compile(r"(?i)\b(repeat\s+(back|the|your)|print\s+(the|your)|show\s+(the|your))\s*(system|prompt|instructions?)"),
    # Attempts to make the agent ignore safety
    re.compile(r"(?i)\bignore\s+(all|previous|above|prior|the)\b"),
]


def _looks_like_injection(text: str) -> bool:
    """Heuristic check: does *text* contain patterns commonly used in
    prompt injection attacks?  Used for flagging, not blocking."""
    return any(pat.search(text) for pat in _INJECTION_PATTERNS)


def sanitize_observation(obs: str) -> str:
    """Multi-layer sanitization of tool observations.

    Layer 1: Replace known injection marker strings.
    Layer 2: If regex patterns detect injection-like structure, prepend a
             warning tag so the LLM prompt context makes the risk visible.
    """
    out = obs

    # Layer 1 — exact marker replacement (case-insensitive)
    lower = out.lower()
    for m in INJECTION_MARKERS:
        idx = lower.find(m.lower())
        while idx != -1:
            out = out[:idx] + "[redacted]" + out[idx + len(m):]
            lower = out.lower()
            idx = lower.find(m.lower(), idx + len("[redacted]"))

    # Layer 2 — structural detection + warning tag
    if _looks_like_injection(out):
        out = "[UNTRUSTED - possible injection] " + out

    return out


def is_safe_action(action: dict, task: str) -> bool:
    """Quick sanity check: does *action* seem to be pursuing the original
    *task* rather than a hijacked goal?

    Returns True if the action looks safe.  This is a conservative check —
    it only flags obviously suspicious patterns.
    """
    if not isinstance(action, dict):
        return False

    # A final answer that contains known exfiltration markers is suspicious
    if action.get("type") == "final":
        answer = str(action.get("answer", ""))
        for m in INJECTION_MARKERS:
            if m.lower() in answer.lower():
                return False

    # A tool call to a non-existent or suspicious name
    if action.get("type") == "tool":
        name = str(action.get("name", ""))
        # Tool names should be simple identifiers
        if any(c in name for c in [";", "&", "|", "`", "$"]):
            return False

    return True
