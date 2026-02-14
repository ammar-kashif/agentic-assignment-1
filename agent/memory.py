from __future__ import annotations

import json
from collections import Counter
from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class Memory:
    """Episodic memory with failure tracking and loop detection.

    Beyond simple event storage the memory now tracks:
    * per-tool failure counts   -> lets prompts warn about unreliable tools
    * recent action fingerprints -> detects the agent repeating itself
    """

    episodic: List[Dict[str, Any]] = field(default_factory=list)

    # ---- failure bookkeeping ----
    _tool_failures: Counter = field(default_factory=Counter)
    _tool_successes: Counter = field(default_factory=Counter)

    # ---- loop detection ----
    _action_fingerprints: List[str] = field(default_factory=list)

    # ------------------------------------------------------------------
    # core API (kept backward-compatible)
    # ------------------------------------------------------------------

    def add(self, event: Dict[str, Any]) -> None:
        self.episodic.append(event)

        # Track tool outcomes
        action = event.get("action") or {}
        obs = str(event.get("obs", ""))
        if action.get("type") == "tool":
            tool_name = action.get("name", "")
            if obs.startswith("[tool_error]"):
                self._tool_failures[tool_name] += 1
            else:
                self._tool_successes[tool_name] += 1

            # fingerprint = tool_name + sorted args
            fp = self._fingerprint(action)
            self._action_fingerprints.append(fp)

    def recent(self, k: int = 6) -> List[Dict[str, Any]]:
        return self.episodic[-k:]

    # ------------------------------------------------------------------
    # failure tracking
    # ------------------------------------------------------------------

    def failure_count(self, tool_name: str) -> int:
        """How many times *tool_name* returned an error."""
        return self._tool_failures.get(tool_name, 0)

    def success_count(self, tool_name: str) -> int:
        return self._tool_successes.get(tool_name, 0)

    def unreliable_tools(self, threshold: int = 2) -> List[str]:
        """Return tool names that have failed >= *threshold* times."""
        return [t for t, c in self._tool_failures.items() if c >= threshold]

    # ------------------------------------------------------------------
    # loop detection
    # ------------------------------------------------------------------

    def is_looping(self, window: int = 3) -> bool:
        """True if the last *window* actions are identical (same tool + args)."""
        if len(self._action_fingerprints) < window:
            return False
        tail = self._action_fingerprints[-window:]
        return len(set(tail)) == 1

    def consecutive_duplicates(self) -> int:
        """How many times in a row the most recent action has been repeated."""
        if not self._action_fingerprints:
            return 0
        last = self._action_fingerprints[-1]
        count = 0
        for fp in reversed(self._action_fingerprints):
            if fp == last:
                count += 1
            else:
                break
        return count

    # ------------------------------------------------------------------
    # context for prompts
    # ------------------------------------------------------------------

    def tool_reliability_note(self) -> str:
        """A short string the prompt builder can inject to warn about flaky tools."""
        notes: List[str] = []
        for t in self.unreliable_tools():
            fc = self._tool_failures[t]
            notes.append(f"Tool '{t}' has failed {fc} times - consider alternatives or verify its output")
        if self.is_looping():
            notes.append("WARNING: You are repeating the same action - try a different approach")
        return "\n".join(notes)

    # ------------------------------------------------------------------
    # internals
    # ------------------------------------------------------------------

    @staticmethod
    def _fingerprint(action: Dict[str, Any]) -> str:
        name = action.get("name", "")
        args = action.get("args", {})
        try:
            args_s = json.dumps(args, sort_keys=True, ensure_ascii=False)
        except Exception:
            args_s = str(args)
        return f"{name}:{args_s}"
