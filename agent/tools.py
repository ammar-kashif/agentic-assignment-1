from __future__ import annotations

import time
from typing import Any, Dict, List, Protocol, runtime_checkable


@runtime_checkable
class Tool(Protocol):
    name: str
    def run(self, args: Dict[str, Any]) -> str: ...


class ToolRegistry:
    """Registry with controlled error handling and execution metadata.

    Improvements over the original:
    * ``run()`` raises ``KeyError`` for unknown tools (unchanged — callers catch this)
    * ``safe_run()`` wraps execution with error formatting, timing, and retry
    * ``describe()`` provides tool descriptions for richer prompts
    """

    def __init__(self):
        self._tools: Dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def list_names(self) -> List[str]:
        return sorted(self._tools.keys())

    def has_tool(self, name: str) -> bool:
        return name in self._tools

    def run(self, name: str, args: Dict[str, Any]) -> str:
        """Execute a tool.  Raises KeyError for unknown tools.
        Other exceptions propagate from the tool itself."""
        if name not in self._tools:
            raise KeyError(f"Unknown tool: {name}")
        return self._tools[name].run(args)

    def safe_run(self, name: str, args: Dict[str, Any],
                 retries: int = 1) -> Dict[str, Any]:
        """Execute with automatic retry and structured result.

        Returns::

            {"ok": True,  "result": "...", "ms": 42}
            {"ok": False, "error": "...",  "ms": 42, "attempts": 2}

        *retries* = 1 means one attempt total (no retry).
        Set retries > 1 for flaky tools.
        """
        if name not in self._tools:
            return {"ok": False, "error": f"Unknown tool: {name}",
                    "ms": 0, "attempts": 0}

        last_err = ""
        for attempt in range(1, retries + 1):
            t0 = time.time()
            try:
                result = self._tools[name].run(args)
                ms = int((time.time() - t0) * 1000)
                return {"ok": True, "result": result, "ms": ms}
            except Exception as e:
                ms = int((time.time() - t0) * 1000)
                last_err = f"{type(e).__name__}: {e}"

        return {"ok": False, "error": last_err, "ms": ms,
                "attempts": retries}
