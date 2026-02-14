from __future__ import annotations

import json
import os
import pathlib
import subprocess
import time
import urllib.error
import urllib.request


def _load_dotenv() -> None:
    """Best-effort loader for .env files using only stdlib.

    Searches for .env in the current working directory, then walks up to
    the project root (detected by pyproject.toml).  Sets any KEY=VALUE
    pairs that are not already in ``os.environ``.
    """
    candidates = [
        pathlib.Path.cwd() / ".env",
        pathlib.Path(__file__).resolve().parent / ".env",           # agent/.env
        pathlib.Path(__file__).resolve().parent.parent / ".env",    # agentos8/.env
    ]
    for p in candidates:
        if p.is_file():
            for line in p.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                key, _, value = line.partition("=")
                key = key.strip()
                value = value.strip().strip("'\"")  # remove quotes
                if key and key not in os.environ:
                    os.environ[key] = value
            return  # stop after first .env found


# Run once on import
_load_dotenv()


class LLM:
    """Minimal LLM wrapper (stdlib only) with retry on transient failures.

    Tests monkeypatch this class, so keep the ``complete()`` interface stable.
    """

    def __init__(self, backend: str = "ollama", timeout_s: int = 60,
                 max_retries: int = 3):
        self.backend = backend.lower()
        self.timeout_s = timeout_s
        self.max_retries = max_retries

    def complete(self, prompt: str) -> str:
        """Call the LLM and return a non-empty string.

        Retries up to ``max_retries`` times on transient errors (network
        timeouts, empty outputs, HTTP 5xx/429).  Uses longer backoff for
        rate-limit (429) errors.  Raises on persistent failure.
        """
        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                if self.backend == "ollama":
                    return self._ollama(prompt)
                if self.backend == "groq":
                    return self._groq(prompt)
                raise ValueError("backend must be 'ollama' or 'groq'")
            except Exception as e:
                last_err = e
                if attempt < self.max_retries:
                    err_str = str(e)
                    # Rate-limit errors need longer backoff
                    if "429" in err_str or "rate" in err_str.lower():
                        time.sleep(min(5.0 * attempt, 30.0))
                    else:
                        time.sleep(0.5 * attempt)
        raise last_err  # type: ignore[misc]

    # ------------------------------------------------------------------
    # Backend implementations
    # ------------------------------------------------------------------

    def _ollama(self, prompt: str) -> str:
        model = os.getenv("OLLAMA_MODEL", "qwen2.5:1.5b")
        p = subprocess.run(
            ["ollama", "run", model],
            input=prompt.encode("utf-8"),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            check=False,
            timeout=self.timeout_s,
        )
        out = p.stdout.decode("utf-8", errors="ignore").strip()
        if not out:
            err = p.stderr.decode("utf-8", errors="ignore")
            raise RuntimeError(f"Ollama empty output. stderr={err[:250]}")
        return out

    def _groq(self, prompt: str) -> str:
        api_key = os.getenv("GROQ_API_KEY")
        model = os.getenv("GROQ_MODEL", "openai/gpt-oss-20b")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY is not set")

        url = "https://api.groq.com/openai/v1/chat/completions"

        # Split the system prompt from user content for better compliance.
        # The SYSTEM constant is always at the top of our prompts.
        sys_msg = ""
        user_msg = prompt
        if prompt.startswith("You are an agent controller"):
            # Find end of system section (before TASK:)
            task_idx = prompt.find("\nTASK:")
            if task_idx > 0:
                sys_msg = prompt[:task_idx].strip()
                user_msg = prompt[task_idx:].strip()

        messages = []
        if sys_msg:
            messages.append({"role": "system", "content": sys_msg})
        messages.append({"role": "user", "content": user_msg})

        payload = {
            "model": model,
            "messages": messages,
            "temperature": 0.2,
            "response_format": {"type": "json_object"},
        }
        data = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(
            url, data=data,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "User-Agent": "agentos8/0.1",
            },
        )
        try:
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                raw = resp.read().decode("utf-8", errors="ignore")
        except urllib.error.HTTPError as e:
            body = ""
            try:
                body = e.read().decode("utf-8", errors="ignore")[:500]
            except Exception:
                pass

            # Recover from tool_use_failed errors: some models emit native
            # tool calls even when no tools are defined.  Groq rejects these
            # with HTTP 400 but includes the intended output in
            # "failed_generation".
            recovered = self._recover_failed_generation(e.code, body)
            if recovered is not None:
                return recovered

            raise RuntimeError(f"Groq HTTP {e.code}: {body}") from e
        except urllib.error.URLError as e:
            raise RuntimeError(f"Groq request failed: {e}") from e

        obj = json.loads(raw)
        msg = obj["choices"][0]["message"]

        # Primary path: model returns text content
        text = (msg.get("content") or "").strip()

        # Fallback: some models put output into tool_calls instead of content
        if not text and msg.get("tool_calls"):
            text = self._convert_tool_call(msg["tool_calls"][0])

        if not text:
            raise RuntimeError("Groq returned empty content")
        return text

    # ------------------------------------------------------------------
    # Groq error-recovery helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _convert_native_tool_call(tc: dict) -> str:
        """Convert a native tool-call dict to our action protocol format."""
        if "name" in tc and "arguments" in tc and "type" not in tc:
            return json.dumps({
                "type": "tool",
                "name": tc["name"],
                "args": tc["arguments"],
            })
        return ""

    @staticmethod
    def _recover_failed_generation(status_code: int, body: str):
        """Try to extract usable output from a Groq tool_use_failed error.

        Returns the recovered text, or None if recovery is not possible.
        """
        if status_code != 400 or "tool_use_failed" not in body:
            return None
        try:
            err_obj = json.loads(body)
            fg = err_obj.get("error", {}).get("failed_generation", "")
            if not fg or not fg.strip():
                return None
            # Try to convert native tool-call format to our protocol
            try:
                tc = json.loads(fg)
                converted = LLM._convert_native_tool_call(tc)
                if converted:
                    return converted
            except (json.JSONDecodeError, TypeError):
                pass
            return fg.strip()
        except Exception:
            return None

    @staticmethod
    def _convert_tool_call(tool_call: dict) -> str:
        """Convert an OpenAI-style tool_call to our action JSON format."""
        try:
            fn = tool_call["function"]
            fn_name = fn.get("name", "")
            fn_args = fn.get("arguments", "{}")
            if isinstance(fn_args, str):
                fn_args = json.loads(fn_args)
            return json.dumps({
                "type": "tool",
                "name": fn_name,
                "args": fn_args,
            })
        except Exception:
            return ""
