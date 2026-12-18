"""One LLM client for every AI-in-the-loop job (ROADMAP Workstream L).

Backend: GLM on the owner's z.ai GLM Coding Plan, reached ONLY through headless
Claude Code (the plan may be used only inside supported tools). Never the
Anthropic API: ANTHROPIC_API_KEY is removed from the child environment and the
base URL is pointed at z.ai's Anthropic-compatible endpoint.

    env -u ANTHROPIC_API_KEY ANTHROPIC_BASE_URL=$ZAI_ANTHROPIC_BASE_URL \
        ANTHROPIC_AUTH_TOKEN=$ZAI_API_KEY claude -p --model glm-5.4 \
        --output-format json --tools "" --max-turns 1 ...

* Runs in a neutral temp directory (no repo context, no CLAUDE.md), with no
  tools, no MCP servers, no user/project settings and no session persistence.
* Every call is cached in data/llm_cache/<sha256(model, system, prompt)>.json,
  so re-runs cost nothing.
* At most MAX_PARALLEL calls run at once across threads of this process;
  errors back off exponentially.
* The key is read from .env and only ever placed in the child's environment.
  It is never printed, logged or written to the cache.

`run(prompt, schema_hint)` returns an LLMResult with the parsed JSON reply and
metadata (model, cached, latency). A FakeBackend serves tests.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Protocol

ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = ROOT / ".env"
CACHE_DIR = ROOT / "data" / "llm_cache"
DEFAULT_MODEL = "glm-5.4"
MAX_PARALLEL = 3
SYSTEM_PROMPT = (
    "You are a careful document-analysis assistant. You have no tools. "
    "Answer with one strict JSON value only: no prose, no markdown fences."
)

_slots = threading.BoundedSemaphore(MAX_PARALLEL)


class LLMError(RuntimeError):
    pass


@dataclass
class LLMResult:
    data: object             # parsed JSON reply
    model: str
    cached: bool
    latency_s: float
    raw: str = ""
    key: str = ""
    usage: dict = field(default_factory=dict)


class Backend(Protocol):
    model: str

    def complete(self, system: str, prompt: str) -> tuple[str, dict]:
        """Return (reply text, metadata with at least 'model')."""


# ------------------------------------------------------------------ env / cache
def load_env(path: Path = ENV_FILE) -> dict[str, str]:
    """Parse KEY=VALUE lines from .env (no shell expansion). Values are never logged."""
    out: dict[str, str] = {}
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        v = v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "'\"":
            v = v[1:-1]
        out[k.strip()] = v
    return out


def cache_key(model: str, system: str, prompt: str) -> str:
    h = hashlib.sha256()
    for part in (model, system, prompt):
        h.update(part.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


def parse_json_reply(text: str):
    """Parse a JSON reply, tolerating ``` fences or a little prose around it."""
    t = (text or "").strip()
    m = re.search(r"```(?:json)?\s*(.*?)```", t, re.S)
    if m:
        t = m.group(1).strip()
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        pass
    starts = [i for i in (t.find("{"), t.find("[")) if i >= 0]
    if starts:
        s = min(starts)
        end = t.rfind("}" if t[s] == "{" else "]")
        if end > s:
            return json.loads(t[s:end + 1])
    raise LLMError("reply is not JSON")


# ------------------------------------------------------------------ backends
class ClaudeCodeZaiBackend:
    """Headless Claude Code pointed at z.ai (GLM Coding Plan). Never Anthropic."""

    def __init__(self, model: str | None = None, timeout: float = 600.0,
                 env_file: Path = ENV_FILE, effort: str | None = None):
        env = load_env(env_file)
        self.model = model or env.get("ZAI_MODEL") or DEFAULT_MODEL
        self._base_url = env.get("ZAI_ANTHROPIC_BASE_URL") or os.environ.get("ZAI_ANTHROPIC_BASE_URL", "")
        self._key = env.get("ZAI_API_KEY") or os.environ.get("ZAI_API_KEY", "")
        self.timeout = timeout
        self.effort = effort  # claude --effort (low|medium|high); None = CLI default
        if not self._key or not self._base_url:
            raise LLMError("ZAI_API_KEY / ZAI_ANTHROPIC_BASE_URL missing in .env")
        if "z.ai" not in self._base_url:
            raise LLMError("ZAI_ANTHROPIC_BASE_URL must point at z.ai (no Anthropic API use)")

    def _env(self) -> dict[str, str]:
        env = {k: v for k, v in os.environ.items()
               if k not in ("ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_BASE_URL",
                            "ANTHROPIC_MODEL", "CLAUDE_CODE_USE_BEDROCK", "CLAUDE_CODE_USE_VERTEX")}
        env["ANTHROPIC_BASE_URL"] = self._base_url
        env["ANTHROPIC_AUTH_TOKEN"] = self._key
        return env

    def complete(self, system: str, prompt: str) -> tuple[str, dict]:
        cmd = ["claude", "-p", "--model", self.model, "--output-format", "json",
               "--tools", "", "--max-turns", "1", "--strict-mcp-config",
               "--setting-sources", "", "--no-session-persistence",
               "--system-prompt", system]
        if self.effort:
            cmd += ["--effort", self.effort]
        with tempfile.TemporaryDirectory(prefix="llm-neutral-") as cwd:
            try:
                p = subprocess.run(cmd, input=prompt, capture_output=True, text=True,
                                   cwd=cwd, env=self._env(), timeout=self.timeout)
            except subprocess.TimeoutExpired as e:
                raise LLMError("claude -p timed out") from e
        try:
            env = json.loads(p.stdout)
        except json.JSONDecodeError as e:
            # stderr may mention the endpoint but never the key; keep it short anyway
            raise LLMError(f"claude -p exit {p.returncode}, no JSON envelope") from e
        if env.get("is_error") or env.get("subtype") != "success":
            raise LLMError(f"claude -p error: {env.get('subtype')} {env.get('api_error_status')}"
                           f" {str(env.get('result'))[:200]}")
        used = list((env.get("modelUsage") or {}).keys())
        if used != [self.model]:
            raise LLMError(f"unexpected model usage {used}, expected {self.model}")
        return env.get("result") or "", {"model": used[0], "usage": env.get("usage", {}),
                                          "duration_ms": env.get("duration_ms")}


class FakeBackend:
    """Deterministic backend for tests: responder(prompt) -> reply text or object."""

    def __init__(self, responder: Callable[[str], object], model: str = "fake-glm"):
        self.responder = responder
        self.model = model
        self.calls: list[str] = []

    def complete(self, system: str, prompt: str) -> tuple[str, dict]:
        self.calls.append(prompt)
        r = self.responder(prompt)
        return (r if isinstance(r, str) else json.dumps(r)), {"model": self.model}


# ------------------------------------------------------------------ client
class LLMClient:
    def __init__(self, backend: Backend | None = None, cache_dir: Path | None = CACHE_DIR,
                 retries: int = 4, backoff_s: float = 5.0, system: str = SYSTEM_PROMPT):
        self.backend = backend if backend is not None else ClaudeCodeZaiBackend()
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.retries = retries
        self.backoff_s = backoff_s
        self.system = system
        self.stats = {"cached": 0, "live": 0, "errors": 0}
        self._lock = threading.Lock()

    @property
    def model(self) -> str:
        return self.backend.model

    def _bump(self, k: str) -> None:
        with self._lock:
            self.stats[k] += 1

    def run(self, prompt: str, schema_hint: str = "") -> LLMResult:
        """Send prompt (+ schema hint) and return the parsed JSON reply."""
        full = prompt if not schema_hint else (
            f"{prompt}\n\nRespond with strict JSON only, matching this shape:\n{schema_hint}")
        effort = getattr(self.backend, "effort", None)
        key = cache_key(self.model if not effort else f"{self.model}@{effort}", self.system, full)
        path = self.cache_dir / f"{key}.json" if self.cache_dir else None
        if path and path.exists():
            rec = json.loads(path.read_text())
            self._bump("cached")
            return LLMResult(parse_json_reply(rec["reply"]), rec["model"], True, 0.0,
                             rec["reply"], key, rec.get("usage", {}))
        last: Exception | None = None
        for attempt in range(self.retries + 1):
            t0 = time.monotonic()
            try:
                with _slots:
                    reply, meta = self.backend.complete(self.system, full)
                data = parse_json_reply(reply)
            except Exception as e:  # noqa: BLE001 - retried, then re-raised
                last = e
                self._bump("errors")
                if attempt < self.retries:
                    time.sleep(self.backoff_s * (2 ** attempt))
                continue
            dt = time.monotonic() - t0
            self._bump("live")
            if path:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(".tmp")
                tmp.write_text(json.dumps({"model": meta["model"], "system": self.system,
                                           "prompt": full, "reply": reply,
                                           "usage": meta.get("usage", {}),
                                           "latency_s": round(dt, 2), "created": time.time()}))
                tmp.replace(path)
            return LLMResult(data, meta["model"], False, dt, reply, key, meta.get("usage", {}))
        raise LLMError(f"giving up after {self.retries + 1} attempts: {last}")


_default: LLMClient | None = None


def run(prompt: str, schema_hint: str = "") -> LLMResult:
    """Module-level convenience using the z.ai backend and the on-disk cache."""
    global _default
    if _default is None:
        _default = LLMClient()
    return _default.run(prompt, schema_hint)
