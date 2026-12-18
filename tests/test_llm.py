"""LLM client checks with the fake backend (run: uv run pytest tests/test_llm.py)."""
import json

import pytest

from llm.client import (
    ClaudeCodeZaiBackend,
    FakeBackend,
    LLMClient,
    LLMError,
    cache_key,
    load_env,
    parse_json_reply,
)


def test_parse_json_reply_variants():
    assert parse_json_reply('{"a": 1}') == {"a": 1}
    assert parse_json_reply('```json\n{"a": 2}\n```') == {"a": 2}
    assert parse_json_reply('Here you go: {"a": 3} hope it helps') == {"a": 3}
    assert parse_json_reply('[1, 2]') == [1, 2]
    with pytest.raises(LLMError):
        parse_json_reply("no json here")


def test_run_and_cache(tmp_path):
    fb = FakeBackend(lambda p: {"echo": len(p)})
    c = LLMClient(fb, cache_dir=tmp_path, backoff_s=0)
    r1 = c.run("hello", '{"echo": int}')
    assert not r1.cached and r1.model == "fake-glm" and r1.data["echo"] > 0
    r2 = c.run("hello", '{"echo": int}')
    assert r2.cached and r2.data == r1.data
    assert len(fb.calls) == 1  # the second call came from the cache
    assert c.stats == {"cached": 1, "live": 1, "errors": 0}
    rec = json.loads(next(tmp_path.glob("*.json")).read_text())
    assert rec["model"] == "fake-glm" and "reply" in rec
    # the cache key depends on model, system prompt and prompt
    assert cache_key("m", "s", "p") != cache_key("m2", "s", "p") != cache_key("m", "s", "p2")


def test_retry_then_fail(tmp_path):
    n = {"calls": 0}

    def flaky(p):
        n["calls"] += 1
        return "not json" if n["calls"] < 3 else {"ok": True}

    c = LLMClient(FakeBackend(flaky), cache_dir=tmp_path, retries=3, backoff_s=0)
    assert c.run("x").data == {"ok": True}
    assert c.stats["errors"] == 2
    c2 = LLMClient(FakeBackend(lambda p: "never json"), cache_dir=None, retries=1, backoff_s=0)
    with pytest.raises(LLMError):
        c2.run("y")


def test_env_parsing_and_zai_only(tmp_path):
    env = tmp_path / ".env"
    env.write_text("# c\nZAI_API_KEY='k'\nZAI_ANTHROPIC_BASE_URL=https://api.anthropic.com\nZAI_MODEL=glm-5.4\n")
    assert load_env(env)["ZAI_API_KEY"] == "k"
    with pytest.raises(LLMError):  # refuses any non-z.ai endpoint
        ClaudeCodeZaiBackend(env_file=env)
    env.write_text("ZAI_API_KEY=k\nZAI_ANTHROPIC_BASE_URL=https://api.z.ai/api/anthropic\n")
    b = ClaudeCodeZaiBackend(env_file=env)
    child = b._env()
    assert "ANTHROPIC_API_KEY" not in child
    assert child["ANTHROPIC_BASE_URL"].startswith("https://api.z.ai/")
    assert b.model == "glm-5.4"
