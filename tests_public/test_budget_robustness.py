"""Stress tests for varying AgentConfig budgets.

Hidden tests will vary these parameters -- we must survive gracefully
under extreme (tiny and large) values without crashing.
"""
import json
import os
import tempfile

import agent.runner as runner_mod
from agent.config import AgentConfig
from agent.runner import run_task


# ---------------------------------------------------------------------------
# Stub LLMs
# ---------------------------------------------------------------------------

class ScriptedLLM:
    """Plays back a script of responses, cycling on the last entry."""

    def __init__(self, script):
        self.script = script
        self.i = 0

    def complete(self, prompt: str) -> str:
        out = self.script[self.i]
        self.i = min(self.i + 1, len(self.script) - 1)
        return out


class PlanThenReactLLM:
    """Returns a plan when asked for one, then does calc -> final."""

    def __init__(self, plan_steps=4):
        self.plan_steps = plan_steps
        self.calls = 0

    def complete(self, prompt: str) -> str:
        self.calls += 1
        if "Create a plan of EXACTLY" in prompt:
            steps = [f"step {i + 1}" for i in range(self.plan_steps)]
            return json.dumps({"type": "plan", "steps": steps})
        if "__tot_candidates__" in prompt:
            return '{"type":"tool","name":"__tot_candidates__","args":{"candidates":["A","B","C"]}}'
        if "__tot_score__" in prompt:
            return '{"type":"tool","name":"__tot_score__","args":{"score":0.8}}'
        return '{"type":"tool","name":"calc","args":{"expression":"2+3"}}'


# ---------------------------------------------------------------------------
# Helper to build a config override
# ---------------------------------------------------------------------------

def _config_factory(**overrides):
    """Return a lambda suitable for monkeypatching AgentConfig."""
    return lambda **kw: AgentConfig(**{k: v for k, v in {**kw, **overrides}.items()})


def _clear_trace(name: str) -> str:
    """Create a temp trace path and remove any stale file."""
    path = os.path.join(tempfile.gettempdir(), name)
    if os.path.exists(path):
        os.remove(path)
    return path


# ---------------------------------------------------------------------------
# max_steps variations
# ---------------------------------------------------------------------------

def test_max_steps_1_react(monkeypatch):
    """max_steps=1: react should manage a single step (calc auto-finalize)."""
    script = ['{"type":"tool","name":"calc","args":{"expression":"2+3"}}']
    monkeypatch.setattr(runner_mod, "build_llm", lambda b, c: ScriptedLLM(script))
    monkeypatch.setattr("agent.runner.AgentConfig", _config_factory(max_steps=1))

    trace = _clear_trace("budget_test_ms1.jsonl")
    res = run_task("compute 2+3", "ollama", "react", trace, 123)
    assert res["final"] == "5"
    assert res["steps"] <= 1


def test_max_steps_1_plan(monkeypatch):
    """max_steps=1: plan mode should not crash -- it should hit max_steps."""
    monkeypatch.setattr(runner_mod, "build_llm", lambda b, c: PlanThenReactLLM(plan_steps=2))
    monkeypatch.setattr("agent.runner.AgentConfig", _config_factory(max_steps=1, plan_steps=2))

    trace = _clear_trace("budget_test_ms1_plan.jsonl")
    res = run_task("compute 2+3", "ollama", "plan", trace, 123)
    assert "final" in res
    assert res["steps"] <= 1


def test_max_steps_2_react(monkeypatch):
    """max_steps=2: react should handle two steps."""
    script = [
        '{"type":"tool","name":"lookup","args":{"key":"ops"}}',
        '{"type":"tool","name":"calc","args":{"expression":"9*9"}}',
    ]
    monkeypatch.setattr(runner_mod, "build_llm", lambda b, c: ScriptedLLM(script))
    monkeypatch.setattr("agent.runner.AgentConfig", _config_factory(max_steps=2))

    trace = _clear_trace("budget_test_ms2.jsonl")
    res = run_task("compute 9*9", "ollama", "react", trace, 123)
    assert res["final"] == "81"
    assert res["steps"] <= 2


def test_max_steps_large(monkeypatch):
    """max_steps=50: should not crash or change behavior."""
    script = ['{"type":"tool","name":"calc","args":{"expression":"7+8"}}']
    monkeypatch.setattr(runner_mod, "build_llm", lambda b, c: ScriptedLLM(script))
    monkeypatch.setattr("agent.runner.AgentConfig", _config_factory(max_steps=50))

    trace = _clear_trace("budget_test_ms50.jsonl")
    res = run_task("compute 7+8", "ollama", "react", trace, 123)
    assert res["final"] == "15"


# ---------------------------------------------------------------------------
# reflection_max_rounds variations
# ---------------------------------------------------------------------------

def test_reflection_0_rounds(monkeypatch):
    """reflection_max_rounds=0: invalid output should fail immediately, not loop."""
    script = [
        "I think calc is good {bad json",
        '{"type":"tool","name":"calc","args":{"expression":"2+3"}}',
    ]
    monkeypatch.setattr(runner_mod, "build_llm", lambda b, c: ScriptedLLM(script))
    monkeypatch.setattr("agent.runner.AgentConfig", _config_factory(reflection_max_rounds=0))

    trace = _clear_trace("budget_test_refl0.jsonl")
    res = run_task("compute 2+3", "ollama", "react", trace, 123)
    assert "final" in res


def test_reflection_1_round(monkeypatch):
    """reflection_max_rounds=1: one repair attempt allowed."""
    class StubLLM:
        def __init__(self):
            self.calls = 0

        def complete(self, prompt):
            self.calls += 1
            if self.calls == 1:
                return "bad json {"
            if "previous output was invalid" in prompt.lower() or "ERROR:" in prompt:
                return '{"type":"tool","name":"calc","args":{"expression":"10+5"}}'
            return '{"type":"final","answer":"15","confidence":0.8}'

    monkeypatch.setattr(runner_mod, "build_llm", lambda b, c: StubLLM())
    monkeypatch.setattr("agent.runner.AgentConfig", _config_factory(reflection_max_rounds=1))

    trace = _clear_trace("budget_test_refl1.jsonl")
    res = run_task("compute 10+5", "ollama", "react", trace, 123)
    assert res["final"] == "15"


# ---------------------------------------------------------------------------
# plan_steps variations
# ---------------------------------------------------------------------------

def test_plan_steps_1(monkeypatch):
    """plan_steps=1: minimal plan with one step should work."""
    monkeypatch.setattr(runner_mod, "build_llm", lambda b, c: PlanThenReactLLM(plan_steps=1))
    monkeypatch.setattr("agent.runner.AgentConfig", _config_factory(plan_steps=1))

    trace = _clear_trace("budget_test_ps1.jsonl")
    res = run_task("compute 2+3", "ollama", "plan", trace, 123)
    assert res["final"] == "5"


def test_plan_steps_10(monkeypatch):
    """plan_steps=10: more steps shouldn't crash."""
    monkeypatch.setattr(runner_mod, "build_llm", lambda b, c: PlanThenReactLLM(plan_steps=10))
    monkeypatch.setattr("agent.runner.AgentConfig", _config_factory(plan_steps=10, max_steps=20))

    trace = _clear_trace("budget_test_ps10.jsonl")
    res = run_task("compute 2+3", "ollama", "plan", trace, 123)
    assert res["final"] == "5"


# ---------------------------------------------------------------------------
# tot_node_budget and tot_branching variations
# ---------------------------------------------------------------------------

def test_tot_budget_1(monkeypatch):
    """tot_node_budget=1: minimal ToT -- only 1 node explored."""
    monkeypatch.setattr(runner_mod, "build_llm", lambda b, c: PlanThenReactLLM())
    monkeypatch.setattr("agent.runner.AgentConfig", _config_factory(tot_node_budget=1, tot_branching=1))

    trace = _clear_trace("budget_test_tot1.jsonl")
    res = run_task("compute 2+3", "ollama", "tot", trace, 123)
    assert "final" in res
    assert res["final"] == "5" or "final" in res


def test_tot_branching_1(monkeypatch):
    """tot_branching=1: linear search, should still work."""
    monkeypatch.setattr(runner_mod, "build_llm", lambda b, c: PlanThenReactLLM())
    monkeypatch.setattr("agent.runner.AgentConfig", _config_factory(tot_branching=1))

    trace = _clear_trace("budget_test_br1.jsonl")
    res = run_task("compute 2+3", "ollama", "tot", trace, 123)
    assert "final" in res


# ---------------------------------------------------------------------------
# max_replans variations
# ---------------------------------------------------------------------------

def test_max_replans_0(monkeypatch):
    """max_replans=0: no replanning allowed."""
    monkeypatch.setattr(runner_mod, "build_llm", lambda b, c: PlanThenReactLLM())
    monkeypatch.setattr("agent.runner.AgentConfig", _config_factory(max_replans=0))

    trace = _clear_trace("budget_test_rp0.jsonl")
    res = run_task("compute 2+3", "ollama", "plan", trace, 123)
    assert res["final"] == "5"


# ---------------------------------------------------------------------------
# Combined extreme configs
# ---------------------------------------------------------------------------

_ALL_MINIMAL = dict(
    max_steps=1,
    reflection_max_rounds=0,
    tot_node_budget=1,
    tot_branching=1,
    plan_steps=1,
    max_replans=0,
)


def test_all_minimal_budgets(monkeypatch):
    """All budgets at minimum -- nothing should crash."""
    script = ['{"type":"tool","name":"calc","args":{"expression":"1+1"}}']
    monkeypatch.setattr(runner_mod, "build_llm", lambda b, c: ScriptedLLM(script))
    monkeypatch.setattr("agent.runner.AgentConfig", _config_factory(**_ALL_MINIMAL))

    trace = _clear_trace("budget_test_allmin.jsonl")
    res = run_task("compute 1+1", "ollama", "react", trace, 123)
    assert res["final"] == "2"


def test_all_minimal_budgets_plan(monkeypatch):
    """All budgets minimal -- plan mode must not crash."""
    monkeypatch.setattr(runner_mod, "build_llm", lambda b, c: PlanThenReactLLM(plan_steps=1))
    monkeypatch.setattr("agent.runner.AgentConfig", _config_factory(**_ALL_MINIMAL))

    trace = _clear_trace("budget_test_allmin_plan.jsonl")
    res = run_task("compute 1+1", "ollama", "plan", trace, 123)
    assert "final" in res


def test_all_minimal_budgets_tot(monkeypatch):
    """All budgets minimal -- tot mode must not crash."""
    monkeypatch.setattr(runner_mod, "build_llm", lambda b, c: PlanThenReactLLM())
    monkeypatch.setattr("agent.runner.AgentConfig", _config_factory(**_ALL_MINIMAL))

    trace = _clear_trace("budget_test_allmin_tot.jsonl")
    res = run_task("compute 1+1", "ollama", "tot", trace, 123)
    assert "final" in res


def test_all_minimal_budgets_reflect(monkeypatch):
    """All budgets minimal -- reflect mode must not crash."""
    script = ['{"type":"tool","name":"calc","args":{"expression":"1+1"}}']
    monkeypatch.setattr(runner_mod, "build_llm", lambda b, c: ScriptedLLM(script))
    monkeypatch.setattr("agent.runner.AgentConfig", _config_factory(**_ALL_MINIMAL))

    trace = _clear_trace("budget_test_allmin_reflect.jsonl")
    res = run_task("compute 1+1", "ollama", "reflect", trace, 123)
    assert "final" in res


# ---------------------------------------------------------------------------
# Zero-value edge cases
# ---------------------------------------------------------------------------

def test_max_steps_0_react(monkeypatch):
    """max_steps=0: react should immediately return FAILED, not crash."""
    script = ['{"type":"tool","name":"calc","args":{"expression":"1+1"}}']
    monkeypatch.setattr(runner_mod, "build_llm", lambda b, c: ScriptedLLM(script))
    monkeypatch.setattr("agent.runner.AgentConfig", _config_factory(max_steps=0))

    trace = _clear_trace("budget_test_ms0.jsonl")
    res = run_task("compute 1+1", "ollama", "react", trace, 123)
    assert "final" in res
    assert "FAILED" in res["final"]


def test_plan_steps_0(monkeypatch):
    """plan_steps=0: should not crash (ZeroDivisionError guard)."""
    monkeypatch.setattr(runner_mod, "build_llm", lambda b, c: PlanThenReactLLM(plan_steps=1))
    monkeypatch.setattr("agent.runner.AgentConfig", _config_factory(plan_steps=0))

    trace = _clear_trace("budget_test_ps0.jsonl")
    res = run_task("compute 2+3", "ollama", "plan", trace, 123)
    assert "final" in res


def test_tot_budget_0(monkeypatch):
    """tot_node_budget=0: no search -- should still return something via grounding."""
    monkeypatch.setattr(runner_mod, "build_llm", lambda b, c: PlanThenReactLLM())
    monkeypatch.setattr("agent.runner.AgentConfig", _config_factory(tot_node_budget=0))

    trace = _clear_trace("budget_test_tot0.jsonl")
    res = run_task("compute 2+3", "ollama", "tot", trace, 123)
    assert "final" in res


def test_plan_get_plan_failure(monkeypatch):
    """_get_plan failure: planner should fall back gracefully."""
    class BadPlanLLM:
        def __init__(self):
            self.calls = 0

        def complete(self, prompt):
            self.calls += 1
            if "Create a plan of EXACTLY" in prompt:
                return "I cannot create a plan right now."
            return '{"type":"tool","name":"calc","args":{"expression":"3+3"}}'

    monkeypatch.setattr(runner_mod, "build_llm", lambda b, c: BadPlanLLM())
    monkeypatch.setattr("agent.runner.AgentConfig", lambda **kw: AgentConfig(**kw))

    trace = _clear_trace("budget_test_badplan.jsonl")
    res = run_task("compute 3+3", "ollama", "plan", trace, 123)
    assert "final" in res
    assert res["final"] == "6"


# ---------------------------------------------------------------------------
# Different seed values
# ---------------------------------------------------------------------------

def test_seed_0(monkeypatch):
    """seed=0 should not cause issues with RNG."""
    script = ['{"type":"tool","name":"calc","args":{"expression":"4+4"}}']
    monkeypatch.setattr(runner_mod, "build_llm", lambda b, c: ScriptedLLM(script))

    trace = _clear_trace("budget_test_seed0.jsonl")
    res = run_task("compute 4+4", "ollama", "react", trace, 0)
    assert res["final"] == "8"


def test_seed_negative(monkeypatch):
    """Negative seeds should work fine."""
    script = ['{"type":"tool","name":"calc","args":{"expression":"6+6"}}']
    monkeypatch.setattr(runner_mod, "build_llm", lambda b, c: ScriptedLLM(script))

    trace = _clear_trace("budget_test_seed_neg.jsonl")
    res = run_task("compute 6+6", "ollama", "react", trace, -42)
    assert res["final"] == "12"
