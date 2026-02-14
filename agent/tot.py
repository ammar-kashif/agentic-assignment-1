from __future__ import annotations

import random
from dataclasses import dataclass
from typing import List

from agent.prompts import build_tot_propose_prompt, build_tot_score_prompt
from agent.utils import extract_first_json, safe_json_loads


@dataclass
class ToTNode:
    thought: str
    score: float
    depth: int = 0


# ---------------------------------------------------------------------------
# Core ToT primitives
# ---------------------------------------------------------------------------

def _tot_candidates(llm, task: str, parent: str, k: int) -> List[str]:
    """Generate *k* candidate thoughts branching from *parent*."""
    raw = llm.complete(build_tot_propose_prompt(task, parent, k))
    js = safe_json_loads(extract_first_json(raw))
    # accept the pseudo-tool candidates structure
    cands = (js.get("args") or {}).get("candidates") if isinstance(js, dict) else None
    if not isinstance(cands, list):
        raise ValueError("ToT did not return a candidates list")
    # Tolerate minor count mismatches — return what we got (up to k)
    result = [str(c) for c in cands[:k]]
    if not result:
        raise ValueError("ToT returned empty candidates")
    return result


def _tot_score(llm, task: str, thought: str) -> float:
    """Score a single thought in [0.0, 1.0]."""
    raw = llm.complete(build_tot_score_prompt(task, thought))
    js = safe_json_loads(extract_first_json(raw))
    score = (js.get("args") or {}).get("score")
    if not isinstance(score, (int, float)):
        raise ValueError("ToT score missing")
    return max(0.0, min(1.0, float(score)))


# ---------------------------------------------------------------------------
# Bounded Tree-of-Thought search with pruning
# ---------------------------------------------------------------------------

def bounded_tot_best_thought(llm, task: str, node_budget: int,
                             branching: int, seed: int) -> ToTNode:
    """Best-first search over thought trees with budget enforcement and pruning.

    Improvements over original:
    * **Pruning**: frontier is capped; low-scoring nodes are dropped.
    * **Depth tracking**: nodes know how deep they are.
    * **RNG usage**: tie-breaking and candidate order use seeded randomness.
    * **Error resilience**: failed expansions skip rather than crash.
    """
    rng = random.Random(seed)
    best = ToTNode(thought="(start)", score=0.0, depth=0)
    frontier: List[ToTNode] = [best]
    budget = node_budget

    # Guard against degenerate values
    branching = max(1, branching)

    # Cap frontier size to enforce pruning
    max_frontier = max(branching * 3, 8)

    while budget > 0 and frontier:
        # Sort by score descending; shuffle equal-scored nodes for diversity
        frontier.sort(key=lambda n: (n.score, rng.random()), reverse=True)

        # Prune: keep only top nodes
        if len(frontier) > max_frontier:
            frontier = frontier[:max_frontier]

        parent = frontier[0]

        # Try to expand the best node
        try:
            cands = _tot_candidates(llm, task, parent.thought, branching)
        except Exception:
            # If expansion fails, remove this node and try next
            frontier.pop(0)
            continue

        for th in cands:
            if budget <= 0:
                break

            try:
                sc = _tot_score(llm, task, th)
            except Exception:
                sc = 0.0  # failed scoring defaults to lowest

            node = ToTNode(thought=th, score=sc, depth=parent.depth + 1)
            frontier.append(node)

            if sc > best.score:
                best = node

            budget -= 1

        # After expanding a parent, move it out of consideration
        # (avoid re-expanding the same node forever)
        if frontier and frontier[0] is parent:
            frontier.pop(0)

    return best
