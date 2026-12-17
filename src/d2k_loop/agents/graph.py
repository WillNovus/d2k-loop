"""The same pipeline wired as a LangGraph state graph (optional extra).

Today every node is deterministic. Later milestones add LLM-backed nodes
(e.g. a planner that chooses which descriptor calculations to run, or a
reporter that explains flagged checks), always behind the deterministic
checks: a language model may propose and explain, never certify a number.

    pip install -e ".[agents]"
"""

from __future__ import annotations

from typing import Any, TypedDict

from d2k_loop import pipeline


class LoopState(TypedDict, total=False):
    points: list
    elements: list[str]
    log: Any
    verdicts: dict
    suggestions: list
    acquisition: str
    predicted_optimum: Any
    training_points: int
    training_warn_points: int
    best_measured: Any
    best_unverified: Any
    n_suggest: int
    grid_step: float


def build_graph():
    try:
        from langgraph.graph import END, StateGraph
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("install the 'agents' extra: pip install -e '.[agents]'") from exc

    g = StateGraph(LoopState)
    g.add_node("verify_and_extract", pipeline.stage_verify_and_extract)
    g.add_node("descriptors", pipeline.stage_descriptors)
    g.add_node("model_and_plan", pipeline.stage_model_and_plan)
    g.set_entry_point("verify_and_extract")
    g.add_edge("verify_and_extract", "descriptors")
    g.add_edge("descriptors", "model_and_plan")
    g.add_edge("model_and_plan", END)
    return g.compile()
