import pytest

from d2k_loop import synthetic
from d2k_loop.verify.audit import AuditLog

langgraph = pytest.importorskip("langgraph")


def test_graph_matches_pipeline():
    from d2k_loop.agents.graph import build_graph

    app = build_graph()
    state = app.invoke({"points": synthetic.make_library(n_points=40, seed=1),
                        "elements": synthetic.ELEMENTS, "log": AuditLog(),
                        "n_suggest": 3, "grid_step": 0.02})
    assert len(state["suggestions"]) == 3
    assert state["verdicts"][state["best_measured"].point_id] == "PASS"
