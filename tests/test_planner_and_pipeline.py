import numpy as np
import pytest

from d2k_loop import pipeline, synthetic
from d2k_loop.descriptors.adsorption import theoretical_oer_overpotential
from d2k_loop.planner import simplex_grid


def test_simplex_grid_sums_to_one():
    g = simplex_grid(3, step=0.05)
    assert np.allclose(g.sum(axis=1), 1.0)
    assert len(g) == 231  # C(20 + 2, 2)


def test_ideal_oer_catalyst_has_zero_overpotential():
    # Ideal: every step costs exactly 1.23 eV.
    assert theoretical_oer_overpotential(1.23, 2.46, 3.69) == pytest.approx(0.0)


def test_oer_overpotential_known_case():
    # Steps: 0.8, 1.0, 1.8, 1.32 eV -> limiting 1.8 eV -> 0.57 V
    assert theoretical_oer_overpotential(0.8, 1.8, 3.6) == pytest.approx(0.57)


@pytest.fixture(scope="module")
def demo_state(tmp_path_factory):
    points = synthetic.make_library(n_points=60, seed=3)
    out = tmp_path_factory.mktemp("demo")
    return pipeline.run(points, synthetic.ELEMENTS, out=out, grid_step=0.02), points, out


def test_injected_faults_are_caught(demo_state):
    state, points, _ = demo_state
    verdicts = {p.provenance["injected_fault"]: state["verdicts"][p.point_id]
                for p in points if "injected_fault" in p.provenance}
    for kind in ("no_target", "nan", "bad_sweep", "comp_sum", "noisy"):
        assert verdicts[kind] == "FAIL", kind
    assert verdicts["not_ir"] == "WARN"


def test_failed_points_are_not_training_labels(demo_state):
    state, points, _ = demo_state
    n_fail = sum(v == "FAIL" for v in state["verdicts"].values())
    assert state["training_points"] <= len(points) - n_fail


def test_suggestions_are_valid_compositions(demo_state):
    state, _, out = demo_state
    sugg = state["suggestions"]
    assert len(sugg) == 5
    for s in sugg:
        assert sum(s.composition.values()) == pytest.approx(1.0, abs=1e-3)
    assert (out / "report.md").exists() and (out / "audit.jsonl").exists()


def test_predicted_optimum_near_hidden_optimum(demo_state):
    state, _, _ = demo_state
    opt = np.array([synthetic.OPTIMUM[e] for e in synthetic.ELEMENTS])
    pred = np.array([state["predicted_optimum"].composition[e] for e in synthetic.ELEMENTS])
    assert np.linalg.norm(pred - opt) < 0.08


def test_suggestions_are_new_and_spread_out(demo_state):
    state, points, _ = demo_state
    measured = np.array([p.composition.normalized().vector(synthetic.ELEMENTS) for p in points])
    sugg = np.array([[s.composition[e] for e in synthetic.ELEMENTS] for s in state["suggestions"]])
    for s in sugg:
        assert np.min(np.linalg.norm(measured - s, axis=1)) > 1e-6
    d = [np.linalg.norm(a - b) for i, a in enumerate(sugg) for b in sugg[i + 1:]]
    assert min(d) >= 0.03 - 1e-9


def test_reported_best_is_verified(demo_state):
    state, _, _ = demo_state
    assert state["verdicts"][state["best_measured"].point_id] == "PASS"
