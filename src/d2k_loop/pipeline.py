"""The D2K loop: ingest -> verify -> metrics -> descriptors -> model -> plan.

Each stage is a plain function over a shared state dict, so the same steps
can run as a script (here) or as nodes in an agent graph (agents/graph.py).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from d2k_loop.data.sdc import overpotential_at, tafel_slope
from d2k_loop.descriptors.composition import fraction_features
from d2k_loop.planner import GPPlanner, simplex_grid
from d2k_loop.schema import LibraryPoint
from d2k_loop.verify.audit import FAIL, PASS, WARN, AuditLog
from d2k_loop.verify.checks import Thresholds, check_composition, check_lsv, check_metrics

WARN_EXTRA_NOISE = 0.05   # extra GP noise (normalised units) for WARN points
REGION_MARGIN = 0.03      # how far beyond the library's coverage to propose


def stage_verify_and_extract(state: dict) -> dict:
    points: list[LibraryPoint] = state["points"]
    log: AuditLog = state["log"]
    thr: Thresholds = state.get("thresholds") or Thresholds()
    for p in points:
        if not check_composition(p.composition, log, p.point_id, thr):
            continue
        if p.lsv is None or not check_lsv(p.lsv, log, p.point_id, thr):
            continue
        eta = overpotential_at(p.lsv, thr.j_target)
        tafel = tafel_slope(p.lsv)
        if eta is not None:
            # Kept only to show, in the report, what an unchecked pipeline would conclude.
            p.metrics["eta10_mV_unverified"] = eta
        if check_metrics(eta, tafel, p.lsv, log, p.point_id, thr):
            p.metrics["eta10_mV"] = eta
            if tafel is not None:
                p.metrics["tafel_mV_dec"] = tafel
            p.provenance["eta10_mV"] = "sdc.overpotential_at (linear interpolation)"
    state["verdicts"] = {p.point_id: log.verdict(p.point_id) for p in points}
    return state


def stage_descriptors(state: dict) -> dict:
    elements: list[str] = state["elements"]
    for p in state["points"]:
        if state["verdicts"][p.point_id] == FAIL:
            continue
        p.descriptors.update(fraction_features(p.composition, elements))
        p.provenance["descriptors"] = "fraction_features"
    return state


def stage_model_and_plan(state: dict) -> dict:
    elements: list[str] = state["elements"]
    usable = [p for p in state["points"]
              if state["verdicts"][p.point_id] != FAIL and "eta10_mV" in p.metrics]
    X = np.array([[p.descriptors[f"x_{e}"] for e in elements] for p in usable])
    y = np.array([p.metrics["eta10_mV"] for p in usable])
    warn = np.array([state["verdicts"][p.point_id] == WARN for p in usable])
    planner = GPPlanner().fit(X, y, extra_noise=np.where(warn, WARN_EXTRA_NOISE, 0.0))

    # Candidates: the composition region the library actually covers (plus a
    # small margin). Proposing compositions the deposition setup cannot make
    # is not useful.
    grid = simplex_grid(len(elements), step=state.get("grid_step", 0.01))
    lo, hi = X.min(axis=0) - REGION_MARGIN, X.max(axis=0) + REGION_MARGIN
    grid = grid[np.all((grid >= lo) & (grid <= hi), axis=1)]

    # Two answers: where the model thinks the best catalyst is (exploit), and
    # which new compositions are worth making next.
    state["predicted_optimum"] = planner.predicted_optimum(grid, elements)
    state["suggestions"], state["acquisition"] = planner.suggest(
        grid, elements, n=state.get("n_suggest", 5), exclude=X)
    state["training_points"] = len(usable)
    state["training_warn_points"] = int(warn.sum())
    passed = [p for p in usable if state["verdicts"][p.point_id] == PASS]
    state["best_measured"] = min(passed, key=lambda p: p.metrics["eta10_mV"])
    unchecked = [p for p in state["points"] if "eta10_mV_unverified" in p.metrics]
    state["best_unverified"] = min(unchecked, key=lambda p: p.metrics["eta10_mV_unverified"])
    return state


def run(points: list[LibraryPoint], elements: list[str], out: Path | None = None,
        n_suggest: int = 5, grid_step: float = 0.01) -> dict:
    state = {"points": points, "elements": elements, "log": AuditLog(),
             "n_suggest": n_suggest, "grid_step": grid_step}
    for stage in (stage_verify_and_extract, stage_descriptors, stage_model_and_plan):
        state = stage(state)
    if out is not None:
        write_report(state, Path(out))
    return state


def write_report(state: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    state["log"].write(out)
    elements = state["elements"]
    v = state["verdicts"]
    counts = {s: sum(1 for x in v.values() if x == s) for s in ("PASS", "WARN", "FAIL")}
    best = state["best_measured"]

    with open(out / "suggestions.csv", "w") as f:
        f.write(",".join(elements + ["predicted_eta10_mV", "std_mV", "EI_mV"]) + "\n")
        for s in state["suggestions"]:
            f.write(",".join([f"{s.composition[e]:.4f}" for e in elements]
                             + [f"{s.predicted_mV:.1f}", f"{s.std_mV:.1f}",
                                f"{s.expected_improvement_mV:.2f}"]) + "\n")

    def fmt(fracs: dict[str, float]) -> str:
        total = sum(fracs.values())
        return ", ".join(f"{e} {fracs[e] / total:.3f}" for e in elements)

    naive = state["best_unverified"]
    lines = [
        "# D2K loop report", "",
        f"Library points: {len(v)} — PASS {counts['PASS']}, WARN {counts['WARN']}, "
        f"FAIL {counts['FAIL']}. FAIL points are excluded; WARN points are kept "
        "with extra model noise.",
        f"Training points used: {state['training_points']} "
        f"(of which WARN: {state['training_warn_points']})", "",
        f"**Best verified measurement:** {fmt(best.composition.fractions)} "
        f"→ η10 = {best.metrics['eta10_mV']:.0f} mV ({best.point_id})",
        f"**Predicted optimum (model):** {fmt(state['predicted_optimum'].composition)} "
        f"→ η10 ≈ {state['predicted_optimum'].predicted_mV:.0f} "
        f"± {state['predicted_optimum'].std_mV:.0f} mV",
    ]
    if naive.point_id != best.point_id:
        lines += [
            "",
            f"Without verification, the best catalyst would have been reported as "
            f"{naive.point_id} ({fmt(naive.composition.fractions)}) at "
            f"{naive.metrics['eta10_mV_unverified']:.0f} mV. That record has verdict "
            f"**{v[naive.point_id]}**; see audit.md.",
        ]
    lines += [
        "", "## Next compositions to make", "",
        f"Selection rule: {state['acquisition']}. Candidates are limited to the "
        "composition region the library covers.",
    ]
    if state["acquisition"] != "expected improvement":
        lines.append("Expected improvement was negligible everywhere (the optimum looks "
                     "found), so these points refine the promising region instead.")
    lines += [
        "",
        "| " + " | ".join(elements) + " | predicted η10 (mV) | ± (mV) | EI (mV) |",
        "|" + "---|" * (len(elements) + 3),
    ]
    for s in state["suggestions"]:
        lines.append("| " + " | ".join(f"{s.composition[e]:.3f}" for e in elements)
                     + f" | {s.predicted_mV:.0f} | {s.std_mV:.0f} "
                     f"| {s.expected_improvement_mV:.1f} |")
    lines += ["", "Details of every flagged check: audit.md / audit.jsonl."]
    (out / "report.md").write_text("\n".join(lines) + "\n")
