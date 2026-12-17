"""Adsorption-energy descriptors for OER (milestone M2).

Physics: in the standard four-step OER mechanism (Rossmeisl, Norskov et al.)

    *     + H2O -> *OH  + (H+ + e-)   dG1 = dG_OH
    *OH         -> *O   + (H+ + e-)   dG2 = dG_O   - dG_OH
    *O    + H2O -> *OOH + (H+ + e-)   dG3 = dG_OOH - dG_O
    *OOH        -> *  + O2 + (H+ + e-) dG4 = 4.92 - dG_OOH

and the theoretical (limiting-potential) overpotential is
    eta_theory = max(dG1..dG4)/e - 1.23 V.

`theoretical_oer_overpotential` is exact given the three free energies.
`AdsorptionCalculator` is the interface the descriptor agent fills in with
an ML interatomic potential (e.g. a fairchem model) plus DFT spot checks.
"""

from __future__ import annotations

from typing import Protocol

from d2k_loop.schema import Composition

TOTAL_OER_EV = 4.92  # 4 x 1.23 eV


def oer_step_energies(dg_oh: float, dg_o: float, dg_ooh: float) -> list[float]:
    return [dg_oh, dg_o - dg_oh, dg_ooh - dg_o, TOTAL_OER_EV - dg_ooh]


def theoretical_oer_overpotential(dg_oh: float, dg_o: float, dg_ooh: float) -> float:
    """Limiting-potential overpotential in volts."""
    return max(oer_step_energies(dg_oh, dg_o, dg_ooh)) - 1.23


class AdsorptionCalculator(Protocol):
    """Anything that returns adsorption free energies (eV) for a composition.

    Implementations must also return provenance (model name, structure
    source, relaxation status) so the verification layer can check them.
    """

    def free_energies(self, comp: Composition) -> tuple[dict[str, float], dict[str, str]]:
        ...


class FairChemCalculator:
    """Placeholder for the M2 ML-potential backend.

    Plan:
      1. Build a slab for the composition (special quasi-random or sampled
         surface configurations; oxyhydroxide surfaces for OER-relevant phases).
      2. Place *OH, *O, *OOH on candidate sites (ASE / fairchem utilities).
      3. Relax with a pretrained catalysis potential; record convergence.
      4. Convert adsorption energies to free energies (ZPE/TS corrections).
      5. Spot-check a small subset with DFT (Quantum ESPRESSO, DREAMS-style tools).
    """

    def __init__(self, model_name: str):
        self.model_name = model_name

    def free_energies(self, comp: Composition) -> tuple[dict[str, float], dict[str, str]]:
        raise NotImplementedError(
            "M2: ML-potential adsorption energies are not implemented yet. "
            "See docs/ROADMAP.md."
        )
