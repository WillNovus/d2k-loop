# Roadmap

## M0 — Scaffold (done)

- Library schema, SDC metric extraction, deterministic checks, audit log
- Gaussian-process planner with expected improvement on the composition simplex
- Synthetic library with injected faults; end-to-end demo; tests; CI

## M1 — OCx24 baseline (1–2 weeks)

Goal: show that computed descriptors predict experimental outcomes, before
any lab data.

- Load the OCx24 experimental + computational tables
- Join samples to computed adsorption energies by composition
- Baselines: composition-only vs elemental vs adsorption-energy features,
  random forest and GP, grouped cross-validation by chemical system
- Report error and where it fails; compare with the paper's own results
- Data-quality checks on the experimental side (duplicates, XRF vs target
  composition, replicate spread)

## M2 — Adsorption-descriptor agent (2–3 weeks)

- `FairChemCalculator`: slab generation, adsorbate placement, relaxation with
  a pretrained catalysis potential, free-energy corrections
- OER descriptors: dG_OH, dG_O, dG_OOH and the theoretical overpotential
- Checks: relaxation converged, adsorbate still bound at the intended site,
  no surface reconstruction beyond tolerance
- DFT spot checks on a small subset (Quantum ESPRESSO, following DREAMS's
  tooling) with `check_descriptor_agreement`

## M3 — Case study: Ni-Fe-V OER library

- Compute descriptors across the Ni-Fe-V composition space
- Question: do physics-based descriptors reproduce the published
  composition window (Ni-rich, ~10–15% Fe, a few % V)?
- Honest discussion of where they do not (phase changes under OER, oxide
  vs metal surfaces)

## M4 — Agent layer

- LLM planner node that decides which descriptor calculations are worth
  running (cost vs expected information), behind the deterministic checks
- Reporter node that explains flagged records in plain language
- Every LLM decision logged with its inputs in the audit trail

## M5 — Write-up

- Short technical report and figures; reproducible notebook per milestone
