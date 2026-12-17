# Roadmap

## M0 — Scaffold (done)

- Library schema, SDC metric extraction, deterministic checks, audit log
- Gaussian-process planner with expected improvement on the composition simplex
- Synthetic library with injected faults; end-to-end demo; tests; CI

## M1 — OCx24 baseline (first model done 2026-12-17)

Goal: show that computed descriptors predict experimental outcomes, before
any lab data.

- [x] Download with pinned commit and checksums (`d2k ocx24-fetch`)
- [x] Load the authors' processed tables (179 targets, 45 chemical systems)
- [x] Baselines: composition vs elemental vs adsorption-energy features;
      linear, ridge, random forest, GP; leave-one-system-out CV
      (`d2k ocx24-baseline`, report in `results/ocx24/report.md`)
- [x] Report error and where it fails; compare with the paper
- [x] Data-quality checks: descriptor-vs-XRF composition gap, target elements
      missing from XRF, Faradaic-efficiency closure; replicate noise floor
- [ ] Our own join from `comp_df_241022.csv` (per-surface energies), so the
      descriptors can be re-aggregated and computed at the XRF composition
- [ ] Inference over the ~19k computed materials, with the M1 caveats attached

Findings (leave-one-system-out unless stated):

- Reproduction: every HER number in the paper's Table 1 (r² under LOCO and
  LOO) and the CO2RR LOO results of Table 2 match to about ±0.02. The paper's
  HER model (linear, mean H and OH energies) gets MAE 0.080 V, R² 0.59.
- Adsorption energies are not shown to beat composition alone. Against
  composition-only ridge or GP, and against elemental-only GP, the MAE
  difference is −0.003 to −0.008 V, and every 95% interval includes zero.
- Labels are not the limit: replicate SD is 0.058 V against a 0.161 V spread,
  so a perfect model could reach R² ≈ 0.87.
- Models compress the range (slope ≈ 0.6) and under-rate the best catalysts
  by ~0.13 V; the paper's model puts 8 of the 18 most active samples in its
  top 10%.
- CO2RR: adsorption energies alone give R² ≤ 0.10 for every product. Adding
  elemental features gives 0.02–0.31, but elemental alone does better for CO
  and liquid Faradaic efficiency (0.17, 0.35), and composition alone matches
  the best H₂-rate model (0.25 vs 0.22).
- Squared Pearson r² (the paper's R²) flatters LOCO: the training mean scores
  r² 0.57 (1.00 under LOO) because its errors are anti-correlated with the
  truth. Compare models by R² = 1 − SSE/SST.
- Plain least squares on composition fractions fails when a held-out system
  contains an element seen only at trace level in training (Hg in Hg-Pd).
  Use ridge on unscaled fractions.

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
