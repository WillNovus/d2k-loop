# M1 follow-up: adsorption features from per-surface energies (analysis plan)

Written 2026-12-18, before any model was fit on the features below. The
primary test and its decision rule are fixed here; everything else is
exploratory and is reported with intervals but no claims.

## Question

Do computed adsorption energies tell us anything about HER activity that
composition does not, once they are aggregated correctly and their spread
across surfaces is kept?

M1 found no detectable benefit, using the authors' three aggregates (mean,
Wulff, Boltzmann). Two things could hide a real benefit:

1. **A bug in the published aggregates.** Rebuilding them from
   `comp_df_241022.csv` shows that when a sample's surfaces have no Wulff
   facet fractions (or no cleavage energies), the published Wulff (or
   Boltzmann) value is the standard deviation of the surface energies, not
   the intended mean. The authors' loop over min/mean/median/max/std leaves
   its `mean_value` variable holding the last statistic. With that fallback
   imitated, every published value is reproduced to 4e-15 eV; with the
   intended fallback (the mean), the Wulff value differs for 39 of 179 HER
   samples and the Boltzmann value for 17.
2. **Averaging.** One number per adsorbate throws away the spread over
   surfaces, and activity may depend on the best sites, not the average.

## Data

- 179 HER targets and 179 CO2RR targets from the processed tables, after
  the M1 record checks.
- Surfaces selected as the authors did: those of the XRD-matched bulk if it
  is in the computed table (42 samples), otherwise every surface of every
  bulk at the computed composition nearest the XRF measurement. Each surface
  gives one energy per adsorbate: the DFT single point of the lowest-energy
  ML-relaxed configuration (`{ads}_min_sp_e`).
- The join is checked per record: recomputed aggregates must reproduce the
  published ones (with the bug imitated), or the record fails.

## Features

- `surf`: for H and OH, over the selected surfaces: mean, 10th percentile,
  median, 90th percentile (8 features). Plus two HER volcano terms, with
  ΔG_H = ΔE_H + 0.24 eV (Nørskov et al., J. Electrochem. Soc. 152, J23,
  2005): the smallest |ΔG_H| over surfaces, and the fraction of surfaces with
  |ΔG_H| ≤ 0.2 eV. 10 features in all.

  Change made after inspecting the feature values, before any model was
  fit: the first draft used min, max and standard deviation instead of the
  percentiles. Single anomalous surfaces dominate those: for Ag₀.₆₇Au₀.₃₃ the
  lowest H energy over 351 surfaces is −2.53 eV and the next is −0.13 eV.
  Five samples have a minimum and twelve a maximum more than five robust
  standard deviations out. The percentiles carry the spread without them.
- `elemental`: the six composition-weighted elemental properties of M1.

## Primary test

HER cathode potential, leave one chemical system out (45 folds), ridge
regression (penalty chosen inside each training fold, features
standardized):

    ΔMAE = MAE(elemental + surf) − MAE(elemental)

with a 95% interval from 2000 resamples of chemical systems (seed 0).

Decision rule: adsorption energies add predictive value if the upper end of
the interval is below zero. Otherwise: no detectable benefit, and the lower
end bounds how large one could be.

## Exploratory (no claims)

1. `surf` alone vs `elemental` alone (ridge): M1's framing.
2. Published vs corrected Wulff and Boltzmann aggregates with the paper's
   linear model: does the paper's ranking (mean > Wulff > Boltzmann) survive
   the fix?
3. `surf@xrf`: `surf` estimated at the XRF composition (inverse-distance
   weighting over the three nearest computed compositions of the system;
   XRD-matched samples unchanged) vs `surf` at the nearest composition. The
   nearest computed composition is already within 1.4 at.% for half the
   samples, so little change is expected.
4. Random forest and Gaussian process versions of the primary comparison.
5. CO2RR (random forest): elemental + surf (all six adsorbates) vs
   elemental; corrected vs published Boltzmann + elemental (the paper's
   Table 2 model).
6. Gaussian-process calibration under leave-one-system-out: do central 50,
   90 and 95% predictive intervals contain that share of held-out samples?
7. Learning curve (ridge, elemental vs elemental + surf): error vs the
   number of chemical systems trained on.

## What the answer changes

A clear benefit supports M2 as planned (compute adsorption descriptors for
new materials). No detectable benefit means M2 should not assume
clean-surface adsorption energies help, and should test what else to compute
before building the pipeline around them.
