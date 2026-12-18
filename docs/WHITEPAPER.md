# D2K Loop: verified descriptors and experiment planning for electrocatalyst discovery

**Technical whitepaper · version 0.1 · 18 December 2026**
Will Gabriel · [github.com/WillNovus/d2k-loop](https://github.com/WillNovus/d2k-loop) · MIT license

> Status: milestones M0 (scaffold) and M1 (OCx24 baseline and follow-up) are complete. Every
> number in this document comes from code in the repository and can be regenerated with the
> commands in [Section 9](#9-reproducibility). Synthetic results are labelled as such.

---

## Abstract

Closed-loop materials discovery couples high-throughput experiments with computation and
machine learning. Two of its assumptions are rarely tested: that every measurement entering the
loop is sound, and that computed descriptors such as adsorption energies predict experimental
activity better than cheap composition features. D2K Loop is an open-source pipeline for
combinatorial electrocatalyst libraries that tests both. It checks every record before the
record can become a training label, turns verified data into activity metrics and descriptors,
and plans the next compositions with a Gaussian process.

On a synthetic Ni-Fe-V library with six injected faults, the checks catch all six, and they
stop a corrupted curve from being reported as the best catalyst. On the Open Catalyst
Experiments 2024 dataset (OCx24; 179 HER and CO2RR targets over 45 chemical systems), we
reproduce the published models. We then find that cheap baselines come within 3–8 mV of them,
and that 39 and 17 of the 179 published Wulff and Boltzmann descriptors hold a standard
deviation instead of an energy, because of a fallback bug in the authors' code. We rebuilt the
descriptors from 693k per-surface energies and ran a primary test fixed before any model was
fit. Adding adsorption energies to elemental features lowers the leave-one-system-out error by
7.4 mV (95% CI 0.3–14.3 mV). The gain over the best model without them is 3 mV and not
significant, but it grows to 14 mV when only 10 chemical systems have been measured, the
regime in which a new library campaign starts.

These results set the evaluation protocol for milestone M2. Every new descriptor, starting
with ML-potential adsorption energies for the oxygen evolution reaction, must beat an elemental
Gaussian-process baseline across a learning curve, not just at full data.

---

## Contents

1. [Introduction](#1-introduction)
2. [State of the art](#2-state-of-the-art)
3. [Gaps and research questions](#3-gaps-and-research-questions)
4. [System design](#4-system-design)
5. [M0: verification on a synthetic library](#5-m0-verification-on-a-synthetic-library)
6. [M1: do computed descriptors predict experiments?](#6-m1-do-computed-descriptors-predict-experiments)
7. [Discussion](#7-discussion)
8. [Next steps](#8-next-steps)
9. [Reproducibility](#9-reproducibility)
10. [References](#10-references)
- [Appendix A: glossary](#appendix-a-glossary)
- [Appendix B: verification checks](#appendix-b-verification-checks)

---

## 1. Introduction

### 1.1 The problem

Electrocatalysts for the hydrogen evolution reaction (HER), the oxygen evolution reaction (OER)
and CO2 reduction (CO2RR) are central to electrolytic hydrogen and electrochemical fuel
production. The search space is large: ternary and quaternary alloys and oxides, each over a
continuum of compositions. Two kinds of tools attack it.

- **High-throughput experiments.** Combinatorial thin-film libraries carry composition gradients
  across a wafer and are screened point by point, for example with a scanning droplet cell
  (Ludwig 2019; Gregoire et al. 2013). One library yields tens to hundreds of measured
  compositions.
- **Computation.** Density functional theory (DFT), and now machine-learned interatomic
  potentials (MLIPs), give adsorption energies of reaction intermediates. Through scaling
  relations and volcano plots, those energies serve as activity descriptors (Nørskov et al.
  2009; Seh et al. 2017).

Closed-loop discovery joins the two. A model trained on measured data, possibly enriched with
computed descriptors, proposes the next compositions, and the loop repeats (Abolhasani &
Kumacheva 2023; Tom et al. 2024).

### 1.2 What can go wrong

Three failure modes motivate this project.

1. **Unverified data become labels.** In a loop, a single corrupted measurement can steer the
   next experiments: a noisy curve, a composition that does not sum to one, a missing iR
   correction. The model will happily chase an artefact. Most pipelines check data by eye, if
   at all, and do not record what they excluded or why.
2. **The value of computed descriptors is assumed, not measured.** Descriptor-based screening
   is well established for idealised surfaces. But whether a clean-surface adsorption energy
   predicts what a lab measures on a real, partly oxidised, restructuring catalyst has rarely
   been tested at scale. When it is tested, the comparison is often against no baseline, or is
   scored with metrics that flatter it.
3. **Data are small.** A library campaign starts with a handful of chemical systems. Methods
   and claims tuned at full data may not hold in the regime that matters for planning.

A fourth concern is newer. Large language model (LLM) agents are starting to plan and run
chemistry and simulation work (Boiko et al. 2023; Bran et al. 2024; Wang et al. 2025). An
agent that can decide whether a number is right inherits every weakness above, and adds its
own.

### 1.3 Approach and contributions

D2K Loop (from *data-to-knowledge* conversion: how much usable insight an experimental cycle
produces from its data) is built on four principles:

- **Only verified data become training labels.** Deterministic checks are run per record and
  logged as PASS, WARN or FAIL. A FAIL never becomes a label.
- **Small-data methods by default**, that is, a Gaussian process (GP) with expected improvement.
- **Physics-based descriptors earn their place.** Each must beat composition and elemental
  baselines on held-out chemical systems.
- **Agents propose; checks certify.** Language models may plan and explain, never certify a
  number.

Contributions so far:

- **An end-to-end loop with a verification layer and audit trail** (M0). On a synthetic
  library, all six injected faults are caught, and the reported optimum is not corrupted.
- **An independent reproduction of the OCx24 descriptor-to-experiment models** (Abed et al.
  2024). Every HER r² in the paper's Table 1 and the CO2RR leave-one-out results of Table 2
  match to about ±0.02.
- **Evidence that composition and elemental baselines nearly match the published
  adsorption-energy model** (within 3–8 mV, every interval including zero). We also identify a
  metric pitfall (squared Pearson r² under grouped cross-validation) that makes a model with no
  information look good.
- **A bug in the published OCx24 descriptor tables**, found by a per-record check that the
  descriptors can be regenerated from the raw per-surface energies. Reported upstream as
  fairchem issue [#2459](https://github.com/facebookresearch/fairchem/issues/2459).
- **A pre-registered test** showing that rebuilt adsorption-energy features add a small but
  real improvement, and a learning curve showing the improvement is largest when data are
  scarcest.
- **A calibration check of GP uncertainties under extrapolation**, which feeds directly into
  the planner.

---

## 2. State of the art

### 2.1 Descriptor-based electrocatalyst design

The Sabatier principle, that a good catalyst binds intermediates neither too strongly nor too
weakly, became quantitative with DFT. Adsorption energies on transition metals follow trends
set by the d-band centre (Hammer & Nørskov 1995). The energies of different intermediates
scale linearly with one another (Abild-Pedersen et al. 2007), so one or two energies can serve
as descriptors of activity (Nørskov et al. 2009; Medford et al. 2015).

- **HER.** Exchange currents across metals form a volcano against the hydrogen adsorption free
  energy, ΔG_H = ΔE_H + 0.24 eV, with the optimum near ΔG_H ≈ 0 (Nørskov et al. 2005). DFT
  screening on this descriptor found a surface alloy that outperformed platinum experimentally
  (Greeley et al. 2006).
- **OER.** In the four-step proton-coupled mechanism, the free energies of \*OH, \*O and
  \*OOH set a theoretical overpotential (Rossmeisl et al. 2007). The near-constant gap between
  \*OOH and \*OH binding puts a floor under it (Man et al. 2011).
- **CO2RR.** CO binding energy is the standard descriptor for activity towards reduced
  products (Peterson & Nørskov 2012).

Theory and experiment broadly agree on these trends (Seh et al. 2017). But the agreement is
usually shown for pure metals or well-defined surfaces, not for the multi-element,
heterogeneous samples a combinatorial library produces.

### 2.2 Machine-learned potentials and open catalysis datasets

The Open Catalyst Project made adsorption energies cheap enough to compute across tens of
thousands of materials.

- **OC20** has about 1.28 million DFT relaxations of adsorbates on intermetallic surfaces
  (Chanussot et al. 2021).
- **OC22** extends the approach to oxides, the relevant class for OER (Tran et al. 2023).
- **AdsorbML** relaxes many adsorbate placements with an MLIP and refines the best ones with
  DFT single points. It finds the lowest-energy configuration in most cases at a large speedup
  over brute-force DFT (Lan et al. 2023).
- **Universal models**, trained across molecules, materials and catalysis, now reach
  specialised accuracy without fine-tuning (OMat24, Barroso-Luque et al. 2024; UMA, Wood et
  al. 2025).

Computing descriptors is no longer the bottleneck. Knowing which descriptors matter for a real
experiment is.

### 2.3 Bridging computation and experiment

Earlier work combined ML-accelerated DFT with experiments. Active learning over intermetallics
proposed HER and CO2RR candidates (Tran & Ulissi 2018). A follow-up led to Cu-Al catalysts with
over 80% Faradaic efficiency to ethylene (Zhong et al. 2020). Both used computation to choose
what to make. Neither tested, across many systems, how well computed descriptors predict
measured activity.

**OCx24** (Abed et al. 2024) is the first large open test of that question:

- 572 samples made by spark ablation and chemical reduction, characterised by XRF and XRD;
- 441 gas-diffusion electrodes tested for HER and CO2RR at up to 300 mA/cm²;
- DFT-verified adsorption energies of six adsorbates (H, OH, C, CO, CHO, COCOH) on about
  19,400 materials.

The authors report that H and OH adsorption energies explain about 59% of the variance in HER
activity under leave-one-chemical-system-out validation, and that CO2RR is much harder. Using a
linear model across all 19,406 computed materials, they recover a Sabatier volcano with
platinum near the apex and propose hundreds of HER candidates. OCx24 is the dataset D2K Loop's
milestone M1 is built on.

### 2.4 Combinatorial libraries

Thin-film materials libraries combine compositional gradients with high-throughput
characterisation and computation (Ludwig 2019; Gregoire, Zhou & Haber 2023). Scanning droplet
cells measure electrochemistry at hundreds of points per wafer (Gregoire et al. 2013). For
OER, Ni-Fe-V libraries made by physical vapour deposition locate an optimal window at 80–90% Ni,
10–15% Fe and 1–3% V, with a best film at about 320 mV overpotential at 10 mA/cm² (Vijayakumar
et al. 2023).
That is the case study for milestone M3. The active phase of Ni-Fe catalysts under OER is an
oxyhydroxide, in which Fe, including incidental Fe impurities, is essential (Trotochaud et al.
2014; Friebel et al. 2015). Descriptors computed for as-made metal surfaces are therefore
approximations by construction.

### 2.5 Closed loops and self-driving laboratories

Self-driving laboratories now optimise thin films (MacLeod et al. 2020) and photocatalyst
formulations (Burger et al. 2020), and synthesise inorganic powders autonomously (Szymanski et
al. 2023). Reviews cover the field (Abolhasani & Kumacheva 2023; Tom et al. 2024).

The planning layer is usually Bayesian optimisation: a GP surrogate (Rasmussen & Williams 2006)
with an acquisition function such as expected improvement (Jones et al. 1998) or a confidence
bound (Srinivas et al. 2010). This combination suits small data and expensive experiments
(Lookman et al. 2019). Its weak point is that acquisition trusts the surrogate's uncertainty.
If the uncertainties are miscalibrated, the loop over-exploits or wanders.

### 2.6 Language-model agents in chemistry and materials

LLM agents can plan and execute chemical experiments (Coscientist; Boiko et al. 2023) and use
chemistry tools (ChemCrow; Bran et al. 2024). DREAMS coordinates DFT workflows with a
hierarchy of agents built on LangGraph, reaching expert-level accuracy on lattice-constant
benchmarks (Wang et al. 2025). These systems show what agents can do. They also make
verification more urgent: an agent that generates, runs and interprets calculations can
propagate an error at machine speed. D2K Loop borrows DREAMS's pattern of a deterministic guard
around agent actions and applies it to experimental library data.

### 2.7 Evaluation practice

Several methodological points shape this work:

- **Grouped validation.** Random cross-validation overstates performance for discovery,
  because near-duplicate materials leak between folds. Leave-one-cluster-out validation holds
  out whole groups of related materials (Meredig et al. 2018). Here, the groups are chemical
  systems.
- **R² is not r².** On held-out data, the coefficient of determination (1 − SSE/SST) and the
  squared Pearson correlation can differ sharply (Alexander, Tropsha & Winkler 2015). As
  Section 6.7 shows, r² can reward a model that carries no information.
- **Clustered uncertainty.** When samples are grouped, intervals must resample the groups, not
  the samples (Field & Welsh 2007; Efron & Tibshirani 1993).
- **Calibration.** A model's 90% predictive interval should contain about 90% of held-out
  outcomes (Kuleshov et al. 2018). For materials property predictions, calibration and sharpness
  should be reported together (K. Tran et al. 2020).
- **Pre-registration.** Fixing the primary test and decision rule before seeing results
  separates confirmatory from exploratory claims (Nosek et al. 2018).
- **Data stewardship.** Findable, accessible, interoperable and reusable data (Wilkinson et al.
  2016) and platforms such as NOMAD (Scheidgen et al. 2023) set the target for provenance.

### 2.8 Where D2K Loop sits

| Concern | Common practice | D2K Loop |
|---|---|---|
| Data quality | Visual inspection; exclusions rarely logged | Deterministic per-record checks; PASS/WARN/FAIL audit log; FAIL never becomes a label |
| Descriptor value | Compared with no baseline, often at full data | Must beat composition and elemental baselines, on held-out chemical systems, across a learning curve |
| Metrics | Squared Pearson r²; sample-level intervals | R² = 1 − SSE/SST; intervals over resampled chemical systems; paired differences |
| Published descriptors | Used as distributed | Rebuilt from raw per-surface energies; must reproduce the published values per record |
| Planner uncertainty | Taken at face value | Coverage measured under extrapolation before use |
| Agents | Agents decide and act | Agents propose and explain; deterministic checks certify (planned, M4) |
| Provenance | Download links | Pinned commit, per-file checksums, manifest |

---

## 3. Gaps and research questions

| # | Gap | Research question | Status |
|---|---|---|---|
| Q1 | Unverified data enter learning loops | Can deterministic per-record checks keep corrupted measurements out of the training set and the reported optimum? | Yes on a synthetic library (M0). Real library: M3 |
| Q2 | The value of computed descriptors over cheap baselines is assumed | On unseen chemical systems, do clean-surface adsorption energies predict experimental activity better than composition or elemental features? | Answered for HER and CO2RR on OCx24 (M1): a small, real gain for HER, none shown for CO2RR |
| Q3 | Claims are made at full data, while loops start small | How does the value of descriptors depend on how many chemical systems have been measured? | Answered (M1): largest with the fewest systems |
| Q4 | Planners trust model uncertainty | Are GP uncertainties calibrated when predicting a new chemical system? | Answered (M1): slightly overconfident |
| Q5 | Published descriptor pipelines are hard to audit | Can published descriptor tables be regenerated from the raw computed data, record by record? | Yes (M1); this found a bug |
| Q6 | Descriptors may miss what matters under operating conditions | Which descriptors beyond H and OH binding close the gap to the measurement noise ceiling? | Open (M2) |
| Q7 | Agents may certify their own numbers | Can an LLM agent choose which calculations to run, without ever deciding whether a number is right? | Open (M4) |

---

## 4. System design

### 4.1 Architecture

```mermaid
flowchart LR
    A["Library data<br/>composition + LSV curves"] --> B{"Verify<br/>per-record checks"}
    B -- "PASS / WARN" --> C["Metrics<br/>η at 10 mA/cm², Tafel slope"]
    B -- "FAIL" --> L[("Audit log<br/>audit.md, audit.jsonl")]
    C --> D["Descriptors<br/>composition, elemental,<br/>adsorption energies"]
    D --> E["Model<br/>Gaussian process"]
    E --> F["Plan<br/>expected improvement /<br/>lower confidence bound"]
    F -- "next compositions" --> A
    C -.-> L
    D -.-> L
```

Each stage is a plain function over a shared state (`pipeline.py`). The same stages are wired
as a LangGraph state graph (`agents/graph.py`), so LLM-backed nodes can later be added without
changing the deterministic core.

### 4.2 Data model

`schema.py` defines a library point: a measurement area with a composition (atomic fractions by
element), a linear-sweep voltammogram (potential, current density, electrode area,
uncompensated resistance, whether iR correction was applied), derived metrics, descriptors and
provenance. Field names are kept plain so records can later be mapped onto a NOMAD Oasis
schema.

### 4.3 Verification and audit

Every check writes a record of the form (subject, stage, check, status, value, detail) to an
audit log, as Markdown for people and JSON lines for machines. The statuses mean:

- **PASS**: the record is used.
- **WARN**: the record is used, with extra model noise or a flag in the report.
- **FAIL**: the record is excluded; it never becomes a training label.

The checks cover the following, and [Appendix B](#appendix-b-verification-checks) lists them
all.

- **Library data:** composition bookkeeping, curve structure, whether the target current is
  reached, iR correction, signal noise, and plausible overpotential and Tafel slope.
- **OCx24:** finite targets and descriptors, the distance between the descriptor composition
  and the XRF composition, elements lost from the XRF measurement, Faradaic-efficiency closure,
  and whether rebuilt descriptors reproduce the published ones.
- **ML-potential versus DFT agreement** of descriptors, used in M2.

### 4.4 Activity metrics

`data/sdc.py` turns a raw curve into the metrics combinatorial OER studies report:

- **iR correction:** E_corr = E − j·A·R_u.
- **Overpotential at a target current density** (default 10 mA/cm²), η10, at the first point
  where the current reaches the target.
- **Tafel slope** from a linear fit of E against log10 j in a kinetic window.

### 4.5 Descriptors

- **Composition:** element fractions. This is the baseline every descriptor must beat.
- **Elemental:** composition-weighted means of six elemental properties (electronegativity,
  row, group, atomic mass, atomic radius, Mendeleev number), via pymatgen (Ong et al. 2013).
  These match the Matminer features used by OCx24 (Ward et al. 2018).
- **OER theory:** the four step free energies
  ΔG1 = ΔG_OH, ΔG2 = ΔG_O − ΔG_OH, ΔG3 = ΔG_OOH − ΔG_O, ΔG4 = 4.92 eV − ΔG_OOH. The theoretical
  overpotential is η_theory = max(ΔG1…ΔG4)/e − 1.23 V. An `AdsorptionCalculator` interface is
  in place for the M2 ML-potential backend.
- **HER surface features** (M1): statistics over the per-surface adsorption energies, described
  in Section 6.10.

### 4.6 Planner

`planner.py` fits a GP to overpotential as a function of composition. The kernel is a constant
times a Matérn 5/2 kernel plus a white-noise term, with a normalised target. The planner:

- scores a grid on the composition simplex, restricted to the region the library covers;
- picks candidates by expected improvement with a 2 mV margin;
- switches to a lower confidence bound (μ − 2σ) when the best expected improvement anywhere
  falls below 0.5 mV. At that point, expected improvement degenerates into chasing the most
  uncertain corner, and refining the promising region is more useful;
- spreads each batch with a minimum composition distance (0.03), so one batch does not pile
  onto one spot;
- reports the predicted optimum separately from the batch.

### 4.7 Agent layer

Today every node in the agent graph is deterministic. M4 adds LLM-backed nodes: a planner that
decides which descriptor calculations are worth their cost, and a reporter that explains
flagged records. Both sit behind the checks, and every LLM decision is logged with its inputs.

### 4.8 Engineering and provenance

- **CLI** (`d2k`): `demo`, `ocx24-fetch`, `ocx24-baseline`, `ocx24-surfaces`; the last two take
  `--report-only` to rebuild reports from saved predictions.
- **Data provenance.** OCx24 files are fetched from one pinned fairchem commit and checked
  against their git blob hashes. The 733 MB computational table is checked against the MD5 its
  authors publish. A manifest records what was fetched. One file is a Python pickle: it is
  downloaded for completeness but never loaded, because unpickling runs code.
- **Reproducible installs.** `uv.lock` pins every dependency.
- **Tests.** 36 tests (pytest), including an end-to-end run of the M1 follow-up study on
  synthetic data.
- **CI.** GitHub Actions runs lint (ruff) and the tests on Python 3.10 and 3.12.
- **Size.** About 2,500 lines of library code and 500 lines of tests.

---

## 5. M0: verification on a synthetic library

**The data in this section are synthetic.** They exercise the pipeline and say nothing about
Ni-Fe-V chemistry.

`synthetic.py` generates an 80-point Ni-Fe-V library over a smooth, made-up overpotential
landscape. Its hidden optimum is at Ni 0.85, Fe 0.13, V 0.02 (320 mV). Each curve follows Tafel
kinetics with a mass-transport limit and measurement noise. Six points are deliberately
corrupted.

| Injected fault | Verdict |
|---|---|
| Composition does not sum to 1 | FAIL |
| Excess noise | FAIL |
| Non-monotonic potential sweep | FAIL |
| NaN in the curve | FAIL |
| Target current never reached | FAIL |
| Not iR-corrected | WARN (kept, with extra model noise) |

Results from `d2k demo`:

- **Every fault is caught.** 74 points pass, 1 is kept with a warning and 5 are excluded.
- **Without verification, the wrong catalyst is reported as best.** The noisy point P046 is
  reported at 306 mV, while its true value is 323 mV.
- **With verification, the best verified measurement is P055** (Ni 0.844, Fe 0.141, V 0.015;
  321 mV). The model's predicted optimum, Ni 0.85, Fe 0.13, V 0.02 at 321 ± 1 mV, lands on the
  hidden optimum.
- **The planner switches acquisition.** Expected improvement is negligible everywhere, so it
  switches to the lower confidence bound and proposes refinements near the optimum instead of
  far-off corners.

M0 shows the mechanism, not a result about real data. M3 will test it on a published library.

---

## 6. M1: do computed descriptors predict experiments?

### 6.1 Data and targets

OCx24 (Abed et al. 2024; CC-BY-4.0) was fetched with `d2k ocx24-fetch`. We use the authors'
processed tables: 179 targets per reaction, with replicates and near-identical samples
averaged, from 45 chemical systems (100 spark-ablation and 79 chemical-reduction samples).

- **HER target:** cathode potential at 50 mA/cm², in V vs SHE. The authors derive it from the
  measured full-cell voltage with a fixed linear calibration. Less negative means more active.
- **CO2RR targets:** H2 production rate and the Faradaic efficiencies to H2, CO and liquid
  products, interpolated to 3.3 V full-cell voltage.
- **Computed data:** 692,764 surfaces across 19,406 bulk structures (12,463 compositions). Each
  surface carries, per adsorbate, the DFT single-point energy of the lowest-energy ML-relaxed
  configuration, as in AdsorbML.

Every record passed through the OCx24 checks (Appendix B). No HER or CO2RR record failed. 5 HER
and 7 CO2RR records carry warnings, mostly where the computed composition nearest the XRF
measurement is far from it.

### 6.2 Feature sets and models

| Feature set | Content |
|---|---|
| composition | XRF element fractions |
| elemental | six composition-weighted elemental properties (Section 4.5) |
| ads_mean, ads_wulff, ads_boltz | published adsorption energies aggregated over surfaces by mean, Wulff facet area or Boltzmann weight; H and OH for HER, all six adsorbates for CO2RR |
| surf (Section 6.10) | rebuilt from per-surface energies: H and OH mean, 10th, 50th and 90th percentiles, plus two HER volcano terms |

The models are linear least squares, ridge regression (Hoerl & Kennard 1970), random forests
(Breiman 2001) and GPs (scikit-learn; Pedregosa et al. 2011). Features are standardised, except
raw composition fractions, and penalties are chosen inside each training fold.

### 6.3 Validation and statistics

- **Leave-one-chemical-system-out (LOCO)**: 45 folds; all samples of a chemical system are held
  out together. This is the primary scheme. Leave-one-sample-out (LOO) is reported for
  comparison with the paper.
- **Metrics:** MAE, and R² = 1 − SSE/SST. The squared Pearson r², which the paper reports as R²,
  is shown alongside but not used to rank models.
- **Intervals:** 95%, from 2000 bootstrap resamples of chemical systems.
- **Model comparisons** are paired: the difference in MAE on the same samples, with a
  system-level bootstrap interval.

### 6.4 Reproduction

The paper's HER model (linear, mean H and OH adsorption energies) reproduces exactly: LOCO MAE
0.080 V and R² 0.59; LOO r² 0.61 against the paper's 0.61. Every HER r² in the paper's Table 1,
and the CO2RR LOO results of its Table 2, match to about ±0.02.

| Reaction / target | Our LOO r² | Paper |
|---|---|---|
| HER, ads_mean linear | 0.61 | 0.61 |
| HER, ads_wulff linear | 0.44 | 0.44 |
| HER, ads_boltz linear | 0.26 | 0.26 |
| CO2RR H2 rate, ads_boltz + elemental RF | 0.47 | 0.46 |
| CO2RR FE(H2) | 0.48 | 0.48 |
| CO2RR FE(CO) | 0.55 | 0.55 |
| CO2RR FE(liquid) | 0.43 | 0.41 |

### 6.5 Cheap baselines come close

Under LOCO, cheap baselines without adsorption energies come within a few millivolts of the
paper's model (MAE 0.080 V):

| Features | Model | LOCO MAE, V (95% CI) | R² |
|---|---|---|---|
| training mean | – | 0.139 (0.116–0.163) | −0.06 |
| composition | ridge | 0.089 (0.069–0.112) | 0.50 |
| composition | GP | 0.087 (0.070–0.108) | 0.52 |
| elemental | ridge | 0.088 (0.072–0.106) | 0.52 |
| elemental | GP | 0.083 (0.071–0.097) | 0.58 |
| **ads_mean (paper)** | **linear** | **0.080 (0.065–0.101)** | **0.59** |

Paired differences between the paper's model and each baseline are −0.003 to −0.008 V, and
every 95% interval includes zero. The paper's model clearly beats the training mean (−0.059 V,
CI −0.082 to −0.034). It is not shown to beat composition alone.

### 6.6 The noise ceiling

Replicate HER measurements of the same sample differ with SD 0.058 V (322 measurements of 114
samples), against a spread of 0.161 V across targets. If every label were a single measurement
(they average one to three), a perfect model would reach R² ≈ 0.87 and MAE ≈ 0.046 V. Models
are at 0.59. **Label noise is not what limits them: most of the explainable variance is
unexplained.**

### 6.7 A metric pitfall

The training mean, which carries no information, scores squared Pearson r² = 0.57 under LOCO,
and 1.00 under LOO. Holding out a system with low potentials raises the mean of the rest, so its
predictions run exactly opposite to the truth, and the squared correlation rewards that. R²
(1 − SSE/SST) gives the training mean −0.06. Under grouped validation, models should be
compared by R², as Alexander et al. (2015) recommend in general.

A second pitfall: plain least squares on composition fractions fails when a held-out system
contains an element seen only at trace level in training. With Hg-Pd held out, Hg appears in
training at no more than 1.6 at.%, its coefficient is unconstrained, and the held-out samples
are predicted at −5.0 V. Ridge regression is the fair linear composition baseline.

### 6.8 Where models fail

![Out-of-fold HER predictions against measurements](figures/fig_parity.png)

*Figure 1. Leave-one-system-out predictions of the primary model (elemental + surface features,
ridge) against measured HER cathode potential. The dashed line is perfect prediction.*

Every model compresses the range. The slope of predicted on measured is 0.53–0.60 for the
models checked, and 0.56 for the model in Figure 1. For the paper's model, predictions span −1.64 to
−1.12 V against measured −1.69 to −0.95 V, and the most active 10% of samples are under-rated
by 0.136 V on average. Of those 18 samples, the paper's model places 8 in its own top 10%, and
the elemental GP places 9. The paper's model predicts four systems worst, each with MAE above
0.2 V: Rh, Ag-Au-Cd, Ag-Au and Cu-Rh.

### 6.9 CO2RR

With random forests under LOCO:

- **Adsorption energies alone** reach R² ≤ 0.10 for every product.
- **Adding elemental features** gives 0.02–0.31.
- **Elemental features alone** do better for CO and liquid Faradaic efficiency (0.17 and 0.35).
- **Composition alone** matches the best H2-rate model (0.25 against 0.22).

Clean-surface adsorption energies show no demonstrated value for CO2RR selectivity on this
dataset.

### 6.10 Rebuilding the descriptors, and a bug in the published tables

The published tables give three aggregates per adsorbate, so we rebuilt them from the 692,764
per-surface energies. The rebuilt join follows the authors' selection.

- **Surfaces:** the surfaces of the XRD-matched bulk structure where one exists (42 samples).
  Otherwise, every surface of every bulk at the computed composition nearest the XRF
  measurement.
- **Wulff weights:** facet fractions normalised per bulk.
- **Boltzmann weights:** exp(−(E − E_min)/kT) · exp(−(E_cleave − E_cleave,min)/kT), at 300 K.

A per-record check requires the rebuilt aggregates to reproduce the published ones; a record
that does not reproduce is excluded.

**The rebuild reproduces every published value only after the authors' fallback bug is
imitated.**

- **The bug.** When a sample's surfaces have no Wulff facet fractions, or no cleavage
  energies, the Wulff or Boltzmann aggregate is meant to fall back to the mean energy. The paper
  and the code comments both say so. In the authors' `compute_comp_stats`, however, the variable
  holding the fallback is reassigned on each pass of a loop over min, mean, median, max and std.
  It ends up holding the **standard deviation**.
- **The match.** With that fallback imitated, every published value is reproduced to 4 × 10⁻¹⁵
  eV. With the intended mean fallback, the Wulff value differs for 39 of 179 samples and the
  Boltzmann value for 17, for all six adsorbates. The absolute errors reach 2.07 eV (CO); for H
  the median error over affected samples is 0.20 eV.
- **The cause is confirmed.** On fairchem's main branch, a minimal example returns the standard
  deviation where the mean belongs.
- **Reported upstream** as [fairchem #2459](https://github.com/facebookresearch/fairchem/issues/2459).

![Published vs corrected aggregates](figures/fig_aggregates.png)

*Figure 2. HER leave-one-system-out R² of the paper's linear model, with published (orange) and
corrected (blue) Wulff and Boltzmann aggregates. The dashed line is the mean aggregate, which
the bug does not affect.*

| Aggregate (linear, HER) | Published LOCO R² | Corrected LOCO R² | Published LOO r² | Corrected LOO r² |
|---|---|---|---|---|
| Wulff | 0.41 | 0.58 | 0.44 | 0.60 |
| Boltzmann | 0.19 | 0.27 | 0.26 | 0.33 |
| Wulff + elemental | 0.53 | 0.58 | 0.59 | 0.62 |
| Boltzmann + elemental | 0.53 | 0.55 | 0.59 | 0.60 |
| Mean (unaffected) | 0.59 | 0.59 | 0.61 | 0.61 |

With correct values, the Wulff aggregate is as good as the mean. **The paper's ranking of mean
over Wulff was mostly the bug.** The CO2RR Table 2 results barely move (LOO r² change of 0.01
or less).

**Surface features.** Rebuilding also allows features the published tables cannot give. The
first draft of the plan used the minimum, maximum and standard deviation over surfaces.
Inspection before any model was fit showed that single anomalous surfaces dominate those. For
Ag₀.₆₇Au₀.₃₃, the lowest H energy over 351 surfaces is −2.53 eV and the next lowest is
−0.13 eV; five samples have a minimum, and twelve a maximum, more than five robust standard
deviations out. The final `surf` set is:

- H and OH energies: mean, 10th percentile, median and 90th percentile (8 features);
- the smallest |ΔG_H| over surfaces, with ΔG_H = ΔE_H + 0.24 eV;
- the fraction of surfaces with |ΔG_H| ≤ 0.2 eV.

### 6.11 The pre-registered primary test

The analysis plan ([docs/M1_surface_features_plan.md](M1_surface_features_plan.md)) was written
before any model was fit on these features. It fixes one primary test:

> ΔMAE = MAE(elemental + surf) − MAE(elemental), HER, ridge, LOCO, with a 95% interval from 2000
> system resamples (seed 0). Adsorption energies add predictive value if the upper end of the
> interval is below zero.

**Result:**

| Model | LOCO MAE, V (95% CI) | R² |
|---|---|---|
| elemental + surf, ridge | 0.081 (0.065–0.100) | 0.59 |
| elemental, ridge | 0.088 (0.072–0.106) | 0.52 |
| **ΔMAE** | **−0.0074 (−0.0143 to −0.0003)** | |

**The test passes, narrowly.** Robustness checks, added after the plan (the rule is unchanged):

- **Other seeds:** under 20 other bootstrap seeds, the upper bound stays between −0.0007 and
  −0.0001 V, below zero every time.
- **Permutation test:** a sign-flip test over systems gives p = 0.025 one-sided (the planned
  direction) and 0.052 two-sided.
- **Breadth:** 30 of 45 systems are predicted better. Without the system helped most (Ag-Ga),
  ΔMAE is −0.0061 V.

![Paired MAE differences](figures/fig_paired_deltas.png)

*Figure 3. Paired differences in leave-one-system-out MAE with 95% system-bootstrap intervals.
Blue: the pre-registered primary test. Grey: exploratory comparisons.*

The exploratory comparisons put the primary result in context:

- **Against the strongest model without adsorption energies** (elemental GP), the gain is
  3 mV (CI −16 to +10 mV): not distinguishable from zero.
- **Within random forests and within GPs**, adding surface features changes MAE by −3 and −1 mV,
  and both intervals include zero.
- **Estimating the features at the measured XRF composition**, by inverse-distance weighting
  over the three nearest computed compositions, changes MAE by −1 mV (CI −3 to +1 mV). The
  nearest computed composition is already within 1.4 at.% for half the samples.
- **Screening does not improve**: 8 of the 18 most active samples land in the model's top 10%,
  against 9 without surface features.

**With all 44 training systems, adsorption energies are worth a few millivolts at most.**

### 6.12 The small-data regime

The learning curve predicts each held-out system from random subsets of the other systems: 10,
20 or 30 systems, 20 subsets each. Every feature set and model sees the same subsets.

![Learning curve](figures/fig_learning_curve.png)

*Figure 4. HER leave-one-system-out MAE against the number of chemical systems in training.
Lines: mean over 20 random subsets; bands: range over subsets. The dashed line is the noise
floor of a perfect model.*

| Training systems | Ridge, elemental | Ridge, elemental + surf | Better in | GP, elemental | GP, elemental + surf | Better in |
|---|---|---|---|---|---|---|
| 10 | 0.130 | 0.099 | 20 of 20 | 0.113 | 0.105 | 18 of 20 |
| 20 | 0.095 | 0.085 | 19 of 20 | 0.092 | 0.088 | 15 of 20 |
| 30 | 0.090 | 0.082 | 20 of 20 | 0.088 | 0.086 | 13 of 20 |
| 44 | 0.088 | 0.081 | – | 0.083 | 0.083 | – |

Comparing the best model with adsorption energies (ridge) against the best without (GP), on
the same subsets:

- 10 systems: **−14 mV** (0.099 vs 0.113 V), better in 18 of 20 subsets;
- 20 systems: −7 mV, better in 19 of 20;
- 30 systems: −5 mV, better in 19 of 20;
- 44 systems: −3 mV.

Each "best" model is chosen by mean MAE at each size, which is slightly optimistic for both
sides. **Adsorption energies matter most when few systems have been measured.** They act as a
prior that data later replace. This is the regime a new library campaign starts in.

### 6.13 Are the GP's uncertainties honest?

| Features | 50% interval | 90% interval | 95% interval | RMSE, V | RMS predicted SD, V |
|---|---|---|---|---|---|
| elemental | 44% | 87% | 90% | 0.104 | 0.094 |
| elemental + surf | 47% | 85% | 89% | 0.108 | 0.095 |

Coverage of central predictive intervals for held-out chemical systems is close to nominal
but consistently below it. The predicted SD is about 10% smaller than the realised error. The
planner should inflate GP uncertainties by about 10% before using them for expected
improvement, or recalibrate them (Kuleshov et al. 2018).

### 6.14 Summary of answers

| Question | Answer from M1 |
|---|---|
| Q2: do adsorption energies beat cheap baselines? | HER: yes, by 7.4 mV over elemental ridge (pre-registered, narrow); 3 mV over the best baseline, not significant. CO2RR: no demonstrated value |
| Q3: does it depend on data size? | Yes. The gain is 14 mV at 10 systems and 3 mV at 44 |
| Q4: are GP uncertainties calibrated? | Nearly; 90% intervals cover 85–87%. Inflate by about 10% |
| Q5: can published descriptors be regenerated? | Yes, to 4 × 10⁻¹⁵ eV, after identifying a fallback bug that affects 39 and 17 of 179 samples |

---

## 7. Discussion

### 7.1 What the numbers mean

Clean-surface adsorption energies carry real information about HER activity on these alloys.
The pre-registered test says so, and so does every learning-curve subset. But the information
is mostly also available from elemental properties, which encode much of the same chemistry
(electronegativity and position in the periodic table correlate with d-band filling and binding
strength). Once 40 or more chemical systems have been measured, a flexible model on elemental
features recovers nearly everything the adsorption energies add.

The gain matters when data are scarce. With 10 measured systems, the adsorption-energy model's
error is 14 mV lower than the best elemental model's, and lower in 18 of 20 random subsets. In
Bayesian terms, computed descriptors are a prior. They are most valuable before the lab has
said much, and least valuable once it has.

### 7.2 Why most of the variance is unexplained

Models reach R² 0.59 against a noise ceiling of about 0.87. Several mechanisms plausibly account
for the gap. Each points to a descriptor that clean-surface adsorption energies do not
capture.

- **Restructuring under operating conditions.** Catalyst surfaces change composition and
  structure in reactive environments (Tao & Salmeron 2011). Ni-Fe OER catalysts become
  oxyhydroxides (Trotochaud et al. 2014; Friebel et al. 2015).
- **Surface segregation.** In alloys, the surface composition differs from the bulk (Ruban,
  Skriver & Nørskov 1999). The computed surfaces are cut from the bulk composition.
- **Electrochemical stability.** Under bias in aqueous electrolyte, some elements dissolve or
  oxidise; Pourbaix analysis can flag them (Persson et al. 2012).
- **Structure assignment.** Only 42 of 179 samples have an XRD-matched bulk structure in the
  computed table. The rest use every computed bulk at the nearest composition, which may
  include phases absent from the sample.
- **Cell-level targets.** The HER target is derived from full-cell voltage by a fixed
  calibration, so cell effects (transport, ohmic losses, gas-diffusion-electrode quality) enter
  the label.
- **Synthesis route.** Spark-ablation and chemical-reduction samples differ in morphology. The
  paper's model errs slightly more on spark-ablation samples (MAE 0.085 vs 0.074 V).

### 7.3 Implications for closed-loop discovery

- **Verification pays.** The fallback bug was found by a mechanical check, *can the
  descriptors be regenerated from raw data, record by record?*, not by inspecting results. The
  same principle that keeps a noisy curve out of the synthetic library caught a systematic
  error in a widely used public dataset.
- **Baselines must be strong and stated.** A model compared with the training mean looks
  excellent (−59 mV). Compared with an elemental GP, its advantage is within noise.
- **Evaluate across a learning curve.** A descriptor that adds nothing at full data can still
  steer early experiments well. A single full-data number would have missed that.
- **Do not over-extrapolate.** OCx24 applies its linear model to 19,406 computed materials. Our
  results counsel caution. The improvement over elemental features is a few millivolts, below
  what would change a ranking, and every model under-rates the most active samples. We have
  therefore deferred our own inference over the computed set.

### 7.4 Limitations and threats to validity

- **One dataset.** All M1 results come from OCx24: 45 chemical systems, many represented by a
  single sample, and alloys rather than oxides. They may not transfer to OER on oxides, the M2
  and M3 target.
- **A narrow primary result.** The pre-registered interval excludes zero by 0.3 mV, and the
  two-sided permutation p is 0.052. It is a real but fragile effect. The robustness checks were
  added after the plan.
- **Exploratory multiplicity.** The exploratory comparisons are not corrected for multiple
  testing and carry no claims.
- **Optimistic model selection.** "Best model" comparisons in the learning curve choose the
  best of two models per side, which slightly flatters both.
- **Our own reimplementation.** The paper's models are reimplemented, not run from the
  authors' training code. The close numeric reproduction (±0.02) limits but does not exclude
  differences.
- **Coverage of the bug analysis.** The bug was traced in the `*_all` processed files; the
  XRD-matched `*_matched` files were not checked separately.
- **Synthetic M0.** Verification has so far been shown only on synthetic faults. Real libraries
  will contain failure modes the checks do not yet cover.

---

## 8. Next steps

### 8.1 Immediate

- **Track [fairchem #2459](https://github.com/facebookresearch/fairchem/issues/2459).** If the
  processed tables are regenerated upstream, the published values will stop matching the
  imitated fallback. The join check will then fail on a fresh download, by design, and the
  imitation can be retired.
- **Calibrate the planner.** Apply the measured ~10% inflation to GP standard deviations, or
  fit a recalibration map under LOCO, before using expected improvement on real data.
- **Make the learning curve standard.** Every descriptor evaluation reports a learning curve
  against the elemental-GP baseline, not just a full-data score.

### 8.2 M2: adsorption-descriptor agent

- **`FairChemCalculator`.** Slab generation, adsorbate placement, relaxation with a pretrained
  catalysis potential (for example a UMA model; Wood et al. 2025), AdsorbML-style DFT
  single-point refinement where affordable, and free-energy corrections.
- **OER descriptors:** ΔG_OH, ΔG_O, ΔG_OOH and η_theory (Section 4.5), on oxide and
  oxyhydroxide surfaces as well as metals.
- **Checks:** relaxation converged; adsorbate still bound at the intended site; no surface
  reconstruction beyond a tolerance; ML-vs-DFT agreement on a spot-check subset (Quantum
  ESPRESSO, following DREAMS's tooling) through `check_descriptor_agreement`.
- **Descriptors beyond binding energies** (Q6): surface segregation energy, Pourbaix stability
  or oxidation state under bias, and phase stability. Each is tested by whether it closes part
  of the gap between R² 0.59 and the 0.87 ceiling.
- **Evaluation.** A pre-registered plan per descriptor, with the elemental-GP baseline, LOCO
  and a learning curve.

### 8.3 M3: Ni-Fe-V OER case study

- Compute descriptors across the Ni-Fe-V composition space.
- **Question:** do physics-based descriptors reproduce the published optimal window (80–90% Ni,
  10–15% Fe, 1–3% V; Vijayakumar et al. 2023)?
- Run the verification layer on real scanning-droplet-cell data where the authors permit, and
  record which failure modes occur in practice.
- Discuss honestly where descriptors fail (oxyhydroxide formation, Fe incorporation, phase
  changes under OER).

### 8.4 M4: agent layer

- An LLM planner node that chooses which descriptor calculations are worth their cost,
  weighing expected information gain against compute.
- A reporter node that explains flagged records in plain language.
- Every LLM decision logged with its inputs in the audit trail. No LLM output can change a
  verdict.

### 8.5 M5: write-up

A short technical report with figures and a reproducible notebook per milestone.

### 8.6 Open questions

1. Is the small-data benefit of adsorption energies specific to HER on alloys, or does it hold
   for OER on oxides?
2. Can descriptors computed under operating conditions (oxidised, segregated, solvated
   surfaces) move R² towards the noise ceiling, or is the remaining variance in synthesis and
   cell effects?
3. How should a planner weigh a cheap but approximate descriptor against an expensive
   measurement, as the loop accumulates data?
4. What is the right unit of held-out data for a library campaign: a chemical system, a
   composition region, or a synthesis batch?

---

## 9. Reproducibility

```bash
git clone https://github.com/WillNovus/d2k-loop && cd d2k-loop
uv sync --frozen --extra dev --extra elemental     # exact versions from uv.lock
uv run pytest                                      # 36 tests

uv run d2k demo                 # M0, synthetic library      -> results/demo/
uv run d2k ocx24-fetch          # ~700 MB, checksum-verified -> data/raw/ocx24/
uv run d2k ocx24-baseline       # M1 baseline                -> results/ocx24/report.md
uv run d2k ocx24-surfaces       # M1 follow-up               -> results/ocx24_surfaces/report.md

pip install matplotlib
python docs/figures/make_figures.py   # figures in this document, from results/ocx24_surfaces/
```

- **Data provenance.** fairchem commit `08f94be882896e26b5875746e14845baa24759be`. Each
  repository file is checked by git blob SHA-1, and `comp_df_241022.csv` by MD5; see
  `data/raw/ocx24/MANIFEST.json` after fetching.
- **Randomness.** Bootstrap seed 0 (2000 resamples). Learning-curve subsets are seeded and
  shared across feature sets and models. Two full runs of the follow-up study gave identical
  primary numbers.
- **Plan.** The primary test and decision rule are in
  [docs/M1_surface_features_plan.md](M1_surface_features_plan.md), committed with the code. One
  feature change was made after inspecting feature values but before any fit, and it is
  recorded there.
- **Outputs.** Each report directory holds `metrics.csv` (every feature set, model and
  validation scheme), `predictions.csv` (every out-of-fold prediction) and the audit log.
  `--report-only` rebuilds a report from them without refitting.

---

## 10. References

Abed, J., Kim, J., Shuaibi, M., Wander, B., Duijf, B., Mahesh, S., Lee, H., Gharakhanyan, V.,
Hoogland, S. *et al.* (2024). Open Catalyst Experiments 2024 (OCx24): bridging experiments and
computational models. arXiv:2411.11783. https://arxiv.org/abs/2411.11783

Abild-Pedersen, F. *et al.* (2007). Scaling properties of adsorption energies for
hydrogen-containing molecules on transition-metal surfaces. *Phys. Rev. Lett.* 99, 016105.
https://doi.org/10.1103/PhysRevLett.99.016105

Abolhasani, M. & Kumacheva, E. (2023). The rise of self-driving labs in chemical and materials
sciences. *Nat. Synth.* 2, 483–492. https://doi.org/10.1038/s44160-022-00231-0

Alexander, D. L. J., Tropsha, A. & Winkler, D. A. (2015). Beware of R²: simple, unambiguous
assessment of the prediction accuracy of QSAR and QSPR models. *J. Chem. Inf. Model.* 55,
1316–1322. https://doi.org/10.1021/acs.jcim.5b00206

Barroso-Luque, L. *et al.* (2024). Open Materials 2024 (OMat24) inorganic materials dataset and
models. arXiv:2410.12771. https://arxiv.org/abs/2410.12771

Boiko, D. A., MacKnight, R., Kline, B. & Gomes, G. (2023). Autonomous chemical research with
large language models. *Nature* 624, 570–578. https://doi.org/10.1038/s41586-023-06792-0

Bran, A. M. *et al.* (2024). Augmenting large language models with chemistry tools. *Nat. Mach.
Intell.* 6, 525–535. https://doi.org/10.1038/s42256-024-00832-8

Breiman, L. (2001). Random forests. *Mach. Learn.* 45, 5–32.
https://doi.org/10.1023/A:1010933404324

Burger, B. *et al.* (2020). A mobile robotic chemist. *Nature* 583, 237–241.
https://doi.org/10.1038/s41586-020-2442-2

Chanussot, L. *et al.* (2021). Open Catalyst 2020 (OC20) dataset and community challenges.
*ACS Catal.* 11, 6059–6072. https://doi.org/10.1021/acscatal.0c04525

Efron, B. & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap.* Chapman & Hall/CRC.

Field, C. A. & Welsh, A. H. (2007). Bootstrapping clustered data. *J. R. Stat. Soc. B* 69,
369–390. https://doi.org/10.1111/j.1467-9868.2007.00593.x

Friebel, D. *et al.* (2015). Identification of highly active Fe sites in (Ni,Fe)OOH for
electrocatalytic water splitting. *J. Am. Chem. Soc.* 137, 1305–1313.
https://doi.org/10.1021/ja511559d

Greeley, J., Jaramillo, T. F., Bonde, J., Chorkendorff, I. & Nørskov, J. K. (2006).
Computational high-throughput screening of electrocatalytic materials for hydrogen evolution.
*Nat. Mater.* 5, 909–913. https://doi.org/10.1038/nmat1752

Gregoire, J. M. *et al.* (2013). Scanning droplet cell for high throughput electrochemical and
photoelectrochemical measurements. *Rev. Sci. Instrum.* 84, 024102.
https://doi.org/10.1063/1.4790419

Gregoire, J. M., Zhou, L. & Haber, J. A. (2023). Combinatorial synthesis for AI-driven
materials discovery. *Nat. Synth.* 2, 493–504. https://doi.org/10.1038/s44160-023-00251-4

Hammer, B. & Nørskov, J. K. (1995). Why gold is the noblest of all the metals. *Nature* 376,
238–240. https://doi.org/10.1038/376238a0

Hoerl, A. E. & Kennard, R. W. (1970). Ridge regression: biased estimation for nonorthogonal
problems. *Technometrics* 12, 55–67. https://doi.org/10.1080/00401706.1970.10488634

Jones, D. R., Schonlau, M. & Welch, W. J. (1998). Efficient global optimization of expensive
black-box functions. *J. Glob. Optim.* 13, 455–492. https://doi.org/10.1023/A:1008306431147

Kuleshov, V., Fenner, N. & Ermon, S. (2018). Accurate uncertainties for deep learning using
calibrated regression. *Proc. 35th Int. Conf. Mach. Learn.*, PMLR 80, 2796–2804.
https://proceedings.mlr.press/v80/kuleshov18a.html

Lan, J. *et al.* (2023). AdsorbML: a leap in efficiency for adsorption energy calculations using
generalizable machine learning potentials. *npj Comput. Mater.* 9, 172.
https://doi.org/10.1038/s41524-023-01121-5

Lookman, T., Balachandran, P. V., Xue, D. & Yuan, R. (2019). Active learning in materials
science with emphasis on adaptive sampling using uncertainties for targeted design. *npj
Comput. Mater.* 5, 21. https://doi.org/10.1038/s41524-019-0153-8

Ludwig, A. (2019). Discovery of new materials using combinatorial synthesis and
high-throughput characterization of thin-film materials libraries combined with computational
methods. *npj Comput. Mater.* 5, 70. https://doi.org/10.1038/s41524-019-0205-0

MacLeod, B. P. *et al.* (2020). Self-driving laboratory for accelerated discovery of thin-film
materials. *Sci. Adv.* 6, eaaz8867. https://doi.org/10.1126/sciadv.aaz8867

Man, I. C. *et al.* (2011). Universality in oxygen evolution electrocatalysis on oxide surfaces.
*ChemCatChem* 3, 1159–1165. https://doi.org/10.1002/cctc.201000397

Medford, A. J. *et al.* (2015). From the Sabatier principle to a predictive theory of
transition-metal heterogeneous catalysis. *J. Catal.* 328, 36–42.
https://doi.org/10.1016/j.jcat.2014.12.033

Meredig, B. *et al.* (2018). Can machine learning identify the next high-temperature
superconductor? Examining extrapolation performance for materials discovery. *Mol. Syst. Des.
Eng.* 3, 819–825. https://doi.org/10.1039/C8ME00012C

Nørskov, J. K. *et al.* (2005). Trends in the exchange current for hydrogen evolution. *J.
Electrochem. Soc.* 152, J23–J26. https://doi.org/10.1149/1.1856988

Nørskov, J. K., Bligaard, T., Rossmeisl, J. & Christensen, C. H. (2009). Towards the
computational design of solid catalysts. *Nat. Chem.* 1, 37–46.
https://doi.org/10.1038/nchem.121

Nosek, B. A., Ebersole, C. R., DeHaven, A. C. & Mellor, D. T. (2018). The preregistration
revolution. *Proc. Natl Acad. Sci. USA* 115, 2600–2606. https://doi.org/10.1073/pnas.1708274114

Ong, S. P. *et al.* (2013). Python Materials Genomics (pymatgen): a robust, open-source python
library for materials analysis. *Comput. Mater. Sci.* 68, 314–319.
https://doi.org/10.1016/j.commatsci.2012.10.028

Pedregosa, F. *et al.* (2011). Scikit-learn: machine learning in Python. *J. Mach. Learn. Res.*
12, 2825–2830.

Persson, K. A., Waldwick, B., Lazic, P. & Ceder, G. (2012). Prediction of solid-aqueous
equilibria: scheme to combine first-principles calculations of solids with experimental aqueous
states. *Phys. Rev. B* 85, 235438. https://doi.org/10.1103/PhysRevB.85.235438

Peterson, A. A. & Nørskov, J. K. (2012). Activity descriptors for CO2 electroreduction to
methane on transition-metal catalysts. *J. Phys. Chem. Lett.* 3, 251–258.
https://doi.org/10.1021/jz201461p

Rasmussen, C. E. & Williams, C. K. I. (2006). *Gaussian Processes for Machine Learning.* MIT
Press.

Rossmeisl, J., Qu, Z.-W., Zhu, H., Kroes, G.-J. & Nørskov, J. K. (2007). Electrolysis of water
on oxide surfaces. *J. Electroanal. Chem.* 607, 83–89.
https://doi.org/10.1016/j.jelechem.2006.11.008

Ruban, A. V., Skriver, H. L. & Nørskov, J. K. (1999). Surface segregation energies in
transition-metal alloys. *Phys. Rev. B* 59, 15990–16000.
https://doi.org/10.1103/PhysRevB.59.15990

Scheidgen, M. *et al.* (2023). NOMAD: a distributed web-based platform for managing materials
science research data. *J. Open Source Softw.* 8, 5388. https://doi.org/10.21105/joss.05388

Seh, Z. W. *et al.* (2017). Combining theory and experiment in electrocatalysis: insights into
materials design. *Science* 355, eaad4998. https://doi.org/10.1126/science.aad4998

Srinivas, N., Krause, A., Kakade, S. M. & Seeger, M. (2010). Gaussian process optimization in
the bandit setting: no regret and experimental design. *Proc. 27th Int. Conf. Mach. Learn.*,
1015–1022. arXiv:0912.3995. https://arxiv.org/abs/0912.3995

Szymanski, N. J. *et al.* (2023). An autonomous laboratory for the accelerated synthesis of
inorganic materials. *Nature* 624, 86–91. https://doi.org/10.1038/s41586-023-06734-w

Tao, F. & Salmeron, M. (2011). In situ studies of chemistry and structure of materials in
reactive environments. *Science* 331, 171–174. https://doi.org/10.1126/science.1197461

Tom, G. *et al.* (2024). Self-driving laboratories for chemistry and materials science. *Chem.
Rev.* 124, 9633–9732. https://doi.org/10.1021/acs.chemrev.4c00055

Tran, K. & Ulissi, Z. W. (2018). Active learning across intermetallics to guide discovery of
electrocatalysts for CO2 reduction and H2 evolution. *Nat. Catal.* 1, 696–703.
https://doi.org/10.1038/s41929-018-0142-1

Tran, K. *et al.* (2020). Methods for comparing uncertainty quantifications for material
property predictions. *Mach. Learn.: Sci. Technol.* 1, 025006.
https://doi.org/10.1088/2632-2153/ab7e1a

Tran, R. *et al.* (2023). The Open Catalyst 2022 (OC22) dataset and challenges for oxide
electrocatalysts. *ACS Catal.* 13, 3066–3084. https://doi.org/10.1021/acscatal.2c05426

Trotochaud, L., Young, S. L., Ranney, J. K. & Boettcher, S. W. (2014). Nickel–iron
oxyhydroxide oxygen-evolution electrocatalysts: the role of intentional and incidental iron
incorporation. *J. Am. Chem. Soc.* 136, 6744–6753. https://doi.org/10.1021/ja502379c

Vijayakumar, A. U., Mathew, J. G., Muzikansky, A., Barad, H. & Zitoun, D. (2023). Exploration of
a NiFeV multi-metal compositional space for the oxygen evolution reaction. *Mater. Adv.* 4,
4472–4481. https://doi.org/10.1039/D3MA00368J

Wang, Z. *et al.* (2025). DREAMS: density functional theory based research engine for agentic
materials simulation. arXiv:2507.14267. https://arxiv.org/abs/2507.14267

Ward, L. *et al.* (2018). Matminer: an open source toolkit for materials data mining. *Comput.
Mater. Sci.* 152, 60–69. https://doi.org/10.1016/j.commatsci.2018.05.018

Wilkinson, M. D. *et al.* (2016). The FAIR guiding principles for scientific data management
and stewardship. *Sci. Data* 3, 160018. https://doi.org/10.1038/sdata.2016.18

Wood, B. M. *et al.* (2025). UMA: a family of universal models for atoms. *Advances in Neural
Information Processing Systems 38* (NeurIPS 2025). arXiv:2506.23971.
https://arxiv.org/abs/2506.23971

Zhong, M. *et al.* (2020). Accelerated discovery of CO2 electrocatalysts using active machine
learning. *Nature* 581, 178–183. https://doi.org/10.1038/s41586-020-2242-8

**Software and data.**

- fairchem, including OCx24 code and data: https://github.com/facebookresearch/fairchem
- fairchem issue #2459, the Wulff/Boltzmann fallback bug:
  https://github.com/facebookresearch/fairchem/issues/2459
- LangGraph: https://github.com/langchain-ai/langgraph

---

## Appendix A: glossary

| Term | Meaning |
|---|---|
| HER, OER, CO2RR | Hydrogen evolution, oxygen evolution, and CO2 reduction reactions |
| LSV | Linear sweep voltammogram: current density recorded while the potential is swept |
| SDC | Scanning droplet cell: a small electrochemical cell that moves across a library and measures one spot at a time |
| η10 | Overpotential at 10 mA/cm²; lower is more active (OER) |
| Tafel slope | Change in potential per decade of current density, in mV/dec |
| iR correction | Removing the potential drop across the uncompensated resistance R_u |
| XRF, XRD | X-ray fluorescence (measured composition) and X-ray diffraction (crystal structure) |
| DFT, MLIP | Density functional theory; machine-learned interatomic potential |
| Single point | One DFT energy evaluation at a fixed geometry, here the ML-relaxed one |
| ΔG_H | Hydrogen adsorption free energy, ΔE_H + 0.24 eV; HER activity peaks near 0 |
| Wulff aggregate | Average over facets weighted by their area on the equilibrium (Wulff) crystal shape |
| Boltzmann aggregate | Average over surfaces weighted by exp(−ΔE/kT) for adsorption and cleavage energy |
| LOCO, LOO | Leave-one-chemical-system-out and leave-one-sample-out cross-validation |
| MAE | Mean absolute error |
| R² vs r² | 1 − SSE/SST (rewards accurate predictions) vs squared Pearson correlation (rewards any linear relation, including an inverted one) |
| GP, EI, LCB | Gaussian process; expected improvement; lower confidence bound |
| Pre-registration | Fixing the primary test and decision rule before seeing results |

## Appendix B: verification checks

| Stage | Check | Status if violated |
|---|---|---|
| ingest | composition fractions non-negative | FAIL |
| ingest | composition sums to 1 within tolerance | WARN or FAIL by size |
| lsv | enough points; finite values; monotonic potential sweep | FAIL |
| lsv | target current density reached | FAIL |
| lsv | iR correction applied | WARN |
| metrics | overpotential extracted and physically plausible | FAIL |
| metrics | Tafel fit has enough points; slope plausible | WARN |
| metrics | relative signal noise | WARN or FAIL by size |
| descriptors | ML vs DFT agreement for each descriptor (M2) | WARN |
| ingest (OCx24) | targets finite | FAIL |
| ingest (OCx24) | target elements present in XRF | WARN |
| ingest (OCx24) | Faradaic efficiencies close to 100% | WARN or FAIL by size |
| descriptors (OCx24) | descriptors finite; descriptor elements match the sample | FAIL |
| descriptors (OCx24) | descriptor-to-XRF composition gap | WARN or FAIL by size |
| descriptors (OCx24) | rebuilt aggregates reproduce the published ones | FAIL |
| descriptors (OCx24) | published aggregate is the surface-energy spread (fallback bug) | WARN |
| descriptors (OCx24) | rebuilt surface features finite | FAIL |
