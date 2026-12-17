# D2K Loop

**Verified agentic descriptors and experiment planning for combinatorial electrocatalyst libraries.**

D2K Loop takes the data from a high-throughput materials library (compositions plus
scanning-droplet-cell voltammograms), checks every record before trusting it, turns the
verified records into activity metrics and descriptors, and proposes the next compositions to
make. The name comes from *data-to-knowledge (D2K) conversion*: how much usable insight an
experimental cycle produces from its data.

> Status: **v0.1 scaffold + M1 baseline.** The loop runs end to end on a synthetic library, and
> `d2k ocx24-baseline` tests computed descriptors against real experiments (OCx24). ML-potential
> descriptors are next (see [docs/ROADMAP.md](docs/ROADMAP.md)).

## The loop

```
library data ──► verify ──► metrics ──► descriptors ──► model ──► next compositions
  (composition,    │       (η@10 mA/cm²,  (composition,   (Gaussian    (expected
   LSV curves)     │        Tafel slope)   elemental,      process)     improvement)
                   ▼                       adsorption*)
              audit log (PASS / WARN / FAIL per point; FAIL never becomes a training label)
```
\* adsorption-energy descriptors arrive in milestone M2.

## Design principles

1. **Only verified data becomes training labels.** Every record passes deterministic checks
   (composition bookkeeping, curve structure, target current reached, iR correction, noise,
   plausible Tafel slope). Anything that fails is excluded and logged.
2. **Small-data methods by default.** Libraries yield tens to hundreds of points, so the planner
   is a Gaussian process with expected improvement, not a deep network.
3. **Physics-based descriptors.** Composition alone is the baseline. M2 adds OER adsorption free
   energies (\*OH, \*O, \*OOH) from an ML interatomic potential, with DFT spot checks.
4. **Agents propose; checks certify.** The pipeline is written as plain stages that also run as
   a LangGraph graph. Language models may plan and explain, never decide whether a number is right.

## Quick start

```bash
git clone <your-repo-url> d2k-loop && cd d2k-loop
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
pytest
# or, with the exact versions in uv.lock:
uv sync --frozen --extra dev --extra elemental && uv run pytest
d2k demo                      # synthetic Ni-Fe-V library -> results/demo/
```

The demo writes `report.md`, `suggestions.csv`, `audit.md` and `audit.jsonl`. The synthetic
library contains six deliberately corrupted points, and the report shows how each was caught.
It also shows what an unchecked pipeline would have concluded: in the default demo, a noisy
curve would have been reported as the best catalyst (306 mV against a true 323 mV). With
verification, the reported best and the model's predicted optimum both land on the hidden
optimum.

The planner gives two answers: the composition it predicts is best, and a batch of next
compositions. It uses expected improvement, and switches to a lower confidence bound when no
meaningful improvement is expected anywhere, so it refines the promising region instead of
proposing far-off corners. Candidates stay inside the composition range the library covers.

**The synthetic data is made up.** It exists to exercise the pipeline, not to say anything
about Ni-Fe-V chemistry.

### OCx24: do computed descriptors predict experiments?

```bash
pip install -e ".[elemental]"   # pymatgen, for the elemental-feature baseline
d2k ocx24-fetch                 # ~700 MB, checksum-verified, into data/raw/ocx24/
d2k ocx24-baseline              # -> results/ocx24/report.md (~35 min on 8 shared cores)
d2k ocx24-baseline --reactions HER --no-loo   # the headline comparison only
d2k ocx24-baseline --report-only              # rewrite the report from saved predictions
```

First result: the paper's HER model reproduces exactly (MAE 0.080 V, R² 0.59
leave-one-system-out), but composition-only and elemental-only baselines come
within 0.003–0.008 V, inside the uncertainty. Details in the M1 section of
[docs/ROADMAP.md](docs/ROADMAP.md).

Optional extras:

```bash
pip install -e ".[elemental]"   # pymatgen elemental features
pip install -e ".[agents]"      # LangGraph wiring (d2k_loop.agents.graph)
pip install -e ".[mlip]"        # ML-potential descriptors (M2, in progress)
```

## Layout

```
src/d2k_loop/
  schema.py              library point, composition, LSV curve (NOMAD-friendly fields)
  data/sdc.py            overpotential at target current, Tafel slope, iR correction
  data/ocx24.py          OCx24 loader (M1)
  data/ocx24_fetch.py    OCx24 download with pinned commit and checksums
  ocx24_baseline.py      descriptors -> experiment: feature sets, models, grouped CV, report
  descriptors/           composition, elemental, OER adsorption (theory + M2 interface)
  verify/                checks and audit log
  planner.py             Gaussian process + expected improvement over the composition simplex
  pipeline.py            the loop as stages; report writer
  agents/graph.py        the same stages as a LangGraph graph
  synthetic.py           synthetic ternary library with injected faults
tests/                   pytest suite
docs/ROADMAP.md          milestones
data/README.md           where to get real datasets
```

## Data sources

- **OCx24** (Open Catalyst Experiments 2024; Abed et al., arXiv:2411.11783; CC-BY-4.0):
  experimental HER/CO2RR results paired with computed adsorption energies.
- **Published combinatorial OER libraries**, e.g. Ni-Fe-V thin-film libraries made by PVD and
  screened with a scanning droplet cell (Vijayakumar *et al.*, *Mater. Adv.* 2023).

See [data/README.md](data/README.md). Raw data is never committed.

## Limitations

- OER catalysts restructure under operating conditions, so descriptors computed for as-made
  surfaces are approximations. Results are for screening, not prediction.
- ML interatomic potentials are less reliable for oxides and OER intermediates; M2 therefore
  includes DFT spot checks and flags disagreements.

## Related work

- DREAMS (BattModels/material_agent): hierarchical LLM agents for DFT with a deterministic
  safety guard. D2K Loop borrows the "agents propose, checks certify" pattern and applies it
  to experimental library data.
- OmegaGuard: verified optimal tuning of range-separated hybrid functionals (same author).

## License

MIT (see LICENSE).
