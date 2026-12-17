# Data

Raw data lives in `data/raw/` (git-ignored). Nothing here is committed.

## OCx24 (milestone M1)

Open Catalyst Experiments 2024: experimental HER and CO2RR results for ~570
synthesized samples (XRF/XRD characterized) plus DFT-verified adsorption
energies for six adsorbates on ~20,000 materials.

- Paper: Abed et al., arXiv:2411.11783
- Dataset page: https://fair-chem.github.io/core/datasets/ocx24.html
- License: CC-BY-4.0 (data); code in the fairchem repo is MIT

Download the experimental and computational tables into `data/raw/ocx24/`,
then load them with `d2k_loop.data.ocx24.load_ocx24_table`, passing the
column mapping for the release you downloaded.

## Combinatorial OER libraries (milestone M3)

- Vijayakumar, Mathew, Muzikansky, Barad, Zitoun, "Exploration of a NiFeV
  multi-metal compositional space for the oxygen evolution reaction",
  *Mater. Adv.* 2023, 4, 4472. Open access (CC BY-NC). Use the published
  figures/ESI for the composition window; ask the authors before using any
  raw data, and cite it.

## Synthetic data

`d2k_loop.synthetic` generates a made-up Ni-Fe-V library for tests and the
demo. It is not a model of real chemistry.
