# Data

Raw data lives in `data/raw/` (git-ignored). Nothing here is committed.

## OCx24 (milestone M1)

Open Catalyst Experiments 2024: experimental HER and CO2RR results for ~570
synthesized samples (XRF/XRD characterized) plus DFT-verified adsorption
energies for six adsorbates on ~19,400 materials.

- Paper: Abed et al., arXiv:2411.11783
- Data README: fairchem repo, `packages/fairchem-applications/fairchem-applications-ocx/src/fairchem/applications/ocx/data/`
- License: CC-BY-4.0 (data); code in the fairchem repo is MIT

```bash
d2k ocx24-fetch            # ~700 MB into data/raw/ocx24/
d2k ocx24-fetch --no-comp  # skip the 730 MB computational table (~3 MB)
```

The repository files come from one pinned fairchem commit and are checked
against their git blob hashes; the computational table is checked against
the MD5 the authors publish. Re-running only re-verifies.
`data/raw/ocx24/MANIFEST.json` records what was fetched.

| Path under `data/raw/ocx24/` | What it is |
|---|---|
| `processed_data/{HER,CO2R}_40_70_{all,matched}.csv` | 179 (43 XRD-matched) experimental targets joined to aggregated adsorption energies; what the M1 baseline uses |
| `experimental_data/ExpDataDump_241113*.csv` | every electrochemical measurement (raw, and cleaned); replicates give the noise floor |
| `experimental_data/XRDDataDump-241113.csv`, `XRFDataDump-241113.csv` | phase matching and measured compositions |
| `experimental_data/supporting_data/` | batch, sample-ID, post-processing and spark-ablation metadata |
| `computational_data/comp_df_241022.csv` | per-surface ML and DFT adsorption energies for C, H, OH, CO, CHO, COCOH (the docs say 1.5 GB; the file is 733 MB and matches the published MD5). Read by `d2k ocx24-surfaces` |
| `computational_data/her_candidates.csv` | the authors' predicted HER candidates |
| `computational_data/cod_matches_lookup.pkl` | COD-to-OCP structure lookup. A pickle: d2k-loop never loads it, since unpickling runs code |

Not fetched: the 19.6 GB archive of interactive XRD dashboards
(`XRDData_241116.tar.gz`); its results are summarised in the XRD CSV.

## Combinatorial OER libraries (milestone M3)

- Vijayakumar, Mathew, Muzikansky, Barad, Zitoun, "Exploration of a NiFeV
  multi-metal compositional space for the oxygen evolution reaction",
  *Mater. Adv.* 2023, 4, 4472. Open access (CC BY-NC). Use the published
  figures/ESI for the composition window; ask the authors before using any
  raw data, and cite it.

## Synthetic data

`d2k_loop.synthetic` generates a made-up Ni-Fe-V library for tests and the
demo. It is not a model of real chemistry.
