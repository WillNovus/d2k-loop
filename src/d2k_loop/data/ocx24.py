"""Loader for the Open Catalyst Experiments 2024 (OCx24) dataset.

OCx24 (Abed et al., arXiv:2411.11783; CC-BY-4.0) pairs ~570 synthesized
catalysts (XRF/XRD, HER and CO2RR testing) with DFT-verified adsorption
energies on ~20k materials. It is the first target for milestone M1:
reproduce a descriptor -> experiment model before touching lab data.

Get the files with `d2k ocx24-fetch` (see d2k_loop.data.ocx24_fetch); this
module only reads local files.

Two entry points:
* `load_processed` reads the authors' processed tables: 179 experimental
  targets (replicates and near-identical samples averaged), each joined to
  adsorption energies of the computed composition nearest its XRF
  composition, aggregated over surfaces three ways (mean, Wulff, Boltzmann).
* `load_ocx24_table` reads any other table with an explicit column mapping
  and fails loudly, listing the columns it found, rather than guessing.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from d2k_loop.schema import Composition

REQUIRED_KEYS = ("sample_id", "composition", "target")

ADSORBATES = ("C", "CO", "CHO", "COCOH", "H", "OH")
AGGREGATIONS = ("mean", "wulff", "boltz")
REACTIONS = ("HER", "CO2R")
CO2R_FE = ("fe_h2", "fe_co", "fe_ch4", "fe_c2h4", "fe_liquid")

# columns every processed table must carry
_PROCESSED_COLUMNS = (
    "sample id", "source", "composition", "xrf comp", "computational_comp_nearest_xrf",
    "elements", "matched", "loco_cv",
    *(f"{a}_{g}_energy" for a in ADSORBATES for g in AGGREGATIONS),
)
_TARGETS = {"HER": ("voltage_she",),
            "CO2R": (*CO2R_FE, "H2_pr", "CO_pr", "CH4_pr", "Total_Liquid_pr", "C2H4_pr")}


def parse_composition(s: str) -> Composition:
    """Parse OCx24's "Ag-0.085-Au-0.431-Zn-0.485" format. Fractions are kept as written."""
    parts = str(s).split("-")
    if len(parts) < 2 or len(parts) % 2:
        raise ValueError(f"not an OCx24 composition string: {s!r}")
    fractions: dict[str, float] = {}
    for el, x in zip(parts[::2], parts[1::2], strict=True):
        if not el.isalpha() or el in fractions:
            raise ValueError(f"bad element {el!r} in {s!r}")
        fractions[el] = float(x)
    return Composition(fractions=fractions)


def chemical_system(comp: Composition) -> str:
    """Element set as a sorted string, e.g. "Ag-Au-Zn": the grouping for LOCO validation."""
    return "-".join(e for e in comp.elements if comp.fractions[e] > 0)


def load_processed(root: str | Path, reaction: str, subset: str = "all") -> pd.DataFrame:
    """Read `processed_data/{reaction}_40_70_{subset}.csv` and add parsed columns.

    Added columns: `target`, `xrf` and `comp_desc` (parsed Composition objects
    for the intended composition, the XRF measurement and the composition the
    descriptors were computed for), `system` (element set measured by XRF: the
    LOCO group, as in the paper; a target element that XRF did not find is not
    part of the system) and `desc_comp_gap` (XRF-to-descriptor distance).
    """
    if reaction not in REACTIONS:
        raise ValueError(f"reaction must be one of {REACTIONS}")
    if subset not in ("all", "matched"):
        raise ValueError("subset must be 'all' or 'matched'")
    path = Path(root) / "processed_data" / f"{reaction}_40_70_{subset}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `d2k ocx24-fetch` first.")
    df = pd.read_csv(path)
    missing = [c for c in (*_PROCESSED_COLUMNS, *_TARGETS[reaction]) if c not in df.columns]
    if missing:
        raise KeyError(f"{path.name} lacks columns {missing}. Available: {list(df.columns)}")
    df = df.drop(columns=[c for c in df.columns if c.startswith("Unnamed")])
    df["target"] = df["composition"].map(parse_composition)
    df["xrf"] = df["xrf comp"].map(parse_composition)
    df["system"] = df["xrf"].map(chemical_system)
    df["comp_desc"] = df["computational_comp_nearest_xrf"].map(parse_composition)
    df["desc_comp_gap"] = [a.distance(b) for a, b in zip(df.xrf, df.comp_desc, strict=True)]
    df["n_elements"] = df["system"].str.count("-") + 1
    df.attrs.update(reaction=reaction, subset=subset, source_file=str(path))
    return df.reset_index(drop=True)


def load_ocx24_table(path: str | Path, columns: dict[str, str]) -> pd.DataFrame:
    """Read one OCx24 table and rename columns to d2k-loop's names.

    Args:
        path: CSV or Parquet file from the OCx24 release.
        columns: mapping from d2k-loop keys to the file's column names, e.g.
            {"sample_id": "<id col>", "composition": "<xrf col>",
             "target": "<voltage col>"}. Required keys: REQUIRED_KEYS.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. See data/README.md for download steps.")
    df = pd.read_parquet(path) if path.suffix == ".parquet" else pd.read_csv(path)

    missing_keys = [k for k in REQUIRED_KEYS if k not in columns]
    if missing_keys:
        raise KeyError(f"column mapping is missing keys: {missing_keys}")
    missing_cols = [c for c in columns.values() if c not in df.columns]
    if missing_cols:
        raise KeyError(f"columns {missing_cols} not in file. Available: {list(df.columns)}")
    return df.rename(columns={v: k for k, v in columns.items()})[list(columns)]
