"""Loader for the Open Catalyst Experiments 2024 (OCx24) dataset.

OCx24 (Abed et al., arXiv:2411.11783; CC-BY-4.0) pairs ~570 synthesized
catalysts (XRF/XRD, HER and CO2RR testing) with DFT-verified adsorption
energies on ~20k materials. It is the first target for milestone M1:
reproduce a descriptor -> experiment model before touching lab data.

Download the files yourself (see data/README.md); this module only reads
local files. Column names differ between releases, so the loader takes an
explicit column mapping and fails loudly, listing the columns it found,
rather than guessing.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

REQUIRED_KEYS = ("sample_id", "composition", "target")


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
