"""Download OCx24 into data/raw/ocx24/ and verify every file.

Sources (Abed et al., arXiv:2411.11783; data CC-BY-4.0):

* Experimental, processed and small computational tables live in the fairchem
  repository. They are fetched from one pinned commit and each file is checked
  against its git blob hash, so a download is byte-identical to what was
  reviewed here.
* The computational screening table (adsorption energies on ~19k materials)
  is a separate file on Meta's file server, checked against the MD5 published
  in the fairchem data README.

Not downloaded: the 19.6 GB archive of interactive XRD dashboards
(XRDData_241116.tar.gz). Its numbers are already summarised in
XRDDataDump-241113.csv.

`cod_matches_lookup.pkl` is downloaded for completeness but d2k-loop never
unpickles it: loading a pickle runs code.
"""

from __future__ import annotations

import hashlib
import json
import urllib.request
from dataclasses import dataclass
from pathlib import Path

FAIRCHEM_COMMIT = "08f94be882896e26b5875746e14845baa24759be"
_REPO_DATA = (
    "https://raw.githubusercontent.com/facebookresearch/fairchem/"
    f"{FAIRCHEM_COMMIT}/packages/fairchem-applications/fairchem-applications-ocx/"
    "src/fairchem/applications/ocx/data/"
)
COMP_URL = "https://dl.fbaipublicfiles.com/opencatalystproject/data/ocx24/comp_df_241022.csv"
COMP_MD5 = "9e75b95bb1a2ae691f07cf630eac3378"

# relative path -> git blob sha1 at FAIRCHEM_COMMIT
REPO_FILES: dict[str, str] = {
    "README.md": "926f68accdf224deb02d95111a99ef851b3a4bf1",
    "experimental_data/ExpDataDump_241113.csv": "ea3a6f85605fad30f16bb0ef2ab59a8a7f3e5619",
    "experimental_data/ExpDataDump_241113_clean.csv": "57a79f9fdc8c3a45016b3263488ab35e866b1da2",
    "experimental_data/XRDDataDump-241113.csv": "dd918e8411ee194741f67b36230edcdd007663de",
    "experimental_data/XRFDataDump-241113.csv": "20d46d27e2b594ea8a1ca5167a6b1ec38ebd859e",
    "experimental_data/README.md": "58a1690ff812608ac402da2ff0bb0e67273d21b3",
    "experimental_data/supporting_data/batches_info.csv":
        "09ba7f438addd9811519bdf8052667b153e083e7",
    "experimental_data/supporting_data/materials_id-241113.csv":
        "b82437c51a68d60a42a9b5cb9d26ebf7f224d984",
    "experimental_data/supporting_data/materials_postprocessing_id-241113.csv":
        "55fb7034dff0e3477a5f4194b450da363db112f3",
    "experimental_data/supporting_data/vsp_synthesis_params.csv":
        "afd0168ba404ff5b45cf72872ea03068e2f0e41b",
    "processed_data/CO2R_40_70_all.csv": "11026cc5e910401d970344786355901977ea0934",
    "processed_data/CO2R_40_70_matched.csv": "f81ba38ea108f3f1acf5b5b714362be4b73053b4",
    "processed_data/HER_40_70_all.csv": "80ea75f617a0eeb0d4038928a89ba3ef3435aee4",
    "processed_data/HER_40_70_matched.csv": "61f8140a3db35e02bb820cc440e114b112c6c617",
    "processed_data/README.md": "475cb7d8b4103d1af0f7a30da149c62502727042",
    "computational_data/README.md": "6d0d4da3fd566ff2407d1234e48a42ccbfc6c873",
    "computational_data/her_candidates.csv": "06d6026c8b3ae592d2b6c7a5d1e27297d128923b",
    "computational_data/cod_matches_lookup.pkl": "06459cd8509c06d3a33b2c538bba391d4bb97808",
}
COMP_FILE = "computational_data/comp_df_241022.csv"


@dataclass
class FetchResult:
    path: Path
    status: str  # "downloaded" | "present"
    digest: str


def git_blob_sha1(path: Path) -> str:
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest()


def file_md5(path: Path, chunk: int = 1 << 22) -> str:
    h = hashlib.md5()
    with path.open("rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _download(url: str, dest: Path, chunk: int = 1 << 22) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "d2k-loop"})
    with urllib.request.urlopen(req, timeout=60) as r, part.open("wb") as f:
        while block := r.read(chunk):
            f.write(block)
    part.replace(dest)


def _fetch_verified(url: str, dest: Path, expected: str, digest) -> FetchResult:
    if dest.exists() and digest(dest) == expected:
        return FetchResult(dest, "present", expected)
    _download(url, dest)
    got = digest(dest)
    if got != expected:
        bad = dest.with_name(dest.name + ".bad")
        dest.replace(bad)
        raise ValueError(f"{dest.name}: checksum {got} != expected {expected}; kept as {bad}")
    return FetchResult(dest, "downloaded", got)


def fetch_ocx24(root: str | Path = "data/raw/ocx24", with_comp: bool = True,
                log=print) -> list[FetchResult]:
    """Download (or re-verify) every OCx24 file. Raises on any checksum mismatch."""
    root = Path(root)
    results = []
    for rel, blob in REPO_FILES.items():
        res = _fetch_verified(_REPO_DATA + rel, root / rel, blob, git_blob_sha1)
        log(f"{res.status:10s} {rel}")
        results.append(res)
    if with_comp:
        log(f"{'fetching':10s} {COMP_FILE} (~730 MB) ...")
        res = _fetch_verified(COMP_URL, root / COMP_FILE, COMP_MD5, file_md5)
        log(f"{res.status:10s} {COMP_FILE}")
        results.append(res)
    manifest = {
        "dataset": "OCx24 (Abed et al., arXiv:2411.11783), CC-BY-4.0",
        "fairchem_commit": FAIRCHEM_COMMIT,
        "files": {str(r.path.relative_to(root)): r.digest for r in results},
    }
    (root / "MANIFEST.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return results
