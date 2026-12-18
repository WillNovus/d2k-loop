"""Command line.

  d2k demo          run the loop on a synthetic ternary library
  d2k ocx24-fetch   download and verify OCx24 into data/raw/ocx24/
  d2k ocx24-baseline  descriptor -> experiment models on OCx24 (milestone M1)
  d2k ocx24-surfaces  M1 follow-up: features rebuilt from per-surface energies
"""

from __future__ import annotations

import argparse
from pathlib import Path

from d2k_loop import pipeline, synthetic


def demo(out: Path, n_points: int, seed: int) -> None:
    points = synthetic.make_library(n_points=n_points, seed=seed)
    state = pipeline.run(points, synthetic.ELEMENTS, out=out)
    print((out / "report.md").read_text())
    caught = {p.provenance["injected_fault"]: state["verdicts"][p.point_id]
              for p in points if "injected_fault" in p.provenance}
    print("Injected faults -> verdicts:", caught)
    print(f"Hidden optimum (synthetic): {synthetic.OPTIMUM}")
    print(f"Outputs in {out.resolve()}")


def main() -> None:
    ap = argparse.ArgumentParser(prog="d2k")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="run the loop on a synthetic Ni-Fe-V library")
    d.add_argument("--out", type=Path, default=Path("results/demo"))
    d.add_argument("--points", type=int, default=80)
    d.add_argument("--seed", type=int, default=7)
    f = sub.add_parser("ocx24-fetch", help="download and verify the OCx24 dataset")
    f.add_argument("--root", type=Path, default=Path("data/raw/ocx24"))
    f.add_argument("--no-comp", action="store_true",
                   help="skip the ~730 MB computational screening table")
    b = sub.add_parser("ocx24-baseline",
                       help="predict OCx24 experimental outcomes from computed descriptors")
    b.add_argument("--root", type=Path, default=Path("data/raw/ocx24"))
    b.add_argument("--out", type=Path, default=Path("results/ocx24"))
    b.add_argument("--reactions", nargs="+", choices=["HER", "CO2R"], default=["HER", "CO2R"])
    b.add_argument("--no-loo", action="store_true", help="only leave-one-system-out validation")
    b.add_argument("--jobs", type=int, default=-1)
    b.add_argument("--seed", type=int, default=0)
    b.add_argument("--report-only", action="store_true",
                   help="rewrite report.md from a finished run's CSVs without refitting")
    v = sub.add_parser("ocx24-surfaces",
                       help="adsorption features rebuilt from OCx24's per-surface energies")
    v.add_argument("--root", type=Path, default=Path("data/raw/ocx24"))
    v.add_argument("--out", type=Path, default=Path("results/ocx24_surfaces"))
    v.add_argument("--jobs", type=int, default=-1)
    v.add_argument("--seed", type=int, default=0)
    v.add_argument("--report-only", action="store_true",
                   help="rewrite report.md from a finished run's CSVs without refitting")
    args = ap.parse_args()
    if args.cmd == "demo":
        demo(args.out, args.points, args.seed)
    elif args.cmd == "ocx24-fetch":
        from d2k_loop.data.ocx24_fetch import fetch_ocx24
        fetch_ocx24(args.root, with_comp=not args.no_comp)
        print(f"OCx24 verified in {args.root.resolve()}")
    elif args.cmd == "ocx24-baseline":
        from d2k_loop import ocx24_baseline
        if args.report_only:
            ocx24_baseline.rewrite_report(args.root, args.out)
        else:
            ocx24_baseline.run(args.root, args.out, reactions=tuple(args.reactions),
                               cvs=("loco",) if args.no_loo else ("loco", "loo"),
                               seed=args.seed, n_jobs=args.jobs)
        print((args.out / "report.md").read_text())
    elif args.cmd == "ocx24-surfaces":
        from d2k_loop import ocx24_surface_study
        if args.report_only:
            ocx24_surface_study.rewrite_report(args.root, args.out, args.seed)
        else:
            ocx24_surface_study.run(args.root, args.out, seed=args.seed, n_jobs=args.jobs)
        print((args.out / "report.md").read_text())


if __name__ == "__main__":
    main()
