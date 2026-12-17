"""Command line: `d2k demo` runs the loop on a synthetic ternary library."""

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
    args = ap.parse_args()
    if args.cmd == "demo":
        demo(args.out, args.points, args.seed)


if __name__ == "__main__":
    main()
