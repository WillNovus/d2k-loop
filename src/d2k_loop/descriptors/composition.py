"""Composition-based features.

`fraction_features` needs nothing beyond the composition and is the
baseline every other descriptor must beat. `elemental_features` adds
composition-weighted elemental properties (via pymatgen) - the "simple
elemental descriptors" that HTE reviews note are often not enough on their
own, which is exactly why M2 adds adsorption-energy descriptors.
"""

from __future__ import annotations

import math

from d2k_loop.schema import Composition


def fraction_features(comp: Composition, elements: list[str]) -> dict[str, float]:
    c = comp.normalized()
    return {f"x_{e}": c.fractions.get(e, 0.0) for e in elements}


def elemental_features(comp: Composition) -> dict[str, float]:
    """Weighted mean and spread of a few elemental properties."""
    try:
        from pymatgen.core import Element
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("install the 'elemental' extra: pip install -e '.[elemental]'") from exc

    c = comp.normalized().fractions
    props = {
        "electronegativity": lambda el: el.X,
        "atomic_radius": lambda el: float(el.atomic_radius),
        "group": lambda el: float(el.group),
        "row": lambda el: float(el.row),
    }
    out: dict[str, float] = {}
    for name, get in props.items():
        vals = {e: get(Element(e)) for e in c}
        mean = sum(c[e] * vals[e] for e in c)
        var = sum(c[e] * (vals[e] - mean) ** 2 for e in c)
        out[f"{name}_mean"] = mean
        out[f"{name}_std"] = math.sqrt(var)
    return out
