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


_PROPERTIES = {
    "electronegativity": lambda el: el.X,
    "atomic_radius": lambda el: float(el.atomic_radius),
    "group": lambda el: float(el.group),
    "row": lambda el: float(el.row),
    "atomic_mass": lambda el: float(el.atomic_mass),
    "mendeleev_no": lambda el: float(el.mendeleev_no),
}
DEFAULT_PROPERTIES = ("electronegativity", "atomic_radius", "group", "row")
# the Matminer "mean" features used in the OCx24 paper (Abed et al. 2024)
OCX24_PROPERTIES = ("electronegativity", "row", "group", "atomic_mass", "atomic_radius",
                    "mendeleev_no")


def elemental_features(comp: Composition, properties: tuple[str, ...] = DEFAULT_PROPERTIES,
                       spread: bool = True) -> dict[str, float]:
    """Composition-weighted mean (and, with `spread`, standard deviation) of
    elemental properties."""
    try:
        from pymatgen.core import Element
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError("install the 'elemental' extra: pip install -e '.[elemental]'") from exc

    c = comp.normalized().fractions
    out: dict[str, float] = {}
    for name in properties:
        get = _PROPERTIES[name]
        vals = {e: get(Element(e)) for e in c}
        mean = sum(c[e] * vals[e] for e in c)
        out[f"{name}_mean"] = mean
        if spread:
            var = sum(c[e] * (vals[e] - mean) ** 2 for e in c)
            out[f"{name}_std"] = math.sqrt(var)
    return out
