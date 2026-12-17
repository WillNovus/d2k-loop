"""Data model for one point on a materials library (ML).

Kept deliberately close to how high-throughput labs describe their data:
a library holds many measurement areas, each with a composition, raw
measurements, derived metrics, computed descriptors and provenance. Field
names are plain so the records can later be mapped onto a NOMAD Oasis schema.
"""

from __future__ import annotations

from pydantic import BaseModel, Field


class Composition(BaseModel):
    """Atomic fractions by element, e.g. {"Ni": 0.85, "Fe": 0.13, "V": 0.02}.

    Fractions are stored as measured (e.g. from EDX or XRF). They are NOT
    silently renormalised: a sum far from 1 is a data-quality signal, and
    the verification layer reports it.
    """

    fractions: dict[str, float]

    @property
    def elements(self) -> list[str]:
        return sorted(self.fractions)

    @property
    def total(self) -> float:
        return float(sum(self.fractions.values()))

    def normalized(self) -> Composition:
        t = self.total
        return Composition(fractions={k: v / t for k, v in self.fractions.items()})

    def vector(self, elements: list[str]) -> list[float]:
        return [self.fractions.get(e, 0.0) for e in elements]

    def distance(self, other: Composition) -> float:
        """Total-variation distance between the normalized compositions:
        0 = identical, 1 = no element in common."""
        a, b = self.normalized().fractions, other.normalized().fractions
        return 0.5 * sum(abs(a.get(e, 0.0) - b.get(e, 0.0)) for e in set(a) | set(b))


class LSVCurve(BaseModel):
    """Linear sweep voltammogram from one measurement area.

    Potentials are vs RHE in volts; current density in mA/cm^2
    (geometric area). Anodic currents are positive.
    """

    potential_V_RHE: list[float]
    current_mA_cm2: list[float]
    ir_corrected: bool = False
    resistance_ohm: float | None = None
    contact_area_cm2: float | None = None


class LibraryPoint(BaseModel):
    point_id: str
    library_id: str
    composition: Composition
    x_mm: float | None = None
    y_mm: float | None = None
    lsv: LSVCurve | None = None
    metrics: dict[str, float] = Field(default_factory=dict)      # e.g. eta10_mV
    descriptors: dict[str, float] = Field(default_factory=dict)  # computed features
    provenance: dict[str, str] = Field(default_factory=dict)     # where each value came from
