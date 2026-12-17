"""Small-data experiment planner.

HTE datasets are small (tens to hundreds of verified points per library),
so the default model is a Gaussian process, with expected improvement (EI)
to pick the next compositions. Batch suggestions are spread out with a
minimum composition distance so one batch does not pile onto one spot.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product

import numpy as np
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel


def simplex_grid(n_elements: int, step: float = 0.01) -> np.ndarray:
    """All compositions on a grid with the given step that sum to 1."""
    n = round(1 / step)
    pts = [c for c in product(range(n + 1), repeat=n_elements - 1) if sum(c) <= n]
    grid = np.array([[*c, n - sum(c)] for c in pts], float) / n
    return grid


@dataclass
class Suggestion:
    composition: dict[str, float]
    predicted_mV: float
    std_mV: float
    expected_improvement_mV: float


class GPPlanner:
    """GP on composition (optionally plus descriptors) -> overpotential (minimise)."""

    def __init__(self, xi_mV: float = 2.0, random_state: int = 0):
        self.xi = xi_mV
        kernel = (ConstantKernel(1.0) * Matern(length_scale=0.2, nu=2.5)
                  + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-8, 1e1)))
        self.gp = GaussianProcessRegressor(kernel=kernel, normalize_y=True,
                                           n_restarts_optimizer=3,
                                           random_state=random_state)
        self.y_best: float | None = None

    def fit(self, X: np.ndarray, y_mV: np.ndarray,
            extra_noise: np.ndarray | None = None) -> GPPlanner:
        """Fit the GP. `extra_noise` adds per-point noise (normalised units),
        so lower-confidence (WARN) records count for less."""
        if extra_noise is not None:
            self.gp.set_params(alpha=1e-10 + np.asarray(extra_noise, float))
        self.gp.fit(X, y_mV)
        self.y_best = float(np.min(self.predict(X)[0]))  # incumbent: best predicted, not noisy max
        return self

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        mu, sd = self.gp.predict(X, return_std=True)
        return mu, np.maximum(sd, 1e-9)

    def expected_improvement(self, X: np.ndarray) -> np.ndarray:
        mu, sd = self.predict(X)
        imp = self.y_best - mu - self.xi
        z = imp / sd
        return imp * norm.cdf(z) + sd * norm.pdf(z)

    def predicted_optimum(self, candidates: np.ndarray, elements: list[str]) -> Suggestion:
        """Composition with the lowest predicted overpotential (pure exploitation)."""
        mu, sd = self.predict(candidates)
        i = int(np.argmin(mu))
        return Suggestion({e: round(float(v), 4)
                           for e, v in zip(elements, candidates[i], strict=True)},
                          float(mu[i]), float(sd[i]), 0.0)

    def suggest(self, candidates: np.ndarray, elements: list[str], n: int = 5,
                exclude: np.ndarray | None = None, min_distance: float = 0.03,
                ei_floor_mV: float = 0.5, kappa: float = 2.0
                ) -> tuple[list[Suggestion], str]:
        """Pick n spread-out candidates.

        Uses expected improvement. If the best EI is below `ei_floor_mV`, the
        model expects no meaningful gain anywhere, and EI degenerates into
        chasing the most uncertain corner; then fall back to a lower
        confidence bound (mu - kappa*sd), which refines around promising,
        still-uncertain compositions. Returns (suggestions, acquisition used).
        """
        ei = self.expected_improvement(candidates)
        mu, sd = self.predict(candidates)
        if ei.max() >= ei_floor_mV:
            score, acq = ei, "expected improvement"
        else:
            score, acq = -(mu - kappa * sd), f"lower confidence bound (kappa={kappa})"
        taken: list[np.ndarray] = [] if exclude is None else list(exclude)
        out: list[Suggestion] = []
        for idx in np.argsort(-score):
            x = candidates[idx]
            if taken and min(np.linalg.norm(x - t) for t in taken) < min_distance:
                continue
            taken.append(x)
            out.append(Suggestion(
                {e: round(float(v), 4) for e, v in zip(elements, x, strict=True)},
                float(mu[idx]), float(sd[idx]), float(ei[idx])))
            if len(out) == n:
                break
        return out, acq
