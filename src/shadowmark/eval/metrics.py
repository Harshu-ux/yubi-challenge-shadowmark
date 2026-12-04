"""Scoring rules."""
from __future__ import annotations

import numpy as np
from scipy.stats import norm


def crps_gaussian(y: np.ndarray, mu: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """Closed-form CRPS of N(mu, sigma^2) at y (lower is better; same units as y)."""
    z = (y - mu) / sigma
    return sigma * (z * (2 * norm.cdf(z) - 1) + 2 * norm.pdf(z) - 1 / np.sqrt(np.pi))


def mae(a: np.ndarray) -> float:
    return float(np.mean(np.abs(a))) if a.size else float("nan")


def binom_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a coverage proportion."""
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (float(c - h), float(c + h))
