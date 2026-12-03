"""Overlapping Allan deviation of rate data. Pure functions on arrays.

The estimator is equation (11) of NIST SP 1065 (W. J. Riley, Handbook of Frequency Stability
Analysis, 2008, section 5.2.4), applied to the integral of the rate:

    x_0 = 0,  x_k = period * (y_1 + ... + y_k)
    AVAR(m * period) = sum_{i}(x_{i+2m} - 2 x_{i+m} + x_i)^2 / (2 (N - 2m) (m * period)^2)

with N = n + 1 integrated points for n rate samples. ``docs/adr/0001-allan-deviation.md``
compares it with AllanTools.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from .load import FloatArray, IntArray

# Factors per decade of averaging time on the default grid.
FACTORS_PER_DECADE = 10
# The default grid stops where tau spans 1/10 of the record, so each value averages at least
# 10 non-overlapping tau intervals and its simple 1-sigma interval (NIST SP 1065, section
# 5.3.1: sigma / sqrt(N), N read as samples / m) is at most 1/sqrt(10), about 32 %.
MIN_AVERAGES = 10


@dataclass(frozen=True)
class AllanDeviation:
    """Allan deviation at ``taus_s``, with ``terms`` second differences behind each value.

    ``samples`` is the number of rate samples; ``simple_sigma`` is the relative simple 1-sigma
    interval ``1 / sqrt(N)`` of NIST SP 1065 section 5.3.1 for each value, with N read as the
    number of non-overlapping tau averages, ``samples / m`` (a conservative reading; the
    interval also depends on the noise type, see ``docs/analysis.md``).
    """

    period_s: float
    samples: int
    taus_s: FloatArray
    adev: FloatArray
    terms: IntArray

    @property
    def simple_sigma(self) -> FloatArray:
        factors = self.taus_s / self.period_s
        return np.sqrt(factors / self.samples)

    def at(self, tau_s: float) -> float | None:
        """Return the value at exactly ``tau_s`` (within 1e-9 s), or None if not computed."""

        matches = np.flatnonzero(np.abs(self.taus_s - tau_s) < 1e-9)
        return float(self.adev[matches[0]]) if matches.size else None


def default_factors(samples: int, period_s: float) -> list[int]:
    """Return log-spaced averaging factors from 1 to ``samples // MIN_AVERAGES``, plus 1 s.

    The largest factor is at least 1 and at most ``(samples - 1) // 2``, the largest the
    estimator allows. The factor for tau = 1 s is added when it is in range, so a white-noise
    density can be read at 1 s exactly.
    """

    largest = min(max(1, samples // MIN_AVERAGES), (samples - 1) // 2)
    if largest < 1:
        return []
    count = max(1, int(math.log10(largest) * FACTORS_PER_DECADE) + 1)
    grid = np.unique(np.rint(np.logspace(0, math.log10(largest), count)).astype(np.int64))
    factors = {int(factor) for factor in grid}
    one_second = round(1.0 / period_s)
    if one_second >= 1 and abs(one_second * period_s - 1.0) < 1e-9 and one_second <= largest:
        factors.add(one_second)
    return sorted(factors)


def overlapping_adev(
    rate: FloatArray, period_s: float, factors: Sequence[int] | None = None
) -> AllanDeviation:
    """Return the overlapping Allan deviation of evenly spaced ``rate`` samples.

    ``period_s`` is the sample spacing; ``factors`` are the averaging factors m (tau = m *
    period_s), each from 1 to ``(len(rate) - 1) // 2``; the default is :func:`default_factors`.
    Raises ValueError for a non-1-D array, a non-finite value, a bad period or a factor out of
    range.
    """

    if rate.ndim != 1:
        raise ValueError("rate must be a 1-D array")
    if not np.all(np.isfinite(rate)):
        raise ValueError("rate must hold finite values only")
    if not (math.isfinite(period_s) and period_s > 0):
        raise ValueError("period_s must be finite and positive")
    samples = int(rate.size)
    chosen = default_factors(samples, period_s) if factors is None else list(factors)
    largest = (samples - 1) // 2
    for factor in chosen:
        if not 1 <= factor <= largest:
            raise ValueError(f"factor {factor} is outside 1 to {largest} for {samples} samples")

    # Removing the mean first changes no second difference but keeps the running sum small.
    centred = rate - np.mean(rate) if samples else rate
    phase = np.concatenate(([0.0], np.cumsum(centred) * period_s))
    points = phase.size
    adev = np.empty(len(chosen))
    terms = np.empty(len(chosen), dtype=np.int64)
    for index, m in enumerate(chosen):
        second = phase[2 * m :] - 2.0 * phase[m : points - m] + phase[: points - 2 * m]
        tau = m * period_s
        adev[index] = math.sqrt(float(np.sum(second * second)) / (2.0 * second.size * tau * tau))
        terms[index] = second.size
    return AllanDeviation(
        period_s=period_s,
        samples=samples,
        taus_s=np.array(chosen, dtype=np.float64) * period_s,
        adev=adev,
        terms=terms,
    )


__all__ = ["AllanDeviation", "default_factors", "overlapping_adev"]
