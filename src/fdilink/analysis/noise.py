"""Static bias and noise per axis for a capture taken at rest. Pure functions on arrays."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .load import FloatArray


@dataclass(frozen=True)
class AxisNoise:
    """Mean (the bias at rest), standard deviation, and white-noise density of one axis.

    ``density`` is ``std * sqrt(period_s)`` in units per square-root hertz: for white noise
    sampled every ``period_s`` it equals the Allan deviation at 1 s (see docs/analysis.md).
    """

    mean: float
    std: float
    density: float


@dataclass(frozen=True)
class StaticNoise:
    """Per-axis results for ``samples`` samples spaced ``period_s`` apart."""

    samples: int
    period_s: float
    axes: tuple[AxisNoise, ...]


def static_noise(values: FloatArray, period_s: float) -> StaticNoise | None:
    """Return per-column mean, sample standard deviation and density; None below 2 samples.

    ``values`` has one row per sample and one column per axis.
    """

    if values.ndim != 2:
        raise ValueError("values must be a 2-D array (samples x axes)")
    if not (math.isfinite(period_s) and period_s > 0):
        raise ValueError("period_s must be finite and positive")
    samples = int(values.shape[0])
    if samples < 2:
        return None
    means = np.mean(values, axis=0)
    stds = np.std(values, axis=0, ddof=1)
    root = math.sqrt(period_s)
    axes = tuple(
        AxisNoise(mean=float(mean), std=float(std), density=float(std) * root)
        for mean, std in zip(means, stds, strict=True)
    )
    return StaticNoise(samples=samples, period_s=period_s, axes=axes)


__all__ = ["AxisNoise", "StaticNoise", "static_noise"]
