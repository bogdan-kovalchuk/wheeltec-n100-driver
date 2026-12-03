"""Heading drift of a capture taken at rest. Pure functions on arrays."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .load import FloatArray

SECONDS_PER_HOUR = 3600


@dataclass(frozen=True)
class HeadingDrift:
    """Least-squares straight line through the unwrapped heading over time.

    ``rate_rad_s`` is the slope (``rate_deg_h`` the same in degrees per hour) and
    ``rate_std_rad_s`` its standard error from the residuals, valid for residuals that are not
    correlated in time (a filtered heading usually is, and the true error is then larger);
    ``change_rad`` is the fitted change over ``duration_s``.
    """

    samples: int
    duration_s: float
    rate_rad_s: float
    rate_deg_h: float
    rate_std_rad_s: float
    change_rad: float
    residual_std_rad: float


def heading_drift(time_s: FloatArray, heading_rad: FloatArray) -> HeadingDrift | None:
    """Fit heading against time; None below 3 samples or for a zero time span.

    The heading is unwrapped first, so a crossing of +-pi is not a jump of 2 pi.
    """

    if time_s.shape != heading_rad.shape or time_s.ndim != 1:
        raise ValueError("time_s and heading_rad must be 1-D arrays of the same length")
    samples = int(time_s.size)
    if samples < 3:
        return None
    centred = time_s - np.mean(time_s)
    spread = float(np.sum(centred * centred))
    if spread == 0.0:
        return None
    unwrapped = np.unwrap(heading_rad)
    slope = float(np.sum(centred * (unwrapped - np.mean(unwrapped)))) / spread
    residuals = unwrapped - np.mean(unwrapped) - slope * centred
    residual_std = math.sqrt(float(np.sum(residuals * residuals)) / (samples - 2))
    duration = float(time_s[-1] - time_s[0])
    return HeadingDrift(
        samples=samples,
        duration_s=duration,
        rate_rad_s=slope,
        rate_deg_h=math.degrees(slope) * SECONDS_PER_HOUR,
        rate_std_rad_s=residual_std / math.sqrt(spread),
        change_rad=slope * duration,
        residual_std_rad=residual_std,
    )


__all__ = ["HeadingDrift", "heading_drift"]
