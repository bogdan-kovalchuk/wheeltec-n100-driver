"""Transforms for decoded N100 Euler angles."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

from .models import EulerAngles

AxisSign = Literal[-1, 1]


@dataclass(frozen=True, slots=True)
class EulerTransform:
    """Apply sign changes and radian offsets to Euler angles."""

    roll_sign: AxisSign = 1
    pitch_sign: AxisSign = 1
    heading_sign: AxisSign = 1
    roll_offset_rad: float = 0.0
    pitch_offset_rad: float = 0.0
    heading_offset_rad: float = 0.0

    def __post_init__(self) -> None:
        self._validate_sign("roll_sign", self.roll_sign)
        self._validate_sign("pitch_sign", self.pitch_sign)
        self._validate_sign("heading_sign", self.heading_sign)
        self._validate_offset("roll_offset_rad", self.roll_offset_rad)
        self._validate_offset("pitch_offset_rad", self.pitch_offset_rad)
        self._validate_offset("heading_offset_rad", self.heading_offset_rad)

    def apply(self, angles: EulerAngles) -> EulerAngles:
        """Return transformed Euler angles without wrapping or clamping."""

        if not isinstance(angles, EulerAngles):
            raise TypeError("angles must be EulerAngles")
        return EulerAngles(
            roll=angles.roll * self.roll_sign + self.roll_offset_rad,
            pitch=angles.pitch * self.pitch_sign + self.pitch_offset_rad,
            heading=angles.heading * self.heading_sign + self.heading_offset_rad,
        )

    @staticmethod
    def _validate_sign(name: str, value: int) -> None:
        if isinstance(value, bool) or not isinstance(value, int) or value not in (-1, 1):
            raise ValueError(f"{name} must be -1 or 1")

    @staticmethod
    def _validate_offset(name: str, value: float) -> None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise TypeError(f"{name} must be a real number")
        if not math.isfinite(value):
            raise ValueError(f"{name} must be finite")


__all__ = ["AxisSign", "EulerTransform"]
