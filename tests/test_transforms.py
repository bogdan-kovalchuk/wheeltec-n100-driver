from __future__ import annotations

import math

import pytest

from fdilink import EulerAngles, EulerTransform, Quaternion


def test_euler_transform_applies_signs_and_offsets_without_clamping() -> None:
    transform = EulerTransform(
        roll_sign=-1,
        pitch_sign=1,
        heading_sign=-1,
        roll_offset_rad=0.25,
        pitch_offset_rad=-0.5,
        heading_offset_rad=4 * math.pi,
    )

    assert transform.apply(EulerAngles(1.0, 2.0, 3.0)) == EulerAngles(
        -0.75,
        1.5,
        4 * math.pi - 3.0,
    )


@pytest.mark.parametrize("sign", [0, 2, True, 1.0])
def test_euler_transform_rejects_invalid_signs(sign: object) -> None:
    with pytest.raises(ValueError, match="roll_sign"):
        EulerTransform(roll_sign=sign)  # type: ignore[arg-type]


@pytest.mark.parametrize("offset", [math.inf, -math.inf, math.nan])
def test_euler_transform_rejects_non_finite_offsets(offset: float) -> None:
    with pytest.raises(ValueError, match="heading_offset_rad"):
        EulerTransform(heading_offset_rad=offset)


def test_euler_transform_only_accepts_euler_angles() -> None:
    with pytest.raises(TypeError, match="EulerAngles"):
        EulerTransform().apply(Quaternion(1.0, 0.0, 0.0, 0.0))  # type: ignore[arg-type]


@pytest.mark.parametrize("offset", ["0.5", None, True, 1j])
def test_euler_transform_rejects_non_real_offsets(offset: object) -> None:
    with pytest.raises(TypeError, match="pitch_offset_rad"):
        EulerTransform(pitch_offset_rad=offset)  # type: ignore[arg-type]
