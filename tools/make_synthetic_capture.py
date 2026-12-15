"""Write a long synthetic N100 byte stream for trying ``fdilink analyze`` without a sensor.

The output is synthetic: frames built with this package's codec from random numbers, not a
device capture. It needs the analysis extra (NumPy). Run from the repository root:

    python tools/make_synthetic_capture.py --output synthetic.bin
    fdilink decode synthetic.bin --csv synthetic.csv
    fdilink analyze synthetic.csv --output-dir synthetic-report

The sensor sits still. Each IMU and AHRS frame pair shares one device timestamp. The gyro has a
constant bias, white noise of a set density and a slow bias random walk; the accelerometer has
a bias and white noise; the AHRS heading drifts at a set rate. Three runs of frames are left
out, as if lost on the link; the sequence counter still advances for them. NumPy's PCG64
generator with a fixed seed makes the output repeatable for one NumPy version; another NumPy
version may give different bytes.
"""

from __future__ import annotations

import argparse
import math
import struct
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from fdilink import PacketId, build_frame

SEED = 20261220
# Synthetic settings only; none of them is a property of a real N100.
RATE_HZ = 100
DURATION_S = 1800
START_TIMESTAMP_US = 5_000_000
GYRO_BIAS_RAD_S = (0.002, -0.001, 0.0005)
GYRO_DENSITY_RAD_S_RT_HZ = 0.0015
GYRO_BIAS_WALK_RAD_S_RT_S = 5e-5
ACCEL_BIAS_M_S2 = (0.05, -0.03, 0.02)
ACCEL_DENSITY_M_S2_RT_HZ = 0.0008
STANDARD_GRAVITY_M_S2 = 9.80665
MAG_FIELD_MG = (180.0, -170.0, 400.0)
MAG_NOISE_MG = 2.0
HEADING_START_RAD = 1.2
HEADING_DRIFT_RAD_S = 2e-5
HEADING_NOISE_RAD = 0.001
# Lost runs as (first time step, number of steps); both packet types are lost together.
LOST_RUNS = ((3_000, 1), (6_000, 5), (170_000, 50))


def _white(rng: np.random.Generator, density: float, count: int) -> np.ndarray:
    # White noise of density N sampled every T seconds has a standard deviation of N / sqrt(T).
    return rng.normal(0.0, density * math.sqrt(RATE_HZ), size=(count, 3))


def build_stream(rng: np.random.Generator) -> list[bytes]:
    """Return the frames of the stream in order."""

    steps = RATE_HZ * DURATION_S
    period_s = 1.0 / RATE_HZ
    walk = np.cumsum(
        rng.normal(0.0, GYRO_BIAS_WALK_RAD_S_RT_S * math.sqrt(period_s), size=(steps, 3)), axis=0
    )
    gyro = np.asarray(GYRO_BIAS_RAD_S) + walk + _white(rng, GYRO_DENSITY_RAD_S_RT_HZ, steps)
    accel = (
        np.asarray(ACCEL_BIAS_M_S2)
        + np.array([0.0, 0.0, STANDARD_GRAVITY_M_S2])
        + _white(rng, ACCEL_DENSITY_M_S2_RT_HZ, steps)
    )
    mag = np.asarray(MAG_FIELD_MG) + rng.normal(0.0, MAG_NOISE_MG, size=(steps, 3))
    time_s = np.arange(steps) * period_s
    heading = HEADING_START_RAD + HEADING_DRIFT_RAD_S * time_s
    heading = heading + rng.normal(0.0, HEADING_NOISE_RAD, size=steps)
    lost = np.zeros(steps, dtype=bool)
    for first, count in LOST_RUNS:
        lost[first : first + count] = True

    frames: list[bytes] = []
    sequence = 0
    for step in range(steps):
        timestamp_us = START_TIMESTAMP_US + step * 1_000_000 // RATE_HZ
        half = heading[step] / 2
        imu = struct.pack(
            "<12fq", *gyro[step], *accel[step], *mag[step], 25.0, 101_000.0, 25.0, timestamp_us
        )
        ahrs = struct.pack(
            "<10fq",
            *gyro[step],
            0.0,
            0.0,
            heading[step],
            math.cos(half),
            0.0,
            0.0,
            math.sin(half),
            timestamp_us,
        )
        for packet_id, payload in ((PacketId.IMU, imu), (PacketId.AHRS, ahrs)):
            if not lost[step]:
                frames.append(build_frame(packet_id, payload, sequence=sequence))
            sequence = (sequence + 1) % 256
    return frames


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, required=True, help="file to write")
    args = parser.parse_args(argv)
    frames = build_stream(np.random.default_rng(SEED))
    with args.output.open("wb") as stream:
        for frame in frames:
            stream.write(frame)
    print(f"Wrote {len(frames)} synthetic frames to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
