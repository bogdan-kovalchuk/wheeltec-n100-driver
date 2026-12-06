"""Report wiring and rendering on a synthetic capture with known, distinct properties.

The capture is written as text the way ``CaptureWriter`` writes it (float32 values with nine
significant digits), so the loader reads back exactly the arrays that the test keeps. Every
expected value is computed here from those arrays, independently of the report code.
"""

from __future__ import annotations

import json
import math
import zlib
from pathlib import Path

import numpy as np
import pytest

from fdilink import cli
from fdilink.analysis.allan import overlapping_adev
from fdilink.analysis.load import load_capture
from fdilink.analysis.plots import heading_figure, intervals_figure, write_plots
from fdilink.analysis.report import build_report, render_markdown, report_json
from fdilink.capture import COLUMNS

SEED = 20261220
PERIOD_US = 10_000
PERIOD_S = PERIOD_US / 1e6
SAMPLES = 2_000
GYRO_BIAS = (0.002, -0.001, 0.0005)
GYRO_STD = (0.01, 0.02, 0.03)
ACCEL_BIAS = (0.1, -0.2, 9.8)
ACCEL_STD = (0.05, 0.06, 0.07)
DRIFT_RAD_S = 1e-3
HEADING_NOISE_RAD = 0.001
HEADER = "# fdilink-capture 1\n# source=test\n" + ",".join(COLUMNS) + "\n"


def cells(values: np.ndarray) -> list[str]:
    return [f"{float(value):.9g}" for value in values]


def synthetic_capture(tmp_path: Path) -> tuple[Path, dict[str, np.ndarray]]:
    rng = np.random.default_rng(SEED)
    gyro = (np.array(GYRO_BIAS) + rng.normal(0, 1, (SAMPLES, 3)) * GYRO_STD).astype(np.float32)
    accel = (np.array(ACCEL_BIAS) + rng.normal(0, 1, (SAMPLES, 3)) * ACCEL_STD).astype(np.float32)
    time_s = np.arange(SAMPLES) * PERIOD_S
    heading = (0.3 + DRIFT_RAD_S * time_s + rng.normal(0, HEADING_NOISE_RAD, SAMPLES)).astype(
        np.float32
    )
    rows = []
    for index in range(SAMPLES):
        device = str(1_000_000 + index * PERIOD_US)
        imu_values = [*cells(gyro[index]), *cells(accel[index]), "1", "2", "3", "25", "1e5", "0"]
        ahrs_values = ["0"] * 5 + cells(heading[index : index + 1]) + ["1", "0", "0", "0"]
        rows.append(",".join(["imu", "", device, str((2 * index) % 256), *imu_values] + [""] * 10))
        rows.append(
            ",".join(["ahrs", "", device, str((2 * index + 1) % 256)] + [""] * 12 + ahrs_values)
        )
    path = tmp_path / "synthetic.csv"
    path.write_text(HEADER + "\n".join(rows) + "\n", encoding="utf-8")
    arrays = {
        "gyro": gyro.astype(np.float64),
        "accel": accel.astype(np.float64),
        "heading": heading.astype(np.float64),
        "time_s": time_s,
    }
    return path, arrays


@pytest.fixture
def synthetic(tmp_path: Path) -> tuple[Path, dict[str, np.ndarray]]:
    return synthetic_capture(tmp_path)


def test_report_json_holds_the_noise_of_the_right_columns(
    synthetic: tuple[Path, dict[str, np.ndarray]],
) -> None:
    path, arrays = synthetic

    data = json.loads(report_json(build_report(load_capture(path), path.name)))

    for name, sensor, std in (
        ("gyro", "gyro_noise", GYRO_STD),
        ("accel", "accel_noise", ACCEL_STD),
    ):
        expected = arrays[name]
        assert data[sensor]["samples"] == SAMPLES
        for axis in range(3):
            values = data[sensor]["axes"][axis]
            assert values["mean"] == pytest.approx(np.mean(expected[:, axis]), rel=1e-12)
            sample_std = float(np.std(expected[:, axis], ddof=1))
            assert values["std"] == pytest.approx(sample_std, rel=1e-12)
            assert values["density"] == pytest.approx(sample_std * math.sqrt(PERIOD_S), rel=1e-12)
            # The set noise, 3 relative standard errors of a sample std: 3 / sqrt(2 (n - 1)).
            assert values["std"] == pytest.approx(std[axis], rel=3 / math.sqrt(2 * (SAMPLES - 1)))


def test_report_json_holds_the_allan_values_and_their_summary(
    synthetic: tuple[Path, dict[str, np.ndarray]],
) -> None:
    path, arrays = synthetic

    data = json.loads(report_json(build_report(load_capture(path), path.name)))

    for name in ("gyro", "accel"):
        for axis in range(3):
            curve = overlapping_adev(arrays[name][:, axis], PERIOD_S)
            assert data[f"{name}_allan"][axis]["adev"] == pytest.approx(curve.adev, rel=1e-12)
            summary = data[f"{name}_allan_summary"][axis]
            low = int(np.argmin(curve.adev))
            assert summary["adev_at_1s"] == pytest.approx(curve.adev[curve.taus_s == 1.0][0])
            assert summary["tau_at_minimum_s"] == pytest.approx(curve.taus_s[low])
            assert summary["minimum_adev"] == pytest.approx(np.min(curve.adev), rel=1e-12)
            assert summary["minimum_simple_sigma"] == pytest.approx(
                math.sqrt(curve.taus_s[low] / PERIOD_S / SAMPLES)
            )
            # The grid stops at one tenth of the segment: 200 factors of 10 ms.
            assert summary["largest_tau_s"] == pytest.approx(2.0)


def test_report_json_holds_heading_drift_in_deg_per_hour_and_the_segment_durations(
    synthetic: tuple[Path, dict[str, np.ndarray]],
) -> None:
    path, arrays = synthetic

    report = build_report(load_capture(path), path.name)
    data = json.loads(report_json(report))

    duration = (SAMPLES - 1) * PERIOD_S
    assert data["imu_segment"] == {
        "start": 0,
        "stop": SAMPLES,
        "samples": SAMPLES,
        "duration_s": pytest.approx(duration),
    }
    assert data["ahrs_segment"]["duration_s"] == pytest.approx(duration)
    heading = data["heading"]
    slope = np.polyfit(arrays["time_s"], arrays["heading"], 1)[0]
    assert heading["rate_rad_s"] == pytest.approx(slope, rel=1e-9)
    assert heading["rate_deg_h"] == pytest.approx(math.degrees(slope) * 3600, rel=1e-12)
    assert heading["duration_s"] == pytest.approx(duration)
    # The set drift, within 4 standard errors of the slope.
    assert heading["rate_rad_s"] == pytest.approx(DRIFT_RAD_S, abs=4 * heading["rate_std_rad_s"])
    text = render_markdown(report, [])
    assert f"({heading['rate_deg_h']:.4g} deg/h)" in text
    assert "standard error assumes residuals that are not correlated in time" in text
    assert f"{SAMPLES} samples, {duration:.6g} s." in text
    gyro_x = data["gyro_allan_summary"][0]
    assert (
        f"| gyro (rad/s) x | {gyro_x['adev_at_1s']:.4g} | {gyro_x['tau_at_minimum_s']:.4g} | "
        f"{gyro_x['minimum_adev']:.4g} |"
    ) in text


def test_rows_with_nan_or_infinite_values_are_left_out_and_counted(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    rows = []
    for index in range(30):
        gyro_x = "nan" if index == 10 else f"{0.001 * (index % 3):.9g}"
        accel_y = "-inf" if index == 25 else "0"
        values = [gyro_x, "0", "0", "0", accel_y, "9.8", "nan", "0", "0", "25", "inf", "0"]
        rows.append(",".join(["imu", "", str(PERIOD_US * index), str(index), *values] + [""] * 10))
    for index in range(10):
        heading = "nan" if index == 3 else f"{0.001 * index:.9g}"
        ahrs_values = ["0", "0", "0", "0", "0", heading, "1", "0", "0", "0"]
        time = str(PERIOD_US * index)
        rows.append(",".join(["ahrs", "", time, str(30 + index)] + [""] * 12 + ahrs_values))
    path = tmp_path / "nan.csv"
    path.write_text(HEADER + "\n".join(rows) + "\n", encoding="utf-8")

    report = build_report(load_capture(path), path.name)

    # Header lines 1 to 3; IMU row i is on line 4 + i and AHRS row j on line 34 + j.
    assert (report.imu_non_finite.rows, report.imu_non_finite.first_line) == (2, 14)
    assert (report.ahrs_non_finite.rows, report.ahrs_non_finite.first_line) == (1, 37)
    assert (report.imu_segment.start, report.imu_segment.stop) == (11, 25)
    assert (report.ahrs_segment.start, report.ahrs_segment.stop) == (4, 10)
    assert report.imu_integrity.samples == 30 and report.imu_integrity.missing_frames == 0
    assert report.gyro_noise is not None and report.accel_noise is not None
    assert all(math.isfinite(axis.std) for axis in report.gyro_noise.axes)
    assert report.heading is not None and report.heading.rate_rad_s == pytest.approx(0.1)
    text = render_markdown(report, [])
    assert "IMU 2 (first at line 14)" in text and "AHRS 1 (first at line 37)" in text
    assert "| nan |" not in text and "slope nan" not in text
    assert cli.main(["analyze", str(path)]) == 0
    assert "IMU: 30 received" in capsys.readouterr().out


def test_report_without_non_finite_rows_says_nothing_about_them(
    synthetic: tuple[Path, dict[str, np.ndarray]],
) -> None:
    path, _arrays = synthetic

    report = build_report(load_capture(path), path.name)

    assert report.imu_non_finite.rows == 0 and report.imu_non_finite.first_line is None
    assert "NaN or infinite" not in render_markdown(report, [])


def test_report_text_for_an_ahrs_only_capture(tmp_path: Path) -> None:
    rows = []
    for index in range(5):
        values = ["0", "0", "0", "0", "0", "0.5", "1", "0", "0", "0"]
        rows.append(",".join(["ahrs", "", str(PERIOD_US * index), str(index)] + [""] * 12 + values))
    path = tmp_path / "ahrs.csv"
    path.write_text(HEADER + "\n".join(rows) + "\n", encoding="utf-8")

    text = render_markdown(build_report(load_capture(path), path.name), [])

    assert "Nominal period source: IMU not available, AHRS median device interval." in text
    assert "longest gap-free IMU segment: none." in text
    assert "rows 0 to 4 of the AHRS samples, 5 samples" in text
    assert "rows 0 to -1" not in text
    assert "bench question" in text
    assert "counts every frame the device sends" not in text


def png_chunk_types(data: bytes) -> list[bytes]:
    assert data[:8] == b"\x89PNG\r\n\x1a\n"
    types, offset = [], 8
    while offset < len(data):
        length = int.from_bytes(data[offset : offset + 4], "big")
        kind = data[offset + 4 : offset + 8]
        body = data[offset + 8 : offset + 8 + length]
        crc = int.from_bytes(data[offset + 8 + length : offset + 12 + length], "big")
        assert zlib.crc32(kind + body) == crc
        types.append(kind)
        offset += 12 + length
    return types


def test_plots_carry_no_text_chunks(
    synthetic: tuple[Path, dict[str, np.ndarray]], tmp_path: Path
) -> None:
    path, _arrays = synthetic
    capture = load_capture(path)
    output = tmp_path / "plots"
    output.mkdir()

    written = write_plots(build_report(capture, path.name), capture, output)

    assert sorted(item.name for item in written) == ["allan.png", "heading.png", "intervals.png"]
    for item in written:
        types = png_chunk_types(item.read_bytes())
        assert types[0] == b"IHDR" and types[-1] == b"IEND"
        assert not {b"tEXt", b"iTXt", b"zTXt", b"tIME"} & set(types), item.name


@pytest.mark.parametrize(
    ("imu_missing", "ahrs_missing", "drawn"),
    [
        ([], [0, 1, 2, 3], ["IMU host"]),
        # One row without a host time is enough to leave the type out.
        ([1], [], ["AHRS host"]),
    ],
)
def test_intervals_figure_draws_host_intervals_only_when_every_host_time_is_known(
    tmp_path: Path, imu_missing: list[int], ahrs_missing: list[int], drawn: list[str]
) -> None:
    rows = []
    for index in range(4):
        device, host = str(PERIOD_US * index), f"{0.012 * index:.6f}"
        imu_host = "" if index in imu_missing else host
        ahrs_host = "" if index in ahrs_missing else host
        rows.append(",".join(["imu", imu_host, device, "0"] + ["0"] * 12 + [""] * 10))
        rows.append(",".join(["ahrs", ahrs_host, device, "1"] + [""] * 12 + ["0"] * 10))
    path = tmp_path / "host.csv"
    path.write_text(HEADER + "\n".join(rows) + "\n", encoding="utf-8")

    figure = intervals_figure(load_capture(path), "host.csv")

    assert figure is not None
    lines = {line.get_label(): line for line in figure.axes[0].get_lines()}
    assert sorted(lines) == sorted(["AHRS device", "IMU device", *drawn])
    np.testing.assert_allclose(lines[drawn[0]].get_ydata(), [12.0, 12.0, 12.0])
    np.testing.assert_allclose(lines["IMU device"].get_ydata(), [10.0, 10.0, 10.0])


def test_heading_figure_draws_the_fitted_line_with_the_report_slope(
    synthetic: tuple[Path, dict[str, np.ndarray]],
) -> None:
    path, _arrays = synthetic
    capture = load_capture(path)
    report = build_report(capture, path.name)
    assert report.heading is not None

    figure = heading_figure(report, capture)

    assert figure is not None
    fit = next(line for line in figure.axes[0].get_lines() if line.get_label().startswith("fit"))
    x, y = np.asarray(fit.get_xdata()), np.asarray(fit.get_ydata())
    assert x[0] == 0.0 and x[-1] == pytest.approx((SAMPLES - 1) * PERIOD_S)
    slope_deg_s = (y[-1] - y[0]) / (x[-1] - x[0])
    assert slope_deg_s == pytest.approx(math.degrees(report.heading.rate_rad_s), rel=1e-9)


def test_report_counts_non_finite_heading_rows_of_an_ahrs_only_capture(tmp_path: Path) -> None:
    rows = []
    for index in range(7):
        heading = "inf" if index == 2 else "0.5"
        values = ["0", "0", "0", "0", "0", heading, "1", "0", "0", "0"]
        rows.append(",".join(["ahrs", "", str(PERIOD_US * index), str(index)] + [""] * 12 + values))
    path = tmp_path / "ahrs.csv"
    path.write_text(HEADER + "\n".join(rows) + "\n", encoding="utf-8")

    report = build_report(load_capture(path), path.name)

    assert (report.ahrs_segment.start, report.ahrs_segment.stop) == (3, 7)
    assert "IMU 0, AHRS 1 (first at line 6)." in render_markdown(report, [])
