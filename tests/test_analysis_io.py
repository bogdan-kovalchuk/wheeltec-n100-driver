"""Loading, report writing and the ``analyze`` command, on temporary files."""

from __future__ import annotations

import json
import struct
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from fdilink import PacketId, build_frame, cli
from fdilink.analysis.load import Capture, load_capture
from fdilink.analysis.plots import heading_figure, intervals_figure
from fdilink.analysis.report import (
    REPORT_JSON,
    REPORT_MARKDOWN,
    NominalRateError,
    _jsonable,
    build_report,
    render_markdown,
    report_json,
    run_analysis,
)
from fdilink.capture import COLUMNS, CaptureCounts, CaptureFormatError, format_end_line

FIXTURE = Path(__file__).parent / "fixtures" / "n100_synthetic_stream.bin"
HEADER = "# fdilink-capture 1\n# source=test\n" + ",".join(COLUMNS) + "\n"


def imu_row(time_us: int, sequence: int, gyro_z: float = 0.0, host: str = "") -> str:
    values = ["0", "0", str(gyro_z), "0", "0", "9.8", "1", "2", "3", "25", "101000", "25"]
    return ",".join(["imu", host, str(time_us), str(sequence), *values] + [""] * 10)


def ahrs_row(time_us: int, sequence: int, heading: float = 0.0) -> str:
    values = ["0", "0", "0", "0", "0", str(heading), "1", "0", "0", "0"]
    return ",".join(["ahrs", "", str(time_us), str(sequence)] + [""] * 12 + values)


def write(tmp_path: Path, text: str) -> Path:
    path = tmp_path / "capture.csv"
    path.write_text(text, encoding="utf-8")
    return path


@pytest.fixture
def fixture_csv(tmp_path: Path) -> Path:
    output = tmp_path / "fixture.csv"
    assert cli.main(["decode", str(FIXTURE), "--csv", str(output)]) == 0
    return output


def test_load_reads_metadata_counts_and_both_sample_types(fixture_csv: Path) -> None:
    capture = load_capture(fixture_csv)

    assert capture.metadata["source"] == "file"
    assert capture.counts is not None and capture.counts.payload_checksum_errors == 1
    assert len(capture.imu) == 5 and len(capture.ahrs) == 3
    assert capture.imu.sequence.tolist() == [0, 2, 6, 8, 10]
    assert capture.sequence.tolist() == [0, 1, 2, 3, 5, 6, 8, 10]
    assert capture.imu.device_time_us.tolist() == [
        1_000_000,
        1_010_000,
        1_030_000,
        1_040_000,
        1_050_000,
    ]
    assert np.all(np.isnan(capture.imu.host_time_s))
    assert capture.ahrs.column("heading_rad")[0] == pytest.approx(0.8)
    assert capture.imu.values.shape == (5, 12)


def test_load_accepts_blank_lines_after_the_end_line(fixture_csv: Path) -> None:
    with fixture_csv.open("a", encoding="utf-8") as stream:
        stream.write("\n\n")

    assert load_capture(fixture_csv).counts is not None


def test_load_accepts_a_capture_without_end_line_or_rows(tmp_path: Path) -> None:
    capture = load_capture(write(tmp_path, HEADER))

    assert capture.counts is None
    assert len(capture.imu) == 0 and len(capture.ahrs) == 0
    assert capture.imu.values.shape == (0, 12)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("", "empty"),
        ("type,host_time_s\n", "first line"),
        ("# fdilink-capture 1\n# source=x\n", "no column row"),
        ("# fdilink-capture 1\ntype,host_time_s,device_time_us\n", "column row"),
        (HEADER + "imu,,1000,0\n" + imu_row(2000, 1) + "\n", "line 4: expected 26 cells"),
        (HEADER + imu_row(1000, 0).replace(",9.8,", ",nine,") + "\n", "line 4: accel_z"),
        (HEADER + imu_row(1000, 0).replace("imu,", "gps,", 1) + "\n", "unknown type"),
        (HEADER + imu_row(1000, 256) + "\n", "not a byte"),
        (HEADER + imu_row(1000, 0).replace(",1000,", ",1e3,") + "\n", "device_time_us"),
        (HEADER + imu_row(1000, 0, host="soon") + "\n", "host_time_s"),
        (HEADER + ahrs_row(1000, 0).replace(",1,0,0,0", ",,0,0,0") + "\n", "q1"),
        (HEADER + "# end imu_frames=1\n", "line 4: end line"),
        (HEADER + "# end imu_frames=1 imu_frames=2\n", "line 4: end line holds 'imu_frames' twice"),
        # str.isdigit() accepts the superscript two, int() does not.
        (HEADER + "# end imu_frames=\u00b2\n", "line 4: malformed end line item"),
        (HEADER + "# end imu_frames=" + "9" * 5000 + "\n", "line 4: malformed end line item"),
        # Longer than the csv module's field size limit (131 072 characters).
        (HEADER + "imu," + "1" * 140_000 + "\n", "line 4: not a CSV row"),
        ("# fdilink-capture 1\n" + "x" * 140_000 + "\n", "line 2: not a CSV row"),
        (HEADER + imu_row(1000, 0, gyro_z=1e300) + "\n", "line 4: gyro_z_rad_s .* float32"),
        (HEADER + imu_row(1000, 0) + "\n" + ahrs_row(2000, 1, heading=-1e39) + "\n", "line 5"),
        (HEADER + imu_row(1000, 0, host="inf") + "\n", "line 4: host_time_s is not finite"),
        (HEADER + imu_row(1000, 0, host="nan") + "\n", "line 4: host_time_s is not finite"),
        (HEADER + imu_row(2**64, 0) + "\n", "line 4: device_time_us .* outside"),
        (HEADER + imu_row(2**63, 0) + "\n", "line 4: device_time_us .* outside"),
        (HEADER + imu_row(-(2**63) - 1, 0) + "\n", "line 4: device_time_us .* outside"),
        # Too large even for float64, where Python would read infinity.
        (HEADER + imu_row(1000, 0).replace(",9.8,", ",1e400,") + "\n", "line 4: accel_z.*float32"),
        (HEADER + imu_row(1000, 0).replace(",9.8,", ",-1e400,") + "\n", "line 4: accel_z.*float32"),
        (HEADER.replace("mag_x_mg,mag_y_mg", "mag_y_mg,mag_x_mg"), "column row"),
        (HEADER.replace("q3,q4", "q4,q3"), "column row"),
        # A short row followed by an end line is an error, not a cut end of the file.
        (
            HEADER + "imu,,1000,0\n# end imu_frames=0 ahrs_frames=0 other_frames=0 "
            "rejected_candidates=0 header_checksum_errors=0 payload_checksum_errors=0 "
            "discarded_bytes=0 incomplete_bytes=0 dropped_samples=0\n",
            "line 4: expected 26 cells",
        ),
        # A complete last row with a bad value is not a cut row.
        (HEADER + imu_row(1000, 0).replace(",9.8,", ",nine,") + "\n\n", "line 4: accel_z"),
        (
            HEADER + "# end imu_frames=0 ahrs_frames=0 other_frames=0 rejected_candidates=0 "
            "header_checksum_errors=0 payload_checksum_errors=0 discarded_bytes=0 "
            "incomplete_bytes=0 dropped_samples=0\n" + imu_row(1000, 0) + "\n",
            "after the end line",
        ),
    ],
)
def test_load_rejects_malformed_captures(tmp_path: Path, text: str, message: str) -> None:
    with pytest.raises(CaptureFormatError, match=message):
        load_capture(write(tmp_path, text))


END_LINE = (
    "# end imu_frames=13 ahrs_frames=0 other_frames=0 rejected_candidates=0 "
    "header_checksum_errors=0 payload_checksum_errors=0 discarded_bytes=0 "
    "incomplete_bytes=0 dropped_samples=12"
)


# The last case still parses, but its last count may have lost digits.
@pytest.mark.parametrize("cut", ["# end ", "# end imu_frames=1 ahrs", END_LINE[:-1]])
def test_a_cut_end_line_counts_as_missing_and_the_rows_are_kept(tmp_path: Path, cut: str) -> None:
    capture = load_capture(write(tmp_path, HEADER + imu_row(1000, 0) + "\n" + cut))

    assert capture.counts is None
    assert capture.dropped_last_line == 5
    assert len(capture.imu) == 1
    text = render_markdown(build_report(capture, "cut.csv"), [])
    assert "end line: missing" in text
    assert "line 5 was incomplete and is left out" in text


def test_a_complete_end_line_is_read(tmp_path: Path) -> None:
    capture = load_capture(write(tmp_path, HEADER + imu_row(1000, 0) + "\n" + END_LINE + "\n"))

    assert capture.counts is not None and capture.counts.dropped_samples == 12
    assert capture.dropped_last_line is None


def test_rows_with_a_negative_device_time_are_left_out_and_reported(tmp_path: Path) -> None:
    rows = [imu_row(10_000 * index, index) for index in range(6)]
    rows[2] = imu_row(-5, 2)
    end = END_LINE.replace("imu_frames=13 ", "imu_frames=6 ").replace("samples=12", "samples=0")
    text = HEADER + "\n".join(rows) + "\n" + end + "\n"

    report = build_report(load_capture(write(tmp_path, text)), "negative.csv")

    assert (report.negative_time.rows, report.negative_time.first_line) == (1, 6)
    assert report.imu_integrity.samples == 5 and report.imu_integrity.missing_frames == 1
    assert report.imu_integrity.backward_steps == 0
    # The frame arrived: neither the sequence counter nor the queue has lost it.
    assert report.sequence.frames == 6 and report.sequence.missing_frames == 0
    assert report.sequence.clock_resets == 0
    markdown = render_markdown(report, [])
    assert "negative device time: 1 rows (first at line 6)" in markdown
    assert "still queued" not in markdown
    clean = build_report(load_capture(write(tmp_path, HEADER + rows[0] + "\n")), "clean.csv")
    assert "negative device time" not in render_markdown(clean, [])


@pytest.mark.parametrize(("bad", "missing"), [(0, 0), (2, 1), (5, 0)])
def test_the_report_says_where_a_negative_device_time_shows_as_missing(
    tmp_path: Path, bad: int, missing: int
) -> None:
    rows = [imu_row(-5 if index == bad else 10_000 * index, index) for index in range(6)]

    report = build_report(
        load_capture(write(tmp_path, HEADER + "\n".join(rows) + "\n")), "edge.csv"
    )

    assert report.negative_time.rows == 1
    assert report.imu_integrity.missing_frames == missing
    assert (
        "Between other rows of the same type they show as missing frames below, as its first or "
        "last row they do not"
    ) in render_markdown(report, [])


def test_a_negative_device_time_in_the_first_row_of_its_type_is_not_a_missing_frame(
    tmp_path: Path,
) -> None:
    rows = [ahrs_row(1000, 0), imu_row(-5, 1), ahrs_row(11_000, 2)]
    rows += [imu_row(12_000 + 10_000 * index, 3 + index) for index in range(3)]

    report = build_report(
        load_capture(write(tmp_path, HEADER + "\n".join(rows) + "\n")), "first.csv"
    )

    assert (report.imu_integrity.missing_frames, report.ahrs_integrity.missing_frames) == (0, 0)


def test_a_clock_reset_after_a_negative_device_time_is_found_at_its_row(tmp_path: Path) -> None:
    # Rows by sequence: 7, 8 (negative time), 9, then the restart at 0, 1.
    times = [(500_000, 7), (-5, 8), (520_000, 9), (0, 0), (10_000, 1)]
    rows = [imu_row(time, sequence) for time, sequence in times]

    report = build_report(
        load_capture(write(tmp_path, HEADER + "\n".join(rows) + "\n")), "reset.csv"
    )

    assert report.sequence.clock_resets == 1
    assert report.sequence.missing_frames == 0


def test_decode_to_csv_with_a_negative_device_time_can_be_analysed(tmp_path: Path) -> None:
    frames = b"".join(
        build_frame(PacketId.AHRS, struct.pack("<10fq", *[0.0] * 10, time), sequence=index)
        for index, time in enumerate([-5, 10_000, 20_000, 30_000])
    )
    source = tmp_path / "raw.bin"
    source.write_bytes(frames)
    output = tmp_path / "raw.csv"

    assert cli.main(["decode", str(source), "--csv", str(output)]) == 0
    assert cli.main(["analyze", str(output)]) == 0


def test_large_device_times_keep_every_microsecond(tmp_path: Path) -> None:
    # Near 2^62 us neighbouring times are equal once they are converted to float seconds.
    start = 2**62
    rows = [ahrs_row(start + 10 * index, index, heading=0.001 * index) for index in range(5)]
    capture = load_capture(write(tmp_path, HEADER + "\n".join(rows) + "\n"))

    report = build_report(capture, "late.csv")

    assert report.heading is not None
    assert report.heading.rate_rad_s == pytest.approx(0.001 / 10e-6, rel=1e-6)
    intervals = intervals_figure(capture, "late.csv")
    heading = heading_figure(report, capture)
    assert intervals is not None and heading is not None
    line = intervals.axes[0].get_lines()[0]
    np.testing.assert_allclose(line.get_xdata(), [1e-5, 2e-5, 3e-5, 4e-5])
    np.testing.assert_allclose(line.get_ydata(), [0.01] * 4)
    np.testing.assert_allclose(heading.axes[0].get_lines()[0].get_xdata()[-1], 4e-5)


def test_a_finite_row_is_used_when_no_interval_is_positive(tmp_path: Path) -> None:
    rows = [imu_row(1000, 0, gyro_z=float("nan")), imu_row(1000, 1)]

    report = build_report(
        load_capture(write(tmp_path, HEADER + "\n".join(rows) + "\n")), "equal.csv"
    )

    assert report.imu_integrity.nominal_period_s is None
    assert (report.imu_segment.start, report.imu_segment.stop) == (1, 2)


def test_load_reports_the_line_of_bytes_that_are_not_utf8(tmp_path: Path) -> None:
    path = tmp_path / "capture.csv"
    path.write_bytes(HEADER.encode() + imu_row(1000, 0).encode() + b"\n" + b"imu,\xff\n")

    with pytest.raises(CaptureFormatError, match="line 5: not UTF-8"):
        load_capture(path)


def test_load_keeps_nan_and_infinite_values_and_the_line_of_each_row(tmp_path: Path) -> None:
    rows = [imu_row(1000, 0, gyro_z=float("nan")), ahrs_row(1000, 1), imu_row(11000, 2)]
    text = HEADER + "\n".join(rows).replace(",9.8,", ",inf,", 1) + "\n"

    capture = load_capture(write(tmp_path, text))

    assert np.isnan(capture.imu.column("gyro_z_rad_s")[0])
    assert capture.imu.column("accel_z_m_s2")[0] == np.inf
    assert capture.imu.line.tolist() == [4, 6] and capture.ahrs.line.tolist() == [5]
    assert capture.sequence.tolist() == [0, 1, 2]


@pytest.mark.parametrize(
    "cut",
    [
        imu_row(11000, 1)[:40],
        "im",
        ahrs_row(11000, 1).rsplit(",", 1)[0] + ",",
        ahrs_row(11000, 1).rsplit(",", 1)[0] + ",-",
    ],
)
def test_load_drops_a_cut_last_row_when_the_end_line_is_missing(tmp_path: Path, cut: str) -> None:
    capture = load_capture(write(tmp_path, HEADER + imu_row(1000, 0) + "\n" + cut))

    assert capture.dropped_last_line == 5
    assert len(capture.imu) == 1 and len(capture.ahrs) == 0
    assert capture.sequence.tolist() == [0]


@pytest.mark.parametrize(
    "last", [ahrs_row(11000, 1)[:-1] + "0.39404", ahrs_row(11000, 1), imu_row(11000, 1)]
)
def test_a_last_row_without_its_line_feed_is_left_out(tmp_path: Path, last: str) -> None:
    # Every row here can be read, but nothing shows whether its last number is whole.
    text = HEADER + imu_row(1000, 0) + "\n" + last

    cut = load_capture(write(tmp_path, text))
    whole = load_capture(write(tmp_path, text + "\n"))

    assert cut.dropped_last_line == 5 and cut.sequence.tolist() == [0]
    assert len(cut.imu) == 1 and len(cut.ahrs) == 0
    assert whole.dropped_last_line is None and whole.sequence.tolist() == [0, 1]


AHRS_CELLS = ahrs_row(11000, 1).split(",")


@pytest.mark.parametrize(
    "row",
    [
        ",".join(AHRS_CELLS[:-1]),
        ",".join([*AHRS_CELLS[:-1], ""]),
        ",".join([*AHRS_CELLS[:-1], "-"]),
        "im",
    ],
)
def test_a_short_or_unreadable_last_row_with_its_line_feed_is_an_error(
    tmp_path: Path, row: str
) -> None:
    text = HEADER + imu_row(1000, 0) + "\n" + row

    # The line feed is written last, so only a row without it can have been cut.
    assert load_capture(write(tmp_path, text)).dropped_last_line == 5
    with pytest.raises(CaptureFormatError, match="line 5: "):
        load_capture(write(tmp_path, text + "\n"))


@pytest.mark.parametrize(
    ("row", "problem"),
    [
        ("gps,", "unknown type 'gps'"),
        ("ahrs,soon,", "host_time_s is not a number"),
        ("ahrs,,1.5,", "device_time_us is not an integer"),
        ("imu,,1000,300,", "sequence 300 is not a byte"),
        ("imu,,1000,1,0,nine,", "gyro_y_rad_s is not a number"),
        (",".join([*AHRS_CELLS[:-2], "bad", "-"]), "q3 is not a number"),
        (",".join([*AHRS_CELLS, "0"]), "expected 26 cells, got 27"),
    ],
)
def test_the_whole_cells_of_a_cut_last_row_are_checked(
    tmp_path: Path, row: str, problem: str
) -> None:
    with pytest.raises(CaptureFormatError, match=f"line 4: {problem}"):
        load_capture(write(tmp_path, HEADER + row))


@pytest.mark.parametrize("ending", ["\n", ""])
@pytest.mark.parametrize("time_us", [1000, -1000])
def test_the_float32_range_holds_for_every_row(tmp_path: Path, time_us: int, ending: str) -> None:
    largest = 3.4028235e38
    row = imu_row(time_us, 0, gyro_z=largest) + ending

    capture = load_capture(write(tmp_path, HEADER + row))
    assert capture.sequence.size == len(ending)
    if ending and time_us > 0:
        assert capture.imu.column("gyro_z_rad_s")[0] == np.finfo(np.float32).max
    for outside in ("3.4028236e38", "-1e39", "1e400"):
        with pytest.raises(CaptureFormatError, match="line 4: gyro_z_rad_s .* float32 range"):
            load_capture(write(tmp_path, HEADER + row.replace(str(largest), outside)))


@pytest.mark.parametrize("last", ['"0.5', '"0"5'])
def test_a_row_with_a_broken_quote_is_an_error(tmp_path: Path, last: str) -> None:
    row = ahrs_row(1000, 0).rsplit(",", 1)[0] + "," + last

    with pytest.raises(CaptureFormatError, match="line 4: not a CSV row"):
        load_capture(write(tmp_path, HEADER + row + "\n"))


@pytest.mark.parametrize(
    ("changed", "problem"),
    [
        ({"imu_frames": 1}, "1 IMU and 1 AHRS frames, but the file has 2 and 1 rows"),
        ({"ahrs_frames": 0}, "2 IMU and 0 AHRS frames, but the file has 2 and 1 rows"),
        ({"dropped_samples": 1}, "3 decoded samples, but 3 rows and 1 dropped samples"),
        ({"header_checksum_errors": 3}, "5 checksum errors, but 4 rejected candidates"),
        ({"discarded_bytes": 3}, "4 rejected candidates, but 3 discarded bytes"),
        ({}, None),
    ],
)
def test_an_end_line_that_contradicts_the_rows_is_an_error(
    tmp_path: Path, changed: dict[str, int], problem: str | None
) -> None:
    counts = CaptureCounts(
        imu_frames=2,
        ahrs_frames=1,
        other_frames=0,
        rejected_candidates=4,
        header_checksum_errors=2,
        payload_checksum_errors=2,
        discarded_bytes=4,
        incomplete_bytes=0,
        dropped_samples=0,
    )
    # A row with a negative device time is left out of the analysis but was decoded too.
    rows = [imu_row(1000, 0), imu_row(-5, 1), ahrs_row(1000, 2)]
    end = format_end_line(replace(counts, **changed))
    path = write(tmp_path, HEADER + "\n".join([*rows, end]) + "\n")

    if problem is None:
        assert load_capture(path).counts == counts
    else:
        with pytest.raises(CaptureFormatError, match=f"line 7: the end line gives {problem}"):
            load_capture(path)


def test_a_bad_value_inside_a_last_row_without_a_line_feed_is_an_error(tmp_path: Path) -> None:
    row = imu_row(1000, 0).replace(",9.8,", ",nine,")

    with pytest.raises(CaptureFormatError, match="line 4: accel_z"):
        load_capture(write(tmp_path, HEADER + row))


def test_report_names_the_dropped_last_row(tmp_path: Path) -> None:
    capture = load_capture(write(tmp_path, HEADER + imu_row(1000, 0) + "\nimu,0.5,2"))

    report = build_report(capture, "cut.csv")

    assert report.dropped_last_line == 5
    assert json.loads(report_json(report))["dropped_last_line"] == 5
    assert "line 5 was incomplete and is left out" in render_markdown(report, [])
    complete = build_report(load_capture(write(tmp_path, HEADER)), "whole.csv")
    assert "incomplete" not in render_markdown(complete, [])


def capture_at(
    tmp_path: Path, imu_us: list[int], ahrs_us: list[int] | None = None
) -> tuple[Path, Capture]:
    rows = [(time, 0, imu_row(time, 0)) for time in imu_us]
    rows += [(time, 1, ahrs_row(time, 0)) for time in ahrs_us or []]
    text = HEADER + "\n".join(row for _time, _kind, row in sorted(rows)) + "\n"
    path = write(tmp_path, text)
    return path, load_capture(path)


@pytest.mark.parametrize(
    ("step_us", "rate"), [(2_500, 100.0), (10_000, 125.0), (10_000, 160.0), (10_000, 70.0)]
)
def test_a_rate_that_does_not_fit_the_timestamps_is_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], step_us: int, rate: float
) -> None:
    path, _capture = capture_at(tmp_path, [step_us * index for index in range(200)])

    assert cli.main(["analyze", str(path), "--rate", str(rate)]) == 1

    err = capsys.readouterr().err
    assert err.startswith(f"Error: the given rate of {rate:g} Hz")
    assert "does not fit the IMU device timestamps" in err
    assert not (tmp_path / "capture-report").exists()


@pytest.mark.parametrize(
    ("rate", "fits"), [(104.9, True), (105.1, False), (95.1, True), (94.9, False)]
)
def test_a_given_rate_may_be_five_percent_off(tmp_path: Path, rate: float, fits: bool) -> None:
    # Exact 10 ms steps, so there is no allowance for jitter.
    _path, capture = capture_at(tmp_path, [10_000 * index for index in range(200)])

    if fits:
        report = build_report(capture, "rate.csv", nominal_rate_hz=rate)
        assert report.imu_spacing is not None and report.imu_spacing.uniform
    else:
        with pytest.raises(NominalRateError, match="does not fit the IMU"):
            build_report(capture, "rate.csv", nominal_rate_hz=rate)


@pytest.mark.parametrize(("intervals", "fits"), [(100, True), (196, False)])
def test_the_rate_check_allows_three_standard_errors_of_jitter(
    tmp_path: Path, intervals: int, fits: bool
) -> None:
    # Steps of 9 and 13 ms: mean 11 ms, std 2 ms, so 1 ms off the period of 10 ms. Allowed are
    # 0.5 ms and 3 x 2 ms / sqrt(n): 1.1 ms for 100 intervals, 0.93 ms for 196.
    steps = [9_000, 13_000] * (intervals // 2)
    _path, capture = capture_at(tmp_path, [0, *np.cumsum(steps).tolist()])

    if fits:
        assert build_report(capture, "jitter.csv", nominal_rate_hz=100.0).gyro_allan is not None
    else:
        with pytest.raises(NominalRateError, match="does not fit the IMU"):
            build_report(capture, "jitter.csv", nominal_rate_hz=100.0)


@pytest.mark.parametrize(
    "steps", [[1] * 49 + [2] + [3] * 50, [2] * 50 + [3] * 50], ids=["some regular", "all gaps"]
)
def test_the_true_rate_fits_when_the_middle_intervals_are_different_gaps(
    tmp_path: Path, steps: list[int]
) -> None:
    # The two middle intervals are 20 and 30 ms. Their mean, 2.5 periods, is not an interval.
    _path, capture = capture_at(tmp_path, [0, *(10_000 * np.cumsum(steps)).tolist()])

    report = build_report(capture, "lossy.csv", nominal_rate_hz=100.0)

    assert report.imu_integrity.missing_frames == sum(steps) - len(steps)
    with pytest.raises(NominalRateError, match="does not fit the IMU"):
        build_report(capture, "lossy.csv", nominal_rate_hz=130.0)


def test_one_odd_interval_does_not_decide_the_rate_check(tmp_path: Path) -> None:
    # Every interval is a gap; the shortest, 1.6 periods, is no whole number of periods.
    _path, capture = capture_at(tmp_path, [0, *np.cumsum([16_000] + [20_000] * 9).tolist()])

    report = build_report(capture, "odd.csv", nominal_rate_hz=100.0)

    assert report.imu_integrity.gaps == 10


def test_a_rate_that_fits_the_imu_but_not_the_ahrs_is_an_error(tmp_path: Path) -> None:
    imu = [10_000 * index for index in range(100)]
    ahrs = [8_000 * index for index in range(100)]
    _path, capture = capture_at(tmp_path, imu, ahrs)

    with pytest.raises(NominalRateError, match="does not fit the AHRS device timestamps"):
        build_report(capture, "ahrs.csv", nominal_rate_hz=100.0)


@pytest.mark.parametrize("rate", ["1e30", "1e-320", "2000000"])
def test_an_extreme_rate_is_an_error_not_a_crash(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], rate: str
) -> None:
    path, _capture = capture_at(tmp_path, [0, 10_000, 30_000])

    assert cli.main(["analyze", str(path), "--rate", rate]) == 1

    assert capsys.readouterr().err.startswith("Error: nominal_rate_hz must be positive")


def test_a_rate_that_fits_one_packet_type_only_gives_a_warning(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    imu = [10_000 * index for index in range(40)]
    path, _capture = capture_at(tmp_path, imu, imu[::2])

    assert cli.main(["analyze", str(path), "--rate", "100"]) == 0

    warning = "Warning: Most AHRS intervals are longer than the given period"
    assert warning in capsys.readouterr().out
    text = (tmp_path / "capture-report" / REPORT_MARKDOWN).read_text(encoding="utf-8")
    assert "**Warning:** Most AHRS intervals" in text
    assert "Most IMU intervals" not in text


def test_a_rate_fits_timestamps_rounded_to_milliseconds(tmp_path: Path) -> None:
    # 400 Hz with 2 ms and 3 ms steps: the median is not the period, the given rate is right.
    times = [index * 5 // 2 * 1000 for index in range(200)]
    _path, capture = capture_at(tmp_path, times)

    given = build_report(capture, "ms.csv", nominal_rate_hz=400.0)
    estimated = build_report(capture, "ms.csv")

    assert given.imu_spacing is not None and given.imu_spacing.uniform
    assert given.imu_spacing.rms_deviation == pytest.approx(0.2)
    assert given.gyro_allan is not None
    assert estimated.gyro_allan is None


def test_unevenly_spaced_samples_give_no_allan_deviation_or_density(tmp_path: Path) -> None:
    # Steps of 5.1 ms and 14.9 ms pass the gap filter at a period of 10 ms.
    times = [10_000 * (index // 2) * 2 + 5_100 * (index % 2) for index in range(200)]
    _path, capture = capture_at(tmp_path, times)

    report = build_report(capture, "uneven.csv", nominal_rate_hz=100.0)

    assert report.imu_integrity.gaps == 0 and report.imu_segment.samples == 200
    assert report.imu_spacing is not None and not report.imu_spacing.uniform
    assert report.imu_spacing.rms_deviation == pytest.approx(0.49)
    assert report.gyro_allan is None and report.accel_allan is None
    assert json.loads(report_json(report))["gyro_noise"]["axes"][0]["density"] is None
    text = render_markdown(report, [])
    assert "**Warning:** Allan deviation and noise density are left out" in text
    assert "| accel z (m/s^2) | 9.8 | 0 | n/a |" in text


@pytest.mark.parametrize(("offset_us", "uniform"), [(2_400, True), (2_600, False)])
def test_the_spacing_limit_is_a_quarter_of_the_period(
    tmp_path: Path, offset_us: int, uniform: bool
) -> None:
    # Steps of 10 ms minus and plus the offset: exact mean, rms deviation of 24 % or 26 %.
    times = [20_000 * (index // 2) + (10_000 - offset_us) * (index % 2) for index in range(201)]
    _path, capture = capture_at(tmp_path, times)

    report = build_report(capture, "spacing.csv", nominal_rate_hz=100.0)

    assert report.imu_spacing is not None
    assert report.imu_spacing.rms_deviation == pytest.approx(offset_us / 10_000)
    assert report.imu_spacing.uniform is uniform
    assert (report.gyro_allan is not None) is uniform


def test_a_mean_interval_off_the_period_gives_no_allan_deviation(tmp_path: Path) -> None:
    # 11 steps of 10 ms and 9 of 12 ms: the median (10 ms) is the period, the mean is 10.9 ms.
    steps = ([10_000] * 11 + [12_000] * 9) * 10
    _path, capture = capture_at(tmp_path, [0, *np.cumsum(steps).tolist()])

    report = build_report(capture, "mean.csv")

    assert report.imu_integrity.nominal_period_s == pytest.approx(0.01)
    assert report.imu_spacing is not None and not report.imu_spacing.uniform
    assert report.imu_spacing.mean_interval_s == pytest.approx(0.0109)
    # The rms deviation alone, 0.2 x sqrt(9 / 20), is well below its limit.
    assert report.imu_spacing.rms_deviation == pytest.approx(0.2 * (9 / 20) ** 0.5)
    assert report.gyro_allan is None


def test_report_does_not_count_a_device_reset_as_lost_frames(tmp_path: Path) -> None:
    before = [(5_000_000 + 10_000 * index, 90 + index) for index in range(11)]
    after = [(10_000 * index, index) for index in range(10)]
    rows = [imu_row(time, sequence) for time, sequence in before + after]
    capture = load_capture(write(tmp_path, HEADER + "\n".join(rows) + "\n"))

    report = build_report(capture, "reset.csv")

    assert report.sequence.missing_frames == 0
    assert report.sequence.clock_resets == 1
    assert "Device clock resets: 1" in render_markdown(report, [])


@pytest.mark.parametrize("middle", [ahrs_row(1000, 0), imu_row(-5, 0), ahrs_row(5_000_100, 101)])
def test_a_reset_between_rows_of_both_types_is_not_counted_as_lost_frames(
    tmp_path: Path, middle: str
) -> None:
    # Only the IMU clock goes backward, over the row between: 100 to 0 is no loss of 155 frames.
    last = 0 if middle == ahrs_row(5_000_100, 101) else 1
    rows = [imu_row(5_000_000, 100), middle, imu_row(2000, last)]

    report = build_report(
        load_capture(write(tmp_path, HEADER + "\n".join(rows) + "\n")), "reset.csv"
    )

    assert (report.sequence.missing_frames, report.sequence.clock_resets) == (0, 1)


def test_report_names_decoded_samples_that_were_still_queued_at_the_stop(tmp_path: Path) -> None:
    end = (
        "# end imu_frames=9 ahrs_frames=3 other_frames=0 rejected_candidates=0 "
        "header_checksum_errors=0 payload_checksum_errors=0 discarded_bytes=0 "
        "incomplete_bytes=0 dropped_samples={}\n"
    )
    text = HEADER + imu_row(1000, 0) + "\n" + ahrs_row(1000, 1) + "\n" + end

    queued = build_report(load_capture(write(tmp_path, text.format(4))), "queued.csv")
    dropped = build_report(load_capture(write(tmp_path, text.format(10))), "dropped.csv")

    # 12 decoded, 2 rows, 4 dropped: 6 queued. With 10 dropped nothing is left.
    assert "decoded but not written: 6 samples" in render_markdown(queued, [])
    assert "decoded but not written" not in render_markdown(dropped, [])


def test_report_from_the_fixture_has_exact_integrity_numbers(fixture_csv: Path) -> None:
    report = build_report(load_capture(fixture_csv), "fixture.csv")

    assert report.imu_integrity.samples == 5
    assert report.imu_integrity.missing_frames == 1  # frame 4 (bad payload CRC)
    assert report.ahrs_integrity.missing_frames == 0  # later AHRS losses are at the end
    assert report.sequence.missing_frames == 3  # sequences 4, 7 and 9
    assert report.imu_segment.samples == 3
    assert report.gyro_allan is not None and report.gyro_allan[0].taus_s.tolist() == [0.01]
    assert report.heading is not None
    assert report.heading.rate_rad_s == pytest.approx(0.5, rel=1e-6)  # the fixture's turn rate


def test_report_with_a_single_sample_marks_every_estimate_as_not_available(
    tmp_path: Path,
) -> None:
    capture = load_capture(write(tmp_path, HEADER + imu_row(1000, 0) + "\n"))

    report = build_report(capture, "one.csv")

    assert report.gyro_noise is None and report.gyro_allan is None and report.heading is None
    text = render_markdown(report, [])
    assert "| gyro | n/a | n/a | n/a |" in text
    assert "Not computed" in text
    assert "end line: missing" in text
    assert "## Plots" not in text


def test_report_with_a_given_rate_and_every_interval_a_gap(tmp_path: Path) -> None:
    rows = [imu_row(20_000 * index, (2 * index) % 256) for index in range(20)]
    capture = load_capture(write(tmp_path, HEADER + "\n".join(rows) + "\n"))

    report = build_report(capture, "gaps.csv", nominal_rate_hz=100.0)

    assert report.imu_integrity.missing_frames == 19
    assert report.imu_integrity.period_source == "given"
    assert report.imu_segment.samples == 1
    assert report.gyro_noise is None and report.gyro_allan is None
    assert report.sequence.missing_frames == 19
    with pytest.raises(ValueError, match="nominal_rate_hz"):
        build_report(capture, "gaps.csv", nominal_rate_hz=0.0)


def test_report_with_non_monotonic_timestamps_uses_the_longest_ordered_run(
    tmp_path: Path,
) -> None:
    times = [0, 10_000, 20_000, 5_000, 15_000, 25_000, 35_000, 45_000]
    rows = [imu_row(time, index) for index, time in enumerate(times)]
    capture = load_capture(write(tmp_path, HEADER + "\n".join(rows) + "\n"))

    report = build_report(capture, "jump.csv")

    assert report.imu_integrity.backward_steps == 1
    assert (report.imu_segment.start, report.imu_segment.stop) == (3, 8)


def test_report_json_is_valid_and_writes_null_for_nan(fixture_csv: Path) -> None:
    report = build_report(load_capture(fixture_csv), "fixture.csv")

    data = json.loads(report_json(report))

    assert data["imu_integrity"]["missing_frames"] == 1
    assert data["counts"]["rejected_candidates"] == 6
    assert data["gyro_allan"][0]["taus_s"] == [0.01]
    assert data["imu_integrity"]["host_intervals"] is None
    assert "NaN" not in report_json(report)


def test_json_conversion_turns_non_finite_floats_into_null() -> None:
    converted = _jsonable({"a": float("nan"), "b": [float("inf"), 1.5], "c": np.array([2.0])})

    assert converted == {"a": None, "b": [None, 1.5], "c": [2.0]}


def test_load_skips_blank_lines_and_reads_host_times(tmp_path: Path) -> None:
    rows = [imu_row(0, 0, host="0.001000"), "", imu_row(10_000, 1, host="0.012000"), ""]
    capture = load_capture(write(tmp_path, HEADER + "\n".join(rows) + "\n\n"))

    assert capture.imu.host_time_s.tolist() == [0.001, 0.012]
    assert capture.counts is None


def test_intervals_plot_shows_host_times_and_skips_a_type_with_one_sample(
    tmp_path: Path,
) -> None:
    rows = [imu_row(10_000 * index, index, host=f"{0.0101 * index:.6f}") for index in range(5)]
    rows.append(ahrs_row(0, 5))
    capture_path = write(tmp_path, HEADER + "\n".join(rows) + "\n")
    output = tmp_path / "report"

    run_analysis(capture_path, output)

    assert (output / "intervals.png").is_file()
    assert not (output / "heading.png").exists()
    data = json.loads((output / REPORT_JSON).read_text(encoding="utf-8"))
    assert data["imu_integrity"]["host_intervals"]["mean_s"] == pytest.approx(0.0101)
    assert data["ahrs_integrity"]["samples"] == 1


def test_run_analysis_writes_report_json_and_plots_repeatably(
    fixture_csv: Path, tmp_path: Path
) -> None:
    first = tmp_path / "first"
    second = tmp_path / "second"

    lines = run_analysis(fixture_csv, first)
    run_analysis(fixture_csv, second)

    names = sorted(path.name for path in first.iterdir())
    assert names == ["allan.png", "heading.png", "intervals.png", REPORT_JSON, REPORT_MARKDOWN]
    for name in names:
        assert (first / name).read_bytes() == (second / name).read_bytes(), name
    assert (first / "allan.png").read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
    assert lines[0] == "IMU: 5 received, 1 missing, 1 gaps. AHRS: 3 received, 0 missing, 0 gaps."
    markdown = (first / REPORT_MARKDOWN).read_text(encoding="utf-8")
    assert "![allan.png](allan.png)" in markdown
    assert "1 payload CRC16 failures (candidates with a valid header, length and end" in markdown
    # The cut frame and the frame with a wrong end marker.
    assert "and 2 other rejections" in markdown


def test_run_analysis_removes_the_plots_of_an_earlier_capture(
    tmp_path: Path, fixture_csv: Path
) -> None:
    output = tmp_path / "report"
    run_analysis(fixture_csv, output)
    (output / "notes.png").write_bytes(b"not a file of the report")

    run_analysis(write(tmp_path, HEADER), output)

    assert sorted(path.name for path in output.iterdir()) == [
        "notes.png",
        REPORT_JSON,
        REPORT_MARKDOWN,
    ]


def test_run_analysis_writes_no_plot_without_data(tmp_path: Path) -> None:
    output = tmp_path / "report"

    run_analysis(write(tmp_path, HEADER), output)

    assert sorted(path.name for path in output.iterdir()) == [REPORT_JSON, REPORT_MARKDOWN]


def test_cli_analyze_writes_next_to_the_capture_by_default(
    fixture_csv: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["analyze", str(fixture_csv), "--rate", "100"]) == 0

    report_dir = fixture_csv.with_name("fixture-report")
    assert (report_dir / REPORT_MARKDOWN).is_file()
    out = capsys.readouterr().out
    assert out.splitlines()[0].startswith("IMU: 5 received, 1 missing")
    assert "Nominal period source: IMU given, AHRS given." in (
        report_dir / REPORT_MARKDOWN
    ).read_text("utf-8")


def test_cli_analyze_reports_a_malformed_capture(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert cli.main(["analyze", str(write(tmp_path, "nonsense\n"))]) == 1

    assert capsys.readouterr().err.startswith("Error: first line must be")


@pytest.mark.parametrize("rate", ["0", "-1", "nan", "fast"])
def test_cli_analyze_rejects_a_bad_rate(rate: str, capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["analyze", "capture.csv", "--rate", rate])

    assert exit_info.value.code == 2
    assert "positive number" in capsys.readouterr().err


def test_cli_analyze_without_the_extra_explains_how_to_install_it(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    # A None entry in sys.modules makes the import fail as if NumPy were missing.
    monkeypatch.setitem(sys.modules, "fdilink.analysis.report", None)

    assert cli.main(["analyze", str(tmp_path / "capture.csv")]) == 1

    err = capsys.readouterr().err
    # The package is not on PyPI, so the hint names only the source-checkout command.
    assert 'python -m pip install ".[analysis]"' in err
    assert "wheeltec-n100-driver[" not in err


def test_cli_analyze_refuses_a_report_that_would_overwrite_the_capture(
    fixture_csv: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    capture = fixture_csv.with_name("report.json")
    capture.write_bytes(fixture_csv.read_bytes())

    assert cli.main(["analyze", str(capture), "--output-dir", str(capture.parent)]) == 1

    assert capture.read_bytes() == fixture_csv.read_bytes()
    assert "would overwrite the capture" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["report.json", "allan.png"])
@pytest.mark.parametrize("kind", ["hard link", "symbolic link"])
def test_cli_analyze_refuses_a_report_file_that_is_a_link_to_the_capture(
    fixture_csv: Path, capsys: pytest.CaptureFixture[str], name: str, kind: str
) -> None:
    before = fixture_csv.read_bytes()
    output = fixture_csv.with_name("out")
    output.mkdir()
    try:
        if kind == "hard link":
            (output / name).hardlink_to(fixture_csv)
        else:
            (output / name).symlink_to(fixture_csv)
    except OSError:
        pytest.skip(f"this account or file system cannot create a {kind}")

    assert cli.main(["analyze", str(fixture_csv), "--output-dir", str(output)]) == 1

    assert fixture_csv.read_bytes() == before
    assert "would overwrite the capture" in capsys.readouterr().err
    assert [path.name for path in output.iterdir()] == [name]


def test_cli_analyze_without_matplotlib_explains_how_to_install_it(
    fixture_csv: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    # NumPy is there, matplotlib is not: a None entry makes its import fail.
    monkeypatch.delitem(sys.modules, "fdilink.analysis.plots", raising=False)
    monkeypatch.setitem(sys.modules, "matplotlib.figure", None)

    assert cli.main(["analyze", str(fixture_csv)]) == 1

    assert 'python -m pip install ".[analysis]"' in capsys.readouterr().err
    assert not fixture_csv.with_name("fixture-report").exists()


def test_driver_and_cli_import_without_numpy_or_matplotlib() -> None:
    code = (
        "import sys, fdilink, fdilink.cli, fdilink.capture, fdilink.record\n"
        "loaded = [name for name in ('numpy', 'matplotlib') if name in sys.modules]\n"
        "print(','.join(loaded))\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], check=True, capture_output=True, text=True
    )

    assert result.stdout.strip() == ""
