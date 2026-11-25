from __future__ import annotations

import io
import math
import struct

import pytest
from hypothesis import example, given
from hypothesis import strategies as st

from fdilink import AhrsSample, EulerAngles, ImuSample, Quaternion, Vector3
from fdilink.capture import (
    COLUMNS,
    CaptureCounts,
    CaptureFormatError,
    CaptureWriter,
    format_end_line,
    parse_end_line,
    parse_metadata_line,
    read_preamble,
)

COUNTS = CaptureCounts(5, 3, 1, 6, 3, 1, 160, 30, 2)


def float32(value: float) -> float:
    return float(struct.unpack("<f", struct.pack("<f", value))[0])


def test_writer_writes_format_line_metadata_columns_rows_and_end_line() -> None:
    stream = io.StringIO()
    writer = CaptureWriter(stream, {"driver_version": "0.1.0", "port": "COM7"})
    gyro = Vector3(float32(0.1), float32(-0.2), float32(1 / 3))
    imu = ImuSample(gyro, gyro, gyro, float32(24.5), 101_325.0, float32(24.1), 1_000, 7, None)
    ahrs = AhrsSample(
        gyro,
        EulerAngles(float32(0.01), float32(-0.02), float32(3.0)),
        Quaternion(1.0, 0.0, 0.0, 0.0),
        2_000,
        8,
        None,
    )

    writer.write_sample(imu, 0.5)
    writer.write_sample(ahrs, None)
    writer.finish(COUNTS)

    lines = stream.getvalue().splitlines()
    assert lines[:4] == [
        "# fdilink-capture 1",
        "# driver_version=0.1.0",
        "# port=COM7",
        ",".join(COLUMNS),
    ]
    imu_cells = lines[4].split(",")
    ahrs_cells = lines[5].split(",")
    assert len(imu_cells) == len(ahrs_cells) == len(COLUMNS)
    assert imu_cells[:4] == ["imu", "0.500000", "1000", "7"]
    assert [float32(float(cell)) for cell in imu_cells[4:7]] == [gyro.x, gyro.y, gyro.z]
    assert imu_cells[16:] == [""] * 10
    assert ahrs_cells[:4] == ["ahrs", "", "2000", "8"]
    assert ahrs_cells[4:16] == [""] * 12
    # Nine significant digits give back the exact float32 value when read as float32.
    assert float32(float(ahrs_cells[21])) == float32(3.0)
    assert float32(float(ahrs_cells[19])) == float32(0.01)
    assert float32(float(imu_cells[6])) == float32(1 / 3)
    # Six digits would not be enough for this value.
    assert float32(float(f"{float32(1 / 3):.6g}")) != float32(1 / 3)
    assert lines[6] == format_end_line(COUNTS)
    assert (writer.imu_rows, writer.ahrs_rows) == (1, 1)


@given(st.integers(0, 2**32 - 1))
# 14.334887504577637 and 1017.0379638671875 need all nine digits.
@example(struct.unpack("<I", struct.pack("<f", 14.334887504577637))[0])
@example(struct.unpack("<I", struct.pack("<f", 1017.0379638671875))[0])
def test_every_float32_survives_the_text_of_the_capture(bits: int) -> None:
    value = struct.unpack("<f", struct.pack("<I", bits))[0]
    stream = io.StringIO()
    vector = Vector3(value, 0.0, 0.0)
    writer = CaptureWriter(stream, {})

    writer.write_sample(ImuSample(vector, vector, vector, 0.0, 0.0, 0.0, 0, 0), None)

    read = float32(float(stream.getvalue().splitlines()[-1].split(",")[4]))
    # The text of a NaN keeps neither its sign nor its payload.
    assert read == value or (math.isnan(read) and math.isnan(value))


def test_finish_is_written_once_and_ends_writing() -> None:
    stream = io.StringIO()
    writer = CaptureWriter(stream, {})
    writer.finish(COUNTS)
    writer.finish(CaptureCounts(0, 0, 0, 0, 0, 0, 0, 0, 0))

    assert stream.getvalue().count("# end ") == 1
    vector = Vector3(0.0, 0.0, 0.0)
    with pytest.raises(RuntimeError, match="finished"):
        writer.write_sample(ImuSample(vector, vector, vector, 0.0, 0.0, 0.0, 0, 0), None)


@pytest.mark.parametrize(
    "metadata", [{"": "x"}, {"bad key": "x"}, {"port": "COM7\n# injected"}, {"a": "x\ry"}]
)
def test_writer_rejects_metadata_that_would_break_the_header(metadata: dict[str, str]) -> None:
    with pytest.raises(ValueError, match="metadata"):
        CaptureWriter(io.StringIO(), metadata)


def test_end_line_round_trip() -> None:
    assert parse_end_line(format_end_line(COUNTS)) == COUNTS


@pytest.mark.parametrize(
    "line",
    [
        "# ending imu_frames=1",
        "# end imu_frames",
        "# end imu_frames=-1",
        "# end imu_frames=x",
        "# end imu_frames=1",
        format_end_line(COUNTS) + " extra=1",
    ],
)
def test_malformed_end_lines_are_rejected(line: str) -> None:
    with pytest.raises(CaptureFormatError):
        parse_end_line(line)


def test_preamble_returns_metadata_and_keeps_equals_signs_in_values() -> None:
    lines = ["# fdilink-capture 1", "# source=file", "# note=a=b"]
    assert read_preamble(lines) == {"source": "file", "note": "a=b"}


@pytest.mark.parametrize(
    ("lines", "message"),
    [
        ([], "empty"),
        (["# fdilink-capture 2"], "first line"),
        (["type,host_time_s"], "first line"),
        (["# fdilink-capture 1", "# no equals sign"], "metadata"),
        (["# fdilink-capture 1", "#source=file"], "metadata"),
    ],
)
def test_bad_preambles_are_rejected(lines: list[str], message: str) -> None:
    with pytest.raises(CaptureFormatError, match=message):
        read_preamble(lines)


def test_parse_metadata_line_splits_at_the_first_equals_sign() -> None:
    assert parse_metadata_line("# host_time=seconds = s") == ("host_time", "seconds = s")
