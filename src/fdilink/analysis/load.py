"""Load a capture CSV (see ``fdilink.capture``) into NumPy arrays."""

from __future__ import annotations

import csv
import math
from array import array
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import numpy.typing as npt

from ..capture import (
    AHRS_COLUMNS,
    COLUMNS,
    COMMON_COLUMNS,
    END_LINE_PREFIX,
    IMU_COLUMNS,
    CaptureCounts,
    CaptureFormatError,
    parse_end_line,
    read_preamble,
)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]

_IMU_SLICE = slice(len(COMMON_COLUMNS), len(COMMON_COLUMNS) + len(IMU_COLUMNS))
_AHRS_SLICE = slice(_IMU_SLICE.stop, len(COLUMNS))
# The payload timestamp is a signed int64 in microseconds since power-on. A negative value can
# arrive but cannot be such a time; leaving it out keeps every difference inside int64.
_DEVICE_TIME_LIMIT = 2**63
# Halfway between the largest float32 and the next power of two: from here on, rounding to float32
# gives infinity.
_FLOAT32_LIMIT = 2.0**128 - 2.0**103


def _no_lines() -> IntArray:
    return np.empty(0, dtype=np.int64)


@dataclass(frozen=True)
class SampleSeries:
    """Samples of one packet type, in file order.

    ``host_time_s`` is NaN where the capture has no host time. ``values`` has one column per
    name in ``columns`` (units in the names, see ``docs/analysis.md``); a value may be NaN or
    infinite, as a float32 on the wire can be. ``line`` is the file line of each row.
    """

    host_time_s: FloatArray
    device_time_us: IntArray
    sequence: IntArray
    columns: tuple[str, ...]
    values: FloatArray
    line: IntArray

    def __len__(self) -> int:
        return int(self.device_time_us.shape[0])

    def column(self, name: str) -> FloatArray:
        """Return one value column by name."""

        return self.values[:, self.columns.index(name)]


@dataclass(frozen=True)
class Capture:
    """A loaded capture: metadata, end-line counts (None if missing) and samples.

    ``dropped_last_line`` is the line number of an incomplete last row or end line that was left
    out because the file was cut, for example by a power loss. ``negative_time_lines`` are the
    lines of the rows with a negative device time: they are left out of ``imu`` and ``ahrs``, and
    their sequence bytes stay in ``sequence``, because the frames did arrive.
    """

    metadata: dict[str, str]
    counts: CaptureCounts | None
    imu: SampleSeries
    ahrs: SampleSeries
    sequence: IntArray
    """Sequence bytes of all rows in file order (IMU and AHRS share the device counter)."""
    dropped_last_line: int | None = None
    negative_time_lines: IntArray = field(default_factory=_no_lines)


class _Columns:
    """Column-wise buffers; 8 bytes per value instead of a Python object per cell."""

    def __init__(self, width: int) -> None:
        self.host = array("d")
        self.device = array("q")
        self.sequence = array("q")
        self.line = array("q")
        self.values = [array("d") for _ in range(width)]

    def append(self, line: int, host: float, device: int, seq: int, values: list[float]) -> None:
        self.line.append(line)
        self.host.append(host)
        self.device.append(device)
        self.sequence.append(seq)
        for column, value in zip(self.values, values, strict=True):
            column.append(value)

    def series(self, columns: tuple[str, ...]) -> SampleSeries:
        rows = len(self.device)
        values = np.empty((rows, len(columns)), dtype=np.float64)
        for index, column in enumerate(self.values):
            # The values were float32 on the wire and are written with nine significant
            # digits; rounding through float32 restores the transmitted value exactly.
            if rows:
                values[:, index] = np.frombuffer(column, dtype=np.float64).astype(np.float32)
        return SampleSeries(
            host_time_s=np.array(self.host, dtype=np.float64),
            device_time_us=np.array(self.device, dtype=np.int64),
            sequence=np.array(self.sequence, dtype=np.int64),
            columns=columns,
            values=values,
            line=np.array(self.line, dtype=np.int64),
        )


def _number(text: str, line: int, name: str) -> float:
    try:
        value = float(text)
    except ValueError:
        raise CaptureFormatError(f"line {line}: {name} is not a number: {text!r}") from None
    if abs(value) >= _FLOAT32_LIMIT and "inf" not in text.lower():
        # A literal such as 1e39 or 1e400 would become infinite; only a written infinity is one.
        raise CaptureFormatError(f"line {line}: {name} value {text!r} is outside the float32 range")
    return value


def _integer(text: str, line: int, name: str) -> int:
    try:
        return int(text)
    except ValueError:
        raise CaptureFormatError(f"line {line}: {name} is not an integer: {text!r}") from None


def _lines(path: Path) -> Iterator[tuple[str, bool]]:
    """Yield each line without its line ending, and whether it had one."""

    # Read bytes and decode line by line, so a byte that is not UTF-8 gets its line number.
    with path.open("rb") as stream:
        for number, raw in enumerate(stream, start=1):
            try:
                yield raw.rstrip(b"\r\n").decode("utf-8"), raw.endswith(b"\n")
            except UnicodeDecodeError:
                raise CaptureFormatError(f"line {number}: not UTF-8 text") from None


def _cells(text: str, line: int) -> list[str]:
    try:
        return next(csv.reader([text], strict=True))
    except csv.Error as error:
        raise CaptureFormatError(f"line {line}: not a CSV row: {error}") from None


def _check_counts(counts: CaptureCounts, imu_rows: int, ahrs_rows: int, line: int) -> None:
    """Raise if the end line contradicts the rows or itself; ``record`` cannot write such counts."""

    samples = counts.imu_frames + counts.ahrs_frames
    checksum_errors = counts.header_checksum_errors + counts.payload_checksum_errors
    if imu_rows > counts.imu_frames or ahrs_rows > counts.ahrs_frames:
        problem = (
            f"{counts.imu_frames} IMU and {counts.ahrs_frames} AHRS frames, but the file has "
            f"{imu_rows} and {ahrs_rows} rows"
        )
    elif imu_rows + ahrs_rows + counts.dropped_samples > samples:
        problem = (
            f"{samples} decoded samples, but {imu_rows + ahrs_rows} rows and "
            f"{counts.dropped_samples} dropped samples"
        )
    elif checksum_errors > counts.rejected_candidates:
        problem = (
            f"{checksum_errors} checksum errors, but {counts.rejected_candidates} rejected "
            "candidates"
        )
    elif counts.rejected_candidates > counts.discarded_bytes:
        problem = (
            f"{counts.rejected_candidates} rejected candidates, but {counts.discarded_bytes} "
            "discarded bytes"
        )
    else:
        return
    raise CaptureFormatError(f"line {line}: the end line gives {problem}")


def _parse_row(
    cells: list[str], line: int, imu: _Columns, ahrs: _Columns, negative_time: _Columns
) -> None:
    if len(cells) != len(COLUMNS):
        raise CaptureFormatError(f"line {line}: expected {len(COLUMNS)} cells, got {len(cells)}")
    kind = cells[0]
    if kind == "imu":
        target, value_cells, names = imu, cells[_IMU_SLICE], IMU_COLUMNS
    elif kind == "ahrs":
        target, value_cells, names = ahrs, cells[_AHRS_SLICE], AHRS_COLUMNS
    else:
        raise CaptureFormatError(f"line {line}: unknown type {kind!r}")
    seq = _integer(cells[3], line, "sequence")
    if not 0 <= seq <= 0xFF:
        raise CaptureFormatError(f"line {line}: sequence {seq} is not a byte")
    host = math.nan
    if cells[1]:
        host = _number(cells[1], line, "host_time_s")
        if not math.isfinite(host):
            raise CaptureFormatError(f"line {line}: host_time_s is not finite: {cells[1]!r}")
    device = _integer(cells[2], line, "device_time_us")
    if not -_DEVICE_TIME_LIMIT <= device < _DEVICE_TIME_LIMIT:
        raise CaptureFormatError(f"line {line}: device_time_us {device} is outside the int64 range")
    values = [_number(text, line, name) for text, name in zip(value_cells, names, strict=True)]
    # Nothing is stored until the whole row has been read, so a rejected row leaves no trace.
    if device < 0:
        negative_time.append(line, host, device, seq, [])
    else:
        target.append(line, host, device, seq, values)


def _check_cut_row(cells: list[str], line: int) -> None:
    """Raise if a last row without its line feed cannot be the beginning of a valid row.

    The last cell is not judged, because any of its characters can be missing. The cells before it
    are whole, so they must be valid.
    """

    if len(cells) <= len(COLUMNS):
        kind = cells[0] if len(cells) > 1 else "imu"
        values = ["0"] * (len(COLUMNS) - len(COMMON_COLUMNS))
        cells = [*cells[:-1], *[kind, "", "0", "0", *values][len(cells) - 1 :]]
    unused = _Columns(len(IMU_COLUMNS)), _Columns(len(AHRS_COLUMNS)), _Columns(0)
    _parse_row(cells, line, *unused)


def load_capture(path: Path) -> Capture:
    """Read a capture file written by ``fdilink record`` or ``fdilink decode --csv``.

    Raises :class:`CaptureFormatError` with the line number for an empty file, bytes that are
    not UTF-8, a wrong format line or column row, a row with the wrong number of cells, an
    unknown type, a row that is not CSV, an end line that is malformed or whose counts contradict
    the rows or each other, a value that is not a number or
    is outside the float32 range, a host time that is not finite, a device time outside the int64
    range, a sequence outside 0 to 255, or text after the end line.
    NaN and infinite values are loaded as they are. Rows with a negative device time are left out
    and listed in ``Capture.negative_time_lines``. A last row or end line without its line feed was
    cut: it is left out, because its last number may have lost digits, and its line number is kept
    in ``Capture.dropped_last_line``. The cells before the cut one are still checked. A row with
    its line feed is never taken for a cut one.
    """

    lines = _lines(path)
    preamble: list[str] = []
    header: str | None = None
    for line, _ended in lines:
        if line.startswith("#"):
            preamble.append(line)
            continue
        header = line
        break
    # The format line comes first; without it the first line decides the error message.
    metadata = read_preamble(preamble or ([] if header is None else [header]))
    if header is None:
        raise CaptureFormatError("no column row after the header lines")
    line_number = len(preamble) + 1
    if _cells(header, line_number) != list(COLUMNS):
        raise CaptureFormatError(f"line {line_number}: column row does not match the format")

    imu = _Columns(len(IMU_COLUMNS))
    ahrs = _Columns(len(AHRS_COLUMNS))
    counts: CaptureCounts | None = None
    negative_time = _Columns(0)
    dropped: int | None = None
    rows = {"imu": 0, "ahrs": 0}
    for line, ended in lines:
        line_number += 1
        if not line:
            continue
        if counts is not None:
            raise CaptureFormatError(f"line {line_number}: text after the end line")
        if line.startswith(END_LINE_PREFIX):
            if not ended:
                # Only the last line of the file has no line feed: the file was cut in it.
                dropped = line_number
                continue
            try:
                counts = parse_end_line(line)
            except CaptureFormatError as error:
                raise CaptureFormatError(f"line {line_number}: {error}") from None
            _check_counts(counts, rows["imu"], rows["ahrs"], line_number)
            continue
        cells = _cells(line, line_number)
        if ended:
            _parse_row(cells, line_number, imu, ahrs, negative_time)
            rows[cells[0]] += 1
        else:
            _check_cut_row(cells, line_number)
            dropped = line_number

    imu_series = imu.series(IMU_COLUMNS)
    ahrs_series = ahrs.series(AHRS_COLUMNS)
    left_out = negative_time.series(())
    # Both types share the device sequence counter; file order is line order.
    parts = (imu_series, ahrs_series, left_out)
    order = np.argsort(np.concatenate([part.line for part in parts]), kind="stable")
    sequence = np.concatenate([part.sequence for part in parts])[order]
    return Capture(
        metadata=metadata,
        counts=counts,
        imu=imu_series,
        ahrs=ahrs_series,
        sequence=sequence,
        dropped_last_line=dropped,
        negative_time_lines=left_out.line,
    )


__all__ = ["Capture", "FloatArray", "IntArray", "SampleSeries", "load_capture"]
