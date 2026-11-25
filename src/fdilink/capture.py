"""CSV capture format shared by ``fdilink record``, ``fdilink decode --csv`` and the analysis.

A capture file is UTF-8 text:

1. ``# fdilink-capture 1``, the format name and version;
2. metadata lines ``# key=value`` (driver version, start time, source, port settings);
3. one CSV header row with the names in :data:`COLUMNS`;
4. one CSV row per sample, IMU and AHRS rows interleaved in the order they were received;
5. an end line ``# end key=value ...`` with the decoder and reader counts, written when the
   capture stops (missing if the process was killed).

The column ``type`` is ``imu`` or ``ahrs``; columns that the other packet type carries stay
empty. ``docs/analysis.md`` lists the units. This module uses only the standard library, so
recording does not need the analysis extra.
"""

from __future__ import annotations

import csv
from collections.abc import Iterable, Mapping
from dataclasses import asdict, dataclass, fields
from typing import TextIO

from .models import AhrsSample, ImuSample

CAPTURE_FORMAT_LINE = "# fdilink-capture 1"
END_LINE_PREFIX = "# end "

COMMON_COLUMNS: tuple[str, ...] = ("type", "host_time_s", "device_time_us", "sequence")
IMU_COLUMNS: tuple[str, ...] = (
    "gyro_x_rad_s",
    "gyro_y_rad_s",
    "gyro_z_rad_s",
    "accel_x_m_s2",
    "accel_y_m_s2",
    "accel_z_m_s2",
    "mag_x_mg",
    "mag_y_mg",
    "mag_z_mg",
    "imu_temperature_c",
    "pressure_pa",
    "imu_bytes_44_47",
)
AHRS_COLUMNS: tuple[str, ...] = (
    "rate_x_rad_s",
    "rate_y_rad_s",
    "rate_z_rad_s",
    "roll_rad",
    "pitch_rad",
    "heading_rad",
    "q1",
    "q2",
    "q3",
    "q4",
)
COLUMNS: tuple[str, ...] = COMMON_COLUMNS + IMU_COLUMNS + AHRS_COLUMNS

_EMPTY_IMU = ("",) * len(IMU_COLUMNS)
_EMPTY_AHRS = ("",) * len(AHRS_COLUMNS)


class CaptureFormatError(ValueError):
    """A capture file does not follow the documented format."""


@dataclass(frozen=True, slots=True)
class CaptureCounts:
    """Counts written to the end line of a capture.

    ``rejected_candidates``, ``header_checksum_errors``, ``payload_checksum_errors`` and
    ``discarded_bytes`` are the stream decoder counters (see ``FrameDecoder``);
    ``incomplete_bytes`` were left in the decoder when the capture stopped (``record`` counts
    them in ``discarded_bytes`` instead and writes 0 here); ``dropped_samples`` were dropped by
    the reader's bounded queue before they could be written. ``imu_frames`` and ``ahrs_frames``
    count decoded frames, not rows; see :meth:`unwritten_samples`.
    """

    imu_frames: int
    ahrs_frames: int
    other_frames: int
    rejected_candidates: int
    header_checksum_errors: int
    payload_checksum_errors: int
    discarded_bytes: int
    incomplete_bytes: int
    dropped_samples: int

    def unwritten_samples(self, rows: int) -> int:
        """Return how many decoded samples are neither in the ``rows`` written nor dropped.

        They were still queued when the recording stopped.
        """

        return max(0, self.imu_frames + self.ahrs_frames - self.dropped_samples - rows)


def _float(value: float) -> str:
    # Every payload value is a float32; nine significant digits identify a float32 exactly,
    # so rounding the text to float32 when reading gives back the transmitted value.
    return f"{value:.9g}"


def _check_metadata(metadata: Mapping[str, str]) -> None:
    for key, value in metadata.items():
        if not key or not key.replace("_", "").isalnum():
            raise ValueError(f"metadata key {key!r} must be letters, digits and underscores")
        if "\n" in value or "\r" in value:
            raise ValueError(f"metadata value for {key!r} must be a single line")


class CaptureWriter:
    """Write samples to a capture file as they arrive; nothing is kept in memory.

    The caller owns ``stream`` (open it with ``newline=""``). Call :meth:`finish` once at the
    end to write the end line.
    """

    def __init__(self, stream: TextIO, metadata: Mapping[str, str]) -> None:
        _check_metadata(metadata)
        self._stream = stream
        self._csv = csv.writer(stream, lineterminator="\n")
        self._finished = False
        self.imu_rows = 0
        self.ahrs_rows = 0
        stream.write(CAPTURE_FORMAT_LINE + "\n")
        for key, value in metadata.items():
            stream.write(f"# {key}={value}\n")
        self._csv.writerow(COLUMNS)

    def write_sample(self, sample: ImuSample | AhrsSample, host_time_s: float | None) -> None:
        """Write one sample; ``host_time_s`` is seconds since the capture started, or None."""

        if self._finished:
            raise RuntimeError("capture is already finished")
        host = "" if host_time_s is None else f"{host_time_s:.6f}"
        values: tuple[float, ...]
        if isinstance(sample, ImuSample):
            gyro, accel, mag = (
                sample.gyroscope_rad_s,
                sample.accelerometer_m_s2,
                sample.magnetometer_mg,
            )
            values = (
                gyro.x,
                gyro.y,
                gyro.z,
                accel.x,
                accel.y,
                accel.z,
                mag.x,
                mag.y,
                mag.z,
                sample.imu_temperature_c,
                sample.pressure_pa,
                sample.pressure_temperature_c,
            )
            row = ("imu", host, str(sample.timestamp_us), str(sample.sequence))
            self._csv.writerow(row + tuple(map(_float, values)) + _EMPTY_AHRS)
            self.imu_rows += 1
            return
        rate, angles, q = sample.angular_rate_rad_s, sample.orientation_rad, sample.quaternion
        values = (
            rate.x,
            rate.y,
            rate.z,
            angles.roll,
            angles.pitch,
            angles.heading,
            q.q1,
            q.q2,
            q.q3,
            q.q4,
        )
        row = ("ahrs", host, str(sample.timestamp_us), str(sample.sequence))
        self._csv.writerow(row + _EMPTY_IMU + tuple(map(_float, values)))
        self.ahrs_rows += 1

    def finish(self, counts: CaptureCounts) -> None:
        """Write the end line. A second call does nothing."""

        if self._finished:
            return
        self._finished = True
        self._stream.write(format_end_line(counts) + "\n")
        self._stream.flush()


def format_end_line(counts: CaptureCounts) -> str:
    """Return the ``# end ...`` line for ``counts``."""

    return END_LINE_PREFIX + " ".join(f"{key}={value}" for key, value in asdict(counts).items())


def parse_metadata_line(line: str) -> tuple[str, str]:
    """Parse ``# key=value``; raise :class:`CaptureFormatError` otherwise."""

    if not line.startswith("# ") or "=" not in line:
        raise CaptureFormatError(f"expected a '# key=value' metadata line, got {line!r}")
    key, value = line[2:].split("=", 1)
    return key, value


def parse_end_line(line: str) -> CaptureCounts:
    """Parse the end line written by :meth:`CaptureWriter.finish`."""

    if not line.startswith(END_LINE_PREFIX):
        raise CaptureFormatError(f"expected the end line, got {line!r}")
    values: dict[str, int] = {}
    for item in line[len(END_LINE_PREFIX) :].split():
        key, separator, text = item.partition("=")
        # At most 19 digits, far more than any count needs, so a damaged line stays cheap to read.
        if not separator or not (text.isascii() and text.isdigit() and len(text) <= 19):
            raise CaptureFormatError(f"malformed end line item {item[:80]!r}")
        if key in values:
            raise CaptureFormatError(f"end line holds {key!r} twice")
        values[key] = int(text)
    names = [field.name for field in fields(CaptureCounts)]
    if sorted(values) != sorted(names):
        raise CaptureFormatError(f"end line must hold exactly the keys {', '.join(names)}")
    return CaptureCounts(**values)


def read_preamble(lines: Iterable[str]) -> dict[str, str]:
    """Check the format line and return the metadata of a capture's first lines.

    ``lines`` are the lines before the CSV header row, without line endings.
    """

    iterator = iter(lines)
    first = next(iterator, None)
    if first is None:
        raise CaptureFormatError("file is empty")
    if first != CAPTURE_FORMAT_LINE:
        raise CaptureFormatError(f"first line must be {CAPTURE_FORMAT_LINE!r}, got {first!r}")
    return dict(parse_metadata_line(line) for line in iterator)


__all__ = [
    "AHRS_COLUMNS",
    "CAPTURE_FORMAT_LINE",
    "COLUMNS",
    "COMMON_COLUMNS",
    "END_LINE_PREFIX",
    "IMU_COLUMNS",
    "CaptureCounts",
    "CaptureFormatError",
    "CaptureWriter",
    "format_end_line",
    "parse_end_line",
    "parse_metadata_line",
    "read_preamble",
]
