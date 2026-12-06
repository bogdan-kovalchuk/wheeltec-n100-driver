"""Build the data-quality report of a capture and write it as Markdown, JSON and PNG plots.

``build_report`` is pure (a loaded capture in, a typed report out); ``write_report`` and
``run_analysis`` do the file output.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterator
from dataclasses import asdict, dataclass, fields, is_dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from ..capture import CaptureCounts
from .allan import AllanDeviation, overlapping_adev
from .heading import HeadingDrift, heading_drift
from .integrity import (
    GAP_THRESHOLD_PERIODS,
    MIN_PERIOD_S,
    Segment,
    SequenceIntegrity,
    StreamIntegrity,
    clock_reset_spans,
    gap_free_segments,
    longest_segment,
    sequence_integrity,
    split_at_invalid,
    stream_integrity,
)
from .load import Capture, FloatArray, SampleSeries, load_capture
from .noise import StaticNoise, static_noise

GYRO_COLUMNS = ("gyro_x_rad_s", "gyro_y_rad_s", "gyro_z_rad_s")
ACCEL_COLUMNS = ("accel_x_m_s2", "accel_y_m_s2", "accel_z_m_s2")
HEADING_COLUMN = "heading_rad"
AXES = ("x", "y", "z")
# Allan deviation needs at least one second difference, which takes three samples.
MIN_ALLAN_SAMPLES = 3
# Largest relative difference between the mean interval and the nominal period. The period scales
# every averaging time, so this bounds that error to 5 % (and the density error to 2.5 %). It
# leaves room for the small bias that jitter gives the mean when gaps are left out.
MAX_PERIOD_ERROR = 0.05
# Largest rms deviation of the intervals from the nominal period, in periods, for which the
# samples are treated as evenly spaced. A convention, half of the 0.5 period that the gap rule
# allows; timestamps rounded to 1 ms at 400 Hz (2 and 3 ms steps, 0.2) stay below it.
MAX_SPACING_RMS = 0.25

REPORT_MARKDOWN = "report.md"
REPORT_JSON = "report.json"
ALLAN_PLOT = "allan.png"
INTERVALS_PLOT = "intervals.png"
HEADING_PLOT = "heading.png"
# Every file name that ``write_report`` may write into the output directory.
OUTPUT_NAMES = (REPORT_MARKDOWN, REPORT_JSON, ALLAN_PLOT, INTERVALS_PLOT, HEADING_PLOT)


@dataclass(frozen=True)
class SegmentInfo:
    """The gap-free segment used for noise, Allan deviation or heading drift."""

    start: int
    stop: int
    samples: int
    duration_s: float


class NominalRateError(ValueError):
    """The given nominal rate is unusable or does not fit the device timestamps."""


@dataclass(frozen=True)
class SegmentSpacing:
    """How well the intervals of a segment fit the nominal period.

    ``rms_deviation`` is the root mean square of ``interval / period - 1``. ``uniform`` is False
    when the Allan deviation and the noise density, which assume even spacing, are left out.
    """

    mean_interval_s: float
    rms_deviation: float
    uniform: bool


@dataclass(frozen=True)
class NonFiniteRows:
    """Rows with a NaN or infinite value in the analysed columns, left out of the segment."""

    rows: int
    first_line: int | None


@dataclass(frozen=True)
class NegativeTimeRows:
    """Rows of both types with a negative device time, left out of every estimate."""

    rows: int
    first_line: int | None


@dataclass(frozen=True)
class AllanSummary:
    """The values of one Allan deviation curve that the report table shows.

    ``minimum_simple_sigma`` is the relative simple 1-sigma interval of the minimum (see
    ``AllanDeviation.simple_sigma``); ``adev_at_1s`` is None when 1 s is not on the grid.
    """

    adev_at_1s: float | None
    tau_at_minimum_s: float
    minimum_adev: float
    minimum_simple_sigma: float
    largest_tau_s: float


@dataclass(frozen=True)
class AnalysisReport:
    """Everything the report shows; ``None`` marks a part with too few samples."""

    capture_name: str
    metadata: dict[str, str]
    counts: dict[str, int] | None
    dropped_last_line: int | None
    imu_integrity: StreamIntegrity
    ahrs_integrity: StreamIntegrity
    sequence: SequenceIntegrity
    imu_non_finite: NonFiniteRows
    ahrs_non_finite: NonFiniteRows
    negative_time: NegativeTimeRows
    imu_segment: SegmentInfo
    ahrs_segment: SegmentInfo
    imu_spacing: SegmentSpacing | None
    gyro_noise: StaticNoise | None
    accel_noise: StaticNoise | None
    gyro_allan: tuple[AllanDeviation, ...] | None
    accel_allan: tuple[AllanDeviation, ...] | None
    gyro_allan_summary: tuple[AllanSummary, ...] | None
    accel_allan_summary: tuple[AllanSummary, ...] | None
    heading: HeadingDrift | None


def _segment_info(series: SampleSeries, segment: Segment) -> SegmentInfo:
    duration = 0.0
    if segment.samples:
        times = series.device_time_us[segment.start : segment.stop]
        duration = float(times[-1] - times[0]) / 1e6
    return SegmentInfo(segment.start, segment.stop, segment.samples, duration)


def elapsed_seconds(series: SampleSeries, start: int, stop: int) -> FloatArray:
    """Return the device time of rows ``start`` to ``stop - 1`` in seconds since row ``start``."""

    times = series.device_time_us[start:stop]
    # The integer origin is taken off first: a large time in float seconds loses microseconds.
    return np.asarray((times - times[:1]) / 1e6, dtype=np.float64)


def _values(series: SampleSeries, columns: tuple[str, ...], segment: Segment) -> FloatArray:
    indices = [series.columns.index(name) for name in columns]
    return series.values[segment.start : segment.stop, indices]


def _analysed_segment(
    series: SampleSeries, integrity: StreamIntegrity, columns: tuple[str, ...]
) -> tuple[Segment, NonFiniteRows]:
    """Longest gap-free run of rows whose ``columns`` hold finite values only."""

    indices = [series.columns.index(name) for name in columns]
    finite = np.all(np.isfinite(series.values[:, indices]), axis=1)
    bad = np.flatnonzero(~finite)
    rows = NonFiniteRows(int(bad.size), int(series.line[bad[0]]) if bad.size else None)
    # Without a period no interval is positive, so every sample is a segment of its own.
    period = math.inf if integrity.nominal_period_s is None else integrity.nominal_period_s
    segments = gap_free_segments(series.device_time_us, period)
    return longest_segment(split_at_invalid(segments, finite)), rows


def _period_fits(mean_s: float, std_s: float, count: int, period_s: float) -> bool:
    # Three standard errors keep a few jittered intervals from failing the check.
    allowed = MAX_PERIOD_ERROR * period_s + 3 * std_s / math.sqrt(count)
    return abs(mean_s - period_s) <= allowed


def _spacing(series: SampleSeries, segment: Segment, period_s: float) -> SegmentSpacing | None:
    if segment.samples < 2:
        return None
    steps_s = np.diff(series.device_time_us[segment.start : segment.stop]) / 1e6
    mean = float(np.mean(steps_s))
    rms = math.sqrt(float(np.mean((steps_s / period_s - 1.0) ** 2)))
    fits = _period_fits(mean, float(np.std(steps_s)), int(steps_s.size), period_s)
    return SegmentSpacing(mean, rms, fits and rms <= MAX_SPACING_RMS)


def _mostly_gaps(integrity: StreamIntegrity) -> bool:
    regular = 0 if integrity.device_intervals is None else integrity.device_intervals.count
    return integrity.period_source == "given" and integrity.gaps > regular


def _check_given_rate(name: str, series: SampleSeries, integrity: StreamIntegrity) -> None:
    """Raise NominalRateError if the given period does not fit the timestamps of one type.

    The regular intervals must average one period. If most intervals are gaps, the median must
    be near a whole number of periods, as it is when frames are lost. For an even number of
    intervals that is the lower of the two middle ones: their mean, for example of two and three
    periods, need not be an interval that occurs.
    """

    period = integrity.nominal_period_s
    steps = np.diff(series.device_time_us)
    positive = np.sort(steps[steps > 0])
    if period is None or not positive.size:
        return
    median = float(positive[(positive.size - 1) // 2]) / 1e6
    regular = integrity.device_intervals
    if regular is not None and not _period_fits(
        regular.mean_s, regular.std_s, regular.count, period
    ):
        fits, seen = False, regular.mean_s
    else:
        periods, seen = median / period, median
        fits = not _mostly_gaps(integrity) or abs(periods - round(periods)) <= MAX_SPACING_RMS
    if not fits:
        raise NominalRateError(
            f"the given rate of {1 / period:.6g} Hz (period {period * 1e3:.6g} ms) does not fit "
            f"the {name} device timestamps (typical interval {seen * 1e3:.6g} ms); correct the "
            "rate or leave it out to estimate the period of each packet type"
        )


def _warnings(report: AnalysisReport) -> list[str]:
    """Sentences on data that do not fit the assumptions of the estimates."""

    result = []
    for name, item in (("IMU", report.imu_integrity), ("AHRS", report.ahrs_integrity)):
        if _mostly_gaps(item):
            result.append(
                f"Most {name} intervals are longer than the given period: either most frames "
                f"were lost, or the {name} output rate is lower than the given rate and the "
                "missing frames are not real."
            )
    spacing = report.imu_spacing
    if spacing is not None and not spacing.uniform:
        result.append(
            "Allan deviation and noise density are left out: the IMU samples are not evenly "
            f"spaced at the nominal period (mean interval {spacing.mean_interval_s * 1e3:.4g} ms, "
            f"rms deviation {100 * spacing.rms_deviation:.3g} % of the period)."
        )
    return result


def _without_density(noise: StaticNoise | None) -> StaticNoise | None:
    if noise is None:
        return None
    return replace(noise, axes=tuple(replace(axis, density=math.nan) for axis in noise.axes))


def summarize_allan(curve: AllanDeviation) -> AllanSummary:
    """Return the value at 1 s, the minimum with its tau and interval, and the largest tau."""

    low = int(np.argmin(curve.adev))
    return AllanSummary(
        adev_at_1s=curve.at(1.0),
        tau_at_minimum_s=float(curve.taus_s[low]),
        minimum_adev=float(curve.adev[low]),
        minimum_simple_sigma=float(curve.simple_sigma[low]),
        largest_tau_s=float(curve.taus_s[-1]),
    )


def _clock_reset_spans(capture: Capture) -> list[tuple[int, int]]:
    # File order is line order, so the rank of a line is the row in ``capture.sequence``.
    lines = np.sort(
        np.concatenate((capture.imu.line, capture.ahrs.line, capture.negative_time_lines))
    )
    return clock_reset_spans(
        [
            (np.searchsorted(lines, series.line), series.device_time_us)
            for series in (capture.imu, capture.ahrs)
        ]
    )


def build_report(
    capture: Capture, capture_name: str, nominal_rate_hz: float | None = None
) -> AnalysisReport:
    """Compute every section of the report from a loaded capture.

    ``nominal_rate_hz`` sets the nominal period of both packet types; without it each type's
    period is the median of its positive device-timestamp intervals. Raises
    :class:`NominalRateError` for a rate that is unusable or does not fit the timestamps.
    """

    period = None
    if nominal_rate_hz is not None:
        # A subnormal rate has no finite period.
        period = 1.0 / nominal_rate_hz if nominal_rate_hz > 0 else math.nan
        if not (math.isfinite(period) and period >= MIN_PERIOD_S):
            raise NominalRateError(
                f"nominal_rate_hz must be positive and at most {1 / MIN_PERIOD_S:.0f} Hz "
                "(the device timestamps count microseconds)"
            )
    imu, ahrs = capture.imu, capture.ahrs
    imu_integrity = stream_integrity(imu.device_time_us, imu.host_time_s, period)
    ahrs_integrity = stream_integrity(ahrs.device_time_us, ahrs.host_time_s, period)
    if period is not None:
        _check_given_rate("IMU", imu, imu_integrity)
        _check_given_rate("AHRS", ahrs, ahrs_integrity)
    imu_segment, imu_non_finite = _analysed_segment(
        imu, imu_integrity, GYRO_COLUMNS + ACCEL_COLUMNS
    )
    ahrs_segment, ahrs_non_finite = _analysed_segment(ahrs, ahrs_integrity, (HEADING_COLUMN,))

    gyro_noise = accel_noise = None
    gyro_allan = accel_allan = None
    spacing = None
    imu_period = imu_integrity.nominal_period_s
    if imu_period is not None:
        gyro = _values(imu, GYRO_COLUMNS, imu_segment)
        accel = _values(imu, ACCEL_COLUMNS, imu_segment)
        gyro_noise = static_noise(gyro, imu_period)
        accel_noise = static_noise(accel, imu_period)
        spacing = _spacing(imu, imu_segment, imu_period)
        if spacing is not None and not spacing.uniform:
            gyro_noise, accel_noise = _without_density(gyro_noise), _without_density(accel_noise)
        elif imu_segment.samples >= MIN_ALLAN_SAMPLES:
            gyro_allan = tuple(overlapping_adev(gyro[:, axis], imu_period) for axis in range(3))
            accel_allan = tuple(overlapping_adev(accel[:, axis], imu_period) for axis in range(3))

    times = elapsed_seconds(ahrs, ahrs_segment.start, ahrs_segment.stop)
    headings = ahrs.column(HEADING_COLUMN)[ahrs_segment.start : ahrs_segment.stop]
    drift = heading_drift(times, headings)
    negative = capture.negative_time_lines
    resets = _clock_reset_spans(capture)

    return AnalysisReport(
        capture_name=capture_name,
        metadata=dict(capture.metadata),
        counts=None if capture.counts is None else asdict(capture.counts),
        dropped_last_line=capture.dropped_last_line,
        imu_integrity=imu_integrity,
        ahrs_integrity=ahrs_integrity,
        sequence=sequence_integrity(
            capture.sequence,
            clock_resets=[after for _before, after in resets],
            unclear_rows=[row for before, after in resets for row in range(before + 1, after)],
        ),
        imu_non_finite=imu_non_finite,
        ahrs_non_finite=ahrs_non_finite,
        negative_time=NegativeTimeRows(
            int(negative.size), int(negative[0]) if negative.size else None
        ),
        imu_segment=_segment_info(imu, imu_segment),
        ahrs_segment=_segment_info(ahrs, ahrs_segment),
        imu_spacing=spacing,
        gyro_noise=gyro_noise,
        accel_noise=accel_noise,
        gyro_allan=gyro_allan,
        accel_allan=accel_allan,
        gyro_allan_summary=None if gyro_allan is None else tuple(map(summarize_allan, gyro_allan)),
        accel_allan_summary=(
            None if accel_allan is None else tuple(map(summarize_allan, accel_allan))
        ),
        heading=drift,
    )


def _jsonable(value: Any) -> Any:
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: _jsonable(getattr(value, field.name)) for field in fields(value)}
    if isinstance(value, np.ndarray):
        return [_jsonable(item) for item in value.tolist()]
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def report_json(report: AnalysisReport) -> str:
    """Return the report as JSON text (NaN and infinity become null)."""

    return json.dumps(_jsonable(report), indent=2, sort_keys=False) + "\n"


def _number(value: float | None, digits: int = 4) -> str:
    return "n/a" if value is None else f"{value:.{digits}g}"


def _integrity_rows(name: str, item: StreamIntegrity) -> Iterator[str]:
    device = item.device_intervals
    host = item.host_intervals
    yield (
        f"| {name} | {item.samples} | {item.expected_frames} | {item.missing_frames} | "
        f"{item.gaps} | {item.backward_steps} | "
        f"{_number(None if item.nominal_period_s is None else item.nominal_period_s * 1e3)} | "
        f"{_number(None if device is None else device.std_s * 1e3)} | "
        f"{_number(None if host is None else host.std_s * 1e3)} | "
        f"{_number(None if host is None else host.max_s * 1e3)} |"
    )


def _noise_rows(name: str, unit: str, noise: StaticNoise | None) -> Iterator[str]:
    if noise is None:
        yield f"| {name} | n/a | n/a | n/a |"
        return
    for axis, values in zip(AXES, noise.axes, strict=True):
        yield (
            f"| {name} {axis} ({unit}) | {values.mean:.6g} | {values.std:.4g} | "
            f"{_number(None if math.isnan(values.density) else values.density)} |"
        )


def _allan_rows(name: str, summaries: tuple[AllanSummary, ...] | None) -> Iterator[str]:
    if summaries is None:
        yield f"| {name} | n/a | n/a | n/a | n/a | n/a |"
        return
    for axis, item in zip(AXES, summaries, strict=True):
        yield (
            f"| {name} {axis} | {_number(item.adev_at_1s)} | {_number(item.tau_at_minimum_s)} | "
            f"{_number(item.minimum_adev)} | {100 * item.minimum_simple_sigma:.2g} | "
            f"{_number(item.largest_tau_s)} |"
        )


def _segment_text(segment: SegmentInfo, name: str) -> str:
    if not segment.samples:
        return "none"
    return (
        f"rows {segment.start} to {segment.stop - 1} of the {name} samples, "
        f"{segment.samples} samples, {segment.duration_s:.6g} s"
    )


def _non_finite_text(name: str, rows: NonFiniteRows) -> str:
    if not rows.rows:
        return f"{name} 0"
    return f"{name} {rows.rows} (first at line {rows.first_line})"


def render_markdown(report: AnalysisReport, plots: list[str]) -> str:
    """Return the Markdown text of the report; ``plots`` are PNG file names to link."""

    lines = [
        f"# Capture report: {report.capture_name}",
        "",
        "Produced by `fdilink analyze`. Methods and limits: `docs/analysis.md` in the "
        "repository. Results describe this capture only.",
        "",
        "## Capture",
        "",
    ]
    lines += [f"- {key}: {value}" for key, value in report.metadata.items()]
    if report.counts is None:
        lines.append("- end line: missing (the capture did not stop cleanly); decoder counts n/a")
    else:
        lines.append("- end line: " + ", ".join(f"{k} {v}" for k, v in report.counts.items()))
        rows = report.sequence.frames
        queued = CaptureCounts(**report.counts).unwritten_samples(rows)
        if queued:
            lines.append(
                f"- decoded but not written: {queued} samples were still queued when the "
                "recording stopped (not a loss on the link)"
            )
    if report.dropped_last_line is not None:
        lines.append(
            f"- last line: line {report.dropped_last_line} was incomplete and is left out "
            "(the file was cut)"
        )
    if report.negative_time.rows:
        lines.append(
            f"- negative device time: {report.negative_time.rows} rows (first at line "
            f"{report.negative_time.first_line}); no time since power-on, so these rows are left "
            "out. Between other rows of the same type they show as missing frames below, as its "
            "first or last row they do not"
        )
    lines += [
        "",
        "## Data integrity",
        "",
        "Frames are judged per packet type from the device timestamps. An interval longer "
        f"than {GAP_THRESHOLD_PERIODS} nominal periods is a gap; intervals of zero or less are "
        "backward steps. Interval statistics cover the regular intervals only. Host "
        "intervals carry USB and scheduler jitter and are shown apart.",
        "",
        "| Type | Received | Expected | Missing | Gaps | Backward steps | Period (ms) | "
        "Device interval std (ms) | Host interval std (ms) | Host interval max (ms) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        *_integrity_rows("IMU", report.imu_integrity),
        *_integrity_rows("AHRS", report.ahrs_integrity),
        "",
        f"Nominal period source: IMU {report.imu_integrity.period_source}, "
        f"AHRS {report.ahrs_integrity.period_source}.",
        "",
        f"Sequence counter over all {report.sequence.frames} rows: "
        f"{report.sequence.missing_frames} frames missing, {report.sequence.repeated} repeated "
        "values. The counter is one byte and is assumed to be shared by all packet types (a "
        "bench question, see docs/hardware-acceptance.md); if it is, frames of other packet "
        "types show here as missing. Losses show modulo 256: 256 lost frames are invisible, "
        f"300 look like 44. Device clock resets: {report.sequence.clock_resets}; the counter "
        "step across a reset is not counted, nor are steps that could be it.",
        "",
    ]
    warnings = _warnings(report)
    lines += [item for text in warnings for item in (f"**Warning:** {text}", "")]
    if report.counts is not None:
        counts = report.counts
        other = (
            counts["rejected_candidates"]
            - counts["header_checksum_errors"]
            - counts["payload_checksum_errors"]
        )
        lines += [
            f"Checksum errors (decoder): {counts['payload_checksum_errors']} payload CRC16 "
            f"failures (candidates with a valid header, length and end marker: as a rule damaged "
            f"frames, rarely a chance match), "
            f"{counts['header_checksum_errors']} header CRC8 failures (also caused by start-byte "
            f"values in noise or inside payloads) and {other} other rejections (wrong length or "
            f"end marker, for example a frame that lost bytes); "
            f"{counts['rejected_candidates']} rejected candidates in total, "
            f"{counts['discarded_bytes']} discarded bytes.",
            "",
        ]
    imu_segment, ahrs_segment = report.imu_segment, report.ahrs_segment
    lines += [
        "## Segment used",
        "",
        "Noise, bias and Allan deviation use the longest gap-free IMU segment: "
        f"{_segment_text(imu_segment, 'IMU')}. Heading drift uses the longest gap-free AHRS "
        f"segment: {_segment_text(ahrs_segment, 'AHRS')}.",
        "",
    ]
    if report.imu_non_finite.rows or report.ahrs_non_finite.rows:
        lines += [
            "Rows with a NaN or infinite value in the gyro, accelerometer or heading columns "
            "are left out and end a segment: "
            f"{_non_finite_text('IMU', report.imu_non_finite)}, "
            f"{_non_finite_text('AHRS', report.ahrs_non_finite)}.",
            "",
        ]
    lines += [
        "## Static noise and bias",
        "",
        "Valid for a capture at rest. Density is std times the square root of the period.",
        "",
        "| Axis | Mean | Std | Density (per sqrt(Hz)) |",
        "| --- | ---: | ---: | ---: |",
        *_noise_rows("gyro", "rad/s", report.gyro_noise),
        *_noise_rows("accel", "m/s^2", report.accel_noise),
        "",
        "## Allan deviation",
        "",
        "Overlapping estimator (NIST SP 1065, section 5.2.4, equation 11) on the rate samples "
        "of the segment, spaced by the nominal period (device time base). Simple 1-sigma: "
        "relative interval 1/sqrt(N) of the minimum, with N read as samples / m, the number of "
        "non-overlapping tau averages (a conservative reading of section 5.3.1; the interval "
        "also depends on the noise type).",
        "",
        "| Axis | ADEV at 1 s | Tau at minimum (s) | Minimum ADEV | Simple 1-sigma (%) | "
        "Largest tau (s) |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
        *_allan_rows("gyro (rad/s)", report.gyro_allan_summary),
        *_allan_rows("accel (m/s^2)", report.accel_allan_summary),
        "",
        "## Heading drift at rest",
        "",
    ]
    drift = report.heading
    if drift is None:
        lines.append("Not computed: fewer than 3 AHRS samples in the segment.")
    else:
        lines.append(
            f"Least-squares slope {drift.rate_rad_s:.4g} rad/s "
            f"({drift.rate_deg_h:.4g} deg/h), standard error "
            f"{drift.rate_std_rad_s:.2g} rad/s; change over {drift.duration_s:.6g} s: "
            f"{drift.change_rad:.4g} rad; residual std {drift.residual_std_rad:.4g} rad. The "
            "standard error assumes residuals that are not correlated in time. A filtered "
            "heading usually has correlated residuals, and its true error is then larger."
        )
    if plots:
        lines += ["", "## Plots", ""]
        lines += [f"![{name}]({name})" for name in plots]
    return "\n".join(lines) + "\n"


def write_report(report: AnalysisReport, capture: Capture, output_dir: Path) -> list[Path]:
    """Write Markdown, JSON and plots to ``output_dir`` (created if needed); return the paths.

    A plot that this capture does not have is removed if an earlier report left one there.
    """

    from .plots import write_plots

    output_dir.mkdir(parents=True, exist_ok=True)
    plots = write_plots(report, capture, output_dir)
    markdown = output_dir / REPORT_MARKDOWN
    markdown.write_text(render_markdown(report, [path.name for path in plots]), encoding="utf-8")
    data = output_dir / REPORT_JSON
    data.write_text(report_json(report), encoding="utf-8")
    return [markdown, data, *plots]


def run_analysis(
    capture_path: Path, output_dir: Path, *, nominal_rate_hz: float | None = None
) -> list[str]:
    """Load, analyse and write; return short summary lines for the command line."""

    capture = load_capture(capture_path)
    report = build_report(capture, capture_path.name, nominal_rate_hz)
    written = write_report(report, capture, output_dir)
    imu, ahrs = report.imu_integrity, report.ahrs_integrity
    return [
        f"IMU: {imu.samples} received, {imu.missing_frames} missing, {imu.gaps} gaps. "
        f"AHRS: {ahrs.samples} received, {ahrs.missing_frames} missing, {ahrs.gaps} gaps.",
        *(f"Warning: {text}" for text in _warnings(report)),
        *(f"Wrote {path}" for path in written),
    ]


__all__ = [
    "OUTPUT_NAMES",
    "AllanSummary",
    "AnalysisReport",
    "NegativeTimeRows",
    "NominalRateError",
    "NonFiniteRows",
    "SegmentInfo",
    "SegmentSpacing",
    "build_report",
    "elapsed_seconds",
    "render_markdown",
    "report_json",
    "run_analysis",
    "summarize_allan",
    "write_report",
]
