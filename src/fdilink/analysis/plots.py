"""PNG plots of the report, drawn with matplotlib's Agg renderer and no global pyplot state."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from .load import Capture
from .report import (
    ALLAN_PLOT,
    AXES,
    HEADING_PLOT,
    INTERVALS_PLOT,
    AnalysisReport,
    elapsed_seconds,
)

_SIZE_IN = (6.4, 4.0)
_DPI = 100
# No software version in the PNG text chunks, so the same inputs give the same file.
_PNG_METADATA: dict[str, str | None] = {"Software": None}


def _finish(figure: Figure, title: str) -> Figure:
    figure.suptitle(title, fontsize="small")
    figure.tight_layout()
    return figure


def _save(figure: Figure | None, path: Path) -> Path | None:
    if figure is None:
        # An earlier report in the same directory may have left the plot of another capture.
        path.unlink(missing_ok=True)
        return None
    figure.savefig(path, format="png", dpi=_DPI, metadata=_PNG_METADATA)
    return path


def allan_figure(report: AnalysisReport) -> Figure | None:
    """Gyro and accelerometer Allan deviation per axis; None if nothing was computed."""

    if report.gyro_allan is None or report.accel_allan is None:
        return None
    groups = [
        ("Gyroscope", "ADEV (rad/s)", report.gyro_allan),
        ("Accelerometer", "ADEV (m/s^2)", report.accel_allan),
    ]
    figure = Figure(figsize=_SIZE_IN)
    for index, (title, label, curves) in enumerate(groups):
        axes = figure.add_subplot(1, 2, index + 1)
        axes.set_title(title)
        axes.set_xlabel("tau (s)")
        axes.set_ylabel(label)
        for axis, curve in zip(AXES, curves, strict=True):
            # A log axis cannot show zero (a constant signal); those points are left out.
            shown = curve.adev > 0
            axes.loglog(curve.taus_s[shown], curve.adev[shown], marker=".", label=axis)
        axes.grid(True, which="both", linewidth=0.3)
        axes.legend()
    return _finish(figure, report.capture_name)


def intervals_figure(capture: Capture, title: str) -> Figure | None:
    """Device-timestamp (and host) intervals of both packet types; None below 2 samples.

    Host intervals are drawn for a type only when every one of its rows has a host time.
    """

    series = [("IMU", capture.imu), ("AHRS", capture.ahrs)]
    if all(len(item) < 2 for _, item in series):
        return None
    figure = Figure(figsize=_SIZE_IN)
    axes = figure.add_subplot(1, 1, 1)
    for name, item in series:
        if len(item) < 2:
            continue
        # Integer differences first: a large time in float seconds loses whole microseconds.
        elapsed_s = (item.device_time_us[1:] - item.device_time_us[0]) / 1e6
        steps_ms = np.diff(item.device_time_us) / 1e3
        axes.plot(elapsed_s, steps_ms, ".", label=f"{name} device")
        host = item.host_time_s
        if not np.any(np.isnan(host)):
            axes.plot(elapsed_s, np.diff(host) * 1e3, ".", label=f"{name} host")
    axes.set_xlabel("device time (s)")
    axes.set_ylabel("interval (ms)")
    axes.set_title("Sample intervals")
    axes.grid(True, linewidth=0.3)
    axes.legend()
    return _finish(figure, title)


def heading_figure(report: AnalysisReport, capture: Capture) -> Figure | None:
    """Heading change of the AHRS segment and the fitted line; None if there is no fit."""

    drift = report.heading
    if drift is None:
        return None
    segment = report.ahrs_segment
    times = elapsed_seconds(capture.ahrs, segment.start, segment.stop)
    heading = np.unwrap(capture.ahrs.column("heading_rad")[segment.start : segment.stop])
    figure = Figure(figsize=_SIZE_IN)
    axes = figure.add_subplot(1, 1, 1)
    axes.plot(times, np.degrees(heading - heading[0]), ".", markersize=2, label="heading")
    fitted = np.mean(heading) + drift.rate_rad_s * (times - np.mean(times)) - heading[0]
    axes.plot(times, np.degrees(fitted), label=f"fit {drift.rate_deg_h:.3g} deg/h")
    axes.set_xlabel("device time (s)")
    axes.set_ylabel("heading change (deg)")
    axes.set_title("Heading at rest")
    axes.grid(True, linewidth=0.3)
    axes.legend()
    return _finish(figure, report.capture_name)


def write_plots(report: AnalysisReport, capture: Capture, output_dir: Path) -> list[Path]:
    """Write every plot that has data; return the paths written."""

    written = [
        _save(allan_figure(report), output_dir / ALLAN_PLOT),
        _save(intervals_figure(capture, report.capture_name), output_dir / INTERVALS_PLOT),
        _save(heading_figure(report, capture), output_dir / HEADING_PLOT),
    ]
    return [path for path in written if path is not None]


__all__ = ["allan_figure", "heading_figure", "intervals_figure", "write_plots"]
