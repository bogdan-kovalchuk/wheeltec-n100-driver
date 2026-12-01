"""Data integrity of a capture: missing frames, gaps, sequence counter and interval jitter.

Pure functions on arrays; no files.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt

from .load import FloatArray, IntArray

# An interval longer than this many nominal periods is a gap. 1.5 sits halfway between one
# period (no frame missing) and two periods (one frame missing), so timing jitter below half a
# period is never counted as a lost frame.
GAP_THRESHOLD_PERIODS = 1.5
SEQUENCE_MODULUS = 256
# The device timestamp counts whole microseconds, so no shorter period can be judged from it.
MIN_PERIOD_S = 1e-6


@dataclass(frozen=True)
class IntervalStats:
    """Statistics of the intervals between consecutive samples, in seconds.

    ``std_s`` divides by ``count``: it describes these intervals, it does not estimate a wider
    population.
    """

    count: int
    mean_s: float
    std_s: float
    min_s: float
    max_s: float


@dataclass(frozen=True)
class Segment:
    """Samples ``start`` to ``stop - 1`` with no gap and no backward time step."""

    start: int
    stop: int

    @property
    def samples(self) -> int:
        return self.stop - self.start


@dataclass(frozen=True)
class StreamIntegrity:
    """Integrity of one packet type, judged from its device timestamps.

    ``nominal_period_s`` is the given period or, if none was given, the median of the positive
    device-timestamp intervals. ``missing_frames`` is the sum over gaps of the whole periods
    the gap spans minus one; ``expected_frames`` is ``samples + missing_frames``. Intervals of
    zero or less (``backward_steps``) break segments but add no missing frames.
    ``device_intervals`` and ``host_intervals`` cover the regular intervals only (neither a gap
    nor a backward step); ``host_intervals`` is None unless every sample has a host time.
    """

    samples: int
    nominal_period_s: float | None
    period_source: str
    expected_frames: int
    missing_frames: int
    gaps: int
    largest_gap_s: float | None
    backward_steps: int
    device_intervals: IntervalStats | None
    host_intervals: IntervalStats | None
    longest_segment: Segment


@dataclass(frozen=True)
class SequenceIntegrity:
    """Frames missing according to the one-byte sequence counter (modulo 256).

    A step of ``d`` (1 to 255) means ``d - 1`` frames are missing; a step of 0 is a repeated
    counter value. Losses show modulo 256 only: 256 lost frames are invisible and 300 look like
    44, which is why the device timestamps are the primary measure. The step across a device
    clock reset is not counted (``clock_resets`` of them), because the counter restarts too; if
    rows without a usable time leave its place open, no step between the nearest rows is counted.
    """

    frames: int
    missing_frames: int
    repeated: int
    clock_resets: int = 0


def interval_stats(intervals: FloatArray) -> IntervalStats | None:
    """Return statistics of ``intervals`` (seconds), or None for an empty array."""

    if intervals.size == 0:
        return None
    return IntervalStats(
        count=int(intervals.size),
        mean_s=float(np.mean(intervals)),
        std_s=float(np.std(intervals)),
        min_s=float(np.min(intervals)),
        max_s=float(np.max(intervals)),
    )


def estimate_period_s(device_time_us: IntArray) -> float | None:
    """Return the median positive device-timestamp interval in seconds, or None."""

    steps = np.diff(device_time_us)
    positive = steps[steps > 0]
    if positive.size == 0:
        return None
    return float(np.median(positive)) / 1e6


def gap_free_segments(device_time_us: IntArray, period_s: float) -> list[Segment]:
    """Split the samples at gaps and backward steps; return the segments in order."""

    if device_time_us.size == 0:
        return []
    steps_s = np.diff(device_time_us) / 1e6
    breaks = np.flatnonzero((steps_s <= 0) | (steps_s > GAP_THRESHOLD_PERIODS * period_s)) + 1
    bounds = [0, *breaks.tolist(), int(device_time_us.size)]
    return [Segment(start, stop) for start, stop in zip(bounds[:-1], bounds[1:], strict=True)]


def split_at_invalid(segments: list[Segment], valid: npt.NDArray[np.bool_]) -> list[Segment]:
    """Split ``segments`` at the samples where ``valid`` is False and leave those samples out."""

    invalid = np.flatnonzero(~valid)
    result: list[Segment] = []
    for segment in segments:
        low = int(np.searchsorted(invalid, segment.start))
        high = int(np.searchsorted(invalid, segment.stop))
        start = segment.start
        for index in invalid[low:high].tolist():
            if index > start:
                result.append(Segment(start, index))
            start = index + 1
        if start < segment.stop:
            result.append(Segment(start, segment.stop))
    return result


def longest_segment(segments: list[Segment]) -> Segment:
    """Return the longest segment; the first one wins a tie. Empty input gives ``Segment(0, 0)``."""

    best = Segment(0, 0)
    for segment in segments:
        if segment.samples > best.samples:
            best = segment
    return best


def stream_integrity(
    device_time_us: IntArray, host_time_s: FloatArray, nominal_period_s: float | None = None
) -> StreamIntegrity:
    """Judge one packet type from its device timestamps (and host times, where present)."""

    if nominal_period_s is not None and not MIN_PERIOD_S <= nominal_period_s < math.inf:
        raise ValueError(f"nominal_period_s must be finite, positive and at least {MIN_PERIOD_S} s")
    samples = int(device_time_us.size)
    period = nominal_period_s if nominal_period_s is not None else estimate_period_s(device_time_us)
    source = "given" if nominal_period_s is not None else "median device interval"
    steps_s = np.diff(device_time_us) / 1e6
    host = host_time_s[~np.isnan(host_time_s)]
    if period is None:
        # No interval is positive, so there is no regular interval to describe.
        return StreamIntegrity(
            samples=samples,
            nominal_period_s=None,
            period_source="not available",
            expected_frames=samples,
            missing_frames=0,
            gaps=0,
            largest_gap_s=None,
            backward_steps=int(np.count_nonzero(steps_s <= 0)),
            device_intervals=None,
            host_intervals=None,
            longest_segment=Segment(0, min(samples, 1)),
        )
    gap_steps = steps_s[steps_s > GAP_THRESHOLD_PERIODS * period]
    # Python integers: a long gap at a short period can exceed the int64 range.
    missing = sum(round(periods) - 1 for periods in (gap_steps / period).tolist())
    # Jitter is measured on the regular intervals only: a gap or a backward step is counted
    # above and would otherwise dominate the spread.
    regular = (steps_s > 0) & (steps_s <= GAP_THRESHOLD_PERIODS * period)
    host_intervals = interval_stats(np.diff(host)[regular]) if host.size == samples else None
    return StreamIntegrity(
        samples=samples,
        nominal_period_s=period,
        period_source=source,
        expected_frames=samples + missing,
        missing_frames=missing,
        gaps=int(gap_steps.size),
        largest_gap_s=float(np.max(gap_steps)) if gap_steps.size else None,
        backward_steps=int(np.count_nonzero(steps_s <= 0)),
        device_intervals=interval_stats(steps_s[regular]),
        host_intervals=host_intervals,
        longest_segment=longest_segment(gap_free_segments(device_time_us, period)),
    )


def clock_reset_spans(streams: Sequence[tuple[IntArray, IntArray]]) -> list[tuple[int, int]]:
    """Return ``(before, after)`` for each device clock reset in a capture, in order.

    ``streams`` holds ``(row, device_time_us)`` per packet type, with ``row`` the position in the
    whole capture. The clock of one type going backward between two of its rows puts a reset
    between them. Each type sees the same reset at its own rows, so overlapping spans count once.
    Rows of the other type inside the span narrow it: a time nearer to the old clock value than to
    the new one was sent before the reset. ``before`` is the last row known to come before the
    reset and ``after`` the first known to follow it; rows between them, which have no usable
    time, can be on either side.
    """

    found: list[tuple[int, int, int]] = []
    for rows, device_time_us in streams:
        for index in np.flatnonzero(np.diff(device_time_us) < 0).tolist():
            # Python integers: the sum of two int64 times can exceed the int64 range.
            clocks = int(device_time_us[index]) + int(device_time_us[index + 1])
            found.append((int(rows[index + 1]), int(rows[index]), clocks))
    merged: list[tuple[int, int, int]] = []
    for after, before, clocks in sorted(found):
        # A span that begins before the end of the last one shows the same reset.
        if not merged or before >= merged[-1][0]:
            merged.append((after, before, clocks))
    spans = []
    for after, before, clocks in merged:
        for rows, device_time_us in streams:
            inside = slice(*np.searchsorted(rows, (before + 1, after)).tolist())
            for row, time_us in zip(
                rows[inside].tolist(), device_time_us[inside].tolist(), strict=True
            ):
                if 2 * time_us <= clocks:
                    after = row
                    break
                before = row
        spans.append((before, after))
    return spans


def clock_reset_rows(streams: Sequence[tuple[IntArray, IntArray]]) -> list[int]:
    """Return the first row known to follow each device clock reset, see `clock_reset_spans`."""

    return [after for _before, after in clock_reset_spans(streams)]


def sequence_integrity(
    sequence: IntArray, clock_resets: Sequence[int] = (), unclear_rows: Sequence[int] = ()
) -> SequenceIntegrity:
    """Count missing and repeated frames from the sequence bytes of all frames in order.

    The step to each row in ``clock_resets`` is left out, and so is the step to each row in
    ``unclear_rows``: rows that can be on either side of a reset.
    """

    steps = np.mod(np.diff(sequence), SEQUENCE_MODULUS)
    steps = np.delete(steps, [row - 1 for row in (*clock_resets, *unclear_rows)])
    return SequenceIntegrity(
        frames=int(sequence.size),
        missing_frames=int(np.sum(steps[steps > 0] - 1)),
        repeated=int(np.count_nonzero(steps == 0)),
        clock_resets=len(clock_resets),
    )


__all__ = [
    "GAP_THRESHOLD_PERIODS",
    "MIN_PERIOD_S",
    "IntervalStats",
    "Segment",
    "SequenceIntegrity",
    "StreamIntegrity",
    "clock_reset_rows",
    "clock_reset_spans",
    "estimate_period_s",
    "gap_free_segments",
    "interval_stats",
    "longest_segment",
    "sequence_integrity",
    "split_at_invalid",
    "stream_integrity",
]
