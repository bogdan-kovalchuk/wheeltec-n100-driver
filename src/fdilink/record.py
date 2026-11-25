"""Write samples from a reader to a capture file until a stop condition is met."""

from __future__ import annotations

import asyncio
import math
from collections.abc import AsyncIterator, Callable

from .async_reader import N100Sample, ReaderStats
from .capture import CaptureCounts, CaptureWriter


class CaptureWriteError(OSError):
    """A sample could not be written to the capture file, for example because the disk is full."""


def counts_from_reader_stats(stats: ReaderStats) -> CaptureCounts:
    """Map reader diagnostics to the end-line counts of a capture.

    The reader counts bytes of an unfinished frame as discarded when it stops, so
    ``incomplete_bytes`` is 0 here.
    """

    return CaptureCounts(
        imu_frames=stats.imu_frames,
        ahrs_frames=stats.ahrs_frames,
        other_frames=stats.unsupported_frames,
        rejected_candidates=stats.decoder_rejected_candidates,
        header_checksum_errors=stats.decoder_header_checksum_errors,
        payload_checksum_errors=stats.decoder_payload_checksum_errors,
        discarded_bytes=stats.decoder_discarded_bytes,
        incomplete_bytes=0,
        dropped_samples=stats.dropped_samples,
    )


async def _finish_in_thread(write: Callable[[N100Sample], None], sample: N100Sample) -> None:
    """Run ``write(sample)`` in a thread; if cancelled, wait for it before raising.

    An error of the write is raised also after a cancellation, instead of the cancellation.
    """

    task = asyncio.ensure_future(asyncio.to_thread(write, sample))
    try:
        await asyncio.shield(task)
    except asyncio.CancelledError:
        # The caller writes the end line next, so the thread must be done with the file.
        while not task.done():
            try:
                await asyncio.wait((task,))
            except asyncio.CancelledError:
                continue
        task.result()
        raise


async def record_samples(
    samples: AsyncIterator[N100Sample],
    writer: CaptureWriter,
    *,
    start_monotonic_s: float,
    count: int | None = None,
    duration_s: float | None = None,
) -> int:
    """Write samples to ``writer`` and return how many were written.

    Host time in the file is ``sample.host_monotonic_s - start_monotonic_s`` in seconds.
    Stops after ``count`` samples, ``duration_s`` seconds after the call (also while no sample
    arrives), or when ``samples`` ends. Cancellation and
    ``KeyboardInterrupt`` propagate; the caller writes the end line in a ``finally`` block.
    Raises :class:`CaptureWriteError` if a row cannot be written, also when that happens while
    the recording stops; the file is then incomplete and should get no end line.

    Each row is written in a worker thread, so a slow disk does not stop the event loop that
    receives serial data: samples wait in the reader's bounded queue, which counts what it drops.
    A row that is being written is always completed, also when the time is up or the call is
    cancelled, so a stalled write delays the stop.
    """

    if count is not None and count <= 0:
        raise ValueError("count must be positive")
    if duration_s is not None and (not math.isfinite(duration_s) or duration_s <= 0):
        raise ValueError("duration_s must be finite and positive")

    written = 0
    failure: CaptureWriteError | None = None

    def write(sample: N100Sample) -> None:
        nonlocal written, failure
        host = sample.host_monotonic_s
        try:
            writer.write_sample(sample, None if host is None else host - start_monotonic_s)
        except OSError as exc:
            failure = CaptureWriteError(f"could not write to the capture: {exc}")
            raise failure from exc
        written += 1

    async def copy() -> None:
        async for sample in samples:
            await _finish_in_thread(write, sample)
            if count is not None and written >= count:
                return

    if duration_s is None:
        await copy()
        return written
    try:
        await asyncio.wait_for(copy(), timeout=duration_s)
    except asyncio.TimeoutError:
        pass
    finally:
        # Up to Python 3.11 wait_for() drops an error that follows a cancellation of its caller.
        if failure is not None:
            raise failure
    return written


__all__ = ["CaptureWriteError", "counts_from_reader_stats", "record_samples"]
