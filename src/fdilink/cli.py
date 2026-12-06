"""Command-line access to N100 telemetry, captures, analysis and magnetometer calibration."""

from __future__ import annotations

import argparse
import asyncio
import io
import math
import sys
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, nullcontext, suppress
from datetime import datetime, timezone
from importlib import import_module
from pathlib import Path
from typing import BinaryIO, TextIO, cast

from . import __version__
from .async_reader import AsyncIMUReader, ReaderStats
from .capture import CaptureCounts, CaptureFormatError, CaptureWriter
from .codec import FDILinkFrame, FrameDecoder
from .magnetometer import (
    CalibrationEvent,
    N100MagnetometerClient,
    N100MagnetometerError,
    N100PortCloseError,
)
from .models import AhrsSample, ImuSample, Vector3, decode_ahrs, decode_imu
from .protocol import PacketId
from .record import CaptureWriteError, counts_from_reader_stats, record_samples

DEFAULT_BAUDRATE = 921_600
# Bytes read from a file per decoder feed; keeps memory bounded for large captures.
DECODE_CHUNK_SIZE = 4096
# Consecutive failed port opens before `monitor` exits with an error. With the reader's
# default 0.5 s reconnect delay a missing or wrong port fails in about one second, while a
# single failed reopen after a USB reconnect is still retried.
MONITOR_MAX_CONNECT_FAILURES = 3
# Samples the reader may queue while the recorder writes in a thread. A full queue drops the
# oldest sample and counts it, so a slow disk shows up as dropped samples in the capture's end line.
RECORD_QUEUE_SIZE = 1024


def _single_line(value: str, name: str) -> None:
    # Port and file names go into single-line metadata of the capture and into the report.
    if "\n" in value or "\r" in value:
        raise argparse.ArgumentTypeError(f"{name} must not contain a line break")


def _non_empty_port(value: str) -> str:
    if not value.strip():
        raise argparse.ArgumentTypeError("port must be a non-empty string")
    _single_line(value, "port")
    return value


def _non_empty_path(value: str) -> Path:
    # Path("") is the current directory, which would give a confusing error later.
    if not value.strip():
        raise argparse.ArgumentTypeError("file name must be a non-empty string")
    _single_line(value, "file name")
    return Path(value)


def _positive_float(value: str) -> float:
    try:
        number = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be a positive number") from exc
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("value must be a positive number")
    return number


def _positive_int(value: str) -> int:
    try:
        number = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("value must be a positive integer") from exc
    if number <= 0:
        raise argparse.ArgumentTypeError("value must be a positive integer")
    return number


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="fdilink", description="Read a WHEELTEC N100 sensor.")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    subparsers = parser.add_subparsers(dest="command", required=True)

    monitor = subparsers.add_parser("monitor", help="print live IMU and AHRS samples")
    monitor.add_argument(
        "port",
        metavar="PORT",
        type=_non_empty_port,
        help="serial port, for example COM7 or /dev/ttyUSB0",
    )
    monitor.add_argument("--baudrate", type=_positive_int, default=DEFAULT_BAUDRATE)
    monitor.add_argument("--count", type=_positive_int, help="stop after this many samples")

    decode = subparsers.add_parser(
        "decode", help="print IMU and AHRS samples from a file of raw FDI-Link bytes"
    )
    decode.add_argument(
        "file", metavar="FILE", type=_non_empty_path, help="file of raw FDI-Link bytes"
    )
    decode.add_argument(
        "--csv",
        metavar="OUTPUT",
        type=_non_empty_path,
        help="write the samples to a capture CSV instead of printing them",
    )
    decode.add_argument(
        "--force", action="store_true", help="overwrite the --csv OUTPUT if it exists"
    )

    record = subparsers.add_parser(
        "record", help="write live IMU and AHRS samples to a capture CSV until stopped"
    )
    record.add_argument(
        "port",
        metavar="PORT",
        type=_non_empty_port,
        help="serial port, for example COM7 or /dev/ttyUSB0",
    )
    record.add_argument(
        "-o", "--output", required=True, type=_non_empty_path, help="capture CSV to write"
    )
    record.add_argument("--baudrate", type=_positive_int, default=DEFAULT_BAUDRATE)
    record.add_argument(
        "--duration", type=_positive_float, metavar="SECONDS", help="stop after this time"
    )
    record.add_argument("--count", type=_positive_int, help="stop after this many samples")
    record.add_argument(
        "--force", action="store_true", help="overwrite OUTPUT if it exists (default: refuse)"
    )

    analyze = subparsers.add_parser(
        "analyze", help="write a data-quality report for a capture CSV (needs the analysis extra)"
    )
    analyze.add_argument("capture", metavar="CAPTURE", type=_non_empty_path, help="capture CSV")
    analyze.add_argument(
        "--output-dir",
        type=_non_empty_path,
        help="report directory (default: CAPTURE name with '-report' next to it)",
    )
    analyze.add_argument(
        "--rate",
        type=_positive_float,
        metavar="HZ",
        help="nominal output rate of both packet types; default: estimated per type from the "
        "device timestamps",
    )

    calibrate = subparsers.add_parser(
        "calibrate", help="run documented 2D magnetometer calibration"
    )
    calibrate.add_argument(
        "port",
        metavar="PORT",
        type=_non_empty_port,
        help="serial port, for example COM7 or /dev/ttyUSB0",
    )
    calibrate.add_argument("--baudrate", type=_positive_int, default=DEFAULT_BAUDRATE)
    calibrate.add_argument("--timeout", type=_positive_int, default=180, metavar="SECONDS")
    return parser


def _vector(value: Vector3) -> str:
    return f"({value.x:.3f},{value.y:.3f},{value.z:.3f})"


def _format_sample(sample: ImuSample | AhrsSample) -> str:
    if isinstance(sample, ImuSample):
        return (
            f"IMU seq={sample.sequence} gyro={_vector(sample.gyroscope_rad_s)} rad/s "
            f"accel={_vector(sample.accelerometer_m_s2)} m/s^2 "
            f"mag={_vector(sample.magnetometer_mg)} mG"
        )
    angles = sample.orientation_rad
    return (
        f"AHRS seq={sample.sequence} rate={_vector(sample.angular_rate_rad_s)} rad/s "
        f"rph=({angles.roll:.3f},{angles.pitch:.3f},{angles.heading:.3f}) rad"
    )


async def _monitor(port: str, baudrate: int, count: int | None) -> int:
    received = 0
    async with AsyncIMUReader(
        port, baudrate, max_connect_failures=MONITOR_MAX_CONNECT_FAILURES
    ) as reader:
        async for sample in reader:
            print(_format_sample(sample), flush=True)
            received += 1
            if count is not None and received >= count:
                break
    return 0


def _counts_line(counts: CaptureCounts) -> str:
    other_rejections = (
        counts.rejected_candidates - counts.header_checksum_errors - counts.payload_checksum_errors
    )
    return (
        f"Frames: {counts.imu_frames} IMU, {counts.ahrs_frames} AHRS, {counts.other_frames} "
        f"other. Rejected candidates: {counts.rejected_candidates} (header CRC8 "
        f"{counts.header_checksum_errors}, payload CRC16 {counts.payload_checksum_errors}, "
        f"other {other_rejections}). Discarded bytes: {counts.discarded_bytes}. "
        f"Incomplete bytes at end: {counts.incomplete_bytes}."
    )


def _utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _file_frames(stream: BinaryIO, decoder: FrameDecoder) -> Iterator[FDILinkFrame]:
    while chunk := stream.read(DECODE_CHUNK_SIZE):
        yield from decoder.feed(chunk)
    yield from decoder.finish()


def _decode_file(path: Path, csv_path: Path | None, *, force: bool = False) -> int:
    if csv_path is not None and csv_path.exists() and path.exists() and csv_path.samefile(path):
        # Opening the CSV for writing would empty the input before it is read.
        print(f"Error: {csv_path} is the input file; give another name for --csv.", file=sys.stderr)
        return 1
    decoder = FrameDecoder()
    imu_frames = ahrs_frames = other_frames = 0
    writer: CaptureWriter | None = None
    with path.open("rb") as stream, _open_capture(csv_path, force) as output:
        if output is not None:
            metadata = {
                "driver_version": __version__,
                "decode_time_utc": _utc_now(),
                "source": "file",
                "file": path.name,
            }
            writer = CaptureWriter(output, metadata)
        for frame in _file_frames(stream, decoder):
            sample: ImuSample | AhrsSample
            if frame.packet_id == PacketId.IMU:
                imu_frames += 1
                sample = decode_imu(frame)
            elif frame.packet_id == PacketId.AHRS:
                ahrs_frames += 1
                sample = decode_ahrs(frame)
            else:
                other_frames += 1
                continue
            if writer is None:
                print(_format_sample(sample))
            else:
                writer.write_sample(sample, None)
        counts = CaptureCounts(
            imu_frames=imu_frames,
            ahrs_frames=ahrs_frames,
            other_frames=other_frames,
            rejected_candidates=decoder.rejected_candidates,
            header_checksum_errors=decoder.header_checksum_errors,
            payload_checksum_errors=decoder.payload_checksum_errors,
            discarded_bytes=decoder.discarded_bytes,
            incomplete_bytes=len(decoder.buffered_bytes),
            dropped_samples=0,
        )
        if writer is not None:
            writer.finish(counts)
    print(_counts_line(counts))
    return 0


def _create_capture(path: Path, force: bool) -> TextIO | None:
    """Create ``path`` for writing; return None if it exists and ``force`` allows to replace it."""

    try:
        # Mode "x" refuses an existing file, so an earlier capture is not overwritten.
        return path.open("x", encoding="utf-8", newline="")
    except FileExistsError:
        if not force:
            raise FileExistsError(
                f"{path} exists; give another name or add --force to overwrite it."
            ) from None
    return None


class _ReplacedFile(io.TextIOBase):
    """Text output that replaces an existing file, but not before there is something to keep.

    Text is held in memory until :meth:`replace_at_next_write`; the write after that empties
    the file. Without one the file keeps its old content.
    """

    def __init__(self, path: Path) -> None:
        super().__init__()
        self._path = path
        self._held: list[str] = []
        self._holding = True
        self._stream: TextIO | None = None
        # Opening for appending changes nothing, but a file that cannot be written fails now.
        with path.open("ab"):
            pass

    @property
    def started(self) -> bool:
        """Whether the old content is gone."""

        return self._stream is not None

    def replace_at_next_write(self) -> None:
        self._holding = False

    def write(self, text: str) -> int:
        if self._holding:
            self._held.append(text)
            return len(text)
        if self.closed:
            raise ValueError("I/O operation on closed file")
        if self._stream is None:
            self._stream = self._path.open("w", encoding="utf-8", newline="")
            self._stream.write("".join(self._held))
        return self._stream.write(text)

    def flush(self) -> None:
        if self._stream is not None:
            self._stream.flush()

    def close(self) -> None:
        stream, self._stream = self._stream, None
        try:
            if stream is not None:
                stream.close()
        finally:
            super().close()


def _open_capture(path: Path | None, force: bool) -> AbstractContextManager[TextIO | None]:
    if path is None:
        return nullcontext()
    return _create_capture(path, force) or path.open("w", encoding="utf-8", newline="")


async def _record(
    port: str,
    baudrate: int,
    output: Path,
    *,
    duration: float | None,
    count: int | None,
    reader_factory: Callable[..., AsyncIMUReader] | None = None,
    force: bool = False,
) -> int:
    created = _create_capture(output, force)
    replaced = _ReplacedFile(output) if created is None else None
    stream = created or cast(TextIO, replaced)
    never_opened = False
    try:
        with stream:
            reader = (reader_factory or AsyncIMUReader)(
                port,
                baudrate,
                queue_size=RECORD_QUEUE_SIZE,
                max_connect_failures=MONITOR_MAX_CONNECT_FAILURES,
            )
            metadata = {
                "driver_version": __version__,
                "start_time_utc": _utc_now(),
                "source": "serial",
                "port": port,
                "baudrate": str(baudrate),
                "host_time": "seconds since start, host monotonic clock at decode",
            }
            writer = CaptureWriter(stream, metadata)
            if replaced is not None:
                replaced.replace_at_next_write()
            start = time.monotonic()
            write_failed = False
            try:
                async with reader:
                    try:
                        await record_samples(
                            reader,
                            writer,
                            start_monotonic_s=start,
                            count=count,
                            duration_s=duration,
                        )
                    except CaptureWriteError:
                        write_failed = True
                        raise
            finally:
                # Also when --duration or Ctrl-C ends the retries of a port that does not open.
                # A port that opened and stayed silent gives a capture without rows.
                stats = reader.stats
                never_opened = stats.connections_opened == 0
                if not never_opened:
                    _finish_recording(writer, stats, output.name, write_failed, replaced)
            if never_opened:
                reason = stats.last_error or "no attempt has ended yet"
                raise ConnectionError(f"serial port {port!r} was not opened: {reason}")
    finally:
        # A port that never opened leaves nothing worth keeping, and the empty file would make
        # the corrected command refuse the same name. An earlier file is still as it was.
        if never_opened and created is not None:
            with suppress(OSError):
                output.unlink()
    return 0


def _finish_recording(
    writer: CaptureWriter,
    stats: ReaderStats,
    name: str,
    write_failed: bool,
    replaced: _ReplacedFile | None,
) -> None:
    """Write the end line and print the summary; after a failed write, only say so."""

    counts = counts_from_reader_stats(stats)
    rows = writer.imu_rows + writer.ahrs_rows
    reception = f"{_counts_line(counts)} Reconnect attempts: {stats.reconnects}."
    error: OSError | None = None
    if not write_failed:
        try:
            writer.finish(counts)
        except OSError as exc:
            # Rows are buffered, so a full disk can show only when the end line is flushed.
            error = exc
    if write_failed or error is not None:
        if replaced is not None and not replaced.started:
            outcome = f"{name} was not changed: it could not be opened to write."
        else:
            # Rows still in the file buffer may be lost too, so the file must not look complete.
            outcome = (
                f"{name} is incomplete and has no end line: a write failed after {rows} samples."
            )
        print(
            f"{outcome} {reception} Dropped samples: {counts.dropped_samples}.",
            flush=True,
        )
        if error is not None:
            raise error
        return
    print(
        f"Wrote {rows} samples to {name}. {reception} "
        f"Still queued at stop: {counts.unwritten_samples(rows)}. "
        f"Dropped samples: {counts.dropped_samples}.",
        flush=True,
    )


def _analyze(capture: Path, output_dir: Path | None, rate: float | None) -> int:
    try:
        # The plots import matplotlib; loading them here reports a missing one before any work.
        import_module("fdilink.analysis.plots")
        from .analysis.report import OUTPUT_NAMES, NominalRateError, run_analysis
    except ImportError as exc:
        print(
            f"Error: 'fdilink analyze' needs the analysis extra ({exc}). From the repository "
            'root, install it with python -m pip install ".[analysis]".',
            file=sys.stderr,
        )
        return 1
    if output_dir is None:
        output_dir = capture.with_name(capture.stem + "-report")
    # File identity, not the name: a report file may be a link to the capture, and a name can
    # differ in case only on Windows and macOS.
    outputs = [output_dir / name for name in OUTPUT_NAMES]
    if capture.exists() and any(path.exists() and capture.samefile(path) for path in outputs):
        print(
            f"Error: the report would overwrite the capture {capture}; give another --output-dir.",
            file=sys.stderr,
        )
        return 1
    try:
        lines = run_analysis(capture, output_dir, nominal_rate_hz=rate)
    except NominalRateError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    for line in lines:
        print(line)
    return 0


def _print_calibration_event(event: CalibrationEvent) -> None:
    if event.progress_percent is None:
        print("Calibration acknowledged.", flush=True)
    else:
        print(f"Calibration progress: {event.progress_percent}%", flush=True)


def _calibrate(port: str, baudrate: int, timeout: int) -> int:
    client = N100MagnetometerClient(port, baudrate)
    try:
        result = client.calibrate_2d(timeout=timeout, on_event=_print_calibration_event)
    except N100PortCloseError as exc:
        # The device's report stands; the close failure is reported but does not replace it.
        print(f"Warning: {exc}", file=sys.stderr)
        result = exc.result
    if result.device_reported_complete:
        print("Calibration complete (device reported 100%).")
        return 0
    print(f"Calibration did not complete: {result.state.value}.", file=sys.stderr)
    return 1


def main(argv: Sequence[str] | None = None) -> int:
    """Run the ``fdilink`` command-line interface."""

    args = _parser().parse_args(argv)
    try:
        if args.command == "monitor":
            return asyncio.run(_monitor(args.port, args.baudrate, args.count))
        if args.command == "decode":
            return _decode_file(args.file, args.csv, force=args.force)
        if args.command == "record":
            return asyncio.run(
                _record(
                    args.port,
                    args.baudrate,
                    args.output,
                    duration=args.duration,
                    count=args.count,
                    force=args.force,
                )
            )
        if args.command == "analyze":
            return _analyze(args.capture, args.output_dir, args.rate)
        return _calibrate(args.port, args.baudrate, args.timeout)
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
        return 130
    except (N100MagnetometerError, OSError, CaptureFormatError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
