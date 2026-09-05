"""Command-line access to N100 telemetry and magnetometer calibration."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence

from . import __version__
from .async_reader import AsyncIMUReader
from .magnetometer import (
    CalibrationEvent,
    N100MagnetometerClient,
    N100MagnetometerError,
)
from .models import AhrsSample, ImuSample, Vector3

DEFAULT_BAUDRATE = 921_600


def _non_empty_port(value: str) -> str:
    if not value.strip():
        raise argparse.ArgumentTypeError("port must be a non-empty string")
    return value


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
    async with AsyncIMUReader(port, baudrate) as reader:
        async for sample in reader:
            print(_format_sample(sample), flush=True)
            received += 1
            if count is not None and received >= count:
                break
    return 0


def _print_calibration_event(event: CalibrationEvent) -> None:
    if event.progress_percent is None:
        print("Calibration acknowledged.", flush=True)
    else:
        print(f"Calibration progress: {event.progress_percent}%", flush=True)


def _calibrate(port: str, baudrate: int, timeout: int) -> int:
    client = N100MagnetometerClient(port, baudrate)
    result = client.calibrate_2d(timeout=timeout, on_event=_print_calibration_event)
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
        return _calibrate(args.port, args.baudrate, args.timeout)
    except KeyboardInterrupt:
        print("Stopped.", file=sys.stderr)
        return 130
    except (N100MagnetometerError, OSError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
