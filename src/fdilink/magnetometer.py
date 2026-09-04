"""Documented ASCII 2D magnetometer calibration for the WHEELTEC N100."""

from __future__ import annotations

import math
import re
import time
from collections.abc import Callable
from dataclasses import dataclass
from enum import Enum
from typing import Protocol, cast

import serial  # type: ignore[import-untyped]

MAGNETOMETER_CALIBRATION_2D_COMMAND = b"#fmagcal2d\r\n"

_PROGRESS_PATTERN = re.compile(r"\bNow:\s*(\d{1,3})\s+percent\b")


class N100MagnetometerError(Exception):
    """Base class for N100 magnetometer maintenance errors."""


class N100PortBusyError(N100MagnetometerError):
    """Raised when the serial port cannot be opened after configured retries."""


class N100TransportError(N100MagnetometerError):
    """Raised when serial I/O fails or a write is incomplete."""


class N100CalibrationProtocolError(N100MagnetometerError):
    """Raised when the serial transport does not follow the calibration protocol."""


class CalibrationState(str, Enum):
    """States reported during a 2D calibration attempt."""

    ACKNOWLEDGED = "acknowledged"
    IN_PROGRESS = "in_progress"
    DEVICE_REPORTED_COMPLETE = "device_reported_complete"
    TIMED_OUT = "timed_out"
    CANCELLED = "cancelled"


@dataclass(frozen=True, slots=True)
class CalibrationEvent:
    """A recognized acknowledgement or progress report from the device."""

    state: CalibrationState
    line: str
    progress_percent: int | None = None


@dataclass(frozen=True, slots=True)
class CalibrationResult:
    """Result and device events from one calibration attempt.

    Completion means only that the device reported 100 percent. The result does
    not verify persistence in flash.
    """

    state: CalibrationState
    events: tuple[CalibrationEvent, ...]

    @property
    def device_reported_complete(self) -> bool:
        """Return whether the device reported 100 percent completion."""

        return self.state is CalibrationState.DEVICE_REPORTED_COMPLETE

    @property
    def acknowledged(self) -> bool:
        """Return whether an ``*#OK`` acknowledgement was observed."""

        return any(event.state is CalibrationState.ACKNOWLEDGED for event in self.events)

    @property
    def last_progress_percent(self) -> int | None:
        """Return the most recent progress percentage, if any."""

        for event in reversed(self.events):
            if event.progress_percent is not None:
                return event.progress_percent
        return None


class _SerialPort(Protocol):
    def reset_input_buffer(self) -> None: ...
    def write(self, data: bytes) -> int: ...

    def readline(self) -> bytes: ...

    def close(self) -> None: ...


class _SerialFactory(Protocol):
    def __call__(
        self,
        *,
        port: str,
        baudrate: int,
        timeout: float,
        write_timeout: float,
    ) -> _SerialPort: ...


class _CancellationFlag(Protocol):
    def is_set(self) -> bool: ...


def _default_serial_factory(
    *, port: str, baudrate: int, timeout: float, write_timeout: float
) -> _SerialPort:
    return cast(
        _SerialPort,
        serial.Serial(
            port=port,
            baudrate=baudrate,
            timeout=timeout,
            write_timeout=write_timeout,
        ),
    )


def parse_calibration_line(line: bytes | str) -> CalibrationEvent | None:
    """Parse a recognized N100 calibration acknowledgement or progress line.

    Unknown, non-ASCII, and out-of-range input is ignored.
    """

    if isinstance(line, bytes):
        try:
            text = line.decode("ascii")
        except UnicodeDecodeError:
            return None
    else:
        text = line

    text = text.strip()
    if not text.isascii():
        return None
    if text == "*#OK":
        return CalibrationEvent(CalibrationState.ACKNOWLEDGED, text)

    match = _PROGRESS_PATTERN.search(text)
    if match is None:
        return None
    progress = int(match.group(1))
    if not 0 <= progress <= 100:
        return None
    state = (
        CalibrationState.DEVICE_REPORTED_COMPLETE
        if progress == 100
        else CalibrationState.IN_PROGRESS
    )
    return CalibrationEvent(state, text, progress)


def _validate_real_bound(name: str, value: float, *, allow_zero: bool) -> None:
    invalid_type = isinstance(value, bool) or not isinstance(value, (int, float))
    if invalid_type or not math.isfinite(value) or (value < 0 if allow_zero else value <= 0):
        requirement = "finite and non-negative" if allow_zero else "finite and positive"
        raise ValueError(f"{name} must be {requirement}")


class N100MagnetometerClient:
    """Blocking client for the documented N100 2D calibration."""

    def __init__(
        self,
        port: str,
        baudrate: int = 921_600,
        *,
        read_poll_interval: float = 0.1,
        write_timeout: float = 1.0,
        busy_retries: int = 0,
        busy_retry_delay: float = 0.5,
        serial_factory: _SerialFactory | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        if not isinstance(port, str) or not port.strip():
            raise ValueError("port must be a non-empty string")
        if isinstance(baudrate, bool) or not isinstance(baudrate, int) or baudrate <= 0:
            raise ValueError("baudrate must be a positive integer")
        _validate_real_bound("read_poll_interval", read_poll_interval, allow_zero=False)
        _validate_real_bound("write_timeout", write_timeout, allow_zero=False)
        if isinstance(busy_retries, bool) or not isinstance(busy_retries, int) or busy_retries < 0:
            raise ValueError("busy_retries must be a non-negative integer")
        _validate_real_bound("busy_retry_delay", busy_retry_delay, allow_zero=True)

        self.port = port
        self.baudrate = baudrate
        self.read_poll_interval = read_poll_interval
        self.write_timeout = write_timeout
        self.busy_retries = busy_retries
        self.busy_retry_delay = busy_retry_delay
        self._serial_factory = serial_factory or _default_serial_factory
        self._clock = clock
        self._sleep = sleep

    def calibrate_2d(
        self,
        *,
        timeout: float = 180.0,
        cancel_event: _CancellationFlag | None = None,
        on_event: Callable[[CalibrationEvent], None] | None = None,
    ) -> CalibrationResult:
        """Run the documented 2D calibration until completion, timeout, or cancellation.

        Cancellation is cooperative: no undocumented abort command is sent. A
        completion result means only that the device reported 100 percent. The
        client sends no separate save command; the documented device workflow
        handles saving and exit.
        """

        _validate_real_bound("timeout", timeout, allow_zero=False)
        if self._cancelled(cancel_event):
            return CalibrationResult(CalibrationState.CANCELLED, ())

        connection = self._open_serial(cancel_event)
        if connection is None:
            return CalibrationResult(CalibrationState.CANCELLED, ())
        if self._cancelled(cancel_event):
            self._close(connection)
            return CalibrationResult(CalibrationState.CANCELLED, ())

        try:
            result = self._run_calibration(
                connection,
                timeout=timeout,
                cancel_event=cancel_event,
                on_event=on_event,
            )
        except BaseException:
            self._close_after_error(connection)
            raise

        self._close(connection)
        return result

    def _open_serial(self, cancel_event: _CancellationFlag | None) -> _SerialPort | None:
        for attempt in range(self.busy_retries + 1):
            if self._cancelled(cancel_event):
                return None
            try:
                return self._serial_factory(
                    port=self.port,
                    baudrate=self.baudrate,
                    timeout=self.read_poll_interval,
                    write_timeout=self.write_timeout,
                )
            except (OSError, serial.SerialException) as exc:
                if self._cancelled(cancel_event):
                    return None
                if attempt == self.busy_retries:
                    raise N100PortBusyError(
                        f"could not open serial port {self.port!r} after {attempt + 1} attempt(s)"
                    ) from exc
                self._sleep(self.busy_retry_delay)
        raise AssertionError("serial retry loop terminated unexpectedly")

    def _run_calibration(
        self,
        connection: _SerialPort,
        *,
        timeout: float,
        cancel_event: _CancellationFlag | None,
        on_event: Callable[[CalibrationEvent], None] | None,
    ) -> CalibrationResult:
        try:
            connection.reset_input_buffer()
        except (OSError, serial.SerialException) as exc:
            raise N100TransportError("failed to clear stale serial input") from exc

        try:
            written = connection.write(MAGNETOMETER_CALIBRATION_2D_COMMAND)
        except (OSError, serial.SerialException) as exc:
            raise N100TransportError("failed to write the 2D calibration command") from exc
        if written != len(MAGNETOMETER_CALIBRATION_2D_COMMAND):
            raise N100TransportError(
                "incomplete 2D calibration command write: "
                f"expected {len(MAGNETOMETER_CALIBRATION_2D_COMMAND)} bytes, wrote {written}"
            )

        deadline = self._clock() + timeout
        events: list[CalibrationEvent] = []
        while True:
            if self._cancelled(cancel_event):
                return CalibrationResult(CalibrationState.CANCELLED, tuple(events))
            if self._clock() >= deadline:
                return CalibrationResult(CalibrationState.TIMED_OUT, tuple(events))

            try:
                raw_line = connection.readline()
            except (OSError, serial.SerialException) as exc:
                raise N100TransportError("failed while reading calibration status") from exc
            if not isinstance(raw_line, bytes):
                raise N100CalibrationProtocolError("serial readline() must return bytes")
            if self._cancelled(cancel_event):
                return CalibrationResult(CalibrationState.CANCELLED, tuple(events))

            event = parse_calibration_line(raw_line)
            if event is None:
                continue
            events.append(event)
            if on_event is not None:
                on_event(event)
            if event.state is CalibrationState.DEVICE_REPORTED_COMPLETE:
                return CalibrationResult(CalibrationState.DEVICE_REPORTED_COMPLETE, tuple(events))

    @staticmethod
    def _cancelled(cancel_event: _CancellationFlag | None) -> bool:
        return cancel_event is not None and cancel_event.is_set()

    @staticmethod
    def _close_after_error(connection: _SerialPort) -> None:
        try:
            connection.close()
        except (OSError, serial.SerialException):
            pass

    @staticmethod
    def _close(connection: _SerialPort) -> None:
        try:
            connection.close()
        except (OSError, serial.SerialException) as exc:
            raise N100TransportError("failed to close serial port") from exc


__all__ = [
    "MAGNETOMETER_CALIBRATION_2D_COMMAND",
    "CalibrationEvent",
    "CalibrationResult",
    "CalibrationState",
    "N100CalibrationProtocolError",
    "N100MagnetometerClient",
    "N100MagnetometerError",
    "N100PortBusyError",
    "N100TransportError",
    "parse_calibration_line",
]
