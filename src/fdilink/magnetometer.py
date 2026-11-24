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

from .codec import FDILinkError, PayloadChecksumError, crc8, parse_frame
from .protocol import FRAME_OVERHEAD, FRAME_START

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


class N100PortCloseError(N100TransportError):
    """Raised when the port cannot be closed after a calibration attempt ended.

    ``result`` holds what the device reported before the close failed, so a device that
    reported 100 percent is not shown as a failed calibration.
    """

    def __init__(self, message: str, result: CalibrationResult) -> None:
        super().__init__(message)
        self.result = result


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

    @property
    def in_waiting(self) -> int: ...

    def read(self, size: int) -> bytes: ...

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


# Bytes of an unfinished line kept between reads. The longest documented device line, the
# vendor's progress example, is 121 bytes; 256 bytes keeps such a line whole while binary
# telemetry without a line ending cannot grow the buffer.
_MAX_PENDING_LINE_BYTES = 256
# The device's replies are ASCII, so any byte from 0x80 up ends one: the start (0xFC) and end
# (0xFD) bytes of every FDI-Link frame, and the full stop "。" that follows "percent" in the
# vendor's progress example, in UTF-8 or GBK.
_LINE_ENDING = re.compile(rb"[\r\n\x80-\xff]")


class _TelemetryFilter:
    """Remove complete FDI-Link frames, so their payload is not read as reply text.

    A frame with a valid header, length and end marker but a damaged payload is removed too: text
    from damaged data is no evidence of a reply. A removed frame leaves its start byte, which ends
    a line. A possible frame is held until it is complete (at most ``MAX_FRAME_LENGTH`` bytes);
    bytes that turn out not to be a frame pass through unchanged.
    """

    def __init__(self) -> None:
        self._held = bytearray()

    def feed(self, data: bytes) -> bytes:
        self._held.extend(data)
        text = bytearray()
        while self._held:
            start = self._held.find(FRAME_START)
            if start < 0:
                return bytes(text) + self.release()
            text += self._held[:start]
            del self._held[:start]
            if len(self._held) < 5:
                break
            length = 1
            if crc8(self._held[:4]) == self._held[4]:
                frame_length = self._held[2] + FRAME_OVERHEAD
                if len(self._held) < frame_length:
                    break
                try:
                    parse_frame(self._held[:frame_length])
                except PayloadChecksumError:
                    length = frame_length
                except FDILinkError:
                    pass
                else:
                    length = frame_length
            text.append(FRAME_START)
            del self._held[:length]
        return bytes(text)

    def release(self) -> bytes:
        """Return and clear the held bytes: no frame is being received any more."""

        held = bytes(self._held)
        self._held.clear()
        return held


class _LineSplitter:
    """Join serial reads into ASCII lines that end with CR, LF or a non-ASCII byte."""

    def __init__(self) -> None:
        self._pending = bytearray()

    @property
    def pending(self) -> bytes:
        return bytes(self._pending)

    def feed(self, data: bytes) -> list[bytes]:
        self._pending.extend(data)
        *complete, unfinished = _LINE_ENDING.split(self._pending)
        self._pending = bytearray(unfinished[-_MAX_PENDING_LINE_BYTES:])
        return [line for line in complete if line]

    def take_complete_progress(self) -> bytes | None:
        """Return and clear the pending text if it is a whole progress report.

        Called when a read returned no bytes. "Now: N percent" already holds the whole
        number, so it cannot become another report; text such as "Now: 10" or "*#OK" can
        still continue and stays pending.
        """

        event = parse_calibration_line(self.pending)
        if event is None or event.progress_percent is None:
            return None
        line = self.pending
        self._pending.clear()
        return line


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
            cancelled = CalibrationResult(CalibrationState.CANCELLED, ())
            self._close(connection, cancelled)
            return cancelled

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

        self._close(connection, result)
        return result

    def _open_serial(self, cancel_event: _CancellationFlag | None) -> _SerialPort | None:
        attempts = 0
        while True:
            if self._cancelled(cancel_event):
                return None
            attempts += 1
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
                if attempts > self.busy_retries:
                    raise N100PortBusyError(
                        f"could not open serial port {self.port!r} after {attempts} attempt(s)"
                    ) from exc
                self._sleep(self.busy_retry_delay)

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
        telemetry = _TelemetryFilter()
        lines = _LineSplitter()
        while True:
            if self._cancelled(cancel_event):
                return CalibrationResult(CalibrationState.CANCELLED, tuple(events))
            if self._clock() >= deadline:
                return CalibrationResult(CalibrationState.TIMED_OUT, tuple(events))

            try:
                # Not readline(): it returns at a line feed or after a silent read timeout, so
                # steady telemetry could keep it past the deadline. read() waits for one byte
                # at most and takes what has already arrived.
                received = connection.read(max(1, connection.in_waiting))
            except (OSError, serial.SerialException) as exc:
                raise N100TransportError("failed while reading calibration status") from exc
            if not isinstance(received, bytes):
                raise N100CalibrationProtocolError("serial read() must return bytes")
            if self._cancelled(cancel_event):
                return CalibrationResult(CalibrationState.CANCELLED, tuple(events))
            if self._clock() >= deadline:
                # A reply that a read returned after the deadline came too late.
                return CalibrationResult(CalibrationState.TIMED_OUT, tuple(events))

            # A read without bytes ends a held frame: telemetry does not pause inside one.
            complete_lines = lines.feed(
                telemetry.feed(received) if received else telemetry.release()
            )
            if not received:
                silent_line = lines.take_complete_progress()
                if silent_line is not None:
                    complete_lines.append(silent_line)
            for line in complete_lines:
                event = parse_calibration_line(line)
                if event is None:
                    continue
                events.append(event)
                if on_event is not None:
                    on_event(event)
                if event.state is CalibrationState.DEVICE_REPORTED_COMPLETE:
                    return CalibrationResult(
                        CalibrationState.DEVICE_REPORTED_COMPLETE, tuple(events)
                    )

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
    def _close(connection: _SerialPort, result: CalibrationResult) -> None:
        try:
            connection.close()
        except (OSError, serial.SerialException) as exc:
            raise N100PortCloseError("failed to close serial port", result) from exc


__all__ = [
    "MAGNETOMETER_CALIBRATION_2D_COMMAND",
    "CalibrationEvent",
    "CalibrationResult",
    "CalibrationState",
    "N100CalibrationProtocolError",
    "N100MagnetometerClient",
    "N100MagnetometerError",
    "N100PortBusyError",
    "N100PortCloseError",
    "N100TransportError",
    "parse_calibration_line",
]
