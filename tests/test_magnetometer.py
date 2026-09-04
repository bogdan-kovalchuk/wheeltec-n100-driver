from __future__ import annotations

from collections.abc import Callable
from threading import Event
from typing import cast

import pytest
import serial

from fdilink import (
    MAGNETOMETER_CALIBRATION_2D_COMMAND,
    CalibrationEvent,
    CalibrationState,
    N100CalibrationProtocolError,
    N100MagnetometerClient,
    N100PortBusyError,
    N100TransportError,
    parse_calibration_line,
)


class FakeSerial:
    def __init__(
        self,
        lines: list[bytes] | None = None,
        *,
        write_count: int | None = None,
        before_read: Callable[[int], None] | None = None,
    ) -> None:
        self.lines = list(lines or [])
        self.write_count = write_count
        self.before_read = before_read
        self.writes: list[bytes] = []
        self.read_calls = 0
        self.reset_calls = 0
        self.closed = False

    def reset_input_buffer(self) -> None:
        self.reset_calls += 1

    def write(self, data: bytes) -> int:
        self.writes.append(data)
        return len(data) if self.write_count is None else self.write_count

    def readline(self) -> bytes:
        self.read_calls += 1
        if self.before_read is not None:
            self.before_read(self.read_calls)
        return self.lines.pop(0) if self.lines else b""

    def close(self) -> None:
        self.closed = True


class AdvancingClock:
    def __init__(self) -> None:
        self.now = -1.0

    def __call__(self) -> float:
        self.now += 1.0
        return self.now


def factory_for(fake: FakeSerial) -> Callable[..., FakeSerial]:
    def factory(**_settings: object) -> FakeSerial:
        return fake

    return factory


def test_parser_accepts_only_documented_ack_and_valid_progress() -> None:
    assert parse_calibration_line(b"*#OK\r\n") == CalibrationEvent(
        CalibrationState.ACKNOWLEDGED, "*#OK"
    )
    assert parse_calibration_line("Calibration Now: 0 percent") == CalibrationEvent(
        CalibrationState.IN_PROGRESS, "Calibration Now: 0 percent", 0
    )
    assert parse_calibration_line(b"Now: 100 percent\n") == CalibrationEvent(
        CalibrationState.DEVICE_REPORTED_COMPLETE, "Now: 100 percent", 100
    )


@pytest.mark.parametrize(
    "line",
    [
        b"",
        b"#OK",
        b"Now: -1 percent",
        b"Now: 101 percent",
        b"Now: lots percent",
        b"now: 50 percent",
        b"\xffNow: 50 percent",
    ],
)
def test_parser_ignores_invalid_or_out_of_range_lines(line: bytes) -> None:
    assert parse_calibration_line(line) is None


def test_calibration_writes_one_exact_command_and_reports_events() -> None:
    fake = FakeSerial(
        [
            b"*#OK\r\n",
            b"unrelated status\r\n",
            b"Now: 0 percent\r\n",
            b"Mag calibration Now: 67 percent\r\n",
            b"Now: 100 percent\r\n",
        ]
    )
    callbacks: list[CalibrationEvent] = []
    client = N100MagnetometerClient(
        "COM7", serial_factory=factory_for(fake), clock=lambda: 0.0, sleep=lambda _delay: None
    )

    result = client.calibrate_2d(timeout=10, on_event=callbacks.append)

    assert fake.writes == [MAGNETOMETER_CALIBRATION_2D_COMMAND]
    assert fake.reset_calls == 1
    assert fake.closed
    assert result.state is CalibrationState.DEVICE_REPORTED_COMPLETE
    assert result.device_reported_complete
    assert result.acknowledged
    assert result.last_progress_percent == 100
    assert result.events == tuple(callbacks)
    assert [event.progress_percent for event in callbacks] == [None, 0, 67, 100]


def test_timeout_returns_partial_events_and_closes_serial() -> None:
    fake = FakeSerial([b"*#OK\r\n"])
    client = N100MagnetometerClient(
        "COM7", serial_factory=factory_for(fake), clock=AdvancingClock(), sleep=lambda _delay: None
    )

    result = client.calibrate_2d(timeout=3)

    assert result.state is CalibrationState.TIMED_OUT
    assert result.acknowledged
    assert not result.device_reported_complete
    assert fake.writes == [MAGNETOMETER_CALIBRATION_2D_COMMAND]
    assert fake.closed


def test_pre_cancel_does_not_open_or_write() -> None:
    cancel_event = Event()
    cancel_event.set()
    factory_called = False

    def factory(**_settings: object) -> FakeSerial:
        nonlocal factory_called
        factory_called = True
        return FakeSerial()

    client = N100MagnetometerClient("COM7", serial_factory=factory)
    result = client.calibrate_2d(cancel_event=cancel_event)

    assert result.state is CalibrationState.CANCELLED
    assert result.events == ()
    assert not factory_called


def test_in_flight_cancel_sends_no_extra_command_and_closes_serial() -> None:
    cancel_event = Event()

    def cancel_on_second_read(read_count: int) -> None:
        if read_count == 2:
            cancel_event.set()

    fake = FakeSerial([b"*#OK\r\n", b"Now: 20 percent\r\n"], before_read=cancel_on_second_read)
    client = N100MagnetometerClient("COM7", serial_factory=factory_for(fake), clock=lambda: 0.0)

    result = client.calibrate_2d(cancel_event=cancel_event)

    assert result.state is CalibrationState.CANCELLED
    assert result.acknowledged
    assert result.last_progress_percent is None
    assert fake.writes == [MAGNETOMETER_CALIBRATION_2D_COMMAND]
    assert fake.closed


def test_partial_command_write_is_transport_error_and_serial_is_closed() -> None:
    fake = FakeSerial(write_count=len(MAGNETOMETER_CALIBRATION_2D_COMMAND) - 1)
    client = N100MagnetometerClient("COM7", serial_factory=factory_for(fake))

    with pytest.raises(N100TransportError, match="incomplete"):
        client.calibrate_2d()

    assert fake.writes == [MAGNETOMETER_CALIBRATION_2D_COMMAND]
    assert fake.closed


@pytest.mark.parametrize(
    ("failure_stage", "message"),
    [
        ("reset", "clear stale serial input"),
        ("write", "write the 2D calibration command"),
        ("read", "reading calibration status"),
    ],
)
def test_serial_io_failures_are_typed_and_close_port(failure_stage: str, message: str) -> None:
    class FailingSerial(FakeSerial):
        def reset_input_buffer(self) -> None:
            if failure_stage == "reset":
                raise OSError("reset failed")
            super().reset_input_buffer()

        def write(self, data: bytes) -> int:
            if failure_stage == "write":
                raise serial.SerialException("write failed")
            return super().write(data)

        def readline(self) -> bytes:
            if failure_stage == "read":
                raise OSError("read failed")
            return super().readline()

    fake = FailingSerial()
    client = N100MagnetometerClient("COM7", serial_factory=factory_for(fake))

    with pytest.raises(N100TransportError, match=message):
        client.calibrate_2d()

    assert fake.closed


def test_non_bytes_serial_line_is_protocol_error_and_closes_port() -> None:
    class TextSerial(FakeSerial):
        def readline(self) -> bytes:
            return cast(bytes, "not bytes")

    fake = TextSerial()
    client = N100MagnetometerClient("COM7", serial_factory=factory_for(fake))

    with pytest.raises(N100CalibrationProtocolError, match="must return bytes"):
        client.calibrate_2d()

    assert fake.closed


def test_close_failure_is_transport_error() -> None:
    class CloseFailureSerial(FakeSerial):
        def close(self) -> None:
            raise OSError("close failed")

    fake = CloseFailureSerial([b"Now: 100 percent\r\n"])
    client = N100MagnetometerClient("COM7", serial_factory=factory_for(fake), clock=lambda: 0.0)

    with pytest.raises(N100TransportError, match="close serial port"):
        client.calibrate_2d()


def test_busy_port_retries_then_succeeds_without_real_sleep() -> None:
    fake = FakeSerial([b"Now: 100 percent\r\n"])
    attempts = 0
    sleeps: list[float] = []
    settings: list[dict[str, object]] = []

    def factory(**kwargs: object) -> FakeSerial:
        nonlocal attempts
        attempts += 1
        settings.append(kwargs)
        if attempts < 3:
            raise serial.SerialException("busy")
        return fake

    client = N100MagnetometerClient(
        "COM7",
        busy_retries=2,
        busy_retry_delay=0.25,
        serial_factory=factory,
        clock=lambda: 0.0,
        sleep=sleeps.append,
    )

    result = client.calibrate_2d()

    assert result.device_reported_complete
    assert attempts == 3
    assert sleeps == [0.25, 0.25]
    assert settings[-1] == {
        "port": "COM7",
        "baudrate": 921_600,
        "timeout": 0.1,
        "write_timeout": 1.0,
    }
    assert fake.closed


def test_busy_port_exhaustion_has_typed_error_and_expected_attempt_count() -> None:
    attempts = 0
    sleeps: list[float] = []

    def factory(**_settings: object) -> FakeSerial:
        nonlocal attempts
        attempts += 1
        raise serial.SerialException("busy")

    client = N100MagnetometerClient(
        "COM8",
        busy_retries=2,
        busy_retry_delay=0.25,
        serial_factory=factory,
        sleep=sleeps.append,
    )

    with pytest.raises(N100PortBusyError, match="3 attempt"):
        client.calibrate_2d()

    assert attempts == 3
    assert sleeps == [0.25, 0.25]


def test_serial_closes_when_event_callback_raises() -> None:
    fake = FakeSerial([b"*#OK\r\n"])
    client = N100MagnetometerClient("COM7", serial_factory=factory_for(fake), clock=lambda: 0.0)

    def broken_callback(_event: CalibrationEvent) -> None:
        raise RuntimeError("callback failed")

    with pytest.raises(RuntimeError, match="callback failed"):
        client.calibrate_2d(on_event=broken_callback)

    assert fake.closed


def test_busy_port_retries_oserror_and_respects_cancel_during_backoff() -> None:
    cancel_event = Event()
    attempts = 0

    def factory(**_settings: object) -> FakeSerial:
        nonlocal attempts
        attempts += 1
        raise PermissionError("device busy")

    def sleep_then_cancel(_delay: float) -> None:
        cancel_event.set()

    client = N100MagnetometerClient(
        "COM8",
        busy_retries=3,
        busy_retry_delay=0.1,
        serial_factory=factory,
        sleep=sleep_then_cancel,
    )

    result = client.calibrate_2d(cancel_event=cancel_event)

    assert result.state is CalibrationState.CANCELLED
    assert result.events == ()
    assert attempts == 1


def test_cancel_during_open_attempt_skips_backoff_sleep() -> None:
    cancel_event = Event()
    sleeps: list[float] = []

    def factory(**_settings: object) -> FakeSerial:
        cancel_event.set()
        raise PermissionError("device busy")

    client = N100MagnetometerClient(
        "COM8",
        busy_retries=3,
        busy_retry_delay=1.0,
        serial_factory=factory,
        sleep=sleeps.append,
    )

    result = client.calibrate_2d(cancel_event=cancel_event)

    assert result.state is CalibrationState.CANCELLED
    assert sleeps == []


def test_client_validates_port_and_rejects_bool_timing_parameters() -> None:
    with pytest.raises(ValueError, match="port"):
        N100MagnetometerClient("  ")
    with pytest.raises(ValueError, match="read_poll_interval"):
        N100MagnetometerClient("COM7", read_poll_interval=True)
    with pytest.raises(ValueError, match="write_timeout"):
        N100MagnetometerClient("COM7", write_timeout=True)
    with pytest.raises(ValueError, match="busy_retry_delay"):
        N100MagnetometerClient("COM7", busy_retry_delay=False)

    client = N100MagnetometerClient("COM7", serial_factory=factory_for(FakeSerial()))
    with pytest.raises(ValueError, match="timeout"):
        client.calibrate_2d(timeout=True)
