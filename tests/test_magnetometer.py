from __future__ import annotations

import struct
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
    N100PortCloseError,
    N100TransportError,
    PacketId,
    build_frame,
    magnetometer,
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

    @property
    def in_waiting(self) -> int:
        return len(self.lines[0]) if self.lines else 0

    def read(self, size: int) -> bytes:
        del size
        self.read_calls += 1
        if self.before_read is not None:
            self.before_read(self.read_calls)
        return self.lines.pop(0) if self.lines else b""

    def close(self) -> None:
        self.closed = True


class AdvancingClock:
    """The client asks for the time before and after each read, so one read takes one second."""

    def __init__(self) -> None:
        self.now = -0.5

    def __call__(self) -> float:
        self.now += 0.5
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
        "Now: 50 percent \u00e9",
    ],
)
def test_parser_ignores_invalid_or_out_of_range_lines(line: bytes | str) -> None:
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

        def read(self, size: int) -> bytes:
            if failure_stage == "read":
                raise OSError("read failed")
            return super().read(size)

    fake = FailingSerial()
    client = N100MagnetometerClient("COM7", serial_factory=factory_for(fake))

    with pytest.raises(N100TransportError, match=message):
        client.calibrate_2d()

    assert fake.closed


def test_non_bytes_serial_line_is_protocol_error_and_closes_port() -> None:
    class TextSerial(FakeSerial):
        def read(self, size: int) -> bytes:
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

    with pytest.raises(N100TransportError, match="close serial port") as raised:
        client.calibrate_2d()

    # The device result is not lost: the close error carries it.
    assert isinstance(raised.value, N100PortCloseError)
    assert raised.value.result.device_reported_complete
    assert raised.value.result.last_progress_percent == 100
    assert isinstance(raised.value.__cause__, OSError)


def test_close_failure_after_timeout_carries_the_timeout_result() -> None:
    class CloseFailureSerial(FakeSerial):
        def close(self) -> None:
            raise serial.SerialException("close failed")

    fake = CloseFailureSerial([b"*#OK\r\n"])
    client = N100MagnetometerClient(
        "COM7", serial_factory=factory_for(fake), clock=AdvancingClock()
    )

    with pytest.raises(N100PortCloseError) as raised:
        client.calibrate_2d(timeout=3)

    assert raised.value.result.state is CalibrationState.TIMED_OUT
    assert raised.value.result.acknowledged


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
    with pytest.raises(ValueError, match="baudrate"):
        N100MagnetometerClient("COM7", baudrate=0)
    with pytest.raises(ValueError, match="busy_retries"):
        N100MagnetometerClient("COM7", busy_retries=-1)
    with pytest.raises(ValueError, match="read_poll_interval"):
        N100MagnetometerClient("COM7", read_poll_interval=True)
    with pytest.raises(ValueError, match="write_timeout"):
        N100MagnetometerClient("COM7", write_timeout=True)
    with pytest.raises(ValueError, match="busy_retry_delay"):
        N100MagnetometerClient("COM7", busy_retry_delay=False)

    client = N100MagnetometerClient("COM7", serial_factory=factory_for(FakeSerial()))
    with pytest.raises(ValueError, match="timeout"):
        client.calibrate_2d(timeout=True)


def test_cancel_after_successful_open_closes_port_without_writing() -> None:
    cancel_event = Event()
    fake = FakeSerial([b"*#OK\r\n"])

    def factory(**_settings: object) -> FakeSerial:
        cancel_event.set()
        return fake

    client = N100MagnetometerClient("COM7", serial_factory=factory)
    result = client.calibrate_2d(cancel_event=cancel_event)

    assert result.state is CalibrationState.CANCELLED
    assert result.events == ()
    assert fake.writes == []
    assert fake.reset_calls == 0
    assert fake.closed


def test_cancel_before_next_read_keeps_events_and_skips_read() -> None:
    cancel_event = Event()
    fake = FakeSerial([b"*#OK\r\n", b"Now: 100 percent\r\n"])
    client = N100MagnetometerClient("COM7", serial_factory=factory_for(fake), clock=lambda: 0.0)

    def cancel_after_event(_event: CalibrationEvent) -> None:
        cancel_event.set()

    result = client.calibrate_2d(cancel_event=cancel_event, on_event=cancel_after_event)

    assert result.state is CalibrationState.CANCELLED
    assert result.acknowledged
    assert fake.read_calls == 1
    assert fake.closed


def test_close_failure_after_read_error_keeps_the_read_error() -> None:
    class BrokenSerial(FakeSerial):
        def read(self, size: int) -> bytes:
            raise serial.SerialException("read failed")

        def close(self) -> None:
            self.closed = True
            raise OSError("close failed")

    fake = BrokenSerial()
    client = N100MagnetometerClient("COM7", serial_factory=factory_for(fake))

    with pytest.raises(N100TransportError, match="reading calibration status"):
        client.calibrate_2d()

    assert fake.closed


def run_lines(lines: list[bytes]) -> tuple[CalibrationState, list[int | None], bool]:
    fake = FakeSerial(lines)
    client = N100MagnetometerClient(
        "COM7", serial_factory=factory_for(fake), clock=AdvancingClock(), sleep=lambda _d: None
    )
    result = client.calibrate_2d(timeout=len(lines) + 2)
    assert fake.closed
    return (
        result.state,
        [event.progress_percent for event in result.events],
        result.acknowledged,
    )


def test_progress_line_split_by_read_timeout_is_joined_before_parsing() -> None:
    # A read returns the bytes that have arrived, so a line can end in the middle.
    state, progress, acknowledged = run_lines([b"*#OK\r\n", b"Now: 10", b"0 percent\r\n"])

    assert state is CalibrationState.DEVICE_REPORTED_COMPLETE
    assert progress == [None, 100]
    assert acknowledged


def test_partial_line_is_not_parsed_until_its_line_ending_arrives() -> None:
    state, progress, _ = run_lines([b"Now: 5", b"", b"0 percent\r\n", b"Now: 1"])

    assert state is CalibrationState.TIMED_OUT
    assert progress == [50]


@pytest.mark.parametrize("ending", [b"\r\n", b"\n", b"\r"])
def test_progress_lines_accept_cr_lf_or_crlf_endings(ending: bytes) -> None:
    state, progress, _ = run_lines([b"Now: 40 percent" + ending + b"Now: 100 percent" + ending])

    assert state is CalibrationState.DEVICE_REPORTED_COMPLETE
    assert progress == [40, 100]


def test_ack_after_binary_telemetry_on_the_same_line_is_recognised() -> None:
    # Before the command takes effect the device streams binary FDI-Link frames. Every frame
    # ends with 0xFD, so the ASCII text after the last non-ASCII byte is the device's reply.
    telemetry = build_frame(PacketId.IMU, struct.pack("<12fq", *range(12), 5))
    assert telemetry[-1] == 0xFD

    state, progress, acknowledged = run_lines(
        [telemetry + b"*#OK\r\n", telemetry + b"Now: 100 percent\r\n"]
    )

    assert acknowledged
    assert state is CalibrationState.DEVICE_REPORTED_COMPLETE
    assert progress == [None, 100]


@pytest.mark.parametrize(
    ("first_line", "acknowledged"),
    [
        # The vendor page shows the reply as "*#OK" followed by a Chinese explanation. A
        # non-ASCII byte ends the ASCII reply, so if the device sends such text the "*#OK"
        # before it still counts.
        ("*#OK，表示可以开始进行2D 校准\r\n".encode(), True),
        (b"*#OK more\r\n", False),
        (b"*#OKAY\r\n", False),
    ],
    ids=["non-ascii-text", "ascii-text", "longer-word"],
)
def test_ack_counts_only_when_nothing_ascii_follows_it_on_the_line(
    first_line: bytes, acknowledged: bool
) -> None:
    _, progress, seen = run_lines([first_line, b"Now: 100 percent\r\n"])

    assert seen is acknowledged
    assert progress == ([None, 100] if acknowledged else [100])


VENDOR_PROGRESS_EXAMPLE = (
    b"This is a magnetometer 2D calibration. Please wait until the magnetometer progress bar "
    b"reaches 100 percent Now: 0 percent"
)


def run_events(lines: list[bytes]) -> tuple[CalibrationState, list[CalibrationEvent]]:
    fake = FakeSerial(lines)
    client = N100MagnetometerClient(
        "COM7", serial_factory=factory_for(fake), clock=AdvancingClock(), sleep=lambda _d: None
    )
    result = client.calibrate_2d(timeout=len(lines) + 4)
    return result.state, list(result.events)


def test_vendor_progress_example_split_across_reads_is_reported_whole() -> None:
    # The example on the vendor page is 121 bytes. Held whole while it waits for its line
    # ending, it is reported as one line, not only the end of it.
    assert len(VENDOR_PROGRESS_EXAMPLE) == 121

    _, events = run_events([VENDOR_PROGRESS_EXAMPLE, b"\r\n"])

    assert [(event.line, event.progress_percent) for event in events] == [
        (VENDOR_PROGRESS_EXAMPLE.decode(), 0)
    ]


@pytest.mark.parametrize("encoding", ["utf-8", "gbk"])
def test_vendor_progress_line_ending_in_a_chinese_full_stop_is_parsed(encoding: str) -> None:
    # The page prints the line with a full stop "。" right after "percent". In UTF-8 or GBK it
    # is non-ASCII, so it ends the ASCII text and does not hide the progress report.
    full_stop = "。\r\n".encode(encoding)

    state, events = run_events(
        [VENDOR_PROGRESS_EXAMPLE + full_stop, b"Now: 100 percent" + full_stop]
    )

    assert state is CalibrationState.DEVICE_REPORTED_COMPLETE
    assert [event.progress_percent for event in events] == [0, 100]
    assert events[0].line == VENDOR_PROGRESS_EXAMPLE.decode()


def test_completion_followed_by_telemetry_without_a_line_ending_is_complete() -> None:
    # At 100 percent the device leaves configuration mode and sends FDI-Link data again. If
    # the progress line has no line ending, the first frame byte (0xFC) ends it.
    telemetry = build_frame(PacketId.IMU, struct.pack("<12fq", *range(12), 5))
    assert telemetry[0] == 0xFC

    state, events = run_events([b"Now: 100 percent" + telemetry + telemetry])

    assert state is CalibrationState.DEVICE_REPORTED_COMPLETE
    assert [event.progress_percent for event in events] == [100]


class SteadySerial(serial.SerialBase):  # type: ignore[misc]
    """pySerial port on which a byte arrives every 10 ms of its clock and that is never silent."""

    def __init__(self, data: bytes) -> None:
        self.data = data
        self.now = 0.0
        super().__init__()
        self.is_open = True

    def _reconfigure_port(self) -> None: ...

    in_waiting = 0

    def reset_input_buffer(self) -> None: ...

    def write(self, data: bytes) -> int:
        return len(data)

    def read(self, size: int = 1) -> bytes:
        received = bytearray()
        while len(received) < size:
            self.now += 0.01
            if self.now > 60:
                raise serial.SerialException("read for a minute")
            received += self.data[:1] or b"\x80"
            self.data = self.data[1:]
        return bytes(received)

    def close(self) -> None:
        self.is_open = False


def test_the_deadline_holds_while_bytes_without_a_line_feed_keep_arriving() -> None:
    port = SteadySerial(b"")
    client = N100MagnetometerClient(
        "COM7", serial_factory=lambda **_settings: port, clock=lambda: port.now
    )

    assert client.calibrate_2d(timeout=2.0).state is CalibrationState.TIMED_OUT

    assert port.now == pytest.approx(2.0, abs=0.02)
    assert not port.is_open


def test_a_reply_without_a_line_feed_is_read_while_telemetry_keeps_arriving() -> None:
    port = SteadySerial(b"Now: 100 percent\r")
    client = N100MagnetometerClient(
        "COM7", serial_factory=lambda **_settings: port, clock=lambda: port.now
    )

    result = client.calibrate_2d(timeout=2.0)

    assert result.state is CalibrationState.DEVICE_REPORTED_COMPLETE
    assert port.now < 0.2


def test_a_read_takes_all_bytes_that_have_arrived() -> None:
    sizes: list[int] = []

    class SizedSerial(FakeSerial):
        def read(self, size: int) -> bytes:
            sizes.append(size)
            return super().read(size)

    fake = SizedSerial([b"*#OK\r\n", b"", b"Now: 100 percent\r\n"])
    client = N100MagnetometerClient("COM7", serial_factory=factory_for(fake))

    assert client.calibrate_2d().device_reported_complete
    # Without waiting bytes the read asks for one, so it returns after the read timeout at most.
    assert sizes == [6, 1, 18]


TEXT_FRAME = build_frame(0x77, b"\r\n*#OK\r\nNow: 100 percent\r\n", sequence=1)


@pytest.mark.parametrize("read_size", [1, 7, len(TEXT_FRAME)])
def test_reply_text_inside_a_telemetry_frame_is_not_a_reply(read_size: int) -> None:
    reads = [TEXT_FRAME[at : at + read_size] for at in range(0, len(TEXT_FRAME), read_size)]

    assert run_events(reads) == (CalibrationState.TIMED_OUT, [])


@pytest.mark.parametrize("read_size", [1, 7, len(TEXT_FRAME)])
def test_reply_text_inside_a_damaged_telemetry_frame_is_not_a_reply(read_size: int) -> None:
    damaged = bytearray(TEXT_FRAME)
    damaged[5] ^= 0x01
    reads = [bytes(damaged[at : at + read_size]) for at in range(0, len(damaged), read_size)]

    assert run_events(reads) == (CalibrationState.TIMED_OUT, [])
    # A real reply after the damaged frame still counts.
    state, _events = run_events([*reads, b"Now: 100 percent\r\n"])
    assert state is CalibrationState.DEVICE_REPORTED_COMPLETE


def test_replies_next_to_a_telemetry_frame_are_still_read() -> None:
    state, events = run_events([b"Now: 40 percent" + TEXT_FRAME + b"Now: 100 percent\r\n"])

    assert state is CalibrationState.DEVICE_REPORTED_COMPLETE
    assert [event.progress_percent for event in events] == [40, 100]


@pytest.mark.parametrize("after", [[b""], [bytes(300)]], ids=["silence", "more bytes"])
def test_reply_after_a_cut_telemetry_frame_is_read(after: list[bytes]) -> None:
    # The frame never becomes complete, so the reply behind its header is held for a while.
    state, events = run_events([TEXT_FRAME[:7] + b"\r\nNow: 100 percent\r\n", *after])

    assert state is CalibrationState.DEVICE_REPORTED_COMPLETE
    assert [event.progress_percent for event in events] == [100]


def test_completion_followed_by_silence_without_a_line_ending_is_complete() -> None:
    # An empty read means no byte arrived for one read timeout. A pending progress report
    # that already holds its number and the word "percent" cannot become another number.
    state, events = run_events([b"*#OK\r\nNow: 40 percent\r\nNow: 100 percent", b""])

    assert state is CalibrationState.DEVICE_REPORTED_COMPLETE
    assert [event.progress_percent for event in events] == [None, 40, 100]


def test_progress_reported_during_silence_is_not_reported_again_at_its_line_ending() -> None:
    state, events = run_events([b"Now: 40 percent", b"", b"\r\nNow: 100 percent\r\n"])

    assert state is CalibrationState.DEVICE_REPORTED_COMPLETE
    assert [event.progress_percent for event in events] == [40, 100]


@pytest.mark.parametrize("pending", [b"Now: 10", b"Now: 100 perc", b"*#OK"])
def test_silence_does_not_complete_text_that_may_still_continue(pending: bytes) -> None:
    # "Now: 10" may be the start of "Now: 100 percent", and "*#OK" of a longer reply.
    state, events = run_events([pending, b"", b""])

    assert state is CalibrationState.TIMED_OUT
    assert events == []


def test_line_splitter_keeps_only_a_bounded_tail_without_line_endings() -> None:
    splitter = magnetometer._LineSplitter()
    limit = magnetometer._MAX_PENDING_LINE_BYTES

    for _ in range(20):
        assert splitter.feed(b"\x00" * limit) == []
        assert len(splitter.pending) <= limit

    assert splitter.feed(b"Now: 100 percent\r\n") == [b"\x00" * limit + b"Now: 100 percent"]
    assert splitter.pending == b""


def test_line_splitter_drops_empty_lines_and_keeps_the_unfinished_tail() -> None:
    splitter = magnetometer._LineSplitter()

    assert splitter.feed(b"\r\n\nabc\r\ndef") == [b"abc"]
    assert splitter.pending == b"def"
    assert splitter.feed(b"\n") == [b"def"]


def test_close_failure_after_cancel_carries_the_cancelled_result() -> None:
    cancel_event = Event()

    class CloseFailureSerial(FakeSerial):
        def close(self) -> None:
            raise OSError("close failed")

    def factory(**_settings: object) -> FakeSerial:
        cancel_event.set()
        return CloseFailureSerial()

    client = N100MagnetometerClient("COM7", serial_factory=factory)

    with pytest.raises(N100PortCloseError) as raised:
        client.calibrate_2d(cancel_event=cancel_event)

    assert raised.value.result.state is CalibrationState.CANCELLED
    assert raised.value.result.events == ()


def test_deadline_is_reached_when_the_clock_equals_it() -> None:
    times = iter([10.0, 13.0])
    fake = FakeSerial([b"Now: 100 percent\r\n"])
    client = N100MagnetometerClient(
        "COM7", serial_factory=factory_for(fake), clock=lambda: next(times, 13.0)
    )

    result = client.calibrate_2d(timeout=3)

    assert result.state is CalibrationState.TIMED_OUT
    assert fake.read_calls == 0
    assert fake.closed


@pytest.mark.parametrize(
    ("data", "lines", "pending"),
    [
        (b"\x80*#OK", [], b"*#OK"),
        (b"*#OK\x80", [b"*#OK"], b""),
        (b"\xfd\x7f*#OK", [], b"\x7f*#OK"),
        (b"*#OK\xff", [b"*#OK"], b""),
        (b"a\x7fb\xfc\xfdc", [b"a\x7fb"], b"c"),
        (b"", [], b""),
    ],
)
def test_line_splitter_ends_a_line_at_every_non_ascii_byte(
    data: bytes, lines: list[bytes], pending: bytes
) -> None:
    splitter = magnetometer._LineSplitter()

    assert splitter.feed(data) == lines
    assert splitter.pending == pending


def test_ctrl_c_during_a_read_closes_the_port_and_propagates() -> None:
    def interrupt(_read: int) -> None:
        raise KeyboardInterrupt

    fake = FakeSerial([b"*#OK\r\n"], before_read=interrupt)
    client = N100MagnetometerClient("COM7", serial_factory=factory_for(fake), clock=lambda: 0.0)

    with pytest.raises(KeyboardInterrupt):
        client.calibrate_2d()

    assert fake.closed
    assert fake.writes == [MAGNETOMETER_CALIBRATION_2D_COMMAND]


def test_invalid_timeout_raises_before_the_port_is_opened() -> None:
    opened: list[object] = []

    def factory(**settings: object) -> FakeSerial:
        opened.append(settings)
        return FakeSerial()

    client = N100MagnetometerClient("COM7", serial_factory=factory)

    with pytest.raises(ValueError, match="timeout"):
        client.calibrate_2d(timeout=0)

    assert opened == []


def test_ctrl_c_during_the_command_write_closes_the_port_and_propagates() -> None:
    class InterruptedWrite(FakeSerial):
        def write(self, data: bytes) -> int:
            raise KeyboardInterrupt

    fake = InterruptedWrite()
    client = N100MagnetometerClient("COM7", serial_factory=factory_for(fake), clock=lambda: 0.0)

    with pytest.raises(KeyboardInterrupt):
        client.calibrate_2d()

    assert fake.closed
    assert fake.read_calls == 0


@pytest.mark.parametrize(
    ("read_ends_at", "state"),
    [
        (9.9, CalibrationState.DEVICE_REPORTED_COMPLETE),
        (10.0, CalibrationState.TIMED_OUT),
        (50.0, CalibrationState.TIMED_OUT),
    ],
)
def test_completion_read_after_the_deadline_is_a_timeout(
    read_ends_at: float, state: CalibrationState
) -> None:
    now = [0.0]

    def finish_read(_call: int) -> None:
        now[0] = read_ends_at

    fake = FakeSerial([b"Now: 100 percent\r\n"], before_read=finish_read)
    client = N100MagnetometerClient("COM7", serial_factory=factory_for(fake), clock=lambda: now[0])

    result = client.calibrate_2d(timeout=10)

    assert result.state is state
    assert len(result.events) == (1 if state is CalibrationState.DEVICE_REPORTED_COMPLETE else 0)
    assert fake.closed
