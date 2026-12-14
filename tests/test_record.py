from __future__ import annotations

import asyncio
import errno
import functools
import io
import time
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import pytest

from fdilink import AsyncIMUReader, FrameDecoder, ImuSample, ReaderStats, Vector3, cli
from fdilink.capture import CaptureCounts, CaptureWriter, parse_end_line
from fdilink.record import CaptureWriteError, counts_from_reader_stats, record_samples

FIXTURE_DIR = Path(__file__).parent / "fixtures"
FIXTURE = FIXTURE_DIR / "n100_synthetic_stream.bin"


def imu(sequence: int, host: float | None) -> ImuSample:
    vector = Vector3(1.0, 2.0, 3.0)
    return ImuSample(
        vector, vector, vector, 20.0, 101_325.0, 21.0, 1_000 * sequence, sequence, host
    )


async def samples_of(*items: ImuSample) -> AsyncIterator[ImuSample]:
    for item in items:
        yield item


def new_writer() -> tuple[io.StringIO, CaptureWriter]:
    stream = io.StringIO()
    return stream, CaptureWriter(stream, {"source": "test"})


def data_rows(text: str) -> list[list[str]]:
    return [line.split(",") for line in text.splitlines() if line.startswith(("imu,", "ahrs,"))]


@pytest.mark.asyncio
async def test_record_writes_host_time_relative_to_start_and_stops_at_count() -> None:
    stream, writer = new_writer()

    written = await record_samples(
        samples_of(imu(1, 100.25), imu(2, None), imu(3, 100.5)),
        writer,
        start_monotonic_s=100.0,
        count=2,
    )

    assert written == 2
    rows = data_rows(stream.getvalue())
    assert [(row[1], row[3]) for row in rows] == [("0.250000", "1"), ("", "2")]


@pytest.mark.asyncio
async def test_record_ends_with_the_sample_stream() -> None:
    stream, writer = new_writer()

    written = await record_samples(samples_of(imu(1, 1.0)), writer, start_monotonic_s=0.0)

    assert written == 1
    assert writer.imu_rows == 1


@pytest.mark.asyncio
async def test_record_duration_stops_while_no_sample_arrives() -> None:
    _stream, writer = new_writer()
    never = asyncio.Event()

    async def silent() -> AsyncIterator[ImuSample]:
        await never.wait()
        yield imu(1, 0.0)

    written = await asyncio.wait_for(
        record_samples(silent(), writer, start_monotonic_s=0.0, duration_s=0.05), timeout=2
    )

    assert written == 0


@pytest.mark.asyncio
async def test_record_duration_keeps_samples_written_before_it_ends() -> None:
    stream, writer = new_writer()
    never = asyncio.Event()

    async def one_then_silent() -> AsyncIterator[ImuSample]:
        yield imu(7, 0.0)
        await never.wait()

    written = await record_samples(
        one_then_silent(), writer, start_monotonic_s=0.0, duration_s=0.05
    )

    assert written == 1
    assert data_rows(stream.getvalue())[0][3] == "7"


@pytest.mark.parametrize(
    ("option", "value"), [("count", 0), ("duration_s", 0.0), ("duration_s", float("nan"))]
)
@pytest.mark.asyncio
async def test_record_rejects_invalid_stop_conditions(option: str, value: Any) -> None:
    _stream, writer = new_writer()
    with pytest.raises(ValueError, match=option):
        await record_samples(samples_of(), writer, start_monotonic_s=0.0, **{option: value})


def test_counts_from_reader_stats_maps_every_counter() -> None:
    stats = ReaderStats(
        frames_received=9,
        imu_frames=4,
        ahrs_frames=3,
        unsupported_frames=2,
        dropped_samples=5,
        reconnects=0,
        connection_errors=0,
        eof_events=0,
        decoder_rejected_candidates=6,
        decoder_discarded_bytes=7,
        last_error=None,
        decoder_header_checksum_errors=1,
        decoder_payload_checksum_errors=8,
    )

    assert counts_from_reader_stats(stats) == CaptureCounts(
        imu_frames=4,
        ahrs_frames=3,
        other_frames=2,
        rejected_candidates=6,
        header_checksum_errors=1,
        payload_checksum_errors=8,
        discarded_bytes=7,
        incomplete_bytes=0,
        dropped_samples=5,
    )


class StallingStream(io.StringIO):
    """A text stream whose data rows block, like a disk that stops responding for a while."""

    def __init__(self, stall_s: float) -> None:
        super().__init__()
        self.stall_s = stall_s

    def write(self, text: str) -> int:
        if text.startswith("imu,"):
            time.sleep(self.stall_s)
        return super().write(text)


@pytest.mark.asyncio
async def test_a_stalled_write_does_not_block_the_event_loop() -> None:
    writer = CaptureWriter(StallingStream(0.3), {"source": "test"})
    ticks = 0

    async def other_work() -> None:
        nonlocal ticks
        while True:
            await asyncio.sleep(0.01)
            ticks += 1

    task = asyncio.create_task(other_work())
    try:
        assert await record_samples(samples_of(imu(1, None)), writer, start_monotonic_s=0.0) == 1
    finally:
        task.cancel()

    # 0 when the write blocks the loop; about 20 to 30 otherwise.
    assert ticks >= 3


@pytest.mark.parametrize("stop", ["duration", "cancel"])
@pytest.mark.asyncio
async def test_a_row_being_written_at_the_stop_is_completed_before_the_end(stop: str) -> None:
    stream = StallingStream(0.2)
    writer = CaptureWriter(stream, {"source": "test"})
    task = asyncio.create_task(
        record_samples(
            samples_of(imu(1, None), imu(2, None)),
            writer,
            start_monotonic_s=0.0,
            duration_s=0.05 if stop == "duration" else None,
        )
    )
    if stop == "cancel":
        # A second cancellation while the row is still being written changes nothing.
        for _ in range(2):
            await asyncio.sleep(0.05)
            task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    else:
        assert await task == 1

    assert [row[3] for row in data_rows(stream.getvalue())] == ["1"]
    assert writer.imu_rows == 1


class FailingStream(io.StringIO):
    """A text stream whose data rows take ``delay_s`` and then fail, like a full disk."""

    def __init__(self, error: OSError, delay_s: float = 0.0) -> None:
        super().__init__()
        self.error = error
        self.delay_s = delay_s

    def write(self, text: str) -> int:
        if text.startswith("imu,"):
            time.sleep(self.delay_s)
            raise self.error
        return super().write(text)


@pytest.mark.parametrize("stop", ["none", "duration", "cancel", "cancel with duration"])
@pytest.mark.asyncio
async def test_a_write_error_is_raised_also_while_the_recording_stops(stop: str) -> None:
    writer = CaptureWriter(FailingStream(OSError(errno.ENOSPC, "full"), 0.2), {"source": "test"})
    duration = {"duration": 0.05, "cancel with duration": 5.0}.get(stop)
    task = asyncio.create_task(
        record_samples(samples_of(imu(1, None)), writer, start_monotonic_s=0.0, duration_s=duration)
    )
    if stop.startswith("cancel"):
        await asyncio.sleep(0.05)
        task.cancel()

    with pytest.raises(CaptureWriteError, match="could not write to the capture: .*full"):
        await task

    assert writer.imu_rows == 0


@pytest.mark.asyncio
async def test_a_write_error_survives_a_wait_for_that_drops_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Up to Python 3.11 asyncio.wait_for() raises only the cancellation of its caller, whatever
    # error the awaited task ends with. This stand-in does the same on every version.
    async def wait_for(awaitable: Any, timeout: float) -> Any:
        inner = asyncio.ensure_future(awaitable)
        try:
            await asyncio.wait((inner,), timeout=timeout)
        except asyncio.CancelledError:
            inner.cancel()
            await asyncio.wait((inner,))
            assert isinstance(inner.exception(), CaptureWriteError)
            raise
        return inner.result()

    monkeypatch.setattr(asyncio, "wait_for", wait_for)
    writer = CaptureWriter(FailingStream(OSError(errno.ENOSPC, "full"), 0.2), {})
    task = asyncio.create_task(
        record_samples(samples_of(imu(1, None)), writer, start_monotonic_s=0.0, duration_s=5.0)
    )
    await asyncio.sleep(0.05)
    task.cancel()

    with pytest.raises(CaptureWriteError, match="full"):
        await task


@pytest.mark.asyncio
async def test_a_write_that_times_out_is_not_taken_for_the_end_of_the_duration() -> None:
    # A network drive can fail with ETIMEDOUT, which Python raises as TimeoutError.
    writer = CaptureWriter(FailingStream(TimeoutError(errno.ETIMEDOUT, "slow")), {})

    with pytest.raises(CaptureWriteError, match="slow"):
        await record_samples(
            samples_of(imu(1, None)), writer, start_monotonic_s=0.0, duration_s=5.0
        )


@pytest.mark.parametrize("stop", [["--duration", "0.3"], ["--count", "8"]])
def test_cli_record_fails_and_says_so_when_a_row_cannot_be_written(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    stop: list[str],
) -> None:
    original = CaptureWriter.write_sample
    calls = 0

    def failing_write(self: CaptureWriter, *args: Any) -> None:
        nonlocal calls
        calls += 1
        if calls == 3:
            # With --duration 0.3 the time is up while this row is being written.
            time.sleep(0.6)
            raise OSError(errno.ENOSPC, "No space left on device")
        original(self, *args)

    monkeypatch.setattr(cli, "AsyncIMUReader", fixture_reader_factory())
    monkeypatch.setattr(CaptureWriter, "write_sample", failing_write)
    output = tmp_path / "capture.csv"

    assert cli.main(["record", "COM7", "-o", str(output), *stop]) == 1

    captured = capsys.readouterr()
    assert "No space left on device" in captured.err
    assert captured.out.startswith("capture.csv is incomplete and has no end line: a write failed")
    assert "after 2 samples" in captured.out
    assert "queued" not in captured.out and "Wrote" not in captured.out
    text = output.read_text(encoding="utf-8")
    assert len(data_rows(text)) == 2
    assert "# end " not in text


def failing_port_factory(port: str, baudrate: int, **options: Any) -> AsyncIMUReader:
    async def connection(_port: str, _baudrate: int) -> Any:
        raise OSError("no such port")

    options["reconnect_delay"] = 0
    return AsyncIMUReader(port, baudrate, connection_factory=connection, **options)


def test_cli_record_leaves_no_file_when_the_port_cannot_be_opened(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "capture.csv"
    monkeypatch.setattr(cli, "AsyncIMUReader", failing_port_factory)

    assert cli.main(["record", "COM8", "-o", str(output)]) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("Error: could not open serial port 'COM8' after 3 attempts")
    assert not output.exists()
    # The corrected command can use the same name without --force.
    monkeypatch.setattr(cli, "AsyncIMUReader", fixture_reader_factory())
    assert cli.main(["record", "COM7", "-o", str(output), "--count", "8"]) == 0


def test_cli_record_with_force_keeps_the_earlier_file_when_the_port_cannot_be_opened(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "capture.csv"
    output.write_text("an earlier capture\n", encoding="utf-8")
    monkeypatch.setattr(cli, "AsyncIMUReader", failing_port_factory)

    assert cli.main(["record", "COM8", "-o", str(output), "--force"]) == 1

    assert output.read_text(encoding="utf-8") == "an earlier capture\n"
    assert capsys.readouterr().out == ""
    # Once the port opens, the earlier file is replaced as a whole.
    monkeypatch.setattr(cli, "AsyncIMUReader", fixture_reader_factory())
    assert cli.main(["record", "COM7", "-o", str(output), "--force", "--count", "8"]) == 0
    lines = output.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "# fdilink-capture 1" and lines[-1].startswith("# end ")
    assert len(data_rows("\n".join(lines))) == 8


@pytest.mark.parametrize("force", [[], ["--force"]])
@pytest.mark.parametrize(("stop", "code"), [("duration", 1), ("ctrl-c", 130)])
def test_cli_record_changes_no_file_when_it_stops_while_the_port_is_retried(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    stop: str,
    code: int,
    force: list[str],
) -> None:
    class RetryingReader(InterruptingReader):
        def __init__(self) -> None:
            super().__init__(KeyboardInterrupt())
            # One failed attempt to open the port, no byte received.
            self.stats = ReaderStats(0, 0, 0, 0, 0, 1, 1, 0, 0, 0, "OSError: no such port")

        async def __anext__(self) -> ImuSample:
            if stop == "ctrl-c":
                raise self.error
            await asyncio.sleep(10)
            raise AssertionError("ran past the duration")

    monkeypatch.setattr(cli, "AsyncIMUReader", lambda *_a, **_k: RetryingReader())
    output = tmp_path / "capture.csv"
    if force:
        output.write_text("an earlier capture\n", encoding="utf-8")
    duration = ["--duration", "0.1"] if stop == "duration" else []

    assert cli.main(["record", "COM8", "-o", str(output), *force, *duration]) == code

    if force:
        assert output.read_text(encoding="utf-8") == "an earlier capture\n"
    else:
        assert not output.exists()
    captured = capsys.readouterr()
    assert captured.out == ""
    if stop == "duration":
        assert captured.err == "Error: serial port 'COM8' was not opened: OSError: no such port\n"


@pytest.mark.parametrize("force", [[], ["--force"]])
def test_cli_record_treats_a_port_that_opened_at_the_second_attempt_as_opened(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, force: list[str]
) -> None:
    # The port is silent, so the only trace of the opening is the reader's count of openings.
    attempts = 0

    async def connect(_port: str, _baudrate: int) -> tuple[asyncio.StreamReader, FakeWriter]:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise OSError("port is busy")
        return asyncio.StreamReader(), FakeWriter()

    def factory(port: str, baudrate: int, **options: Any) -> AsyncIMUReader:
        return AsyncIMUReader(
            port, baudrate, connection_factory=connect, reconnect_delay=0, **options
        )

    monkeypatch.setattr(cli, "AsyncIMUReader", factory)
    output = tmp_path / "capture.csv"
    if force:
        output.write_text("an earlier capture\n", encoding="utf-8")

    assert cli.main(["record", "COM7", "-o", str(output), "--duration", "0.3", *force]) == 0

    assert attempts == 2
    lines = output.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "# fdilink-capture 1" and lines[-1].startswith("# end imu_frames=0 ")


def test_cli_record_with_force_replaces_the_file_when_it_stops_without_a_sample(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    class SilentReader(InterruptingReader):
        def __init__(self) -> None:
            super().__init__(KeyboardInterrupt())
            # The port is open and silent: no error and no byte.
            self.stats = ReaderStats(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, None, connections_opened=1)

        async def __anext__(self) -> ImuSample:
            raise self.error

    monkeypatch.setattr(cli, "AsyncIMUReader", lambda *_a, **_k: SilentReader())
    output = tmp_path / "capture.csv"
    output.write_text("an earlier capture\n" * 100, encoding="utf-8")

    assert cli.main(["record", "COM7", "-o", str(output), "--force"]) == 130

    lines = output.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "# fdilink-capture 1" and lines[-1].startswith("# end ")
    assert "an earlier capture" not in lines


def test_cli_record_with_force_fails_before_opening_the_port_if_the_file_cannot_be_written(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    output = tmp_path / "capture.csv"
    output.write_text("an earlier capture\n", encoding="utf-8")
    original_open = Path.open

    def deny_writing(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if self == output and mode[0] in "aw":
            raise PermissionError(errno.EACCES, "Permission denied", str(self))
        return original_open(self, mode, *args, **kwargs)

    def no_reader(*_args: object, **_kwargs: object) -> Any:
        raise AssertionError("the port must not be opened")

    # A read-only file is still writable as root, so the error is injected.
    monkeypatch.setattr(Path, "open", deny_writing)
    monkeypatch.setattr(cli, "AsyncIMUReader", no_reader)

    assert cli.main(["record", "COM7", "-o", str(output), "--force"]) == 1

    assert "Permission denied" in capsys.readouterr().err


@pytest.mark.parametrize("stop", [["--count", "5"], ["--duration", "0.2"]], ids=["row", "end line"])
def test_cli_record_says_that_a_file_it_could_not_open_again_is_unchanged(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    stop: list[str],
) -> None:
    # The file can be written when record starts, but not when the first row arrives.
    output = tmp_path / "capture.csv"
    output.write_text("an earlier capture\n", encoding="utf-8")
    original_open = Path.open

    def deny_replacing(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if self == output and mode == "w":
            raise PermissionError(errno.EACCES, "Permission denied", str(self))
        return original_open(self, mode, *args, **kwargs)

    async def silent(_port: str, _baudrate: int) -> tuple[asyncio.StreamReader, FakeWriter]:
        return asyncio.StreamReader(), FakeWriter()

    def silent_factory(port: str, baudrate: int, **options: Any) -> AsyncIMUReader:
        return AsyncIMUReader(port, baudrate, connection_factory=silent, **options)

    monkeypatch.setattr(Path, "open", deny_replacing)
    monkeypatch.setattr(
        cli, "AsyncIMUReader", fixture_reader_factory() if "--count" in stop else silent_factory
    )

    assert cli.main(["record", "COM7", "-o", str(output), "--force", *stop]) == 1

    captured = capsys.readouterr()
    assert captured.out.startswith("capture.csv was not changed: it could not be opened to write.")
    assert "incomplete and has no end line" not in captured.out
    assert "Permission denied" in captured.err
    assert output.read_text(encoding="utf-8") == "an earlier capture\n"


@pytest.mark.parametrize("force", [[], ["--force"]])
def test_cli_record_says_that_the_file_is_incomplete_when_only_the_last_flush_fails(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    force: list[str],
) -> None:
    # A short recording stays in the file buffer until the end line is flushed.
    class FullDisk(io.StringIO):
        def flush(self) -> None:
            raise OSError(errno.ENOSPC, "No space left on device")

        def close(self) -> None:
            pass

    output = tmp_path / "capture.csv"
    original_open = Path.open

    def open_on_full_disk(self: Path, mode: str = "r", *args: Any, **kwargs: Any) -> Any:
        if self == output and mode in ("x", "w"):
            return FullDisk()
        return original_open(self, mode, *args, **kwargs)

    if force:
        output.write_text("an earlier capture\n", encoding="utf-8")
        monkeypatch.setattr(cli, "_create_capture", lambda *_args: None)
    monkeypatch.setattr(Path, "open", open_on_full_disk)
    monkeypatch.setattr(cli, "AsyncIMUReader", fixture_reader_factory())

    assert cli.main(["record", "COM7", "-o", str(output), "--count", "5", *force]) == 1

    captured = capsys.readouterr()
    assert "No space left on device" in captured.err
    assert captured.out.startswith("capture.csv is incomplete and has no end line: a write failed")
    assert "Wrote" not in captured.out


def test_cli_record_keeps_the_file_when_the_port_is_lost_after_the_first_bytes(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Noise only, then a port that is gone: the counts explain the capture without samples.
    opened = 0

    async def connection(_port: str, _baudrate: int) -> tuple[asyncio.StreamReader, FakeWriter]:
        nonlocal opened
        opened += 1
        if opened > 1:
            raise OSError("no such port")
        reader = asyncio.StreamReader()
        reader.feed_data(b"noise")
        reader.feed_eof()
        return reader, FakeWriter()

    factory = functools.partial(AsyncIMUReader, reconnect_delay=0, connection_factory=connection)
    monkeypatch.setattr(cli, "AsyncIMUReader", factory)
    output = tmp_path / "capture.csv"

    assert cli.main(["record", "COM7", "-o", str(output)]) == 1

    assert parse_end_line(output.read_text(encoding="utf-8").splitlines()[-1]).discarded_bytes == 5
    # One attempt after the end of the stream and two more after failed opens.
    assert "Reconnect attempts: 3." in capsys.readouterr().out


def test_cli_record_receives_and_counts_samples_while_the_disk_stalls(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # The queue holds one sample. The rest of the fixture arrives while the first row blocks.
    data = FIXTURE.read_bytes()
    first_frame_end = next(end for end in range(len(data)) if FrameDecoder().feed(data[:end]))
    streams: list[tuple[asyncio.AbstractEventLoop, asyncio.StreamReader]] = []

    async def connection(_port: str, _baudrate: int) -> tuple[asyncio.StreamReader, FakeWriter]:
        reader = asyncio.StreamReader()
        reader.feed_data(data[:first_frame_end])
        streams.append((asyncio.get_running_loop(), reader))
        return reader, FakeWriter()

    readers: list[AsyncIMUReader] = []

    def factory(*args: Any, **kwargs: Any) -> AsyncIMUReader:
        readers.append(AsyncIMUReader(*args, connection_factory=connection, **kwargs))
        return readers[-1]

    original = CaptureWriter.write_sample
    decoded_after_stall: list[int] = []

    def slow_write(self: CaptureWriter, *args: Any) -> None:
        if not decoded_after_stall:
            loop, reader = streams[0]
            loop.call_soon_threadsafe(reader.feed_data, data[first_frame_end:])
            time.sleep(0.3)
            decoded_after_stall.append(readers[0].stats.frames_received)
        original(self, *args)

    monkeypatch.setattr(cli, "RECORD_QUEUE_SIZE", 1)
    monkeypatch.setattr(cli, "AsyncIMUReader", factory)
    monkeypatch.setattr(CaptureWriter, "write_sample", slow_write)
    output = tmp_path / "capture.csv"

    assert cli.main(["record", "COM7", "-o", str(output), "--count", "2"]) == 0

    assert decoded_after_stall == [8]
    text = output.read_text(encoding="utf-8")
    assert len(data_rows(text)) == 2
    assert parse_end_line(text.splitlines()[-1]).dropped_samples == 6
    assert capsys.readouterr().out.rstrip().endswith("queued at stop: 0. Dropped samples: 6.")


def test_cli_record_reports_samples_still_queued_when_the_count_is_reached(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # One read of the whole fixture decodes eight samples; only the first one is asked for.
    monkeypatch.setattr(cli, "AsyncIMUReader", fixture_reader_factory(chunk=1024))
    output = tmp_path / "capture.csv"

    assert cli.main(["record", "COM7", "-o", str(output), "--count", "1"]) == 0

    out = capsys.readouterr().out
    assert out.startswith("Wrote 1 samples to capture.csv. Frames: 5 IMU, 3 AHRS")
    assert out.rstrip().endswith("Still queued at stop: 7. Dropped samples: 0.")
    assert parse_end_line(output.read_text(encoding="utf-8").splitlines()[-1]).imu_frames == 5


class FakeWriter:
    def close(self) -> None:
        pass

    async def wait_closed(self) -> None:
        pass


def fixture_reader_factory(*, chunk: int = 1024) -> Any:
    """An AsyncIMUReader whose connection serves the fixture once, then waits."""

    hold = asyncio.Event()
    calls = 0

    async def connection(_port: str, _baudrate: int) -> tuple[asyncio.StreamReader, FakeWriter]:
        nonlocal calls
        calls += 1
        if calls > 1:
            await hold.wait()
        reader = asyncio.StreamReader()
        reader.feed_data(FIXTURE.read_bytes())
        return reader, FakeWriter()

    return functools.partial(AsyncIMUReader, read_size=chunk, connection_factory=connection)


def test_cli_record_writes_the_fixture_samples_through_the_real_reader(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # No serial port: the reader's connection factory serves the fixture bytes.
    monkeypatch.setattr(cli, "AsyncIMUReader", fixture_reader_factory(chunk=7))
    output = tmp_path / "capture.csv"

    code = cli.main(["record", "COM7", "-o", str(output), "--count", "8", "--baudrate", "115200"])

    assert code == 0
    text = output.read_text(encoding="utf-8")
    lines = text.splitlines()
    assert lines[0] == "# fdilink-capture 1"
    assert "# port=COM7" in lines and "# baudrate=115200" in lines and "# source=serial" in lines
    assert any(line.startswith("# start_time_utc=") for line in lines)
    rows = data_rows(text)
    assert [row[3] for row in rows] == ["0", "1", "2", "3", "5", "6", "8", "10"]
    assert all(float(row[1]) >= 0.0 for row in rows)
    counts = parse_end_line(lines[-1])
    assert (counts.imu_frames, counts.ahrs_frames) == (5, 3)
    assert (counts.rejected_candidates, counts.header_checksum_errors) == (6, 3)
    assert counts.payload_checksum_errors == 1
    # The 30 bytes of the cut frame are counted as discarded when the reader stops.
    assert counts.discarded_bytes == 160 + 30
    out = capsys.readouterr().out
    assert out.startswith("Wrote 8 samples to capture.csv. Frames: 5 IMU, 3 AHRS")
    assert out.rstrip().endswith("Dropped samples: 0.")


class InterruptingReader:
    """Yields two samples, then behaves like Ctrl-C or a lost port."""

    def __init__(self, error: BaseException) -> None:
        self.error = error
        self.sent = 0
        self.stopped = False
        self.stats = ReaderStats(2, 2, 0, 0, 0, 0, 0, 0, 0, 0, None, connections_opened=1)

    async def __aenter__(self) -> InterruptingReader:
        return self

    async def __aexit__(self, *_exc: object) -> None:
        self.stopped = True

    def __aiter__(self) -> InterruptingReader:
        return self

    async def __anext__(self) -> ImuSample:
        if self.sent == 2:
            raise self.error
        self.sent += 1
        return imu(self.sent, None)


@pytest.mark.parametrize(
    ("error", "code"), [(KeyboardInterrupt(), 130), (ConnectionError("port lost"), 1)]
)
def test_cli_record_writes_the_end_line_when_stopped_by_ctrl_c_or_an_error(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
    error: BaseException,
    code: int,
) -> None:
    readers: list[InterruptingReader] = []

    def factory(*_args: object, **_kwargs: object) -> InterruptingReader:
        readers.append(InterruptingReader(error))
        return readers[-1]

    monkeypatch.setattr(cli, "AsyncIMUReader", factory)
    output = tmp_path / "capture.csv"

    assert cli.main(["record", "COM7", "-o", str(output)]) == code

    lines = output.read_text(encoding="utf-8").splitlines()
    assert len(data_rows("\n".join(lines))) == 2
    assert parse_end_line(lines[-1]).imu_frames == 2
    assert readers[0].stopped
    assert capsys.readouterr().out.startswith("Wrote 2 samples to capture.csv.")


@pytest.mark.asyncio
async def test_cancelled_record_still_writes_the_end_line(tmp_path: Path) -> None:
    started = asyncio.Event()
    never = asyncio.Event()

    class BlockingReader(InterruptingReader):
        async def __anext__(self) -> ImuSample:
            started.set()
            await never.wait()
            raise AssertionError("unreachable")

    output = tmp_path / "capture.csv"
    task = asyncio.create_task(
        cli._record(
            "COM7",
            921_600,
            output,
            duration=None,
            count=None,
            reader_factory=lambda *_a, **_k: BlockingReader(RuntimeError()),
        )
    )
    await asyncio.wait_for(started.wait(), timeout=1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task

    assert output.read_text(encoding="utf-8").splitlines()[-1].startswith("# end ")


class EndlessReader(InterruptingReader):
    """A sensor that keeps sending, one sample every 10 ms, far longer than the duration.

    After 300 samples (about 3 s) it fails like a lost port, so a duration that is not passed
    on makes the test fail instead of hang.
    """

    async def __anext__(self) -> ImuSample:
        await asyncio.sleep(0.01)
        if self.sent == 300:
            raise ConnectionError("test reader ran past the duration")
        self.sent += 1
        return imu(self.sent % 256, None)


def test_cli_record_duration_stops_an_endless_stream_with_the_documented_queue(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    calls: list[tuple[tuple[object, ...], dict[str, object]]] = []
    readers: list[EndlessReader] = []

    def factory(*args: object, **kwargs: object) -> EndlessReader:
        calls.append((args, kwargs))
        readers.append(EndlessReader(RuntimeError()))
        return readers[-1]

    monkeypatch.setattr(cli, "AsyncIMUReader", factory)
    output = tmp_path / "capture.csv"
    started = time.monotonic()

    assert cli.main(["record", "COM7", "-o", str(output), "--duration", "0.2"]) == 0

    elapsed = time.monotonic() - started
    # A Windows timer can fire one clock tick (about 16 ms) early.
    assert 0.15 <= elapsed < 2
    assert calls == [(("COM7", 921_600), {"queue_size": 1024, "max_connect_failures": 3})]
    lines = output.read_text(encoding="utf-8").splitlines()
    assert lines[-1].startswith("# end ")
    rows = data_rows("\n".join(lines))
    assert 1 <= len(rows) <= readers[0].sent
    assert readers[0].stopped
    assert capsys.readouterr().out.startswith(f"Wrote {len(rows)} samples to capture.csv.")


def test_cli_record_refuses_an_existing_output_unless_forced(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    readers: list[InterruptingReader] = []

    def factory(*_args: object, **_kwargs: object) -> InterruptingReader:
        readers.append(InterruptingReader(KeyboardInterrupt()))
        return readers[-1]

    monkeypatch.setattr(cli, "AsyncIMUReader", factory)
    output = tmp_path / "capture.csv"
    output.write_text("an earlier capture\n", encoding="utf-8")

    assert cli.main(["record", "COM7", "-o", str(output)]) == 1

    assert output.read_text(encoding="utf-8") == "an earlier capture\n"
    assert readers == []
    assert "--force" in capsys.readouterr().err
    assert cli.main(["record", "COM7", "-o", str(output), "--force"]) == 130
    assert len(data_rows(output.read_text(encoding="utf-8"))) == 2
