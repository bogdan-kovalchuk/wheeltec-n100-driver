from __future__ import annotations

import asyncio
import struct
from collections.abc import Callable
from typing import NoReturn

import pytest

from fdilink import (
    AhrsSample,
    AsyncIMUReader,
    ImuSample,
    PacketId,
    ReaderStats,
    build_frame,
    crc8,
)


class FakeWriter:
    def __init__(self) -> None:
        self.closed = False
        self.wait_closed_calls = 0

    def close(self) -> None:
        self.closed = True

    async def wait_closed(self) -> None:
        self.wait_closed_calls += 1


def stream_with(data: bytes, *, eof: bool = True) -> asyncio.StreamReader:
    reader = asyncio.StreamReader()
    reader.feed_data(data)
    if eof:
        reader.feed_eof()
    return reader


def imu_frame(sequence: int, value: float = 1.0) -> bytes:
    return build_frame(
        PacketId.IMU,
        struct.pack("<12fq", *(value + index for index in range(12)), sequence * 1_000),
        sequence=sequence,
    )


def ahrs_frame(sequence: int, value: float = 1.0) -> bytes:
    return build_frame(
        PacketId.AHRS,
        struct.pack("<10fq", *(value + index for index in range(10)), sequence * 1_000),
        sequence=sequence,
    )


async def wait_until(predicate: Callable[[], bool]) -> None:
    async def poll() -> None:
        while not predicate():
            await asyncio.sleep(0)

    await asyncio.wait_for(poll(), timeout=1)


@pytest.mark.asyncio
async def test_fragmented_frames_emit_timestamped_typed_samples() -> None:
    writer = FakeWriter()
    second_connection = asyncio.Event()
    calls = 0

    async def factory(_port: str, _baudrate: int) -> tuple[asyncio.StreamReader, FakeWriter]:
        nonlocal calls
        calls += 1
        if calls == 1:
            payload = imu_frame(4) + build_frame(0x7A, b"other") + ahrs_frame(5)
            return stream_with(payload), writer
        await second_connection.wait()
        raise AssertionError("unreachable")

    reader = AsyncIMUReader(
        "loopback",
        read_size=3,
        reconnect_delay=0,
        connection_factory=factory,
    )
    reader.start()
    imu = await asyncio.wait_for(anext(reader), timeout=1)
    ahrs = await asyncio.wait_for(anext(reader), timeout=1)

    assert isinstance(imu, ImuSample)
    assert isinstance(ahrs, AhrsSample)
    assert imu.sequence == 4
    assert ahrs.sequence == 5
    assert imu.host_monotonic_s is not None
    assert ahrs.host_monotonic_s is not None
    assert reader.latest_imu is imu
    assert reader.latest_ahrs is ahrs
    await wait_until(lambda: reader.stats.eof_events == 1)
    stats = reader.stats
    assert stats.frames_received == 3
    assert stats.imu_frames == 1
    assert stats.ahrs_frames == 1
    assert stats.unsupported_frames == 1
    assert stats.reconnects == 1
    await reader.stop()
    assert writer.closed
    assert writer.wait_closed_calls == 1


@pytest.mark.asyncio
async def test_corrupt_crc_is_ignored_and_decoder_stats_are_counted() -> None:
    corrupt = bytearray(imu_frame(1))
    corrupt[5] ^= 0x80
    writer = FakeWriter()
    hold = asyncio.Event()
    calls = 0

    async def factory(_port: str, _baudrate: int) -> tuple[asyncio.StreamReader, FakeWriter]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return stream_with(b"noise" + bytes(corrupt) + imu_frame(2)), writer
        await hold.wait()
        raise AssertionError("unreachable")

    reader = AsyncIMUReader(reconnect_delay=0, connection_factory=factory)
    reader.start()
    sample = await asyncio.wait_for(anext(reader), timeout=1)

    assert sample.sequence == 2
    assert reader.stats.frames_received == 1
    assert 0xFC not in corrupt[1:]
    assert reader.stats.decoder_rejected_candidates == 1
    assert reader.stats.decoder_discarded_bytes == len(b"noise") + len(corrupt)
    assert reader.stats.decoder_payload_checksum_errors == 1
    assert reader.stats.decoder_header_checksum_errors == 0
    await reader.stop()


@pytest.mark.asyncio
async def test_header_checksum_errors_are_counted_across_chunks() -> None:
    frame = imu_frame(2)
    assert crc8(b"\xfc" + frame[:3]) != frame[3]
    hold = asyncio.Event()
    calls = 0

    async def factory(_port: str, _baudrate: int) -> tuple[asyncio.StreamReader, FakeWriter]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return stream_with(b"\xfc" + frame + b"\xfc" + frame), FakeWriter()
        await hold.wait()
        raise AssertionError("unreachable")

    reader = AsyncIMUReader(reconnect_delay=0, read_size=7, connection_factory=factory)
    reader.start()
    first = await asyncio.wait_for(anext(reader), timeout=1)
    second = await asyncio.wait_for(anext(reader), timeout=1)

    assert (first.sequence, second.sequence) == (2, 2)
    assert reader.stats.decoder_header_checksum_errors == 2
    assert reader.stats.decoder_payload_checksum_errors == 0
    assert reader.stats.decoder_rejected_candidates == 2
    await reader.stop()


@pytest.mark.asyncio
async def test_queue_overflow_drops_oldest_and_keeps_newest() -> None:
    hold = asyncio.Event()
    calls = 0

    async def factory(_port: str, _baudrate: int) -> tuple[asyncio.StreamReader, FakeWriter]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return stream_with(imu_frame(1) + imu_frame(2) + imu_frame(3)), FakeWriter()
        await hold.wait()
        raise AssertionError("unreachable")

    reader = AsyncIMUReader(queue_size=2, reconnect_delay=0, connection_factory=factory)
    reader.start()
    await wait_until(lambda: reader.stats.imu_frames == 3)

    assert (await anext(reader)).sequence == 2
    assert (await anext(reader)).sequence == 3
    assert reader.stats.dropped_samples == 1
    await reader.stop()


@pytest.mark.asyncio
async def test_connection_failure_then_success_and_eof_reconnects() -> None:
    writer = FakeWriter()
    hold = asyncio.Event()
    calls = 0

    async def factory(_port: str, _baudrate: int) -> tuple[asyncio.StreamReader, FakeWriter]:
        nonlocal calls
        calls += 1
        if calls == 1:
            raise OSError("port unavailable")
        if calls == 2:
            return stream_with(ahrs_frame(9)), writer
        await hold.wait()
        raise AssertionError("unreachable")

    reader = AsyncIMUReader(reconnect_delay=0, connection_factory=factory)
    reader.start()
    sample = await asyncio.wait_for(anext(reader), timeout=1)
    await wait_until(lambda: calls == 3)

    assert sample.sequence == 9
    assert reader.stats.connection_errors == 1
    assert reader.stats.eof_events == 1
    assert reader.stats.reconnects == 2
    assert reader.stats.last_error == "serial stream reached EOF"
    await reader.stop()
    assert writer.closed
    assert writer.wait_closed_calls == 1


@pytest.mark.asyncio
async def test_stop_is_idempotent_closes_writer_and_wakes_blocked_iterator() -> None:
    stream = asyncio.StreamReader()
    writer = FakeWriter()
    connected = asyncio.Event()

    async def factory(_port: str, _baudrate: int) -> tuple[asyncio.StreamReader, FakeWriter]:
        connected.set()
        return stream, writer

    reader = AsyncIMUReader(connection_factory=factory)
    reader.start()
    await asyncio.wait_for(connected.wait(), timeout=1)
    waiting = asyncio.create_task(anext(reader))
    await asyncio.sleep(0)

    await reader.stop()
    await reader.stop()

    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(waiting, timeout=1)
    assert writer.closed
    assert writer.wait_closed_calls == 1
    assert not reader.is_running


@pytest.mark.asyncio
async def test_stop_during_reconnect_delay_wakes_iterator_without_retrying() -> None:
    calls = 0

    async def factory(_port: str, _baudrate: int) -> tuple[asyncio.StreamReader, FakeWriter]:
        nonlocal calls
        calls += 1
        raise OSError("port unavailable")

    reader = AsyncIMUReader(reconnect_delay=60, connection_factory=factory)
    reader.start()
    await wait_until(lambda: reader.stats.reconnects == 1)
    waiting = asyncio.create_task(anext(reader))

    await reader.stop()

    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(waiting, timeout=1)
    assert calls == 1
    assert reader.stats.connection_errors == 1


@pytest.mark.asyncio
async def test_programming_error_is_not_reconnected_or_hidden() -> None:
    calls = 0

    async def factory(_port: str, _baudrate: int) -> tuple[asyncio.StreamReader, FakeWriter]:
        nonlocal calls
        calls += 1
        raise RuntimeError("factory bug")

    reader = AsyncIMUReader(reconnect_delay=0, connection_factory=factory)
    reader.start()

    with pytest.raises(RuntimeError, match="factory bug"):
        await asyncio.wait_for(anext(reader), timeout=1)
    assert calls == 1
    # The iterator has delivered the error, so stop() does not raise it a second time.
    await reader.stop()


@pytest.mark.asyncio
async def test_worker_error_not_yet_seen_by_the_iterator_is_raised_by_stop_once() -> None:
    async def factory(_port: str, _baudrate: int) -> tuple[asyncio.StreamReader, FakeWriter]:
        raise RuntimeError("factory bug")

    reader = AsyncIMUReader(reconnect_delay=0, connection_factory=factory)
    reader.start()
    await wait_until(lambda: not reader.is_running)

    with pytest.raises(RuntimeError, match="factory bug"):
        await reader.stop()
    await reader.stop()
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(anext(reader), timeout=1)


@pytest.mark.asyncio
async def test_connection_error_caught_inside_async_with_is_not_raised_again_on_exit() -> None:
    async def factory(_port: str, _baudrate: int) -> tuple[asyncio.StreamReader, FakeWriter]:
        raise OSError("no such port")

    caught: list[ConnectionError] = []
    reader = AsyncIMUReader(reconnect_delay=0, max_connect_failures=1, connection_factory=factory)

    async def consume() -> None:
        async with reader:
            try:
                async for _sample in reader:
                    pass
            except ConnectionError as exc:
                caught.append(exc)

    # Bounded, so a lost connect limit fails the test instead of looping forever.
    await asyncio.wait_for(consume(), timeout=1)

    assert len(caught) == 1
    assert not reader.is_running


@pytest.mark.asyncio
async def test_repeated_anext_after_stop_does_not_hang() -> None:
    reader = AsyncIMUReader(connection_factory=lambda _p, _b: asyncio.Future())  # type: ignore[arg-type,return-value]
    await reader.stop()

    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(anext(reader), timeout=1)
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(anext(reader), timeout=1)


@pytest.mark.asyncio
async def test_writer_close_oserror_during_stop_is_not_counted_as_connection_error() -> None:
    stream = asyncio.StreamReader()
    connected = asyncio.Event()

    class FailingCloseWriter(FakeWriter):
        async def wait_closed(self) -> None:
            await super().wait_closed()
            raise OSError("port already gone")

    writer = FailingCloseWriter()

    async def factory(_port: str, _baudrate: int) -> tuple[asyncio.StreamReader, FakeWriter]:
        connected.set()
        return stream, writer

    reader = AsyncIMUReader(connection_factory=factory)
    reader.start()
    await asyncio.wait_for(connected.wait(), timeout=1)

    await reader.stop()

    assert writer.closed
    assert writer.wait_closed_calls == 1
    assert reader.stats.connection_errors == 0
    assert reader.stats.last_error is None


def test_async_reader_validates_port_and_bool_reconnect_delay() -> None:
    with pytest.raises(ValueError, match="port"):
        AsyncIMUReader("   ")
    with pytest.raises(ValueError, match="reconnect_delay"):
        AsyncIMUReader("COM7", reconnect_delay=True)


@pytest.mark.asyncio
async def test_async_with_and_async_for_on_the_real_reader() -> None:
    writer = FakeWriter()
    hold = asyncio.Event()
    calls = 0

    async def factory(_port: str, _baudrate: int) -> tuple[asyncio.StreamReader, FakeWriter]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return stream_with(imu_frame(1) + ahrs_frame(2), eof=False), writer
        await hold.wait()
        raise AssertionError("unreachable")

    received: list[int] = []
    async with AsyncIMUReader("COM7", connection_factory=factory) as reader:
        assert reader.is_running
        async for sample in reader:
            received.append(sample.sequence)
            if len(received) == 2:
                break

    assert received == [1, 2]
    assert not reader.is_running
    assert writer.closed
    assert writer.wait_closed_calls == 1
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(anext(reader), timeout=1)


@pytest.mark.asyncio
async def test_anext_before_start_raises_instead_of_blocking() -> None:
    reader = AsyncIMUReader(connection_factory=lambda _p, _b: asyncio.Future())  # type: ignore[arg-type,return-value]

    with pytest.raises(RuntimeError, match="start"):
        await asyncio.wait_for(anext(reader), timeout=1)


@pytest.mark.asyncio
async def test_stopped_reader_cannot_be_restarted() -> None:
    reader = AsyncIMUReader(connection_factory=lambda _p, _b: asyncio.Future())  # type: ignore[arg-type,return-value]
    reader.start()
    await reader.stop()

    with pytest.raises(RuntimeError, match="restarted"):
        reader.start()
    assert not reader.is_running


@pytest.mark.asyncio
async def test_reader_that_ended_with_an_error_cannot_be_restarted() -> None:
    attempts = 0

    async def failing_factory(_port: str, _baudrate: int) -> NoReturn:
        nonlocal attempts
        attempts += 1
        raise OSError("no such port")

    reader = AsyncIMUReader(
        "test", reconnect_delay=0, max_connect_failures=2, connection_factory=failing_factory
    )
    reader.start()
    with pytest.raises(ConnectionError):
        await anext(reader)

    with pytest.raises(RuntimeError, match="create a new one"):
        reader.start()

    assert not reader.is_running
    assert attempts == 2
    await reader.stop()


@pytest.mark.asyncio
async def test_cancelling_the_caller_of_stop_is_not_swallowed() -> None:
    connected = asyncio.Event()
    closing = asyncio.Event()
    release = asyncio.Event()

    class SlowCloseWriter(FakeWriter):
        async def wait_closed(self) -> None:
            await super().wait_closed()
            closing.set()
            await release.wait()

    writer = SlowCloseWriter()

    async def factory(_port: str, _baudrate: int) -> tuple[asyncio.StreamReader, FakeWriter]:
        connected.set()
        return asyncio.StreamReader(), writer

    reader = AsyncIMUReader(connection_factory=factory)
    reader.start()
    await asyncio.wait_for(connected.wait(), timeout=1)
    stopper = asyncio.create_task(reader.stop())
    await asyncio.wait_for(closing.wait(), timeout=1)

    stopper.cancel()
    with pytest.raises(asyncio.CancelledError):
        await stopper

    release.set()
    await wait_until(lambda: not reader.is_running)
    assert writer.wait_closed_calls == 1
    with pytest.raises(StopAsyncIteration):
        await asyncio.wait_for(anext(reader), timeout=1)


@pytest.mark.asyncio
async def test_stop_after_a_cancelled_stop_waits_for_the_worker() -> None:
    connected = asyncio.Event()
    closing = asyncio.Event()
    release = asyncio.Event()

    class SlowCloseWriter(FakeWriter):
        async def wait_closed(self) -> None:
            await super().wait_closed()
            closing.set()
            await release.wait()

    async def factory(_port: str, _baudrate: int) -> tuple[asyncio.StreamReader, FakeWriter]:
        connected.set()
        return asyncio.StreamReader(), SlowCloseWriter()

    reader = AsyncIMUReader(connection_factory=factory)
    reader.start()
    await asyncio.wait_for(connected.wait(), timeout=1)
    first = asyncio.create_task(reader.stop())
    await asyncio.wait_for(closing.wait(), timeout=1)
    first.cancel()
    with pytest.raises(asyncio.CancelledError):
        await first
    assert reader.is_running

    second = asyncio.create_task(reader.stop())
    await asyncio.sleep(0.01)
    assert not second.done()
    release.set()
    await asyncio.wait_for(second, timeout=1)

    assert not reader.is_running


@pytest.mark.asyncio
@pytest.mark.parametrize("end", ["eof", "stop"])
async def test_incomplete_frame_bytes_are_counted_as_discarded(end: str) -> None:
    hold = asyncio.Event()
    calls = 0
    frame = imu_frame(1)

    async def factory(_port: str, _baudrate: int) -> tuple[asyncio.StreamReader, FakeWriter]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return stream_with(frame + frame[:30], eof=end == "eof"), FakeWriter()
        await hold.wait()
        raise AssertionError("unreachable")

    reader = AsyncIMUReader(reconnect_delay=0, connection_factory=factory)
    reader.start()
    assert (await asyncio.wait_for(anext(reader), timeout=1)).sequence == 1
    if end == "eof":
        await wait_until(lambda: reader.stats.eof_events == 1)
    else:
        await asyncio.sleep(0)
        await reader.stop()

    assert reader.stats.decoder_discarded_bytes == 30
    assert reader.stats.decoder_rejected_candidates == 0
    await reader.stop()


@pytest.mark.asyncio
async def test_connection_failures_end_the_reader_after_the_configured_limit() -> None:
    calls = 0

    async def factory(_port: str, _baudrate: int) -> tuple[asyncio.StreamReader, FakeWriter]:
        nonlocal calls
        calls += 1
        raise OSError(f"no such port, attempt {calls}")

    reader = AsyncIMUReader(
        "COM9", reconnect_delay=0, max_connect_failures=3, connection_factory=factory
    )
    reader.start()

    with pytest.raises(ConnectionError, match="'COM9' after 3 attempts") as raised:
        await asyncio.wait_for(anext(reader), timeout=1)

    assert "no such port, attempt 3" in str(raised.value)
    assert isinstance(raised.value.__cause__, OSError)
    assert calls == 3
    assert reader.stats.connection_errors == 3
    assert reader.stats.reconnects == 2
    await reader.stop()


@pytest.mark.asyncio
async def test_successful_open_resets_the_connection_failure_count() -> None:
    hold = asyncio.Event()
    calls = 0

    async def factory(_port: str, _baudrate: int) -> tuple[asyncio.StreamReader, FakeWriter]:
        nonlocal calls
        calls += 1
        if calls in (1, 2, 4, 5):
            raise OSError("port unavailable")
        if calls == 3:
            return stream_with(b""), FakeWriter()
        if calls == 6:
            return stream_with(imu_frame(6)), FakeWriter()
        await hold.wait()
        raise AssertionError("unreachable")

    reader = AsyncIMUReader(reconnect_delay=0, max_connect_failures=3, connection_factory=factory)
    reader.start()

    assert (await asyncio.wait_for(anext(reader), timeout=1)).sequence == 6
    assert reader.stats.connection_errors == 4
    await reader.stop()


@pytest.mark.parametrize("limit", [0, -1, True, 1.5])
def test_max_connect_failures_must_be_a_positive_integer(limit: object) -> None:
    with pytest.raises(ValueError, match="max_connect_failures"):
        AsyncIMUReader("COM7", max_connect_failures=limit)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_factory_that_returns_after_cancellation_is_not_counted_as_eof() -> None:
    entered = asyncio.Event()
    writer = FakeWriter()

    async def factory(_port: str, _baudrate: int) -> tuple[asyncio.StreamReader, FakeWriter]:
        entered.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            pass
        return asyncio.StreamReader(), writer

    reader = AsyncIMUReader(connection_factory=factory)
    reader.start()
    await asyncio.wait_for(entered.wait(), timeout=1)

    await reader.stop()

    assert writer.closed
    assert reader.stats.eof_events == 0
    assert reader.stats.reconnects == 0
    assert reader.stats.last_error is None


@pytest.mark.asyncio
async def test_factory_oserror_caused_by_stop_is_not_counted() -> None:
    entered = asyncio.Event()

    async def factory(_port: str, _baudrate: int) -> tuple[asyncio.StreamReader, FakeWriter]:
        entered.set()
        try:
            await asyncio.sleep(3600)
        except asyncio.CancelledError:
            raise OSError("port closed while opening") from None
        raise AssertionError("unreachable")

    reader = AsyncIMUReader(connection_factory=factory)
    reader.start()
    await asyncio.wait_for(entered.wait(), timeout=1)

    await reader.stop()

    assert reader.stats.connection_errors == 0
    assert reader.stats.last_error is None


@pytest.mark.asyncio
async def test_stop_while_closing_after_eof_does_not_schedule_a_reconnect() -> None:
    closing = asyncio.Event()

    class CancelSwallowingWriter(FakeWriter):
        async def wait_closed(self) -> None:
            await super().wait_closed()
            closing.set()
            try:
                await asyncio.sleep(3600)
            except asyncio.CancelledError:
                pass

    writer = CancelSwallowingWriter()

    async def factory(_port: str, _baudrate: int) -> tuple[asyncio.StreamReader, FakeWriter]:
        return stream_with(b""), writer

    reader = AsyncIMUReader(reconnect_delay=0, connection_factory=factory)
    reader.start()
    await asyncio.wait_for(closing.wait(), timeout=1)

    await reader.stop()

    assert reader.stats.eof_events == 1
    assert reader.stats.reconnects == 0
    assert writer.wait_closed_calls == 1


def test_reader_stats_aliases_return_the_named_counters() -> None:
    stats = ReaderStats(
        frames_received=1,
        imu_frames=2,
        ahrs_frames=3,
        unsupported_frames=4,
        dropped_samples=5,
        reconnects=6,
        connection_errors=7,
        eof_events=8,
        decoder_rejected_candidates=9,
        decoder_discarded_bytes=10,
        last_error=None,
    )

    assert stats.transport_errors == 7
    assert stats.rejected_candidates == 9
    assert stats.discarded_bytes == 10


@pytest.mark.parametrize(
    ("option", "value"),
    [("baudrate", 0), ("baudrate", True), ("queue_size", 0), ("read_size", -1)],
)
def test_async_reader_rejects_invalid_sizes(option: str, value: object) -> None:
    with pytest.raises(ValueError, match=option):
        AsyncIMUReader("COM7", **{option: value})  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_start_twice_keeps_one_worker() -> None:
    calls = 0
    hold = asyncio.Event()

    async def factory(_port: str, _baudrate: int) -> tuple[asyncio.StreamReader, FakeWriter]:
        nonlocal calls
        calls += 1
        await hold.wait()
        raise AssertionError("unreachable")

    reader = AsyncIMUReader(connection_factory=factory)
    reader.start()
    reader.start()
    await wait_until(lambda: calls == 1)
    await asyncio.sleep(0)

    assert calls == 1
    await reader.stop()


@pytest.mark.asyncio
async def test_writer_close_error_after_eof_is_counted() -> None:
    hold = asyncio.Event()
    calls = 0

    class FailingCloseWriter(FakeWriter):
        def close(self) -> None:
            super().close()
            raise OSError("close failed")

    async def factory(_port: str, _baudrate: int) -> tuple[asyncio.StreamReader, FakeWriter]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return stream_with(b""), FailingCloseWriter()
        await hold.wait()
        raise AssertionError("unreachable")

    reader = AsyncIMUReader(reconnect_delay=0, connection_factory=factory)
    reader.start()
    await wait_until(lambda: calls == 2)

    assert reader.stats.eof_events == 1
    assert reader.stats.connection_errors == 1
    assert reader.stats.last_error == "OSError: close failed"
    await reader.stop()


@pytest.mark.asyncio
async def test_read_error_after_open_does_not_count_toward_the_open_limit() -> None:
    hold = asyncio.Event()
    calls = 0
    writer = FakeWriter()

    async def factory(_port: str, _baudrate: int) -> tuple[asyncio.StreamReader, FakeWriter]:
        nonlocal calls
        calls += 1
        if calls <= 2:
            stream = asyncio.StreamReader()
            stream.set_exception(OSError("device disconnected"))
            return stream, writer
        await hold.wait()
        raise AssertionError("unreachable")

    reader = AsyncIMUReader(reconnect_delay=0, max_connect_failures=1, connection_factory=factory)
    reader.start()
    await wait_until(lambda: calls == 3)

    assert reader.is_running
    assert reader.stats.connection_errors == 2
    assert reader.stats.last_error == "OSError: device disconnected"
    assert writer.wait_closed_calls == 2
    await reader.stop()


def held_back_frames() -> bytes:
    """A false header that declares 255 payload bytes, then two complete frames."""

    header = bytes((0xFC, 0x77, 0xFF, 0x00))
    return header + bytes((crc8(header),)) + imu_frame(1) + ahrs_frame(2)


@pytest.mark.parametrize("error", [None, OSError("unplugged")])
@pytest.mark.asyncio
async def test_frames_behind_a_false_header_are_read_when_the_connection_ends(
    error: OSError | None,
) -> None:
    calls = 0

    async def factory(_port: str, _baudrate: int) -> tuple[asyncio.StreamReader, FakeWriter]:
        nonlocal calls
        calls += 1
        if calls > 1:
            await asyncio.Event().wait()
        stream = stream_with(held_back_frames(), eof=error is None)
        if error is not None:
            # The buffered bytes are read first, then the error is raised.
            asyncio.get_running_loop().call_later(0.01, stream.set_exception, error)
        return stream, FakeWriter()

    reader = AsyncIMUReader(reconnect_delay=0, connection_factory=factory)
    reader.start()

    samples = [await asyncio.wait_for(anext(reader), timeout=1) for _ in range(2)]

    assert [sample.sequence for sample in samples] == [1, 2]
    stats = reader.stats
    assert (stats.imu_frames, stats.ahrs_frames, stats.connections_opened) == (1, 1, 1)
    assert (stats.rejected_candidates, stats.discarded_bytes) == (1, 5)
    await reader.stop()


@pytest.mark.asyncio
async def test_the_end_of_a_full_queue_pushes_no_sample_out() -> None:
    async def factory(_port: str, _baudrate: int) -> tuple[asyncio.StreamReader, FakeWriter]:
        return stream_with(imu_frame(1) + imu_frame(2), eof=False), FakeWriter()

    reader = AsyncIMUReader(queue_size=2, connection_factory=factory)
    reader.start()
    await wait_until(lambda: reader.stats.imu_frames == 2)
    await reader.stop()

    assert reader.stats.dropped_samples == 0
    assert [sample.sequence async for sample in reader] == [1, 2]


@pytest.mark.asyncio
async def test_stop_raises_the_error_of_a_worker_that_ended_in_the_same_loop_turn() -> None:
    failing = asyncio.Event()
    finished_before_stop = []

    async def factory(_port: str, _baudrate: int) -> NoReturn:
        # The waiting task is queued before the callbacks of the worker, which ends here.
        failing.set()
        raise OSError("port lost")

    reader = AsyncIMUReader(max_connect_failures=1, connection_factory=factory)

    async def stop_at_once() -> None:
        await failing.wait()
        finished_before_stop.append(not reader.is_running)
        await reader.stop()

    stopping = asyncio.create_task(stop_at_once())
    await asyncio.sleep(0)
    reader.start()

    with pytest.raises(ConnectionError, match="port lost"):
        await stopping
    assert finished_before_stop == [True]


@pytest.mark.asyncio
async def test_bytes_still_held_at_the_stop_are_discarded() -> None:
    data = held_back_frames()

    async def factory(_port: str, _baudrate: int) -> tuple[asyncio.StreamReader, FakeWriter]:
        return stream_with(data, eof=False), FakeWriter()

    reader = AsyncIMUReader(connection_factory=factory)
    reader.start()
    await wait_until(lambda: reader.stats.connections_opened == 1)
    for _ in range(5):
        await asyncio.sleep(0)
    await reader.stop()

    assert reader.stats.frames_received == 0
    assert reader.stats.discarded_bytes == len(data)
