from __future__ import annotations

import asyncio
import struct
from collections.abc import Callable

import pytest

from fdilink import AhrsSample, AsyncIMUReader, ImuSample, PacketId, build_frame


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
    assert reader.stats.decoder_rejected_candidates >= 1
    assert reader.stats.decoder_discarded_bytes >= len(b"noise") + 1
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
async def test_stop_with_full_queue_counts_discarded_sample() -> None:
    hold = asyncio.Event()
    calls = 0

    async def factory(_port: str, _baudrate: int) -> tuple[asyncio.StreamReader, FakeWriter]:
        nonlocal calls
        calls += 1
        if calls == 1:
            return stream_with(imu_frame(1)), FakeWriter()
        await hold.wait()
        raise AssertionError("unreachable")

    reader = AsyncIMUReader(queue_size=1, reconnect_delay=0, connection_factory=factory)
    reader.start()
    await wait_until(lambda: reader.stats.imu_frames == 1)

    await reader.stop()

    assert reader.stats.dropped_samples == 1
    with pytest.raises(StopAsyncIteration):
        await anext(reader)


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
    with pytest.raises(RuntimeError, match="factory bug"):
        await reader.stop()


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
