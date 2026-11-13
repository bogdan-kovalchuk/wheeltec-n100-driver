"""Asynchronous serial reader for WHEELTEC N100 telemetry."""

from __future__ import annotations

import asyncio
import math
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from types import TracebackType
from typing import Protocol, TypeAlias, cast

import serial_asyncio  # type: ignore[import-untyped]

from .codec import FrameDecoder
from .models import AhrsSample, ImuSample, decode_ahrs, decode_imu
from .protocol import PacketId

N100Sample: TypeAlias = ImuSample | AhrsSample


class AsyncStreamWriter(Protocol):
    """Subset of ``asyncio.StreamWriter`` required by the reader."""

    def close(self) -> None: ...

    async def wait_closed(self) -> None: ...


ConnectionFactory: TypeAlias = Callable[
    [str, int], Awaitable[tuple[asyncio.StreamReader, AsyncStreamWriter]]
]


@dataclass(frozen=True, slots=True)
class ReaderStats:
    """Immutable snapshot of reader diagnostics.

    The two checksum counters and ``connections_opened`` (how often the port was opened) come
    last and default to 0, so code that builds a ``ReaderStats`` without them still works.
    """

    frames_received: int
    imu_frames: int
    ahrs_frames: int
    unsupported_frames: int
    dropped_samples: int
    reconnects: int
    connection_errors: int
    eof_events: int
    decoder_rejected_candidates: int
    decoder_discarded_bytes: int
    last_error: str | None
    decoder_header_checksum_errors: int = 0
    decoder_payload_checksum_errors: int = 0
    connections_opened: int = 0

    @property
    def transport_errors(self) -> int:
        """Alias for ``connection_errors``."""

        return self.connection_errors

    @property
    def rejected_candidates(self) -> int:
        """Return the number of candidates rejected by frame decoders."""

        return self.decoder_rejected_candidates

    @property
    def discarded_bytes(self) -> int:
        """Return the number of bytes discarded by frame decoders."""

        return self.decoder_discarded_bytes


@dataclass(slots=True)
class _ReaderCounters:
    frames_received: int = 0
    imu_frames: int = 0
    ahrs_frames: int = 0
    unsupported_frames: int = 0
    dropped_samples: int = 0
    reconnects: int = 0
    connection_errors: int = 0
    eof_events: int = 0
    rejected_candidates: int = 0
    discarded_bytes: int = 0
    header_checksum_errors: int = 0
    payload_checksum_errors: int = 0
    connections_opened: int = 0
    last_error: str | None = None


@dataclass(frozen=True, slots=True)
class _EndOfSamples:
    pass


_END_OF_SAMPLES = _EndOfSamples()


async def _open_serial_connection(
    port: str, baudrate: int
) -> tuple[asyncio.StreamReader, AsyncStreamWriter]:
    connection = await serial_asyncio.open_serial_connection(url=port, baudrate=baudrate)
    return cast(tuple[asyncio.StreamReader, AsyncStreamWriter], connection)


class AsyncIMUReader:
    """Read validated IMU and AHRS frames from an N100-compatible serial stream.

    This single-consumer iterator drops the oldest queued sample when the queue
    is full. It reconnects after an EOF or a serial error. With
    ``max_connect_failures`` set, it ends with ``ConnectionError`` after that many
    consecutive failed attempts to open the port; ``None`` retries without limit.
    A reader that was stopped or ended with an error cannot be started again.
    """

    def __init__(
        self,
        port: str = "/dev/ttyUSB0",
        baudrate: int = 921_600,
        *,
        queue_size: int = 32,
        reconnect_delay: float = 0.5,
        read_size: int = 1024,
        max_connect_failures: int | None = None,
        connection_factory: ConnectionFactory | None = None,
    ) -> None:
        if not isinstance(port, str) or not port.strip():
            raise ValueError("port must be a non-empty string")
        if isinstance(baudrate, bool) or not isinstance(baudrate, int) or baudrate <= 0:
            raise ValueError("baudrate must be a positive integer")
        if isinstance(queue_size, bool) or not isinstance(queue_size, int) or queue_size <= 0:
            raise ValueError("queue_size must be a positive integer")
        if isinstance(read_size, bool) or not isinstance(read_size, int) or read_size <= 0:
            raise ValueError("read_size must be a positive integer")
        if (
            isinstance(reconnect_delay, bool)
            or not isinstance(reconnect_delay, (int, float))
            or not math.isfinite(reconnect_delay)
            or reconnect_delay < 0
        ):
            raise ValueError("reconnect_delay must be finite and non-negative")
        if max_connect_failures is not None and (
            isinstance(max_connect_failures, bool)
            or not isinstance(max_connect_failures, int)
            or max_connect_failures <= 0
        ):
            raise ValueError("max_connect_failures must be a positive integer or None")

        self.port = port
        self.baudrate = baudrate
        self.reconnect_delay = reconnect_delay
        self.read_size = read_size
        self.max_connect_failures = max_connect_failures
        self._connection_factory = connection_factory or _open_serial_connection
        self._queue: asyncio.Queue[N100Sample | _EndOfSamples] = asyncio.Queue()
        self._queue_size = queue_size
        self._task: asyncio.Task[None] | None = None
        self._stopping = False
        self._stopped = False
        self._end_signalled = False
        self._exhausted = False
        self._worker_error: BaseException | None = None
        self._worker_error_raised = False
        self._counters = _ReaderCounters()
        self.latest_imu: ImuSample | None = None
        self.latest_ahrs: AhrsSample | None = None

    @property
    def stats(self) -> ReaderStats:
        """Return the current reader statistics."""

        counters = self._counters
        return ReaderStats(
            frames_received=counters.frames_received,
            imu_frames=counters.imu_frames,
            ahrs_frames=counters.ahrs_frames,
            unsupported_frames=counters.unsupported_frames,
            dropped_samples=counters.dropped_samples,
            reconnects=counters.reconnects,
            connection_errors=counters.connection_errors,
            eof_events=counters.eof_events,
            decoder_rejected_candidates=counters.rejected_candidates,
            decoder_discarded_bytes=counters.discarded_bytes,
            last_error=counters.last_error,
            decoder_header_checksum_errors=counters.header_checksum_errors,
            decoder_payload_checksum_errors=counters.payload_checksum_errors,
            connections_opened=counters.connections_opened,
        )

    @property
    def is_running(self) -> bool:
        """Return whether the serial worker is active."""

        return self._task is not None and not self._task.done()

    def start(self) -> None:
        """Start the serial worker on the running event loop."""

        if self.is_running:
            return
        if self._stopped:
            raise RuntimeError("a stopped reader cannot be restarted")
        if self._task is not None:
            # The iterator has ended for good, so samples of a second worker could not be read.
            raise RuntimeError("a reader that ended cannot be restarted; create a new one")
        self._task = asyncio.create_task(self._run(), name="fdilink-n100-reader")
        self._task.add_done_callback(self._worker_finished)

    async def stop(self) -> None:
        """Stop the worker and wake any waiting consumer. Repeated calls are safe.

        Returns once the worker has finished, also when an earlier ``stop()`` was cancelled
        while it waited. An error that ended the worker is raised once: by the iterator if it
        reached the end of the samples first, otherwise by ``stop()``.
        """

        if not self._stopped:
            self._stopping = True
            self._stopped = True
            if self._task is not None:
                self._task.cancel()
        task = self._task
        try:
            if task is not None:
                # asyncio.wait() does not raise the worker's CancelledError, so a
                # CancelledError here means the caller of stop() was cancelled.
                await asyncio.wait((task,))
                self._raise_worker_error_once()
        finally:
            if task is None or task.done():
                self._task = None
            self._signal_end()

    async def __aenter__(self) -> AsyncIMUReader:  # noqa: PYI034
        self.start()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        del exc_type, exc_value, traceback
        await self.stop()

    def __aiter__(self) -> AsyncIMUReader:
        return self

    async def __anext__(self) -> N100Sample:
        if self._exhausted:
            raise StopAsyncIteration
        if self._task is None and not self._stopped:
            raise RuntimeError("reader is not started; call start() or use 'async with'")
        item = await self._queue.get()
        if isinstance(item, _EndOfSamples):
            self._exhausted = True
            self._raise_worker_error_once()
            raise StopAsyncIteration
        return item

    def _raise_worker_error_once(self) -> None:
        error = self._worker_error
        if error is not None and not self._worker_error_raised:
            self._worker_error_raised = True
            raise error

    async def _run(self) -> None:
        connect_failures = 0
        while not self._stopping:
            writer: AsyncStreamWriter | None = None
            try:
                reader, writer = await self._connection_factory(self.port, self.baudrate)
                connect_failures = 0
                self._counters.connections_opened += 1
                await self._read_stream(reader)
                if self._stopping:
                    return
                self._counters.eof_events += 1
                self._counters.last_error = "serial stream reached EOF"
            except OSError as exc:
                if self._stopping:
                    return
                self._counters.connection_errors += 1
                self._counters.last_error = f"{type(exc).__name__}: {exc}"
                if writer is None:
                    connect_failures += 1
                    if connect_failures == self.max_connect_failures:
                        raise ConnectionError(
                            f"could not open serial port {self.port!r} after "
                            f"{connect_failures} attempts: {self._counters.last_error}"
                        ) from exc
            finally:
                if writer is not None:
                    await self._close_writer(writer)

            if self._stopping:
                return
            self._counters.reconnects += 1
            await asyncio.sleep(self.reconnect_delay)

    async def _read_stream(self, reader: asyncio.StreamReader) -> None:
        decoder = FrameDecoder()
        try:
            while not self._stopping:
                chunk = await reader.read(self.read_size)
                if not chunk:
                    return
                self._decode(decoder, chunk)
        finally:
            if not self._stopping:
                self._decode(decoder, None)
            # The bytes that are still held are lost when the stream ends or the reader stops.
            self._counters.discarded_bytes += len(decoder.buffered_bytes)

    def _decode(self, decoder: FrameDecoder, chunk: bytes | None) -> None:
        """Count and publish the frames in ``chunk``; None means that the stream has ended."""

        rejected_before = decoder.rejected_candidates
        discarded_before = decoder.discarded_bytes
        header_errors_before = decoder.header_checksum_errors
        payload_errors_before = decoder.payload_checksum_errors
        frames = decoder.finish() if chunk is None else decoder.feed(chunk)
        counters = self._counters
        counters.rejected_candidates += decoder.rejected_candidates - rejected_before
        counters.discarded_bytes += decoder.discarded_bytes - discarded_before
        counters.header_checksum_errors += decoder.header_checksum_errors - header_errors_before
        counters.payload_checksum_errors += decoder.payload_checksum_errors - payload_errors_before

        for frame in frames:
            self._counters.frames_received += 1
            host_monotonic_s = time.monotonic()
            if frame.packet_id == PacketId.IMU:
                imu_sample = decode_imu(frame, host_monotonic_s=host_monotonic_s)
                self.latest_imu = imu_sample
                self._counters.imu_frames += 1
                self._publish(imu_sample)
            elif frame.packet_id == PacketId.AHRS:
                ahrs_sample = decode_ahrs(frame, host_monotonic_s=host_monotonic_s)
                self.latest_ahrs = ahrs_sample
                self._counters.ahrs_frames += 1
                self._publish(ahrs_sample)
            else:
                self._counters.unsupported_frames += 1

    def _publish(self, sample: N100Sample) -> None:
        # The queue itself has no limit: the end marker must fit without pushing a sample out.
        if self._queue.qsize() >= self._queue_size:
            self._queue.get_nowait()
            self._counters.dropped_samples += 1
        self._queue.put_nowait(sample)

    async def _close_writer(self, writer: AsyncStreamWriter) -> None:
        try:
            try:
                writer.close()
            finally:
                await writer.wait_closed()
        except OSError as exc:
            if not self._stopping:
                self._counters.connection_errors += 1
                self._counters.last_error = f"{type(exc).__name__}: {exc}"

    def _worker_finished(self, task: asyncio.Task[None]) -> None:
        if not task.cancelled():
            self._worker_error = task.exception()
        if not self._stopping:
            self._signal_end()

    def _signal_end(self) -> None:
        if self._end_signalled:
            return
        self._end_signalled = True
        self._queue.put_nowait(_END_OF_SAMPLES)


AsyncN100Reader = AsyncIMUReader


__all__ = [
    "AsyncIMUReader",
    "AsyncN100Reader",
    "AsyncStreamWriter",
    "ConnectionFactory",
    "N100Sample",
    "ReaderStats",
]
