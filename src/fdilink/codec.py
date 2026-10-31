"""FDI-Link framing, checksums, and incremental stream decoding."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TypeAlias

from .protocol import (
    FRAME_END,
    FRAME_OVERHEAD,
    FRAME_START,
    KNOWN_PAYLOAD_LENGTHS,
    MAX_PAYLOAD_LENGTH,
    MIN_FRAME_LENGTH,
    MIN_PAYLOAD_LENGTH,
)

ReadableBuffer: TypeAlias = bytes | bytearray | memoryview


class FDILinkError(ValueError):
    """Base class for protocol validation failures."""


class FrameFormatError(FDILinkError):
    """The byte sequence is not a structurally valid FDI-Link frame."""


class FrameMarkerError(FrameFormatError):
    """A frame start or end marker is invalid."""


class FrameLengthError(FrameFormatError):
    """A frame or payload has an invalid length."""


class KnownPacketLengthError(FrameLengthError):
    """A known packet ID has an unexpected payload length."""


class ChecksumError(FDILinkError):
    """A frame checksum does not match its protected bytes."""


class HeaderChecksumError(ChecksumError):
    """The CRC8 protecting the four-byte frame header is invalid."""


class PayloadChecksumError(ChecksumError):
    """The CRC16 protecting the payload is invalid."""


def _build_crc8_table() -> tuple[int, ...]:
    table: list[int] = []
    for byte in range(256):
        value = byte
        for _ in range(8):
            value = (value >> 1) ^ 0x8C if value & 1 else value >> 1
        table.append(value)
    return tuple(table)


def _build_crc16_table() -> tuple[int, ...]:
    table: list[int] = []
    for byte in range(256):
        value = byte << 8
        for _ in range(8):
            value = ((value << 1) ^ 0x1021) & 0xFFFF if value & 0x8000 else (value << 1) & 0xFFFF
        table.append(value)
    return tuple(table)


_CRC8_TABLE = _build_crc8_table()
_CRC16_TABLE = _build_crc16_table()


def _as_byte_view(data: ReadableBuffer, name: str) -> memoryview:
    if isinstance(data, (bytes, bytearray)):
        return memoryview(data)
    if isinstance(data, memoryview):
        if data.ndim != 1 or data.format != "B":
            raise TypeError(f"{name} must be a 1-D unsigned byte memoryview")
        return data if data.c_contiguous else memoryview(data.tobytes())
    raise TypeError(f"{name} must be bytes, bytearray, or memoryview")


def crc8(data: ReadableBuffer) -> int:
    """Return the reflected CRC8 used by the four-byte FDI-Link header."""

    value = 0
    for byte in _as_byte_view(data, "data"):
        value = _CRC8_TABLE[value ^ byte]
    return value


def crc16(data: ReadableBuffer) -> int:
    """Return the payload CRC16 (poly 0x1021, init 0, no reflection/xorout)."""

    value = 0
    for byte in _as_byte_view(data, "data"):
        value = ((value << 8) & 0xFFFF) ^ _CRC16_TABLE[((value >> 8) ^ byte) & 0xFF]
    return value


def _validate_byte(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 0xFF:
        raise ValueError(f"{name} must be an integer from 0 to 255")


def _known_payload_length_matches(packet_id: int, payload_length: int) -> bool:
    expected = KNOWN_PAYLOAD_LENGTHS.get(packet_id)
    return expected is None or payload_length == expected


def _validate_known_payload_length(packet_id: int, payload_length: int) -> None:
    if not _known_payload_length_matches(packet_id, payload_length):
        raise KnownPacketLengthError(
            f"packet 0x{packet_id:02X} requires {KNOWN_PAYLOAD_LENGTHS[packet_id]} payload bytes, "
            f"got {payload_length}"
        )


def _validate_payload_length(payload_length: int) -> None:
    if not MIN_PAYLOAD_LENGTH <= payload_length <= MAX_PAYLOAD_LENGTH:
        raise FrameLengthError(
            f"payload length must be from {MIN_PAYLOAD_LENGTH} to {MAX_PAYLOAD_LENGTH} bytes"
        )


@dataclass(frozen=True, slots=True)
class FDILinkFrame:
    """A validated logical FDI-Link frame."""

    packet_id: int
    sequence: int
    payload: bytes

    def __post_init__(self) -> None:
        _validate_byte("packet_id", self.packet_id)
        _validate_byte("sequence", self.sequence)
        if not isinstance(self.payload, bytes):
            raise TypeError("payload must be bytes")
        _validate_payload_length(len(self.payload))
        _validate_known_payload_length(self.packet_id, len(self.payload))

    def to_bytes(self) -> bytes:
        """Encode this logical frame to its wire representation."""

        return build_frame(self.packet_id, self.payload, sequence=self.sequence)

    @classmethod
    def from_bytes(cls, data: ReadableBuffer) -> FDILinkFrame:
        """Parse and validate one complete wire frame."""

        return parse_frame(data)


def build_frame(packet_id: int, payload: ReadableBuffer, *, sequence: int = 0) -> bytes:
    """Build a complete, checksum-protected FDI-Link frame."""

    _validate_byte("packet_id", packet_id)
    _validate_byte("sequence", sequence)
    payload_bytes = _as_byte_view(payload, "payload").tobytes()
    _validate_payload_length(len(payload_bytes))
    _validate_known_payload_length(packet_id, len(payload_bytes))

    header = bytes((FRAME_START, packet_id, len(payload_bytes), sequence))
    payload_crc = crc16(payload_bytes)
    return (
        header
        + bytes((crc8(header), payload_crc >> 8, payload_crc & 0xFF))
        + payload_bytes
        + bytes((FRAME_END,))
    )


def parse_frame(data: ReadableBuffer) -> FDILinkFrame:
    """Parse and validate one complete wire frame."""

    raw = _as_byte_view(data, "data").tobytes()
    if len(raw) < MIN_FRAME_LENGTH:
        raise FrameLengthError(f"frame requires at least {MIN_FRAME_LENGTH} bytes, got {len(raw)}")
    if raw[0] != FRAME_START:
        raise FrameMarkerError(f"invalid frame start 0x{raw[0]:02X}")

    payload_length = raw[2]
    expected_length = payload_length + FRAME_OVERHEAD
    if len(raw) != expected_length:
        raise FrameLengthError(
            f"declared payload requires {expected_length} frame bytes, got {len(raw)}"
        )
    if raw[-1] != FRAME_END:
        raise FrameMarkerError(f"invalid frame end 0x{raw[-1]:02X}")

    packet_id = raw[1]
    _validate_known_payload_length(packet_id, payload_length)
    if crc8(raw[:4]) != raw[4]:
        raise HeaderChecksumError("header CRC8 mismatch")

    payload = raw[7:-1]
    expected_crc16 = int.from_bytes(raw[5:7], byteorder="big")
    if crc16(payload) != expected_crc16:
        raise PayloadChecksumError("payload CRC16 mismatch")
    return FDILinkFrame(packet_id=packet_id, sequence=raw[3], payload=payload)


@dataclass(slots=True)
class FrameDecoder:
    """Extract validated frames from arbitrary serial byte chunks.

    Counters: ``discarded_bytes`` counts bytes that did not end up in a valid frame;
    ``rejected_candidates`` counts start bytes that did not begin a valid frame, for any
    reason. Of those, ``header_checksum_errors`` failed the header CRC8 (a start byte value in
    noise or inside a payload fails it too) and ``payload_checksum_errors`` had a valid header,
    length and end marker but failed the payload CRC16 (as a rule a damaged frame, rarely a
    chance match). Call :meth:`finish` when the stream has ended.
    """

    _buffer: bytearray = field(default_factory=bytearray, init=False, repr=False)
    discarded_bytes: int = field(default=0, init=False)
    rejected_candidates: int = field(default=0, init=False)
    header_checksum_errors: int = field(default=0, init=False)
    payload_checksum_errors: int = field(default=0, init=False)

    @property
    def buffered_bytes(self) -> bytes:
        """Return the incomplete bytes currently buffered."""

        return bytes(self._buffer)

    def reset(self) -> None:
        """Discard buffered input and reset diagnostic counters."""

        self._buffer.clear()
        self.discarded_bytes = 0
        self.rejected_candidates = 0
        self.header_checksum_errors = 0
        self.payload_checksum_errors = 0

    def feed(self, chunk: ReadableBuffer) -> list[FDILinkFrame]:
        """Consume a chunk and return all complete valid frames it contains."""

        self._buffer.extend(_as_byte_view(chunk, "chunk"))
        frames: list[FDILinkFrame] = []

        while self._buffer:
            start = self._buffer.find(FRAME_START)
            if start < 0:
                self.discarded_bytes += len(self._buffer)
                self._buffer.clear()
                break
            if start:
                self.discarded_bytes += start
                del self._buffer[:start]

            if len(self._buffer) < 5:
                break

            if crc8(self._buffer[:4]) != self._buffer[4]:
                self.header_checksum_errors += 1
                self._reject_candidate()
                continue

            packet_id = self._buffer[1]
            payload_length = self._buffer[2]
            if payload_length < MIN_PAYLOAD_LENGTH:
                self._reject_candidate()
                continue
            if not _known_payload_length_matches(packet_id, payload_length):
                self._reject_candidate()
                continue

            frame_length = payload_length + FRAME_OVERHEAD
            if len(self._buffer) < frame_length:
                break
            if self._buffer[frame_length - 1] != FRAME_END:
                self._reject_candidate()
                continue

            payload = bytes(self._buffer[7 : frame_length - 1])
            expected_crc16 = (self._buffer[5] << 8) | self._buffer[6]
            if crc16(payload) != expected_crc16:
                self.payload_checksum_errors += 1
                self._reject_candidate()
                continue

            frames.append(
                FDILinkFrame(packet_id=packet_id, sequence=self._buffer[3], payload=payload)
            )
            del self._buffer[:frame_length]

        return frames

    def finish(self) -> list[FDILinkFrame]:
        """Return the complete valid frames held back behind an unfinished one at the end of input.

        A start byte with a valid header checksum by chance makes :meth:`feed` wait for the rest
        of a frame that does not exist. Once no more bytes can come, such a candidate is rejected
        if a complete valid frame follows it. Without one, the bytes stay in ``buffered_bytes``
        as an incomplete frame.
        """

        frames: list[FDILinkFrame] = []
        ahead = self._copy()
        while ahead._buffer:
            ahead._reject_candidate()
            found = ahead.feed(b"")
            if found:
                frames.extend(found)
                self._take_state(ahead)
        return frames

    def _copy(self) -> FrameDecoder:
        copy = FrameDecoder()
        copy._take_state(self)
        return copy

    def _take_state(self, other: FrameDecoder) -> None:
        self._buffer = bytearray(other._buffer)
        self.discarded_bytes = other.discarded_bytes
        self.rejected_candidates = other.rejected_candidates
        self.header_checksum_errors = other.header_checksum_errors
        self.payload_checksum_errors = other.payload_checksum_errors

    def _reject_candidate(self) -> None:
        self.rejected_candidates += 1
        self.discarded_bytes += 1
        del self._buffer[0]


class FDILinkCodec:
    """Convenience API for framing and stream decoding."""

    @staticmethod
    def crc8(data: ReadableBuffer) -> int:
        return crc8(data)

    @staticmethod
    def crc16(data: ReadableBuffer) -> int:
        return crc16(data)

    @staticmethod
    def build_frame(packet_id: int, payload: ReadableBuffer, *, sequence: int = 0) -> bytes:
        return build_frame(packet_id, payload, sequence=sequence)

    @staticmethod
    def parse_frame(data: ReadableBuffer) -> FDILinkFrame:
        return parse_frame(data)

    @staticmethod
    def encode(frame: FDILinkFrame) -> bytes:
        return frame.to_bytes()

    @staticmethod
    def decode(data: ReadableBuffer) -> FDILinkFrame:
        return parse_frame(data)

    @staticmethod
    def stream_decoder() -> FrameDecoder:
        return FrameDecoder()


__all__ = [
    "ChecksumError",
    "FDILinkCodec",
    "FDILinkError",
    "FDILinkFrame",
    "FrameDecoder",
    "FrameFormatError",
    "FrameLengthError",
    "FrameMarkerError",
    "HeaderChecksumError",
    "KnownPacketLengthError",
    "PayloadChecksumError",
    "build_frame",
    "crc8",
    "crc16",
    "parse_frame",
]
