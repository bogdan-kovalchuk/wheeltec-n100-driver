from __future__ import annotations

import pytest

from fdilink import (
    FDILinkCodec,
    FDILinkFrame,
    FrameDecoder,
    FrameLengthError,
    FrameMarkerError,
    HeaderChecksumError,
    KnownPacketLengthError,
    PacketId,
    PayloadChecksumError,
    build_frame,
    crc8,
    crc16,
    parse_frame,
)


def test_crc8_known_header_vector() -> None:
    assert crc8(bytes.fromhex("fc010001")) == 0x96


def test_crc16_standard_check_vector() -> None:
    assert crc16(b"123456789") == 0x31C3


def test_frame_round_trip_through_public_facade() -> None:
    logical = FDILinkFrame(packet_id=0x77, sequence=0xFE, payload=b"payload")

    encoded = FDILinkCodec.encode(logical)

    assert FDILinkCodec.decode(encoded) == logical
    assert FDILinkFrame.from_bytes(logical.to_bytes()) == logical


def test_frame_rejects_invalid_start_marker() -> None:
    raw = bytearray(build_frame(0x77, b"abc", sequence=1))
    raw[0] = 0x00

    with pytest.raises(FrameMarkerError):
        parse_frame(raw)


def test_frame_rejects_invalid_end_marker() -> None:
    raw = bytearray(build_frame(0x77, b"abc", sequence=1))
    raw[-1] = 0x00

    with pytest.raises(FrameMarkerError):
        parse_frame(raw)


def test_frame_rejects_declared_length_mismatch() -> None:
    raw = build_frame(0x77, b"abc", sequence=1)[:-1]

    with pytest.raises(FrameLengthError):
        parse_frame(raw)


def test_frame_rejects_invalid_header_crc8() -> None:
    raw = bytearray(build_frame(0x77, b"abc", sequence=1))
    raw[4] ^= 0x01

    with pytest.raises(HeaderChecksumError):
        parse_frame(raw)


def test_frame_rejects_invalid_payload_crc16() -> None:
    raw = bytearray(build_frame(0x77, b"abc", sequence=1))
    raw[7] ^= 0x01

    with pytest.raises(PayloadChecksumError):
        parse_frame(raw)


def test_known_packet_length_is_enforced_when_building() -> None:
    with pytest.raises(KnownPacketLengthError):
        build_frame(PacketId.IMU, b"too short")


def test_zero_length_payload_is_rejected() -> None:
    with pytest.raises(FrameLengthError):
        FDILinkFrame(packet_id=0x77, sequence=0, payload=b"")
    with pytest.raises(FrameLengthError):
        build_frame(0x77, b"")

    header = bytes((0xFC, 0x77, 0, 0))
    zero_length_frame = header + bytes((crc8(header), 0, 0, 0xFD))
    with pytest.raises(FrameLengthError):
        parse_frame(zero_length_frame)


def test_stream_decoder_rejects_zero_length_frame_and_recovers() -> None:
    header = bytes((0xFC, 0x77, 0, 0))
    zero_length_frame = header + bytes((crc8(header), 0, 0, 0xFD))
    expected = FDILinkFrame(packet_id=0x78, sequence=1, payload=b"ok")
    decoder = FrameDecoder()

    assert decoder.feed(zero_length_frame + expected.to_bytes()) == [expected]
    assert decoder.rejected_candidates >= 1


def test_known_packet_length_is_enforced_when_parsing() -> None:
    raw = bytearray(build_frame(0x77, b"short", sequence=3))
    raw[1] = PacketId.AHRS
    raw[4] = crc8(raw[:4])

    with pytest.raises(KnownPacketLengthError):
        parse_frame(raw)


def test_payload_can_contain_frame_markers() -> None:
    payload = bytes((0x01, 0xFC, 0x02, 0xFD, 0x03))
    raw = build_frame(0x77, payload, sequence=4)

    assert parse_frame(raw).payload == payload


def test_stream_decoder_accepts_every_two_chunk_split() -> None:
    expected = FDILinkFrame(packet_id=0x77, sequence=9, payload=b"split me")
    raw = expected.to_bytes()

    for split in range(len(raw) + 1):
        decoder = FrameDecoder()
        frames = decoder.feed(raw[:split])
        frames.extend(decoder.feed(raw[split:]))
        assert frames == [expected], f"failed at split {split}"


def test_stream_decoder_accepts_byte_by_byte_input() -> None:
    expected = FDILinkFrame(packet_id=0x77, sequence=10, payload=b"one byte")
    decoder = FrameDecoder()
    frames: list[FDILinkFrame] = []

    for byte in expected.to_bytes():
        frames.extend(decoder.feed(bytes((byte,))))

    assert frames == [expected]
    assert decoder.buffered_bytes == b""


def test_stream_decoder_handles_noise_corruption_and_back_to_back_frames() -> None:
    first = FDILinkFrame(packet_id=0x77, sequence=11, payload=b"first")
    second = FDILinkFrame(packet_id=0x78, sequence=12, payload=b"second")
    corrupt = bytearray(build_frame(0x79, b"bad", sequence=13))
    corrupt[5] ^= 0x40
    stream = b"noise" + bytes(corrupt) + first.to_bytes() + second.to_bytes()

    decoder = FrameDecoder()

    assert decoder.feed(stream) == [first, second]
    assert decoder.rejected_candidates >= 1
    assert decoder.buffered_bytes == b""


def test_stream_decoder_resynchronises_after_valid_header_with_bad_tail() -> None:
    blocked = bytearray(build_frame(0x77, b"contains\xfc marker", sequence=14))
    blocked[-1] = 0
    expected = FDILinkFrame(packet_id=0x78, sequence=15, payload=b"recovered")

    decoder = FrameDecoder()

    assert decoder.feed(bytes(blocked) + expected.to_bytes()) == [expected]


def test_stream_decoder_validates_unknown_packet_checksums() -> None:
    raw = bytearray(build_frame(0x7A, b"other", sequence=16))
    assert FrameDecoder().feed(raw) == [FDILinkFrame(packet_id=0x7A, sequence=16, payload=b"other")]

    raw[6] ^= 0x01
    decoder = FrameDecoder()
    assert decoder.feed(raw) == []
    assert decoder.rejected_candidates >= 1
