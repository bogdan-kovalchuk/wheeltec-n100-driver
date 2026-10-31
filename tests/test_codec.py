from __future__ import annotations

import array
import struct

import pytest

from fdilink import (
    MAX_FRAME_LENGTH,
    MAX_PAYLOAD_LENGTH,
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


def test_codec_facade_methods_match_module_functions() -> None:
    frame = FDILinkFrame(packet_id=0x77, sequence=5, payload=b"facade")
    raw = build_frame(0x77, b"facade", sequence=5)

    assert FDILinkCodec.crc8(b"123456789") == crc8(b"123456789")
    assert FDILinkCodec.crc16(b"123456789") == crc16(b"123456789") == 0x31C3
    assert FDILinkCodec.build_frame(0x77, b"facade", sequence=5) == raw
    assert FDILinkCodec.parse_frame(raw) == frame
    assert FDILinkCodec.encode(frame) == raw
    assert FDILinkCodec.decode(raw) == frame
    decoder = FDILinkCodec.stream_decoder()
    assert isinstance(decoder, FrameDecoder)
    assert decoder is not FDILinkCodec.stream_decoder()
    assert decoder.feed(raw) == [frame]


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
    # One rejection at the 0xFC; the other 7 bytes of the false frame hold no start byte.
    assert decoder.rejected_candidates == 1
    assert decoder.discarded_bytes == len(zero_length_frame)


@pytest.mark.parametrize(
    ("packet_id", "declared_length"),
    [(PacketId.IMU, 0x0A), (PacketId.IMU, 0x30), (PacketId.AHRS, 0x38), (PacketId.AHRS, 0xFF)],
)
def test_stream_decoder_rejects_known_packet_with_wrong_length(
    packet_id: int, declared_length: int
) -> None:
    # A header with a valid CRC8 but a length that the packet ID does not allow is rejected at
    # once, without waiting for the declared number of bytes.
    header = bytes((0xFC, packet_id, declared_length, 0x00))
    false_header = header + bytes((crc8(header),))
    expected = FDILinkFrame(
        packet_id=PacketId.AHRS, sequence=3, payload=struct.pack("<10fq", *range(10), 7)
    )
    assert 0xFC not in false_header[1:]

    decoder = FrameDecoder()

    assert decoder.feed(false_header + expected.to_bytes()) == [expected]
    assert decoder.rejected_candidates == 1
    assert decoder.discarded_bytes == len(false_header)
    assert decoder.buffered_bytes == b""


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

    assert b"\xfc" not in bytes(corrupt[1:])
    assert decoder.feed(stream) == [first, second]
    assert decoder.rejected_candidates == 1
    assert decoder.discarded_bytes == len(b"noise") + len(corrupt)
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
    assert 0xFC not in raw[1:]
    decoder = FrameDecoder()
    assert decoder.feed(raw) == []
    assert decoder.rejected_candidates == 1
    assert decoder.discarded_bytes == len(raw)
    assert decoder.buffered_bytes == b""


def test_table_crcs_match_bitwise_reference_for_all_byte_values() -> None:
    for byte in range(256):
        ref8 = byte
        for _ in range(8):
            ref8 = (ref8 >> 1) ^ 0x8C if ref8 & 1 else ref8 >> 1
        assert crc8(bytes((byte,))) == ref8

        ref16 = byte << 8
        for _ in range(8):
            ref16 = ((ref16 << 1) ^ 0x1021) & 0xFFFF if ref16 & 0x8000 else (ref16 << 1) & 0xFFFF
        assert crc16(bytes((byte,))) == ref16

    sample = bytes(range(256))
    assert crc8(memoryview(sample)) == crc8(bytearray(sample))
    assert crc16(memoryview(sample)) == crc16(bytearray(sample))

    strided = memoryview(b"a1b2c3d4")[::2]
    assert crc8(strided) == crc8(b"abcd")
    assert crc16(strided) == crc16(b"abcd")
    assert build_frame(0x77, strided, sequence=2) == build_frame(0x77, b"abcd", sequence=2)
    interleaved = bytearray()
    for byte in build_frame(0x77, b"abcd", sequence=2):
        interleaved.extend((byte, 0x00))
    strided_frame = memoryview(interleaved)[::2]
    assert parse_frame(strided_frame) == FDILinkFrame(packet_id=0x77, sequence=2, payload=b"abcd")
    assert FrameDecoder().feed(strided_frame) == [
        FDILinkFrame(packet_id=0x77, sequence=2, payload=b"abcd")
    ]


@pytest.mark.parametrize(
    "bad_input",
    [10, "abc", [1, 2, 3], None, memoryview(array.array("H", [0x0102, 0x0304]))],
)
def test_codec_functions_reject_non_buffer_inputs(bad_input: object) -> None:
    with pytest.raises(TypeError):
        crc8(bad_input)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        crc16(bad_input)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        build_frame(0x77, bad_input)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        parse_frame(bad_input)  # type: ignore[arg-type]
    with pytest.raises(TypeError):
        FrameDecoder().feed(bad_input)  # type: ignore[arg-type]


def test_stream_decoder_reset_clears_buffer_and_counters() -> None:
    decoder = FrameDecoder()
    decoder.feed(b"noise\xfc\x77\x05\x00")
    assert decoder.discarded_bytes == 5
    assert decoder.buffered_bytes == b"\xfc\x77\x05\x00"

    decoder.reset()

    assert decoder.buffered_bytes == b""
    assert decoder.discarded_bytes == 0
    assert decoder.rejected_candidates == 0


@pytest.mark.parametrize(
    ("packet_id", "sequence"), [(-1, 0), (256, 0), (True, 0), (0x77, 256), (0x77, 1.0)]
)
def test_frame_rejects_out_of_range_header_bytes(packet_id: object, sequence: object) -> None:
    with pytest.raises(ValueError, match="0 to 255"):
        FDILinkFrame(packet_id=packet_id, sequence=sequence, payload=b"x")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="0 to 255"):
        build_frame(packet_id, b"x", sequence=sequence)  # type: ignore[arg-type]


def test_frame_requires_bytes_payload() -> None:
    with pytest.raises(TypeError, match="payload must be bytes"):
        FDILinkFrame(packet_id=0x77, sequence=0, payload=bytearray(b"x"))  # type: ignore[arg-type]


def test_false_header_holds_at_most_262_bytes_and_loses_no_frame() -> None:
    # Worst case documented in docs/protocol.md: an unknown packet ID with a valid CRC8 and a
    # declared 255-byte payload keeps the bytes after it until its 263-byte frame is complete.
    header = bytes((0xFC, 0x77, MAX_PAYLOAD_LENGTH, 0x00))
    false_header = header + bytes((crc8(header),))
    expected = FDILinkFrame(
        packet_id=PacketId.AHRS, sequence=3, payload=struct.pack("<10fq", *range(10), 7)
    )
    decoder = FrameDecoder()

    assert decoder.feed(false_header + expected.to_bytes()) == []
    filler = bytes(MAX_FRAME_LENGTH - 1 - len(decoder.buffered_bytes))
    assert decoder.feed(filler) == []
    assert len(decoder.buffered_bytes) == MAX_FRAME_LENGTH - 1 == 262

    assert decoder.feed(b"\x00") == [expected]
    assert decoder.rejected_candidates == 1


def test_finish_returns_the_frames_behind_a_false_header_at_the_end_of_input() -> None:
    header = bytes((0xFC, 0x77, MAX_PAYLOAD_LENGTH, 0x00))
    false_header = header + bytes((crc8(header),))
    frames = [FDILinkFrame(packet_id=0x7A, sequence=n, payload=b"payload") for n in range(3)]
    cut = frames[0].to_bytes()[:-1]
    decoder = FrameDecoder()

    # Two false headers, frames behind each, and a frame that the end of the input cuts.
    data = false_header + frames[0].to_bytes() + frames[1].to_bytes()
    data += false_header + frames[2].to_bytes() + cut
    assert decoder.feed(data) == []

    assert decoder.finish() == frames
    assert decoder.buffered_bytes == cut
    assert decoder.rejected_candidates == 2
    assert decoder.discarded_bytes == 2 * len(false_header)
    assert decoder.finish() == []
    assert decoder.buffered_bytes == cut


def test_finish_counts_the_checksum_errors_it_passes() -> None:
    header = bytes((0xFC, 0x77, MAX_PAYLOAD_LENGTH, 0x00))
    good = FDILinkFrame(packet_id=0x7A, sequence=1, payload=b"payload")
    damaged = bytearray(good.to_bytes())
    damaged[7] ^= 0x01
    decoder = FrameDecoder()
    assert decoder.feed(header + bytes((crc8(header),)) + damaged + good.to_bytes()) == []

    assert decoder.finish() == [good]

    # The false header, the damaged frame, and the start byte 0xFC with a wrong header checksum.
    assert decoder.payload_checksum_errors == 1
    assert decoder.rejected_candidates == 2
    decoder.reset()
    stray = b"\xfc\x00\x00\x00\x01"
    assert crc8(stray[:4]) != stray[4]
    assert decoder.feed(header + bytes((crc8(header),)) + stray + good.to_bytes()) == []
    assert decoder.finish() == [good]
    assert (decoder.header_checksum_errors, decoder.rejected_candidates) == (1, 2)


def test_finish_leaves_a_cut_frame_and_its_counters_alone() -> None:
    # The payload holds start bytes, which are candidates of their own only if nothing follows.
    cut = build_frame(0x77, bytes((0xFC,)) * 20)[:-1]
    decoder = FrameDecoder()
    assert decoder.feed(cut) == []

    assert decoder.finish() == []

    assert decoder.buffered_bytes == cut
    assert (decoder.rejected_candidates, decoder.discarded_bytes) == (0, 0)
    assert (decoder.header_checksum_errors, decoder.payload_checksum_errors) == (0, 0)


def test_stray_start_byte_before_a_frame_costs_one_byte() -> None:
    # A lone 0xFC directly before a real frame: the decoder must drop only that byte and then
    # find the frame (a decoder that skips more bytes loses the frame).
    expected = FDILinkFrame(
        packet_id=PacketId.IMU, sequence=5, payload=struct.pack("<12fq", *range(12), 9)
    )
    raw = expected.to_bytes()
    assert crc8(b"\xfc" + raw[:3]) != raw[3]
    decoder = FrameDecoder()

    assert decoder.feed(b"\xfc" + raw) == [expected]
    assert decoder.rejected_candidates == 1
    assert decoder.header_checksum_errors == 1
    assert decoder.payload_checksum_errors == 0
    assert decoder.discarded_bytes == 1
    assert decoder.buffered_bytes == b""


def test_stream_decoder_counts_checksum_failures_by_kind() -> None:
    good = FDILinkFrame(packet_id=0x77, sequence=1, payload=b"good")
    bad_header = bytearray(build_frame(0x77, b"head", sequence=2))
    bad_header[4] ^= 0x01
    bad_payload = bytearray(build_frame(0x77, b"body", sequence=3))
    bad_payload[8] ^= 0x01
    bad_end = bytearray(build_frame(0x77, b"tail", sequence=4))
    bad_end[-1] = 0x00
    for damaged in (bad_header, bad_payload, bad_end):
        assert 0xFC not in damaged[1:]
    decoder = FrameDecoder()

    frames = decoder.feed(bytes(bad_header + bad_payload + bad_end) + good.to_bytes())

    assert frames == [good]
    assert decoder.rejected_candidates == 3
    assert decoder.header_checksum_errors == 1
    assert decoder.payload_checksum_errors == 1
    decoder.reset()
    assert decoder.header_checksum_errors == 0
    assert decoder.payload_checksum_errors == 0
