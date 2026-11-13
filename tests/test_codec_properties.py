"""Property-based tests of the codec with Hypothesis."""

from __future__ import annotations

from hypothesis import assume, given, settings
from hypothesis import strategies as st

from fdilink import (
    FRAME_START,
    KNOWN_PAYLOAD_LENGTHS,
    MAX_PAYLOAD_LENGTH,
    FDILinkFrame,
    FrameDecoder,
    PacketId,
    build_frame,
    crc8,
    parse_frame,
)


@st.composite
def frames(draw: st.DrawFn) -> FDILinkFrame:
    packet_id = draw(st.integers(0, 0xFF))
    known = KNOWN_PAYLOAD_LENGTHS.get(packet_id)
    if known is None:
        payload = draw(st.binary(min_size=1, max_size=MAX_PAYLOAD_LENGTH))
    else:
        payload = draw(st.binary(min_size=known, max_size=known))
    return FDILinkFrame(packet_id=packet_id, sequence=draw(st.integers(0, 0xFF)), payload=payload)


def split(data: bytes, cuts: list[int]) -> list[bytes]:
    points = sorted({cut % (len(data) + 1) for cut in cuts})
    bounds = [0, *points, len(data)]
    return [data[start:stop] for start, stop in zip(bounds[:-1], bounds[1:], strict=True)]


@given(frames())
def test_build_then_parse_returns_the_same_frame(frame: FDILinkFrame) -> None:
    raw = build_frame(frame.packet_id, frame.payload, sequence=frame.sequence)

    assert parse_frame(raw) == frame
    assert frame.to_bytes() == raw


# Noise without the start byte can never start a candidate, so every frame must come out.
NOISE_WITHOUT_START = st.binary(max_size=40).map(lambda data: data.replace(b"\xfc", b"\x00"))


@settings(max_examples=200)
@given(
    st.lists(st.tuples(NOISE_WITHOUT_START, frames()), max_size=8),
    NOISE_WITHOUT_START,
    st.lists(st.integers(min_value=0), max_size=12),
)
def test_decoder_finds_every_frame_between_noise_for_any_chunking(
    items: list[tuple[bytes, FDILinkFrame]], tail: bytes, cuts: list[int]
) -> None:
    stream = b"".join(noise + frame.to_bytes() for noise, frame in items) + tail
    decoder = FrameDecoder()

    decoded = [frame for chunk in split(stream, cuts) for frame in decoder.feed(chunk)]

    assert decoded == [frame for _, frame in items]
    assert decoder.rejected_candidates == 0
    assert decoder.discarded_bytes == sum(len(noise) for noise, _ in items) + len(tail)
    assert decoder.buffered_bytes == b""


@settings(max_examples=300)
@given(st.binary(max_size=600), st.lists(st.integers(min_value=0), max_size=12))
def test_decoder_on_arbitrary_bytes_accounts_for_every_byte_for_any_chunking(
    data: bytes, cuts: list[int]
) -> None:
    whole = FrameDecoder()
    expected = whole.feed(data)
    chunked = FrameDecoder()

    decoded = [frame for chunk in split(data, cuts) for frame in chunked.feed(chunk)]

    # Chunk boundaries change nothing, and every byte is in a frame, discarded or buffered.
    assert decoded == expected
    assert (chunked.rejected_candidates, chunked.discarded_bytes) == (
        whole.rejected_candidates,
        whole.discarded_bytes,
    )
    assert chunked.buffered_bytes == whole.buffered_bytes
    in_frames = sum(len(frame.to_bytes()) for frame in decoded)
    assert in_frames + chunked.discarded_bytes + len(chunked.buffered_bytes) == len(data)
    assert chunked.header_checksum_errors + chunked.payload_checksum_errors <= (
        chunked.rejected_candidates
    )
    assert chunked.buffered_bytes[:1] in (b"", bytes((FRAME_START,)))


@st.composite
def false_starts(draw: st.DrawFn) -> bytes:
    """Five bytes that begin with 0xFC and are known not to begin a frame.

    Either the header CRC8 is wrong, or it is right for an IMU packet with a wrong payload
    length. No other byte is 0xFC, so nothing else in the noise can start a candidate.
    """

    other = st.integers(0, 0xFF).filter(lambda value: value != FRAME_START)
    if draw(st.booleans()):
        header = bytes((FRAME_START, draw(other), draw(other), draw(other)))
        checksum = draw(other.filter(lambda value: value != crc8(header)))
    else:
        length = draw(other.filter(lambda value: value != KNOWN_PAYLOAD_LENGTHS[PacketId.IMU]))
        header = bytes((FRAME_START, PacketId.IMU, length, draw(other)))
        checksum = crc8(header)
        assume(checksum != FRAME_START)
    return header + bytes((checksum,))


@settings(max_examples=200)
@given(
    st.lists(st.tuples(st.lists(false_starts(), max_size=4), frames()), min_size=1, max_size=5),
    st.lists(st.integers(min_value=0), max_size=12),
)
def test_decoder_keeps_frames_when_noise_holds_start_bytes(
    items: list[tuple[list[bytes], FDILinkFrame]], cuts: list[int]
) -> None:
    stream = b"".join(b"".join(noise) + frame.to_bytes() for noise, frame in items)
    decoder = FrameDecoder()

    decoded = [frame for chunk in split(stream, cuts) for frame in decoder.feed(chunk)]

    assert decoded == [frame for _, frame in items]
    false_count = sum(len(noise) for noise, _ in items)
    assert decoder.rejected_candidates == false_count
    assert decoder.discarded_bytes == 5 * false_count
    assert decoder.buffered_bytes == b""
