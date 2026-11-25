"""Write the synthetic N100 byte stream used by the fixture tests.

The output is synthetic. It was built with the codec of this package, not captured from a
sensor. Run it from the repository root with the package installed:

    python tests/fixtures/generate_fixture.py

The stream holds six time steps of one IMU and one AHRS frame each, a 10 ms step apart, during a
slow turn about the vertical axis. It contains, in this order of time steps:

- step 1: noise with a start byte that fails the header CRC8;
- step 2: an IMU frame whose damaged payload byte now holds the start byte (rejected first by
  the payload CRC16, then its inner start byte by the header CRC8), and a stray start byte
  directly before the next valid frame (header CRC8);
- step 3: an AHRS frame cut to 20 bytes (rejected by the end-marker check, because the byte at
  its declared end belongs to the next frame) and plain noise;
- step 4: an AHRS frame whose end marker is wrong (end-marker check; its checksums are valid);
- step 5: the stream ends inside an AHRS frame, as a capture usually does.

``check_layout`` repeats the decoder's checks at every start byte outside the valid frames and
asserts the reason each candidate is rejected, so the counts in ``tests/test_fixture.py`` are
exact.
"""

from __future__ import annotations

import argparse
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from fdilink import (
    FRAME_END,
    FRAME_OVERHEAD,
    FRAME_START,
    KNOWN_PAYLOAD_LENGTHS,
    PacketId,
    build_frame,
    crc8,
    crc16,
)

FIXTURE_PATH = Path(__file__).with_name("n100_synthetic_stream.bin")

# Synthetic values only. The 10 ms step is a round number for the fixture, not a device rate.
START_TIMESTAMP_US = 1_000_000
STEP_US = 10_000
STEPS = 6
YAW_RATE_RAD_S = 0.5
START_HEADING_RAD = 0.8
ROLL_RAD = 0.01
PITCH_RAD = -0.02
STANDARD_GRAVITY_M_S2 = 9.80665
HORIZONTAL_FIELD_MG = 250.0
VERTICAL_FIELD_MG = 400.0

# The frames that are damaged on purpose, as (time step, packet ID).
BAD_PAYLOAD_CRC = (2, PacketId.IMU)
# Payload offset of the damaged byte (first byte of accelerometer X); it is set to the start
# byte, so the decoder meets a second candidate inside the rejected frame.
BAD_PAYLOAD_OFFSET = 12
STRAY_START_BEFORE = (2, PacketId.AHRS)
TRUNCATED = (3, PacketId.AHRS)
TRUNCATED_LENGTH = 20
BAD_END_MARKER = (4, PacketId.AHRS)
CUT_AT_END = (5, PacketId.AHRS)
CUT_LENGTH = 30

# Tail of an earlier frame (the capture starts mid-frame), noise with a start byte whose header
# CRC8 does not match, and plain noise.
LEADING_NOISE = bytes.fromhex("3f0000803f00a4fd")
START_BYTE_NOISE = bytes.fromhex("00fc133700551e")
PLAIN_NOISE = bytes.fromhex("0000ff7f")


@dataclass(frozen=True, slots=True)
class Segment:
    """A run of bytes in the stream and the expected decoder outcome of each start byte in it.

    ``rejections`` lists, in order, the check that rejects each start byte of the segment
    (``header_crc``, ``end_marker`` or ``payload_crc``), or ``incomplete`` for a frame cut by
    the end of the stream. Valid frames have no entries: the decoder takes them whole.
    """

    kind: str
    data: bytes
    rejections: tuple[str, ...] = ()


def _sin(angle: float) -> float:
    # A fixed polynomial instead of math.sin: libm results may differ in the last bit between
    # platforms, and the committed file must be byte-identical everywhere. |angle| < 1 here.
    square = angle * angle
    term = angle
    total = angle
    for n in range(1, 8):
        term *= -square / ((2 * n) * (2 * n + 1))
        total += term
    return total


def _cos(angle: float) -> float:
    square = angle * angle
    term = 1.0
    total = 1.0
    for n in range(1, 8):
        term *= -square / ((2 * n - 1) * (2 * n))
        total += term
    return total


def _jitter(step: int, axis: int) -> float:
    # Small deterministic variation so that consecutive samples differ.
    return float((step * 7 + axis * 3) % 5 - 2) * 0.0005


def _imu_payload(step: int, timestamp_us: int) -> bytes:
    heading = START_HEADING_RAD + YAW_RATE_RAD_S * step * STEP_US / 1_000_000
    gyro = (_jitter(step, 0), _jitter(step, 1), YAW_RATE_RAD_S + _jitter(step, 2))
    accel = (
        -STANDARD_GRAVITY_M_S2 * _sin(PITCH_RAD) + _jitter(step, 3),
        STANDARD_GRAVITY_M_S2 * _cos(PITCH_RAD) * _sin(ROLL_RAD) + _jitter(step, 4),
        STANDARD_GRAVITY_M_S2 * _cos(PITCH_RAD) * _cos(ROLL_RAD) + _jitter(step, 5),
    )
    mag = (
        HORIZONTAL_FIELD_MG * _cos(heading),
        -HORIZONTAL_FIELD_MG * _sin(heading),
        VERTICAL_FIELD_MG,
    )
    temperatures_and_pressure = (24.5 + 0.01 * step, 100_950.0 - 0.5 * step, 24.1)
    return struct.pack("<12fq", *gyro, *accel, *mag, *temperatures_and_pressure, timestamp_us)


def _ahrs_payload(step: int, timestamp_us: int) -> bytes:
    heading = START_HEADING_RAD + YAW_RATE_RAD_S * step * STEP_US / 1_000_000
    rate = (_jitter(step, 1), _jitter(step, 2), YAW_RATE_RAD_S + _jitter(step, 0))
    # Unit quaternion from the Euler angles with the scalar part in q1; a property of this
    # synthetic data only, not a statement about the device convention.
    cr, sr = _cos(ROLL_RAD / 2), _sin(ROLL_RAD / 2)
    cp, sp = _cos(PITCH_RAD / 2), _sin(PITCH_RAD / 2)
    ch, sh = _cos(heading / 2), _sin(heading / 2)
    quaternion = (
        cr * cp * ch + sr * sp * sh,
        sr * cp * ch - cr * sp * sh,
        cr * sp * ch + sr * cp * sh,
        cr * cp * sh - sr * sp * ch,
    )
    return struct.pack("<10fq", *rate, ROLL_RAD, PITCH_RAD, heading, *quaternion, timestamp_us)


def _damaged(kind: str, frame: bytes) -> Segment:
    if kind == "bad_payload_crc":
        damaged = bytearray(frame)
        assert damaged[7 + BAD_PAYLOAD_OFFSET] != FRAME_START
        damaged[7 + BAD_PAYLOAD_OFFSET] = FRAME_START
        return Segment(kind, bytes(damaged), ("payload_crc", "header_crc"))
    if kind == "truncated":
        return Segment(kind, frame[:TRUNCATED_LENGTH], ("end_marker",))
    if kind == "bad_end_marker":
        return Segment(kind, frame[:-1] + b"\x00", ("end_marker",))
    return Segment(kind, frame[:CUT_LENGTH], ("incomplete",))


def build_segments() -> list[Segment]:
    """Return the stream as labelled segments, in order."""

    damage = {
        BAD_PAYLOAD_CRC: "bad_payload_crc",
        TRUNCATED: "truncated",
        BAD_END_MARKER: "bad_end_marker",
        CUT_AT_END: "cut_at_end",
    }
    segments = [Segment("noise", LEADING_NOISE)]
    sequence = 0
    for step in range(STEPS):
        timestamp_us = START_TIMESTAMP_US + step * STEP_US
        for packet_id in (PacketId.IMU, PacketId.AHRS):
            if packet_id is PacketId.IMU:
                payload = _imu_payload(step, timestamp_us)
            else:
                payload = _ahrs_payload(step, timestamp_us)
            frame = build_frame(packet_id, payload, sequence=sequence)
            sequence += 1
            if (step, packet_id) == STRAY_START_BEFORE:
                segments.append(Segment("stray_start_byte", bytes((FRAME_START,)), ("header_crc",)))
            kind = damage.get((step, packet_id))
            if kind is None:
                segments.append(Segment(packet_id.name.lower(), frame))
            else:
                segments.append(_damaged(kind, frame))
        if step == 1:
            segments.append(Segment("start_byte_noise", START_BYTE_NOISE, ("header_crc",)))
        if step == 3:
            segments.append(Segment("noise", PLAIN_NOISE))
    return segments


def candidate_outcome(stream: bytes, offset: int) -> str:
    """Return what the decoder's checks say about a start byte at ``offset`` of the stream.

    This repeats the order of checks in ``FrameDecoder.feed`` (header CRC8, payload length, end
    marker, payload CRC16) on the whole stream, independently of the decoder code.
    """

    assert stream[offset] == FRAME_START
    if len(stream) - offset < 5:
        return "incomplete"
    if crc8(stream[offset : offset + 4]) != stream[offset + 4]:
        return "header_crc"
    packet_id, payload_length = stream[offset + 1], stream[offset + 2]
    if payload_length == 0 or KNOWN_PAYLOAD_LENGTHS.get(packet_id, payload_length) != (
        payload_length
    ):
        return "length"
    end = offset + payload_length + FRAME_OVERHEAD - 1
    if end >= len(stream):
        return "incomplete"
    if stream[end] != FRAME_END:
        return "end_marker"
    if crc16(stream[offset + 7 : end]) != int.from_bytes(stream[offset + 5 : offset + 7], "big"):
        return "payload_crc"
    return "valid"


def check_layout(segments: Sequence[Segment]) -> None:
    """Assert the properties that make the expected decoder counts exact.

    Each valid frame starts with a start byte that passes every check. In every other segment,
    the start bytes are rejected for exactly the reasons the segment lists, in order, so each
    listed rejection costs one rejected candidate and all bytes of the segment are discarded,
    except a frame cut by the end of the stream, whose bytes stay buffered.
    """

    stream = b"".join(segment.data for segment in segments)
    offset = 0
    for index, segment in enumerate(segments):
        data = segment.data
        if segment.kind in ("imu", "ahrs"):
            assert candidate_outcome(stream, offset) == "valid"
        else:
            starts = [offset + i for i, byte in enumerate(data) if byte == FRAME_START]
            if segment.rejections[-1:] == ("incomplete",):
                assert index == len(segments) - 1 and starts[0] == offset
                starts = starts[:1]
            outcomes = tuple(candidate_outcome(stream, start) for start in starts)
            assert outcomes == segment.rejections, (segment.kind, outcomes)
        offset += len(data)


def build_stream() -> bytes:
    """Return the complete synthetic stream after checking its layout."""

    segments = build_segments()
    check_layout(segments)
    return b"".join(segment.data for segment in segments)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--output", type=Path, default=FIXTURE_PATH, help="file to write")
    args = parser.parse_args(argv)
    args.output.write_bytes(build_stream())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
