from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from fdilink import FDILinkFrame, FrameDecoder, PacketId, decode_ahrs, decode_imu

FIXTURE_DIR = Path(__file__).parent / "fixtures"
FIXTURE = FIXTURE_DIR / "n100_synthetic_stream.bin"
GENERATOR = FIXTURE_DIR / "generate_fixture.py"

# Expected decoder results, derived from the layout in generate_fixture.py: twelve frames with
# sequences 0 to 11. Damaged: 4 (IMU, bad payload CRC, start byte inside the payload),
# 7 (AHRS, cut to 20 bytes), 9 (AHRS, wrong end marker), 11 (AHRS, cut by the end of the
# stream). Rejected candidates: header CRC8 for the start-byte noise, the start byte inside
# frame 4 and the stray start byte before frame 5; payload CRC16 for frame 4; end marker for
# frames 7 and 9. Discarded bytes: 8 leading noise + 7 start-byte noise + 64 frame 4 + 1 stray
# start byte + 20 frame 7 + 4 plain noise + 56 frame 9. Frame 11 stays buffered (30 bytes).
EXPECTED_SEQUENCES = [0, 1, 2, 3, 5, 6, 8, 10]
EXPECTED_IMU_FRAMES = 5
EXPECTED_AHRS_FRAMES = 3
EXPECTED_REJECTED = 6
EXPECTED_HEADER_CRC_ERRORS = 3
EXPECTED_PAYLOAD_CRC_ERRORS = 1
EXPECTED_DISCARDED = 8 + 7 + 64 + 1 + 20 + 4 + 56
EXPECTED_BUFFERED = 30
VALID_FRAME_BYTES = 5 * 64 + 3 * 56


def _decode_in_chunks(data: bytes, chunk_size: int) -> tuple[list[FDILinkFrame], FrameDecoder]:
    decoder = FrameDecoder()
    frames: list[FDILinkFrame] = []
    for offset in range(0, len(data), chunk_size):
        frames.extend(decoder.feed(data[offset : offset + chunk_size]))
    return frames, decoder


@pytest.mark.parametrize("chunk_size", [None, 1, 2, 5, 7, 64, 100])
def test_fixture_decodes_to_exact_counts(chunk_size: int | None) -> None:
    data = FIXTURE.read_bytes()
    frames, decoder = _decode_in_chunks(data, chunk_size or len(data))

    imu = [frame for frame in frames if frame.packet_id == PacketId.IMU]
    ahrs = [frame for frame in frames if frame.packet_id == PacketId.AHRS]
    assert len(imu) == EXPECTED_IMU_FRAMES
    assert len(ahrs) == EXPECTED_AHRS_FRAMES
    assert [frame.sequence for frame in frames] == EXPECTED_SEQUENCES
    assert decoder.rejected_candidates == EXPECTED_REJECTED
    assert decoder.header_checksum_errors == EXPECTED_HEADER_CRC_ERRORS
    assert decoder.payload_checksum_errors == EXPECTED_PAYLOAD_CRC_ERRORS
    assert decoder.discarded_bytes == EXPECTED_DISCARDED
    assert len(decoder.buffered_bytes) == EXPECTED_BUFFERED
    assert len(data) == VALID_FRAME_BYTES + EXPECTED_DISCARDED + EXPECTED_BUFFERED


def test_fixture_samples_have_increasing_timestamps_and_plausible_values() -> None:
    frames = FrameDecoder().feed(FIXTURE.read_bytes())
    imu = [decode_imu(frame) for frame in frames if frame.packet_id == PacketId.IMU]
    ahrs = [decode_ahrs(frame) for frame in frames if frame.packet_id == PacketId.AHRS]

    assert [sample.timestamp_us for sample in imu] == [
        1_000_000,
        1_010_000,
        1_030_000,
        1_040_000,
        1_050_000,
    ]
    assert [sample.timestamp_us for sample in ahrs] == [1_000_000, 1_010_000, 1_020_000]
    for imu_sample in imu:
        accel = imu_sample.accelerometer_m_s2
        assert (accel.x**2 + accel.y**2 + accel.z**2) ** 0.5 == pytest.approx(9.80665, abs=0.01)
    for ahrs_sample in ahrs:
        q = ahrs_sample.quaternion
        assert q.q1**2 + q.q2**2 + q.q3**2 + q.q4**2 == pytest.approx(1.0, abs=1e-6)
        assert ahrs_sample.orientation_rad.heading == pytest.approx(
            0.8 + 0.5 * (ahrs_sample.timestamp_us - 1_000_000) / 1_000_000, abs=1e-6
        )


def test_generator_reproduces_committed_fixture(tmp_path: Path) -> None:
    output = tmp_path / "stream.bin"

    subprocess.run(
        [sys.executable, str(GENERATOR), "--output", str(output)],
        check=True,
        capture_output=True,
    )

    assert output.read_bytes() == FIXTURE.read_bytes()


def test_layout_check_rejects_a_segment_whose_start_byte_would_be_accepted() -> None:
    # The layout check must fail if a damaged segment's start byte passes every check.
    sys.path.insert(0, str(FIXTURE_DIR))
    try:
        import generate_fixture
    finally:
        sys.path.remove(str(FIXTURE_DIR))
    segments = generate_fixture.build_segments()
    generate_fixture.check_layout(segments)
    valid_frame = next(segment for segment in segments if segment.kind == "imu")
    broken = [
        generate_fixture.Segment("bad_end_marker", valid_frame.data, ("end_marker",))
        if segment.kind == "bad_end_marker"
        else segment
        for segment in segments
    ]

    with pytest.raises(AssertionError):
        generate_fixture.check_layout(broken)
