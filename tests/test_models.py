from __future__ import annotations

import struct

import pytest

from fdilink import (
    AhrsSample,
    EulerAngles,
    FDILinkFrame,
    ImuSample,
    PacketId,
    PacketTypeError,
    Quaternion,
    Vector3,
    decode_ahrs,
    decode_imu,
)


def test_decode_exact_imu_fields_and_signed_timestamp() -> None:
    floats = tuple(float(index) + 0.25 for index in range(12))
    timestamp = -1_234_567_890_123
    payload = struct.pack("<12fq", *floats, timestamp)
    frame = FDILinkFrame(PacketId.IMU, sequence=0xA1, payload=payload)

    sample = decode_imu(frame, host_monotonic_s=42.5)

    assert sample == ImuSample(
        gyroscope_rad_s=Vector3(*floats[0:3]),
        accelerometer_m_s2=Vector3(*floats[3:6]),
        magnetometer_mg=Vector3(*floats[6:9]),
        imu_temperature_c=floats[9],
        pressure_pa=floats[10],
        pressure_temperature_c=floats[11],
        timestamp_us=timestamp,
        sequence=0xA1,
        host_monotonic_s=42.5,
    )


def test_decode_exact_ahrs_fields_and_signed_timestamp() -> None:
    floats = tuple(float(index) - 0.5 for index in range(10))
    timestamp = -9_876_543_210
    payload = struct.pack("<10fq", *floats, timestamp)
    frame = FDILinkFrame(PacketId.AHRS, sequence=0xA2, payload=payload)

    sample = decode_ahrs(frame)

    assert sample == AhrsSample(
        angular_rate_rad_s=Vector3(*floats[0:3]),
        orientation_rad=EulerAngles(*floats[3:6]),
        quaternion=Quaternion(*floats[6:10]),
        timestamp_us=timestamp,
        sequence=0xA2,
        host_monotonic_s=None,
    )


def test_typed_decoder_rejects_wrong_packet_id() -> None:
    ahrs = FDILinkFrame(PacketId.AHRS, sequence=1, payload=bytes(48))
    imu = FDILinkFrame(PacketId.IMU, sequence=2, payload=bytes(56))

    with pytest.raises(PacketTypeError):
        decode_imu(ahrs)
    with pytest.raises(PacketTypeError):
        decode_ahrs(imu)


def test_typed_decoder_rejects_non_frame_input() -> None:
    with pytest.raises(TypeError, match="FDILinkFrame"):
        decode_imu(bytes(56))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="FDILinkFrame"):
        decode_ahrs(bytes(48))  # type: ignore[arg-type]
