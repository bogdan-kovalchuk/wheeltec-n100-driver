"""Typed decoders for the WHEELTEC N100 IMU and AHRS payloads."""

from __future__ import annotations

from dataclasses import dataclass
from struct import Struct

from .codec import FDILinkError, FDILinkFrame
from .protocol import PacketId

_IMU_STRUCT = Struct("<12fq")
_AHRS_STRUCT = Struct("<10fq")


class PacketTypeError(FDILinkError):
    """A typed decoder received a different packet ID."""


@dataclass(frozen=True, slots=True)
class Vector3:
    x: float
    y: float
    z: float


@dataclass(frozen=True, slots=True)
class EulerAngles:
    roll: float
    pitch: float
    heading: float


@dataclass(frozen=True, slots=True)
class Quaternion:
    q1: float
    q2: float
    q3: float
    q4: float


@dataclass(frozen=True, slots=True)
class ImuSample:
    """Decoded IMU packet ``0x40``.

    ``pressure_temperature_c`` holds payload bytes 44 to 47 read as float32. The vendor's
    MSG_IMU table defines no field at that offset, so its meaning and unit are unverified; see
    ``docs/protocol.md``.
    """

    gyroscope_rad_s: Vector3
    accelerometer_m_s2: Vector3
    magnetometer_mg: Vector3
    imu_temperature_c: float
    pressure_pa: float
    pressure_temperature_c: float
    timestamp_us: int
    sequence: int
    host_monotonic_s: float | None = None


@dataclass(frozen=True, slots=True)
class AhrsSample:
    angular_rate_rad_s: Vector3
    orientation_rad: EulerAngles
    quaternion: Quaternion
    timestamp_us: int
    sequence: int
    host_monotonic_s: float | None = None


def decode_imu(frame: FDILinkFrame, *, host_monotonic_s: float | None = None) -> ImuSample:
    """Decode a 56-byte IMU payload."""

    _require_packet(frame, PacketId.IMU)
    values = _IMU_STRUCT.unpack(frame.payload)
    return ImuSample(
        gyroscope_rad_s=Vector3(*values[0:3]),
        accelerometer_m_s2=Vector3(*values[3:6]),
        magnetometer_mg=Vector3(*values[6:9]),
        imu_temperature_c=values[9],
        pressure_pa=values[10],
        pressure_temperature_c=values[11],
        timestamp_us=values[12],
        sequence=frame.sequence,
        host_monotonic_s=host_monotonic_s,
    )


def decode_ahrs(frame: FDILinkFrame, *, host_monotonic_s: float | None = None) -> AhrsSample:
    """Decode a 48-byte AHRS payload."""

    _require_packet(frame, PacketId.AHRS)
    values = _AHRS_STRUCT.unpack(frame.payload)
    return AhrsSample(
        angular_rate_rad_s=Vector3(*values[0:3]),
        orientation_rad=EulerAngles(*values[3:6]),
        quaternion=Quaternion(*values[6:10]),
        timestamp_us=values[10],
        sequence=frame.sequence,
        host_monotonic_s=host_monotonic_s,
    )


def _require_packet(frame: FDILinkFrame, packet_id: PacketId) -> None:
    # The payload length needs no check here: FDILinkFrame rejects a known packet ID with any
    # other length (KnownPacketLengthError), and the struct sizes below equal those lengths.
    if not isinstance(frame, FDILinkFrame):
        raise TypeError("frame must be FDILinkFrame")
    if frame.packet_id != packet_id:
        raise PacketTypeError(
            f"decoder for packet 0x{packet_id:02X} received packet 0x{frame.packet_id:02X}"
        )


__all__ = [
    "AhrsSample",
    "EulerAngles",
    "ImuSample",
    "PacketTypeError",
    "Quaternion",
    "Vector3",
    "decode_ahrs",
    "decode_imu",
]
