"""Wire-level constants for the FDI-Link protocol."""

from __future__ import annotations

from collections.abc import Mapping
from enum import IntEnum
from types import MappingProxyType
from typing import Final

FRAME_START: Final = 0xFC
FRAME_END: Final = 0xFD
HEADER_LENGTH: Final = 7
FRAME_OVERHEAD: Final = 8
MIN_PAYLOAD_LENGTH: Final = 1
MAX_PAYLOAD_LENGTH: Final = 0xFF
MIN_FRAME_LENGTH: Final = MIN_PAYLOAD_LENGTH + FRAME_OVERHEAD
MAX_FRAME_LENGTH: Final = MAX_PAYLOAD_LENGTH + FRAME_OVERHEAD


class PacketId(IntEnum):
    """Packet identifiers supported by the typed decoder layer."""

    IMU = 0x40
    AHRS = 0x41


IMU_PAYLOAD_LENGTH: Final = 0x38
AHRS_PAYLOAD_LENGTH: Final = 0x30

KNOWN_PAYLOAD_LENGTHS: Final[Mapping[int, int]] = MappingProxyType(
    {
        PacketId.IMU: IMU_PAYLOAD_LENGTH,
        PacketId.AHRS: AHRS_PAYLOAD_LENGTH,
    }
)


__all__ = [
    "AHRS_PAYLOAD_LENGTH",
    "FRAME_END",
    "FRAME_OVERHEAD",
    "FRAME_START",
    "HEADER_LENGTH",
    "IMU_PAYLOAD_LENGTH",
    "KNOWN_PAYLOAD_LENGTHS",
    "MAX_FRAME_LENGTH",
    "MAX_PAYLOAD_LENGTH",
    "MIN_FRAME_LENGTH",
    "MIN_PAYLOAD_LENGTH",
    "PacketId",
]
