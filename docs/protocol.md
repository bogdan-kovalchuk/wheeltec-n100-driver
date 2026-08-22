# Implemented FDI-Link Protocol

The driver validates FDI-Link frames and decodes the IMU (`0x40`) and AHRS (`0x41`) telemetry
payloads. It accepts other valid packet IDs as untyped frames but does not decode their payloads.

## Frame

| Offset | Size | Field | Encoding |
| ---: | ---: | --- | --- |
| 0 | 1 | Start | `0xFC` |
| 1 | 1 | Packet ID | Unsigned byte |
| 2 | 1 | Payload length | Unsigned byte |
| 3 | 1 | Sequence | Unsigned byte |
| 4 | 1 | Header CRC8 | Covers bytes 0 through 3 |
| 5 | 2 | Payload CRC16 | Big-endian checksum bytes |
| 7 | N | Payload | 1 to 255 bytes; packet fields are little-endian |
| 7 + N | 1 | End | `0xFD` |

CRC8 is reflected polynomial `0x8C` with an initial value of `0`. CRC16 uses polynomial `0x1021`,
initial value `0`, no reflection, and no final XOR. The two CRC16 bytes are big-endian even though
the numeric payload fields are little-endian.

The stream decoder validates markers, declared length, both checksums, and the exact payload length
for known packets. It discards malformed candidates and resumes at the next start byte.

## IMU packet `0x40`

Payload size: 56 bytes, encoded as 12 little-endian IEEE 754 float32 values and one signed int64.

| Offset | Type | Field | Unit |
| ---: | --- | --- | --- |
| 0 | 3 x float32 | Gyroscope X, Y, Z | rad/s |
| 12 | 3 x float32 | Accelerometer X, Y, Z | m/s^2 |
| 24 | 3 x float32 | Magnetometer X, Y, Z | mG |
| 36 | float32 | IMU temperature | degrees C |
| 40 | float32 | Pressure | Pa |
| 44 | float32 | Pressure temperature | degrees C |
| 48 | int64 | Device timestamp | microseconds |

## AHRS packet `0x41`

Payload size: 48 bytes, encoded as 10 little-endian IEEE 754 float32 values and one signed int64.

| Offset | Type | Field | Unit |
| ---: | --- | --- | --- |
| 0 | 3 x float32 | Angular rate X, Y, Z | rad/s |
| 12 | 3 x float32 | Roll, pitch, heading | rad |
| 24 | 4 x float32 | Quaternion q1, q2, q3, q4 | Unitless |
| 40 | int64 | Device timestamp | microseconds |

The frame sequence byte is exposed separately on both typed sample models. The reader also records
a host monotonic timestamp when it decodes each frame.

## Official references

- [FDISYSTEMS FDI-Link protocol overview](https://doc.fdisystems.cn/developers/02-fdilink/)
- [FDISYSTEMS data types](https://doc.fdisystems.cn/developers/02-fdilink/02-data-types.html)
- [FDISYSTEMS data packets](https://doc.fdisystems.cn/developers/02-fdilink/03-data-packets/)
- [FDISYSTEMS SDK overview](https://doc.fdisystems.cn/developers/03-fdilinksdk/)

The vendor pages remain authoritative for product-specific behavior and packet definitions outside
this driver's scope.
