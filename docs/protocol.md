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
for known packets. It discards malformed candidates and resumes at the next start byte. A header
with a valid CRC8, an unknown packet ID and a declared length of 255 is checked again only when its
263-byte frame is complete, so a chance match in noise can hold back up to 262 following bytes; in a
continuous stream this delays frames, it does not lose them. At the end of a file or a connection no
more bytes can come, so `FrameDecoder.finish()` drops an unfinished candidate that has complete
valid frames behind it and returns these frames. `decode` reports the bytes that are left as
incomplete. The reader counts them as discarded, and also the bytes still held when it is stopped.

The decoder counts every start byte that does not begin a valid frame as a rejected candidate. Of
these it counts header CRC8 failures and payload CRC16 failures separately: a payload CRC16 failure
has a valid header, length and end marker, so it is as a rule a damaged frame (noise can match all
three by chance), while a header CRC8 failure also follows from a start-byte value in noise or
inside a payload. A damaged frame whose payload holds `0xFC` costs two rejected candidates.

The vendor's data-type page says the sequence byte increases by one for every frame sent and is
used to detect lost packets; it does not say whether the count is per packet type or how it
wraps (read 2026-12-20). The analysis treats it as one counter over all frames, modulo 256
([`analysis.md`](analysis.md)); this is a bench question.

## IMU packet `0x40`

Payload size: 56 bytes, encoded as 12 little-endian IEEE 754 float32 values and one signed int64.

| Offset | Type | Field | Unit |
| ---: | --- | --- | --- |
| 0 | 3 x float32 | Gyroscope X, Y, Z | rad/s |
| 12 | 3 x float32 | Accelerometer X, Y, Z | m/s^2 |
| 24 | 3 x float32 | Magnetometer X, Y, Z | mG |
| 36 | float32 | IMU temperature | degrees C |
| 40 | float32 | Pressure | Pa |
| 44 | float32 | Not defined in the vendor table (see below) | unverified |
| 48 | int64 | Device timestamp | microseconds |

The vendor's MSG_IMU page
(https://doc.fdisystems.cn/developers/02-fdilink/03-data-packets/MSG_IMU.html, read 2026-12-20)
gives a length of 56 bytes and lists Pressure at offset 40 and Timestamp at offset 48, but has no
row for bytes 44 to 47. The driver decodes these bytes as a float32 and exposes them as
`ImuSample.pressure_temperature_c`, a name kept because code may already use it; neither the name
nor the unit is confirmed by the vendor page. Treat the value as unverified until a capture from a
real sensor has been compared with the vendor tools (open question for the bench session).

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
