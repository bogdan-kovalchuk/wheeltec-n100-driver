# Recording and data-quality analysis

`fdilink record` writes live samples to a capture CSV, `fdilink decode FILE --csv OUTPUT` writes
the same format from a file of raw FDI-Link bytes, and `fdilink analyze` turns a capture into a
report. Recording uses only the standard library; analysis needs the `analysis` extra (NumPy and
matplotlib, see [`adr/0002-analysis-libraries.md`](adr/0002-analysis-libraries.md)).

```bash
python -m pip install ".[analysis]"
```

## Capture file

One UTF-8 CSV file per capture, IMU and AHRS rows interleaved in the order they arrived, with a
`type` column. One file keeps the arrival order and one header for both packet types; one file
per type was rejected because the order between the types (and the shared sequence counter)
would be lost and two files would have to be kept together.

```text
# fdilink-capture 1
# driver_version=0.2.0
# start_time_utc=2026-12-20T16:57:24Z
# source=serial
# port=COM7
# baudrate=921600
# host_time=seconds since start, host monotonic clock at decode
type,host_time_s,device_time_us,sequence,gyro_x_rad_s,...,q4
imu,0.012345,1000000,0,...
ahrs,0.012401,1000000,1,...
# end imu_frames=... ahrs_frames=... other_frames=... rejected_candidates=... header_checksum_errors=... payload_checksum_errors=... discarded_bytes=... incomplete_bytes=... dropped_samples=...
```

`decode --csv` writes `source=file`, the input file name and `decode_time_utc` instead of the
port settings and start time, and leaves `host_time_s` empty.

| Column | Type | Unit | Notes |
| --- | --- | --- | --- |
| `type` | both | | `imu` or `ahrs` |
| `host_time_s` | both | s | host monotonic time at decode minus the start of the recording; empty for `decode --csv` |
| `device_time_us` | both | us | device timestamp from the payload (int64), time since power-on |
| `sequence` | both | | frame sequence byte, 0 to 255 |
| `gyro_x_rad_s` ... `gyro_z_rad_s` | IMU | rad/s | |
| `accel_x_m_s2` ... `accel_z_m_s2` | IMU | m/s^2 | |
| `mag_x_mg` ... `mag_z_mg` | IMU | mG | |
| `imu_temperature_c` | IMU | degrees C | |
| `pressure_pa` | IMU | Pa | |
| `imu_bytes_44_47` | IMU | unverified | bytes 44 to 47 read as float32; not defined by the vendor table |
| `rate_x_rad_s` ... `rate_z_rad_s` | AHRS | rad/s | |
| `roll_rad`, `pitch_rad`, `heading_rad` | AHRS | rad | |
| `q1` ... `q4` | AHRS | | quaternion |

The vendor's MSG_IMU page describes the timestamp as microseconds since power-on (从上电开始启动的微妙数,
https://doc.fdisystems.cn/developers/02-fdilink/03-data-packets/MSG_IMU.html, read 2026-12-20).
Cells of the other packet type are empty. Values are written with nine significant digits, which
identifies every float32 exactly; the loader rounds them to float32 again, so it reads the
transmitted values. A float32 can be NaN or infinite, so such values are loaded as they are; a value
outside the float32 range (also one such as `1e400`), a host time that is not finite, a device time
outside the int64 range, a row that is not CSV, an end line that is malformed or contradicts the
rows or itself (fewer decoded frames than rows, more checksum errors than rejected candidates) or a
byte that is not UTF-8 stops the analysis with the line number. A negative device time can arrive in
an int64 field but is no time since power-on: `record` and `decode --csv` write the row as received,
and the analysis leaves it out and gives the number of such rows and the line of the first. Between
other rows of the same type such a row leaves a gap in the device timestamps and shows as a missing
frame; as the first or last row of its type it does not. The end line is written when the capture
stops, also after Ctrl-C or a lost port; a capture without it was killed or could not be written
completely, and the report says so. A last row or end line without its line feed was cut, for
example by a power loss: it is left out, because its last number may have lost digits, and the
report names its line. The cells before the cut one must still be valid. A row that has its line
feed is never taken for a cut one, so a missing or unreadable cell in it is an error.

`record` writes each sample as it arrives and keeps no list of samples in memory. The rows pass
through the file buffer, so if the process is killed or the power fails, the rows of the last
seconds can be missing, or all rows of a short recording; with `--force` the earlier file is then
already gone. `record` and `decode --csv` refuse to write over an existing file unless `--force` is
given; `decode` never writes over its input. A live capture holds its start time and the port name.
Rows are written in a worker thread, so reception continues while the disk is slow. The reader queue
holds up to 1024 samples; when it is full the oldest is dropped and counted in `dropped_samples`. A
stall therefore shows as dropped samples; a row that is being written is completed first, so a
stalled disk also delays the end of `--duration`. `imu_frames` and `ahrs_frames` count decoded
frames, not rows: samples still queued when `--count`, `--duration` or Ctrl-C ends the recording are
not written. `record` prints their number as "Still queued at stop", and the report gives it too.
The reader counts the bytes that the decoder still holds at stop as discarded, so `incomplete_bytes`
is 0 for `record`.

`record` ends with exit status 1 after three failed attempts in a row to open the port, 0.5 s apart,
as `monitor` does. This also holds for reopening a port that was lost: the third attempt comes about
1.5 s after the loss, so a cable unplugged for longer ends a long recording. After a shorter
interruption the recording continues in the same file: the lost time shows as a gap, and the final
line on the screen gives the number of reconnect attempts, which the file does not hold. If the port
never opened, also when `--duration` or Ctrl-C ends the attempts, no new file is left behind, and
with `--force` an existing file keeps its content: it is replaced when the first row is written, or
when a recording without rows stops. `--duration` then ends with exit status 1 too. A port that
opened, at any attempt, and stayed silent gives a capture without rows. If a row cannot be written,
for example on a full disk, `record` stops with exit status 1 and says that the file is incomplete;
such a file gets no end line, and rows shortly before the error can be missing too. If an existing
file could not be opened again to replace it, `record` says that it was not changed. Port and file
names with a line break are refused.

Loading a capture for analysis keeps 8 bytes per number: 16 numbers (128 bytes) per IMU row and 14
(112 bytes) per AHRS row, with the file line number, and copies them into NumPy arrays at the end of
the load. The peak memory for the 30-minute synthetic capture below (359 888 rows) was 68 to 69 MiB
after the imports, 166 to 168 MiB after loading, and 167 to 168 MiB for the whole `analyze` run.
Measured on 2026-12-22 in at least three runs each on Ubuntu 26.04 under WSL 2 with Python 3.14.4,
NumPy 2.5.5 and matplotlib 3.11.2, as the maximum resident set size that the Linux kernel reports;
other systems give other values. The first two values come from this script, the third from
`RUSAGE_CHILDREN` after `fdilink analyze` ran as a child process:

```python
import resource
from pathlib import Path

import fdilink.analysis.plots
from fdilink.analysis.load import load_capture

print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, "MiB after the imports")
load_capture(Path("synthetic.csv"))
print(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024, "MiB after loading")
```

## What the report contains

`fdilink analyze CAPTURE [--output-dir DIR] [--rate HZ]` writes `report.md`, `report.json` (the same
numbers) and up to three PNG plots: Allan deviation, sample intervals, and heading. It replaces
these files if DIR already holds them and removes a plot that the new capture does not have, but
stops if one of them is the capture itself, also through a link.

### Time base and gaps

The device timestamp is the time base. The nominal period of each packet type is the median of its
positive device-timestamp intervals, or `1 / HZ` with `--rate`. Give `--rate` when the output rate
is known from the device configuration: if more than half of the frames are lost, the median is the
wrong period and the loss is not seen (a test shows this). `--rate` applies to both packet types, so
leave it out when IMU and AHRS are sent at different rates. A given rate must fit the timestamps of
each type, otherwise `analyze` stops with an error, because the period scales every averaging time:
the regular intervals must average one period within 5 % (plus three standard errors), and if most
intervals are gaps, the median interval (the lower of the two middle ones for an even number) must
be within a quarter period of a whole number of periods. In that second case the report warns that
most intervals are gaps, since a lower output rate looks the same as lost frames. Rates above 1 MHz
are refused; the timestamps count microseconds. Host receive time is not used for any estimate; it
carries USB and scheduler jitter and is reported separately as host interval statistics.

- An interval longer than 1.5 nominal periods is a gap. 1.5 sits halfway between one period (no
  frame missing) and two (one missing), so jitter below half a period is never a lost frame.
- A gap of `d` seconds counts `round(d / period) - 1` missing frames. Expected frames are
  received plus missing.
- An interval of zero or less is a backward step (for example a device reset); it is counted and
  breaks the segment, but adds no missing frames.
- Interval statistics (device and host) cover the regular intervals only; their standard
  deviation divides by the number of intervals (it describes these intervals).
- The Allan deviation and the noise density assume evenly spaced samples. They are left out, with a
  warning, when the intervals of the segment do not average the nominal period (same 5 % rule) or
  when their rms deviation from it is above 25 % of the period. The 25 % is a convention, half of
  the margin of the gap rule; timestamps rounded to 1 ms at 400 Hz (20 %) pass with `--rate 400`.
  Smaller deviations are not corrected.
- Noise, bias and Allan deviation use the longest gap-free IMU segment; heading drift uses the
  longest gap-free AHRS segment. A row with a NaN or infinite value in the gyro, accelerometer
  or heading columns ends a segment and is left out; the report counts these rows and gives the
  line of the first. The report prints the rows and the duration of each segment. The rest of
  the capture is not stitched together, because a gap would put a step into the integrated
  rate.

### Sequence counter

The vendor's data-type page describes the sequence byte as increased by one for every frame sent, to
detect lost packets (每发送一帧加一，用于检测丢包, FDI-Link data types page,
https://doc.fdisystems.cn/developers/02-fdilink/02-data-types.html, read 2026-12-20). The page does
not say whether the count is per packet type or how it wraps. The analysis treats it as one counter
over all frames, modulo 256: a step of `d` means `d - 1` frames are missing, and a step of 0 is a
repeat. Frames of other packet types also advance the counter and are not in the CSV, so they appear
as missing here; compare with `other_frames` in the end line. The counter shows losses modulo 256
only: 256 lost frames are invisible and 300 look like 44, which is why the device timestamps are the
primary measure. When the device timestamps of a packet type go backward, the device was reset and
its counter restarted, so the counter step across the reset is left out and the report gives the
number of resets. If rows of the other type lie between the two rows, their device times show on
which side of the reset they are; rows with a negative device time do not, so then no step between
the nearest other rows is counted. A reset that no packet type shows by itself, for example with
only IMU rows before it and only AHRS rows after it, is not recognized. A reconnect without a reset
is not marked in the capture. Whether the counter is shared between packet types is a bench question
in [`hardware-acceptance.md`](hardware-acceptance.md).

### Checksum errors

The stream decoder rejects a candidate (a start byte `0xFC`) for one of four reasons: header
CRC8, payload length, end marker, payload CRC16. A rejected candidate is not the same as a
damaged frame: a start-byte value in noise or inside a payload is a candidate too, and a damaged
frame can cost two rejections (the synthetic fixture has one). The report therefore gives:

- payload CRC16 failures: a candidate with a valid header, length and end marker whose payload
  checksum failed. As a rule this is a frame with a damaged payload; noise can match the first
  three checks by chance. A frame that lost bytes or has a damaged header or end marker is not
  counted here, so the number is neither an upper nor a lower bound on damaged frames (the fixture
  has three damaged frames before its cut tail and one payload CRC16 failure);
- header CRC8 failures, which include start-byte values in noise and inside payloads;
- other rejections: a wrong payload length or end marker, for example after lost bytes;
- rejected candidates in total and discarded bytes.

### Static noise and bias

For a capture at rest: mean (bias) and sample standard deviation per axis of gyroscope and
accelerometer, and the white-noise density `std * sqrt(period)`. The accelerometer mean contains
gravity; it depends on how the sensor is mounted.

### Allan deviation

Overlapping Allan deviation of each gyro and accelerometer axis, computed with equation (11) of
NIST SP 1065 (W. J. Riley, D. A. Howe, *Handbook of Frequency Stability Analysis*, 2008,
section 5.2.4, page 16) on the integral of the rate samples, spaced by the nominal period. The
estimator, its check against AllanTools and the choice are in
[`adr/0001-allan-deviation.md`](adr/0001-allan-deviation.md). Averaging factors are log-spaced
from 1 up to one tenth of the segment, plus the factor for 1 s when the period divides 1 s. The
report gives the value at 1 s, the minimum, and a simple relative 1-sigma interval of the
minimum, `1 / sqrt(N)`. Section 5.3.1 (page 37) gives `sigma / sqrt(N)` with N "the number of
frequency data points used to calculate the Allan deviation", and says that the interval
depends on the noise type (factor Kn from 0.75 to 0.99); section 5.2.2 (page 15) says the same.
The report reads N as the number of non-overlapping tau averages, `samples / m`, a conservative
reading of 5.3.1. AllanTools 2024.6 (`calc_adev_phase`, read in its installed source
2026-12-20) uses the number of second differences instead, `samples + 1 - 2m` for the
overlapping estimator, which gives a smaller interval (3.5 % against 31.6 % at m = 100 of 1000
samples).

For white rate noise the Allan deviation falls as `tau^(-1/2)` (section 5.1, page 9: white FM,
mu = -1, with sigma(tau) proportional to tau^(mu/2)), and at `tau = period` the Allan variance
equals the ordinary variance (section 5.2.2, page 15). Together:
`sigma(tau) = std * sqrt(period / tau) = N / sqrt(tau)` with `N = std * sqrt(period)`, so the
value at 1 s is the white-noise density `N` (angle random walk for a gyro).

### Heading drift at rest

Least-squares straight line through the unwrapped AHRS heading of the segment, against device
time: slope (rad/s and deg/h, `rate_deg_h` in the JSON), its standard error from the residuals,
change over the segment and residual standard deviation. Unwrapping keeps a crossing of +-pi from
looking like a jump. The standard error, `residual std / sqrt(sum (t - mean t)^2)`, holds for
residuals that are not correlated in time. The heading is the output of a filter and drifts slowly,
so its residuals usually are correlated, and the true error of the slope is then larger.

## Tolerances of the synthetic tests

`tests/test_analysis_numerics.py` checks every estimate on synthetic data with a fixed seed and
derives each tolerance from the statistics of the estimate:

| Quantity | Data | Tolerance |
| --- | --- | --- |
| Allan deviation at 1 s | 200 000 samples at 100 Hz, density 0.002 | 3 x `1/sqrt(N)`, N = 2000: 6.7 % |
| Allan deviation at other tau | same | 3 x `1/sqrt(N)` where that is at most 30 % |
| Estimator against equation (10) written out | 41 samples | relative 1e-12 |
| Bias (mean) | 100 000 samples | 4 standard errors `std / sqrt(n)` |
| Standard deviation, density | same | 3 x `1/sqrt(2 (n - 1))`, about 0.67 % |
| Dropped frames | 14 frames in 3 gaps, 10 000 samples | exact |
| Heading drift | 60 000 samples, 1e-4 rad/s, noise 0.002 rad | 4 standard errors of the slope |

## Report from the fixture

The committed fixture holds only eight valid frames, so its report is mostly an integrity report.
The CI job builds it with:

```bash
fdilink decode tests/fixtures/n100_synthetic_stream.bin --csv fixture.csv
fdilink analyze fixture.csv
```

The two commands print (synthetic data):

```text
Frames: 5 IMU, 3 AHRS, 0 other. Rejected candidates: 6 (header CRC8 3, payload CRC16 1, other 2). Discarded bytes: 160. Incomplete bytes at end: 30.
IMU: 5 received, 1 missing, 1 gaps. AHRS: 3 received, 0 missing, 0 gaps.
Wrote fixture-report/report.md
Wrote fixture-report/report.json
Wrote fixture-report/allan.png
Wrote fixture-report/intervals.png
Wrote fixture-report/heading.png
```

## Longer synthetic capture

`tools/make_synthetic_capture.py` writes 30 minutes of synthetic frames at 100 Hz (a still
sensor with set gyro and accelerometer noise, a gyro bias random walk, heading drift and three
lost runs of frames). The plot in the README is `allan.png` from this chain, copied to
`docs/images/synthetic-allan.png`:

```bash
python tools/make_synthetic_capture.py --output synthetic.bin
fdilink decode synthetic.bin --csv synthetic.csv
fdilink analyze synthetic.csv --output-dir synthetic-report
```

The numbers in that report describe the synthetic data only, not a sensor.

## Limits

- No result here says anything about a real N100 until a bench capture has been analysed (see
  [`hardware-acceptance.md`](hardware-acceptance.md)). Noise, bias and drift depend on mounting,
  temperature and warm-up.
- Only the longest gap-free segment is analysed; a capture with frequent losses gives short
  segments and large uncertainty at long averaging times.
- The standard error of the heading drift assumes uncorrelated residuals (see above), so for a real
  capture it is normally too small.
- The analysis does not model temperature, does not fit noise terms other than reading the value
  at 1 s, and does not compute chi-squared confidence intervals (NIST SP 1065, section 5.3.2).
