# Hardware acceptance

Nothing in this repository is hardware-verified yet. The steps below are a bench session with one
N100 on USB and one host. Fill in the "Measured" fields and keep the capture files
and reports. Replace `COM7` with the port of the sensor (`/dev/ttyUSB0` on many Linux hosts).

Record before starting:

| Item | Value |
| --- | --- |
| Date | |
| Sensor model, hardware and firmware revision | |
| Host operating system, Python version, driver version (`fdilink --version`) | |
| USB cable and port | |
| Mounting (surface, orientation) and room temperature | |

## 1. Connect over USB

| Step | Command | Expected | Measured |
| --- | --- | --- | --- |
| 1.1 | `fdilink monitor COM7 --count 20` | 20 lines of `IMU` and `AHRS` samples, exit status 0 | |
| 1.2 | `fdilink monitor COM7 --baudrate 921600 --count 200` | sequence numbers rise by one from frame to frame (IMU and AHRS together, or per type: note which) | |

## 2. Capture at rest (2 to 3 hours)

Place the sensor on a still, non-magnetic surface away from motors and heaters. Let it warm up
for 10 minutes before the capture and do not touch it during the capture. `record` refuses to
write over an existing file: start in an empty folder, or add `--force` to repeat a step. A cable
unplugged for more than about 1.5 s ends the recording with exit status 1.

| Step | Command | Expected | Measured |
| --- | --- | --- | --- |
| 2.1 | `fdilink record COM7 -o rest.csv --duration 9000` | after 2.5 h one final line `Wrote N samples to rest.csv. Frames: ...`, exit status 0 | |
| 2.2 | `fdilink analyze rest.csv` | `rest-report/report.md`, `report.json` and three plots; IMU and AHRS missing frames and gaps printed | |
| 2.3 | read `rest-report/report.md`, section Data integrity | nominal period matches the configured output rate; missing frames, gaps and payload CRC16 failures recorded | |
| 2.4 | same file, Static noise and bias, Allan deviation, Heading drift | gyro and accelerometer ADEV fall with tau at short averaging times; values recorded as measured, no pass or fail threshold yet | |

## 3. Short rotation run

| Step | Command | Expected | Measured |
| --- | --- | --- | --- |
| 3.1 | `fdilink record COM7 -o rotation.csv --duration 120` and turn the sensor slowly by hand about each axis in turn | final line with frame counts, exit status 0 | |
| 3.2 | `fdilink analyze rotation.csv` | report written; no backward steps; gyro values follow the motion in the CSV (noise and drift sections do not apply to this run) | |
| 3.3 | open `rotation.csv`, compare `gyro_z_rad_s` during a turn about z with the sign of the turn | sign and size match the turn (note the axis convention) | |

## 4. Supervised magnetometer calibration

Follow [`calibration.md`](calibration.md): away from magnetic interference, with room to turn
the whole assembly. Choose four marked orientations (for example 0, 90, 180 and 270 degrees on a
compass rose).

| Step | Command | Expected | Measured |
| --- | --- | --- | --- |
| 4.1 | `fdilink monitor COM7 --count 50` at each marked orientation | `AHRS` heading (`rph`, third value, rad) recorded per orientation: the before values | |
| 4.2 | `fdilink calibrate COM7` and turn the sensor slowly one full turn in its plane | `Calibration acknowledged.`, progress lines, then `Calibration complete (device reported 100%).` with exit status 0 | |
| 4.3 | power-cycle the sensor, then `fdilink monitor COM7 --count 50` at each marked orientation | heading recorded per orientation: the after values, compared with the before values | |

## 5. Open questions to answer on the bench

| Question | How | Answer |
| --- | --- | --- |
| What do IMU payload bytes 44 to 47 hold? (`imu_bytes_44_47` in the CSV, `pressure_temperature_c` in the model) | compare the value in `rest.csv` with the vendor tool's display and with `imu_temperature_c` | |
| Does `#fmagcal2d` start without `#fconfig` first? | step 4.2: acknowledgement and progress appear or not | |
| How does the device end its reply lines (CRLF, CR, LF, the full stop "。", or no ending before telemetry resumes)? | `fdilink calibrate` does not show raw bytes: repeat step 4.2 once with a serial terminal that shows received bytes in hex, sending `#fmagcal2d` and CRLF; see "How the client reads the replies" in [`calibration.md`](calibration.md) | |
| Is the new calibration used after a power cycle? | step 4.3 against step 4.1 | |
| Does the sequence byte count all frames or each packet type? | step 1.2, or the "Sequence counter" line of the step 2.2 report against its per-type missing frames | |
