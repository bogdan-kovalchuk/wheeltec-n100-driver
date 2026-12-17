# WHEELTEC N100 Python Driver

A Python driver for reading WHEELTEC N100 IMU/AHRS data over a serial port.

## Features

- Incremental FDI-Link framing with CRC validation and stream recovery.
- Typed IMU and AHRS samples with sensor and host timestamps.
- Asynchronous serial reading with bounded buffering and reconnect statistics.
- Sign and offset transforms for Euler angles.
- 2D magnetometer calibration through the documented ASCII command.
- Recording to CSV and a data-quality report: frame loss, noise, Allan deviation, heading drift.
- An `fdilink` CLI for monitoring, recording, decoding byte files, analysis and calibration.

## Install from source

Python 3.10 or later is required. Install from a clone of this repository:

```bash
git clone https://github.com/bogdan-kovalchuk/wheeltec-n100-driver.git
cd wheeltec-n100-driver
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in Windows PowerShell or
`source .venv/bin/activate` on Linux and macOS, then install with the `analysis` extra (NumPy and
matplotlib, used only by `fdilink analyze`; `python -m pip install .` leaves them out):

```bash
python -m pip install --upgrade pip
python -m pip install ".[analysis]"
```

## Connect the sensor

```text
N100 USB port ---------------- USB host
N100 TX ---------------------- UART adapter RX
N100 RX ---------------------- UART adapter TX
N100 GND --------------------- UART adapter GND
```

| Connection | Required wiring | Note |
| --- | --- | --- |
| USB | One supported USB cable | Preferred: no separate power or logic-level wiring |
| UART | Cross TX/RX and connect common GND | Power and logic levels are device-specific |

Before using UART, verify the connector pinout, supply voltage, and signal voltage in the hardware
manual for your exact sensor revision. Do not infer them from this repository.

## Read data in Python

```python
import asyncio

from fdilink import AsyncIMUReader


async def main() -> None:
    async with AsyncIMUReader("COM7") as reader:  # Use /dev/ttyUSB0 on many Linux hosts.
        async for sample in reader:
            print(sample)


asyncio.run(main())
```

A runnable version is in [`examples/live_read.py`](examples/live_read.py).

## Command line

Print samples until interrupted; `monitor` exits with status 1 after three failed attempts in a
row to open the port:

```bash
fdilink monitor COM7
fdilink monitor /dev/ttyUSB0 --baudrate 921600 --count 10
```

Decode a file of raw FDI-Link bytes, no sensor needed. This file is synthetic, written by
[`generate_fixture.py`](tests/fixtures/generate_fixture.py), not a device capture:

```bash
fdilink decode tests/fixtures/n100_synthetic_stream.bin
```

```text
IMU seq=0 gyro=(-0.001,0.001,0.500) rad/s accel=(0.197,0.098,9.803) m/s^2 mag=(174.177,-179.339,400.000) mG
AHRS seq=1 rate=(0.001,-0.001,0.499) rad/s rph=(0.010,-0.020,0.800) rad
IMU seq=2 gyro=(0.000,-0.001,0.501) rad/s accel=(0.196,0.099,9.804) m/s^2 mag=(173.278,-180.208,400.000) mG
AHRS seq=3 rate=(-0.001,0.001,0.500) rad/s rph=(0.010,-0.020,0.805) rad
AHRS seq=5 rate=(0.000,-0.001,0.501) rad/s rph=(0.010,-0.020,0.810) rad
IMU seq=6 gyro=(-0.001,0.001,0.500) rad/s accel=(0.195,0.099,9.804) m/s^2 mag=(171.467,-181.931,400.000) mG
IMU seq=8 gyro=(0.001,-0.001,0.501) rad/s accel=(0.196,0.097,9.805) m/s^2 mag=(170.555,-182.786,400.000) mG
IMU seq=10 gyro=(-0.001,0.001,0.500) rad/s accel=(0.197,0.098,9.803) m/s^2 mag=(169.639,-183.637,400.000) mG
Frames: 5 IMU, 3 AHRS, 0 other. Rejected candidates: 6 (header CRC8 3, payload CRC16 1, other 2). Discarded bytes: 160. Incomplete bytes at end: 30.
```

Record samples to a capture CSV until Ctrl-C, `--duration` or `--count` (`record` and `decode --csv`
keep an existing file unless `--force` is given; `record` has the same limit of three failed attempts
to open the port, also when it is lost during a recording), and write a data-quality report
(`report.md`, `report.json`, plots), here for the synthetic fixture:

```bash
fdilink record COM7 -o capture.csv --duration 600
fdilink decode tests/fixtures/n100_synthetic_stream.bin --csv fixture.csv
fdilink analyze fixture.csv
```

The plot below comes from a 30-minute synthetic capture made by
[`tools/make_synthetic_capture.py`](tools/make_synthetic_capture.py), not from a sensor. File
format, methods, tolerances and the full fixture output: [`docs/analysis.md`](docs/analysis.md).

![Allan deviation of synthetic data](docs/images/synthetic-allan.png)

Run the documented 2D magnetometer calibration, which exits successfully only after the device
reports 100% completion. Read [`docs/calibration.md`](docs/calibration.md) before using it:

```bash
fdilink calibrate COM7
```

## Protocol and scope

[`docs/protocol.md`](docs/protocol.md) records the implemented frame, IMU, and AHRS layouts. This
package supports those telemetry packets and the documented 2D magnetometer calibration command. It
does not configure output rates, change device parameters, or verify that calibration data was
persisted after power loss. Hardware behavior varies by firmware and product revision. Validate the
port settings, coordinate conventions, and units against your device documentation before control or
safety-critical use. Every sample, count and plot shown here comes from synthetic data. The report
says nothing about the accuracy of a real sensor; noise, bias and drift depend on mounting,
temperature and warm-up. Hardware acceptance is pending; see
[`docs/hardware-acceptance.md`](docs/hardware-acceptance.md).

## Development

The `dev` extra pins the exact tool versions that the CI job uses:

```bash
python -m pip install -e ".[dev,analysis]"
ruff format --check .
ruff check .
mypy
pytest --cov=fdilink --cov-report=term-missing
python -m build
```

## License

This is an independent, unofficial project with no affiliation to WHEELTEC or FDISYSTEMS.

Licensed under the MIT License. See [`LICENSE`](LICENSE).
