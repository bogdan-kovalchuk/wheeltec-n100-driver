# WHEELTEC N100 Python Driver

A Python driver for reading WHEELTEC N100 IMU/AHRS data over a serial port.

## Features

- Incremental FDI-Link framing with CRC validation and stream recovery.
- Typed IMU and AHRS samples with sensor and host timestamps.
- Asynchronous serial reading with bounded buffering and reconnect statistics.
- Sign and offset transforms for Euler angles.
- 2D magnetometer calibration through the documented ASCII command.
- An `fdilink` CLI for monitoring and calibration.

## Install from source

Python 3.10 or later is required.

```bash
git clone https://github.com/bogdan-kovalchuk/wheeltec-n100-driver.git
cd wheeltec-n100-driver
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in Windows PowerShell or
`source .venv/bin/activate` on Linux and macOS, then install:

```bash
python -m pip install --upgrade pip
python -m pip install .
```

## Connect the sensor

USB is preferred because it avoids separate power and logic-level wiring.

```text
N100 USB port ---------------- USB host

N100 TX ---------------------- UART adapter RX
N100 RX ---------------------- UART adapter TX
N100 GND --------------------- UART adapter GND
```

| Connection | Required wiring | Note |
| --- | --- | --- |
| USB | One supported USB cable | Preferred |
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

Print samples until interrupted:

```bash
fdilink monitor COM7
fdilink monitor /dev/ttyUSB0 --baudrate 921600 --count 10
```

Run the documented 2D magnetometer calibration:

```bash
fdilink calibrate COM7
```

The calibration command exits successfully only after the device reports 100% completion. Read
[`docs/calibration.md`](docs/calibration.md) before using it.

## Protocol and scope

[`docs/protocol.md`](docs/protocol.md) records the implemented frame, IMU, and AHRS layouts. This
package supports those telemetry packets and the documented 2D magnetometer calibration command.
It does not configure output rates, change device parameters, or verify that calibration data was
persisted after power loss.

Hardware behavior varies by firmware and product revision. Validate the port settings, coordinate
conventions, and units against your device documentation before control or safety-critical use.

## Development

```bash
python -m pip install -e ".[dev]"
ruff format --check .
ruff check .
mypy
pytest
python -m build
```

## License

This is an independent, unofficial project with no affiliation to WHEELTEC or FDISYSTEMS.

Licensed under the MIT License. See [`LICENSE`](LICENSE).
