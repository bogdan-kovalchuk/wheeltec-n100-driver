# 2D Magnetometer Calibration

The driver sends the documented ASCII command `#fmagcal2d` followed by CRLF. It recognizes the
`*#OK` acknowledgement and progress lines containing `Now: N percent`, where N is 0 through 100.
It sends no undocumented runtime or persistence instructions.

## Before starting

- Move away from motors, steel structures, magnets, high-current wiring, and other magnetic
  interference.
- Make sure the sensor is mounted and powered safely, with enough room to rotate the complete
  assembly as required by the hardware manual.
- Close any application or service using the serial port. The calibration client needs exclusive
  access.
- Confirm the correct port and baud rate. The default is 921600 baud.

## Run

```bash
fdilink calibrate COM7
fdilink calibrate /dev/ttyUSB0 --baudrate 921600 --timeout 180
```

After acknowledgement, rotate the sensor or full installed assembly as directed by the vendor's
hardware instructions. The CLI prints the acknowledgement and progress events it recognizes. Exit
status `0` means the device reported 100%; a timeout, transport error, or interruption means the
calibration did not complete.

## Cancellation and safety

Press Ctrl-C to stop the local client. Cancellation closes the port without sending an
undocumented abort command, so the device may remain in its current calibration workflow. Follow
the hardware manual before moving, powering down, or reconnecting software. Keep the device away
from people and mechanisms that could move unexpectedly.

A 100% report does not confirm that calibration survived a power cycle. Verify heading behavior
and persistence on the actual hardware and firmware revision.

## Hardware-in-the-loop check

The automated test suite uses fake serial transports; it cannot validate motion quality, firmware
messages, or persistence. Before deployment, run a supervised hardware-in-the-loop check: record
the progress, confirm a 100% report, reconnect the telemetry reader, check heading over known
orientations, then repeat the check after a power cycle.

See [`protocol.md`](protocol.md) for telemetry framing. For commands and motion instructions, use
the current manual for the exact device revision.
