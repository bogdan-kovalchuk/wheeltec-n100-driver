# 2D Magnetometer Calibration

The driver sends the documented ASCII command `#fmagcal2d` followed by CRLF. It recognizes the
`*#OK` acknowledgement and progress lines containing `Now: N percent`, where N is 0 through 100.
It sends no other command: no `#fconfig`, no save command and no abort command.

## What the vendor documents

Source: [FDILink command configuration](https://doc.fdisystems.cn/developers/02-fdilink/config-command/FDILink%E6%8C%87%E4%BB%A4%E9%85%8D%E7%BD%AE%E8%AF%B4%E6%98%8E.html) (FDISYSTEMS support site, read 2026-12-20).
The page states, for `#fmagcal2d`:

- Input `#fmagcal2d\r\n`; output `*#OK` when the 2D calibration can start.
- The user rotates the module slowly one full turn in a plane about its centre.
- Progress is printed as in the example line "... Now: 0 percent" and refreshes at 1 Hz.
- At 100 percent the calibration has succeeded, the device saves the calibration data, leaves
  the current configuration mode at once and sends FDI-Link data again.
- The command table marks it "takes effect after restart" (重启生效: 是).

The same page says that the device enters configuration mode with `#fconfig` and that all
configuration commands are valid only in that mode (所有配置命令仅在该模式下有效), while the
`#fmagcal2d` example sends the command on its own. In its `#fparam` section it gives the default
baud rate of port 1 (COMM_BAUD1) as 921600 bps.

Open questions for the bench session, not settled by the page:

- Does `#fmagcal2d` start without `#fconfig` first? This client does not send `#fconfig`,
  so a device that needs it first may not reply; the hardware check below records the answer.
- Is a restart needed before the new calibration is used, and does it survive a power cycle?
  The hardware check below power-cycles the device before it checks heading.
- How does the device end its reply lines (CRLF, CR, LF, the full stop of the example or
  nothing before the telemetry resumes)? See "How the client reads the replies" below.

## How the client reads the replies

The page does not say how the device ends its reply lines; its progress example ends in the Chinese
full stop "。" right after "percent". The replies are ASCII, so the client joins serial reads into
lines that end with CR, LF or any byte from `0x80` up. That covers CRLF, a line cut in two by the
read timeout (parsed once, whole), binary FDI-Link frames before or after a reply (every frame
starts with `0xFC` and ends with `0xFD`), and the full stop in UTF-8 or GBK. A line of 100 percent
followed at once by telemetry, as the page describes, is therefore complete without a line ending.
Complete FDI-Link frames are taken out first, so text inside a telemetry payload is not a reply;
this includes a frame whose header, length and end marker are valid and whose payload checksum
fails. A possible frame is held until it is complete (at most 263 bytes) or no byte arrives for one
read timeout. A frame with another damage, or one whose start was missed, cannot be recognized and
its bytes are read as text. If no byte arrives for one read timeout and the unfinished text already
holds a whole `Now: N percent`, that report is used; shorter text such as `Now: 10` may still
continue and waits for its line ending. An unfinished line is kept up to 256 bytes (about twice the
vendor's 121-byte progress example); older bytes without a line ending are dropped. One read waits
at most 0.1 s for a byte, so the deadline and a cancellation also take effect while telemetry keeps
arriving. The acknowledgement must be exactly `*#OK` up to the line ending: `*#OK` followed by the
Chinese text of the page counts, `*#OK` followed by more ASCII text does not.

## Before starting

- Move away from motors, steel structures, magnets, high-current wiring, and other magnetic
  interference.
- Make sure the sensor is mounted and powered safely, with enough room to rotate the complete
  assembly as required by the hardware manual.
- Close any application or service using the serial port. The calibration client needs exclusive
  access.
- Confirm the correct port and baud rate. The default is 921600 baud (vendor page above).

## Run

```bash
fdilink calibrate COM7
fdilink calibrate /dev/ttyUSB0 --baudrate 921600 --timeout 180
```

After acknowledgement, rotate the sensor or full installed assembly as directed by the vendor's
hardware instructions. The CLI prints the acknowledgement and progress events it recognizes. Exit
status `0` means the device reported 100%; a timeout, transport error, or interruption means the
calibration did not complete.

## Client states

`N100MagnetometerClient.calibrate_2d()` runs the steps below. The diagram shows the code paths of
`src/fdilink/magnetometer.py`; the client stores no state between calls.

A custom `serial_factory` is called with the keywords `port`, `baudrate`, `timeout` and
`write_timeout`. It must return a port with `read()` and `in_waiting`, as pySerial ports have, and
with `reset_input_buffer()`, `write()` and `close()`; `readline()` is not used.

```mermaid
stateDiagram-v2
    state "Opening port" as Opening
    state "Waiting before retry" as Backoff
    state "Sending command" as Sending
    state "Listening for status lines" as Listening
    state "Closing port" as Closing
    state "Result returned" as Returned
    state "Exception raised" as Raised

    [*] --> Raised: invalid timeout, ValueError, port never opened
    [*] --> Returned: cancel already set, CANCELLED, port never opened
    [*] --> Opening: calibrate_2d called
    Opening --> Returned: cancel set before an attempt, CANCELLED
    Opening --> Returned: open failed and cancel set, CANCELLED
    Opening --> Backoff: open failed, retries left
    Backoff --> Opening: busy_retry_delay elapsed
    Opening --> Raised: open failed on the last attempt, N100PortBusyError
    Opening --> Closing: port opened but cancel set, CANCELLED
    Opening --> Sending: port opened
    Sending --> Raised: input reset or write failed or short write, N100TransportError
    Sending --> Raised: Ctrl-C or other exception, port closed first, same exception
    Sending --> Listening: command written in full, deadline set
    Listening --> Listening: acknowledgement line, ACKNOWLEDGED event
    Listening --> Listening: progress below 100 percent, IN_PROGRESS event
    Listening --> Listening: empty or unrecognized line ignored
    Listening --> Listening: no bytes for one read, whole progress report pending, parsed
    Listening --> Closing: progress 100 percent, DEVICE_REPORTED_COMPLETE
    Listening --> Closing: deadline reached before or after a read, TIMED_OUT
    Listening --> Closing: cancel set before or after a read, CANCELLED
    Listening --> Raised: read failed, N100TransportError
    Listening --> Raised: read returned non-bytes, N100CalibrationProtocolError
    Listening --> Raised: on_event callback raised, same exception
    Listening --> Raised: Ctrl-C or other exception, port closed first, same exception
    Closing --> Returned: port closed
    Closing --> Raised: close failed, N100PortCloseError with the result
    Returned --> [*]
    Raised --> [*]
```

`ACKNOWLEDGED` and `IN_PROGRESS` are recorded events, not gates: the client does not require the
`*#OK` acknowledgement before progress lines, and a run can end as `TIMED_OUT`, `CANCELLED` or
`DEVICE_REPORTED_COMPLETE` without one. The returned states are `CANCELLED`, `TIMED_OUT` and
`DEVICE_REPORTED_COMPLETE`. When an exception leaves `Sending` or `Listening`, the port is closed
first and a failure of that close is suppressed, so the original error is raised. When the
close after a result fails, `N100PortCloseError` (a `N100TransportError`) is raised with that
result in its `result` attribute, so a device that reported 100 percent is not reported as a
failed calibration; the CLI prints the close error as a warning and exits on the result.

| Transition | Test in `tests/test_magnetometer.py` |
| --- | --- |
| Invalid timeout | `test_invalid_timeout_raises_before_the_port_is_opened`, `test_client_validates_port_and_rejects_bool_timing_parameters` |
| Cancel already set | `test_pre_cancel_does_not_open_or_write` |
| Cancel set before a retry attempt | `test_busy_port_retries_oserror_and_respects_cancel_during_backoff` |
| Open failed and cancel set | `test_cancel_during_open_attempt_skips_backoff_sleep` |
| Open retried, then opened | `test_busy_port_retries_then_succeeds_without_real_sleep` |
| Open failed on the last attempt | `test_busy_port_exhaustion_has_typed_error_and_expected_attempt_count` |
| Port opened but cancel set | `test_cancel_after_successful_open_closes_port_without_writing` |
| Reset, write or short write failed | `test_serial_io_failures_are_typed_and_close_port`, `test_partial_command_write_is_transport_error_and_serial_is_closed` |
| Events, ignored lines, 100 percent | `test_calibration_writes_one_exact_command_and_reports_events` |
| Line split by a read timeout, CR or LF endings, binary prefix | `test_progress_line_split_by_read_timeout_is_joined_before_parsing`, `test_progress_lines_accept_cr_lf_or_crlf_endings`, `test_ack_after_binary_telemetry_on_the_same_line_is_recognised`, `test_vendor_progress_example_split_across_reads_is_reported_whole` |
| Non-ASCII byte ends a line | `test_line_splitter_ends_a_line_at_every_non_ascii_byte`, `test_vendor_progress_line_ending_in_a_chinese_full_stop_is_parsed`, `test_completion_followed_by_telemetry_without_a_line_ending_is_complete`, `test_ack_counts_only_when_nothing_ascii_follows_it_on_the_line` |
| Reply text inside, next to or after a telemetry frame | `test_reply_text_inside_a_telemetry_frame_is_not_a_reply`, `test_reply_text_inside_a_damaged_telemetry_frame_is_not_a_reply`, `test_replies_next_to_a_telemetry_frame_are_still_read`, `test_reply_after_a_cut_telemetry_frame_is_read` |
| No bytes for one read | `test_completion_followed_by_silence_without_a_line_ending_is_complete`, `test_silence_does_not_complete_text_that_may_still_continue`, `test_progress_reported_during_silence_is_not_reported_again_at_its_line_ending` |
| Deadline reached | `test_timeout_returns_partial_events_and_closes_serial`, `test_deadline_is_reached_when_the_clock_equals_it`, `test_completion_read_after_the_deadline_is_a_timeout`, `test_the_deadline_holds_while_bytes_without_a_line_feed_keep_arriving` |
| Cancel set before a read | `test_cancel_before_next_read_keeps_events_and_skips_read` |
| Cancel set during a read | `test_in_flight_cancel_sends_no_extra_command_and_closes_serial` |
| Read failed | `test_serial_io_failures_are_typed_and_close_port` |
| Read returned non-bytes | `test_non_bytes_serial_line_is_protocol_error_and_closes_port` |
| Callback raised | `test_serial_closes_when_event_callback_raises` |
| Ctrl-C or other exception | `test_ctrl_c_during_the_command_write_closes_the_port_and_propagates`, `test_ctrl_c_during_a_read_closes_the_port_and_propagates` |
| Close failed after a result | `test_close_failure_is_transport_error`, `test_close_failure_after_timeout_carries_the_timeout_result`, `test_close_failure_after_cancel_carries_the_cancelled_result` |
| Close failed after an error | `test_close_failure_after_read_error_keeps_the_read_error` |

## Cancellation and safety

Press Ctrl-C to stop the local client. Cancellation closes the port without sending an
undocumented abort command, so the device may remain in its current calibration workflow. Follow
the hardware manual before moving, powering down, or reconnecting software. Keep the device away
from people and mechanisms that could move unexpectedly.

A 100% report does not confirm that calibration survived a power cycle. The vendor marks the
command as taking effect after a restart, so verify heading behavior after a power cycle, on the
actual hardware and firmware revision.

## Hardware-in-the-loop check

The automated test suite uses fake serial transports; it cannot validate motion quality, firmware
messages, or persistence. Before deployment, run a supervised hardware-in-the-loop check:

1. Check heading over known orientations and record it (the before value).
2. Run `fdilink calibrate`, record whether `*#OK` and the progress lines appear, and confirm the
   100% report. If nothing is acknowledged, record it as the answer to the `#fconfig` question
   above.
3. Power-cycle the sensor, since the vendor marks the command as taking effect after a restart.
4. Reconnect the telemetry reader and check heading over the same orientations (the after
   value).

See [`protocol.md`](protocol.md) for telemetry framing. For commands and motion instructions, use
the current manual for the exact device revision.
