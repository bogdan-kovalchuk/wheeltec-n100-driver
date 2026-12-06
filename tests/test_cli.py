from __future__ import annotations

import sys
from collections.abc import AsyncIterator, Callable
from pathlib import Path
from typing import Any, NoReturn

import pytest

from fdilink import (
    AhrsSample,
    AsyncIMUReader,
    CalibrationEvent,
    CalibrationResult,
    CalibrationState,
    EulerAngles,
    ImuSample,
    N100PortCloseError,
    N100TransportError,
    Quaternion,
    Vector3,
    __version__,
    async_reader,
    build_frame,
    cli,
    crc8,
)


def imu_sample(sequence: int) -> ImuSample:
    vector = Vector3(1.0, 2.0, 3.0)
    return ImuSample(vector, vector, vector, 20.0, 101_325.0, 21.0, 123, sequence)


def test_monitor_uses_options_prints_samples_and_stops_at_count(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    settings: list[tuple[str, int]] = []

    class FakeReader:
        def __init__(self, port: str, baudrate: int, *, max_connect_failures: int) -> None:
            settings.append((port, baudrate))
            assert max_connect_failures == cli.MONITOR_MAX_CONNECT_FAILURES

        async def __aenter__(self) -> FakeReader:  # noqa: PYI034
            return self

        async def __aexit__(self, *_args: object) -> None:
            pass

        async def __aiter__(self) -> AsyncIterator[ImuSample]:
            for sequence in range(1, 4):
                yield imu_sample(sequence)

    monkeypatch.setattr(cli, "AsyncIMUReader", FakeReader)

    assert cli.main(["monitor", "COM9", "--baudrate", "115200", "--count", "2"]) == 0
    assert settings == [("COM9", 115_200)]
    assert [line.split()[1] for line in capsys.readouterr().out.splitlines()] == ["seq=1", "seq=2"]


def test_calibrate_returns_success_only_for_device_completion(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class FakeClient:
        def __init__(self, port: str, baudrate: int) -> None:
            assert (port, baudrate) == ("COM7", 921_600)

        def calibrate_2d(
            self, *, timeout: float, on_event: Callable[[CalibrationEvent], None]
        ) -> CalibrationResult:
            assert timeout == 30
            on_event(CalibrationEvent(CalibrationState.ACKNOWLEDGED, "*#OK"))
            on_event(
                CalibrationEvent(CalibrationState.DEVICE_REPORTED_COMPLETE, "Now: 100 percent", 100)
            )
            return CalibrationResult(CalibrationState.DEVICE_REPORTED_COMPLETE, ())

    monkeypatch.setattr(cli, "N100MagnetometerClient", FakeClient)

    assert cli.main(["calibrate", "COM7", "--timeout", "30"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "Calibration acknowledged.",
        "Calibration progress: 100%",
        "Calibration complete (device reported 100%).",
    ]


def test_calibrate_timeout_is_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    class FakeClient:
        def __init__(self, _port: str, _baudrate: int) -> None:
            pass

        def calibrate_2d(
            self, *, timeout: float, on_event: Callable[[CalibrationEvent], None]
        ) -> CalibrationResult:
            del timeout, on_event
            return CalibrationResult(CalibrationState.TIMED_OUT, ())

    monkeypatch.setattr(cli, "N100MagnetometerClient", FakeClient)

    assert cli.main(["calibrate", "COM7"]) == 1
    assert "timed_out" in capsys.readouterr().err


def test_keyboard_interrupt_is_clean(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    async def interrupted(_port: str, _baudrate: int, _count: int | None) -> int:
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "_monitor", interrupted)

    assert cli.main(["monitor", "COM7"]) == 130
    assert capsys.readouterr().err == "Stopped.\n"


def test_transport_error_returns_failure(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def failed(_port: str, _baudrate: int, _timeout: int) -> int:
        raise N100TransportError("serial failed")

    monkeypatch.setattr(cli, "_calibrate", failed)

    assert cli.main(["calibrate", "COM7"]) == 1
    assert capsys.readouterr().err == "Error: serial failed\n"


def test_monitor_formats_ahrs_samples(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sample = AhrsSample(
        angular_rate_rad_s=Vector3(0.1, 0.2, 0.3),
        orientation_rad=EulerAngles(0.25, -0.5, 1.5),
        quaternion=Quaternion(1.0, 0.0, 0.0, 0.0),
        timestamp_us=456,
        sequence=7,
    )

    class FakeReader:
        def __init__(self, _port: str, _baudrate: int, **_options: object) -> None:
            pass

        async def __aenter__(self) -> FakeReader:  # noqa: PYI034
            return self

        async def __aexit__(self, *_args: object) -> None:
            pass

        async def __aiter__(self) -> AsyncIterator[AhrsSample]:
            yield sample

    monkeypatch.setattr(cli, "AsyncIMUReader", FakeReader)

    assert cli.main(["monitor", "COM7", "--count", "1"]) == 0
    assert capsys.readouterr().out == (
        "AHRS seq=7 rate=(0.100,0.200,0.300) rad/s rph=(0.250,-0.500,1.500) rad\n"
    )


def test_cli_version_and_argument_validation(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as version_exit:
        cli.main(["--version"])
    assert version_exit.value.code == 0
    assert capsys.readouterr().out.strip() == f"fdilink {__version__}"

    with pytest.raises(SystemExit) as bad_baud_exit:
        cli.main(["monitor", "COM7", "--baudrate", "abc"])
    assert bad_baud_exit.value.code == 2
    bad_baud_err = capsys.readouterr().err
    assert "positive integer" in bad_baud_err
    assert "_positive_int" not in bad_baud_err

    with pytest.raises(SystemExit) as empty_port_exit:
        cli.main(["monitor", "   "])
    assert empty_port_exit.value.code == 2
    assert "non-empty string" in capsys.readouterr().err


FIXTURE_DIR = Path(__file__).parent / "fixtures"
FIXTURE = FIXTURE_DIR / "n100_synthetic_stream.bin"
EXPECTED_DECODE = FIXTURE_DIR / "n100_synthetic_stream.decode.txt"
README = Path(__file__).parent.parent / "README.md"


@pytest.mark.parametrize("chunk_size", [cli.DECODE_CHUNK_SIZE, 7])
def test_decode_prints_exactly_the_committed_expected_output(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], chunk_size: int
) -> None:
    # Every character of every line is compared.
    monkeypatch.setattr(cli, "DECODE_CHUNK_SIZE", chunk_size)

    assert cli.main(["decode", str(FIXTURE)]) == 0

    assert capsys.readouterr().out == EXPECTED_DECODE.read_text(encoding="utf-8")


def test_readme_shows_the_committed_decode_output() -> None:
    assert EXPECTED_DECODE.read_text(encoding="utf-8") in README.read_text(encoding="utf-8")


def test_decode_counts_other_packets_and_incomplete_tail(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    other = build_frame(0x77, b"other", sequence=1)
    tail = build_frame(0x77, b"cut off", sequence=2)[:9]
    capture = tmp_path / "capture.bin"
    capture.write_bytes(other + tail)

    assert cli.main(["decode", str(capture)]) == 0

    assert capsys.readouterr().out == (
        "Frames: 0 IMU, 0 AHRS, 1 other. Rejected candidates: 0 (header CRC8 0, payload CRC16 "
        "0, other 0). Discarded bytes: 0. Incomplete bytes at end: 9.\n"
    )


def test_decode_reads_the_frames_behind_a_false_header_at_the_end_of_a_file(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    header = bytes((0xFC, 0x77, 0xFF, 0x00))
    path = tmp_path / "stream.bin"
    path.write_bytes(header + bytes((crc8(header),)) + build_frame(0x7A, b"other") * 2)

    assert cli.main(["decode", str(path)]) == 0

    assert capsys.readouterr().out == (
        "Frames: 0 IMU, 0 AHRS, 2 other. Rejected candidates: 1 (header CRC8 0, payload CRC16 0, "
        "other 1). Discarded bytes: 5. Incomplete bytes at end: 0.\n"
    )


def test_decode_of_an_empty_file_prints_zero_counts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    empty = tmp_path / "empty.bin"
    empty.write_bytes(b"")

    assert cli.main(["decode", str(empty)]) == 0

    assert capsys.readouterr().out == (
        "Frames: 0 IMU, 0 AHRS, 0 other. Rejected candidates: 0 (header CRC8 0, payload CRC16 "
        "0, other 0). Discarded bytes: 0. Incomplete bytes at end: 0.\n"
    )


@pytest.mark.parametrize("case", ["missing", "directory", "permission"])
def test_decode_reports_unreadable_input_as_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    case: str,
) -> None:
    target = tmp_path / "capture.bin"
    if case == "directory":
        target.mkdir()
    elif case == "permission":
        target.write_bytes(b"")
        original_open = Path.open

        def deny(self: Path, *args: Any, **kwargs: Any) -> Any:
            if self == target:
                raise PermissionError(13, "Permission denied", str(self))
            return original_open(self, *args, **kwargs)

        # A mode-000 file is still readable as root, so the error is injected.
        monkeypatch.setattr(Path, "open", deny)

    assert cli.main(["decode", str(target)]) == 1

    err = capsys.readouterr().err
    assert err.startswith("Error: ")
    expected = {
        "missing": "No such file",
        # Opening a directory fails with EACCES on Windows and EISDIR elsewhere.
        "directory": "Permission denied" if sys.platform == "win32" else "Is a directory",
        "permission": "Permission denied",
    }[case]
    assert expected in err


@pytest.mark.parametrize("argv", [["decode", ""], ["decode", "  "], ["analyze", ""]])
def test_empty_file_arguments_are_rejected_by_the_parser(
    argv: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)

    assert exit_info.value.code == 2
    assert "non-empty" in capsys.readouterr().err


@pytest.mark.parametrize(
    "argv",
    [
        ["record", "COM7\n", "-o", "out.csv"],
        ["record", "COM7", "-o", "out\r.csv"],
        ["decode", "a\nb.bin", "--csv", "out.csv"],
        ["analyze", "a\nb.csv"],
    ],
)
def test_names_with_a_line_break_are_rejected_by_the_parser(
    argv: list[str],
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as exit_info:
        cli.main(argv)

    assert exit_info.value.code == 2
    assert "must not contain a line break" in capsys.readouterr().err
    assert list(tmp_path.iterdir()) == []


def test_decode_to_csv_writes_a_capture_and_prints_only_counts(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "fixture.csv"

    assert cli.main(["decode", str(FIXTURE), "--csv", str(output)]) == 0

    expected_lines = EXPECTED_DECODE.read_text(encoding="utf-8").splitlines()
    assert capsys.readouterr().out == expected_lines[-1] + "\n"
    lines = output.read_text(encoding="utf-8").splitlines()
    assert lines[0] == "# fdilink-capture 1"
    assert "# source=file" in lines
    assert "# file=n100_synthetic_stream.bin" in lines
    rows = [line for line in lines if line.startswith(("imu,", "ahrs,"))]
    assert [row.split(",")[3] for row in rows] == ["0", "1", "2", "3", "5", "6", "8", "10"]
    assert all(row.split(",")[1] == "" for row in rows)
    assert lines[-1] == (
        "# end imu_frames=5 ahrs_frames=3 other_frames=0 rejected_candidates=6 "
        "header_checksum_errors=3 payload_checksum_errors=1 discarded_bytes=160 "
        "incomplete_bytes=30 dropped_samples=0"
    )


def test_decode_refuses_to_write_the_csv_over_its_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = tmp_path / "same.bin"
    data.write_bytes(FIXTURE.read_bytes())

    assert cli.main(["decode", str(data), "--csv", str(tmp_path / "." / "same.bin")]) == 1

    assert data.read_bytes() == FIXTURE.read_bytes()
    assert "is the input file" in capsys.readouterr().err


def test_decode_refuses_an_existing_csv_unless_forced(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    output = tmp_path / "rest.csv"
    output.write_text("an earlier capture\n", encoding="utf-8")

    assert cli.main(["decode", str(FIXTURE), "--csv", str(output)]) == 1

    assert output.read_text(encoding="utf-8") == "an earlier capture\n"
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith(f"Error: {output} exists;") and "--force" in captured.err
    assert cli.main(["decode", str(FIXTURE), "--csv", str(output), "--force"]) == 0
    assert output.read_text(encoding="utf-8").startswith("# fdilink-capture 1\n")


def test_decode_with_force_still_refuses_to_write_over_its_input(tmp_path: Path) -> None:
    data = tmp_path / "same.bin"
    data.write_bytes(FIXTURE.read_bytes())

    assert cli.main(["decode", str(data), "--csv", str(data), "--force"]) == 1

    assert data.read_bytes() == FIXTURE.read_bytes()


def test_decode_with_force_refuses_a_link_to_its_input(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    data = tmp_path / "input.bin"
    data.write_bytes(FIXTURE.read_bytes())
    link = tmp_path / "other.csv"
    link.hardlink_to(data)

    assert cli.main(["decode", str(data), "--csv", str(link), "--force"]) == 1

    assert data.read_bytes() == FIXTURE.read_bytes()
    assert "is the input file" in capsys.readouterr().err


def test_decode_to_csv_does_not_create_output_for_a_missing_input(tmp_path: Path) -> None:
    output = tmp_path / "out.csv"

    assert cli.main(["decode", str(tmp_path / "missing.bin"), "--csv", str(output)]) == 1

    assert not output.exists()


@pytest.mark.parametrize(
    ("state", "exit_code", "out", "err"),
    [
        (
            CalibrationState.DEVICE_REPORTED_COMPLETE,
            0,
            "Calibration complete (device reported 100%).\n",
            "Warning: failed to close serial port\n",
        ),
        (
            CalibrationState.TIMED_OUT,
            1,
            "",
            "Warning: failed to close serial port\nCalibration did not complete: timed_out.\n",
        ),
    ],
)
def test_calibrate_reports_device_result_when_closing_the_port_fails(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    state: CalibrationState,
    exit_code: int,
    out: str,
    err: str,
) -> None:
    class FakeClient:
        def __init__(self, _port: str, _baudrate: int) -> None:
            pass

        def calibrate_2d(
            self, *, timeout: float, on_event: Callable[[CalibrationEvent], None]
        ) -> CalibrationResult:
            del timeout, on_event
            raise N100PortCloseError("failed to close serial port", CalibrationResult(state, ()))

    monkeypatch.setattr(cli, "N100MagnetometerClient", FakeClient)

    assert cli.main(["calibrate", "COM7"]) == exit_code
    captured = capsys.readouterr()
    assert captured.out == out
    assert captured.err == err


def test_monitor_on_a_port_that_cannot_be_opened_fails_with_the_error(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    attempts = 0

    async def failing_factory(_port: str, _baudrate: int) -> NoReturn:
        nonlocal attempts
        attempts += 1
        # Fails the test instead of retrying forever if the connect limit is lost.
        assert attempts <= cli.MONITOR_MAX_CONNECT_FAILURES, "monitor ignored its connect limit"
        raise OSError("could not open port")

    def reader_with_failing_port(port: str, baudrate: int, **options: Any) -> AsyncIMUReader:
        options["reconnect_delay"] = 0
        return AsyncIMUReader(port, baudrate, connection_factory=failing_factory, **options)

    monkeypatch.setattr(cli, "AsyncIMUReader", reader_with_failing_port)

    assert cli.main(["monitor", "COM7", "--count", "1"]) == 1

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == (
        f"Error: could not open serial port 'COM7' after {cli.MONITOR_MAX_CONNECT_FAILURES} "
        "attempts: OSError: could not open port\n"
    )
    assert attempts == cli.MONITOR_MAX_CONNECT_FAILURES == 3


@pytest.mark.skipif(sys.platform == "win32", reason="uses a POSIX file path as the missing port")
def test_monitor_on_a_missing_serial_device_exits_with_an_error(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    # Real pyserial open of a path that does not exist; the default 0.5 s reconnect delay
    # makes this take about one second.
    missing = tmp_path / "ttyMISSING"
    real_open = async_reader._open_serial_connection
    attempts = 0

    async def counted_open(port: str, baudrate: int) -> Any:
        nonlocal attempts
        attempts += 1
        # Fails the test instead of retrying forever if the connect limit is lost.
        assert attempts <= cli.MONITOR_MAX_CONNECT_FAILURES, "monitor ignored its connect limit"
        return await real_open(port, baudrate)

    monkeypatch.setattr(async_reader, "_open_serial_connection", counted_open)

    assert cli.main(["monitor", str(missing), "--count", "1"]) == 1
    assert attempts == cli.MONITOR_MAX_CONNECT_FAILURES

    err = capsys.readouterr().err
    assert err.startswith(f"Error: could not open serial port '{missing}' after 3 attempts: ")
    assert err.count("\n") == 1


def test_monitor_count_must_be_positive(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["monitor", "COM7", "--count", "0"])

    assert exit_info.value.code == 2
    assert "positive integer" in capsys.readouterr().err


def test_calibrate_default_timeout_is_180_seconds(monkeypatch: pytest.MonkeyPatch) -> None:
    timeouts: list[float] = []

    class FakeClient:
        def __init__(self, _port: str, _baudrate: int) -> None:
            pass

        def calibrate_2d(
            self, *, timeout: float, on_event: Callable[[CalibrationEvent], None]
        ) -> CalibrationResult:
            del on_event
            timeouts.append(timeout)
            return CalibrationResult(CalibrationState.DEVICE_REPORTED_COMPLETE, ())

    monkeypatch.setattr(cli, "N100MagnetometerClient", FakeClient)

    assert cli.main(["calibrate", "COM7"]) == 0
    assert timeouts == [180]
