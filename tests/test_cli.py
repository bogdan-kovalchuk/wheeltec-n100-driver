from __future__ import annotations

from collections.abc import AsyncIterator, Callable

import pytest

from fdilink import (
    AhrsSample,
    CalibrationEvent,
    CalibrationResult,
    CalibrationState,
    EulerAngles,
    ImuSample,
    N100TransportError,
    Quaternion,
    Vector3,
    __version__,
    cli,
)


def imu_sample(sequence: int) -> ImuSample:
    vector = Vector3(1.0, 2.0, 3.0)
    return ImuSample(vector, vector, vector, 20.0, 101_325.0, 21.0, 123, sequence)


def test_monitor_uses_options_prints_samples_and_stops_at_count(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    settings: list[tuple[str, int]] = []

    class FakeReader:
        def __init__(self, port: str, baudrate: int) -> None:
            settings.append((port, baudrate))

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
        def __init__(self, _port: str, _baudrate: int) -> None:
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
