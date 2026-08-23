from __future__ import annotations

from collections.abc import AsyncIterator, Callable
from typing import Self

import pytest

from fdilink import (
    CalibrationEvent,
    CalibrationResult,
    CalibrationState,
    ImuSample,
    N100TransportError,
    Vector3,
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

        async def __aenter__(self) -> Self:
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
