from importlib import resources

import fdilink


def test_package_exposes_version() -> None:
    assert fdilink.__version__ == "0.2.0"


def test_package_exposes_codec_facade() -> None:
    from fdilink import FDILinkCodec

    assert FDILinkCodec.decode(FDILinkCodec.build_frame(0x77, b"ok")).payload == b"ok"


def test_package_exposes_key_driver_api() -> None:
    assert fdilink.AsyncN100Reader is fdilink.AsyncIMUReader
    for name in (
        "AhrsSample",
        "AsyncStreamWriter",
        "ConnectionFactory",
        "EulerTransform",
        "FrameDecoder",
        "ImuSample",
        "N100MagnetometerClient",
    ):
        assert name in fdilink.__all__
        assert getattr(fdilink, name) is not None


def test_package_includes_py_typed_marker() -> None:
    assert resources.files("fdilink").joinpath("py.typed").is_file()
