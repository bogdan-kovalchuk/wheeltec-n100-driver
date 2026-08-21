import fdilink


def test_package_exposes_version() -> None:
    assert fdilink.__version__ == "0.1.0"


def test_package_exposes_codec_facade() -> None:
    from fdilink import FDILinkCodec

    assert FDILinkCodec.decode(FDILinkCodec.build_frame(0x77, b"ok")).payload == b"ok"
