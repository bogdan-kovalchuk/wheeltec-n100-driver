# Test fixtures

`n100_synthetic_stream.bin` is synthetic. It was written by `generate_fixture.py` with the codec of
this package and was not captured from a sensor. It holds 678 bytes: eight valid frames (five IMU,
three AHRS) and these damaged parts:

- noise at the start, and noise with a start byte `0xFC` that fails the header CRC8;
- an IMU frame whose damaged payload byte is `0xFC` (rejected by the payload CRC16, then its inner
  start byte by the header CRC8), followed by a stray `0xFC` directly before the next valid frame;
- an AHRS frame cut to 20 bytes, and an AHRS frame with a wrong end marker (both rejected by the
  end-marker check);
- plain noise, and an AHRS frame cut by the end of the stream (30 bytes left in the decoder).

Regenerate it from the repository root with the package installed:

```bash
python tests/fixtures/generate_fixture.py
```

`n100_synthetic_stream.decode.txt` is the exact output of
`fdilink decode tests/fixtures/n100_synthetic_stream.bin`; the README shows the same text.

`tests/test_fixture.py` checks that the generator reproduces the committed file byte for byte and
that the stream decoder finds the expected frames, rejected candidates (by reason), discarded
bytes and buffered bytes. `tests/test_cli.py` compares the decode output with the expected file.
