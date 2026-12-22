# ADR 0002: NumPy and matplotlib behind an optional extra; CSV, not Parquet; Hypothesis for tests

Date: 2026-12-20. Status: accepted.

## Context

The package offers recording and a data-quality report. The driver must stay light: importing
`fdilink` and running `fdilink --help` must not need any numerical library.

## Decisions

1. **Recording uses only the standard library** (`csv`, `asyncio`). `fdilink record` and
   `fdilink decode --csv` work after a plain `pip install`. A test starts a fresh interpreter,
   imports `fdilink`, `fdilink.cli`, `fdilink.capture` and `fdilink.record`, and checks that
   neither NumPy nor matplotlib was loaded.
2. **Analysis uses NumPy and matplotlib**, declared in the optional extra `analysis` and imported
   only by `fdilink.analysis`. `fdilink analyze` without the extra exits with status 1 and says
   how to install it (tested).
3. **Plots use matplotlib's object API** (`matplotlib.figure.Figure`, saved as PNG with the Agg
   renderer) and no `pyplot`, so no global figure state and no display backend are involved. The
   PNG text chunk with the software version is left out, and a test checks that two runs give
   byte-identical files.
4. **No Parquet.** The capture format is CSV with a commented header. A Parquet writer (pyarrow)
   would be a large binary dependency for recording, which must stay standard-library only, and
   CSV can be read by any tool. Parquet is not offered.
5. **Hypothesis** is a development dependency for property tests of the codec (round trip of
   build and parse; the stream decoder on random chunking of valid streams with noise between
   frames; byte accounting on arbitrary input).

## Packages checked on PyPI (JSON API, read 2026-12-20)

| Package | Latest | Uploaded | Requires Python | Licence | Last release for Python 3.10 |
| --- | --- | --- | --- | --- | --- |
| numpy | 2.5.5 | 2026-11-15 | >=3.12 | BSD-3-Clause AND 0BSD AND MIT AND Zlib AND CC0-1.0 | 2.2.6 (2025-05-17) |
| matplotlib | 3.11.2 | 2026-09-11 | >=3.11 | Python Software Foundation License (classifier) | 3.10.9 (2026-04-24) |
| hypothesis | 6.177.1 | 2026-12-17 | >=3.11 | MPL-2.0 | 6.168.5 (2026-10-05) |
| pyarrow | 26.0.1 | 2026-11-03 | >=3.11 | Apache-2.0 | not checked (not used) |

The package supports Python 3.10, which the newest releases of all three no longer do. The lower
bounds of the `analysis` extra are set to the newest line that still installs on Python 3.10:
`numpy>=2.2`, `matplotlib>=3.10`. pip then picks the newest release that supports the running
interpreter. The `dev` extra pins every development tool, NumPy and matplotlib to one version per
Python version (PyPI read 2026-12-22, Hypothesis 6.177.3), and the CI job pins pip, so a run of the
same revision uses the same direct tools; new versions are taken by editing `pyproject.toml`. The
checks of 2026-12-20 were run with
NumPy 2.5.5, matplotlib 3.11.2 and Hypothesis 6.177.1 on Python 3.13, and with the versions the
same install resolved on Python 3.10.20: NumPy 2.2.6, matplotlib 3.10.9, Hypothesis 6.168.5. All three licences
allow use from an MIT project.

## Rejected alternatives

- pandas for loading the CSV: a large dependency for reading one known column layout; the loader
  reads columns into `array` buffers and converts them to NumPy arrays.
- SciPy for the least-squares line and the Allan deviation: NumPy is enough for both.
- Recording with NumPy buffers: would make the extra necessary for recording.
