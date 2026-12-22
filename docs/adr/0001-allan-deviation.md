# ADR 0001: Overlapping Allan deviation in the package, AllanTools as cross-check only

Date: 2026-12-20. Status: accepted.

## Context

`fdilink analyze` reports the Allan deviation of the gyroscope and accelerometer axes. The
options were the maintained library AllanTools or a short implementation of the overlapping
estimator in this package.

## Method

NIST SP 1065 (W. J. Riley, D. A. Howe, *Handbook of Frequency Stability Analysis*, 2008,
https://www.nist.gov/publications/handbook-frequency-stability-analysis, PDF read 2026-12-20)
gives the fully overlapping Allan variance in section 5.2.4, page 16, for frequency data as
equation (10) and for phase data as equation (11):

    AVAR(tau) = 1 / (2 (N - 2m) tau^2) * sum_{i=1}^{N-2m} (x_{i+2m} - 2 x_{i+m} + x_i)^2,
    tau = m * tau0.

The package integrates the rate samples (`x_0 = 0`, `x_k = tau0 * (y_1 + ... + y_k)`, after
removing the mean, which changes no second difference) and applies equation (11) with NumPy.
`tests/test_analysis_numerics.py` checks it against equation (10) written out term by term
(relative 1e-12) and against a hand-computed case. The white-noise relation used to read a
noise density at 1 s comes from the same handbook: section 5.1 (page 9) gives white FM noise the
slope mu = -1, sigma(tau) proportional to tau^(mu/2), and section 5.2.2 (page 15) says the Allan
variance equals the ordinary variance for white FM noise; see `docs/analysis.md`.

## AllanTools

Checked 2026-12-20:

- Repository https://github.com/aewallin/allantools: LGPL v3 or later (README); 3 open pull
  requests on its pull-requests page (read 2026-12-20); 14 open issues on the repository page
  (served from a cached copy dated 2026-10-23; the issues page could not be read on 2026-12-20).
- PyPI: latest release 2024.6, uploaded 2024-07-04; licence field "GNU LESSER GENERAL PUBLIC
  LICENSE Version 3"; `requires_dist`: matplotlib, numpy, numpydoc, pytest, scipy>=1.6.0.
- Source of 2024.6 (`allantools/allantools.py`, installed from PyPI): `frequency2phase`
  removes the mean, integrates with `cumsum` and inserts a leading 0; `calc_adev_phase` cites
  NIST SP 1065 equations (7) and (11), page 16, with stride 1 for the overlapping estimator.

## Comparison

`tools/compare_allantools.py`, run 2026-12-22 on Windows 11 (AMD Ryzen 9 8940HX), Python 3.13.15,
NumPy 2.5.5, SciPy 1.18.1 and AllanTools 2024.6: 360 000 synthetic white-noise samples at 100 Hz,
density 0.002 per square-root hertz, seed 20261220, 16 averaging times from 0.01 s to 1000 s. The
complete output of the second of two runs:

```text
samples 360000, own 0.059 s, AllanTools 0.056 s
tau_s     own_adev      allantools    rel_diff  terms  white_model
     0.01 1.999677e-02 1.999677e-02 1.7e-16 359999 2.000000e-02
     0.02 1.416427e-02 1.416427e-02 0.0e+00 359997 1.414214e-02
     0.05 8.931985e-03 8.931985e-03 0.0e+00 359991 8.944272e-03
     0.10 6.326185e-03 6.326185e-03 0.0e+00 359981 6.324555e-03
     0.20 4.478383e-03 4.478383e-03 0.0e+00 359961 4.472136e-03
     0.50 2.815526e-03 2.815526e-03 0.0e+00 359901 2.828427e-03
     1.00 2.003886e-03 2.003886e-03 0.0e+00 359801 2.000000e-03
     2.00 1.442511e-03 1.442511e-03 0.0e+00 359601 1.414214e-03
     5.00 8.768987e-04 8.768987e-04 0.0e+00 359001 8.944272e-04
    10.00 6.439844e-04 6.439844e-04 0.0e+00 358001 6.324555e-04
    20.00 4.499678e-04 4.499678e-04 1.2e-16 356001 4.472136e-04
    50.00 2.944405e-04 2.944405e-04 0.0e+00 350001 2.828427e-04
   100.00 1.957313e-04 1.957313e-04 0.0e+00 340001 2.000000e-04
   200.00 1.256111e-04 1.256111e-04 0.0e+00 320001 1.414214e-04
   500.00 7.107051e-05 7.107051e-05 0.0e+00 260001 8.944272e-05
  1000.00 4.465470e-05 4.465470e-05 0.0e+00 160001 6.324555e-05
same taus: True
same term counts: True
largest relative difference: 1.74e-16
```

The first run printed the same table and 0.061 s against 0.063 s. Each time is one call on synthetic
data on this computer, so it shows only that the two are about equally fast. The value at 1000 s
lies outside the default grid of the report, which stops at one tenth of the segment
(`MIN_AVERAGES` in `allan.py`).

## Decision

Keep the own estimator (about 30 lines with validation) and do not depend on AllanTools.

- The results are the same to rounding, so AllanTools adds no accuracy for this use.
- AllanTools is LGPL-3.0; this package is MIT. Using it as an optional dependency is allowed, but
  it would be the only copyleft dependency and needs a note for redistributors.
- It declares matplotlib, numpydoc, pytest and SciPy as install requirements, which would put a
  test framework and SciPy into the `analysis` extra.
- Its last release is from July 2024.

Rejected alternative: AllanTools `oadev` as the estimator. It would be the better choice if the
report needed its other estimators (modified, total, Theo1) or its confidence intervals; this
report uses only the overlapping Allan deviation and the simple 1-sigma interval of NIST SP 1065
section 5.3.1. AllanTools stays useful as an independent cross-check, which
`tools/compare_allantools.py` keeps runnable.
