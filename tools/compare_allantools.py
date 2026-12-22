"""Compare this package's overlapping Allan deviation with AllanTools on synthetic data.

Used once for docs/adr/0001-allan-deviation.md. AllanTools is not a dependency of this
package; install it in a separate environment together with this package and the analysis
extra, then run from the repository root:

    python -m pip install ".[analysis]" allantools==2024.6
    python tools/compare_allantools.py

The data are synthetic white noise with a fixed seed.
"""

from __future__ import annotations

import math
import time

import allantools  # type: ignore[import-not-found]
import numpy as np

from fdilink.analysis.allan import overlapping_adev

SEED = 20261220
RATE_HZ = 100.0
DENSITY = 0.002  # synthetic rate noise density, units per square-root hertz
SAMPLES = 360_000
FACTORS = [1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000]


def main() -> int:
    period = 1.0 / RATE_HZ
    rate = np.random.default_rng(SEED).normal(0.01, DENSITY / math.sqrt(period), SAMPLES)
    start = time.perf_counter()
    own = overlapping_adev(rate, period, FACTORS)
    own_s = time.perf_counter() - start
    start = time.perf_counter()
    taus, adev, _error, terms = allantools.oadev(
        rate, rate=RATE_HZ, data_type="freq", taus=np.array(FACTORS) * period
    )
    other_s = time.perf_counter() - start
    print(f"samples {SAMPLES}, own {own_s:.3f} s, AllanTools {other_s:.3f} s")
    print("tau_s     own_adev      allantools    rel_diff  terms  white_model")
    for tau, mine, theirs, count in zip(own.taus_s, own.adev, adev, own.terms, strict=True):
        model = DENSITY / math.sqrt(tau)
        print(
            f"{tau:9.2f} {mine:.6e} {theirs:.6e} {abs(mine - theirs) / theirs:.1e} "
            f"{count} {model:.6e}"
        )
    print("same taus:", bool(np.allclose(taus, own.taus_s)))
    print("same term counts:", bool(np.array_equal(terms, own.terms)))
    print(f"largest relative difference: {np.max(np.abs(own.adev - adev) / adev):.2e}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
