"""Numerical modules on synthetic arrays with known properties (no files, no sensor).

Every random data set uses a fixed seed. Each tolerance is derived from the statistics of the
estimate and stated next to the assertion; ``docs/analysis.md`` repeats them.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from fdilink.analysis.allan import default_factors, overlapping_adev
from fdilink.analysis.heading import heading_drift
from fdilink.analysis.integrity import (
    Segment,
    clock_reset_rows,
    clock_reset_spans,
    estimate_period_s,
    gap_free_segments,
    interval_stats,
    longest_segment,
    sequence_integrity,
    split_at_invalid,
    stream_integrity,
)
from fdilink.analysis.noise import static_noise

SEED = 20261220
PERIOD_S = 0.01
RATE_HZ = 100


def timestamps_us(count: int, period_s: float = PERIOD_S, start_us: int = 1_000_000) -> np.ndarray:
    return start_us + np.arange(count, dtype=np.int64) * round(period_s * 1e6)


def no_host(count: int) -> np.ndarray:
    return np.full(count, np.nan)


# Allan deviation ---------------------------------------------------------------------------


def direct_avar_eq10(rate: np.ndarray, m: int) -> float:
    """NIST SP 1065 equation (10) for frequency data, with its inner sum written out."""

    count = rate.size
    total = 0.0
    for i in range(count - 2 * m + 1):
        inner = sum(rate[j + m] - rate[j] for j in range(i, i + m))
        total += inner * inner
    return total / (2 * m * m * (count - 2 * m + 1))


def test_overlapping_adev_matches_equation_10_written_out() -> None:
    rate = np.random.default_rng(SEED).normal(0.3, 1.0, 41)

    result = overlapping_adev(rate, 0.5, factors=list(range(1, 21)))

    expected = [math.sqrt(direct_avar_eq10(rate, m)) for m in range(1, 21)]
    np.testing.assert_allclose(result.adev, expected, rtol=1e-12)
    np.testing.assert_array_equal(result.taus_s, np.arange(1, 21) * 0.5)
    np.testing.assert_array_equal(result.terms, 41 + 1 - 2 * np.arange(1, 21))


def test_overlapping_adev_known_answer_for_an_alternating_rate() -> None:
    # y = 1, 0, 1, 0, ...: every first difference is +-1, so AVAR(tau0) = 1/2 exactly; averages
    # over two samples are all 1/2, so AVAR(2 tau0) = 0.
    rate = np.tile([1.0, 0.0], 20)

    result = overlapping_adev(rate, 1.0, factors=[1, 2])

    np.testing.assert_allclose(result.adev, [math.sqrt(0.5), 0.0], atol=1e-12)


def test_overlapping_adev_recovers_white_noise_density_at_one_second() -> None:
    density = 0.002  # rad/s/sqrt(Hz), synthetic
    samples = 200_000
    rate = np.random.default_rng(SEED).normal(0.05, density / math.sqrt(PERIOD_S), samples)

    result = overlapping_adev(rate, PERIOD_S)

    # White rate noise: ADEV(tau) = density / sqrt(tau). Tolerance: 3 x the simple relative
    # 1-sigma interval 1/sqrt(N), N = samples / m (NIST SP 1065, 5.3.1); at 1 s that is
    # 3 / sqrt(2000) = 6.7 %. The overlapping estimate is at least as good.
    at_one_second = result.at(1.0)
    assert at_one_second is not None
    assert at_one_second == pytest.approx(density, rel=3 / math.sqrt(samples / RATE_HZ))
    for tau, adev, sigma in zip(result.taus_s, result.adev, result.simple_sigma, strict=True):
        if sigma <= 0.1:
            assert adev == pytest.approx(density / math.sqrt(tau), rel=3 * sigma)


def test_default_factors_are_log_spaced_include_one_second_and_stop_at_a_tenth() -> None:
    factors = default_factors(10_000, PERIOD_S)

    assert factors[0] == 1
    assert 100 in factors
    # One tenth of the record (docs/analysis.md, ADR 0001), written out: 10 000 / 10.
    assert factors[-1] == 1000
    assert factors == sorted(set(factors))
    # 125 x 8 ms = 1 s is not on the log grid (which has 126) and is added.
    assert 125 in default_factors(10_000, 0.008)
    assert default_factors(3, PERIOD_S) == [1]
    assert default_factors(2, PERIOD_S) == []
    # No 1 s factor when the period does not divide 1 s: 125 x 7.99 ms is 0.99875 s.
    assert 125 not in default_factors(10_000, 0.00799)


@pytest.mark.parametrize(
    ("rate", "period", "factors", "message"),
    [
        (np.zeros((3, 2)), 0.01, None, "1-D"),
        (np.array([0.0, np.nan, 1.0]), 0.01, None, "finite"),
        (np.zeros(10), 0.0, None, "period_s"),
        (np.zeros(10), float("inf"), None, "period_s"),
        (np.zeros(10), 0.01, [5], "outside"),
        (np.zeros(10), 0.01, [0], "outside"),
    ],
)
def test_overlapping_adev_rejects_bad_input(
    rate: np.ndarray, period: float, factors: list[int] | None, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        overlapping_adev(rate, period, factors)


def test_adev_at_returns_none_for_a_tau_that_was_not_computed() -> None:
    result = overlapping_adev(np.arange(10.0), 0.1, factors=[1, 2])

    assert result.at(0.2) == pytest.approx(result.adev[1])
    assert result.at(0.3) is None


# Static noise and bias ---------------------------------------------------------------------


def test_static_noise_recovers_bias_and_density() -> None:
    bias = np.array([0.002, -0.001, 9.81])
    density = np.array([0.0015, 0.0015, 0.0008])
    samples = 100_000
    sigma = density / math.sqrt(PERIOD_S)
    values = bias + np.random.default_rng(SEED).normal(0.0, 1.0, (samples, 3)) * sigma

    result = static_noise(values, PERIOD_S)

    assert result is not None
    assert result.samples == samples
    for axis in range(3):
        # Mean of n samples: standard error sigma / sqrt(n); tolerance 4 standard errors.
        assert result.axes[axis].mean == pytest.approx(
            bias[axis], abs=4 * sigma[axis] / samples**0.5
        )
        # Sample std: relative standard error about 1 / sqrt(2 (n - 1)); tolerance 3 of them.
        relative = 3 / math.sqrt(2 * (samples - 1))
        assert result.axes[axis].std == pytest.approx(sigma[axis], rel=relative)
        assert result.axes[axis].density == pytest.approx(density[axis], rel=relative)


def test_static_noise_known_answer_uses_the_sample_standard_deviation() -> None:
    result = static_noise(np.array([[1.0, 5.0], [3.0, 5.0]]), 0.25)

    assert result is not None
    assert [axis.mean for axis in result.axes] == [2.0, 5.0]
    # Sample standard deviation (n - 1 in the denominator): sqrt(((1-2)^2 + (3-2)^2) / 1).
    assert result.axes[0].std == pytest.approx(math.sqrt(2.0))
    assert result.axes[0].density == pytest.approx(math.sqrt(2.0) * 0.5)
    assert result.axes[1].std == 0.0


def test_static_noise_needs_two_samples_and_a_2d_array() -> None:
    assert static_noise(np.zeros((1, 3)), PERIOD_S) is None
    with pytest.raises(ValueError, match="2-D"):
        static_noise(np.zeros(3), PERIOD_S)
    with pytest.raises(ValueError, match="period_s"):
        static_noise(np.zeros((3, 3)), 0.0)
    with pytest.raises(ValueError, match="period_s"):
        static_noise(np.zeros((3, 3)), math.inf)


# Integrity ---------------------------------------------------------------------------------


def test_stream_integrity_counts_a_set_number_of_dropped_frames_exactly() -> None:
    count = 10_000
    lost = [*range(100, 101), *range(2_000, 2_003), *range(7_000, 7_010)]
    keep = np.setdiff1d(np.arange(count), lost)
    times = timestamps_us(count)[keep]
    jitter = np.random.default_rng(SEED).uniform(-0.2, 0.2, keep.size) * PERIOD_S
    host = times / 1e6 + 0.003 + jitter

    result = stream_integrity(times, host)

    assert result.samples == count - 14
    assert result.missing_frames == 14
    assert result.expected_frames == count
    assert result.gaps == 3
    assert result.largest_gap_s == pytest.approx(11 * PERIOD_S)
    assert result.backward_steps == 0
    assert result.nominal_period_s == pytest.approx(PERIOD_S)
    assert result.period_source == "median device interval"
    assert result.longest_segment == Segment(2_000 - 1, 7_000 - 4)
    assert result.device_intervals is not None
    assert result.device_intervals.std_s == pytest.approx(0.0, abs=1e-12)
    assert result.host_intervals is not None
    # Host jitter: difference of two uniform(-0.2, 0.2) periods, std 0.4 / sqrt(6) periods.
    assert result.host_intervals.std_s == pytest.approx(0.4 / math.sqrt(6) * PERIOD_S, rel=0.05)


@pytest.mark.parametrize("given", [PERIOD_S, None])
def test_stream_integrity_rounds_jittered_gaps_to_whole_periods(given: float | None) -> None:
    # Intervals in periods: 1.49 is no gap; 1.6 and 2.4 lose one frame; 2.6 and 2.98 lose two.
    odd = [14_900, 16_000, 24_000, 26_000, 29_800]
    steps_us = [10_000] * 6
    for step in odd:
        steps_us += [step, *[10_000] * 6]
    times = np.concatenate(([1_000_000], 1_000_000 + np.cumsum(steps_us))).astype(np.int64)

    result = stream_integrity(times, no_host(times.size), nominal_period_s=given)

    assert result.nominal_period_s == pytest.approx(PERIOD_S)
    assert result.gaps == 4
    assert result.missing_frames == 1 + 1 + 2 + 2
    assert result.expected_frames == times.size + 6
    assert result.largest_gap_s == pytest.approx(0.0298)
    assert result.device_intervals is not None
    assert result.device_intervals.max_s == pytest.approx(0.0149)
    assert result.longest_segment == Segment(0, 14)


def test_split_at_invalid_leaves_out_invalid_samples_and_empty_pieces() -> None:
    valid = np.ones(12, dtype=bool)
    valid[[0, 1, 4, 5, 9]] = False

    pieces = split_at_invalid([Segment(0, 5), Segment(5, 10), Segment(10, 12)], valid)

    assert pieces == [Segment(2, 4), Segment(6, 9), Segment(10, 12)]
    assert split_at_invalid([], valid) == []


def test_interval_stats_known_answer_divides_by_n() -> None:
    result = interval_stats(np.array([1.0, 2.0, 3.0, 6.0]))

    assert result is not None
    assert (result.count, result.mean_s, result.min_s, result.max_s) == (4, 3.0, 1.0, 6.0)
    # Population standard deviation of the intervals themselves: sqrt((4 + 1 + 0 + 9) / 4).
    assert result.std_s == pytest.approx(math.sqrt(14 / 4))


def test_stream_integrity_with_every_interval_a_gap() -> None:
    # Every second frame lost; with the nominal rate given, each interval is a gap.
    times = timestamps_us(50, period_s=2 * PERIOD_S)

    result = stream_integrity(times, no_host(50), nominal_period_s=PERIOD_S)

    assert result.gaps == 49
    assert result.missing_frames == 49
    assert result.expected_frames == 99
    assert result.longest_segment.samples == 1
    assert result.period_source == "given"
    assert result.device_intervals is None
    # Without the given rate the median interval hides the loss: documented limit.
    assert stream_integrity(times, no_host(50)).missing_frames == 0


def test_stream_integrity_counts_backward_steps_and_breaks_segments_there() -> None:
    times = np.array([0, 10_000, 20_000, 15_000, 25_000, 35_000, 45_000, 45_000, 55_000])

    result = stream_integrity(times, no_host(times.size), nominal_period_s=PERIOD_S)

    assert result.backward_steps == 2
    assert result.missing_frames == 0
    assert result.longest_segment == Segment(3, 7)
    assert gap_free_segments(times, PERIOD_S) == [
        Segment(0, 3),
        Segment(3, 7),
        Segment(7, 9),
    ]


def test_stream_integrity_with_one_sample_or_none() -> None:
    single = stream_integrity(np.array([5]), np.array([0.1]))
    assert single.nominal_period_s is None
    assert single.period_source == "not available"
    assert single.expected_frames == 1
    assert single.longest_segment == Segment(0, 1)
    assert single.device_intervals is None and single.host_intervals is None

    empty = stream_integrity(np.array([], dtype=np.int64), np.array([]))
    assert empty.samples == 0
    assert empty.longest_segment == Segment(0, 0)
    assert gap_free_segments(np.array([], dtype=np.int64), PERIOD_S) == []


@pytest.mark.parametrize("period", [0.0, -0.01, math.inf, math.nan])
def test_stream_integrity_rejects_a_period_that_is_not_finite_and_positive(period: float) -> None:
    with pytest.raises(ValueError, match="finite, positive"):
        stream_integrity(timestamps_us(3), no_host(3), nominal_period_s=period)


def test_host_intervals_need_a_host_time_for_every_sample() -> None:
    host = np.array([0.0, np.nan, 0.02])

    assert stream_integrity(timestamps_us(3), host).host_intervals is None


def test_sequence_integrity_wraps_at_255_and_counts_repeats() -> None:
    sequence = np.array([253, 254, 255, 0, 1, 3, 3, 4, 250, 251])

    result = sequence_integrity(sequence)

    # 1 -> 3 loses one frame; 4 -> 250 loses 245; 3 -> 3 is a repeat. 255 -> 0 is no loss.
    assert result.frames == 10
    assert result.missing_frames == 1 + 245
    assert result.repeated == 1


def test_missing_frames_do_not_overflow_for_a_long_gap_at_a_short_period() -> None:
    times = np.array([0, 2**63 - 1], dtype=np.int64)

    result = stream_integrity(times, no_host(2), 1e-6)

    # One gap of 2^63 us at 1 us per frame; float64 seconds keep about 16 digits.
    assert result.missing_frames == pytest.approx(2**63, rel=1e-12)
    assert result.expected_frames == result.missing_frames + 2


@pytest.mark.parametrize("times", [[3000, 2000, 1000], [1000, 1000, 1000]])
def test_no_interval_statistics_without_a_positive_interval(times: list[int]) -> None:
    result = stream_integrity(np.array(times, dtype=np.int64), np.array([0.0, 0.1, 0.2]))

    assert result.backward_steps == 2
    assert result.device_intervals is None
    assert result.host_intervals is None


def test_clock_reset_rows_count_one_reset_seen_by_both_packet_types_once() -> None:
    def rows_of(*rows: int) -> np.ndarray:
        return np.array(rows, dtype=np.int64)

    # Rows 0 to 7: IMU on even rows, AHRS on odd rows; the clock restarts before row 4.
    imu = (rows_of(0, 2, 4, 6), rows_of(5000, 6000, 10, 1010))
    ahrs = (rows_of(1, 3, 5, 7), rows_of(5000, 6000, 10, 1010))
    assert clock_reset_rows([imu, ahrs]) == [4]
    # A second reset before row 6, and one packet type alone.
    twice = (rows_of(0, 2, 4, 6), rows_of(5000, 6000, 10, 5))
    assert clock_reset_rows([twice, (ahrs[0], rows_of(5000, 6000, 10, 5))]) == [4, 6]
    assert clock_reset_rows([imu, (rows_of(), rows_of())]) == [4]
    assert clock_reset_rows([(rows_of(0, 1), rows_of(7, 7))]) == []


@pytest.mark.parametrize(
    ("other", "span"),
    [
        ([(1, 20)], (0, 1)),
        ([(1, 5_000_100)], (1, 2)),
        ([(1, -1)], (0, 2)),
        ([(3, 40)], (0, 2)),
    ],
    ids=["after the reset", "before the reset", "no usable time", "later row"],
)
def test_a_row_of_the_other_type_shows_on_which_side_of_the_reset_it_is(
    other: list[tuple[int, int]], span: tuple[int, int]
) -> None:
    imu = (np.array([0, 2]), np.array([5_000_000, 30]))
    known = [(row, time) for row, time in other if time >= 0]
    ahrs = (
        np.array([row for row, _time in known], dtype=np.int64),
        np.array([time for _row, time in known], dtype=np.int64),
    )

    assert clock_reset_spans([imu, ahrs]) == [span]
    assert clock_reset_rows([ahrs, imu]) == [span[1]]


def test_a_clock_reset_is_placed_between_several_rows_of_the_other_type() -> None:
    big = 2**63 - 1
    imu = (np.array([0, 5]), np.array([big, 50]))
    ahrs = (np.array([1, 2, 3, 4]), np.array([big, big, 20, 40]))

    assert clock_reset_spans([imu, ahrs]) == [(2, 3)]


def test_sequence_integrity_leaves_out_the_step_across_a_clock_reset() -> None:
    sequence = np.array([99, 100, 0, 1, 3], dtype=np.int64)

    # 100 to 0 alone would read as 155 missing frames.
    assert sequence_integrity(sequence).missing_frames == 156
    result = sequence_integrity(sequence, [2])
    assert (result.missing_frames, result.repeated, result.clock_resets) == (1, 0, 1)
    assert result.frames == 5
    # If row 1 can be on either side, the step to it is not judged.
    assert sequence_integrity(sequence[1:], [1]).missing_frames == 1
    unclear = sequence_integrity(np.array([100, 0, 1], dtype=np.int64), [2], [1])
    assert (unclear.missing_frames, unclear.clock_resets) == (0, 1)


def test_helpers_on_edge_cases() -> None:
    assert interval_stats(np.array([])) is None
    assert estimate_period_s(np.array([3, 3, 2])) is None
    assert longest_segment([]) == Segment(0, 0)
    assert longest_segment([Segment(0, 2), Segment(2, 4)]) == Segment(0, 2)


# Heading drift -----------------------------------------------------------------------------


@pytest.mark.parametrize("start", [0.5, math.pi - 0.01])
def test_heading_drift_recovers_a_known_rate_also_across_plus_minus_pi(start: float) -> None:
    drift = 1e-4  # rad/s, synthetic
    noise = 0.002  # rad
    samples = 60_000
    time_s = np.arange(samples) * PERIOD_S
    heading = start + drift * time_s + np.random.default_rng(SEED).normal(0.0, noise, samples)
    wrapped = (heading + math.pi) % (2 * math.pi) - math.pi

    result = heading_drift(time_s, wrapped)

    assert result is not None
    # Least-squares slope: standard error noise / sqrt(sum (t - mean t)^2); tolerance 4 of them.
    centred = time_s - time_s.mean()
    standard_error = noise / math.sqrt(float(np.sum(centred * centred)))
    assert result.rate_rad_s == pytest.approx(drift, abs=4 * standard_error)
    assert result.rate_std_rad_s == pytest.approx(standard_error, rel=0.05)
    assert result.residual_std_rad == pytest.approx(noise, rel=0.05)
    assert result.duration_s == pytest.approx(time_s[-1])
    assert result.change_rad == pytest.approx(result.rate_rad_s * time_s[-1])


def test_heading_drift_known_answer() -> None:
    # Hand-computed: mean t 1.5, mean h 1, slope 2 / 5 = 0.4, residuals -0.4, 1.2, -1.2, 0.4,
    # residual variance 3.2 / (4 - 2) = 1.6, slope standard error sqrt(1.6 / 5).
    result = heading_drift(np.array([0.0, 1.0, 2.0, 3.0]), np.array([0.0, 2.0, 0.0, 2.0]))

    assert result is not None
    assert result.rate_rad_s == pytest.approx(0.4)
    assert result.residual_std_rad == pytest.approx(math.sqrt(1.6))
    assert result.rate_std_rad_s == pytest.approx(math.sqrt(1.6 / 5))
    assert result.change_rad == pytest.approx(1.2)


def test_heading_drift_needs_three_samples_and_a_time_span() -> None:
    assert heading_drift(np.array([0.0, 1.0]), np.array([0.0, 0.1])) is None
    assert heading_drift(np.zeros(4), np.arange(4.0)) is None
    with pytest.raises(ValueError, match="same length"):
        heading_drift(np.zeros(4), np.zeros(3))
