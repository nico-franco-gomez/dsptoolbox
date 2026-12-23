import numpy as np
import pytest

import dsptoolbox as dsp

lowshelf = dsp.filterbanks.get_lowshelf_filter_high_order
highshelf = dsp.filterbanks.get_highshelf_filter_high_order


def response(filt, frequencies_hz):
    """Response from the sections, with z**-1 at DC and Nyquist exact."""
    frequencies_hz = np.asarray(frequencies_hz, dtype=float)
    z = np.exp(-2j * np.pi * frequencies_hz / filt.sampling_rate_hz)
    z[frequencies_hz == filt.sampling_rate_hz / 2] = -1.0
    h = np.ones(len(z), dtype=complex)
    for b0, b1, b2, a0, a1, a2 in filt.sos:
        h *= (b0 + b1 * z + b2 * z**2) / (a0 + a1 * z + a2 * z**2)
    return h


def response_db(filt, frequencies_hz):
    return 20 * np.log10(np.abs(response(filt, frequencies_hz)))


class TestHighOrderShelvingFilters:
    @pytest.mark.parametrize("order", [1, 2, 3, 4, 7, 8, 11, 12, 16])
    @pytest.mark.parametrize("gain_db", [-24.0, -3.0, 0.5, 12.0, 40.0])
    @pytest.mark.parametrize(
        ("frequency_hz", "fs_hz"),
        [(20, 192_000), (20, 44_100), (1_000, 48_000), (20_000, 48_000)],
    )
    def test_gains_and_stability(self, order, gain_db, frequency_hz, fs_hz):
        points = [0.0, frequency_hz, fs_hz / 2]
        for design, expected in (
            (lowshelf, [gain_db, gain_db / 2, 0.0]),
            (highshelf, [0.0, gain_db / 2, gain_db]),
        ):
            filt = design(order, frequency_hz, gain_db, fs_hz)
            assert isinstance(filt, dsp.Filter)
            assert filt.sos.shape == ((order + 1) // 2, 6)
            np.testing.assert_allclose(response_db(filt, points), expected, atol=1e-6)
            assert filt.is_stable
            assert filt.is_minimum_phase

    @pytest.mark.parametrize("order", [1, 2, 5, 12])
    @pytest.mark.parametrize("design", [lowshelf, highshelf])
    def test_monotonic_and_cut_is_inverse(self, order, design):
        f = np.geomspace(1, 24_000, 500)
        boost = design(order, 500, 15.0, 48_000)
        cut = design(order, 500, -15.0, 48_000)
        np.testing.assert_allclose(response(boost, f) * response(cut, f), 1, rtol=1e-8)
        steps = np.diff(response_db(boost, f))
        assert np.all((steps if design is highshelf else -steps) > -1e-8)

    @pytest.mark.parametrize(
        ("design", "eq_type"),
        [
            (lowshelf, dsp.BiquadEqType.Lowshelf),
            (highshelf, dsp.BiquadEqType.Highshelf),
        ],
    )
    @pytest.mark.parametrize("gain_db", [-12.0, 6.0])
    def test_second_order_is_the_biquad(self, design, eq_type, gain_db):
        b, a = dsp.Filter.biquad(eq_type, 3_000, gain_db, 2**-0.5, 48_000).ba
        np.testing.assert_allclose(
            design(2, 3_000, gain_db, 48_000).sos[0], np.r_[b, a] / a[0], atol=1e-12
        )

    def test_matches_analog_magnitude(self):
        # |H|^2 = (w^2N + G) / (w^2N + 1 / G) for the prewarped frequency w
        order, gain = 6, 10 ** (18 / 20)
        f = np.geomspace(20, 20_000, 200)
        w = np.tan(np.pi * f / 48_000) / np.tan(np.pi * 400 / 48_000)
        expected = 10 * np.log10(
            (w ** (2 * order) + gain) / (w ** (2 * order) + 1 / gain)
        )
        np.testing.assert_allclose(
            response_db(lowshelf(order, 400, 18.0, 48_000), f), expected, atol=1e-8
        )

    @pytest.mark.parametrize("design", [lowshelf, highshelf])
    def test_zero_gain_and_invalid_input(self, design):
        f = np.geomspace(20, 20_000, 20)
        np.testing.assert_array_equal(response(design(5, 100, 0.0, 48_000), f), 1)
        for args in (
            (0, 100, 3.0, 48_000),
            (2.0, 100, 3.0, 48_000),
            (2, 0, 3.0, 48_000),
            (2, 24_000, 3.0, 48_000),
            (2, 100, np.nan, 48_000),
        ):
            with pytest.raises(ValueError):
                design(*args)


class TestHighOrderPeakingFilterCuts:
    @pytest.mark.parametrize("order", [1, 2, 3, 6])
    def test_cut_is_inverse(self, order):
        f = np.geomspace(20, 20_000, 200)
        design = dsp.filterbanks.get_peaking_filter_high_order
        boost = design(order, 1_000, 2.0, 9.0, 48_000)
        cut = design(order, 1_000, 2.0, -9.0, 48_000)
        np.testing.assert_allclose(response(boost, f) * response(cut, f), 1, rtol=1e-9)
        np.testing.assert_allclose(response_db(cut, [1_000.0]), -9.0, atol=1e-9)
        assert cut.is_stable

    def test_zero_gain(self):
        filt = dsp.filterbanks.get_peaking_filter_high_order(3, 1_000, 2.0, 0.0, 48_000)
        np.testing.assert_array_equal(response(filt, [100.0, 1_000.0]), 1)

    @pytest.mark.parametrize(
        ("order", "frequency_hz", "q", "gain_db", "fs_hz"),
        [
            (1, 1_000, 0.71, 40.0, 44_100),
            (3, 10_000, 0.5, 0.1, 44_100),
            (5, 10_000, 0.5, 3.0, 48_000),
            (3, 10_000, 0.71, 20.0, 48_000),
        ],
    )
    def test_broad_filters_with_nearly_double_roots(
        self, order, frequency_hz, q, gain_db, fs_hz
    ):
        filt = dsp.filterbanks.get_peaking_filter_high_order(
            order, frequency_hz, q, gain_db, fs_hz
        )
        np.testing.assert_allclose(
            response_db(filt, [0.0, frequency_hz, fs_hz / 2]),
            [0.0, gain_db, 0.0],
            atol=1e-9,
        )
