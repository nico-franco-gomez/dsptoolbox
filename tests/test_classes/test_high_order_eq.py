import numpy as np
import pytest
from scipy import signal, special

import dsptoolbox as dsp
from dsptoolbox.classes.high_order_eq import _elliptic_degree, _prototype


def _eq(eq_type):
    def design(order, frequency_hz, gain_db, fs_hz, q=2**-0.5, *args, **kwargs):
        return dsp.Filter.high_order_eq(
            eq_type, order, frequency_hz, gain_db, q, fs_hz, *args, **kwargs
        )

    return design


lowshelf = _eq(dsp.BiquadEqType.Lowshelf)
highshelf = _eq(dsp.BiquadEqType.Highshelf)
peaking = _eq(dsp.BiquadEqType.Peaking)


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


DESIGNS = {
    dsp.IirDesignMethod.Butterworth: {},
    dsp.IirDesignMethod.Bessel: {},
    dsp.IirDesignMethod.Chebyshev1: {"passband_ripple_db": 0.5},
    dsp.IirDesignMethod.Chebyshev2: {"stopband_ripple_db": 0.3},
    dsp.IirDesignMethod.Elliptic: {
        "passband_ripple_db": 0.5,
        "stopband_ripple_db": 0.3,
    },
}


class TestShelvingDesignsAndQ:
    @pytest.mark.parametrize("method", DESIGNS)
    @pytest.mark.parametrize("order", [1, 2, 3, 4, 5, 6])
    @pytest.mark.parametrize("q", [0.2, 2**-0.5, 3.0])
    @pytest.mark.parametrize("gain_db", [-12.0, 6.0])
    @pytest.mark.parametrize("frequency_hz", [50, 12_000])
    def test_gains_and_stability(self, method, order, q, gain_db, frequency_hz):
        ripple = DESIGNS[method]
        even, sign = order % 2 == 0, np.sign(gain_db)
        shelf = gain_db - sign * even * ripple.get("passband_ripple_db", 0.0)
        flat = sign * even * ripple.get("stopband_ripple_db", 0.0)
        points = [0.0, frequency_hz, 24_000]
        for design, expected in (
            (lowshelf, [shelf, gain_db / 2, flat]),
            (highshelf, [flat, gain_db / 2, shelf]),
        ):
            filt = design(order, frequency_hz, gain_db, 48_000, q, method, **ripple)
            assert filt.sos.shape == ((order + 1) // 2, 6)
            np.testing.assert_allclose(response_db(filt, points), expected, atol=1e-4)
            assert filt.is_stable
            assert filt.is_minimum_phase

    @pytest.mark.parametrize("method", DESIGNS)
    @pytest.mark.parametrize("order", [3, 4, 5])
    def test_plain_designs_stay_within_their_ripple(self, method, order):
        ripple = DESIGNS[method]
        f = np.geomspace(1, 24_000, 5_000)
        db = response_db(
            lowshelf(order, 500, 12.0, 48_000, 2**-0.5, method, **ripple), f
        )
        assert np.all((db > -1e-6) & (db < 12 + 1e-6))
        # one slope between the two ripples
        between = (db < 12 - ripple.get("passband_ripple_db", 0.0) - 1e-6) & (
            db > ripple.get("stopband_ripple_db", 0.0) + 1e-6
        )
        assert np.all(np.diff(np.flatnonzero(between)) == 1)
        assert np.all(np.diff(db[between]) < 0)

    @pytest.mark.parametrize("q", [0.1, 0.5, 2**-0.5, 4.0])
    @pytest.mark.parametrize("gain_db", [-12.0, 6.0])
    def test_second_order_is_the_biquad_with_the_same_q(self, q, gain_db):
        f = np.geomspace(20, 20_000, 100)
        for design, eq_type in (
            (lowshelf, dsp.BiquadEqType.Lowshelf),
            (highshelf, dsp.BiquadEqType.Highshelf),
        ):
            biquad = dsp.Filter.biquad(eq_type, 3_000, gain_db, q, 48_000)
            np.testing.assert_allclose(
                response(design(2, 3_000, gain_db, 48_000, q), f),
                biquad.get_transfer_function(f),
                rtol=1e-9,
            )

    def test_butterworth_is_a_cascade_of_biquads(self):
        # q only acts on the section with the highest quality factor
        f, q = np.geomspace(20, 20_000, 100), 2.0
        section_q = 1 / (2 * np.sin(np.pi * np.array([1, 3, 5]) / 12))
        section_q[0] *= q * np.sqrt(2)
        expected = np.prod(
            [
                dsp.Filter.biquad(
                    dsp.BiquadEqType.Lowshelf, 800, 3.0, k, 48_000
                ).get_transfer_function(f)
                for k in section_q
            ],
            axis=0,
        )
        np.testing.assert_allclose(
            response(lowshelf(6, 800, 9.0, 48_000, q), f), expected, rtol=1e-8
        )

    @pytest.mark.parametrize("order", [2, 3, 4, 8, 16])
    def test_overshoot_hardly_depends_on_the_order(self, order):
        f = np.geomspace(20, 20_000, 5_000)
        db = response_db(lowshelf(order, 1_000, 12.0, 48_000, 2.0), f)
        assert 3.9 < db.max() - 12 < 4.7
        assert 3.9 < -db.min() < 4.7

    @pytest.mark.parametrize("method", DESIGNS)
    def test_cut_is_inverse(self, method):
        f = np.geomspace(20, 20_000, 200)
        for order in (3, 4):
            boost, cut = (
                highshelf(order, 700, g, 48_000, 1.5, method, **DESIGNS[method])
                for g in (9.0, -9.0)
            )
            np.testing.assert_allclose(
                response(boost, f) * response(cut, f), 1, rtol=1e-8
            )

    @pytest.mark.parametrize("design", [lowshelf, highshelf])
    def test_invalid_input(self, design):
        method = dsp.IirDesignMethod
        for q in (0.0, -1.0, np.nan, np.inf):
            with pytest.raises(ValueError, match="q must"):
                design(4, 100, 6.0, 48_000, q)
        with pytest.raises(TypeError):
            design(4, 100, 6.0, 48_000, 1.0, "bessel")
        with pytest.raises(ValueError, match="passband_ripple_db is required"):
            design(4, 100, 6.0, 48_000, 1.0, method.Chebyshev1)
        with pytest.raises(ValueError, match="stopband_ripple_db is required"):
            design(4, 100, 6.0, 48_000, 1.0, method.Elliptic, 0.5)
        with pytest.raises(ValueError, match="passband_ripple_db is only used"):
            design(4, 100, 6.0, 48_000, 1.0, method.Chebyshev2, 0.5, 0.5)
        for ripple_db in (0.0, 3.0, -1.0, np.nan):
            with pytest.raises(ValueError, match="passband_ripple_db must"):
                design(4, 100, -6.0, 48_000, 1.0, method.Chebyshev1, ripple_db)

    def test_warns_when_too_steep(self):
        with pytest.warns(UserWarning, match="too steep"):
            highshelf(
                8, 20, 24.0, 48_000, 40.0, dsp.IirDesignMethod.Elliptic, 10.8, 10.8
            )

    @pytest.mark.parametrize("method", DESIGNS)
    def test_zero_gain(self, method):
        filt = lowshelf(4, 100, 0.0, 48_000, 2.0, method, **DESIGNS[method])
        np.testing.assert_array_equal(response(filt, [50.0, 1_000.0]), 1)


class TestHighOrderPeakingFilterCuts:
    @pytest.mark.parametrize("order", [1, 2, 3, 6])
    def test_cut_is_inverse(self, order):
        f = np.geomspace(20, 20_000, 200)
        boost = peaking(order, 1_000, 9.0, 48_000, 2.0)
        cut = peaking(order, 1_000, -9.0, 48_000, 2.0)
        np.testing.assert_allclose(response(boost, f) * response(cut, f), 1, rtol=1e-9)
        np.testing.assert_allclose(response_db(cut, [1_000.0]), -9.0, atol=1e-9)
        assert cut.is_stable

    def test_zero_gain(self):
        filt = peaking(3, 1_000, 0.0, 48_000, 2.0)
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
        filt = peaking(order, frequency_hz, gain_db, fs_hz, q)
        np.testing.assert_allclose(
            response_db(filt, [0.0, frequency_hz, fs_hz / 2]),
            [0.0, gain_db, 0.0],
            atol=1e-9,
        )


class TestHighOrderPeakingFilter:
    @pytest.mark.parametrize(
        ("design_method", "passband_ripple_db", "stopband_ripple_db"),
        [
            (dsp.IirDesignMethod.Bessel, None, None),
            (dsp.IirDesignMethod.Butterworth, None, None),
            (dsp.IirDesignMethod.Chebyshev1, 0.5, None),
            (dsp.IirDesignMethod.Chebyshev2, None, 0.2),
            (dsp.IirDesignMethod.Elliptic, 0.5, 0.2),
        ],
    )
    def test_peaking_designs(
        self, design_method, passband_ripple_db, stopband_ripple_db
    ):
        sampling_rate_hz = 48_000
        frequency_hz = 1_000
        gain_db = 12.0
        filt = dsp.Filter.high_order_eq(
            eq_type=dsp.BiquadEqType.Peaking,
            order=3,
            frequency_hz=frequency_hz,
            q=np.sqrt(2),
            gain_db=gain_db,
            sampling_rate_hz=sampling_rate_hz,
            filter_design_method=design_method,
            passband_ripple_db=passband_ripple_db,
            stopband_ripple_db=stopband_ripple_db,
        )

        assert isinstance(filt, dsp.Filter)
        assert filt.sampling_rate_hz == sampling_rate_hz
        assert filt.sos.shape == (3, 6)
        response = signal.sosfreqz(filt.sos, worN=[frequency_hz], fs=sampling_rate_hz)[
            1
        ]
        np.testing.assert_allclose(
            20 * np.log10(np.abs(response[0])), gain_db, atol=1e-6
        )
        warped_center = np.tan(np.pi * frequency_hz / sampling_rate_hz)
        inverse_double_q = 1 / (2 * np.sqrt(2))
        warped_lower_edge = warped_center / (
            np.hypot(1.0, inverse_double_q) + inverse_double_q
        )
        lower_edge_hz = np.arctan(warped_lower_edge) * sampling_rate_hz / np.pi
        edge_response = signal.sosfreqz(
            filt.sos, worN=[lower_edge_hz], fs=sampling_rate_hz
        )[1]
        np.testing.assert_allclose(
            20 * np.log10(np.abs(edge_response[0])), gain_db / 2, atol=1e-6
        )

    def test_peaking_requires_stopband_ripple(self):
        with pytest.raises(ValueError, match="stopband_ripple_db is required"):
            dsp.Filter.high_order_eq(
                eq_type=dsp.BiquadEqType.Peaking,
                order=3,
                frequency_hz=1_000,
                q=np.sqrt(2),
                gain_db=12.0,
                sampling_rate_hz=48_000,
                filter_design_method=dsp.IirDesignMethod.Elliptic,
                passband_ripple_db=0.5,
            )

    @pytest.mark.parametrize(
        ("frequency_hz", "q", "gain_db"),
        [
            (1_000, 0.7, 6.0),
            (10_000, np.sqrt(2), 12.0),
            (18_000, 2.5, 18.0),
        ],
    )
    def test_q_matches_peaking_biquad_definition(self, frequency_hz, q, gain_db):
        sampling_rate_hz = 48_000
        higher_order_filter = dsp.Filter.high_order_eq(
            eq_type=dsp.BiquadEqType.Peaking,
            order=1,
            frequency_hz=frequency_hz,
            q=q,
            gain_db=gain_db,
            sampling_rate_hz=sampling_rate_hz,
            filter_design_method=dsp.IirDesignMethod.Butterworth,
        )
        biquad_filter = dsp.Filter.biquad(
            dsp.BiquadEqType.Peaking,
            frequency_hz,
            gain_db,
            q,
            sampling_rate_hz,
        )
        frequencies_hz = np.geomspace(20, sampling_rate_hz / 2 - 1, 1024)
        higher_order_response = signal.sosfreqz(
            higher_order_filter.sos, worN=frequencies_hz, fs=sampling_rate_hz
        )[1]
        biquad_response = signal.freqz(
            *biquad_filter.ba,
            worN=2 * np.pi * frequencies_hz / sampling_rate_hz,
        )[1]
        np.testing.assert_allclose(
            higher_order_response, biquad_response, rtol=1e-10, atol=1e-10
        )

    @pytest.mark.parametrize("order", [2, 3, 6, 8, 9])
    @pytest.mark.parametrize("stopband_ripple_db", [0.1, 1.0, 3.0])
    def test_elliptic_levels(self, order, stopband_ripple_db):
        """The peak ripples between half and the full gain, and the rest up to the
        stopband ripple, also with the steepest slopes."""
        # analog prototype: these slopes are too steep for coefficients
        zeros, poles, gain = _prototype(
            dsp.IirDesignMethod.Elliptic, order, 12.0, 6.0, stopband_ripple_db
        )
        w = 1j * np.concatenate([[0.0], np.geomspace(1e-2, 1e2, 20_000)])[:, None]
        db = 20 * np.log10(gain * np.abs(np.prod((w - zeros) / (w - poles), axis=1)))
        inside = np.abs(w[:, 0]) < 1
        assert np.min(db[inside]) == pytest.approx(6.0, abs=2e-2)
        assert np.max(db[inside]) == pytest.approx(12.0, abs=2e-2)
        assert np.min(db) == pytest.approx(0.0, abs=2e-2)
        end = stopband_ripple_db if order % 2 == 0 else 0.0
        assert db[-1] == pytest.approx(end, abs=2e-2)


class TestHighOrderEqTypes:
    @pytest.mark.parametrize(
        "eq_type",
        [
            t
            for t in dsp.BiquadEqType
            if t
            not in (
                dsp.BiquadEqType.Peaking,
                dsp.BiquadEqType.Lowshelf,
                dsp.BiquadEqType.Highshelf,
            )
        ],
    )
    def test_other_types_are_refused(self, eq_type):
        with pytest.raises(ValueError, match="not supported"):
            dsp.Filter.high_order_eq(eq_type, 4, 1_000, 6.0, 1.0, 48_000)

    @pytest.mark.parametrize("order", [2, 3])
    def test_peak_with_ripple(self, order):
        filt = peaking(
            order, 1_000, 12.0, 48_000, 2.0, dsp.IirDesignMethod.Elliptic, 0.5, 0.3
        )
        db = response_db(filt, np.geomspace(20, 23_000, 20_000))
        even = order == 2
        assert np.max(db) == pytest.approx(12.0, abs=1e-3)
        assert response_db(filt, [1_000.0])[0] == pytest.approx(12 - even * 0.5)
        assert response_db(filt, [0.0])[0] == pytest.approx(even * 0.3, abs=1e-6)
        band = np.flatnonzero(db > 6)
        assert np.all(np.diff(band) == 1)

    @pytest.mark.parametrize("order", [1, 2, 5, 12, 16])
    @pytest.mark.parametrize("complementary_parameter", [1e-8, 1e-2, 0.5, 0.8])
    def test_elliptic_degree_equation(self, order, complementary_parameter):
        parameter, complement = _elliptic_degree(order, complementary_parameter)
        assert parameter + complement == pytest.approx(1.0)

        def ratio(m, m1):
            # each complete integral from the parameter that is exact
            k = special.ellipkm1(m1) if m > 0.5 else special.ellipk(m)
            k1 = special.ellipkm1(m) if m < 0.5 else special.ellipk(m1)
            return k1 / k

        expected = ratio(complementary_parameter, 1 - complementary_parameter)
        assert order * ratio(parameter, complement) == pytest.approx(expected)
