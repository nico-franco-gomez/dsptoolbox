import numpy as np
import pytest
from scipy import signal

import dsptoolbox as dsp


class TestHighOrderPeakingFilter:
    @pytest.mark.parametrize(
        ("design_method", "stopband_ripple_db"),
        [
            (dsp.IirDesignMethod.Bessel, None),
            (dsp.IirDesignMethod.Butterworth, None),
            (dsp.IirDesignMethod.Chebyshev1, None),
            (dsp.IirDesignMethod.Chebyshev2, 0.2),
            (dsp.IirDesignMethod.Elliptic, 0.2),
        ],
    )
    def test_get_peaking_filter_high_order_designs(
        self, design_method, stopband_ripple_db
    ):
        sampling_rate_hz = 48_000
        frequency_hz = 1_000
        gain_db = 12.0
        filt = dsp.filterbanks.get_peaking_filter_high_order(
            order=3,
            frequency_hz=frequency_hz,
            q=np.sqrt(2),
            gain_db=gain_db,
            sampling_rate_hz=sampling_rate_hz,
            filter_design_method=design_method,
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

    def test_get_peaking_filter_high_order_requires_stopband_ripple(self):
        with pytest.raises(ValueError, match="stopband_ripple_db is required"):
            dsp.filterbanks.get_peaking_filter_high_order(
                order=3,
                frequency_hz=1_000,
                q=np.sqrt(2),
                gain_db=12.0,
                sampling_rate_hz=48_000,
                filter_design_method=dsp.IirDesignMethod.Elliptic,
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
        higher_order_filter = dsp.filterbanks.get_peaking_filter_high_order(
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
