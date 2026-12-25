"""
Tests for the Filter class.
"""

import os
import pickle
import tempfile
from os.path import join

import numpy as np
import pytest
import scipy.signal as sig
from matplotlib.pyplot import close

import dsptoolbox as dsp

_rng = np.random.default_rng(6)

RIR_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "example_data",
    "rir.wav",
)
CHIRP_STEREO_PATH = os.path.join(
    os.path.dirname(__file__),
    "..",
    "..",
    "example_data",
    "chirp_stereo.wav",
)


class TestFilterClass:
    fs = 44100
    fir = sig.firwin(150, 1000, pass_zero="lowpass", fs=fs)
    iir = sig.iirfilter(
        8,
        1000,
        btype="lowpass",
        analog=False,
        ftype="butter",
        output="sos",
        fs=fs,
    )
    iir_ba = sig.iirfilter(
        8,
        1000,
        btype="lowpass",
        analog=False,
        ftype="butter",
        output="ba",
        fs=fs,
    )

    def get_iir(self, sos: bool = True) -> dsp.Filter:
        if sos:
            return dsp.Filter.from_sos(self.iir, self.fs)
        return dsp.Filter.from_ba(self.iir_ba[0], self.iir_ba[1], self.fs)

    def get_fir(self):
        return dsp.Filter.from_ba(self.fir, np.array([1.0]), self.fs)

    def test_create_from_coefficients(self):
        # FIR
        f = dsp.Filter.from_ba(self.fir, 1, self.fs)
        assert f.is_fir
        b, _ = f.ba
        assert np.all(b == self.fir)

        # IIR
        f = dsp.Filter.from_sos(self.iir, self.fs)
        assert f.is_iir
        sos = f.sos
        assert np.all(sos == self.iir)

    def test_filter_properties(self):
        iir = dsp.Filter.from_ba(*self.iir_ba, sampling_rate_hz=self.fs)
        assert type(iir.ba) is list
        iir.ba[1] = np.array([1.0])
        np.testing.assert_equal(iir.ba[1], np.array([1.0]))
        assert iir.order == len(self.iir_ba[0]) - 1
        assert not iir.has_sos

        with pytest.raises(ValueError):
            iir.ba = [0, "b"]
        with pytest.raises(AssertionError):
            iir.ba = [0, 1, 1]

        iir = dsp.Filter.from_sos(self.iir, sampling_rate_hz=self.fs)
        with pytest.raises(AssertionError):
            iir.sos = ["b"]
        with pytest.raises(AssertionError):
            iir.sos = np.zeros((3, 7))
        assert iir.order == self.iir.shape[0] * 2

        sos = dsp.Filter.iir_filter(
            6,
            100.0,
            type_of_pass=dsp.FilterPassType.Lowpass,
            filter_design_method=dsp.IirDesignMethod.Butterworth,
            sampling_rate_hz=self.fs,
        )
        assert sos.order == 6
        sos = dsp.Filter.iir_filter(
            5,
            100.0,
            type_of_pass=dsp.FilterPassType.Lowpass,
            filter_design_method=dsp.IirDesignMethod.Butterworth,
            sampling_rate_hz=self.fs,
        )
        assert sos.order == 5
        assert sos.has_sos

        # Integer "a" coefficients should still be stored as float
        fir = dsp.Filter.from_ba(self.fir, [1], self.fs)
        assert fir.ba[1].dtype == np.float64
        assert not fir.has_sos

    def test_filtering_fir(self):
        t_vec = _rng.normal(0, 0.01, self.fs * 2)

        result_scipy = sig.lfilter(self.fir, [1], t_vec)
        s = dsp.Signal.from_time_data(t_vec, self.fs)
        f = self.get_fir()
        result_own = f.filter_signal(s).time_data.squeeze()
        np.testing.assert_allclose(result_scipy, result_own)

        # filtfilt
        result_scipy = sig.filtfilt(self.fir, [1], t_vec)
        result_own = f.filter_signal(s, zero_phase=True).time_data.squeeze()
        np.testing.assert_allclose(result_scipy, result_own)

        # filter_signal must not mutate the input signal
        np.testing.assert_array_equal(s.time_data.squeeze(), t_vec)

    def test_filtering_iir(self):
        t_vec = _rng.normal(0, 0.01, self.fs * 2)
        s = dsp.Signal(None, t_vec, self.fs)
        result_scipy = sig.sosfilt(self.iir, t_vec)
        f = self.get_iir()
        result_own = f.filter_signal(s).time_data.squeeze()
        np.testing.assert_allclose(result_scipy, result_own)

        # filtfilt
        result_scipy = sig.sosfiltfilt(self.iir, t_vec)
        result_own = f.filter_signal(s, zero_phase=True).time_data.squeeze()
        np.testing.assert_allclose(result_scipy, result_own)

        np.testing.assert_array_equal(s.time_data.squeeze(), t_vec)

    def test_plots(self):
        f = self.get_iir()
        f.plot_magnitude(length_samples=512)
        f.plot_phase(length_samples=512)
        f.plot_group_delay(length_samples=512)
        f.plot_zp()

        f.plot_magnitude(length_samples=512, show_info_box=True)
        f.plot_phase(length_samples=512, show_info_box=True)
        f.plot_group_delay(length_samples=512, show_info_box=True)
        f.plot_zp(show_info_box=True)

        f.plot_magnitude(
            length_samples=512, normalize=dsp.MagnitudeNormalization.OneKhz
        )
        f.plot_magnitude(length_samples=512, normalize=dsp.MagnitudeNormalization.Max)
        f.plot_magnitude(
            length_samples=512, normalize=dsp.MagnitudeNormalization.Energy
        )
        f.plot_magnitude(
            length_samples=512, normalize=dsp.MagnitudeNormalization.OneKhzFirstChannel
        )
        f.plot_magnitude(
            length_samples=512, normalize=dsp.MagnitudeNormalization.MaxFirstChannel
        )
        f.plot_magnitude(
            length_samples=512, normalize=dsp.MagnitudeNormalization.EnergyFirstChannel
        )

        with pytest.raises(AssertionError):
            f.plot_taps()

        f2 = self.get_fir()
        f2.plot_taps()
        close("all")

    def test_get_coefficients(self):
        f = self.get_iir()
        f.get_coefficients(coefficients_mode=dsp.FilterCoefficientsType.Ba)
        f.get_coefficients(coefficients_mode=dsp.FilterCoefficientsType.Sos)
        f.get_coefficients(coefficients_mode=dsp.FilterCoefficientsType.Zpk)

    def test_get_ir(self):
        f = self.get_iir()
        f.get_ir(128)

    def test_fir_from_file_matches_impulse_response(self):
        """Per the source, `fir_from_file` just reads the audio file via
        `ImpulseResponse.from_file` and takes one channel as the FIR taps
        -- content should match exactly, and the requested channel should
        be the one selected for stereo files.

        """
        ir = dsp.ImpulseResponse.from_file(RIR_PATH)
        f = dsp.Filter.fir_from_file(RIR_PATH)
        np.testing.assert_array_equal(f.ba[0], ir.time_data[:, 0])
        assert f.sampling_rate_hz == ir.sampling_rate_hz

        stereo_ir = dsp.ImpulseResponse.from_file(CHIRP_STEREO_PATH)
        f_ch0 = dsp.Filter.fir_from_file(CHIRP_STEREO_PATH, channel=0)
        f_ch1 = dsp.Filter.fir_from_file(CHIRP_STEREO_PATH, channel=1)
        np.testing.assert_array_equal(f_ch0.ba[0], stereo_ir.time_data[:, 0])
        np.testing.assert_array_equal(f_ch1.ba[0], stereo_ir.time_data[:, 1])

    def test_save_filter_round_trip_and_format_checking(self):
        """Every `save_*` method in the library takes the format from the
        path's extension, which has to be present and correct."""
        f = self.get_fir()
        with tempfile.TemporaryDirectory() as d:
            f.save_filter(join(d, "with_ext.pkl"))
            with open(join(d, "with_ext.pkl"), "rb") as fh:
                reloaded = pickle.load(fh)
            np.testing.assert_array_equal(reloaded.ba[0], f.ba[0])
            np.testing.assert_array_equal(reloaded.ba[1], f.ba[1])
            assert reloaded.sampling_rate_hz == f.sampling_rate_hz

            with pytest.raises(ValueError):
                f.save_filter(join(d, "no_ext"))
            with pytest.raises(ValueError):
                f.save_filter(join(d, "wrong_ext.txt"))

    def test_other_functionalities(self):
        dsp.Filter.fir_from_file(RIR_PATH)

        f = self.get_iir()
        f.show_info()
        print(f)
        f.copy()
        f.initialize_zi(1)
        with pytest.raises(AssertionError):
            f.initialize_zi(0)

    def test_get_transfer_function(self):
        f = self.get_iir()
        freqs = np.linspace(1, 4e3, 200)
        f.get_transfer_function(freqs)

        f = self.get_fir()
        f.get_transfer_function(freqs)

        f = dsp.Filter.biquad(
            eq_type=dsp.BiquadEqType.Peaking,
            frequency_hz=200,
            gain_db=3,
            q=0.7,
            sampling_rate_hz=self.fs,
        )
        f.get_transfer_function(freqs)

    def test_all_biquads(self):
        for t in [
            dsp.BiquadEqType.Allpass,
            dsp.BiquadEqType.AllpassFirstOrder,
            dsp.BiquadEqType.BandpassPeak,
            dsp.BiquadEqType.BandpassSkirt,
            dsp.BiquadEqType.Highpass,
            dsp.BiquadEqType.HighpassFirstOrder,
            dsp.BiquadEqType.Highshelf,
            dsp.BiquadEqType.Inverter,
            dsp.BiquadEqType.Lowpass,
            dsp.BiquadEqType.LowpassFirstOrder,
            dsp.BiquadEqType.Lowshelf,
            dsp.BiquadEqType.Notch,
            dsp.BiquadEqType.Peaking,
        ]:
            dsp.Filter.biquad(t, 100.0, 2.0, 0.7, 2000)

    def test_filter_and_resampling_IIR(self):
        f = self.get_iir()

        t_vec = _rng.normal(0, 0.01, self.fs * 2)

        t_signal = dsp.Signal(None, t_vec, self.fs)
        t_res = f.filter_and_resample_signal(t_signal, self.fs // 2)
        t_res = t_res.time_data.squeeze()

        t_res_sc = sig.sosfilt(self.iir, t_vec)
        t_res_sc = t_res_sc[::2]
        assert np.all(np.isclose(t_res_sc, t_res))

    def test_filter_and_resampling_FIR(self):
        # Lowpass filter for antialiasing
        b = sig.firwin(
            1500,
            (self.fs // 2 // 2),
            pass_zero="lowpass",
            fs=self.fs,
            window="flattop",
        )
        f = dsp.Filter.from_ba(b, 1, self.fs)
        t_vec = _rng.normal(0, 0.01, self.fs * 2)

        t_signal = dsp.Signal(None, t_vec, self.fs)
        t_res = f.filter_and_resample_signal(t_signal, self.fs // 2)
        t_res = t_res.time_data.squeeze()

        t_res_sc = sig.resample_poly(t_vec, up=1, down=2, window=b)

        assert np.all(np.isclose(t_res_sc, t_res))

    def test_filter_length(self):
        b = sig.firwin(
            1500,
            (self.fs // 2 // 2),
            pass_zero="lowpass",
            fs=self.fs,
            window="flattop",
        )
        f = dsp.Filter.from_ba(b, 1, self.fs)
        assert len(f) == len(b)

    def test_order(self):
        b = sig.firwin(
            1500,
            (self.fs // 2 // 2),
            pass_zero="lowpass",
            fs=self.fs,
            window="flattop",
        )
        f = dsp.Filter.from_ba(b, 1, self.fs)
        assert f.order == len(b) - 1

    def test_group_delay(self):
        f_log = dsp.tools.log_frequency_vector([20, 20e3], 128)
        bb = dsp.Filter.biquad(
            eq_type=dsp.BiquadEqType.Peaking,
            frequency_hz=300,
            gain_db=10,
            q=1.5,
            sampling_rate_hz=48000,
        )
        gd = bb.get_group_delay(f_log)
        ff, gg = dsp.transfer_functions.group_delay(bb.get_ir(length_samples=2**14))

        interpolated_gd = dsp.tools.interpolate_fr(
            ff,
            gg.squeeze(),
            f_log,
            interpolation_kind=dsp.InterpolationKind.Cubic,
        )
        np.testing.assert_allclose(interpolated_gd, gd, atol=1e-6)

        gd = bb.get_group_delay(f_log, False)

    def test_only_one_coefficient_type_accepted(self):
        """Passing several coefficient types at once must be rejected."""
        with pytest.raises(AssertionError):
            dsp.Filter(
                self.fs,
                {
                    dsp.FilterCoefficientsType.Zpk: (
                        np.array([0.1]),
                        np.array([0.5]),
                        1.0,
                    ),
                    dsp.FilterCoefficientsType.Sos: np.array(
                        [[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]]
                    ),
                    dsp.FilterCoefficientsType.Ba: [np.array([1.0]), np.array([1.0])],
                },
            )

    def test_apply_gain_does_not_modify_original(self):
        f = dsp.Filter.iir_filter(4, 1000, dsp.FilterPassType.Lowpass, self.fs)
        sos_before = f.sos.copy()
        zpk_gain_before = f.zpk[-1]
        f.apply_gain(6.0)
        np.testing.assert_array_equal(sos_before, f.sos)
        assert f.zpk[-1] == zpk_gain_before

        fir = dsp.Filter.from_ba([1.0, 0.5], [1.0], self.fs)
        b_before = fir.ba[0].copy()
        fir.apply_gain(6.0)
        np.testing.assert_array_equal(b_before, fir.ba[0])

    def test_metadata_str_underline(self):
        f = dsp.Filter.from_ba([1.0, 0.5], [1.0], self.fs)
        lines = f.metadata_str.splitlines()
        assert lines[0] == "Filter:"
        assert lines[1] == "-" * len(lines[0])

    def test_activate_zi_carries_state_between_calls(self):
        """The packed zi must come back in the per-channel layout that
        `initialize_zi` produces, otherwise the channel-count check re-
        initializes the state on every call and nothing is carried over.

        """
        td = _rng.normal(0, 0.1, (2000, 3))
        whole = dsp.Signal.from_time_data(td, self.fs)
        first = dsp.Signal.from_time_data(td[:1000], self.fs)
        second = dsp.Signal.from_time_data(td[1000:], self.fs)

        for f in (
            dsp.Filter.iir_filter(4, 500, dsp.FilterPassType.Lowpass, self.fs),
            dsp.Filter.from_ba(*sig.butter(4, 500, fs=self.fs), self.fs),
        ):
            reference = f.filter_signal(whole).time_data
            f.initialize_zi(3)
            f.filter_signal(first, activate_zi=True)
            continuation = f.filter_signal(second, activate_zi=True).time_data
            assert len(f.zi) == 3
            np.testing.assert_allclose(continuation, reference[1000:], atol=1e-8)


class TestFilterStabilityMinimumPhaseInverse:
    fs = 48000

    def test_stable_and_minimum_phase(self):
        # FIR: always stable; minimum phase only with zeros inside
        assert dsp.Filter.from_ba([1.0, 0.5], [1.0], self.fs).is_stable
        assert dsp.Filter.from_ba([1.0, 0.5], [1.0], self.fs).is_minimum_phase
        assert not dsp.Filter.from_ba([0.5, 1.0], [1.0], self.fs).is_minimum_phase
        # Pole outside / on the unit circle
        assert not dsp.Filter.from_ba([1.0], [1.0, -1.5], self.fs).is_stable
        assert not dsp.Filter.from_ba([1.0], [1.0, -1.0], self.fs).is_stable
        assert dsp.Filter.from_ba([1.0], [1.0, -0.999], self.fs).is_stable
        # Same answers for every representation
        z, p, k = [0.5, -0.3 + 0.2j, -0.3 - 0.2j], [0.9, 0.2j, -0.2j], 2.0
        for f in (
            dsp.Filter.from_zpk(np.array(z), np.array(p), k, self.fs),
            dsp.Filter.from_sos(sig.zpk2sos(z, p, k), self.fs),
            dsp.Filter.from_ba(*sig.zpk2tf(z, p, k), self.fs),
        ):
            assert f.is_stable and f.is_minimum_phase
        # Butterworth high-pass: zeros on the unit circle at DC
        hp = dsp.Filter.from_sos(
            sig.butter(4, 100, "highpass", fs=self.fs, output="sos"), self.fs
        )
        assert hp.is_stable
        assert not hp.is_minimum_phase
        assert dsp.filterbanks.pinking_filter(1000, self.fs).is_minimum_phase

    @pytest.mark.parametrize("kind", ["ba", "sos", "zpk"])
    def test_inverse(self, kind):
        z, p, k = np.array([0.5, -0.6]), np.array([0.9, -0.2]), 0.7
        f = {
            "ba": lambda: dsp.Filter.from_ba(*sig.zpk2tf(z, p, k), self.fs),
            "sos": lambda: dsp.Filter.from_sos(sig.zpk2sos(z, p, k), self.fs),
            "zpk": lambda: dsp.Filter.from_zpk(z, p, k, self.fs),
        }[kind]()
        inv = f.get_inverse()
        assert inv.is_stable and inv.is_minimum_phase
        assert inv.has_sos == f.has_sos and inv.has_zpk == f.has_zpk
        x = np.random.default_rng(0).standard_normal(2048)
        y = f.filter_signal(dsp.Signal(None, x, self.fs)).time_data[:, 0]
        back = inv.filter_signal(dsp.Signal(None, y, self.fs)).time_data[:, 0]
        np.testing.assert_allclose(back, x, atol=1e-9)

    def test_inverse_fir_and_errors(self):
        f = dsp.Filter.from_ba([2.0, 1.0], [1.0], self.fs)
        inv = f.get_inverse()
        assert inv.is_iir
        np.testing.assert_allclose(inv.ba[0], [0.5])
        np.testing.assert_allclose(inv.ba[1], [1.0, 0.5])
        with pytest.warns(UserWarning, match="not minimum phase"):
            assert (
                not dsp.Filter.from_ba([0.5, 1.0], [1.0], self.fs)
                .get_inverse()
                .is_stable
            )
        with pytest.raises(ValueError, match="causal"):  # pure delay: no finite zeros
            dsp.Filter.from_ba([0.0, 1.0], [1.0], self.fs).get_inverse()

    def test_inverse_pinking_is_flat(self):
        pinking = dsp.filterbanks.pinking_filter(1000, self.fs)
        f = np.geomspace(20, 20000, 30)
        _, h = sig.sosfreqz(pinking.sos, f, fs=self.fs)
        _, hi = sig.sosfreqz(pinking.get_inverse().sos, f, fs=self.fs)
        np.testing.assert_allclose(np.abs(h * hi), 1.0, rtol=1e-9)


class TestBiquadResponses:
    fs_hz = 48000
    frequency_hz = 6000.0
    gain_db = 9.0
    q = 1.7

    def _prototype(self, eq_type, s):
        """Analogue prototypes of the audio EQ cookbook (Bristow-Johnson), with
        the frequency normalized to 1."""
        t = dsp.BiquadEqType
        q, a = self.q, 10 ** (self.gain_db / 40)
        resonance = s**2 + s / q + 1
        root = np.sqrt(a) / q * s
        # Types without a gain in the cookbook: it scales the whole response
        gain = a**2
        return {
            t.Lowpass: gain / resonance,
            t.Highpass: gain * s**2 / resonance,
            t.BandpassSkirt: gain * s / resonance,
            t.BandpassPeak: gain * s / q / resonance,
            t.Notch: gain * (s**2 + 1) / resonance,
            t.Allpass: gain * (s**2 - s / q + 1) / resonance,
            t.Peaking: (s**2 + s * a / q + 1) / (s**2 + s / a / q + 1),
            t.Lowshelf: a * (s**2 + root + a) / (a * s**2 + root + 1),
            t.Highshelf: a * (a * s**2 + root + 1) / (s**2 + root + a),
        }[eq_type]

    @pytest.mark.parametrize(
        "eq_type",
        [
            dsp.BiquadEqType.Lowpass,
            dsp.BiquadEqType.Highpass,
            dsp.BiquadEqType.BandpassSkirt,
            dsp.BiquadEqType.BandpassPeak,
            dsp.BiquadEqType.Notch,
            dsp.BiquadEqType.Allpass,
            dsp.BiquadEqType.Peaking,
            dsp.BiquadEqType.Lowshelf,
            dsp.BiquadEqType.Highshelf,
        ],
    )
    def test_second_order_types_match_their_prototype(self, eq_type):
        """The bilinear transform maps the prototype exactly, with
        `s = j tan(w/2) / tan(w0/2)`."""
        filt = dsp.Filter.biquad(
            eq_type, self.frequency_hz, self.gain_db, self.q, self.fs_hz
        )
        f = np.array([20.0, 500.0, 3000.0, 6000.0, 9000.0, 15000.0, 23000.0])
        s = 1j * np.tan(np.pi * f / self.fs_hz)
        s /= np.tan(np.pi * self.frequency_hz / self.fs_hz)
        np.testing.assert_allclose(
            filt.get_transfer_function(f).squeeze(),
            self._prototype(eq_type, s),
            atol=1e-10,
        )

    @pytest.mark.parametrize(
        "eq_type, prototype",
        [
            (dsp.BiquadEqType.LowpassFirstOrder, lambda s: 1 / (1 + s)),
            (dsp.BiquadEqType.HighpassFirstOrder, lambda s: s / (1 + s)),
            (dsp.BiquadEqType.AllpassFirstOrder, lambda s: (1 - s) / (1 + s)),
        ],
    )
    def test_first_order_types_match_their_prototype(self, eq_type, prototype):
        filt = dsp.Filter.biquad(eq_type, self.frequency_hz, 0.0, 1.0, self.fs_hz)
        f = np.array([20.0, 500.0, 6000.0, 15000.0, 23000.0])
        s = 1j * np.tan(np.pi * f / self.fs_hz)
        s /= np.tan(np.pi * self.frequency_hz / self.fs_hz)
        np.testing.assert_allclose(
            filt.get_transfer_function(f).squeeze(), prototype(s), atol=1e-10
        )


class TestFilterResamplingAndState:
    fs_hz = 8000

    @pytest.mark.parametrize("order, factor", [(30, 2), (31, 3), (48, 4)])
    def test_fir_upsampling_equals_zero_stuffing_and_convolution(self, order, factor):
        """The polyphase structure must give what upsampling with zeros and
        filtering at the high rate gives, for all channels."""
        filt = dsp.Filter.fir_filter(
            order,
            self.fs_hz / 2,
            dsp.FilterPassType.Lowpass,
            self.fs_hz * factor,
        )
        x = np.random.default_rng(0).normal(0, 0.1, (200, 2))
        y = filt.filter_and_resample_signal(
            dsp.Signal(None, x, self.fs_hz), self.fs_hz * factor
        )
        assert y.sampling_rate_hz == self.fs_hz * factor

        expected = sig.upfirdn(filt.ba[0], x, up=factor, axis=0) * factor
        # The delay of the filter is compensated (to the sample)
        expected = expected[order // 2 :]
        n = len(y) - order
        np.testing.assert_allclose(y.time_data[:n], expected[:n], atol=1e-12)

    def test_zero_phase_filtering_squares_the_magnitude(self):
        """Forwards and backwards: |H|**2 and no phase, for IIR and FIR."""
        n = 2048
        x = np.zeros((n, 2))
        x[n // 2] = [1.0, -0.5]
        f = np.fft.rfftfreq(n, 1 / self.fs_hz)
        for filt in (
            dsp.Filter.iir_filter(3, 1000.0, dsp.FilterPassType.Lowpass, self.fs_hz),
            dsp.Filter.fir_filter(30, 1000.0, dsp.FilterPassType.Lowpass, self.fs_hz),
        ):
            y = filt.filter_signal(dsp.Signal(None, x, self.fs_hz), zero_phase=True)
            h = np.fft.rfft(np.roll(y.time_data, -(n // 2), axis=0), axis=0)
            expected = np.abs(filt.get_transfer_function(f).squeeze()) ** 2
            np.testing.assert_allclose(h[:, 0], expected, atol=1e-9)
            np.testing.assert_allclose(h[:, 1], -0.5 * expected, atol=1e-9)

    def test_filtering_of_selected_channels_leaves_the_others(self):
        filt = dsp.Filter.iir_filter(2, 1000.0, dsp.FilterPassType.Lowpass, self.fs_hz)
        x = np.random.default_rng(1).normal(0, 0.1, (300, 3))
        y = filt.filter_signal(dsp.Signal(None, x, self.fs_hz), channels=[2, 0])
        expected = x.copy()
        for ch in (0, 2):
            expected[:, ch] = sig.sosfilt(filt.sos, x[:, ch])
        np.testing.assert_allclose(y.time_data, expected, atol=1e-13)

    def test_group_delay_of_first_order_allpass(self):
        """tau(w) = (1 - c**2) / (1 + 2 c cos(w) + c**2) samples for
        H = (c + z^-1) / (1 + c z^-1)."""
        c = 0.4
        filt = dsp.Filter.from_ba([c, 1.0], [1.0, c], self.fs_hz)
        f = np.array([10.0, 500.0, 2000.0, 3900.0])
        w = 2 * np.pi * f / self.fs_hz
        expected = (1 - c**2) / (1 + 2 * c * np.cos(w) + c**2)
        np.testing.assert_allclose(
            filt.get_group_delay(f, in_seconds=False).squeeze(), expected, rtol=1e-6
        )
        np.testing.assert_allclose(
            filt.get_group_delay(f).squeeze(), expected / self.fs_hz, rtol=1e-6
        )


class TestDelaysStatesAndResampling:
    fs = 48000
    x = np.random.default_rng(0).normal(0, 0.1, (200, 2))

    @pytest.mark.parametrize("zeros", [0, 1, 2, 3])
    def test_leading_zeros_survive_conversions(self, zeros):
        """Leading zeros of the numerator are a delay."""
        b = np.r_[np.zeros(zeros), 0.34, -0.12]
        a = [1, -1.2, 0.61]
        expected = sig.lfilter(b, a, self.x, axis=0)
        filt = dsp.Filter.from_ba(b, a, self.fs)
        sos = filt.get_coefficients(dsp.FilterCoefficientsType.Sos)
        np.testing.assert_allclose(sig.sosfilt(sos, self.x, axis=0), expected)
        back = dsp.Filter.from_sos(sos, self.fs)
        b, a = back.get_coefficients(dsp.FilterCoefficientsType.Ba)
        np.testing.assert_allclose(sig.lfilter(b, a, self.x, axis=0), expected)

    def test_state_starts_at_rest(self):
        """Blocks give the same as the whole signal, also the first one."""
        signal = dsp.Signal(None, self.x, self.fs)
        lowpass = dsp.FilterPassType.Lowpass
        for filt in (
            dsp.Filter.iir_filter(3, 1000, lowpass, self.fs),
            dsp.Filter.from_ba(*sig.butter(3, 1000, fs=self.fs), self.fs),
            dsp.Filter.fir_filter(20, 1000, lowpass, self.fs),
            dsp.Filter.from_ba([0.5], [1.0], self.fs),
        ):
            expected = filt.filter_signal(signal).time_data
            blocks = [
                filt.filter_signal(
                    dsp.Signal(None, block, self.fs), activate_zi=True
                ).time_data
                for block in np.split(self.x, [50, 60, 130])
            ]
            np.testing.assert_allclose(np.concatenate(blocks), expected, atol=1e-13)

    @pytest.mark.parametrize("taps", [5, 24, 31, 32])
    @pytest.mark.parametrize("factor", [2, 3, 4])
    @pytest.mark.parametrize("length", [240, 241, 243])
    def test_fir_resampling_compensates_the_same_delay(self, taps, factor, length):
        """For any combination of lengths: (len(b) - 1) // 2 samples at the
        higher rate."""
        b = np.random.default_rng(1).normal(0, 0.1, taps)
        x = np.random.default_rng(2).normal(0, 0.1, (length, 2))
        delay = (taps - 1) // 2
        filt = dsp.Filter.from_ba(b, [1.0], self.fs)

        full = sig.oaconvolve(x, b[:, None], axes=0)
        full = np.pad(full, ((0, delay), (0, 0)))
        y = filt.filter_and_resample_signal(
            dsp.Signal(None, x, self.fs), self.fs // factor
        )
        np.testing.assert_allclose(
            y.time_data, full[delay : delay + length][::factor], atol=1e-14
        )

        stuffed = np.zeros((length * factor, 2))
        stuffed[::factor] = factor * x
        full = sig.oaconvolve(stuffed, b[:, None], axes=0)
        full = np.pad(full, ((0, delay), (0, 0)))
        y = filt.filter_and_resample_signal(
            dsp.Signal(None, x, self.fs // factor), self.fs
        )
        np.testing.assert_allclose(
            y.time_data, full[delay : delay + length * factor], atol=1e-14
        )

    def test_inverter(self):
        filt = dsp.Filter.biquad(dsp.BiquadEqType.Inverter, 1000, 0.0, 1, self.fs)
        y = filt.filter_signal(dsp.Signal(None, self.x, self.fs))
        np.testing.assert_allclose(y.time_data, -self.x)
