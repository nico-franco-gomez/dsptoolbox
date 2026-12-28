"""
Tests for IR<->filter conversion, IR latency/trimming, and dirac-combination
helpers.
"""

import os
from os.path import join

import numpy as np
import pytest

import dsptoolbox as dsp


class TestTransferFunctionsModule:
    fs = 5_000
    # Seeded: the minimum/linear-phase reconstruction in `test_ir_to_filter`
    # is numerically marginal for some noise realizations
    audio_multi = dsp.generators.noise(2.0, 5_000, number_of_channels=3, rng=0)

    def test_ir_to_filter(self):
        s = self.audio_multi.time_data[:200, 0]
        s = dsp.ImpulseResponse(None, s, self.fs)
        f = dsp.transfer_functions.ir_to_filter(s, channel=0)
        b, _ = f.get_coefficients(dsp.FilterCoefficientsType.Ba)
        assert np.all(b == s.time_data[:, 0])
        assert f.sampling_rate_hz == s.sampling_rate_hz

        f = dsp.transfer_functions.ir_to_filter(
            s, channel=0, phase_mode=dsp.transfer_functions.FirPhaseMode.Minimum
        )
        f = dsp.transfer_functions.ir_to_filter(
            s, channel=0, phase_mode=dsp.transfer_functions.FirPhaseMode.Linear
        )

        # To filter bank
        fb = dsp.transfer_functions.ir_to_filter(
            dsp.ImpulseResponse.from_signal(self.audio_multi), channel=None
        )
        assert len(fb) == self.audio_multi.number_of_channels

    def test_filter_to_ir(self):
        order = 216
        f = dsp.Filter.fir_filter(
            order=order,
            frequency_hz=1000,
            type_of_pass=dsp.FilterPassType.Highpass,
            sampling_rate_hz=self.fs,
        )
        s = dsp.transfer_functions.filter_to_ir(f)
        assert s.time_data.shape[0] == order + 1

        # From filter bank
        fb = dsp.FilterBank([f] * 2)
        ir = dsp.transfer_functions.filter_to_ir(fb)
        assert ir.number_of_channels == len(fb)
        assert len(ir) == order + 1

        with pytest.raises(AssertionError):
            f = dsp.Filter.iir_filter(
                order=10,
                frequency_hz=1000,
                filter_design_method=dsp.IirDesignMethod.Butterworth,
                type_of_pass=dsp.FilterPassType.Highpass,
                sampling_rate_hz=self.fs,
            )
            dsp.transfer_functions.filter_to_ir(f)

    def test_min_phase_ir(self):
        s = dsp.ImpulseResponse(
            join(os.path.dirname(__file__), "..", "..", "example_data", "rir.wav")
        )
        s = dsp.transfer_functions.min_phase_ir(s)
        with pytest.raises(AssertionError):
            s = dsp.transfer_functions.min_phase_ir(s, padding_factor=0)
        with pytest.raises(AssertionError):
            s = dsp.transfer_functions.min_phase_ir(s, alpha=0.0)
        s = dsp.transfer_functions.min_phase_ir(s, alpha=1.0 - 1e-6)

    def test_min_phase_with_zeros_in_the_spectrum(self):
        # Exact zeros at DC and Nyquist, and a silent channel
        td = np.zeros((512, 2))
        td[0, 0], td[2, 0] = 1.0, -1.0
        ir = dsp.ImpulseResponse(None, td, self.fs)
        min_ir = dsp.transfer_functions.min_phase_ir(ir).time_data
        assert np.all(np.isfinite(min_ir))
        np.testing.assert_allclose(min_ir[:, 0], td[:, 0], atol=0.02)
        np.testing.assert_allclose(min_ir[:, 1], 0.0, atol=1e-12)
        _, phase = dsp.transfer_functions.minimum_phase(ir, use_real_cepstrum=True)
        assert np.all(np.isfinite(phase))
        for is_complex in (False, True):
            assert np.all(np.isfinite(dsp.transforms.cepstrum(ir, complex=is_complex)))

    def test_combine_ir(self):
        s = dsp.ImpulseResponse(
            join(os.path.dirname(__file__), "..", "..", "example_data", "rir.wav")
        )
        norm = dsp.transfer_functions.DiracNormalization
        dsp.transfer_functions.combine_ir_with_dirac(s, 1000, True)
        dsp.transfer_functions.combine_ir_with_dirac(
            s, 1000, False, normalization=norm.Energy
        )
        dsp.transfer_functions.combine_ir_with_dirac(
            s, 1000, False, normalization=norm.Peak
        )
        dsp.transfer_functions.combine_ir_with_dirac(
            s, 1000, False, normalization=norm.Custom.with_gain_db(-6.0)
        )

        # Custom without a bound gain is not a valid value
        with pytest.raises(ValueError):
            dsp.transfer_functions.combine_ir_with_dirac(
                s, 1000, False, normalization=norm.Custom
            )

    def test_find_ir_latency(self):
        ir = dsp.generators.dirac(self.fs, sampling_rate_hz=self.fs)
        delay_seconds = 0.00133  # Some value to have a fractional delay
        delay_samples = self.fs * delay_seconds
        ir = ir.fractional_delay(delay_seconds)
        peak_min_phase = dsp.transfer_functions.find_ir_latency(ir).squeeze()
        peak = dsp.transfer_functions.find_ir_latency(ir, False)

        assert np.isclose(delay_samples, peak_min_phase, atol=0.4)
        assert np.isclose(delay_samples, peak, atol=0.3)

        # Phase inversion should not change the result
        ir.time_data = ir.time_data * -1.0
        assert np.isclose(peak, dsp.transfer_functions.find_ir_latency(ir, False))
        assert np.isclose(peak_min_phase, dsp.transfer_functions.find_ir_latency(ir))

        ir = dsp.ImpulseResponse(
            join(os.path.dirname(__file__), "..", "..", "example_data", "rir.wav")
        )
        assert dsp.transfer_functions.find_ir_latency(ir) > 0

    def test_window_frequency_dependent(self):
        s = dsp.ImpulseResponse(
            join(os.path.dirname(__file__), "..", "..", "example_data", "rir.wav")
        )
        sp = dsp.transfer_functions.window_frequency_dependent(s, 10)

        fig, ax = s.plot_magnitude(normalize=dsp.MagnitudeNormalization.NoNormalization)
        ax.plot(sp.frequency_vector_hz, 20 * np.log10(np.abs(sp.spectral_data)))

    def test_trim_rir(self):
        ir = dsp.ImpulseResponse(
            join(os.path.dirname(__file__), "..", "..", "example_data", "rir.wav")
        )
        dsp.transfer_functions.trim_ir(ir, 0)
        dsp.transfer_functions.trim_ir(ir, None)
        # Start offset way longer than the RIR should be clipped to 0
        assert (
            ir.time_data[0, 0]
            == dsp.transfer_functions.trim_ir(ir, start_offset_s=3)[0].time_data[0, 0]
        )
        assert (
            ir.time_data[0, 0]
            == dsp.transfer_functions.trim_ir(ir, start_offset_s=None)[0].time_data[
                0, 0
            ]
        )

    def test_trim_ir_recovers_known_offset(self):
        """A dirac at a known sample offset, once trimmed, must still have
        its peak at exactly `original_peak_index - start` in the trimmed
        signal (exact for this integer-sample case, regardless of the
        internal offset-rounding convention `trim_ir` uses for `start`).

        """
        fs = 8_000
        delay_samples = 500
        ir = dsp.generators.dirac(
            length_samples=2_000, delay_samples=delay_samples, sampling_rate_hz=fs
        )
        trimmed, start, _stop = dsp.transfer_functions.trim_ir(
            ir, channel=0, start_offset_s=0.01
        )
        peak = np.argmax(np.abs(trimmed.time_data[:, 0]))
        assert peak == delay_samples - start
        np.testing.assert_allclose(trimmed.time_data[peak, 0], 1.0, atol=1e-12)


@pytest.mark.parametrize("length", [51, 200, 480, 900])
def test_trim_ir_short_ir_does_not_fail(length):
    """IRs shorter than two of the shortest decay-check windows (20 ms after
    the impulse) used to fail with a NaN noise floor (`int(nan)`). They are
    only trimmed at the beginning, with a warning."""
    fs = 48_000
    x = np.zeros(length)
    x[10] = 1.0
    x[11:] = 0.3 * np.exp(-np.arange(length - 11) / 20)
    with pytest.warns(UserWarning, match="too short"):
        trimmed, start, stop = dsp.transfer_functions.trim_ir(
            dsp.ImpulseResponse(None, x, fs), channel=0, start_offset_s=1e-4
        )
    assert stop == length and 0 <= start <= 10
    assert trimmed.time_data.shape[0] == stop - start


def test_trim_ir_digital_silence_after_decay():
    """A decay followed by digital silence (no noise floor in dB) must not
    fail and must keep the whole decay."""
    fs = 48_000
    n = fs // 2
    rng = np.random.default_rng(0)
    decay = rng.standard_normal(n // 2) * np.exp(-np.arange(n // 2) / (0.03 * fs))
    x = np.r_[np.zeros(100), decay, np.zeros(n - n // 2 - 100)]
    _, start, stop = dsp.transfer_functions.trim_ir(
        dsp.ImpulseResponse(None, x, fs), channel=0, start_offset_s=1e-3
    )
    assert start < 100 + np.argmax(np.abs(decay)) < stop <= n


@pytest.mark.parametrize("gain", [1e-3, 1.0, 100.0])
@pytest.mark.parametrize("frequency_hz", [63.0, 125.0, 250.0, 1000.0])
def test_trim_ir_of_a_low_band(gain, frequency_hz):
    """The envelope of a narrow, low band starts above the peak of its samples:
    this must not be taken for the end of the decay."""
    fs = 48_000
    t = np.arange(fs) / fs
    rng = np.random.default_rng(0)
    for phase in np.linspace(0, np.pi, 7):
        band = np.sin(2 * np.pi * frequency_hz * t + phase) * 10 ** (-3 * t / 0.5)
        td = np.hstack([np.zeros(480), band]) + rng.normal(0, 1e-5, fs + 480)
        ir = dsp.ImpulseResponse(None, gain * td[:, None], fs)
        _, start, stop = dsp.transfer_functions.trim_ir(ir)
        assert stop - start > 0.3 * fs


@pytest.mark.parametrize("gain", [1e-3, 5.0, 100.0])
def test_trim_ir_independent_of_level(gain):
    """The end of the IR must not depend on its level, also when its peak is
    above 1 (0 dBFS)."""
    fs = 16_000
    rng = np.random.default_rng(0)
    decay = rng.normal(0, 0.2, fs) * 10.0 ** (-3.0 * np.arange(fs) / fs / 0.6)
    decay[0] = 1.0
    td = np.hstack([np.zeros(800), decay])
    td += rng.normal(0, 1e-4, len(td))

    def trim(td):
        ir = dsp.ImpulseResponse(None, td[:, None], fs)
        return dsp.transfer_functions.trim_ir(ir)

    _, start, stop = trim(td)
    trimmed, start_gain, stop_gain = trim(td * gain)
    assert (start, stop) == (start_gain, stop_gain)
    assert stop - start > 0.3 * fs
    # The level of the output is kept
    np.testing.assert_array_equal(
        trimmed.time_data[:, 0], (td * gain)[int(start) : int(stop)]
    )


@pytest.mark.parametrize("noise_db", [-60.0, -90.0])
@pytest.mark.parametrize("beat_hz", [8.0, 11.0, 15.0])
def test_trim_ir_of_beating_modes(beat_hz, noise_db):
    """The first dip of two beating modes is not the end of the decay, though the
    envelope falls in a straight line until there."""
    fs = 48_000
    t = np.arange(2 * fs) / fs
    rng = np.random.default_rng(0)
    decay = 10 ** (-3 * t / 0.8)
    modes = np.sin(2 * np.pi * 100 * t) + 0.9 * np.sin(2 * np.pi * (100 + beat_hz) * t)
    td = np.r_[np.zeros(480), decay * modes]
    td += rng.normal(0, 10 ** (noise_db / 20), len(td))
    _, start, stop = dsp.transfer_functions.trim_ir(
        dsp.ImpulseResponse(None, td[:, None], fs)
    )
    # The level falls by 75 dB per second
    assert stop - start > 0.75 * (-noise_db - 20) / 75 * fs
    energy = (decay * modes) ** 2
    lost = np.sum(energy[stop - 480 :]) / np.sum(energy)
    assert lost < 1e-3


def test_trim_ir_of_short_decays_in_noise():
    """An impulse whose decay is soon below the noise ends there, and not at some
    later fluctuation of the noise. Single cases can still end late."""
    fs = 48_000
    t = np.arange(int(0.6 * fs)) / fs
    ends = []
    for seed in range(20):
        rng = np.random.default_rng(seed)
        td = 0.02 * rng.normal(size=len(t)) * 10 ** (-3 * t / 0.3)
        td[0] = 1.0
        td = np.r_[np.zeros(1920), td]
        td += rng.normal(0, 0.01, len(td))
        ir = dsp.ImpulseResponse(None, td[:, None], fs)
        ends.append(dsp.transfer_functions.trim_ir(ir)[2] - 1920)
    assert np.median(ends) < 0.1 * fs


def test_trimming_end_within_ir():
    """A recording that stops before its decay is over ends, at the latest,
    with its last sample. The reverberation time can then be computed."""
    fs = 8_000
    rt_expected = 1.5
    n_ends_at_last_sample = 0
    for seed in range(8):
        rng = np.random.default_rng(seed)
        # Lengths for which the FFT needs zero-padding
        n = 4_003 + 2 * seed
        decay = rng.normal(0, 0.3, n) * 10.0 ** (-3.0 * np.arange(n) / fs / rt_expected)
        decay[0] = 1.0
        td = np.hstack([np.zeros(400), decay])
        td += rng.normal(0, 1e-4, len(td))
        ir = dsp.ImpulseResponse(None, td[:, None], fs)
        trimmed, start, stop = dsp.transfer_functions.trim_ir(ir)
        assert stop <= len(td)
        assert trimmed.length_samples == stop - start
        n_ends_at_last_sample += int(stop == len(td))
        rt, _ = dsp.room_acoustics.reverb_time(
            ir, dsp.room_acoustics.ReverbTime.T20, automatic_trimming=True
        )
        np.testing.assert_allclose(rt[0], rt_expected, rtol=0.15)
    # Otherwise, this does not test anything
    assert n_ends_at_last_sample > 0


def test_frequency_dependent_window_removes_a_reflection_at_high_frequencies():
    """A reflection after 5 ms causes ripple of +-0.5 around 1. A window of 5
    cycles is 50 ms long at 100 Hz and keeps it, but only 1 ms at 5 kHz."""
    fs = 48000
    td = np.zeros(4800)
    td[1000] = 1.0
    td[1000 + 240] = 0.5
    spectrum = dsp.transfer_functions.window_frequency_dependent(
        dsp.ImpulseResponse(None, td, fs), 5
    )
    f = spectrum.frequency_vector_hz
    h = np.abs(spectrum.spectral_data[:, 0])
    np.testing.assert_allclose(h[f > 5000], 1.0, atol=1e-2)
    low = (f > 0) & (f < 150)
    exact = np.abs(1 + 0.5 * np.exp(-2j * np.pi * f * 5e-3))
    np.testing.assert_allclose(h[low], exact[low], atol=0.05)


class TestFrequencyDependentWindow:
    fs = 8000

    def _ir(self, length, channels=2):
        rng = np.random.default_rng(2)
        td = rng.normal(0, 0.1, (length, channels))
        td *= np.exp(-np.arange(length) / 0.3 / length)[:, None]
        for ch in range(channels):
            td[length // 10 * (ch + 1), ch] = 1.0
        return dsp.ImpulseResponse(None, td, self.fs)

    @staticmethod
    def _by_definition(td, centers, f, cycles, level_db):
        """DFT with an own window for each frequency (cycles per sample): the
        gaussian has the level after `cycles` periods on each side."""
        n = np.arange(len(td))[:, None]
        spectrum = [np.sum(td, axis=0).astype(complex)]
        for f0 in f[1:]:
            window = 10 ** (level_db / 20 * ((n - centers) * f0 / cycles) ** 2)
            spectrum.append(np.sum(td * window * np.exp(-2j * np.pi * f0 * n), axis=0))
        return np.array(spectrum)

    @pytest.mark.parametrize("length", [400, 401, 997])
    @pytest.mark.parametrize(
        "cycles, level_db", [(0.5, -50.0), (3, -60.0), (7.5, -60.0), (40, -20.0)]
    )
    @pytest.mark.parametrize("center", [None, 0, (60, 200), (-50, 1200)])
    def test_against_definition(self, length, cycles, level_db, center):
        ir = self._ir(length)
        spectrum = dsp.transfer_functions.window_frequency_dependent(
            ir, cycles, level_db, center
        )
        f = np.arange(length // 2 + 1) / length
        np.testing.assert_allclose(spectrum.frequency_vector_hz, f * self.fs)
        centers = [length // 10, length // 10 * 2] if center is None else center
        expected = self._by_definition(
            ir.time_data, np.asarray(centers), f, cycles, level_db
        )
        np.testing.assert_allclose(spectrum.spectral_data, expected, atol=1e-3)

    def test_long_window_gives_the_plain_spectrum(self):
        ir = self._ir(500)
        spectrum = dsp.transfer_functions.window_frequency_dependent(ir, 1e6)
        np.testing.assert_allclose(
            spectrum.spectral_data, np.fft.rfft(ir.time_data, axis=0), atol=1e-6
        )

    def test_width_of_a_pulse_in_the_time_signal(self):
        """A sample at the distance t becomes a gaussian pulse with a standard
        deviation of t * s / (2 pi cycles)."""
        length, center, distance, cycles = 4000, 1000, 600, 4.0
        td = np.zeros(length)
        td[center + distance] = 1.0
        spectrum = dsp.transfer_functions.window_frequency_dependent(
            dsp.ImpulseResponse(None, td, self.fs), cycles, -60.0, center
        )
        pulse = np.fft.irfft(spectrum.spectral_data[:, 0], length)
        n = np.arange(length) - center - distance
        deviation = distance * (2 * np.log(1e3)) ** 0.5 / (2 * np.pi * cycles)
        expected = np.exp(-0.5 * (n / deviation) ** 2) / deviation / (2 * np.pi) ** 0.5
        np.testing.assert_allclose(pulse, expected, atol=1e-3 * np.max(expected))

    def test_single_sample(self):
        spectrum = dsp.transfer_functions.window_frequency_dependent(
            dsp.ImpulseResponse(None, np.array([0.5]), self.fs), 5
        )
        np.testing.assert_array_equal(spectrum.spectral_data, [[0.5]])

    @pytest.mark.parametrize(
        "arguments",
        [(0,), (5, 0.0), (5, -50, [1] * 3)],
    )
    def test_invalid_arguments(self, arguments):
        with pytest.raises((AssertionError, ValueError)):
            dsp.transfer_functions.window_frequency_dependent(self._ir(400), *arguments)
