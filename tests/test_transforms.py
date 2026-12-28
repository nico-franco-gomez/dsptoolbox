import os
from os.path import join

import numpy as np
import pytest
from matplotlib.pyplot import close
from scipy.signal import freqz_zpk, hilbert

import dsptoolbox as dsp


def _hz_to_mel(f_hz):
    """Independent re-derivation of the HTK mel scale used by the library
    (`dsptoolbox.helpers.frequency_conversion._hz2mel`), not a call into it.

    """
    return 2595 * np.log10(1 + f_hz / 700)


def _mel_to_hz(mel):
    return 700 * (10 ** (mel / 2595) - 1)


class TestTransformsModule:
    speech = dsp.Signal(
        join(os.path.dirname(__file__), "..", "example_data", "speech.flac")
    )

    def test_cepstrum(self):
        cc = dsp.transforms.cepstrum(self.speech, True)
        dsp.transforms.cepstrum(self.speech, False)
        ss = dsp.transforms.from_complex_cepstrum(cc, self.speech.sampling_rate_hz)
        np.testing.assert_allclose(
            self.speech.time_data,
            ss.time_data,
            atol=dsp.tools.from_db(-100, True),
        )

    def test_log_mel_spectrogram(self):
        dsp.transforms.log_mel_spectrogram(
            self.speech,
            range_hz=None,
            n_bands=40,
            generate_plot=False,
            stft_parameters=None,
        )
        dsp.transforms.log_mel_spectrogram(
            self.speech,
            range_hz=[20, 20e3],
            n_bands=10,
            generate_plot=False,
            stft_parameters=None,
        )
        dsp.transforms.log_mel_spectrogram(
            self.speech,
            range_hz=None,
            n_bands=40,
            generate_plot=True,
            stft_parameters=None,
        )
        dsp.transforms.log_mel_spectrogram(
            self.speech,
            range_hz=None,
            n_bands=40,
            generate_plot=False,
            stft_parameters=dict(
                window_type=dsp.Window.Chebwin.with_extra_parameter(40)
            ),
        )

        # Range must not exceed the Nyquist frequency
        with pytest.raises(AssertionError):
            dsp.transforms.log_mel_spectrogram(
                self.speech,
                range_hz=[20, 30e3],
                n_bands=10,
                generate_plot=False,
                stft_parameters=None,
            )
        close("all")

    def test_log_mel_spectrogram_pure_tone_energy_at_correct_bin(self):
        """A pure tone's energy should be concentrated in the mel band
        whose (Hz-converted) center frequency is closest to the tone
        (plausibility -- filter overlap and STFT leakage spread some
        energy into neighboring bands, so this checks the argmax bin only).

        """
        fs = 8_000
        t = np.arange(8_000) / fs
        freq = 1_000.0
        x = np.sin(2 * np.pi * freq * t)
        sig = dsp.Signal(None, x[:, None], fs)

        _, f_mel, log_mel_sp = dsp.transforms.log_mel_spectrogram(
            sig, n_bands=40, generate_plot=False
        )
        mean_energy = log_mel_sp.mean(axis=1)[:, 0]
        peak_idx = np.argmax(mean_energy)
        peak_center_hz = _mel_to_hz(f_mel[peak_idx])

        # Within the two neighboring bands' worth of frequency distance.
        neighbor_idx = min(peak_idx + 1, len(f_mel) - 1)
        band_width_hz = abs(_mel_to_hz(f_mel[neighbor_idx]) - peak_center_hz)
        assert abs(peak_center_hz - freq) <= band_width_hz

    def test_mel_filters(self):
        f = np.linspace(0, 24000, 2048)
        dsp.transforms.mel_filterbank(
            f_hz=f, range_hz=None, n_bands=30, normalize=False
        )
        dsp.transforms.mel_filterbank(
            f_hz=f, range_hz=[1e3, 5e3], n_bands=10, normalize=False
        )
        dsp.transforms.mel_filterbank(f_hz=f, range_hz=None, n_bands=30, normalize=True)

    def test_mel_filterbank_center_frequencies_match_closed_form(self):
        """The returned center-frequency vector is an even split of the mel
        scale (`2595*log10(1+f/700)`) between the range bounds -- not the
        (frequency-bin-snapped) `bands_hz` used to build the filters
        themselves. This is recomputed independently here, not via the
        internal `_hz2mel`/`_mel2hz` helpers.

        """
        f = np.linspace(0, 24000, 2048)
        range_hz = [100.0, 8000.0]
        n_bands = 12
        _, centers_mel = dsp.transforms.mel_filterbank(
            f_hz=f, range_hz=range_hz, n_bands=n_bands, normalize=False
        )

        range_mel = _hz_to_mel(np.asarray(range_hz))
        expected = np.linspace(range_mel[0], range_mel[1], n_bands + 2)[1:-1]
        np.testing.assert_allclose(centers_mel, expected, rtol=1e-12)

    def test_mel_filterbank_matches_librosa(self):
        """Soft comparison against `librosa.filters.mel` using the matching
        HTK mel-scale convention (`htk=True`) and no filter-area
        normalization on either side, skipped entirely if librosa is not
        installed.

        """
        try:
            import librosa  # type: ignore
        except ImportError:
            return

        sr = 16000
        n_fft = 2048
        n_bands = 20
        f = np.linspace(0, sr / 2, n_fft // 2 + 1)
        dsp_filters, dsp_centers_mel = dsp.transforms.mel_filterbank(
            f_hz=f, range_hz=None, n_bands=n_bands, normalize=False
        )
        librosa_filters = librosa.filters.mel(
            sr=sr, n_fft=n_fft, n_mels=n_bands, htk=True, norm=None
        )
        # Both are triangular filters over the same frequency axis;
        # compare where their peaks land rather than exact amplitudes,
        # since edge/snapping conventions differ between the two
        # implementations.
        dsp_peaks = np.argmax(dsp_filters, axis=1)
        librosa_peaks = np.argmax(librosa_filters, axis=1)
        np.testing.assert_allclose(dsp_peaks, librosa_peaks, atol=2)

        librosa_centers_hz = _mel_to_hz(dsp_centers_mel)
        assert np.all(librosa_centers_hz > 0)

    def test_mel_filterbank_invalid_parameters_raise(self):
        f = np.linspace(0, 24000, 2048)
        with pytest.raises(AssertionError):
            dsp.transforms.mel_filterbank(f_hz=np.zeros((2, 2)))
        with pytest.raises(AssertionError):
            dsp.transforms.mel_filterbank(f_hz=f, range_hz=[100, 30000])
        with pytest.raises(AssertionError):
            dsp.transforms.mel_filterbank(f_hz=f, range_hz=[-10, 8000])

    def test_plot_waterfall(self):
        dsp.transforms.plot_waterfall(self.speech)
        with pytest.raises(AssertionError):
            dsp.transforms.plot_waterfall(self.speech, dynamic_range_db=-10)
        dsp.transforms.plot_waterfall(
            self.speech,
            stft_parameters=dict(
                window_type=dsp.Window.Chebwin.with_extra_parameter(40)
            ),
        )

    def test_mfcc(self):
        t, f, s = self.speech.get_spectrogram()

        mels, _ = dsp.transforms.mel_filterbank(f, [20, 10e3], n_bands=4)
        t, mel, mf, fig, ax = dsp.transforms.mfcc(self.speech, mel_filters=mels)
        t, mel, mf = dsp.transforms.mfcc(self.speech, generate_plot=False)

    def test_mfcc_distinguishes_different_tones(self):
        """MFCC coefficients are a DCT of the log-mel spectrum, so a single
        spectral peak's energy is not concentrated in one cepstral bin the
        way it is in the mel/chroma domain themselves -- there is no single
        "correct bin" to check. This is scoped down to the weaker but still
        meaningful plausibility property that two clearly different pure
        tones produce distinguishable (non-identical, finite) MFCC vectors.

        """
        fs = 8_000
        t = np.arange(4_000) / fs

        def make_signal(freq):
            x = np.sin(2 * np.pi * freq * t)
            return dsp.Signal(None, x[:, None], fs)

        _, _, mf_low = dsp.transforms.mfcc(make_signal(300.0), generate_plot=False)
        _, _, mf_high = dsp.transforms.mfcc(make_signal(2000.0), generate_plot=False)

        assert np.all(np.isfinite(mf_low)) and np.all(np.isfinite(mf_high))
        assert not np.allclose(mf_low, mf_high)

    def test_istft(self):
        # This would most likely fail if padding=False or detrend=True
        t, f, sp = self.speech.get_spectrogram()
        speech_rec = dsp.transforms.istft(sp, original_signal=self.speech)
        assert np.all(np.isclose(self.speech.time_data, speech_rec.time_data))

        speech_rec = dsp.transforms.istft(
            sp,
            parameters=self.speech.spectrogram_parameters,
            sampling_rate_hz=self.speech.sampling_rate_hz,
        )
        assert np.all(
            np.isclose(self.speech.time_data, speech_rec.time_data[: len(self.speech)])
        )

        # With longer fft length than window
        wl = 512
        self.speech = self.speech.set_spectrogram_parameters(
            window_length_samples=wl, fft_length_samples=wl * 2
        )
        t, f, sp = self.speech.get_spectrogram()
        speech_rec = dsp.transforms.istft(sp, original_signal=self.speech)
        assert np.all(np.isclose(self.speech.time_data, speech_rec.time_data))

        speech_rec = dsp.transforms.istft(
            sp,
            parameters=self.speech.spectrogram_parameters,
            sampling_rate_hz=self.speech.sampling_rate_hz,
        )
        assert np.all(
            np.isclose(self.speech.time_data, speech_rec.time_data[: len(self.speech)])
        )

    def test_chroma(self):
        dsp.transforms.chroma_stft(self.speech.copy())
        dsp.transforms.chroma_stft(self.speech.copy(), plot_channel=0)

    def test_chroma_stft_pure_tone_at_correct_note(self):
        """A pure 440 Hz tone is concert pitch A4 (MIDI 69), which is note
        index `69 % 12 == 9` in the returned chroma vector (index 0 = C,
        per the docstring's note ordering). This is a closed-form check
        against the standard 12-tone-equal-temperament pitch mapping.

        """
        fs = 8_000
        t = np.arange(8_000) / fs
        x = np.sin(2 * np.pi * 440.0 * t)
        sig = dsp.Signal(None, x[:, None], fs)

        _, chroma, _ = dsp.transforms.chroma_stft(sig)
        mean_energy_per_note = chroma.mean(axis=1)[:, 0]
        assert np.argmax(mean_energy_per_note) == 9

    def test_chroma_stft_invalid_parameters_raise(self):
        with pytest.raises(AssertionError):
            dsp.transforms.chroma_stft(self.speech.copy(), tuning_a_hz=0)
        with pytest.raises(AssertionError):
            dsp.transforms.chroma_stft(self.speech.copy(), compression=0)

    def test_cwt(self):
        query_f = np.linspace(100, 200, 50)
        morlet = dsp.transforms.MorletWavelet(b=None, h=3, step=1e-3)
        dsp.transforms.cwt(self.speech, query_f, morlet, False)
        dsp.transforms.cwt(self.speech, query_f, morlet, True)

    def test_morlet_wavelet_rust_backend_parity(self):
        from dsptoolbox.transforms.wavelets import _morlet_wavelet_python

        try:
            from dsptoolbox._rust import morlet_wavelet
        except ImportError:
            pytest.skip("Rust extension is not available")

        wavelet = dsp.transforms.MorletWavelet(b=None, h=3, step=1e-3)
        _, base = wavelet.get_base_wavelet()
        for frequency in (100.0, 150.0, 200.0):
            scale = wavelet.get_center_frequency() / frequency * 8000
            inds = np.arange(scale * (wavelet.bounds[1] - wavelet.bounds[0]) + 1)
            inds /= scale * wavelet.step
            expected = _morlet_wavelet_python(base, inds)
            actual = morlet_wavelet(base, inds)
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
            np.testing.assert_allclose(
                wavelet.get_wavelet(frequency, 8000), expected, rtol=1e-12, atol=1e-12
            )

    def test_squeeze_scale_rust_backend_parity(self):
        from dsptoolbox.transforms.wavelets import _squeeze_scale_python

        try:
            from dsptoolbox._rust import squeeze_scale
        except ImportError:
            pytest.skip("Rust extension is not available")

        rng = np.random.default_rng(0)
        for n_frequencies, n_times in ((7, 2), (7, 3), (7, 31), (1, 31)):
            edges = np.linspace(0.1, 3.0, n_frequencies + 1)
            scale = rng.normal(size=(n_times, 2)) + 1j * rng.normal(size=(n_times, 2))
            scale[1, 0] = 0.0
            start = rng.normal(size=(n_frequencies, n_times, 2)) + 0j
            expected, actual = start.copy(), start.copy()
            _squeeze_scale_python(expected, scale, edges, 0.3, 1.7)
            squeeze_scale(actual, scale, edges, 0.3, 1.7)
            assert not np.allclose(expected, start) or n_times == 2
            np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    @pytest.fixture(params=["rust", "python"])
    def squeezing_backend(self, request, monkeypatch):
        from dsptoolbox.transforms import wavelets

        if request.param == "python":
            monkeypatch.setattr(wavelets, "_squeeze_scale_rust", None)
        elif wavelets._squeeze_scale_rust is None:
            pytest.skip("Rust extension is not available")

    @pytest.mark.parametrize("frequency", [300.0, 1000.0, 4000.0, 12000.0, 18000.0])
    @pytest.mark.parametrize("bins_per_octave", [3, 12, 36])
    def test_synchrosqueezed_tone(self, squeezing_backend, frequency, bins_per_octave):
        """A tone moves to its own frequency (also close to Nyquist), with the
        level that it has without synchrosqueezing, for any frequency grid."""
        fs = 48_000
        x = np.cos(2 * np.pi * frequency * np.arange(6000) / fs)
        offsets = np.arange(-9 * bins_per_octave, 6 * bins_per_octave)
        query_f = frequency * 2.0 ** (offsets / bins_per_octave)
        query_f = query_f[(query_f > 100) & (query_f < 0.47 * fs)]
        morlet = dsp.transforms.MorletWavelet(h=3)
        sync = dsp.transforms.cwt(
            dsp.Signal(None, x, fs), query_f, morlet, synchrosqueezed=True
        )[:, 2800:3200, 0]
        tone = np.argmin(np.abs(query_f - frequency))
        assert np.all(np.argmax(np.abs(sync), axis=0) == tone)
        # Close to Nyquist, the mirrored frequency of the real tone disturbs
        # the widest wavelets, so that some of them end up right beside it
        near = slice(max(tone - 1, 0), tone + 2)
        level = np.abs(np.sum(sync[near], axis=0))
        np.testing.assert_allclose(level, 0.5, rtol=0.02)
        assert np.max(np.abs(np.delete(sync, near, axis=0)), initial=0) < 0.01

    def test_synchrosqueezed_order_of_frequencies(self, squeezing_backend):
        signal = self.speech.pad_trim(2000)
        morlet = dsp.transforms.MorletWavelet(h=3)
        query_f = np.geomspace(100, 3000, 40)
        up = dsp.transforms.cwt(signal, query_f, morlet, synchrosqueezed=True)
        down = dsp.transforms.cwt(signal, query_f[::-1], morlet, synchrosqueezed=True)
        np.testing.assert_allclose(down[::-1], up, rtol=1e-12, atol=1e-15)

    def test_synchrosqueezed_normalization(self, squeezing_backend):
        """Eq. (2.4) is a density: its integral over angular frequency gives
        the tone times a constant of the wavelet, for any frequency grid. The
        constant is the integral of the wavelet's spectrum over ln(f)."""
        fs = 16_000
        x = np.cos(2 * np.pi * 1000.0 * np.arange(4000) / fs)
        morlet = dsp.transforms.MorletWavelet(h=3)
        log_f = np.linspace(np.log(0.05), np.log(20), 20_000)
        spectrum = np.exp(-(np.pi**2) * morlet.b * (np.exp(log_f) - 1) ** 2)
        expected = 0.5 * np.trapezoid(spectrum, log_f)
        for n in (60, 240):
            query_f = np.geomspace(100, 7000, n)
            density = dsp.transforms.cwt(
                dsp.Signal(None, x, fs),
                query_f,
                morlet,
                synchrosqueezed=True,
                apply_synchrosqueezed_normalization=True,
            )[:, 2000, 0]
            total = np.sum(density * 2 * np.pi * np.gradient(query_f))
            np.testing.assert_allclose(np.abs(total), expected, rtol=0.02)

    def test_cwt_peak_at_true_frequency(self):
        """The scalogram's magnitude, at a time sample away from the
        signal's edges, should peak at the queried frequency nearest the
        pure tone actually present (plausibility -- wavelet time-frequency
        resolution trade-offs mean this isn't an exact closed form, but a
        sufficiently narrow-band Morlet wavelet localizes the peak tightly).

        """
        fs = 8_000
        t = np.arange(4_000) / fs
        freq = 500.0
        x = np.sin(2 * np.pi * freq * t)
        sig = dsp.Signal(None, x[:, None], fs)

        query_f = np.linspace(100, 1000, 46)
        morlet = dsp.transforms.MorletWavelet(b=None, h=8, step=1e-3)
        scalogram = dsp.transforms.cwt(sig, query_f, morlet, channel=None)

        mid = len(sig) // 2
        magnitude = np.abs(scalogram[:, mid, 0])
        peak_freq = query_f[np.argmax(magnitude)]

        bin_width = query_f[1] - query_f[0]
        assert abs(peak_freq - freq) <= bin_width

    def test_vqt_peak_near_true_frequency(self):
        """Same plausibility property as the CWT test, but for the VQT's
        logarithmically-spaced frequency bins: the peak bin should be
        within one bin (a ratio of `2**(1/bins_per_octave)`) of the tone's
        true frequency.

        """
        fs = 8_000
        t = np.arange(8_000) / fs
        freq = 440.0
        x = np.sin(2 * np.pi * freq * t)
        sig = dsp.Signal(None, x[:, None], fs)

        bins_per_octave = 24
        f, vq = dsp.transforms.vqt(sig, octaves=(1, 5), bins_per_octave=bins_per_octave)
        mid = len(sig) // 2
        magnitude = np.abs(vq[:, mid, 0])
        peak_freq = f[np.argmax(magnitude)]

        bin_ratio = 2 ** (1 / bins_per_octave)
        assert (freq / bin_ratio) <= peak_freq <= (freq * bin_ratio)

    @pytest.mark.parametrize("gamma", [0.0, 50.0])
    @pytest.mark.parametrize("bins_per_octave", [12, 24])
    @pytest.mark.parametrize("fs", [44_100, 96_000])
    def test_vqt_frequencies_and_bandwidths(self, fs, bins_per_octave, gamma):
        """The response of every bin to an impulse is its kernel: its center
        frequency and its bandwidth, which `gamma` extends by the same amount
        in all octaves.

        """
        td = np.zeros((fs, 1))
        td[fs // 2] = 1.0
        f, vq = dsp.transforms.vqt(
            dsp.Signal(None, td, fs),
            gamma=gamma,
            octaves=(1, 7),
            bins_per_octave=bins_per_octave,
        )
        np.testing.assert_allclose(f[0], 440 * 2 ** (-3 - 9 / 12))
        np.testing.assert_allclose(f[1:] / f[:-1], 2 ** (1 / bins_per_octave))
        assert vq.shape == (len(f), fs, 1)

        bandwidth = f * (2 ** (1 / bins_per_octave) - 1) + gamma
        for k in range(0, len(f), 5):
            kernel = vq[k, :, 0]
            magnitude = np.abs(kernel)
            # Effective noise bandwidth of a Hann window: 1.5 / duration
            enbw = fs * np.sum(magnitude**2) / np.sum(magnitude) ** 2
            np.testing.assert_allclose(enbw, 1.5 * bandwidth[k], rtol=0.05)
            # The level of the impulse is the inverse of half of the length
            np.testing.assert_allclose(
                np.max(magnitude), 2 * bandwidth[k] / fs, rtol=0.05
            )
            spectrum = np.abs(np.fft.fft(kernel, 4 * fs))
            center = np.argmax(spectrum) / 4
            assert abs(center - f[k]) < 0.05 * bandwidth[k] + 0.25

    def test_vqt_level_of_a_tone(self):
        fs = 48_000
        td = np.sin(2 * np.pi * 440 * np.arange(fs) / fs)[:, None]
        for gamma in (0.0, 50.0):
            f, vq = dsp.transforms.vqt(dsp.Signal(None, td, fs), gamma=gamma)
            magnitude = np.abs(vq[:, fs // 2, 0])
            np.testing.assert_allclose(f[np.argmax(magnitude)], 440)
            np.testing.assert_allclose(np.max(magnitude), 0.5, rtol=0.01)

    def test_hilbert(self):
        speech = self.speech.copy()
        speech.constrain_amplitude = False
        s = dsp.transforms.hilbert(speech)
        s = s.time_data + s.time_data_imaginary * 1j
        s2 = speech.time_data

        s2 = hilbert(s2, axis=0)
        np.testing.assert_allclose(s, s2)

        # Now other length (even vs. odd)
        s = dsp.transforms.hilbert(speech.pad_trim(len(speech) - 1))
        s = s.time_data + s.time_data_imaginary * 1j
        s2 = speech.time_data[:-1, ...]

        s2 = hilbert(s2, axis=0)
        np.testing.assert_allclose(s, s2)

        # Functionality for multiband signals
        s_mb = dsp.filterbanks.linkwitz_riley_crossovers(
            [400], 2, speech.sampling_rate_hz
        ).filter_signal(speech)
        dsp.transforms.hilbert(s_mb)

    def test_stereo_mid_side(self):
        sp = self.speech.append_signals([self.speech])
        sp_aft = dsp.transforms.stereo_mid_side(sp, True)
        sp_aft = dsp.transforms.stereo_mid_side(sp_aft, False)
        assert np.all(np.isclose(sp.time_data, sp_aft.time_data))

    def test_laguerre(self):
        sp = self.speech.pad_trim(128)
        dsp.transforms.laguerre(sp, dsp.WarpingFactor.Custom.with_factor(-0.7))
        dsp.transforms.laguerre(sp, dsp.WarpingFactor.Erb)

    def test_laguerre_rust_backend_parity(self):
        from dsptoolbox.transforms.warping import _laguerre_python

        try:
            from dsptoolbox._rust import laguerre
        except ImportError:
            pytest.skip("Rust extension is not available")

        for shape in ((3, 1), (31, 2), (128, 4)):
            rng = np.random.default_rng(sum(shape))
            for warping_factor in (-0.7, 0.4):
                contiguous = rng.normal(size=shape)
                for time_data in (contiguous, np.asfortranarray(contiguous)):
                    expected = _laguerre_python(time_data, warping_factor)
                    actual = laguerre(time_data, warping_factor)
                    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)

    def test_laguerre_round_trip_is_identity(self):
        """Per the docstring, applying `laguerre` with a warping factor and
        then again with its negation must reconstruct the original signal
        (round-trip identity). Verified empirically to be exact to machine
        precision for a decaying, IR-like signal (a signal with substantial
        energy right at the buffer edge does not round-trip cleanly, since
        the underlying recursive filter chain needs samples beyond the
        buffer to fully invert -- this is expected of any IIR-based warp
        applied to a finite window, not a bug).

        """
        fs = 8_000
        n = 256
        t = np.arange(n) / fs
        rng = np.random.default_rng(2)
        decay = np.exp(-t * 3000)
        td = (rng.normal(0, 1, n) * decay)[:, None]
        sig = dsp.Signal(None, td, fs)
        sig.constrain_amplitude = False

        for warping_factor in (0.4, -0.6):
            warped = dsp.transforms.laguerre(
                sig, dsp.WarpingFactor.Custom.with_factor(warping_factor)
            )
            unwarped = dsp.transforms.laguerre(
                warped, dsp.WarpingFactor.Custom.with_factor(-warping_factor)
            )
            np.testing.assert_allclose(unwarped.time_data[:, 0], td[:, 0], atol=1e-9)

    def test_laguerre_invalid_parameters_raise(self):
        with pytest.raises(ValueError):
            dsp.WarpingFactor.Custom.with_factor(1.0)
        with pytest.raises(ValueError):
            dsp.WarpingFactor.Custom.with_factor(-1.0)

    def test_warp(self):
        s = dsp.ImpulseResponse(
            join(os.path.dirname(__file__), "..", "example_data", "rir.wav")
        )
        dsp.transforms.warp(s, dsp.WarpingFactor.Custom.with_factor(-0.6), True, 2**8)
        dsp.transforms.warp(s, dsp.WarpingFactor.Custom.with_factor(0.6), False, 2**8)

        # warping scales
        for scale in (
            dsp.WarpingFactor.Bark,
            dsp.WarpingFactor.BarkInverse,
            dsp.WarpingFactor.Erb,
            dsp.WarpingFactor.ErbInverse,
        ):
            dsp.transforms.warp(s, scale, False, 2**7)

    def test_warp_round_trip_is_identity(self):
        """`warp` states: "To pre-warp a signal, pass a negative
        `warping_factor`. To de-warp it, use the same positive
        `warping_factor`." -- i.e. `warp(warp(x, -lambda), lambda)` should
        reconstruct `x` (round-trip identity, `shift_ir=False` to avoid the
        non-invertible start-detection/rolling step). Verified empirically
        to be exact to machine precision for a decaying, IR-like signal
        (see `test_laguerre_round_trip_is_identity` for why a signal with
        energy at the buffer's edge would not round-trip as cleanly).

        """
        fs = 8_000
        n = 512
        t = np.arange(n) / fs
        rng = np.random.default_rng(1)
        decay = np.exp(-t * 3000)
        td = (rng.normal(0, 1, n) * decay)[:, None]
        ir = dsp.ImpulseResponse(None, td, fs)
        ir.constrain_amplitude = False

        for warping_factor in (0.3, -0.5, 0.7):
            warped = dsp.transforms.warp(
                ir, dsp.WarpingFactor.Custom.with_factor(-warping_factor), False, n
            )
            unwarped = dsp.transforms.warp(
                warped, dsp.WarpingFactor.Custom.with_factor(warping_factor), False, n
            )
            np.testing.assert_allclose(unwarped.time_data[:, 0], td[:, 0], atol=1e-9)

    def test_warp_invalid_parameters_raise(self):
        with pytest.raises(ValueError):
            dsp.WarpingFactor.Custom.with_factor(1.0)
        # Only Custom carries an explicit factor, and it is required
        with pytest.raises(ValueError):
            dsp.WarpingFactor.Erb.with_factor(0.5)
        with pytest.raises(ValueError):
            dsp.WarpingFactor.Custom.get_factor(48_000)

    def test_warp_filter(self):
        i = dsp.Filter.iir_filter(
            3,
            100.0,
            type_of_pass=dsp.FilterPassType.Highpass,
            filter_design_method=dsp.IirDesignMethod.Butterworth,
            sampling_rate_hz=24000,
        )
        dsp.transforms.warp_filter(i, dsp.WarpingFactor.Custom.with_factor(-0.6))
        dsp.transforms.warp_filter(i, dsp.WarpingFactor.Bark)

    def test_warp_filter_fixed_points_at_dc_and_nyquist(self):
        """Per the docstring, poles/zeros are transformed via the Oppenheim
        allpass frequency-warping pole map
        `p_new = (warping_factor + p) / (1 + warping_factor * p)`. This map
        has `p=1` (DC, f=0) and `p=-1` (Nyquist) as fixed points for any
        warping factor -- verified here to be an exact closed-form
        invariant of the transform, for both signs of warping factor.

        """
        fs = 8_000
        zeros = np.array([1.0, -1.0, 0.3 + 0.2j, 0.3 - 0.2j])
        poles = np.array([1.0, -1.0, 0.5 + 0.1j, 0.5 - 0.1j])
        filt = dsp.Filter.from_zpk(zeros, poles, 1.0, fs)

        for warping_factor in (0.3, -0.6):
            warped = dsp.transforms.warp_filter(
                filt, dsp.WarpingFactor.Custom.with_factor(warping_factor)
            )
            zw, pw, _ = warped.get_coefficients(dsp.FilterCoefficientsType.Zpk)
            assert np.any(np.isclose(zw, 1.0)) and np.any(np.isclose(zw, -1.0))
            assert np.any(np.isclose(pw, 1.0)) and np.any(np.isclose(pw, -1.0))

    @pytest.mark.parametrize("warping_factor", [-0.6, 0.3])
    def test_warp_filter_maps_the_magnitude_response(self, warping_factor):
        """|H_warped(e^jw)| = |H(e^jw')| with the allpass frequency map
        e^jw' = (e^jw - lambda) / (1 - lambda e^jw), including the gain."""
        fs = 24_000
        filt = dsp.Filter.iir_filter(
            4,
            [300.0, 2_000.0],
            type_of_pass=dsp.FilterPassType.Bandpass,
            filter_design_method=dsp.IirDesignMethod.Butterworth,
            sampling_rate_hz=fs,
        )
        warped = dsp.transforms.warp_filter(
            filt, dsp.WarpingFactor.Custom.with_factor(warping_factor)
        )
        w = np.linspace(0.01, np.pi - 0.01, 500)
        z = np.exp(1j * w)
        w_mapped = np.angle((z - warping_factor) / (1 - warping_factor * z))
        zo, po, ko = filt.get_coefficients(dsp.FilterCoefficientsType.Zpk)
        zw, pw, kw = warped.get_coefficients(dsp.FilterCoefficientsType.Zpk)
        h_original = freqz_zpk(zo, po, ko, worN=w_mapped)[1]
        h_warped = freqz_zpk(zw, pw, kw, worN=w)[1]
        np.testing.assert_allclose(
            np.abs(h_warped), np.abs(h_original), rtol=1e-6, atol=1e-9
        )

    def test_warp_filter_invalid_parameters_raise(self):
        with pytest.raises(ValueError):
            dsp.WarpingFactor.Custom.with_factor(1.0)
        with pytest.raises(ValueError):
            dsp.WarpingFactor.Custom.with_factor(-1.0)

    def test_lpc(self):
        speech = self.speech.resample(8000)
        dsp.transforms.lpc(speech, 10, 1024, False, True, 512)
        dsp.transforms.lpc(speech, 10, 1024, True, True, 512)

        dsp.transforms.lpc(speech, 10, 1024, False, False, 512)
        dsp.transforms.lpc(speech, 10, 1024, True, False, 512)

    def test_lpc_recovers_known_ar_coefficients(self):
        """A synthetic AR(2) resonator process `x[n] = a1*x[n-1] + a2*x[n-2]
        + noise[n]` with known coefficients (built independently via
        `scipy.signal.lfilter`, not the library's own AR estimator) should
        have its coefficients recovered closely by the Yule-Walker method.
        LPC estimation from finite noisy data is not bit-exact, hence the
        (still tight) relative tolerance rather than an exact match.

        """
        from scipy.signal import lfilter

        fs = 8_000
        order = 2
        r = 0.9
        theta = 2 * np.pi * 500 / fs
        a1 = 2 * r * np.cos(theta)
        a2 = -(r**2)
        true_a = np.array([1.0, -a1, -a2])

        rng = np.random.default_rng(0)
        n = 20_000
        noise = rng.normal(0, 1, n)
        x = lfilter([1.0], true_a, noise)[2_000:]  # discard transient

        sig = dsp.Signal(None, x[:, None], fs)
        a, _ = dsp.transforms.lpc(
            sig, order, window_length_samples=len(x), use_burg_method=False
        )
        np.testing.assert_allclose(a[:, 0, 0], true_a, rtol=0.05)

    def test_dft(self):
        s = self.speech.pad_trim(20_000)
        s.spectrum_method = dsp.SpectrumMethod.FFT
        f, spectrum = s.get_spectrum()

        select = slice(20, 40)
        dft = dsp.transforms.dft(s, f[select])
        np.testing.assert_allclose(dft, spectrum[select, ...])

    def test_spectrum_via_filterbank(self):
        s = self.speech.pad_trim(20_000)
        freqs = np.asarray([500, 550, 1000])
        # Linear
        spec1 = dsp.transforms.spectrum_via_filterbank(s, freqs, None, 20.0, 8, False)
        dsp.transforms.spectrum_via_filterbank(s, freqs, None, 20.0, 8, True)

        s_multi = s.append_signals([s.copy()])
        spec2 = dsp.transforms.spectrum_via_filterbank(
            s_multi, freqs, None, 20.0, 8, False
        )
        np.testing.assert_allclose(spec1.spectral_data[:, 0], spec2.spectral_data[:, 0])
        np.testing.assert_allclose(spec1.spectral_data[:, 0], spec2.spectral_data[:, 1])

        # Log
        spec2 = dsp.transforms.spectrum_via_filterbank(
            s_multi, freqs, 0.5, None, 8, False
        )
        with pytest.raises(AssertionError):
            spec2 = dsp.transforms.spectrum_via_filterbank(
                s_multi, freqs, 0.5, 10, 8, False
            )
        with pytest.raises(AssertionError):
            spec2 = dsp.transforms.spectrum_via_filterbank(
                s_multi, freqs, -0.5, None, 8, False
            )
        with pytest.raises(AssertionError):
            spec2 = dsp.transforms.spectrum_via_filterbank(
                s_multi, freqs, None, -10, 8, False
            )

    def test_warp_accepts_integer_and_numpy_warping_factors(self):
        """The factor used to be validated with `type(x) is float`, which
        rejects an int and every numpy float.

        """
        ir = dsp.ImpulseResponse.from_time_data(np.eye(64, 1), 8_000)
        custom = dsp.WarpingFactor.Custom.with_factor
        reference = dsp.transforms.warp(ir, custom(0.3), False).time_data
        for factor in (np.float64(0.3), np.float32(0.3)):
            np.testing.assert_allclose(
                dsp.transforms.warp(ir, custom(factor), False).time_data,
                reference,
                atol=1e-6,
            )
        # An integer factor of 0 is the identity warp
        np.testing.assert_allclose(
            dsp.transforms.warp(ir, custom(0), False).time_data,
            ir.time_data,
            atol=1e-12,
        )

    def test_warping_factor_scales_are_symmetric(self):
        """The inverse members must resolve to exactly the negated factor of
        their forward counterpart, so that a warp/dewarp pair cancels.

        """
        fs = 44_100
        for forward, inverse in (
            (dsp.WarpingFactor.Bark, dsp.WarpingFactor.BarkInverse),
            (dsp.WarpingFactor.Erb, dsp.WarpingFactor.ErbInverse),
        ):
            assert forward.get_factor(fs) == -inverse.get_factor(fs)
            assert abs(forward.get_factor(fs)) < 1.0


@pytest.mark.parametrize("n,delay", [(4096, 0), (4096, 37), (4097, 37), (2001, 500)])
def test_complex_cepstrum_of_a_reflection(n, delay):
    """x = δ(n - d) + a·δ(n - d - m): with the delay removed, the complex
    cepstrum has a·(-1)^(k+1)·a^(k-1)/k at k·m. The unwrapped phase makes it
    correct for any delay (the principal-value log was not), and the signal
    is recovered exactly, also after liftering the reflection away."""
    fs, m, a = 48_000, 96, 0.5
    x = np.zeros(n)
    x[delay] = 1.0
    x[delay + m] = a
    s = dsp.Signal(None, x, fs)
    c, d = dsp.transforms.cepstrum(s, True, remove_delay=True)
    assert d.tolist() == [delay]
    np.testing.assert_allclose(
        c[[m, 2 * m, 3 * m], 0].real, [a, -(a**2) / 2, a**3 / 3], atol=1e-6
    )
    back = dsp.transforms.from_complex_cepstrum(c, fs, d).time_data[:, 0]
    np.testing.assert_allclose(back, x, atol=1e-10)
    # without removing the delay it is still invertible
    c2 = dsp.transforms.cepstrum(s, True)
    np.testing.assert_allclose(
        dsp.transforms.from_complex_cepstrum(c2, fs).time_data[:, 0], x, atol=1e-10
    )
    # liftering the reflection (all its rahmonics) removes it
    lift = c.copy()
    for k in range(1, (n // 2) // m):
        lift[k * m - 1 : k * m + 2] = 0
    y = dsp.transforms.from_complex_cepstrum(lift, fs, d).time_data[:, 0]
    assert np.argmax(np.abs(y)) == delay and abs(y[delay + m]) < 1e-3


def test_complex_cepstrum_noise_round_trip():
    rng = np.random.default_rng(0)
    for n in (2000, 2001):
        x = rng.standard_normal((n, 2))
        s = dsp.Signal(None, x, 48_000)
        c, d = dsp.transforms.cepstrum(s, True, remove_delay=True)
        back = dsp.transforms.from_complex_cepstrum(c, 48_000, d).time_data
        np.testing.assert_allclose(back, x, atol=1e-9)


@pytest.mark.parametrize(
    "window_length, fft_length, overlap, padding, scaling",
    [
        (256, None, 75.0, True, dsp.SpectrumScaling.FFTBackward),
        (256, None, 50.0, True, dsp.SpectrumScaling.FFTOrthogonal),
        (256, 512, 50.0, True, dsp.SpectrumScaling.FFTForward),
        (200, 512, 75.0, True, dsp.SpectrumScaling.FFTBackward),
    ],
)
def test_istft_round_trip(window_length, fft_length, overlap, padding, scaling):
    """For a length that is no multiple of the hop, and several channels."""
    x = np.random.default_rng(0).normal(0, 0.1, (3001, 2))
    s = dsp.Signal(None, x, 8000).set_spectrogram_parameters(
        window_length_samples=window_length,
        fft_length_samples=fft_length,
        overlap_percent=overlap,
        padding=padding,
        scaling=scaling,
    )
    y = dsp.transforms.istft(s.get_spectrogram()[2], original_signal=s)
    np.testing.assert_allclose(y.time_data, x, atol=1e-13)


def test_stft_of_a_stationary_sine():
    """An amplitude spectrum shows the rms value of a sine that lies on a bin,
    in every frame, whatever the window is."""
    fs, amplitude = 8000, 0.5
    x = amplitude * np.sin(2 * np.pi * 1000 * np.arange(4096) / fs)
    for window in (dsp.Window.Hann, dsp.Window.Blackman, dsp.Window.Boxcar):
        s = dsp.Signal(None, x, fs).set_spectrogram_parameters(
            window_length_samples=256,
            window_type=window,
            padding=False,
            scaling=dsp.SpectrumScaling.AmplitudeSpectrum,
        )
        _, f, stft = s.get_spectrogram()
        np.testing.assert_allclose(
            np.abs(stft[np.argmin(np.abs(f - 1000)), :, 0]),
            amplitude / np.sqrt(2),
            rtol=1e-6,
        )


@pytest.mark.parametrize("length, frames", [(256, 1), (383, 1), (384, 2), (1000, 6)])
def test_stft_without_padding_only_has_complete_frames(length, frames):
    x = np.random.default_rng(5).normal(0, 0.1, length)
    s = dsp.Signal(None, x, 8000).set_spectrogram_parameters(
        window_length_samples=256, overlap_percent=50, padding=False, detrend=False
    )
    t, _, stft = s.get_spectrogram()
    assert stft.shape[1] == len(t) == frames
    y = dsp.transforms.istft(stft, original_signal=s).time_data[:, 0]
    end = 128 * (frames - 1) + 256
    # The first and the last hop have no overlap with a second frame
    np.testing.assert_allclose(y[128 : end - 128], x[128 : end - 128], atol=1e-10)
    assert np.all(y[end:] == 0.0)


def test_stft_without_padding_needs_a_whole_window():
    s = dsp.Signal(None, np.zeros(200), 8000).set_spectrogram_parameters(
        window_length_samples=256, padding=False
    )
    with pytest.raises(AssertionError):
        s.get_spectrogram()


@pytest.mark.parametrize("length", [500, 501])
def test_analytic_signal_has_no_negative_frequencies(length):
    """Real part unchanged; one-sided spectrum, doubled except for DC (and
    Nyquist, which only exists for an even length)."""
    x = np.random.default_rng(1).normal(0.05, 0.1, (length, 2))
    s = dsp.transforms.hilbert(dsp.Signal(None, x, 8000))
    np.testing.assert_allclose(s.time_data, x, atol=1e-14)
    analytic = np.fft.fft(s.time_data + 1j * s.time_data_imaginary, axis=0)
    expected = np.fft.fft(x, axis=0)
    half = (length + 1) // 2
    expected[1:half] *= 2
    expected[length // 2 + 1 :] = 0
    np.testing.assert_allclose(analytic, expected, atol=1e-11)


def test_mid_side_is_reversible():
    x = np.random.default_rng(2).normal(0, 0.1, (100, 2))
    s = dsp.Signal(None, x, 8000)
    mid_side = dsp.transforms.stereo_mid_side(s, True)
    # Equal channels have no side signal, opposite ones no mid signal
    side = np.stack([x[:, 0], x[:, 0]], axis=1)
    y = dsp.transforms.stereo_mid_side(dsp.Signal(None, side, 8000), True)
    np.testing.assert_allclose(y.time_data[:, 1], 0.0, atol=1e-16)
    back = dsp.transforms.stereo_mid_side(mid_side, False)
    np.testing.assert_allclose(back.time_data, x, atol=1e-15)


@pytest.mark.parametrize(
    "window_length, overlap, window, scaling",
    [
        # The overlap is rounded to samples
        (1000, 90.0, dsp.Window.Hann, dsp.SpectrumScaling.FFTBackward),
        (255, 50.0, dsp.Window.Hann, dsp.SpectrumScaling.FFTBackward),
        (256, 0.0, dsp.Window.Boxcar, dsp.SpectrumScaling.FFTBackward),
        (256, 50.0, dsp.Window.Hann, dsp.SpectrumScaling.AmplitudeSpectrum),
        (255, 50.0, dsp.Window.Hann, dsp.SpectrumScaling.AmplitudeSpectralDensity),
    ],
)
def test_istft_round_trip_of_all_frame_layouts(window_length, overlap, window, scaling):
    x = np.random.default_rng(0).normal(0.05, 0.1, (4000, 2))
    s = dsp.Signal(None, x, 8000).set_spectrogram_parameters(
        window_length_samples=window_length,
        window_type=window,
        overlap_percent=overlap,
        scaling=scaling,
    )
    stft = s.get_spectrogram()[2]
    y = dsp.transforms.istft(stft, original_signal=s)
    np.testing.assert_allclose(y.time_data, x, atol=1e-12)


def test_istft_needs_a_phase():
    s = dsp.Signal(None, np.ones(4000) * 0.1, 8000).set_spectrogram_parameters(
        scaling=dsp.SpectrumScaling.PowerSpectrum
    )
    with pytest.raises(AssertionError):
        dsp.transforms.istft(s.get_spectrogram()[2], original_signal=s)
