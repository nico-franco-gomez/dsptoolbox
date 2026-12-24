import numpy as np
import pytest
from scipy import signal

import dsptoolbox as dsp
from dsptoolbox.standard._framed_signal_representation import _get_framed_signal

FS = 48000
WINDOW = 1024


@pytest.mark.parametrize(
    ("length", "frames"),
    [(1023, 0), (1024, 1), (1535, 1), (1536, 2), (1537, 2), (2048, 3)],
)
def test_only_complete_frames(length, frames):
    x = np.arange(length, dtype=float)[:, None]
    framed = _get_framed_signal(x, WINDOW, WINDOW // 2, False)
    assert framed.shape == (WINDOW, frames, 1)
    if frames:
        start = (frames - 1) * WINDOW // 2
        np.testing.assert_array_equal(framed[:, -1, 0], x[start : start + WINDOW, 0])


@pytest.mark.parametrize("average", ["Mean", "Median"])
@pytest.mark.parametrize("length", [1024, 4608, 5000, 5120])  # 1, 8, 8, 9 frames
def test_welch_equals_scipy(length, average):
    """Spectrum, cross-spectral matrix and transfer function."""
    rng = np.random.default_rng(3)
    x = rng.standard_normal((length, 2))
    x[:, 1] = 0.5 * x[:, 0] + 0.1 * x[:, 1]
    how = dict(fs=FS, window="hann", nperseg=WINDOW, detrend=False)
    how["average"] = average.lower()
    s = dsp.Signal(None, x, FS, constrain_amplitude=False)
    s = s.set_spectrum_parameters(
        method=dsp.SpectrumMethod.WelchPeriodogram,
        scaling=dsp.SpectrumScaling.PowerSpectralDensity,
        window_length_samples=WINDOW,
        window_type=dsp.Window.Hann,
        overlap_percent=50,
        detrend=False,
        average=dsp.SpectrumAverageMethod[average],
    )
    xx, yy = signal.welch(x, axis=0, **how)[1].T
    xy = signal.csd(x[:, 0], x[:, 1], **how)[1]
    spectrum = s.get_spectrum()[1]
    assert np.isrealobj(spectrum)
    np.testing.assert_allclose(spectrum, np.column_stack((xx, yy)))
    csm = s.get_csm()[1]
    np.testing.assert_allclose(np.abs(csm[:, 1, 0]), np.abs(xy))

    tf = dsp.transfer_functions.compute_transfer_function(
        s.get_channels(1),
        s.get_channels(0),
        WINDOW,
        dsp.transfer_functions.TransferFunctionType.H1,
    )
    np.testing.assert_allclose(tf.spectral_data[1:, 0], (xy / xx)[1:])
    np.testing.assert_allclose(
        tf.coherence[1:, 0].real, (np.abs(xy) ** 2 / xx / yy)[1:]
    )


def test_welch_of_a_short_signal():
    """Shorter than the window: a single frame with zeros at the end."""
    x = np.random.default_rng(4).standard_normal(700)
    s = dsp.Signal(None, x, FS, constrain_amplitude=False)
    s = s.set_spectrum_parameters(
        method=dsp.SpectrumMethod.WelchPeriodogram, window_length_samples=WINDOW
    )
    padded = dsp.Signal(
        None, np.r_[x, np.zeros(WINDOW - 700)], FS, constrain_amplitude=False
    )
    padded = padded.set_spectrum_parameters(
        method=dsp.SpectrumMethod.WelchPeriodogram, window_length_samples=WINDOW
    )
    spectrum = s.get_spectrum()[1]
    assert np.all(np.isfinite(spectrum)) and np.any(spectrum > 0)
    np.testing.assert_allclose(spectrum, padded.get_spectrum()[1])


@pytest.mark.parametrize("window", [255, 256])
def test_amplitude_scalings_of_welch(window):
    """The square root of the corresponding power scaling of SciPy, for even and
    odd lengths (which have no bin at Nyquist)."""
    x = np.random.default_rng(5).normal(0.05, 0.1, 4000)
    for kind, name in (("Spectrum", "spectrum"), ("SpectralDensity", "density")):
        _, expected = signal.welch(
            x, FS, "hann", window, noverlap=window // 2, scaling=name
        )
        for prefix, exponent in (("Power", 1.0), ("Amplitude", 0.5)):
            s = dsp.Signal(None, x, FS).set_spectrum_parameters(
                window_length_samples=window,
                scaling=dsp.SpectrumScaling[prefix + kind],
            )
            np.testing.assert_allclose(
                s.get_spectrum()[1][:, 0], expected**exponent, rtol=1e-9
            )


def test_detrending_removes_a_constant():
    """The mean has to be removed before the window spreads it."""
    s = dsp.Signal(None, np.full(9000, 0.5), FS)
    s = s.set_spectrum_parameters(scaling=dsp.SpectrumScaling.AmplitudeSpectrum)
    assert np.max(np.abs(s.get_spectrum()[1])) < 1e-12
    s = s.set_spectrogram_parameters(padding=False, detrend=True)
    assert np.max(np.abs(s.get_spectrogram()[2][:, :8])) < 1e-10


def test_smoothing_applies_to_welch():
    x = np.random.default_rng(6).normal(0, 0.1, 4000)
    s = dsp.Signal(None, x, FS)
    for scaling in (
        dsp.SpectrumScaling.AmplitudeSpectrum,
        dsp.SpectrumScaling.PowerSpectrum,
    ):
        exponent = 1 if scaling.is_amplitude_scaling() else 0.5
        raw = s.set_spectrum_parameters(scaling=scaling).get_spectrum()[1]
        smooth = s.set_spectrum_parameters(scaling=scaling, smoothing=3)
        np.testing.assert_allclose(
            smooth.get_spectrum()[1] ** exponent,
            dsp.tools.fractional_octave_smoothing(raw**exponent, None, 3),
        )


class TestCrossSpectralMatrix:
    @pytest.mark.parametrize("scaling", list(dsp.SpectrumScaling))
    @pytest.mark.parametrize("method", list(dsp.SpectrumMethod))
    @pytest.mark.parametrize("length", [1000, 1001])
    def test_diagonal_is_the_squared_spectrum(self, scaling, method, length):
        x = np.random.default_rng(7).normal(0.02, 0.1, (length, 2))
        s = dsp.Signal(None, x, FS).set_spectrum_parameters(
            method=method,
            scaling=scaling,
            pad_to_fast_length=False,
            window_length_samples=length // 4,
        )
        spectrum = np.abs(s.get_spectrum()[1])
        if scaling.is_amplitude_scaling():
            spectrum = spectrum**2
        csm = s.get_csm()[1]
        for channel in range(2):
            np.testing.assert_allclose(
                csm[:, channel, channel], spectrum[:, channel], rtol=1e-9, atol=1e-15
            )

    @pytest.mark.parametrize("method", list(dsp.SpectrumMethod))
    def test_phase_between_channels(self, method):
        """Also with the default (amplitude) scaling."""
        fs = 8000
        t = np.arange(fs)[:, None] / fs
        x = 0.1 * np.cos(2 * np.pi * 1000 * t + np.array([0.0, 1.0]))
        s = dsp.Signal(None, x, fs).set_spectrum_parameters(method=method)
        f, csm = s.get_csm()
        peak = np.argmin(np.abs(f - 1000))
        assert np.angle(csm[peak, 1, 0]) == pytest.approx(1.0, abs=1e-6)
        assert np.angle(csm[peak, 0, 1]) == pytest.approx(-1.0, abs=1e-6)

    def test_windowed_channels(self):
        """Every channel has its own window, and thus its own scaling."""
        x = np.zeros((1000, 2))
        x[100, 0] = 0.5
        x[300, 1] = 0.5
        ir, _ = dsp.transfer_functions.window_ir(dsp.ImpulseResponse(None, x, FS), 400)
        ir.spectrum_scaling = dsp.SpectrumScaling.PowerSpectralDensity
        spectrum = ir.get_spectrum()[1]
        csm = ir.get_csm()[1]
        for channel in range(2):
            np.testing.assert_allclose(csm[:, channel, channel], spectrum[:, channel])
