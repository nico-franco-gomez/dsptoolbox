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
