"""
Transforms of time signals: analytic signal, mid-side and linear prediction
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.signal import get_window, lfilter

from ..classes.impulse_response import ImpulseResponse
from ..classes.multibandsignal import MultiBandSignal
from ..classes.signal import Signal
from ..helpers.ar_estimation import _burg_ar_estimation, _yw_ar_estimation
from ..helpers.rng import RngLike, _get_rng
from ..standard._framed_signal_representation import (
    _get_framed_signal,
    _reconstruct_framed_signal,
)
from ..standard.enums import Window, WindowType


def hilbert(
    signal: Signal | ImpulseResponse | MultiBandSignal,
) -> Signal | ImpulseResponse | MultiBandSignal:
    """Compute the analytic signal using the hilbert transform of the real
    signal.

    Parameters
    ----------
    signal : `Signal`, `MultiBandSignal`
        Signal to convert.

    Returns
    -------
    analytic : `Signal`, `MultiBandSignal`
        Analytical signal.

    Notes
    -----
    - Since it is not causal, the whole time series must be passed
      through an FFT. This could take long or be too memory intensive depending
      on the size of the original signal and the computer.
    - The new `Signal` has the real part saved in `self.time_data` and the
      imaginary in `self.time_data_imaginary`. Complex time series can
      therefore be constructed with::

        complex_ts = Signal.time_data + Signal.time_data_imaginary*1j

    """
    if isinstance(signal, Signal):
        td = signal.time_data
        sp = np.fft.fft(td, axis=0)
        if len(td) % 2 == 0:
            nyquist = len(td) // 2
            sp[1:nyquist, :] *= 2
            sp[nyquist + 1 :, :] = 0
        else:
            sp[1 : (len(td) + 1) // 2, :] *= 2
            sp[(len(td) + 1) // 2 :, :] = 0

        return signal.copy_with_new_time_data(np.fft.ifft(sp, axis=0))
    elif type(signal) is MultiBandSignal:
        new_mb: MultiBandSignal = signal.copy()
        for ind, b in enumerate(new_mb):
            new_band = hilbert(b)
            assert isinstance(new_band, Signal)
            new_mb.bands[ind] = new_band
        return new_mb
    else:
        raise TypeError("Signal does not have a valid type")


def stereo_mid_side(signal: Signal, forward: bool) -> Signal:
    """This function converts a left-right stereo signal to its mid-side
    representation or the other way around. It is only available for
    two-channels signals.

    Parameters
    ----------
    signal : `Signal`
        Signal with two channels, i.e., left and right (in that order) or
        mid and side.
    forward : bool
        When `True`, left-right is converted to mid-side. When `False`,
        mid-side is turned into left-right.

    Returns
    -------
    new_sig : `Signal`
        Converted signal. Left (or mid) are always the first channel.

    """
    assert signal.number_of_channels == 2, "Signal must have exactly two channels"
    td = signal.time_data.copy()
    td[:, 0] = signal.time_data[:, 0] + signal.time_data[:, 1]
    td[:, 1] = signal.time_data[:, 0] - signal.time_data[:, 1]
    if forward:
        td /= 2
    return signal.copy_with_new_time_data(td)


def lpc(
    signal: Signal,
    order: int,
    window_length_samples: int,
    synthesize_encoded_signal: bool = False,
    use_burg_method: bool = False,
    hop_size_samples: int | None = None,
    window_type: WindowType = Window.Hann,
    rng: RngLike = None,
) -> (
    tuple[NDArray[np.float64], NDArray[np.float64]]
    | tuple[NDArray[np.float64], NDArray[np.float64], Signal]
):
    """Encode an input signal into its linear-predictive coding coefficients.
    This transforms the signal into source-filter representation and works
    best with inputs that can be modeled through the all-pole model.

    Parameters
    ----------
    signal : Signal
        Input to encode.
    order : int
        Order of the coefficients to use.
    window_length_samples : int
        Window length in samples.
    synthesize_encoded_signal : bool, optional
        When True, the encoded signal is synthesized and returned. To this end,
        white noise is always used as source. Pass False to avoid this
        computation. Default: False.
    use_burg_method : bool, optional
        Method to use for obtaining the LP coefficients. When `True`, Burg's method is
        used. Otherwise, Yule-Walker will be used. Default: `False`.
    hop_size_samples : int, None, optional
        Hop size to use from window to window. If None is passed, a hop size
        corresponding to 50% of the window length will be used. Default: None.
    window_type : WindowType, optional
        Window type to use. It is recommended that a window type that satisfies
        the COLA-condition with length and hop size is chosen. Default: Hann.
    rng : numpy.random.Generator, int, None, optional
        Random number generator or seed for the white-noise source of
        `synthesize_encoded_signal=True`, so that the output can be
        reproduced. Pass None to use a new, unpredictably seeded generator.
        Default: None.

    Returns
    -------
    a_coefficients : NDArray[np.float64]
        LP coefficients with shape (time window, coefficient, channel).
    variances : NDArray[np.float64]
        Variances (quadratic) of the source with shape (time window, channel).
    reconstructed_signal : Signal
        Signal reconstructed from the estimated LP coefficients using white
        noise as the source. This is only returned if
        `synthesize_encoded_signal=True`.

    References
    ----------
    - https://en.wikipedia.org/wiki/Linear_predictive_coding
    - https://ccrma.stanford.edu/~hskim08/lpc/

    """
    # Get windowed signal
    if hop_size_samples is None:
        hop_size_samples = window_length_samples // 2
    td = _get_framed_signal(
        signal.time_data, window_length_samples, hop_size_samples, True
    )
    window = get_window(
        window_type.to_scipy_format(), window_length_samples, fftbins=True
    )
    td *= window[:, None, None]

    a, var = (
        _burg_ar_estimation(td, order)
        if use_burg_method
        else _yw_ar_estimation(td, order)
    )

    if not synthesize_encoded_signal:
        return a, var

    synthesized_signal = np.zeros_like(td)
    generator = _get_rng(rng)
    for channel in range(td.shape[2]):
        for n_window in range(td.shape[1]):
            source = generator.normal(0.0, var[n_window, channel] ** 0.5, td.shape[0])
            synthesized_signal[:, n_window, channel] = lfilter(
                [1.0],
                a[:, n_window, channel],
                source,
            )
    synthesized_signal = _reconstruct_framed_signal(
        synthesized_signal, hop_size_samples, window, len(signal)
    )
    return a, var, Signal.from_time_data(synthesized_signal, signal.sampling_rate_hz)
