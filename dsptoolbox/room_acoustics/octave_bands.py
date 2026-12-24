"""
Octave bands of the properties of a room, its sources and its receivers
"""

import numpy as np
from numpy.typing import NDArray
from scipy.signal import butter, sosfiltfilt

_MAX_BANDS = 8


def _center_frequencies(number_of_bands: int) -> NDArray[np.float64]:
    """Octave bands from 125 Hz up to 16 kHz."""
    return 125.0 * 2.0 ** np.arange(number_of_bands)


def _expand_bands(
    values: NDArray[np.float64], number_of_bands: int
) -> NDArray[np.float64]:
    """Repeat the last band along the last axis, so that all have the same
    number of bands."""
    assert values.ndim > 0 and 1 <= values.shape[-1] <= _MAX_BANDS, (
        f"There must be between 1 and {_MAX_BANDS} octave bands"
    )
    padding = [(0, 0)] * (values.ndim - 1)
    return np.pad(
        values, padding + [(0, number_of_bands - values.shape[-1])], mode="edge"
    )


def _join_bands(
    bands: NDArray[np.float64], sampling_rate_hz: int
) -> NDArray[np.float64]:
    """Take from each signal its octave band and add them up.

    Parameters
    ----------
    bands : NDArray[np.float64]
        Broadband signals with shape (time sample, band). The lowest and the
        highest one are also used below and above their bands.
    sampling_rate_hz : int
        Sampling rate in Hz. Bands above the Nyquist frequency are ignored.

    Returns
    -------
    NDArray[np.float64]
        Signal with shape (time sample).

    """
    crossovers_hz = _center_frequencies(bands.shape[1] - 1) * 2**0.5
    crossovers_hz = crossovers_hz[crossovers_hz < sampling_rate_hz / 2]
    # Zero-phase Linkwitz-Riley crossovers (a Butterworth filter forwards and
    # backwards) from the highest band downwards. The high-pass of such a
    # crossover is what the low-pass leaves
    output = bands[:, len(crossovers_hz)]
    for ind in reversed(range(len(crossovers_hz))):
        low = butter(6, crossovers_hz[ind], fs=sampling_rate_hz, output="sos")
        output = output + sosfiltfilt(low, bands[:, ind] - output)
    return output
