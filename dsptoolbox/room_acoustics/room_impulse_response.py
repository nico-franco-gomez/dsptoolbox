"""
Start of room impulse responses, and convolution with them
"""

import numpy as np
from numpy.typing import NDArray
from scipy.signal import convolve, oaconvolve

from ..classes import ImpulseResponse, Signal
from ..helpers.gain_and_level import from_db


def _find_ir_start(ir: NDArray[np.float64], threshold_dbfs: float = -20) -> int:
    """Find start of an IR using a threshold. Done for 1D-arrays.

    Parameters
    ----------
    ir : NDArray[np.float64]
        IR as a 1D-array.
    threshold_dbfs : float, optional
        Threshold that should be surpassed at the start of the IR in dB
        relative to peak. Default: -20.

    Returns
    -------
    int
        Index of the start of the IR. It is the sample before the given
        threshold is surpassed for the first time.

    """
    ir_abs = np.abs(ir)
    start_ir = int(np.argmax(ir_abs))

    # -20 dB distance from peak value according to ISO 3382-1:2009-10
    threshold = ir_abs[start_ir] * from_db(-np.abs(threshold_dbfs), True)

    peak_index = start_ir
    for start_ir in range(peak_index, -1, -1):
        if ir_abs[start_ir] < threshold:
            break
    return start_ir


def convolve_rir_on_signal(
    signal: Signal,
    rir: Signal,
    keep_peak_level: bool = True,
    keep_length: bool = True,
) -> Signal:
    """Applies an RIR to a given signal. The RIR should also be a signal object
    with a single channel containing the RIR time data. Signal type should
    also be set to IR or RIR. By default, all channels are convolved with
    the RIR.

    Parameters
    ----------
    signal : `Signal`
        Signal to which the RIR is applied. All channels are affected.
    rir : `Signal`
        Single-channel impulse response containing the RIR.
    keep_peak_level : bool, optional
        When `True`, output signal is normalized to the peak level of
        the original signal. Default: `True`.
    keep_length : bool, optional
        When `True`, the original length is kept after convolution, otherwise
        the output signal is longer than the input one. Default: `True`.

    Returns
    -------
    new_sig : `Signal`
        Convolved signal with RIR.

    """
    assert rir.number_of_channels == 1, "RIR should not contain more than one channel."
    assert rir.sampling_rate_hz == signal.sampling_rate_hz, (
        "The sampling rates do not match"
    )

    length_ratio = signal.length_samples / rir.length_samples
    if length_ratio > 15.0 or length_ratio < 1.0 / 15.0:
        new_time_data = oaconvolve(signal.time_data, rir.time_data, axes=0, mode="full")
    else:
        new_time_data = convolve(signal.time_data, rir.time_data, mode="full")

    if keep_length:
        new_time_data = new_time_data[: len(signal), ...]

    if keep_peak_level:
        old_peak_levels = np.max(np.abs(signal.time_data), axis=0)
        new_peak_levels = np.max(np.abs(new_time_data), axis=0)
        new_time_data *= (old_peak_levels / new_peak_levels)[None, ...]

    return signal.copy_with_new_time_data(new_time_data)


def find_ir_start(
    signal: ImpulseResponse, threshold_dbfs: float = -20
) -> NDArray[np.int_]:
    """This function finds the start of an IR defined as the first sample
    before a certain threshold is surpassed. For room impulse responses, -20
    dB relative to peak level is recommended according to [1].

    Parameters
    ----------
    signal : `ImpulseResponse`
        IR.
    threshold_dbfs : float, optional
        Threshold that should be passed (in dBFS). Default: -20.

    Returns
    -------
    start_index : ``NDArray[np.int_]``
        Index of IR start for each channel.

    References
    ----------
    - [1]: ISO 3382-1:2009-10, Acoustics - Measurement of the reverberation
      time of rooms with reference to other acoustical parameters. pp. 22.

    """
    assert threshold_dbfs <= 0, "Threshold must be negative"
    start_index: NDArray[np.int_] = np.empty(signal.number_of_channels, dtype=int)
    for n in range(signal.number_of_channels):
        start_index[n] = _find_ir_start(signal.time_data[:, n], threshold_dbfs)
    return start_index.astype(np.int_)
