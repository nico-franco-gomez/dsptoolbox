"""
Backend for filter class and general filtering functions.
"""

from collections.abc import Sequence
from warnings import warn

import numpy as np
import scipy.signal as sig
from numpy.typing import ArrayLike, NDArray

from ..standard.enums import BiquadEqType, FilterBankMode
from .multibandsignal import MultiBandSignal
from .signal import Signal


def _biquad_coefficients(
    eq_type: BiquadEqType,
    fs_hz: int,
    frequency_hz: float,
    gain_db: float,
    q: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Creates the filter coefficients for biquad filters.

    References
    ----------
    - https://www.w3.org/TR/2021/NOTE-audio-eq-cookbook-20210608/

    """
    A = (
        10 ** (gain_db / 40)
        if eq_type
        in (
            BiquadEqType.Peaking,
            BiquadEqType.Lowshelf,
            BiquadEqType.Highshelf,
        )
        else 10 ** (gain_db / 20)
    )
    Omega = 2.0 * np.pi * (frequency_hz / fs_hz)
    sn = np.sin(Omega)
    cs = np.cos(Omega)
    alpha = sn / (2.0 * q)
    a = np.ones(3)
    b = np.ones(3)
    match eq_type:
        case BiquadEqType.Peaking:
            b[0] = 1 + alpha * A
            b[1] = -2 * cs
            b[2] = 1 - alpha * A
            a[0] = 1 + alpha / A
            a[1] = -2 * cs
            a[2] = 1 - alpha / A
        case BiquadEqType.Lowpass:
            b[0] = (1 - cs) / 2 * A
            b[1] = (1 - cs) * A
            b[2] = b[0]
            a[0] = 1 + alpha
            a[1] = -2 * cs
            a[2] = 1 - alpha
        case BiquadEqType.Highpass:
            b[0] = (1 + cs) / 2.0 * A
            b[1] = -1 * (1 + cs) * A
            b[2] = b[0]
            a[0] = 1 + alpha
            a[1] = -2 * cs
            a[2] = 1 - alpha
        case BiquadEqType.BandpassSkirt:
            b[0] = sn / 2 * A
            b[1] = 0
            b[2] = -b[0]
            a[0] = 1 + alpha
            a[1] = -2 * cs
            a[2] = 1 - alpha
        case BiquadEqType.BandpassPeak:
            b[0] = alpha * A
            b[1] = 0
            b[2] = -b[0]
            a[0] = 1 + alpha
            a[1] = -2 * cs
            a[2] = 1 - alpha
        case BiquadEqType.Notch:
            b[0] = 1 * A
            b[1] = -2 * cs * A
            b[2] = b[0]
            a[0] = 1 + alpha
            a[1] = -2 * cs
            a[2] = 1 - alpha
        case BiquadEqType.Allpass:
            b[0] = (1 - alpha) * A
            b[1] = -2 * cs * A
            b[2] = (1 + alpha) * A
            a[0] = 1 + alpha
            a[1] = -2 * cs
            a[2] = 1 - alpha
        case BiquadEqType.Lowshelf:
            b[0] = A * ((A + 1) - (A - 1) * cs + 2 * np.sqrt(A) * alpha)
            b[1] = 2 * A * ((A - 1) - (A + 1) * cs)
            b[2] = A * ((A + 1) - (A - 1) * cs - 2 * np.sqrt(A) * alpha)
            a[0] = (A + 1) + (A - 1) * cs + 2 * np.sqrt(A) * alpha
            a[1] = -2 * ((A - 1) + (A + 1) * cs)
            a[2] = (A + 1) + (A - 1) * cs - 2 * np.sqrt(A) * alpha
        case BiquadEqType.Highshelf:
            b[0] = A * ((A + 1) + (A - 1) * cs + 2 * np.sqrt(A) * alpha)
            b[1] = -2 * A * ((A - 1) + (A + 1) * cs)
            b[2] = A * ((A + 1) + (A - 1) * cs - 2 * np.sqrt(A) * alpha)
            a[0] = (A + 1) - (A - 1) * cs + 2 * np.sqrt(A) * alpha
            a[1] = 2 * ((A - 1) - (A + 1) * cs)
            a[2] = (A + 1) - (A - 1) * cs - 2 * np.sqrt(A) * alpha
        case BiquadEqType.LowpassFirstOrder:
            K = 1.0 / np.tan(Omega / 2.0)
            b[0] = A
            b[1] = A
            b[2] = 0.0
            a[0] = 1.0 + K
            a[1] = 1.0 - K
            a[2] = 0.0
        case BiquadEqType.HighpassFirstOrder:
            K = 1.0 / np.tan(Omega / 2.0)
            b[0] = K * A
            b[1] = -K * A
            b[2] = 0.0
            a[0] = 1.0 + K
            a[1] = 1.0 - K
            a[2] = 0.0
        case BiquadEqType.AllpassFirstOrder:
            K = 1.0 / np.tan(Omega / 2.0)
            b[0] = (1.0 - K) * A
            b[1] = (1.0 + K) * A
            b[2] = 0.0
            a[0] = 1.0 + K
            a[1] = 1.0 - K
            a[2] = 0.0
        case BiquadEqType.Inverter:
            b[0] = -A
            b[1] = 0.0
            b[2] = 0.0
            a[0] = 1.0
            a[1] = 0.0
            a[2] = 0.0
        case _:
            raise Exception("eq_type not supported")
    return b, a


def _impulse(length_samples: int = 512, delay_samples: int = 0) -> NDArray[np.float64]:
    """Creates an impulse with the given length

    Parameters
    ----------
    length_samples : int, optional
        Length for the impulse. Default: 512.
    delay_samples : int, optional
        Delay of the impulse. Default: 0.

    Returns
    -------
    imp : NDArray[np.float64]
        Impulse.

    """
    imp = np.zeros(length_samples)
    imp[delay_samples] = 1
    return imp


def _group_delay_filter(
    ba: Sequence[NDArray[np.float64]],
    length_samples: int = 512,
    fs_hz: int = 48000,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Computes group delay using the method in
    https://www.dsprelated.com/freebooks/filters/Phase_Group_Delay.html.
    The implementation is mostly taken from `scipy.signal.group_delay` !

    For only b coefficients, an efficient implementation for the time series is
    computed.

    Parameters
    ----------
    ba : array-like
        Array containing b (numerator) and a (denominator) for filter.
    length_samples : int, optional
        Length for the final vector. Default: 512.
    fs_hz : int, optional
        Sampling frequency rate in Hz. Default: 48000.

    Returns
    -------
    f : NDArray[np.float64]
        Frequency vector.
    gd : NDArray[np.float64]
        Group delay in seconds.

    """
    # Frequency vector at which to evaluate
    omega = np.linspace(0, np.pi, length_samples)
    f = omega / np.pi * (fs_hz / 2)
    if len(ba[1]) > 1:
        # Turn always to FIR
        c = np.convolve(ba[0], np.conjugate(ba[1][::-1]))
        cr = c * np.arange(len(c))  # Ramped coefficients
        # Evaluation
        num = np.polyval(cr, np.exp(1j * omega))
        denum = np.polyval(c, np.exp(1j * omega))

        # Group delay (in samples)
        gd = np.real(num / denum) - len(ba[1]) + 1
    else:
        time_data = np.squeeze(ba[0])
        freq_k = np.fft.rfft(time_data * np.arange(len(time_data)))
        spectrum = np.fft.rfft(time_data)
        gd = np.real(freq_k / spectrum)
        gd[np.abs(spectrum) < 1e-15] = 0.0

    # Look for infinite values
    gd[~np.isfinite(gd)] = 0
    # Convert to time units
    gd /= fs_hz
    return f, gd


def _filter_on_signal(
    signal: Signal,
    sos: NDArray[np.float64],
    channels: int | ArrayLike | None,
    zi: list | None,
    zero_phase: bool,
    warning_on_complex_output: bool,
) -> tuple[Signal, list | None]:
    """Takes in a `Signal` object and filters selected channels. Exports a new
    `Signal` object.

    Parameters
    ----------
    signal : `Signal`
        Signal to be filtered.
    sos : array-like
        SOS coefficients of filter.
    channels : int or array-like
        Channel or array of channels to be filtered. When `None`, all
        channels are filtered.
    zi : array-like
        When not `None`, the filter state values are updated after filtering.
    zero_phase : bool
        Uses zero-phase filtering on signal. Be aware that the filter
        is doubled in this case.
    warning_on_complex_output : bool
        When `True`, there is a warning when the output is complex. Either way,
        only the real part is regarded.

    Returns
    -------
    new_signal : `Signal`
        New Signal object.
    zi : list
        None if passed zi was None.

    """
    # Time Data
    new_time_data = signal.time_data.copy()

    # zi unpacking
    state = np.moveaxis(np.asarray(zi), 0, -1) if zi is not None else None

    # Channels
    selection = (
        np.arange(signal.number_of_channels)
        if channels is None
        else np.atleast_1d(np.asarray(channels))
    )

    # Filtering
    if state is not None:
        y, state[:, :, selection] = sig.sosfilt(
            sos, signal.time_data[:, selection], zi=state[:, :, selection], axis=0
        )
    else:
        if zero_phase:
            y = sig.sosfiltfilt(sos, signal.time_data[:, selection], axis=0)
        else:
            y = sig.sosfilt(sos, signal.time_data[:, selection], axis=0)

    # Check for complex output
    if np.iscomplexobj(y):
        if warning_on_complex_output:
            warn(
                "Filter output is complex. Imaginary part is saved in "
                + "Signal as time_data_imaginary",
                stacklevel=2,
            )
        new_time_data = new_time_data.astype(np.complex128)

    # Create new signal
    new_time_data[:, selection] = y
    new_signal = signal.copy_with_new_time_data(new_time_data)

    # zi packing: back to one entry per channel, as initialize_zi produces it
    if state is None:
        return new_signal, None
    return new_signal, [state[:, :, n] for n in range(signal.number_of_channels)]


def _filter_on_signal_ba(
    signal: Signal,
    ba: Sequence[NDArray[np.float64]],
    channels: int | ArrayLike | None,
    zi: list | None,
    zero_phase: bool,
    is_fir: bool,
    warning_on_complex_output: bool,
) -> tuple[Signal, list | None]:
    """Takes in a `Signal` object and filters selected channels. Exports a new
    `Signal` object.

    Parameters
    ----------
    signal : `Signal`
        Signal to be filtered.
    ba : list
        List with ba coefficients of filter. Form ba=[b, a] where b and a
        are of type NDArray[np.float64].
    channels : array-like
        Channel or array of channels to be filtered. When `None`, all
        channels are filtered.
    zi : list
        When not `None`, the filter state values are updated after filtering.
        They should be passed as a list with the zi 1D-arrays.
    zero_phase : bool
        Uses zero-phase filtering on signal. Be aware that the filter
        is doubled in this case.
    is_fir : bool
        Filter type. When FIR, an own implementation of lfilter is used,
        otherwise scipy.signal.lfilter is used.
    warning_on_complex_output : bool
        When `True`, there is a warning when the output is complex. Either way,
        only the real part is regarded.

    Returns
    -------
    new_signal : `Signal`
        New Signal object.
    zi : list
        None if passed zi was None.

    """
    # Take lfilter function, might be a different one depending if filter is
    # FIR or IIR
    if is_fir:
        lfilter = _lfilter_fir
    else:
        lfilter = sig.lfilter

    # Time Data
    new_time_data = signal.time_data.copy()

    # zi unpacking
    state = np.asarray(zi).T if zi is not None else None

    # Channels
    selection = (
        np.arange(signal.number_of_channels)
        if channels is None
        else np.atleast_1d(np.asarray(channels))
    )

    # Filtering
    if state is not None:
        y, state[:, selection] = lfilter(
            ba[0],
            a=ba[1],
            x=signal.time_data[:, selection],
            zi=state[:, selection],
            axis=0,
        )
    else:
        if zero_phase:
            y = sig.filtfilt(b=ba[0], a=ba[1], x=signal.time_data[:, selection], axis=0)
        else:
            y = lfilter(ba[0], a=ba[1], x=signal.time_data[:, selection], axis=0)

    # Check for complex output
    if np.iscomplexobj(y):
        if warning_on_complex_output:
            warn(
                "Filter output is complex. Imaginary part is saved in "
                + "Signal as time_data_imaginary",
                stacklevel=2,
            )
        new_time_data = new_time_data.astype(np.complex128)

    # Create new signal
    new_time_data[:, selection] = y
    new_signal = signal.copy_with_new_time_data(new_time_data)

    # zi packing: back to one entry per channel, as initialize_zi produces it
    if state is None:
        return new_signal, None
    return new_signal, [state[:, n] for n in range(state.shape[1])]


def _filterbank_on_signal(
    signal: Signal,
    filters: list,
    activate_zi: bool,
    mode: FilterBankMode,
    zero_phase: bool,
    same_sampling_rate: bool,
) -> Signal | MultiBandSignal:
    """Applies filter bank on a given signal.

    Parameters
    ----------
    signal : `Signal`
        Signal to be filtered.
    filters : list
        List containing filters to be applied to signal.
    activate_zi : bool
        When `True`, the filter initial values for each channel are updated
        while filtering.
    mode : FilterBankMode
        Mode of filtering. Choose from `'parallel'`, `'sequential'` and
        `'summed'`.
    zero_phase : bool
        Uses zero-phase filtering on signal. Be aware that the filter order
        is doubled in this case.
    same_sampling_rate : bool
        When `True`, the output MultiBandSignal (parallel filtering) has
        same sampling rate for all bands.

    Returns
    -------
    new_signal : `Signal` or `MultiBandSignal`
        New Signal object.

    """
    n_filt = len(filters)
    match mode:
        case FilterBankMode.Parallel:
            ss: list[Signal] = []
            for n in range(n_filt):
                ss.append(
                    filters[n].filter_signal(
                        signal, activate_zi=activate_zi, zero_phase=zero_phase
                    )
                )
            out_sig = MultiBandSignal(ss, same_sampling_rate=same_sampling_rate)
            return out_sig
        case FilterBankMode.Sequential:
            sequential_sig: Signal = signal.copy()
            for n in range(n_filt):
                sequential_sig = filters[n].filter_signal(
                    sequential_sig, activate_zi=activate_zi, zero_phase=zero_phase
                )
            return sequential_sig
        case FilterBankMode.Summed:
            new_time_data = np.zeros(
                (signal.time_data.shape[0], signal.number_of_channels, n_filt)
            )
            for n in range(n_filt):
                s = filters[n].filter_signal(
                    signal, activate_zi=activate_zi, zero_phase=zero_phase
                )
                new_time_data[:, :, n] = s.time_data
            new_time_data = np.sum(new_time_data, axis=-1)
            return signal.copy_with_new_time_data(new_time_data)
        case _:
            raise ValueError("Invalid filter bank apply mode")


def _lfilter_fir(
    b: NDArray[np.float64],
    a: NDArray[np.float64],
    x: NDArray[np.float64],
    zi: NDArray[np.float64] | None = None,
    axis: int = 0,
) -> NDArray[np.float64] | tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Variant to the `scipy.signal.lfilter` that uses `scipy.signal.convolve`
    for filtering. The advantage of this is that the convolution will be
    automatically made using fft or direct, depending on the inputs' sizes.
    This is only used for FIR filters.

    The `axis` parameter is only there for compatibility with
    `scipy.signal.lfilter`, but the first axis is always used.

    """
    assert len(a) == 1, (
        f"{a} is not valid. It has to be 1 in order to be a valid FIR filter"
    )

    # b dimensions handling
    if b.ndim != 1:
        b = np.squeeze(b)
        assert b.ndim == 1, "FIR Filters for audio must be 1D-arrays"

    # Dimensions of zi and x must match
    if zi is not None:
        assert zi.ndim == x.ndim, (
            "Vector to filter and initial values should have the same "
            + "number of dimensions!"
        )
    if x.ndim < 2:
        x = x[..., None]
        if zi is not None:
            zi = zi[..., None]
    assert x.ndim == 2, "Filtering only works on 2D-arrays"

    # Convolving
    y = sig.oaconvolve(x, b[..., None], mode="full", axes=0)

    # Use zi's and take zf's
    if zi is not None:
        y[: zi.shape[0], :] += zi
        zf = y[x.shape[0] :, :]

    # Trim output
    y = y[: x.shape[0], :]
    if zi is None:
        return y
    return y, zf


def _sos_to_ba(
    sos: NDArray[np.float64],
) -> list[NDArray[np.float64]]:
    """Polynomial coefficients of second-order sections. In contrast to
    `scipy.signal.sos2tf`, leading zeros of the numerators (delays) are kept.

    """
    b, a = np.ones(1), np.ones(1)
    for section in sos:
        b = np.convolve(b, section[:3])
        a = np.convolve(a, section[3:])
    return [b, a]


def _ba_to_sos(b: NDArray[np.float64], a: NDArray[np.float64]) -> NDArray[np.float64]:
    """Second-order sections of polynomial coefficients. In contrast to
    `scipy.signal.tf2sos`, leading zeros of the numerator (a delay) are kept as
    additional sections.

    """
    delay = len(b) - len(np.trim_zeros(b, "f"))
    if delay in (0, len(b)):
        return sig.tf2sos(b, a)
    sections = [[0.0, 0.0, 1.0, 1.0, 0.0, 0.0]] * (delay // 2)
    if delay % 2 == 1:
        sections.append([0.0, 1.0, 0.0, 1.0, 0.0, 0.0])
    return np.vstack([sections, sig.tf2sos(b[delay:], a)])


def _filter_and_resample(
    time_data: NDArray[np.float64],
    up_factor: int,
    down_factor: int,
    ba_coefficients: Sequence[NDArray[np.float64]],
    is_fir: bool,
) -> NDArray[np.float64]:
    """Filters and resamples time data. The filter works at the higher sampling
    rate. FIR filters use an efficient polyphase implementation, and their
    delay (of half their order, rounded down) is compensated.

    Parameters
    ----------
    time_data : NDArray[np.float64]
        Time data to be filtered and resampled. Shape should be (time samples,
        channels).
    up_factor : int
        Factor by which it will be upsampled before filtering. The gain is
        compensated.
    down_factor : int
        Factor by which it will be downsampled after filtering.
    ba_coefficients : list
        List containing [b, a] coefficients.
    is_fir : bool
        When True, only the b coefficients are regarded.

    Returns
    -------
    new_time_data : NDArray[np.float64]
        New time data with `ceil(length * up_factor / down_factor)` samples.

    """
    if time_data.ndim == 1:
        time_data = time_data[..., None]
    assert time_data.ndim == 2, "Shape for time data should be (time samples, channels)"
    b, a = ba_coefficients
    length = -(-time_data.shape[0] * up_factor // down_factor)

    if is_fir:
        half_length = (len(b) - 1) // 2
        # The first output sample must be a multiple of the down factor, and the
        # output must be long enough
        padding = -half_length % down_factor
        h = np.pad(up_factor * b, (padding, up_factor + down_factor))
        start = (half_length + padding) // down_factor
        output = sig.upfirdn(h, time_data, up_factor, down_factor, axis=0)
        return output[start : start + length]

    upsampled = np.zeros((time_data.shape[0] * up_factor, time_data.shape[1]))
    upsampled[::up_factor] = time_data * up_factor
    return sig.lfilter(b, a, x=upsampled, axis=0)[::down_factor]
