"""
Reverberation time and energy decay
"""

from typing import Literal, overload
from warnings import warn

import numpy as np
from numpy.typing import NDArray

from ..classes import MultiBandSignal, Signal
from ..helpers.gain_and_level import from_db, to_db
from ..helpers.other import _fit_line, _pearson_r_growing
from ..tools import time_smoothing
from ..transfer_functions.windowing import _trim_ir
from .enums import ReverbTime
from .room_impulse_response import _find_ir_start


@overload
def _reverb(
    h: NDArray[np.float64],
    fs_hz: int,
    mode: ReverbTime,
    ir_start: int | None,
    return_ir_start: Literal[False],
    automatic_trimming: bool,
) -> tuple[float, float]: ...


@overload
def _reverb(
    h: NDArray[np.float64],
    fs_hz: int,
    mode: ReverbTime,
    ir_start: int | None,
    return_ir_start: Literal[True],
    automatic_trimming: bool,
) -> tuple[float, float, int]: ...


def _reverb(
    h: NDArray[np.float64],
    fs_hz: int,
    mode: ReverbTime,
    ir_start: int | None,
    return_ir_start: bool,
    automatic_trimming: bool,
) -> tuple[float, float] | tuple[float, float, int | None]:
    """Computes reverberation time of signal.

    Parameters
    ----------
    h : NDArray[np.float64]
        Time series.
    fs_hz : int
        Sampling rate in Hz.
    mode : ReverbTime
        Parameter for the reverberation time.
    ir_start : int
        When not `None`, the index is used as the start of the impulse
        response.
    return_ir_start : bool
        When `True`, it returns not only reverberation time but also the
        index of the sample with the start of the impulse response.
    automatic_trimming : bool
        When `True`, signal's power is trimmed to the first point falling below
        a threshold before computing the energy decay curve.

    Returns
    -------
    float
        Reverberation time in seconds.
    int
        Index of the start of the RIR. Only returned when
        `return_ir_start = True`.

    References
    ----------
    Regarding start of RIR: ISO 3382-1:2009-10, Acoustics - Measurement of
    the reverberation time of rooms with reference to other
    acoustical parameters. pp. 22.

    """
    edc = _compute_energy_decay_curve(h, automatic_trimming, fs_hz, ir_start)
    time_vector = np.arange(len(edc), dtype=np.float64) / fs_hz

    # Reverb
    if mode == ReverbTime.Adaptive:
        time, corr = _obtain_optimal_reverb_time(time_vector, edc)
        if return_ir_start:
            return time, corr, ir_start
        return time, corr

    if mode == ReverbTime.T20:
        p, corr = _get_polynomial_coeffs_from_edc(time_vector, edc, -5, -25)
    elif mode == ReverbTime.T30:
        p, corr = _get_polynomial_coeffs_from_edc(time_vector, edc, -5, -35)
    elif mode == ReverbTime.T60:
        p, corr = _get_polynomial_coeffs_from_edc(time_vector, edc, -5, -65)
    elif mode == ReverbTime.EDT:
        p, corr = _get_polynomial_coeffs_from_edc(time_vector, edc, 0, -10)
    else:
        raise ValueError("Supported modes are only T20, T30, T60 and EDT")

    factor = 60 if mode != ReverbTime.EDT else 10

    if return_ir_start:
        return (factor / np.abs(p[0])), corr, ir_start
    return factor / np.abs(p[0]), corr


def _obtain_optimal_reverb_time(
    time_vector: NDArray[np.float64], edc: NDArray[np.float64]
) -> tuple[float, float]:
    """Compute the optimal reverberation time by analyzing the best linear
    fit (with the smallest least-squares error) from T10 until T60. If EDT
    is much smaller than T30, the intersection of the two regression lines is
    taken as the start. Otherwise, -5 dB is the start.

    Parameters
    ----------
    time_vector : NDArray[np.float64]
        Time vector corresponding to the edc.
    edc : NDArray[np.float64]
        Energy decay curve in dB and normalized so that 0 dB corresponds to
        the impulse.

    Returns
    -------
    float
        Optimal reverberation time.
    r : float
        Pearson (linear) correlation coefficient for the regression fit.
        The closer it is to -1, the better.

    References
    ----------
    - Algorithm based on Room-EQ-Wizard's Topt. Same idea, though results might
      differ slightly.

    """
    # Invert edc for speed while using searchsorted

    coeff_edt = _get_polynomial_coeffs_from_edc(time_vector, edc, 0, -10)[0]
    coeff_t30 = _get_polynomial_coeffs_from_edc(time_vector, edc, -5, -35)[0]

    # Check EDT*60 is still smaller than T30
    very_short_edt = (-6 * 10 / coeff_edt[0]) * 10 < -60 / coeff_t30[0]

    if very_short_edt:
        x_intersection = (coeff_edt[1] - coeff_t30[1]) / (coeff_t30[0] - coeff_edt[0])
        start: float = float(np.polyval(coeff_edt, [x_intersection]).squeeze())
    else:
        start = -5.0

    steps: NDArray[np.float64] = np.arange(start - 20, start - 60, -1)
    end, r = _get_best_linear_fit_for_edc(time_vector, edc, start, steps)
    if r > -0.95:
        warn(
            f"Correlation coefficient for reverb computation is {r} "
            + "(larger than -0.95). Computation might be invalid. "
            + "-1 is the ideal value.",
            stacklevel=2,
        )
    coefficients = _get_polynomial_coeffs_from_edc(time_vector, edc, start, end)[0]
    return 60 / np.abs(coefficients[0]), r


def _get_best_linear_fit_for_edc(
    time_vector: NDArray[np.float64],
    edc: NDArray[np.float64],
    start_value: float,
    steps: NDArray[np.float64],
) -> tuple[float, float]:
    """Obtain the best end value for a linear regression of the EDC based on
    the lowest pearson correlation coefficient, i.e., with the maximum of
    linear correlation.

    Parameters
    ----------
    time_vector : NDArray[np.float64]
        Time vector.
    edc : NDArray[np.float64]
        Energy decay curve.
    start_value : float
        Start value of the EDC in dB for the regression.
    steps : NDArray[np.float64]
        Array of all ending values of the EDC in dB to take into account.

    Returns
    -------
    float
        Best end value for the linear regression in dB.
    float
        Corresponding pearson correlation coefficient.

    """
    # Invert for using searchsorted which is faster than other alternatives
    edc_inverted = edc[::-1]
    i1 = len(edc) - np.searchsorted(edc_inverted, start_value)
    i2 = len(edc) - np.searchsorted(edc_inverted, steps)
    rs = _pearson_r_growing(time_vector[i1:], edc[i1:], i2 - i1)

    ind_min = np.argmin(rs)
    return steps[ind_min], rs[ind_min]


def _get_polynomial_coeffs_from_edc(
    time_vector: NDArray[np.float64],
    edc: NDArray[np.float64],
    start_value: float,
    end_value: float,
) -> tuple[NDArray[np.float64], float]:
    """Return the polynomial coefficients from the energy decay curve for
    given starting and ending values. This can be used for all reverberation
    time computations.

    Parameters
    ----------
    time_vector : NDArray[np.float64]
        Time vector in seconds corresponding to the energy decay curve.
    edc : NDArray[np.float64]
        Energy decay curve in dB normalized to 0 dB at the point of the
        impulse.
    start_value : float
        Value in dB from which to start the polynomial fit.
    end_value : float
        Value in dB at which to end the polynomial fit.

    Returns
    -------
    coeff : NDArray[np.float64]
        Polynomial coefficients for x^1 and x^0, respectively.
    r_coefficient : float
        Pearson's correlation coefficient r. It takes values between [-1, 1]
        and the closest it is to -1, the better the fit.

    """
    L = len(edc)

    edc_inverted = edc[::-1]
    i1 = L - np.searchsorted(edc_inverted, start_value)
    i2 = L - np.searchsorted(edc_inverted, end_value)

    slope, intercept, r_coefficient = _fit_line(time_vector[i1:i2], edc[i1:i2])

    return np.array([slope, intercept]), r_coefficient


def _compute_energy_decay_curve(
    time_data: NDArray[np.float64],
    trim_automatically: bool,
    fs_hz: int,
    start_index: int | None = None,
) -> NDArray[np.float64]:
    """Get the energy decay curve. If no start is passed, it is found at -20 dB
    relative to peak according to DIN EN ISO 3382. A noise correction term according to [1]
    is applied, and the compensation energy for a truncated IR according to [2]
    is also regarded.

    References
    ----------
    - [1]: W. T. Chu. “Comparison of reverberation measurements using
      Schroeder's impulse method and decay-curve averaging method”. In:
      Journal of the Acoustical Society of America 63.5 (1978), pp. 1444-1450.
    - [2]: Lundeby, Virgran, Bietz and Vorlaender - Uncertainties of
      Measurements in Room Acoustics - ACUSTICA Vol. 81 (1995).

    """
    # start_index might be the last index below -20 dB relative to peak value.
    # If so, the normalization of the edc should be done with the beginning
    if trim_automatically:
        _, stopping_index, _ = _trim_ir(
            time_data,
            fs_hz,
            offset_start_s=1e-3,
        )
    else:
        stopping_index = len(time_data)

    # Find start
    detected_start_index = _find_ir_start(time_data)
    if start_index is None:
        start_index = detected_start_index
    assert 0 <= start_index < stopping_index, "Start of the IR is not valid"

    # Get noise estimation
    if stopping_index != len(time_data):
        # Either from the end
        noise_power = float(np.var(time_data[stopping_index:]))
    elif min(start_index, detected_start_index) > 0:
        # Assume there is no noise in the end, take at least until the start
        noise_power = float(np.var(time_data[: min(start_index, detected_start_index)]))
    else:
        noise_power = 0.0

    signal_power = time_data[start_index:stopping_index] ** 2.0

    # Use only half of the dynamic range for the linear fitting
    dynamic_range_db = (
        to_db(np.max(signal_power) / noise_power, False) / 2.0
        if noise_power > 0.0
        else np.inf
    )

    # Find compensation energy according to [2]
    signal_db = to_db(time_smoothing(signal_power, fs_hz, 20e-3), False)
    in_fit_range = np.where(dynamic_range_db + np.min(signal_db) > signal_db)[0]
    start_index_int = in_fit_range[0] if len(in_fit_range) > 0 else len(signal_db)
    time_vector = np.arange(len(signal_power), dtype=np.float64) / fs_hz
    start_index_int = min(start_index_int, len(signal_db) - 2)
    slope, intercept, _ = _fit_line(
        time_vector[start_index_int:], signal_db[start_index_int:]
    )
    # The level must decay and be above the noise at the start
    avoid_corrections = not (slope < 0.0 and intercept > to_db(noise_power, False))

    # Lundeby's compensation energy: integral of the fitted decay B*exp(A*t),
    # from the end of the integrated signal to infinity. (In [2], the signal is
    # truncated at the intersection with the noise, here it might not be)
    e_comp = 0.0
    if not avoid_corrections:
        A = slope * np.log(10.0) / 10.0
        t_end = len(signal_power) / fs_hz
        e_comp = -from_db(intercept + slope * t_end, False) / A

    # Correct noise
    signal_power -= noise_power

    # Backwards integration with compensation energy
    e_comp *= fs_hz  # Scale by sampling rate due to integration
    edc = np.sum(signal_power) + e_comp - np.cumsum(signal_power)

    # Avoid "negative" energies due to noise
    indices = np.where(edc <= 0)[0]

    if len(indices) > 0:
        avoid_corrections |= indices[0] <= int(30e-3 * fs_hz + 0.5)
        if not avoid_corrections:
            edc = edc[: indices[0]]

    if avoid_corrections:
        # Some estimation went wrong
        signal_power += noise_power
        length = int(len(signal_power) * 0.95)  # discard 5% for safety
        edc = np.sum(signal_power) - np.cumsum(signal_power)[:length]

    edc = to_db(edc, False)
    return edc - edc[0]


def reverb_time(
    signal: Signal | MultiBandSignal,
    mode: ReverbTime = ReverbTime.Adaptive,
    ir_start: int | NDArray[np.int_] | None = None,
    automatic_trimming: bool = True,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Computes reverberation time. Topt, T20, T30, T60 and EDT.

    Parameters
    ----------
    signal : `ImpulseResponse` or `MultiBandSignal`
        IR for which to compute reverberation times.
    mode : ReverbTime, optional
        Reverberation time mode. Default: Adaptive.
    ir_start : int, ``NDArray[np.int_]``, optional
        If it is an integer, it is assumed as the start of the IR for all
        channels (and all bands). For more specific cases, pass a 1d-array
        containing the start indices for each channel or a 2d-array with
        shape (band, channel) for a `MultiBandSignal`. Pass `None` for an
        automatic detection of the start. See notes for details.
        Default: `None`.
    automatic_trimming : bool, optional
        When set to `True`, the IR is trimmed using
        `transfer_functions.trim_ir` independently for each channel. This can
        influence significantly the energy decay curve and, therefore, the
        reverberation time. See notes for more details. Default: `True`.

    Returns
    -------
    reverberation_times : NDArray[np.float64]
        Reverberation times for each channel. Shape is (band, channel)
        if `MultiBandSignal` object is passed.
    correlation_coefficient : NDArray[np.float64]
        Pearson correlation coefficient to determine the accuracy of the
        reverberation time estimation. It has shape (channels) or
        (band, channels) if `MultiBandSignal` object is passed. See notes
        for more details.

    Notes
    -----
    - The start of the IR is determined by the last sample below -20 dB
      relative to peak. This is in accordance with [1].
    - The end of the IR is found by `transfer_functions.trim_ir`. This is then
      used as the intersection time as explained in [2].
    - The energy decay curve is computed while removing the noise energy
      according to [3] and regarding the compensation energy as explained
      by [1] and [2]. If too much noise is detected, its removal is avoided.
    - The method "Adaptive" is implemented as explained by the documentation of
      [4].
    - A correlation coefficient of -1 means there is a perfectly linear
      relation between time and energy decay, which is an optimal estimation.
      Coefficients larger than -0.9 might mean that the estimation is not
      valid.
    - In order to compare EDT to the other measures, it must be multiplied
      by 6.

    References
    ----------
    - [1]: DIN EN ISO 3382-1:2009-10, Acoustics - Measurement of the
      reverberation time of rooms with reference to other acoustical
      parameters.
    - [2]: Lundeby, Virgran, Bietz and Vorlaender - Uncertainties of
      Measurements in Room Acoustics - ACUSTICA Vol. 81 (1995).
    - [3]: W. T. Chu. “Comparison of reverberation measurements using
      Schroeder's impulse method and decay-curve averaging method”. In:
      Journal of the Acoustical Society of America 63.5 (1978), pp. 1444-1450.
    - [4]: Room-EQ-Wizard for Topt.

    """
    if isinstance(signal, Signal):
        starts = _check_ir_start_reverb(signal, ir_start)
        assert starts is not None
        reverberation_times = np.zeros(signal.number_of_channels)
        correlation_coefficients = np.zeros(signal.number_of_channels)
        for n in range(signal.number_of_channels):
            reverberation_times[n], correlation_coefficients[n] = _reverb(
                signal.time_data[:, n].copy(),
                signal.sampling_rate_hz,
                mode,
                ir_start=starts[n],
                return_ir_start=False,
                automatic_trimming=automatic_trimming,
            )
    elif type(signal) is MultiBandSignal:
        band_starts = _check_ir_start_reverb(signal, ir_start)
        reverberation_times = np.zeros(
            (signal.number_of_bands, signal.bands[0].number_of_channels)
        )
        correlation_coefficients = np.zeros(
            (signal.number_of_bands, signal.bands[0].number_of_channels)
        )
        for ind in range(signal.number_of_bands):
            if band_starts is None:
                band_ir_start = None
            else:
                assert isinstance(band_starts, np.ndarray)
                band_ir_start = band_starts[ind, :]
            reverberation_times[ind, :], correlation_coefficients[ind, :] = reverb_time(
                signal.bands[ind],
                mode,
                ir_start=band_ir_start,
                automatic_trimming=automatic_trimming,
            )
    else:
        raise TypeError(
            f"Passed signal has type {type(signal)}. It should be of type"
            + " ImpulseResponse or MultiBandSignal"
        )
    return reverberation_times, correlation_coefficients


def _check_ir_start_reverb(
    sig: Signal | MultiBandSignal,
    ir_start: int | NDArray[np.int_] | list | tuple | None,
) -> NDArray[np.int_] | list | None:
    """This method checks `ir_start` and parses it into the necessary form
    if relevant. For a `Signal`, it is a vector with the same number of
    elements as channels of `sig`. For `MultiBandSignal`, it is a 2d-array
    with shape (band, channel).

    `ir_start` must always have elements of type `int` or `intp`.

    For `None`, `None` is returned.

    """
    if ir_start is None:
        if isinstance(sig, Signal):
            return [None] * sig.number_of_channels
        return None

    single_start = np.issubdtype(type(ir_start), np.integer)
    assert single_start or isinstance(ir_start, (list, tuple, np.ndarray)), (
        "Unsupported type for ir_start"
    )

    if isinstance(sig, Signal):
        starts = (
            np.ones(sig.number_of_channels, dtype=np.int_) * ir_start
            if single_start
            else np.atleast_1d(np.asarray(ir_start))
        )
        assert starts.ndim == 1 and len(starts) == sig.number_of_channels, (
            "Shape of ir_start is not valid"
        )
    else:
        starts = (
            np.ones(
                (sig.number_of_bands, sig.number_of_channels),
                dtype=np.int_,
            )
            * ir_start
            if single_start
            else np.atleast_1d(np.asarray(ir_start))
        )
        if starts.ndim == 1:
            starts = np.repeat(starts[None, ...], sig.number_of_bands, axis=0)
        else:
            assert starts.shape == (
                sig.number_of_bands,
                sig.number_of_channels,
            ), "Shape of ir_start is not valid for the passed signal"
    if starts.dtype not in (int, np.intp):
        starts = starts.astype(np.int_)
    return starts
