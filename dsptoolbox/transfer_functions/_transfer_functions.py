"""
Backend for transfer functions methods
"""

from warnings import warn

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.fft import next_fast_len
from scipy.signal import get_window, hilbert

from ..helpers.gain_and_level import to_db
from ..helpers.other import (
    _fit_line,
    _pad_trim,
    _pearson_r,
    find_nearest_points_index_in_vector,
)
from ..helpers.windows import calculate_tukey_like_window as _calculate_window
from ..standard.enums import Window, WindowType
from ..tools import time_smoothing


def _spectral_deconvolve(
    num_fft: NDArray[np.complex128],
    denum_fft: NDArray[np.complex128],
    freqs_hz: NDArray[np.float64],
    time_signal_length: int,
    regularized: bool,
    start_stop_hz: ArrayLike | None,
) -> NDArray[np.complex128]:
    assert num_fft.shape == denum_fft.shape, "Shapes do not match"
    assert len(freqs_hz) == len(num_fft), "Frequency vector does not match"

    if regularized:
        # Regularized division
        ids = find_nearest_points_index_in_vector(start_stop_hz, freqs_hz)
        eps = _calculate_window(
            ids, len(freqs_hz), Window.Hann, True, inverse=True
        ) * 10 ** (30 / 20)
        denum_reg = denum_fft.conj() / (np.abs(denum_fft) ** 2 + eps)
        new_time_data = np.fft.irfft(num_fft * denum_reg, n=time_signal_length)
    else:
        new_time_data = np.fft.irfft(
            np.divide(num_fft, denum_fft), n=time_signal_length
        )
    return new_time_data


def _window_this_ir_tukey(
    vec: NDArray[np.float64],
    total_length: int,
    window_type: WindowType | list[WindowType],
    constant_percentage: float,
    at_start: bool,
    offset_samples: int,
    left_to_right_flank_ratio: float,
    adaptive_window: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64], int]:
    """This function finds the index of the impulse and trims or windows it
    accordingly. Window used and the start sample are returned.

    It is defined to place the impulse at the start of the constant area
    of the tukey window. However, an offset for delaying the impulse can be
    passed. Flanks can be any type.

    """
    # Start sample for vector
    start_sample = 0

    # Expected flank length
    flank_length_total = int((1 - constant_percentage) * total_length)
    left_flank_length = int(flank_length_total * 0.5 * left_to_right_flank_ratio)
    right_flank_length = max(flank_length_total - left_flank_length, 0)

    # Maximum
    impulse_index = int(np.argmax(np.abs(vec)))

    if not adaptive_window:
        # If offset and impulse index are outside or inside
        padding_left = 0
        if impulse_index - offset_samples < 0:
            pad_length = -int(impulse_index - offset_samples)
            vec = np.pad(vec, ((pad_length, 0)))
            impulse_index += pad_length  # Update to reflect new position after padding
            start_sample += pad_length
            padding_left += pad_length
        else:
            impulse_index -= offset_samples

        # If left flank is longer than the amount of samples expected
        if impulse_index - left_flank_length < 0:
            pad_length = int(-(impulse_index - left_flank_length))
            vec = np.pad(vec, ((pad_length, 0)))
            start_sample += pad_length
            padding_left += pad_length
        else:
            vec = vec[impulse_index - left_flank_length :]
            start_sample = impulse_index - left_flank_length
            # Update to new position in trimmed vector
            impulse_index = left_flank_length

        # If total length is larger than actual length
        padding_right = 0
        if len(vec) < total_length:
            pad_length = total_length - len(vec)
            vec = np.pad(vec, ((0, pad_length)))
            padding_right += pad_length
        else:
            vec = vec[:total_length]
    else:
        # Left flank adaptation
        if impulse_index - offset_samples - left_flank_length < 0:
            left_flank_length = max(0, impulse_index - offset_samples)
        else:
            start_sample = impulse_index - offset_samples - left_flank_length
            vec = vec[start_sample:]

        # Right flank adaptation
        if len(vec) > total_length:
            vec = vec[:total_length]

        padding_after_adaptation = 0
        if len(vec) < total_length:
            padding_after_adaptation = total_length - len(vec)
            total_length = len(vec)

        if left_flank_length + offset_samples > total_length - right_flank_length:
            right_flank_length = total_length - left_flank_length - offset_samples - 1

    points = [
        0,
        left_flank_length,
        total_length - right_flank_length,
        total_length,
    ]
    assert not np.any(np.ediff1d(points) < 0), (
        "A valid window could not be constructed with given parameters."
    )
    window = _calculate_window(
        points, total_length, window_type, at_start=at_start, inverse=False
    )

    if not adaptive_window:
        window[:padding_left] = 0
        if padding_right != 0:
            window[-padding_right:] = 0
    else:
        vec = np.pad(vec, ((0, padding_after_adaptation)))
        window = np.pad(window, ((0, padding_after_adaptation)))

    return vec * window, window, start_sample


def _window_this_ir(
    vec: NDArray[np.float64], total_length: int, window_type: WindowType
) -> tuple[NDArray[np.float64], NDArray[np.float64], int]:
    """This function windows an impulse response by placing the peak exactly
    in the middle of the window. It trims or pads at the end if needed. The
    windowed IR, window and the start sample are passed.

    Returns
    -------
    td : NDArray[np.float64]
        Windowed vector.
    w : NDArray[np.float64]
        Generated window.
    ind_low_td : int
        Sample position of the start.

    """
    peak_ind = int(np.argmax(np.abs(vec)))
    half_length = total_length // 2
    centered_impulse_and_even = peak_ind + half_length == len(vec) and len(vec) % 2 == 0

    # If Peak is in the second half
    flipping = peak_ind > half_length
    if flipping:
        vec = vec[::-1]
        peak_ind = len(vec) - peak_ind - 1

    w = get_window(window_type.to_scipy_format(), half_length * 2 + 1, False)

    # Define start index for time data and window
    if peak_ind - half_length < 0:
        ind_low_td = 0
        ind_low_w = half_length - peak_ind
    else:
        ind_low_td = peak_ind - half_length
        ind_low_w = 0

    # Pad vector if necessary
    if total_length - ind_low_td > len(vec):
        vec = np.pad(vec, ((0, total_length + ind_low_td - len(vec))))

    # Get second half
    if peak_ind + half_length + 1 > len(vec) and not centered_impulse_and_even:
        ind_up_td = len(vec)
        ind_up_w = peak_ind + half_length + 1 - len(vec)
    else:
        ind_up_td = peak_ind + half_length + 1
        ind_up_w = len(w) - (1 if centered_impulse_and_even else 0)

    # Get time data and window
    w = w[ind_low_w:ind_up_w]
    td = vec[ind_low_td:ind_up_td] * w

    # Final length adaptation (ensure length)
    if len(td) != total_length:
        td = _pad_trim(td, total_length)
        w = _pad_trim(w, total_length)

    # Flip back if needed
    if flipping:
        td = td[::-1]
        w = w[::-1]

    return td, w, ind_low_td


def _get_chirp_rate(range_hz: list, length_seconds: float) -> float:
    """Compute the chirp rate based on the frequency range of the exponential
    chirp and its duration.

    Parameters
    ----------
    range_hz : list with length 2
        Range of the exponential chirp.
    length_seconds : float
        Chirp's length in seconds.

    Returns
    -------
    float
        The chirp rate in octaves/second.

    """
    range_hz_array = np.atleast_1d(range_hz)
    assert range_hz_array.shape == (2,), "Range must contain exactly two elements."
    range_hz_array = np.sort(range_hz_array)
    return np.log2(range_hz_array[1] / range_hz_array[0]) / length_seconds


def _get_harmonic_times(
    chirp_range_hz: list,
    chirp_length_s: float,
    n_harmonics: int,
    time_offset_seconds: float = 0.0,
) -> NDArray[np.float64]:
    """Get the time at which each harmonic IR occur relative to the fundamental
    IR in a measurement with an exponential chirp. This is computed according
    to [1]. If the fundamental happens at time `t=0`, all harmonics will be at
    a negative time.

    Parameters
    ----------
    chirp_range_hz : list of length 2
        The frequency range of the chirp.
    chirp_length_s : float
        Length of chirp in seconds (without zero-padding).
    n_harmonics : int
        Number of harmonics to analyze.
    time_offset_seconds : float, optional
        Time at which the fundamental occurs. Default: 0.

    Returns
    -------
    NDArray[np.float64]
        Array with the times for each harmonic in ascending order. The values
        are given in seconds.

    References
    ----------
    - [1]: Weinzierl, S. Handbuch der Audiotechnik. Chapter 21.

    """
    rate = _get_chirp_rate(chirp_range_hz, chirp_length_s)
    return time_offset_seconds - np.log2(np.arange(n_harmonics) + 2) / rate


def _trim_ir(
    time_data: NDArray[np.float64],
    fs_hz: int,
    offset_start_s: float,
    safety_distance_to_noise_floor_db: float = 10.0,
) -> tuple[int, int, int]:
    """
    Obtain the starting and stopping index curve using the smooth (exponential)
    envelope of the energy time curve. Non-overlapping windows are checked, so
    that the first window to grow its average energy after the impulse is
    taken as the end.

    This function returns the start and stop indices relative to the original
    time data, but the impulse index relative to the new vector.

    Returns
    -------
    start : int
    stop : int
    impulse : int

    """

    # Start index
    impulse_index = int(np.argmax(np.abs(time_data)))

    # The search for the end expects levels relative to the peak
    peak = np.abs(time_data[impulse_index])
    if peak > 0.0:
        time_data = time_data / peak

    offset_start_samples = int(offset_start_s * fs_hz + 0.5)
    start_index = int(np.max([0, impulse_index - 1 - offset_start_samples]))
    impulse_index -= start_index

    # ETC (from impulse until end, without the zero-padding of the FFT)
    ir_from_impulse = time_data[start_index + impulse_index :]
    etc = to_db(
        hilbert(ir_from_impulse, N=next_fast_len(len(ir_from_impulse), False))[
            : len(ir_from_impulse)
        ],
        True,
    )

    # Smoothing of ETC
    envelope = time_smoothing(etc, fs_hz, 20e-3, None)

    # Ensure that energy is always decaying by checking it in non-overlapping
    # windows. When the energy of a window is larger than the previous one,
    # the end of the IR has been surpassed. Do this for different window sizes
    # and check the different correlation coefficients of energy decay with
    # time for the selected ending points. If one is below -0.95, then take it
    # as the final one. If not, then look for all the ones below -0.9 and
    # average them. If None, then take the ones below -0.7 and average them
    # with the highest weight. If all are above -0.7, method failed -> no
    # trimming

    window_lengths = (np.array([10, 30, 50, 70, 90]) * 1e-3 * fs_hz + 0.5).astype(int)
    # A decay can only be checked with at least two windows after the impulse
    window_lengths = window_lengths[len(envelope) >= 2 * window_lengths]
    if len(window_lengths) == 0:
        warn(
            "The impulse response is too short (below 20 ms after the impulse) for "
            + "finding its end: it is only trimmed at the beginning",
            stacklevel=2,
        )
        return start_index, len(time_data), impulse_index
    end = np.zeros(len(window_lengths))
    x = np.arange(len(envelope))
    corr_coeff = np.zeros(len(window_lengths))
    for ind, window_length in enumerate(window_lengths):
        current_start_position = 0
        current_window_mean_db: float = 0.0

        for _ in range(len(envelope) // window_length):
            new_window_mean_db = np.mean(
                envelope[
                    current_start_position : current_start_position + window_length
                ]
            )
            if current_window_mean_db <= new_window_mean_db:
                break
            current_window_mean_db = float(new_window_mean_db)
            current_start_position += window_length

        # End in the center of the next window
        end_with_current_window = min(
            (current_start_position * 2 + window_length) // 2, len(envelope)
        )
        corr_coeff[ind] = _pearson_r(
            x[:end_with_current_window],
            envelope[:end_with_current_window],
        )
        end[ind] = end_with_current_window

    select = np.argmin(corr_coeff)
    if corr_coeff[select] <= -0.95:
        end_point = int(end[select])
    elif np.any(corr_coeff <= -0.9):
        inds = corr_coeff <= -0.9
        end_point = int(np.mean(end[inds]))
    elif np.any(corr_coeff <= -0.7):
        inds = corr_coeff <= -0.7
        end_point = int(np.mean(np.hstack([np.ones(9) * end[select], end[inds]])))
    else:
        warn(
            "No satisfactory estimation for trimming the rir could be made",
            stacklevel=2,
        )
        end_point = int(np.mean(np.hstack([np.ones(5) * len(envelope), end])))

    stop = end_point + start_index + impulse_index
    # The noise floor needs some noise after the end (at least the shortest
    # window) and must be finite (digital silence has no floor in dB)
    tail = time_data[stop:]
    noise_floor_db = (
        float(to_db(np.var(tail), False)) if len(tail) >= window_lengths[0] else np.nan
    )
    if safety_distance_to_noise_floor_db != 0.0 and np.isfinite(noise_floor_db):
        end_point = __find_index_above_noise_floor(
            envelope[:end_point],
            noise_floor_db,
            np.abs(safety_distance_to_noise_floor_db),
        )
        stop = end_point + start_index + impulse_index

    return start_index, stop, impulse_index


def __find_index_above_noise_floor(
    envelope: NDArray[np.float64],
    noise_floor_db: float,
    distance_to_noise_floor_db: float,
) -> int:
    """Get a safety distance from the noise floor using a polynomial fit of
    the IR power density in dB."""
    slope, intercept, _ = _fit_line(np.arange(len(envelope)), envelope)

    if not np.isfinite(slope) or not np.isfinite(intercept) or slope >= 0.0:
        return len(envelope)

    new_stop_index = int(
        ((noise_floor_db + distance_to_noise_floor_db) - intercept) / slope + 0.5
    )

    min_retain_length_percentage = 75.0
    return np.clip(
        new_stop_index,
        int(len(envelope) * min_retain_length_percentage / 100.0 + 0.5),
        len(envelope),
    )


try:
    import numba as nb

    @nb.jit(
        nb.types.Array(nb.complex128, 2, "C")(
            nb.types.float64,
            nb.types.Array(nb.complex128, 2, "C"),
            nb.types.Array(nb.complex128, 2, "C"),
            nb.types.Array(nb.float64, 1, "C"),
            nb.types.Array(nb.float64, 1, "C"),
        ),
        parallel=True,
        cache=True,
        nopython=True,
        nogil=True,
    )
    def _complex_smoothing_backend(
        octave_fraction: np.float64,
        input_spectrum: NDArray[np.complex128],
        spectrum: NDArray[np.complex128],
        frequency_vector: NDArray[np.float64],
        window_y: NDArray[np.float64],
    ) -> NDArray[np.complex128]:
        """Parallel backend of complex smoothing. This function expects a
        linearly-spaced frequency vector."""
        window_x = np.linspace(np.float64(-1.0), np.float64(1.0), len(window_y))
        delta_f = frequency_vector[1] - frequency_vector[0]
        factor = 2.0 ** (1.0 / octave_fraction / 2.0)
        max_index = len(frequency_vector)
        for i in nb.prange(len(input_spectrum)):
            f0 = frequency_vector[i]
            f_low = f0 / factor
            f_high = f0 * factor
            ind_low: int = int(i - int((f0 - f_low) / delta_f + 0.5))
            ind_high: int = int(i + int((f_high - f0) / delta_f + 0.5) + 1)

            # Necessary window length for right shape
            window_length = ind_high - ind_low

            # Boundaries of window
            ind_low = max(int(ind_low), 0)
            ind_high = min(int(ind_high), int(max_index))

            # Selection
            effective_window_length = ind_high - ind_low

            if ind_low + 2 >= ind_high:
                spectrum[i, ...] = input_spectrum[i, ...].copy()
                continue

            window = np.interp(
                (
                    np.logspace(np.log10(3.0), np.log10(1.0), window_length)[
                        :effective_window_length
                    ]
                    - 2.0
                ),
                window_x,
                window_y,
            ).astype(np.complex128)
            window /= window.sum()
            spectrum[i, ...] = window @ input_spectrum[ind_low:ind_high]
        return spectrum

    @nb.jit(
        nb.types.Array(nb.complex128, 2, "C")(
            nb.types.Array(nb.complex128, 2, "C"),  # Time data
            nb.types.Array(nb.complex128, 1, "C"),  # Frequencies (normalized)
            nb.types.Array(nb.complex128, 2, "C"),  # DFT factor
            nb.types.Array(nb.complex128, 2, "C"),  # Spectrum
            nb.types.Array(nb.complex128, 1, "C"),  # Alpha (Gaussian window)
            nb.types.Array(nb.complex128, 2, "C"),  # Peak index vector (window)
        ),
        parallel=True,
        cache=True,
    )
    def _fdw_backend(
        time_data: NDArray[np.complex128],
        freqs_normalized: NDArray[np.complex128],
        dft_factor: NDArray[np.complex128],
        spectrum: NDArray[np.complex128],
        alpha: NDArray[np.complex128],
        n: NDArray[np.complex128],
    ) -> NDArray[np.complex128]:
        """Parallel backend for frequency-dependent windowing."""
        for ind in nb.prange(len(freqs_normalized)):
            spectrum[ind, :] = np.sum(
                np.exp(dft_factor * freqs_normalized[ind] + alpha[ind] * n) * time_data,
                axis=0,
            )
        return spectrum

except ModuleNotFoundError as e:
    str(e)

    def _complex_smoothing_backend(
        octave_fraction: np.float64,
        input_spectrum: NDArray[np.complex128],
        spectrum: NDArray[np.complex128],
        frequency_vector: NDArray[np.float64],
        window_y: NDArray[np.float64],
    ) -> NDArray[np.complex128]:
        """Sequential backend of complex smoothing. This function expects a
        linearly-spaced frequency vector."""
        window_x = np.linspace(-1.0, 1.0, len(window_y), endpoint=True)
        delta_f = frequency_vector[1] - frequency_vector[0]
        factor = 2.0 ** (1.0 / octave_fraction / 2.0)
        max_index = len(frequency_vector)
        for i in np.arange(len(input_spectrum)):
            f0 = frequency_vector[i]
            f_low = f0 / factor
            f_high = f0 * factor
            ind_low: int = int(i - int((f0 - f_low) / delta_f + 0.5))
            ind_high: int = int(i + int((f_high - f0) / delta_f + 0.5) + 1)

            # Necessary window length for right shape
            window_length = ind_high - ind_low

            # Boundaries of window
            ind_low = max(ind_low, 0)
            ind_high = min(ind_high, max_index)

            # Selection
            effective_window_length = ind_high - ind_low

            if ind_low + 2 >= ind_high:
                spectrum[i, ...] = input_spectrum[i, ...].copy()
                continue

            window = np.interp(
                (
                    np.logspace(np.log10(3.0), np.log10(1.0), window_length)[
                        :effective_window_length
                    ]
                    - 2.0
                ),
                window_x,
                window_y,
            ).astype(np.complex128)
            window /= window.sum()
            spectrum[i, ...] = window @ input_spectrum[ind_low:ind_high]
        return spectrum

    def _fdw_backend(
        time_data: NDArray[np.complex128],
        freqs_normalized: NDArray[np.complex128],
        dft_factor: NDArray[np.complex128],
        spectrum: NDArray[np.complex128],
        alpha: NDArray[np.complex128],
        n: NDArray[np.complex128],
    ) -> NDArray[np.complex128]:
        """Sequential backend for frequency-dependent windowing."""
        for ind in np.arange(len(freqs_normalized)):
            spectrum[ind, :] = np.sum(
                np.exp(dft_factor * freqs_normalized[ind] + alpha[ind] * n) * time_data,
                axis=0,
            )
        return spectrum


def _get_frequency_vector_with_frequency_resolution(
    delta_f_hz: float, sampling_rate_hz: int
) -> tuple[NDArray[np.float64], float, int]:
    """Generate a frequency vector based on a given frequency resolution. The
    returned frequency resolution can differ slightly. Nyquist is always
    contained, i.e., frequency vector corresponds to an even-length time
    signal.

    Parameters
    ----------
    delta_f_hz : float
        Desired frequency resolution.
    sampling_rate_hz : int
        Sampling rate to regard.

    Returns
    -------
    NDArray[np.float64]
        Frequency vector in Hz.
    delta_f_hz : float
        Final frequency resolution in Hz.
    length_time_data_samples : int
        Corresponding length of time data to the frequency vector

    """
    nyquist_hz = sampling_rate_hz / 2.0
    length_f_vec = int(nyquist_hz / delta_f_hz + 0.5)
    if length_f_vec % 2 == 0:
        length_f_vec += 1  # Ensure odd length
    f_vec = np.linspace(0.0, nyquist_hz, length_f_vec, endpoint=True)
    delta_f_hz = float(f_vec[1])
    length_time_data_samples = (length_f_vec - 1) * 2
    return f_vec, delta_f_hz, length_time_data_samples
