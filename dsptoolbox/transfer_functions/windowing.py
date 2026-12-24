"""
Windowing and trimming of impulse responses
"""

from warnings import warn

import numpy as np
from numpy.typing import NDArray
from scipy.fft import next_fast_len
from scipy.signal import get_window, hilbert
from scipy.signal import get_window as get_window_scipy

from ..classes import ImpulseResponse, Spectrum
from ..helpers.gain_and_level import from_db, to_db
from ..helpers.latency import _get_fractional_impulse_peak_index
from ..helpers.other import _fit_line, _pad_trim, _pearson_r
from ..helpers.windows import calculate_tukey_like_window as _calculate_window
from ..standard import latency
from ..standard.enums import Window, WindowType
from ..tools import time_smoothing
from ._backend import _fdw_backend
from .phase import min_phase_ir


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
        # Any level is allowed in the first window: the envelope can be above the
        # peak of the samples, mostly at low frequencies
        current_window_mean_db: float = np.inf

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


def window_ir(
    signal: ImpulseResponse,
    total_length_samples: int,
    adaptive: bool = True,
    constant_percentage: float = 0.75,
    window_type: WindowType | list[WindowType] = Window.Hann,
    at_start: bool = True,
    offset_samples: int = 0,
    left_to_right_flank_length_ratio: float = 1.0,
) -> tuple[ImpulseResponse, NDArray]:
    """Windows an IR with trimming and selection of constant valued length.
    This is equivalent to a tukey window whose flanks can be selected to be
    any type. The peak of the impulse response is aligned to correspond to
    the first value with amplitude 1 of the window.

    BEWARE: This function moves the starting point for each channel, thus losing
    timing information between channels.

    Parameters
    ----------
    signal : `ImpulseResponse`
        Signal to window
    total_length_samples : int
        Total window length in samples.
    adaptive : bool, optional
        When `True`, some design parameters will modified in case that the
        IR does not have enough samples to accomodate them. See Notes for
        more details. Default: `True`.
    constant_percentage : float, optional
        Percentage (between 0 and 1) of the window's length that should be
        constant value. Default: 0.75.
    window_type : WindowType, list[WindowType], optional
        Window function to be used for the flanks. Pass a list containing two
        windows to use different windows for the left and right flanks
        respectively. Default: Hann.
    at_start : bool, optional
        Windows the start with a rising window as well as the end.
        Default: `True`.
    offset_samples : int, optional
        Passing an offset in samples delays the impulse w.r.t. the first window
        value with amplitude 1. The offset must be inside the constant region
        of the window. Default: 0.
    left_to_right_flank_length_ratio : float, optional
        This is the length ratio between left and right flanks. For instance,
        2 leads to a length of the left flank twice as long as the right one,
        while 0.1 would be a tenth of the length. Default: 1 (equal length).

    Returns
    -------
    new_sig : `ImpulseResponse`
        Windowed signal. The used window is also saved under `new_sig.window`.
    start_positions_samples : NDArray
        This array contains the position index of the start of the IR in
        each channel of the original IR (relative to the possibly padded
        windowed IR).

    Notes
    -----
    - With `adaptive=True`, following modifications are allowed:
        - Left flank length is variable to fit the first part of the IR. The
          offset is always maintained.
        - Constant amplitude part of the window is modified in order to fit
          the right flank into the IR. If the IR is too short, there might
          be only a couple samples with constant amplitude.

    - With `adaptive=False`, the desired window might not fit the given IR.
      In that case, the window values that will be multiplied with zero-padded
      parts of the window are set to 0 in order to make them visible.

    """
    assert type(signal) is ImpulseResponse, "This is only valid for an impulse response"
    assert constant_percentage < 1 and constant_percentage >= 0, (
        "Constant percentage can not be larger than 1 or smaller than 0"
    )
    assert offset_samples >= 0, "Offset must be positive"
    assert offset_samples <= constant_percentage * total_length_samples, (
        "Offset is too large for the constant part of the window and its "
        + "total length"
    )
    assert left_to_right_flank_length_ratio >= 0, (
        "Ratio between window flanks must be a positive number"
    )

    new_time_data = np.zeros((total_length_samples, signal.number_of_channels))
    start_positions_samples: NDArray[np.int_] = np.zeros(
        signal.number_of_channels, dtype=int
    )
    window = np.zeros((total_length_samples, signal.number_of_channels))

    for n in range(signal.number_of_channels):
        (
            new_time_data[:, n],
            window[:, n],
            start_positions_samples[n],
        ) = _window_this_ir_tukey(
            signal.time_data[:, n],
            total_length_samples,
            window_type,
            constant_percentage,
            at_start,
            offset_samples,
            left_to_right_flank_length_ratio,
            adaptive,
        )

    new_sig = signal.copy_with_new_time_data(new_time_data)
    new_sig = new_sig.set_window(window)
    return new_sig, start_positions_samples


def window_ir_tukey(
    ir: ImpulseResponse,
    left_flank_s: float | None,
    right_flank_s: float | None,
    window_flank_type: WindowType = Window.Hann,
) -> ImpulseResponse:
    """This function applies a Tukey-like window to all channels of an
    `ImpulseResponse`. This preserves timing information across channels in contrast
    to `window_ir`.

    Parameters
    ----------
    ir : `ImpulseResponse`
        Impulse response to apply window to.
    left_flank_s : float, None
        Duration of the left flank of the windw in seconds. Pass `None` to avoid
        applying a window to the left flank altogether.
    right_flank_s : float, None
        Duration of the right flank of the windw in seconds. Pass `None` to avoid
        applying a window to the right flank altogether.
    window_flank_type : WindowType, optional
        Window type to compute the flanks from. See `Notes` for details. Default: Hann.

    Returns
    -------
    `ImpulseResponse`
        New impulse response with applied window.

    Notes
    -----
    - The usual Tukey window applies flanks that correspond to a Hann window. This
      function offers the possibility of applying any type of from the supported
      Window types.

    """
    assert type(ir) is ImpulseResponse, "This is only valid for an impulse response"
    assert left_flank_s is not None or right_flank_s is not None, (
        "At least one flank length should be passed"
    )
    assert window_flank_type != Window.Tukey, (
        "Tukey window type is not supported here. "
        + "For computing a standard Tukey window, pass `Hann` as window type"
    )

    left_flank_duration_samples = (
        int(left_flank_s * ir.sampling_rate_hz + 0.5) if left_flank_s is not None else 0
    )
    right_flank_duration_samples = (
        int(right_flank_s * ir.sampling_rate_hz + 0.5)
        if right_flank_s is not None
        else 0
    )
    assert (
        left_flank_duration_samples + right_flank_duration_samples <= ir.length_samples
    ), "Flanks overlap given the current IR length"

    window = np.ones((ir.length_samples, 1))

    if left_flank_duration_samples > 0:
        window[:left_flank_duration_samples, 0] = get_window_scipy(
            window_flank_type.to_scipy_format(),
            left_flank_duration_samples * 2,
        )[:left_flank_duration_samples]
    if right_flank_duration_samples > 0:
        window[-right_flank_duration_samples:, 0] = get_window_scipy(
            window_flank_type.to_scipy_format(),
            right_flank_duration_samples * 2,
        )[right_flank_duration_samples:]
    new_ir = ir.copy_with_new_time_data(ir.time_data * window)
    new_ir = new_ir.set_window(np.repeat(window, ir.number_of_channels, 1))
    return new_ir


def window_centered_ir(
    signal: ImpulseResponse,
    total_length_samples: int,
    window_type: WindowType = Window.Hann,
) -> tuple[ImpulseResponse, NDArray]:
    """This function windows an IR placing its peak in the middle. It trims
    it to the total length of the window or pads it to the desired length
    (padding in the end, window has `total_length`).

    Parameters
    ----------
    signal : `ImpulseResponse`
        Signal to window
    total_length_samples : int
        Total window length in samples.
    window_type : WindowType, optional
        Window function to be used. Default: Hann.

    Returns
    -------
    new_sig : `ImpulseResponse`
        Windowed signal. The used window is also saved under `new_sig.window`.
    start_positions_samples : NDArray
        This array contains the position index of the start of the IR in
        each channel of the original IR.

    Notes
    -----
    - If the window seems truncated, it is because the length and peak position
      were longer than the IR, so that it had to be zero-padded to match the
      given length.

    """
    assert type(signal) is ImpulseResponse, "This is only valid for an impulse response"

    new_time_data = np.zeros((total_length_samples, signal.number_of_channels))
    start_positions_samples: NDArray[np.int_] = np.zeros(
        signal.number_of_channels, dtype=int
    )
    window = np.zeros((total_length_samples, signal.number_of_channels))

    for n in range(signal.number_of_channels):
        (
            new_time_data[:, n],
            window[:, n],
            start_positions_samples[n],
        ) = _window_this_ir(signal.time_data[:, n], total_length_samples, window_type)

    new_sig = signal.copy_with_new_time_data(new_time_data)
    new_sig = new_sig.set_window(window)
    return new_sig, start_positions_samples


def window_frequency_dependent(
    ir: ImpulseResponse,
    cycles: int,
    end_window_value_db: float = -50.0,
) -> Spectrum:
    """A spectrum with frequency-dependent windowing defined by cycles is
    returned. To this end, a variable gaussian window is applied.

    A width of 5 cycles means that there are 5 periods of each frequency
    before the window values hit `end_window_value_db`.

    The output spectrum can be converted to a time series with a IRFFT. Its
    frequency vector has linear resolution.

    Parameters
    ----------
    ir : `ImpulseResponse`
        Impulse response from which to extract the spectrum.
    cycles : int
        Number of cycles to include for each frequency bin. It defines
        the window lengths.
    end_window_value_db : float, optional
        This is the value that the gaussian window should have at its given
        width in dB. It must be below 0 dB. Default: -50.

    Returns
    -------
    Spectrum
        Complex spectrum.

    Notes
    -----
    - It is recommended that the impulse response has been already left- and
      right-windowed using, for instance, a tukey window. However, its length
      should be somewhat larger than the longest window (this depends on the
      number of cycles and lowest frequency).
    - The length of the IR should be as short as possible for a fast
      computation. This implementation will use numba, if available, for
      parallelizing the computation.
    - The implemented method is a straight-forward windowing in the time domain
      for each respective frequency bin. Warping the IR is another valid
      approach, but its frequency resolution will not be linear.

    """
    assert type(ir) is ImpulseResponse, "This is only valid for an impulse response"
    assert end_window_value_db < 0.0, "Window ends must be less than 0 dB"

    end_window_value = from_db(end_window_value_db, True)
    fs = ir.sampling_rate_hz

    # Avoid 0. frequency
    f = np.fft.rfftfreq(ir.length_samples, 1 / fs)[1:]
    cycles_per_freq_samples = np.round(fs / f * cycles).astype(int)
    spec: NDArray[np.complex128] = np.zeros(
        (len(f), ir.number_of_channels), dtype=np.complex128, order="C"
    )

    # Alpha such that window is exactly end_window_value after the number of
    # required samples for each frequency
    half = (ir.length_samples - 1) / 2
    alpha_factor = np.log(1 / (end_window_value) ** 2) ** 0.5 * half

    # Construct window vectors
    ind_max = np.argmax(np.abs(ir.time_data), axis=0)
    n = np.zeros_like(ir.time_data)
    for ch in range(ir.number_of_channels):
        n[:, ch] = np.arange(-ind_max[ch], ir.length_samples - ind_max[ch])

    # Precompute some window factors
    n = (-0.5 * (n / half) ** 2.0).astype(np.complex128)
    alpha = ((alpha_factor / cycles_per_freq_samples) ** 2.0).astype(
        np.complex128, order="C"
    )

    freqs_normalized = (f * (ir.length_samples / fs)).astype(np.complex128, order="C")
    dft_factor = np.repeat(
        -2j
        * np.pi
        * np.linspace(0.0, 1.0, ir.length_samples, endpoint=False)[..., None],
        repeats=ir.number_of_channels,
        axis=1,
    ).astype(np.complex128, order="C")

    spec = _fdw_backend(
        ir.time_data.astype(np.complex128, order="C"),
        freqs_normalized,
        dft_factor,
        spec,
        alpha,
        n,
    )
    return Spectrum(np.hstack([0.0, f]), np.pad(spec, ((1, 0), (0, 0))))


def find_ir_latency(
    ir: ImpulseResponse, compare_to_min_phase_ir: bool = True
) -> NDArray[np.float64]:
    """Find the subsample maximum of each channel of the IR.

    Parameters
    ----------
    ir : `ImpulseResponse`
        Impulse response to find the maximum.
    compare_to_min_phase_ir : bool, optional
        When True, the latency is found by comparing the latency of the IR in
        relation to its minimum phase equivalent. When False, the peak in the
        time data is searched. Both cases are done with subsample accuracy. For
        the former, the padding factor 8 is used. Default: True.

    Returns
    -------
    latency_samples : NDArray[np.float64]
        Array with the position of each channel's latency in samples.

    """
    assert type(ir) is ImpulseResponse, "This is only valid for an impulse response"
    if compare_to_min_phase_ir:
        min_ir = min_phase_ir(ir)
        return latency(ir, min_ir, 1)[0]

    return _get_fractional_impulse_peak_index(ir.time_data, 1)


def trim_ir(
    ir: ImpulseResponse,
    channel: int | None = None,
    start_offset_s: float | None = 20e-3,
) -> tuple[ImpulseResponse, int, int]:
    """Trim an IR in the beginning and end. This method acts only on one
    channel and returns it trimmed. For defining the ending, a smooth envelope
    of the energy time curve (ETC) is used, as well as the assumption that the
    energy should decay monotonically after the impulse arrives. See notes for
    details.

    Parameters
    ----------
    ir : `ImpulseResponse`
        Impulse response to trim.
    channel : int, None, optional
        Channel to take from `rir`. Pass None to apply to all channels and
        return a multichannel signal that has the largest time boundaries found
        across all channels. Default: None.
    start_offset_s : float, None, optional
        This is the time prior to the peak value that is left after trimming.
        Pass 0 to start the IR one sample prior to peak value or a very big
        offset (or None) to avoid any trimming at the beginning. Default: 20e-3
        (20 milliseconds).

    Returns
    -------
    trimmed_ir : `ImpulseResponse`
        IR with the new length.
    start : int
        Start index of the trimmed IR in the original vector.
    stop : int
        Stop index of the trimmed IR in the original vector.

    Notes
    -----
    - The method employed for finding the ending of the IR works as follows:

        - A (hilbert) envelope is computed in dB (energy time curve). This is
          smoothed by exponential averaging with 20 ms.
        - Non-overlapping windows with lengths 10, 30, 50 and 80 ms are
          checked starting from the impulse and going forwards. The first
          window to contain more energy than the previous one is regarded as
          the end of the IR.
        - Pearson correlation coefficients (cc) of the energy decay for the
          segments obtained with each window size are computed. The final end
          point is selected following criteria:

            - If a good linear fit is obtained (cc < -0.95), it is used as
              the final point.
            - Else, if there are acceptable fits (cc < -0.9), the ending
              point is the averaged from these.
            - Else, if there are any fits with cc < -0.7, they are all averaged
              but the best one is weighted significantly stronger.
            - If no fit has cc < -0.7, all are averaged together with the
              total length of the IR weighted stronger than the other values.

    """
    # Pass a large offset that won't trim the start
    start_offset_s = (
        len(ir) / ir.sampling_rate_hz if start_offset_s is None else start_offset_s
    )
    assert start_offset_s >= 0, "Offset must be at least 0"

    # Single-channel case
    if channel is not None:
        trimmed_rir = ir.get_channels(channel)
        td = trimmed_rir.time_data.squeeze()
        start, stop, _ = _trim_ir(
            td,
            ir.sampling_rate_hz,
            start_offset_s,
        )
        trimmed_rir.time_data = td[start:stop]
        return trimmed_rir, start, stop

    starts: NDArray[np.int_] = np.zeros(ir.number_of_channels, dtype=np.int_)
    stops = starts.copy()

    for ch in range(ir.number_of_channels):
        starts[ch], stops[ch], _ = _trim_ir(
            ir.time_data[:, ch],
            ir.sampling_rate_hz,
            start_offset_s,
        )

    start = int(np.min(starts))
    stop = int(np.max(stops))
    return (
        ir.copy_with_new_time_data(ir.time_data[start:stop, ...]),
        start,
        stop,
    )
