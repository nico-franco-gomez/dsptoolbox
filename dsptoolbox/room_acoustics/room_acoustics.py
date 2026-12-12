"""
High-level methods for room acoustics functions
"""

import numpy as np
from numpy.typing import NDArray
from scipy.signal import convolve, oaconvolve

from ..classes import Filter, ImpulseResponse, MultiBandSignal, Signal
from ..filterbanks import fractional_octave_bands, linkwitz_riley_crossovers
from ..helpers.other import _pad_trim, find_nearest_points_index_in_vector
from ..helpers.rng import RngLike, _get_rng
from ..standard.enums import (
    FilterBankMode,
    FilterPassType,
    IirDesignMethod,
)
from ._room_acoustics import (
    ShoeboxRoom,
    _add_reverberant_tail_noise,
    _c80_from_rir,
    _complex_mode_identification,
    _d50_from_rir,
    _find_ir_start,
    _generate_rir,
    _reverb,
    _ts_from_rir,
)
from .enums import ReverbTime, RoomAcousticsDescriptor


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


def complex_mode_indicator_function(
    irs: ImpulseResponse | list[ImpulseResponse],
    f_range_hz: tuple[float, float] | None = None,
    frequency_resolution_hz: float | None = None,
    antiresonances: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Compute the complex mode indicator function (CMIF) of a set of
    impulse responses arranged as a frequency response function (FRF) matrix
    H(omega) with shape (outputs, inputs).

    Parameters
    ----------
    irs : `ImpulseResponse` or list of `ImpulseResponse`
        A single `ImpulseResponse` is interpreted as one input (e.g., a source)
        with its channels as outputs (e.g., receivers). A list is interpreted
        as one `ImpulseResponse` per input, all of them with the same outputs
        (channels), sampling rate and length.
    f_range_hz : tuple[float, float], optional
        Frequency range to return. Pass `None` to return all frequencies.
        Default: `None`.
    frequency_resolution_hz : float, optional
        Desired frequency resolution. The IRs are zero-padded to reach it, but
        they are never truncated: if they are already long enough, their
        natural (finer) resolution is kept. Pass `None` to use the natural
        resolution. Default: `None`.
    antiresonances : bool, optional
        When `True`, each spectrum is inverted (element-wise) so that
        antiresonances appear as peaks. Default: `False`.

    Returns
    -------
    frequency_hz : NDArray[np.float64]
        Frequency vector.
    cmif : NDArray[np.float64]
        Squared singular values with shape (frequency, min(outputs, inputs)),
        sorted in descending order. Column 0 is the primary CMIF.

    Notes
    -----
    - For a single input (or output), there is only one CMIF curve. It
      corresponds to the sum of squared magnitudes of all responses. Further
      curves, which allow separating closely-spaced or repeated modes, only
      exist with multiple inputs and outputs.
    - The singular values are invariant to a phase factor per output or per
      input (e.g., a delay per receiver or per source), but not to arbitrary
      phase differences between single responses.

    References
    ----------
    - R. J. Allemang, D. L. Brown. A complete review of the complex mode
      indicator function (CMIF) with applications. ISMA 2006.
      http://papers.vibetech.com/Paper17-CMIF.pdf

    """
    if isinstance(irs, ImpulseResponse):
        irs = [irs]
    assert len(irs) > 0, "At least one impulse response must be passed"
    for ir in irs:
        assert type(ir) is ImpulseResponse, "Only impulse responses are valid"
    fs = irs[0].sampling_rate_hz
    n_outputs = irs[0].number_of_channels
    length = irs[0].length_samples
    for ir in irs[1:]:
        assert ir.sampling_rate_hz == fs, "Sampling rates do not match"
        assert ir.number_of_channels == n_outputs, (
            "All impulse responses must have the same number of channels"
        )
        assert ir.length_samples == length, (
            "All impulse responses must have the same length"
        )

    n_fft = length
    if frequency_resolution_hz is not None:
        assert frequency_resolution_hz > 0, "Frequency resolution must be positive"
        n_fft = max(length, int(np.ceil(fs / frequency_resolution_hz)))

    # Shape (frequency, output, input)
    spectra = np.stack(
        [np.fft.rfft(ir.time_data, n=n_fft, axis=0) for ir in irs], axis=-1
    )
    f = np.fft.rfftfreq(n_fft, 1 / fs)

    if f_range_hz is not None:
        assert len(f_range_hz) == 2, (
            "Range of frequencies must have a minimum and a maximum value"
        )
        ids = find_nearest_points_index_in_vector(f_range_hz, f)
        f = f[ids[0] : ids[1] + 1]
        spectra = spectra[ids[0] : ids[1] + 1]

    if antiresonances:
        spectra = 1 / spectra

    return f, _complex_mode_identification(spectra)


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


def generate_synthetic_rir(
    room: ShoeboxRoom,
    source_position: NDArray[np.float64],
    receiver_position: NDArray[np.float64],
    sampling_rate_hz: int,
    total_length_seconds: float = 0.5,
    add_noise_reverberant_tail: bool = False,
    apply_bandpass: bool = False,
    use_detailed_absorption: bool = False,
    max_order: int | None = None,
    rng: RngLike = None,
) -> ImpulseResponse:
    """This function returns a synthetized RIR in a shoebox-room using the
    image source model. The implementation is based on Brinkmann,
    et al. See References for limitations and advantages of this method.

    Parameters
    ----------
    room : `ShoeboxRoom`
        Room object with the information about the room properties.
    source_position : array-like
        Vector with length 3 corresponding to the source's position (x, y, z)
        in meters.
    receiver_position : array-like
        Vector with length 3 corresponding to the receiver's position (x, y, z)
        in meters.
    sampling_rate_hz : int
        Sampling rate of the generated impulse (in Hz). Default: `None`.
    total_length_seconds : float, optional
        Total length of the output RIR in seconds. Default: 0.5.
    add_noise_reverberant_tail : bool, optional
        When `True`, decaying noise is added to the IR in order to model
        the late reflections of the room. Default: `True`.
    apply_bandpass : bool, optional
        When `True`, a bandpass filter is applied to signal in order to obtain
        a realistic audio representation of the RIR. Default: `True`.
    use_detailed_absorption : bool, optional
        When `True`, The detailed absorption data of the room is used to
        generate the impulse response. This allows a more realistic RIR but at
        the expense of a much higher computational cost. Default: `False`.
    max_order : int, optional
        This gives the option to limit the order of reflections computed for
        the method. This is specially useful when detailed absorption is used
        and the room has a long reverberation time, since this kind of setting
        will take a specially long time to run. Pass `None` to use an automatic
        estimation for the maximum order. Default: `None`.
    rng : numpy.random.Generator, int, None, optional
        Random number generator or seed for the noise of
        `add_noise_reverberant_tail=True`, so that the output can be
        reproduced. Pass None to use a new, unpredictably seeded generator.
        Default: None.

    Returns
    -------
    rir : `ImpulseResponse`
        Newly generated RIR.

    References
    ----------
    - Brinkmann, Fabian & Erbes, Vera & Weinzierl, Stefan. (2018). Extending
      the closed form image source model for source directivity.
    - pyroomacoustics: https://github.com/LCAV/pyroomacoustics

    Notes
    -----
    Depending on the computer and the given reverberation time, this function
    can take a relatively long runtime. If a faster or more flexible
    implementation is needed, please refer to the pyroomacoustics package
    (see references).

    """
    assert sampling_rate_hz is not None, "Sampling rate can not be None"
    assert type(room) is ShoeboxRoom, "Room must be of type ShoeboxRoom"
    source_position = np.asarray(source_position)
    receiver_position = np.asarray(receiver_position)
    assert room.check_if_in_room(source_position), (
        "Source is not located inside the room"
    )
    assert room.check_if_in_room(receiver_position), (
        "Receiver is not located inside the room"
    )

    total_length_samples = int(total_length_seconds * sampling_rate_hz)

    if not use_detailed_absorption:
        # ====== Frequency independent
        rir = _generate_rir(
            room_dim=room.dimensions_m,
            alpha=room.absorption_coefficient,
            s_pos=source_position,
            r_pos=receiver_position,
            rt=room.t60_s,
            mo=max_order,
            sr=sampling_rate_hz,
        )
        rir = _pad_trim(rir, total_length_samples)
        # Prune possible nan values
        np.nan_to_num(rir, copy=False, nan=0)
    else:
        # ====== Frequency dependent
        assert hasattr(room, "detailed_absorption"), (
            "Given room has no detailed absorption dictionary"
        )
        # Create filter bank
        freqs = room.detailed_absorption["center_frequencies"][:-1] * np.sqrt(2)
        fb = linkwitz_riley_crossovers(
            crossover_frequencies_hz=freqs,
            order=12,
            sampling_rate_hz=sampling_rate_hz,
        )

        # Accumulator
        rir = np.zeros(total_length_samples)

        for ind in range(fb.number_of_bands):
            alphas = room.detailed_absorption["absorption_matrix"][:, ind]
            rir_band = _generate_rir(
                room_dim=room.dimensions_m,
                alpha=alphas,
                s_pos=source_position,
                r_pos=receiver_position,
                rt=room.t60_s,
                mo=max_order,
                sr=sampling_rate_hz,
            )
            rir_band = _pad_trim(rir_band, total_length_samples)
            # Prune possible nan values
            np.nan_to_num(rir_band, copy=False, nan=0)
            rir0 = ImpulseResponse(None, rir_band, sampling_rate_hz)
            rir_multi = fb.filter_signal(rir0, zero_phase=True)
            rir += rir_multi.bands[ind].time_data[:, 0]

    # Add decaying noise as reverberant tail
    if add_noise_reverberant_tail:
        if not hasattr(room, "mixing_time_s"):
            room.get_mixing_time(True, n_reflections=1000)
        if room.mixing_time_s is None:
            room.get_mixing_time(True, n_reflections=1000)
        rir = _add_reverberant_tail_noise(
            rir,
            room.mixing_time_s,
            room.t60_s,
            sr=sampling_rate_hz,
            rng=_get_rng(rng),
        )

    rir_output = ImpulseResponse(None, rir, sampling_rate_hz)

    # Bandpass signal in order to have a realistic audio signal representation
    if apply_bandpass:
        f = Filter.iir_filter(
            order=12,
            frequency_hz=[20.0, (sampling_rate_hz // 2) * 0.9],
            filter_design_method=IirDesignMethod.Butterworth,
            type_of_pass=FilterPassType.Bandpass,
            sampling_rate_hz=sampling_rate_hz,
        )
        filtered_rir = f.filter_signal(rir_output)
        rir_output = ImpulseResponse.from_time_data(
            filtered_rir.time_data, sampling_rate_hz
        )

    return rir_output


def descriptors(
    rir: Signal | MultiBandSignal,
    descriptor: RoomAcousticsDescriptor,
    automatic_trimming_rir: bool = True,
) -> NDArray[np.float64]:
    """Returns a desired room acoustics descriptor from an RIR.

    Parameters
    ----------
    rir : `ImpulseResponse` or `MultiBandSignal`
        Room impulse response. If it is a multi-channel signal, the descriptor
        given back has the shape (channel). If it is a `MultiBandSignal`,
        the descriptor has shape (band, channel).
    descriptor : RoomAcousticsDescriptor
        This defines the descriptor to be computed.
    automatic_trimming_rir : bool, optional
        When `True`, the RIR is automatically trimmed after a certain energy
        threshold relative to the peak value has been surpassed. See notes
        for details on the algorithm. This parameter is ignored when computing
        the bass ratio. Default: `True`.

    Returns
    -------
    output_descriptor : NDArray[np.float64]
        Array containing the output descriptor. If RIR is a `Signal`,
        it has shape (channel). If RIR is a `MultiBandSignal`, the array has
        shape (band, channel).

    Notes
    -----
    - For defining the ending of the IR automatically, `trim_rir` is used.
      Refer to the documentation for more details.

    """
    if isinstance(rir, Signal):
        if descriptor == RoomAcousticsDescriptor.D50:
            func = _d50_from_rir
        elif descriptor == RoomAcousticsDescriptor.C80:
            func = _c80_from_rir
        elif descriptor == RoomAcousticsDescriptor.CenterTime:
            func = _ts_from_rir
        else:
            # Bass ratio
            return _bass_ratio(rir)

        desc = np.zeros(rir.number_of_channels)
        for ch in range(rir.number_of_channels):
            desc[ch] = func(
                rir.time_data[:, ch].copy(),
                rir.sampling_rate_hz,
                automatic_trimming_rir,
            )
    elif type(rir) is MultiBandSignal:
        assert descriptor != RoomAcousticsDescriptor.BassRatio, (
            "Bass-ratio is not a valid descriptor to be used on a "
            + "MultiBandSignal. Pass a RIR as Signal to compute it"
        )
        desc = np.zeros((rir.number_of_bands, rir.number_of_channels))
        for ind, b in enumerate(rir):
            desc[ind, :] = descriptors(b, descriptor=descriptor)
    else:
        raise TypeError("RIR must be of type Signal or MultiBandSignal")
    return desc


def _bass_ratio(rir: Signal) -> NDArray[np.float64]:
    """Core computation of bass ratio.

    Parameters
    ----------
    rir : `ImpulseResponse`
        RIR.

    Returns
    -------
    br : NDArray[np.float64]
        Bass ratio per channel.

    """
    fb = fractional_octave_bands(
        (125, 1000), filter_order=10, sampling_rate_hz=rir.sampling_rate_hz
    )[0]
    rir_multi = fb.filter_signal(rir, FilterBankMode.Parallel, zero_phase=True)
    rt, _ = reverb_time(rir_multi)
    br = np.zeros(rir.number_of_channels)
    for ch in range(rir.number_of_channels):
        br[ch] = (rt[0, ch] + rt[1, ch]) / (rt[2, ch] + rt[3, ch])
    return br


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
