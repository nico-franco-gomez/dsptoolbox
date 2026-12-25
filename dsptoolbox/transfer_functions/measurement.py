"""
Transfer functions and impulse responses from measured signals
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.fft import rfft as rfft_scipy

from ..classes import ImpulseResponse, Signal, Spectrum
from ..helpers.other import (
    _pad_trim,
    find_frequencies_above_threshold,
    find_nearest_points_index_in_vector,
)
from ..helpers.windows import calculate_tukey_like_window as _calculate_window
from ..standard._spectral_methods import _welch
from ..standard.enums import SpectrumScaling, Window
from .enums import TransferFunctionType
from .windowing import find_ir_latency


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


def spectral_deconvolve(
    output: Signal,
    input: Signal,
    apply_regularization: bool = True,
    start_stop_hz: ArrayLike | None = None,
    threshold_db: float = -30.0,
    padding: bool = False,
    keep_original_length: bool = False,
) -> ImpulseResponse:
    """Deconvolution by spectral division of two signals. If the denominator
    signal only has one channel, the deconvolution is done using that channel
    for all channels of the numerator.

    Parameters
    ----------
    output : `Signal`
        Numerator during deconvolution. It corresponds to the output in the
        measurement of a linear system.
    input : `Signal`
        Denominator during deconvolution. This corresponds to the input in a
        linear system measurement.
    apply_regularization : bool, optional
        When True, a regularization window is applied for avoiding noise
        outside the excitation frequency region. Default: True.
    start_stop_hz : array-like or `None`, optional
        This is a vector of length 2 or 4 with frequency values that define the
        frequency region of the input (denominator) that has some energy during
        the deconvolution, i.e., this is the regularization range. If length
        is 2, the outer bounds are computed with half an octave distance.
        Pass `None` to use an automatic mode that recognizes the start and stop
        of the denominator (it assumes a pink-like spectrum). Default: `None`.
    threshold_db : float, optional
        Threshold in dBFS for the automatic creation of the frequency window
        for the regularization during deconvolution. Default: -30.
    padding : bool, optional
        Pads the time data with 2 length. Done for separating distortion
        in negative time bins when deconvolving sweep measurements.
        Default: `False`.
    keep_original_length : bool, optional
        Only regarded when padding is `True`. It trims the newly deconvolved
        data to its original length. Default: `False`.

    Returns
    -------
    new_sig : `Signal`
        Deconvolved signal.

    Notes
    -----
    - The deconvolution delivers an impulse response for the linear system that is not
      constrained in amplitude since some linear systems might amplify an input
      significantly and the true peak value should be preserved. This is also highly
      dependent on the phase response.

    """
    assert output.time_data.shape[0] == input.time_data.shape[0], (
        "Lengths do not match for spectral deconvolution"
    )
    if input.number_of_channels != 1:
        assert output.number_of_channels == input.number_of_channels, (
            "The number of channels do not match."
        )
        multichannel = False
    else:
        multichannel = True
    assert output.sampling_rate_hz == input.sampling_rate_hz, (
        "Sampling rates do not match"
    )
    if not apply_regularization:
        assert start_stop_hz is None, (
            "No start_stop_hz vector can be passed when using standard mode"
        )

    output = output.copy()
    input = input.copy()
    original_length = output.time_data.shape[0]

    if padding:
        output.time_data = _pad_trim(output.time_data, original_length * 2)
        input.time_data = _pad_trim(input.time_data, original_length * 2)

    # The spectra must have exactly the length used for the inverse FFT. The
    # signals' spectrum parameters (padding to a fast length, scaling) do
    # not apply here
    time_length = output.time_data.shape[0]
    fs_hz = output.sampling_rate_hz
    freqs_hz = np.fft.rfftfreq(time_length, 1 / fs_hz)
    denum_fft = rfft_scipy(input.time_data, n=time_length, axis=0)
    num_fft = rfft_scipy(output.time_data, n=time_length, axis=0)

    new_time_data = np.zeros_like(output.time_data)

    if start_stop_hz is not None and len(start_stop_hz) not in (2, 4):
        raise ValueError("start_stop_hz vector should have 2 or 4 values")

    for n in range(output.number_of_channels):
        n_denum = 0 if multichannel else n
        if apply_regularization:
            # Recomputed per channel: the automatic mode depends on the
            # denominator channel currently being deconvolved
            channel_start_stop_hz = (
                find_frequencies_above_threshold(
                    denum_fft[:, n_denum], freqs_hz, threshold_db
                )
                if start_stop_hz is None
                else start_stop_hz
            )
            if len(channel_start_stop_hz) == 2:
                channel_start_stop_hz = np.array(
                    [
                        channel_start_stop_hz[0] / np.sqrt(2),
                        channel_start_stop_hz[0],
                        channel_start_stop_hz[1],
                        np.min([channel_start_stop_hz[1] * np.sqrt(2), fs_hz / 2]),
                    ]
                )
        else:
            channel_start_stop_hz = None

        new_time_data[:, n] = _spectral_deconvolve(
            num_fft[:, n],
            denum_fft[:, n_denum],
            freqs_hz,
            time_length,
            start_stop_hz=channel_start_stop_hz,
            regularized=apply_regularization,
        )
    new_sig = ImpulseResponse(
        None, new_time_data, output.sampling_rate_hz, constrain_amplitude=False
    )
    if padding and keep_original_length:
        new_sig.time_data = _pad_trim(new_sig.time_data, original_length)
    return new_sig


def compute_transfer_function(
    output: Signal,
    input: Signal,
    window_length_samples: int,
    mode: TransferFunctionType = TransferFunctionType.H2,
) -> Spectrum:
    """Gets transfer function H1, H2 or H3 (for stochastic signals). If the
    input signal only has one channel, it is assumed to be the input for all of
    the channels of the output.

    The spectrum parameters for the input will be used for the computation.

    Parameters
    ----------
    output : `Signal`
        Signal with output channels.
    input : `Signal`
        Signal with input channels.
    window_length_samples : int
        Window length for the IR. Spectrum has the length.
    mode : TransferFunction, optional
        Type of transfer function. Default: H2.

    Returns
    -------
    spec : `Spectrum`
        Transfer functions as Spectrum. Coherences are also computed and saved
        as `coherence` attribute.

    Notes
    -----
    - SNR can be gained from the coherence: `snr = coherence / (1 - coherence)`

    """
    assert input.sampling_rate_hz == output.sampling_rate_hz, (
        "Sampling rates do not match"
    )
    assert input.time_data.shape[0] == output.time_data.shape[0], (
        "Signal lengths do not match"
    )
    if input.number_of_channels != 1:
        assert input.number_of_channels == output.number_of_channels, (
            "Channel number does not match between signals"
        )
        multichannel = False
    else:
        multichannel = True

    # Welch's method is applied with the input's parameters, but with the
    # window length that the requested spectrum length asks for. The auto- and
    # cross-spectra must be power spectra: an amplitude scaling (such as the
    # default FFTBackward) takes their square root, which would turn the
    # estimators into the square root of the transfer function and the
    # coherence into its square root. Any power scaling works, since the
    # scaling factors cancel in every ratio.
    parameters = input.spectrum_parameters

    def welch(
        x: NDArray[np.float64], y: NDArray[np.float64] | None, fs_hz: int
    ) -> NDArray[np.float64]:
        return _welch(
            x,
            y,
            fs_hz,
            window_type=parameters.window_type,
            window_length_samples=window_length_samples,
            overlap_percent=parameters.overlap_percent,
            detrend=parameters.detrend,
            average=parameters.average,
            scaling=SpectrumScaling.PowerSpectrum,
        )

    coherence = np.zeros((window_length_samples // 2 + 1, output.number_of_channels))
    tf: NDArray[np.complex128] = np.zeros(
        (window_length_samples // 2 + 1, output.number_of_channels),
        dtype=np.complex128,
    )
    if multichannel:
        G_xx = welch(input.time_data[:, 0], None, input.sampling_rate_hz)
    for n in range(output.number_of_channels):
        G_yy = welch(output.time_data[:, n], None, input.sampling_rate_hz)
        if multichannel:
            n_input = 0
        else:
            n_input = n
            G_xx = welch(input.time_data[:, n_input], None, input.sampling_rate_hz)
        if mode == TransferFunctionType.H2:
            G_yx = welch(
                output.time_data[:, n],
                input.time_data[:, n_input],
                output.sampling_rate_hz,
            )
        G_xy = welch(
            input.time_data[:, n_input],
            output.time_data[:, n],
            output.sampling_rate_hz,
        )

        match mode:
            case TransferFunctionType.H1:
                tf[:, n] = G_xy / G_xx
            case TransferFunctionType.H2:
                tf[:, n] = G_yy / G_yx
            case TransferFunctionType.H3:
                tf[:, n] = G_xy / np.abs(G_xy) * (G_yy / G_xx) ** 0.5
            case _:
                raise ValueError("Unsupported transfer function type")
        coherence[:, n] = np.abs(G_xy) ** 2 / G_xx / G_yy
    spec = Spectrum(
        np.fft.rfftfreq(window_length_samples, 1 / input.sampling_rate_hz), tf
    )
    spec = spec.set_coherence(coherence)
    return spec


def average_irs(
    signal: ImpulseResponse,
    time_average: bool = True,
    normalize_energy: bool = True,
) -> ImpulseResponse:
    """Averages all channels of a given IR. It can either use a time domain
    average while time-aligning all channels to the one with the longest
    latency, or average directly their magnitude and phase responses.

    Parameters
    ----------
    signal : `ImpulseResponse`
        Signal with channels to be averaged over.
    time_average : bool, optional
        When True, the IRs are time-aligned to the channel with the largest
        (minimum-phase) latency and then averaged in the time domain. False
        averages directly the magnitude and phase of each IR. Default: True.
    normalize_energy : bool, optional
        When `True`, every channel is scaled so that it carries the same
        energy as the first channel before averaging. Beware that the
        averaged result might be clipped if the impulses are already at or
        close to 0 dBFS. Default: `True`.

    Returns
    -------
    avg_sig : `ImpulseResponse`
        Averaged impulse response.

    Notes
    -----
    - The energy normalization applies the amplitude factor
      `sqrt(E_0 / E_i)` to each channel, so that its energy
      `E_i = sum(x_i**2)` matches that of the first channel.

    """
    assert type(signal) is ImpulseResponse, "This is only valid for an impulse response"
    assert signal.number_of_channels > 1, (
        "Signal has only one channel so no meaningful averaging can be done"
    )
    avg_sig = signal.copy()
    working = signal.copy()

    if normalize_energy:
        energies = np.sum(signal.time_data**2.0, axis=0)
        assert np.all(energies > 0.0), (
            "At least one channel is all-zero, its energy cannot be normalized"
        )
        working.constrain_amplitude = False
        working.time_data = signal.time_data * (energies[0] / energies) ** 0.5

    if not time_average:
        # Obtain channel magnitude and phase spectra
        sp = np.fft.rfft(working.time_data, axis=0)
        mag = np.abs(sp)
        pha = np.unwrap(np.angle(sp), axis=0)

        # Build averages
        new_mag = np.mean(mag, axis=1)
        new_pha = np.mean(pha, axis=1)
        # New signal
        new_sp = new_mag * np.exp(1j * new_pha)

        # New time data and signal object
        new_time_data = np.fft.irfft(new_sp[..., None], n=signal.length_samples, axis=0)
    else:
        working_time_data = working.time_data.copy()
        latencies = find_ir_latency(working)
        channel_to_follow = np.argmax(latencies)
        for i in range(working.number_of_channels):
            if channel_to_follow == i:
                continue
            latency_s = (
                latencies[channel_to_follow] - latencies[i]
            ) / working.sampling_rate_hz
            new_channel = working.get_channels(i).fractional_delay(
                latency_s, keep_length=True
            )
            working_time_data[:, i] = new_channel.time_data[:, 0]
        new_time_data = np.mean(working_time_data, axis=1)

    avg_sig.time_data = new_time_data
    return avg_sig
