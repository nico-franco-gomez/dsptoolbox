"""
Transforms based on the short-time Fourier transform, and the DFT
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from scipy.signal import get_window

from ..classes.filter import Filter
from ..classes.filterbank import FilterBank
from ..classes.signal import Signal
from ..classes.spectrum import Spectrum
from ..helpers.other import _pad_trim
from ..plots._style import _get_pyplot
from ..standard._framed_signal_representation import _reconstruct_framed_signal
from ..standard._spectral_methods import _get_overlap_samples
from ..standard.enums import FilterBankMode, FilterPassType
from ..standard.gain_and_level import rms
from ..standard.parameters import SpectrogramParameters
from ._backend import _dft_backend

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


def _pitch2frequency(tuning_a_hz: float = 440.0) -> NDArray[np.float64]:
    """This function returns a vector having frequencies for pitches
    0 to 127 (Midi compatible), where 0 is C0.

    Parameters
    ----------
    tuning_a_hz : float, optional
        Tuning for A4 in Hz. Default: 440.

    Returns
    -------
    freqs : NDArray[np.float64]
        Frequencies for each pitch. It always has length 128.

    """
    N = 128
    return tuning_a_hz * 2 ** ((np.arange(N) - 69) / 12)


def istft(
    stft: NDArray[np.complex128],
    original_signal: Signal | None = None,
    parameters: SpectrogramParameters | None = None,
    sampling_rate_hz: int | None = None,
) -> Signal:
    """This function transforms a complex STFT back into its respective time
    signal using the method presented in [1]. For this to be possible, it is
    necessary to know the parameters that were used while converting the signal
    into its STFT representation. Pass either the original `Signal`, which
    carries them, or a `SpectrogramParameters` together with the sampling
    rate.

    Parameters
    ----------
    stft : NDArray[np.complex128]
        Complex STFT with shape (frequency, time frame, channel). It is assumed
        that only positive frequencies (including 0) are present.
    original_signal : `Signal`, optional
        Initial signal from which the STFT matrix was generated. Its
        parameters, sampling rate and length are then used. Default: `None`.
    parameters : SpectrogramParameters, optional
        Parameters used to compute the STFT matrix. Only needed when no
        original signal is passed. Default: `None`.
    sampling_rate_hz : int, optional
        Sampling rate of the original signal. Only needed when no original
        signal is passed. Default: `None`.

    Returns
    -------
    reconstructed_signal : `Signal`
        Reconstructed signal from the complex STFT.

    Notes
    -----
    - In order to get the STFT (framed signal representation), it is probable
      that the original signal was zero-padded in the end. If the original
      signal is passed, the output will have the same length. If not, it might
      be longer by an amount of samples smaller than a window size.
    - Without padding, the samples after the last complete frame are not part of
      the STFT. They are 0 in the output.
    - The power scalings discard the phase, so that they cannot be inverted.
    - It is important to notice that if the original signal was detrended,
      this can not be recovered and might lead to small distortions in the
      reconstructed one.
    - Instabilities when the original STFT was not zero-padded are avoided by
      padding during reconstruction at the expense of small amplitude
      distortion at the edges.

    References
    ----------
    - [1]: D. Griffin and Jae Lim, "Signal estimation from modified short-time
      Fourier transform," in IEEE Transactions on Acoustics, Speech, and Signal
      Processing, vol. 32, no. 2, pp. 236-243, April 1984,
      doi: 10.1109/TASSP.1984.1164317.

    """
    assert stft.ndim == 3, (
        f"{stft.ndim} is not a valid number of dimensions. It must be 3"
    )

    if original_signal is not None:
        assert parameters is None, (
            "A signal was passed, no parameters should be passed as well"
        )
        parameters = original_signal.spectrogram_parameters
        sampling_rate_hz = original_signal.sampling_rate_hz
    else:
        assert parameters is not None and sampling_rate_hz is not None, (
            "Without an original signal, both parameters and the sampling "
            + "rate are needed"
        )

    assert parameters.scaling.is_amplitude_scaling(), (
        "A power scaling has no phase, the STFT cannot be inverted"
    )

    window_length = parameters.window_length_samples
    fft_length = parameters.fft_length_samples or window_length
    window = get_window(parameters.window_type.to_scipy_format(), window_length)

    if parameters.scaling.has_physical_units():
        assert isinstance(sampling_rate_hz, int)
        stft = stft / parameters.scaling.get_scaling_factor(
            fft_length, sampling_rate_hz, window
        )
        # DC and Nyquist appear only once in the one-sided spectrum
        stft[0, ...] *= 2**0.5
        if fft_length % 2 == 0:
            stft[-1, ...] *= 2**0.5

    td_framed = np.fft.irfft(
        stft, axis=0, n=fft_length, norm=parameters.scaling.fft_norm()
    )
    td_framed = td_framed[:window_length, ...]

    # Reconstruct from framed representation to continuous
    overlap = _get_overlap_samples(parameters.overlap_percent, window_length)
    step = window_length - overlap

    if parameters.padding:
        td = _reconstruct_framed_signal(td_framed, step_size=step, window=window)
        td = td[overlap : len(td) - overlap, :]
    else:
        extra_window = np.zeros_like(td_framed[:, 0, :])[:, np.newaxis, :]
        td_framed = np.append(extra_window, td_framed, axis=1)
        td_framed = np.append(td_framed, extra_window, axis=1)
        td = _reconstruct_framed_signal(td_framed, step_size=step, window=window)
        td = td[step:-step, :]

    if original_signal is not None:
        td = _pad_trim(td, original_signal.time_data.shape[0])
        reconstructed_signal = original_signal.copy_with_new_time_data(td)
    else:
        reconstructed_signal = Signal(
            None, time_data=td, sampling_rate_hz=sampling_rate_hz
        )
    return reconstructed_signal


def chroma_stft(
    signal: Signal,
    tuning_a_hz: float = 440,
    compression: float = 0.5,
    plot_channel: int = -1,
) -> (
    tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]
    | tuple[
        NDArray[np.float64],
        NDArray[np.float64],
        NDArray[np.float64],
        Figure,
        Axes,
    ]
):
    """This computes the Chroma Features and Pitch STFT. See [1] for details.

    Parameters
    ----------
    signal : `Signal`
        Signal for which to compute the chroma features. The saved parameters
        for the spectrogram are used to compute the STFT.
    tuning_a_hz : float, optional
        Tuning in Hz for the A4. Default: 440.
    compression : float, optional
        Compression factor as explained in [1]. Default: 0.5.
    plot_channel : int, optional
        When different than -1, a chroma plot for the corresponding channel is
        generated and returned. Default: -1.

    Returns
    -------
    t : NDArray[np.float64]
        Time vector corresponding to each time frame.
    chroma_stft : NDArray[np.float64]
        Chroma Features with shape (note, time frame, channel). First index
        is C, second C#, etc. (Until B).
    pitch_stft : NDArray[np.float64]
        Pitch log-STFT with shape (pitch, time frame, channel). First index
        is note 0 (MIDI), i.e., C0.
    When `plot_channel != -1`:
        Figure and Axes.

    References
    ----------
    - [1]: Short-Time Fourier Transform and Chroma Features. Müller.

    """
    assert tuning_a_hz > 0, "Tuning A4 must be greater than zero"
    assert compression > 0, "Compression factor must be greater than zero"

    t, f, stft = signal.get_spectrogram()

    # Energy
    stft = np.abs(stft) ** 2

    # Get frequencies
    pitch_frequencies = _pitch2frequency(tuning_a_hz)

    pitch_transformation = np.zeros((len(pitch_frequencies), len(f)))
    # This is the pitch representation
    for ind, fn in enumerate(pitch_frequencies):
        inds = (f >= fn * 2 ** (-1 / 24)) & (f < fn * 2 ** (1 / 24))
        pitch_transformation[ind, inds] = 1

    # Chroma sums over all octaves
    n_notes = 12
    chroma_transformation = np.zeros((n_notes, len(pitch_frequencies)))
    for i in range(n_notes):
        chroma_transformation[i, i::n_notes] = 1

    # Get Pitch STFT Frequency Scaling
    pitch_stft = np.tensordot(pitch_transformation, stft, (1, 0))
    # Sum over all octaves for chroma
    chroma_stft = np.tensordot(chroma_transformation, pitch_stft, (1, 0))

    pitch_stft = np.log(1 + compression * pitch_stft)
    chroma_stft = np.log(1 + compression * chroma_stft)

    if plot_channel != -1:
        fig, ax = _get_pyplot().subplots(1, 1)
        image = ax.imshow(chroma_stft[..., plot_channel], aspect="auto", origin="lower")
        ax.set_yticks(
            np.arange(12),
            ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"],
        )
        time_step = int(1 / t[1])
        ax.set_xticks(
            np.arange(0, chroma_stft.shape[1], time_step),
            np.round(t[::time_step]),
        )
        ax.set_xlabel("Time / s")
        ax.set_ylabel("Note")
        fig.colorbar(image)
        return t, chroma_stft, pitch_stft, fig, ax
    return t, chroma_stft, pitch_stft


def dft(
    signal: Signal, frequency_vector_hz: NDArray[np.float64]
) -> NDArray[np.complex128]:
    """DFT for any set of frequencies. This is a direct computation of the DFT,
    so it is significantly slower than an FFT, but it can be used to obtain any
    desired frequency resolution.

    Parameters
    ----------
    signal : Signal
        Signal for which to compute the spectrum.
    frequency_vector_hz : NDArray[np.float64]
        Frequency vector to query.

    Returns
    -------
    spectrum : NDArray[np.complex128]
        Spectrum with the defined frequency resolution. It has shape
        (frequency bin, channel).

    Notes
    -----
    - This function uses a parallelized computation of the DFT bins with numba,
      its performance might differ significantly from one computer to the
      other.
    - Frequency resolution different than linear can be obtained from the FFT
      via warping, FFTLog (fast hankel transform) or the Chirp-Z transform.
      None of these transforms allow for a completely arbitrary spacing of the
      frequency bins.

    """
    time_data = signal.time_data.astype(np.complex128, order="C")
    f_normalized = (
        frequency_vector_hz * (time_data.shape[0] / signal.sampling_rate_hz)
    ).astype(np.complex128, order="C")
    dft_factor = (
        -2j * np.pi * np.linspace(0.0, 1.0, time_data.shape[0], endpoint=False)
    ).astype(np.complex128, order="C")
    spectrum = np.zeros(
        (len(frequency_vector_hz), time_data.shape[1]),
        dtype=np.complex128,
        order="C",
    ).astype(np.complex128, order="C")
    return _dft_backend(time_data, f_normalized, dft_factor, spectrum)


def spectrum_via_filterbank(
    signal: Signal,
    frequency_vector_hz: NDArray[np.float64],
    bandwidth_octaves: float | None = None,
    bandwidth_hz: float | None = None,
    order: int = 8,
    zero_phase: bool = False,
) -> Spectrum:
    """Obtain a magnitude spectrum of the signal via a butterworth filter bank and
    posterior computation of the RMS value for each resulting band. This is useful when
    the needed frequency resolution from the spectrum is difficult to obtain via an FFT
    or periodogram.

    Parameters
    ----------
    signal : Signal
        Signal from which to extract the spectrum.
    frequency_vector_hz : NDArray[np.float64]
        Frequencies to use for the spectrum.
    bandwidth_octaves : float, optional
        The width of each band in octaves. .
    bandwidth_hz : float
        The width of each band in Hz.
    order : int, optional
        Order for the bandpass filters. Default: 8.
    zero_phase : bool, optional
        When `True`, zero-phase filtering is applied. Default: `False`.

    Returns
    -------
    Spectrum
        Magnitude spectrum

    """
    assert bandwidth_octaves is not None or bandwidth_hz is not None, (
        "At least one bandwidth parameter must be provided"
    )
    bands = []
    if bandwidth_hz is not None:
        assert bandwidth_hz > 0, "Bandwidth must be positive"
        assert bandwidth_octaves is None, "Both bandwidths cannot be given"
        half_bandwidth = bandwidth_hz / 2.0
        for freq in frequency_vector_hz:
            bands.append([freq - half_bandwidth, freq + half_bandwidth])
    if bandwidth_octaves is not None:
        assert bandwidth_octaves > 0, "Bandwidth must be positive"
        assert bandwidth_hz is None, "Both bandwidths cannot be given"
        half_bandwidth = bandwidth_octaves / 2.0
        for freq in frequency_vector_hz:
            factor = 2**half_bandwidth
            bands.append([freq / factor, freq * factor])
    fb = FilterBank(
        [
            Filter.iir_filter(
                order,
                band,
                FilterPassType.Bandpass,
                signal.sampling_rate_hz,
            )
            for band in bands
        ]
    )
    mir = fb.filter_signal(signal, FilterBankMode.Parallel, zero_phase=zero_phase)
    return Spectrum(frequency_vector_hz, rms(mir, False))
