"""
Distance measures between signals.
Beware that these distances have not been yet validated with other tools.
"""

import numpy as np
from numpy.typing import NDArray
from scipy.signal import windows

from .. import Signal
from ..filterbanks import auditory_filters_gammatone
from ..helpers.other import find_nearest_points_index_in_vector
from ..standard.enums import FilterBankMode, SpectrumMethod
from ..standard.parameters import SpectrumParameters
from ._distances import (
    _fw_snr_seg_per_channel,
    _itakura_saito_measure,
    _log_spectral_distance,
    _sisdr,
    _snr,
)


def _band_power_spectra(
    insig1: Signal,
    insig2: Signal,
    method: SpectrumMethod,
    f_range_hz: tuple[float, float] | None,
    spectrum_parameters: SpectrumParameters | None,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Power spectra of both signals in the requested band, both band edges
    included. Returns frequencies, psd1, psd2 (frequency, channel)."""
    assert insig1.sampling_rate_hz == insig2.sampling_rate_hz, (
        "Sampling rates do not match"
    )
    assert insig1.number_of_channels == insig2.number_of_channels, (
        "Signals have different channel numbers"
    )
    if spectrum_parameters is None:
        spectrum_parameters = SpectrumParameters()
    spectrum_parameters = spectrum_parameters.replace(method=method)

    fs_hz = insig1.sampling_rate_hz
    if f_range_hz is None:
        f_range = np.array([0.0, fs_hz / 2])
    else:
        assert len(f_range_hz) == 2, (
            "f_range_hz must only have a lower and an upper limit"
        )
        f_range = np.sort(f_range_hz)
        assert f_range[1] <= fs_hz / 2, (
            "Upper bound for frequency must not exceed the nyquist frequency"
        )
        assert not any(f_range < 0), "Frequencies in range must be positive"
    insig1 = insig1.with_spectrum_parameters(spectrum_parameters)
    insig2 = insig2.with_spectrum_parameters(spectrum_parameters)
    f, spec1 = insig1.get_spectrum()
    f, spec2 = insig2.get_spectrum()

    psd1 = np.abs(spec1)
    psd2 = np.abs(spec2)
    if insig1.spectrum_scaling.is_amplitude_scaling():
        psd1 = psd1**2
        psd2 = psd2**2

    ids = find_nearest_points_index_in_vector(f_range, f)
    band = slice(ids[0], ids[1] + 1)
    return f[band], psd1[band], psd2[band]


def _normalized(
    x: NDArray[np.float64], y: NDArray[np.float64], energy_normalization: bool
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Copies of both power spectra, each divided by its energy in the band
    when requested."""
    x = np.array(x, dtype=np.float64)
    y = np.array(y, dtype=np.float64)
    if energy_normalization:
        x /= np.sum(x)
        y /= np.sum(y)
    return x, y


def log_spectral(
    insig1: Signal,
    insig2: Signal,
    method: SpectrumMethod = SpectrumMethod.WelchPeriodogram,
    f_range_hz: tuple[float, float] | None = (20, 20000),
    energy_normalization: bool = True,
    spectrum_parameters: SpectrumParameters | None = None,
) -> NDArray[np.float64]:
    """Computes the log spectral distance between two signals: the RMS
    level difference (in dB) of their power spectra over the frequency range,

        sqrt( 1/(f_max - f_min) * integral( (10*log10(P1/P2))**2 df ) ).

    Bins without energy are floored at the smallest positive float, so that
    they give large but finite distances. Raw FFT spectra of noise-like
    signals scatter strongly from bin to bin; Welch's method (the default)
    gives a more stable measure.

    Parameters
    ----------
    insig1 : Signal
        Signal 1.
    insig2 : Signal
        Signal 2.
    method : SpectrumMethod, optional
        Method to compute the spectrum. Default: WelchPeriodogram.
    f_range_hz : tuple[float, float], None, optional
        Range of frequencies in which to compute the distance. When `None`,
        it is computed in all frequencies. Default: [20, 20000].
    energy_normalization : bool, optional
        When `True`, the observed part of each spectrum is energy-normalized,
        so that a broadband level difference does not count. Default: `True`.
    spectrum_parameters : SpectrumParameters, optional
        Parameters used for the spectrum of both signals. `method` overrides
        the one it carries. Pass `None` for the defaults. Default: `None`.

    Returns
    -------
    distances : NDArray[np.float64]
        Log spectral distance in dB per channel for the given signals.

    References
    ----------
    - https://en.wikipedia.org/wiki/Log-spectral_distance

    """
    f, psd1, psd2 = _band_power_spectra(
        insig1, insig2, method, f_range_hz, spectrum_parameters
    )
    distances = np.zeros(insig1.number_of_channels)
    for n in range(insig1.number_of_channels):
        x, y = _normalized(psd1[:, n], psd2[:, n], energy_normalization)
        distances[n] = _log_spectral_distance(x, y, f)
    return distances


def itakura_saito(
    insig1: Signal,
    insig2: Signal,
    method: SpectrumMethod = SpectrumMethod.WelchPeriodogram,
    f_range_hz: tuple[float, float] | None = (20, 20000),
    energy_normalization: bool = True,
    spectrum_parameters: SpectrumParameters | None = None,
) -> NDArray[np.float64]:
    """Computes the Itakura-Saito divergence between the power spectra of two
    signals, averaged over the frequency range:

        1/(f_max - f_min) * integral( P1/P2 - ln(P1/P2) - 1 df ).

    It is 0 for identical spectra. Beware that this measure is not
    symmetric (x, y) != (y, x): peaks of `insig1` over `insig2` count much
    more than dips. It is suited for comparing a measurement (`insig1`) to a
    smooth model (`insig2`). Prefer `log_spectral` for general comparisons.

    Parameters
    ----------
    insig1 : Signal
        Signal 1.
    insig2 : Signal
        Signal 2.
    method : SpectrumMethod, optional
        Method to compute the spectrum. Default: WelchPeriodogram.
    f_range_hz : tuple[float, float], None, optional
        Range of frequencies in which to compute the distance. When `None`,
        it is computed in all frequencies. Default: [20, 20000].
    energy_normalization : bool, optional
        When `True`, the observed part of each spectrum is energy-normalized,
        so that a broadband level difference does not count. Default: `True`.
    spectrum_parameters : SpectrumParameters, optional
        Parameters used for the spectrum of both signals. `method` overrides
        the one it carries. Pass `None` for the defaults. Default: `None`.

    Returns
    -------
    distances : NDArray[np.float64]
        Itakura-saito measure for the given signals.

    References
    ----------
    - https://en.wikipedia.org/wiki/Itakura-Saito_distance

    """
    f, psd1, psd2 = _band_power_spectra(
        insig1, insig2, method, f_range_hz, spectrum_parameters
    )
    distances = np.zeros(insig1.number_of_channels)
    for n in range(insig1.number_of_channels):
        x, y = _normalized(psd1[:, n], psd2[:, n], energy_normalization)
        distances[n] = _itakura_saito_measure(x, y, f)
    return distances


def snr(signal: Signal, noise: Signal) -> NDArray[np.float64]:
    """Classical Signal-to-noise ratio. If noise only has one channel,
    it is assumed to be the noise for all channels of signal.

    Parameters
    ----------
    signal : `Signal`
        Signal.
    noise : `Signal`
        Noise.

    Returns
    -------
    snr_per_channel : NDArray[np.float64]
        SNR value per channel

    References
    ----------
    - https://en.wikipedia.org/wiki/Signal-to-noise_ratio

    """
    assert signal.sampling_rate_hz == noise.sampling_rate_hz, (
        "Sampling rates do not match"
    )
    if noise.number_of_channels != 1:
        assert signal.number_of_channels == noise.number_of_channels, (
            "Signals have different channel numbers"
        )
    return np.atleast_1d(_snr(signal.time_data, noise.time_data))


def si_sdr(target_signal: Signal, modified_signal: Signal) -> NDArray[np.float64]:
    """Computes scale-invariant signal to distortion ratio from a target
    and a modified signal. If target signal only has one channel, it is
    assumed to be the target for all the channels in the modified signal.
    See reference for details.

    Parameters
    ----------
    target_signal : `Signal`
        Original signal. If it only has one channel and the modified signal
        has multiple, it is assumed to be the target signal for all channels.
    modified_signal : `Signal`
        Signal after modification/enhancement.

    Returns
    -------
    sdr : NDArray[np.float64]
        SI-SDR per channel.

    References
    ----------
    - https://arxiv.org/abs/1811.02508

    """
    assert modified_signal.sampling_rate_hz == target_signal.sampling_rate_hz, (
        "Sampling rates do not match"
    )
    if target_signal.number_of_channels != 1:
        assert modified_signal.number_of_channels == target_signal.number_of_channels, (
            "Signals have different channel numbers"
        )
        multichannel = False
    else:
        multichannel = True
    assert modified_signal.time_data.shape[0] == target_signal.time_data.shape[0], (
        "Length of signals do not match"
    )

    sdr = np.empty(modified_signal.number_of_channels)
    for n in range(modified_signal.number_of_channels):
        if multichannel:
            n_1 = 0
        else:
            n_1 = n
        sdr[n] = _sisdr(
            target_signal.time_data[:, n_1], modified_signal.time_data[:, n]
        )
    return sdr


def fw_snr_seg(
    x: Signal,
    xhat: Signal,
    f_range_hz: tuple[float, float] | None = (20.0, 10e3),
    snr_range_db: tuple[float, float] = (-10.0, 35.0),
    gamma: float = 0.2,
) -> NDArray[np.float64]:
    """Frequency-weighted segmental SNR (fwSNRseg) computation between two
    signals.

    This distance measure divides the signal into auditory frequency
    bands (using the auditory gammatone filters) and splits the signal in time
    frames to further compute SNR. This distance was shown to correlate
    relatively well with results from listening tests and other objective
    measures. See references for more information.

    NOTE: the time window is fixed to be a 75 ms Hamming window with 50%
    overlap instead as gaussian window (as in the paper) since no length
    and beta parameter were specified in the publication.

    Parameters
    ----------
    x : `Signal`
        Original clean signal. If this signal only contains one channel and
        `xhat` more, it is assumed that this channel is the original of all the
        others.
    xhat : `Signal`
        Enhanced/modified signal.
    f_range_hz : tuple[float, float], None, optional
        Frequency range in which to analyze the signals. Default: [20, 10e3].
    snr_range_db : tuple[float, float], optional
        SNR range to be regarded. If any frame throws a value outside this
        range, it is set to the boundary. Default: [-10, 35].
    gamma : float, optional
        Gamma parameter to be used for the frame weighting. See paper for
        more information about it. Its recommended range is (according to
        reference) constrained to [0.1, 2]. Default: 0.2.

    Returns
    -------
    snr_per_channel : NDArray[np.float64]
        Frequency-weighted, time-segmented SNR per channel.

    References
    ----------
    - Y. Hu and P. C. Loizou, "Evaluation of Objective Quality Measures for
      Speech Enhancement," in IEEE Transactions on Audio, Speech, and Language
      Processing, vol. 16, no. 1, pp. 229-238, Jan. 2008,
      doi: 10.1109/TASL.2007.911054.
    - https://ieeexplore.ieee.org/document/4389058

    """
    # Sampling rates
    assert x.sampling_rate_hz == xhat.sampling_rate_hz, "Sampling rates do not match"
    fs_hz = x.sampling_rate_hz
    # Lengths
    assert x.time_data.shape[0] == xhat.time_data.shape[0], (
        "Signal lengths do not match"
    )
    # Number of channels
    multichannel = False
    if x.number_of_channels != xhat.number_of_channels:
        assert x.number_of_channels == 1, (
            "Invalid number of channels for this measurement"
        )
        multichannel = True
    # Frequency range
    assert f_range_hz is not None
    assert len(f_range_hz) == 2, "Frequency range must have lower and upper bounds"
    f_range = np.asarray(f_range_hz)
    f_range.sort()
    assert f_range[1] < fs_hz // 2, (
        f"Upper frequency range {f_range[1]} must be smaller than nyquist "
        + f"frequency {fs_hz // 2}"
    )
    assert f_range[0] > 0, "Frequency range must be positive"
    # SNR range
    assert len(snr_range_db) == 2, "SNR range must have lower and upper bounds"
    snr_range = np.sort(snr_range_db)
    # Time window
    length_samp = int(75e-3 * fs_hz)
    if length_samp % 2 == 1:
        length_samp += 1
    window = windows.hamming(length_samp, sym=False)
    step = len(window) // 2  # 50% overlap
    # Gamma
    assert gamma >= 0.1 and gamma <= 2, (
        f"{gamma} is not in the valid range for gamma [0.1, 5]"
    )
    # Generate filter bank
    aud_fb = auditory_filters_gammatone(
        frequency_range_hz=f_range, resolution=1, sampling_rate_hz=fs_hz
    )
    x_bands = aud_fb.filter_signal(x, mode=FilterBankMode.Parallel)
    xhat_bands = aud_fb.filter_signal(xhat, mode=FilterBankMode.Parallel)
    # SNR time-segmented with weighting function
    snr_per_channel = np.empty(xhat_bands.number_of_channels)
    for n in range(xhat_bands.number_of_channels):
        xhat_ = xhat_bands.get_all_bands(n).time_data
        if multichannel:
            n_original = 0
        else:
            n_original = n
        x_ = x_bands.get_all_bands(n_original).time_data
        snr_per_channel[n] = _fw_snr_seg_per_channel(
            x_,
            xhat_,
            snr_range,
            gamma,
            time_window=window,
            step_samples=step,
        )
    return snr_per_channel
