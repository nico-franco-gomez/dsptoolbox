"""Fractional-octave filterbank design functions."""

import warnings

import numpy as np
from numpy.typing import NDArray
from scipy.signal import windows

from ..classes import Filter, FilterBank
from ..standard.enums import FilterPassType, IirDesignMethod
from ..tools import fractional_octave_frequencies


def reconstructing_fractional_octave_bands(
    frequency_range_hz: tuple[float, float] = (63.0, 16000.0),
    octave_fraction: int = 1,
    overlap: float = 1,
    slope: int = 0,
    n_samples: int = 2**11,
    sampling_rate_hz: int | None = None,
) -> FilterBank:
    """Create a perfect reconstruction filter bank with linear-phase
    characteristics. According to (Antoni J., 2010). This implementation is
    taken from the pyfar package. See references for more information about it.

    Parameters
    ----------
    frequency_range_hz : tuple, optional
        Frequency range in Hz. Default:[ 63, 16e3].
    octave_fraction : int, optional
        Octave fraction used to define bandwidth. Default: 1.
    overlap : float, optional
        Band overlap of the filter slopes between 0 and 1. Smaller values yield
        wider pass-bands and steeper filter slopes. Default: 1.
    slope : int, optional
        Number > 0 that defines the width and steepness of the filter slopes.
        Larger values yield wider pass-bands and steeper filter slopes.
        Default: 0.
    n_samples : int, optional
        Length of the filter in samples. Longer filters are more precise.
        Default: 2**11 = 2048.
    sampling_rate_hz : int
        Sampling frequency in Hz. Default: `None`.

    Returns
    -------
    filt_bank : `FilterBank`
        Filter Bank object with FIR filters.

    References
    ----------
    - Antoni J. Orthogonal-like fractional-octave-band filters. J Acoust Soc
      Am. 2010 Feb;127(2):884-95. doi: 10.1121/1.3273888. PMID: 20136211.
      https://pubmed.ncbi.nlm.nih.gov/20136211/
    - https://github.com/pyfar/pyfar

    """
    assert sampling_rate_hz is not None, "Sampling rate should not be None"

    if overlap < 0 or overlap > 1:
        raise ValueError("overlap must be between 0 and 1")

    if not isinstance(slope, int) or slope < 0:
        raise ValueError("slope must be a positive integer.")

    # fractional octave frequencies
    _, f_m, f_cut_off = fractional_octave_frequencies(
        octave_fraction, frequency_range_hz, return_cutoff=True
    )

    # number of frequency bins
    n_bins = int(n_samples // 2 + 1)

    # discard fractional octaves, if the center frequency exceeds
    # half the sampling rate
    f_id = f_m < sampling_rate_hz / 2
    if not np.all(f_id):
        warnings.warn("Skipping bands above the Nyquist frequency", stacklevel=2)

    # DFT lines of the lower cut-off and center frequency as in
    # Antoni, Eq. (14)
    k_1 = np.round(n_samples * f_cut_off[0][f_id] / sampling_rate_hz).astype(int)
    k_m = np.round(n_samples * f_m[f_id] / sampling_rate_hz).astype(int)
    k_2 = np.round(n_samples * f_cut_off[1][f_id] / sampling_rate_hz).astype(int)

    # overlap in samples (symmetrical around the cut-off frequencies)
    P = np.round(overlap / 2 * (k_2 - k_m)).astype(int)
    # initialize array for magnitude values
    g = np.ones((len(k_m), n_bins))

    # calculate the magnitude responses
    # (start at 1 to make the first fractional octave band as the low-pass)
    for b_idx in range(1, len(k_m)):
        if P[b_idx] > 0:
            # calculate phi_l for Antoni, Eq. (19)
            p = np.arange(-P[b_idx], P[b_idx] + 1)
            # initialize phi_l in the range [-1, 1]
            # (Antoni suggest to initialize this in the range of [0, 1] but
            # that yields wrong results and might be an error in the original
            # paper)
            phi = p / P[b_idx]
            # recursion if slope>0 as in Antoni, Eq. (20)
            for _ in range(slope):
                phi = np.sin(np.pi / 2 * phi)
            # shift range to [0, 1]
            phi = 0.5 * (phi + 1)

            # apply fade out to current channel
            g[b_idx - 1, k_1[b_idx] - P[b_idx] : k_1[b_idx] + P[b_idx] + 1] = np.cos(
                np.pi / 2 * phi
            )
            # apply fade in to next channel
            g[b_idx, k_1[b_idx] - P[b_idx] : k_1[b_idx] + P[b_idx] + 1] = np.sin(
                np.pi / 2 * phi
            )

        # set current and next channel to zero outside their range
        g[b_idx - 1, k_1[b_idx] + P[b_idx] :] = 0.0
        g[b_idx, : k_1[b_idx] - P[b_idx]] = 0.0

    # Force -6 dB at the cut-off frequencies. This is not part of Antony (2010)
    g = g**2

    # generate linear phase
    frequencies = np.fft.rfftfreq(n_samples, 1 / sampling_rate_hz)
    group_delay = n_samples / 2 / sampling_rate_hz
    g = g.astype(complex) * np.exp(-1j * 2 * np.pi * frequencies * group_delay)

    # get impulse responses
    time = np.fft.irfft(g)

    # window
    time *= windows.hann(time.shape[-1])

    filters = []
    for i in range(time.shape[0]):
        filters.append(Filter.from_ba(time[i, :], [1.0], sampling_rate_hz))
    filt_bank = FilterBank(filters=filters)

    return filt_bank


def fractional_octave_bands(
    frequency_range_hz: tuple[float, float] = (31.5, 16e3),
    octave_fraction: int = 1,
    filter_order: int = 6,
    sampling_rate_hz: int | None = None,
) -> tuple[
    FilterBank, NDArray[np.float64], tuple[NDArray[np.float64], NDArray[np.float64]]
]:
    """Create and return a filter bank containing a set of fractional
    octave filters that are compliant with the specifications presented in [1].
    These are butterworth filters with at least order 3. For offline
    applications where phase or time information is also needed, filtering
    with `zero_phase=True` is recommended (the filter order will be doubled).

    For even filter orders, this filter bank is energy preserving.

    Parameters
    ----------
    frequency_range_hz : array-like, optional
        Frequency range in Hz for which to compute the filter bank.
        Default: [31.5, 16000].
    octave_fraction : int, optional
        Octave fraction to use. Default: 1.
    filter_order : int, optional
        Filter order to be used. Less than 4 is not recommended. Default: 4.
    sampling_rate_hz : int
        Sampling rate in Hz.

    Returns
    -------
    octave_filter_bank : `FilterBank`
        Filter bank containing fractional octave band filters.
    center_freqs_hz : NDArray[np.float64]
        Center frequencies of each band in Hz.
    (lower_hz, upper_hz) : tuple[NDArray[np.float64], NDArray[np.float64]]
        Lower and upper bounds of each band in Hz.

    References
    ----------
    - [1]: ANSI S1.11:2004.

    """
    assert sampling_rate_hz is not None, (
        "A sampling rate must be passed for the filter bank"
    )
    frequency_range = np.sort(np.atleast_1d(np.squeeze(frequency_range_hz)))
    assert len(frequency_range) == 2, "Frequency range must contain exactly two entries"
    assert frequency_range[-1] < sampling_rate_hz // 2, (
        "The highest frequency in the range is higher than the nyquist " + "frequency"
    )

    # fractional octave frequencies
    _, center_freqs_hz, (lower_hz, upper_hz) = fractional_octave_frequencies(
        octave_fraction, frequency_range, return_cutoff=True
    )

    octave_filter_bank = FilterBank()

    for ind in range(len(lower_hz)):
        top = FilterPassType.Bandpass
        freqs = [lower_hz[ind], upper_hz[ind]]
        if upper_hz[ind] > sampling_rate_hz // 2:
            top = FilterPassType.Highpass
            freqs = lower_hz[ind]

        f = Filter.iir_filter(
            order=filter_order,
            frequency_hz=freqs,
            type_of_pass=top,
            filter_design_method=IirDesignMethod.Butterworth,
            sampling_rate_hz=sampling_rate_hz,
        )
        octave_filter_bank = octave_filter_bank.add_filter(f)

    return octave_filter_bank, center_freqs_hz, (lower_hz, upper_hz)
