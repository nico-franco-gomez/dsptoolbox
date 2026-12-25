"""Single-filter design functions used by filterbank workflows."""

import numpy as np
from scipy.signal import bilinear_zpk, freqz_zpk, tf2sos
from scipy.special import comb

from ..classes import Filter
from ..standard._standard_backend import _kaiser_window_fractional


def weighting_filter(
    a_weighting: bool = True, sampling_rate_hz: int | None = None
) -> Filter:
    """Returns a digital IIR weighting filter according to [1]. The
    approximation is based on the coefficients given in [2].

    Parameters
    ----------
    a_weighting : bool, optional
        When True, an A-Weighting filter is returned, otherwise it is
        C-Weighting. Default: True.
    sampling_rate_hz : int
        Sampling rate for the digital filter.

    Returns
    -------
    weighting_filter : `Filter`
        Weighting filter.

    References
    ----------
    - [1]: IEC 61672:2003.
    - [2]: https://en.wikipedia.org/wiki/A-weighting

    """
    if a_weighting:
        z = [0, 0, 0, 0]
        k = 7.39705e9
        p = [-129.4, -129.4, -676.7, -4636, -76655, -76655]
    else:
        z = [0, 0]
        k = 5.91797e9
        p = [-129.4, -129.4, -76655, -76655]
    assert sampling_rate_hz is not None
    z_digital, p_digital, k_digital = bilinear_zpk(z, p, k, sampling_rate_hz)
    return Filter.from_zpk(z_digital, p_digital, k_digital, sampling_rate_hz)


def complementary_fir_filter(fir: Filter) -> Filter:
    """Returns a complementary filter for an FIR filter with linear phase.
    It returns for instance a lowpass from a highpass prototype. Combined,
    they deliver perfect magnitude reconstruction (with some quantization
    error) and a constant group delay. This method might only return meaningful
    results if the filter prototype has linear phase. It is the most precise
    for odd lengths, but it can be used for even lengths as well.

    Parameters
    ----------
    fir : `Filter`
        Filter prototype with linear phase.

    Returns
    -------
    fir_complementary : `Filter`
        Complementary filter.

    Notes
    -----
    - For even length FIR filters, a windowed sinc function has to be computed.
      It uses by default the length of the filter together with a kaiser
      window with side lobe suppression of 60 dB. Depending on the filter
      length, this might give a small error for in the summed magnitude
      response of both filters.

    """
    assert not fir.is_iir, "Filter prototype must be an FIR filter"
    b = fir.ba[0].copy()
    odd_length = len(b) % 2 == 1

    if odd_length:
        impulse_index = np.argmax(np.abs(b))
        b *= -1
        b[impulse_index] += 1
    else:
        h = np.sinc(np.arange(-len(b) // 2 + 1, len(b) // 2 + 1) - 0.5)
        b = h * _kaiser_window_fractional(len(h), 60, 0.5) - b

    fir_complementary = Filter.from_ba(b, [1.0], fir.sampling_rate_hz)
    return fir_complementary


def pinking_filter(frequency_0_db: float, sampling_rate_hz: int) -> Filter:
    """Return a filter with approximately -3 dB/octave roll-off. Usually used
    to turn white noise into pink noise. This is designed as an IIR filter
    with 4 zeros and 5 poles and implemented with second-order sections. See
    notes for details.

    Parameters
    ----------
    frequency_0_db : float
        Frequency [Hz] that should have 0 dB amplification by the filter.
    sampling_rate_hz : int
        Sampling rate in Hz.

    Returns
    -------
    `Filter`
        IIR filter.

    Notes
    -----
    - In order to make white noise pink without changing its overall RMS value, the
      `frequency_0_db` parameter can be set to around 2.7 kHz for a sampling rate of 48
      kHz. This corresponds to approximately 0.1125 normalized frequency.
    - This filter approximates a -3 dB/octave roll-off, though its frequency
      response might be slightly distorted for very low or high frequencies.
    - The zeros and poles were taken from
      https://dsp.stackexchange.com/questions/27520/filter-to-add-3db-per-octave

    """
    assert frequency_0_db < sampling_rate_hz / 2, (
        "Frequency should not be above nyquist"
    )
    z = np.array([0.698258, 0.937174, 0.985792, 0.996652])
    p = np.array([0.378332, 0.862595, 0.970548, 0.993022, 0.998655])
    k = 1

    # Obtain desired gain from response at frequency point
    h = freqz_zpk(z, p, k, [frequency_0_db], fs=sampling_rate_hz)[1]
    k /= np.abs(h)
    return Filter.from_zpk(z, p, k, sampling_rate_hz=sampling_rate_hz)


def gaussian_kernel(
    kernel_length_seconds: float,
    kernel_boundary_value: float = 1e-2,
    approximation_order: int = 12,
    sampling_rate_hz: int | None = None,
) -> Filter:
    """Approximate a gaussian FIR window with a first-order IIR approximation
    kernel according to [1]. The resulting filter must be applied using
    zero-phase filtering.

    Parameters
    ----------
    kernel_length_seconds : float
        Kernel length in seconds used to define the width of the gaussian
        bell in relation to time. It corresponds to the time between `t=0` and
        `t=t0` where `y(t0)=kernel_boundary_value`.
    kernel_boundary_value : float, optional
        Value that the gaussian window should reach after
        `kernel_length_seconds`. Default: 1e-2.
    approximation_order : int, optional
        Order of the approximation. This corresponds to the number of times
        that the filter will be applied (when using zero-phase filtering). The
        higher this number, the better the approximation. This should be
        an even number. Values around 10 will be sufficient in most cases.
        Default: 12.
    sampling_rate_hz : int
        Sampling rate in Hz for the filter.

    Returns
    -------
    Filter
        IIR filter with the approximation kernel. It should always be applied
        using zero-phase filtering!

    References
    ----------
    - [1]: Alvarez, Mazorra, "Signal and Image Restoration using Shock Filters
      and Anisotropic Diffusion," SIAM J. on Numerical Analysis, vol. 31, no.
      2, pp. 590-605, 1994. http://www.jstor.org/stable/2158018

    """
    assert approximation_order % 2 == 0, "Approximation order must be even"
    assert sampling_rate_hz is not None, "Sampling rate should not be None"

    K = approximation_order // 2

    # Obtain sigma from kernel width definition in regards to time
    kernel_length_samples = kernel_length_seconds * sampling_rate_hz
    sigma = kernel_length_samples / (2.0 * np.log(1 / kernel_boundary_value)) ** 0.5

    # Before eq. (6)
    lambdaa = sigma**2.0 / (2.0 * K)

    # Below eq. (9)
    mu = (1.0 + 2.0 * lambdaa - (1.0 + 4.0 * lambdaa) ** 0.5) / (2.0 * lambdaa)

    # Eq. (7)
    b = np.array([1.0]) * (mu / lambdaa) ** 0.5
    a = np.array([1.0, -mu])

    sos = tf2sos(b, a)
    sos = np.repeat(sos, K, axis=0)

    return Filter.from_sos(sos, sampling_rate_hz)


def fractional_delay(
    fractional_delay_samples: float, order: int, sampling_rate_hz: int
) -> Filter:
    """Returns a Thiran allpass filter that has an almost constant group delay. The
    coefficients are computed according to the closed-form formula presented in
    [1]. The total delay of the filter in samples is always
    `order + fractional_delay_samples`.

    Parameters
    ----------
    fractional_delay_samples : float
        Non-integer delay of the filter. The value must be in range ]0, 1[.
    order : int
        Order of the IIR filter.
    sampling_rate_hz : int
        Sampling rate of the filter.

    Returns
    -------
    Filter

    References
    ----------
    - [1]: T. I. Laakso, V. Valimaki, M. Karjalainen and U. K. Laine, "Splitting the
      unit delay [FIR/all pass filters design]," in IEEE Signal Processing Magazine,
      vol. 13, no. 1, pp. 30-60, Jan. 1996, doi: 10.1109/79.482137.

    """
    assert order > 0, "Order must be positive"
    assert fractional_delay_samples > 0.0 and fractional_delay_samples < 1.0, (
        "Delay is outside valid range"
    )
    N = order
    D = N + fractional_delay_samples
    a = np.ones(N + 1)
    for ind in range(len(a)):
        a[ind] = comb(N, ind) * (-1.0 if ind % 2 == 1 else 1.0)
        for ind2 in range(len(a)):
            a[ind] *= (D - N + ind2) / (D - N + ind + ind2)
    return Filter.from_ba(a[::-1], a, sampling_rate_hz)
