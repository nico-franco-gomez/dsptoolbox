"""
Frequency warping and the Laguerre transform
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray
from scipy.signal import lfilter

from ..classes.filter import Filter
from ..classes.signal import Signal
from ..room_acoustics.room_impulse_response import _find_ir_start
from ..standard.enums import FilterCoefficientsType, WarpingFactorType
from ._backend import _laguerre_rust, _warp_time_series_rust


def _warp_time_series_python(
    td: NDArray[np.float64], warping_factor: float
) -> NDArray[np.float64]:
    """Warp or unwarp a time series using the Python implementation."""
    warped_td = np.zeros_like(td)

    dirac = np.zeros(td.shape[0])
    dirac[0] = 1

    b = np.array([-warping_factor, 1])
    a = np.array([1, -warping_factor])

    warped_td = dirac[..., None] * td[0, :]

    for n in np.arange(1, td.shape[0]):
        dirac = lfilter(b, a, dirac)
        warped_td += dirac[..., None] * td[n, :]
    return warped_td


def _warp_time_series(
    td: NDArray[np.float64], warping_factor: float
) -> NDArray[np.float64]:
    """Warp or unwarp a time series, preferring the Rust implementation."""
    if _warp_time_series_rust is not None:
        return _warp_time_series_rust(td, warping_factor)
    return _warp_time_series_python(td, warping_factor)


def _laguerre_python(
    td: NDArray[np.float64], warping_factor: float
) -> NDArray[np.float64]:
    """Compute the discrete Laguerre transform with SciPy filtering."""
    xx = td[::-1, ...]
    output = np.zeros_like(xx)

    b = np.array([warping_factor, 1.0])
    a = np.array([1.0, warping_factor])
    normalization = (1.0 - warping_factor**2.0) ** 0.5

    xx = lfilter(normalization, a, xx, axis=0)
    output[0, :] = xx[-1, :]

    for stage in range(1, xx.shape[0]):
        xx = lfilter(b, a, xx, axis=0)
        output[stage, :] = xx[-1, :]
    return output


def _laguerre(td: NDArray[np.float64], warping_factor: float) -> NDArray[np.float64]:
    """Compute the discrete Laguerre transform, preferring Rust."""
    if _laguerre_rust is not None:
        return _laguerre_rust(td, warping_factor)
    return _laguerre_python(td, warping_factor)


def laguerre(signal: Signal, warping_factor: WarpingFactorType) -> Signal:
    """This function implements the discrete Laguerre Transform in the time
    domain according to [1]. It is mainly used for frequency warping. See notes
    for details.

    This is a resource-intensive operation that should be applied to signals
    that are not very long.

    Parameters
    ----------
    signal : Signal
        Signal to be transformed.
    warping_factor : WarpingFactor
        Warping factor to apply. Use `WarpingFactor.Custom.with_factor()` to
        pass an explicit value in ]-1; 1[.

    Returns
    -------
    Signal
        Transformed signal.

    Notes
    -----
    - This transform can be reversed by applying it once with a factor and
      then with its negative, i.e. with the inverse member of the scale
      approximations.
    - It is an alternative, more general formulation to Warping and a special
      case of using Kautz filters for a fixed pole. `warping_factor` here leads
      to the same frequency mapping as warping.
    - This can be used for frequency-dependent windowing of an impulse
      response. Since this is not shift-invariant, the start of the IR should
      be placed at `t=0`.
    - In general, `warping_factor < 0.` shifts the frequency axis towards
      nyquist, i.e., increases the resolution of the lower frequencies while
      lowering that of higher frequencies. See [2] for the
      resolution/frequency-mapping of warping.

    References
    ----------
    - [1]: Zölzer, Battista. Digital Audio Effects DAFX. Chapter 11, second
      edition.
    - [2]: Bank, B. (2022). Warped, Kautz, and Fixed-Pole Parallel Filters: A
      Review. Journal of the Audio Engineering Society.

    """
    factor = warping_factor.get_factor(signal.sampling_rate_hz)
    return signal.copy_with_new_time_data(_laguerre(signal.time_data, factor))


def warp(
    ir: Signal,
    warping_factor: WarpingFactorType,
    shift_ir: bool,
    total_length: int | None = None,
) -> Signal:
    r"""Compute a warped signal as explained by [1]. This operation
    corresponds to computing a warped FIR-Filter (WFIR).

    To pre-warp a signal, pass a negative warping factor. To de-warp it, use
    the same positive one. See notes for details.

    Parameters
    ----------
    ir : `Signal`
        Impulse response to (de)warp.
    warping_factor : WarpingFactor
        Warping factor to apply. Bark and ERB warp the frequency axis to an
        approximation of the psychoacoustically motivated scales according to
        [4], and their inverse members perform the dewarping (backwards)
        stage. Use `WarpingFactor.Custom.with_factor()` to pass an explicit
        value in ]-1; 1[. `WarpingFactor.get_factor()` returns the factor that
        a scale approximation resolves to for a given sampling rate.
    shift_ir : bool
        Since the warping of an IR is not shift-invariant (see [2]), it is
        recommended to place the start of the IR at the first index. When
        `True`, the first sample to surpass -20 dBFS (relative to peak) is
        shifted to the beginning and the previous samples are sent to the
        end of the signal. `False` avoids any manipulation.
    total_length : int, optional
        Total length to use for the warped signal. If `None`, the original
        length is maintained. Default: `None`.

    Returns
    -------
    warped_ir : `Signal`
        The same IR with warped or dewarped time vector.

    Notes
    -----
    - Depending on the signal length, this might be a slow computation.
    - Frequency-dependent windowing can be easily done in the warped domain.
      This is not the approach used in `window_frequency_dependent()`, but
      it can be achieved with this function. See [2] for more details.
    - In general, a negative warping factor shifts the frequency axis towards
      nyquist, i.e., increases the resolution of the lower frequencies while
      lowering that of higher frequencies. See [1] and [3] for the frequency
      mapping of warping.
    - The warping has a single frequency point whose group delay matches that
      of the unwarped version. The formula for this is [1]:

        .. math::
            \frac{f_s}{2\pi}\arccos(\lambda)

      where lambda is the warping factor and f_s the sampling rate.
    - Warping poles and zeros in the rational transfer function can be done
      by replacing the :math:`z^{-1}` with
      :math:`(z^{-1} - \lambda)/(1 - \lambda z^{-1})`. This leads, for instance, to
      transforming a pole :math:`p_0` to a new pole :math:`p` with:

        .. math::
            p = \frac{\lambda + p_0}{1 + p_0 \lambda}

      while appending the factor

        .. math::
            \left(1 - \lambda z^{-1}\right)^{M_p - N_z}

      to the transfer function, where Mp is the total number of poles and Nz
      the total number of zeros.
    - The frequency scale approximation to the Bark scale presented in [4]
      is more accurate than for the ERB scale.

    References
    ----------
    - [1]: Härmä, Aki & Karjalainen, Matti & Avioja, Lauri & Välimäki, Vesa &
      Laine, Unto & Huopaniemi, Jyri. (2000). Frequency-Warped Signal
      Processing for Audio Applications. Journal of the Audio Engineering
      Society. 48. 1011-1031.
    - [2]: M. Karjalainen and T. Paatero, "Frequency-dependent signal
      windowing," Proceedings of the 2001 IEEE Workshop on the Applications of
      Signal Processing to Audio and Acoustics (Cat. No.01TH8575), New Platz,
      NY, USA, 2001, pp. 35-38, doi: 10.1109/ASPAA.2001.969536.
    - [3]: Bank, B. (2022). Warped, Kautz, and Fixed-Pole Parallel Filters: A
      Review. Journal of the Audio Engineering Society.
    - [4]: III, J.O. & Abel, Jonathan. (1999). Bark and ERB Bilinear
      Transforms. Speech and Audio Processing, IEEE Transactions on. 7.
      697 - 708. 10.1109/89.799695.

    """
    factor = warping_factor.get_factor(ir.sampling_rate_hz)

    td = ir.time_data.copy()
    if shift_ir:
        for ch in range(ir.number_of_channels):
            start = _find_ir_start(td[:, ch], -20)
            td[:, ch] = np.roll(td[:, ch], -start)

    return ir.copy_with_new_time_data(
        _warp_time_series(
            td if total_length is None else td[:total_length, ...],
            factor,
        )
    )


def warp_filter(filter: Filter, warping_factor: WarpingFactorType) -> Filter:
    r"""Apply warping to a filter by transforming its poles and zeros. See
    references for details on warping.

    Parameters
    ----------
    filter : Filter
        Filter to be warped.
    warping_factor : WarpingFactor
        Warping factor to apply. See `warp()` for details.

    Returns
    -------
    Filter
        Warped filter.

    Notes
    -----
    - The overall filter gain of the filter is not modified by this function.
    - Warping poles and zeros in the rational transfer function can be done
      by replacing the :math:`z^{-1}` with
      :math:`(z^{-1} - \lambda)/(1 - \lambda z^{-1})`. This leads, for instance, to
      transforming a pole :math:`p_0` to a new pole :math:`p` with:

        .. math::
            p = \frac{\lambda + p_0}{1 + p_0 \lambda}

      while appending the factor

        .. math::
            \left(1 - \lambda z^{-1}\right)^{M_p - N_z}

      to the transfer function, where Mp is the total number of poles and Nz
      the total number of zeros. This is why the roots that pad the shorter of
      the two lists sit at :math:`\lambda`.
    - Warping filters with orders above 100 is not recommended due to numerical
      errors when finding their polynomial roots. This does not apply if the
      filter has the zeros and poles from which its coefficients were computed.

    References
    ----------
    - [1]: Härmä, Aki & Karjalainen, Matti & Avioja, Lauri & Välimäki, Vesa &
      Laine, Unto & Huopaniemi, Jyri. (2000). Frequency-Warped Signal
      Processing for Audio Applications. Journal of the Audio Engineering
      Society. 48. 1011-1031.
    - [2]: M. Karjalainen and T. Paatero, "Frequency-dependent signal
      windowing," Proceedings of the 2001 IEEE Workshop on the Applications of
      Signal Processing to Audio and Acoustics (Cat. No.01TH8575), New Platz,
      NY, USA, 2001, pp. 35-38, doi: 10.1109/ASPAA.2001.969536.
    - [3]: Bank, B. (2022). Warped, Kautz, and Fixed-Pole Parallel Filters: A
      Review. Journal of the Audio Engineering Society.
    - [4]: III, J.O. & Abel, Jonathan. (1999). Bark and ERB Bilinear
      Transforms. Speech and Audio Processing, IEEE Transactions on. 7.
      697 - 708. 10.1109/89.799695.

    """
    factor = warping_factor.get_factor(filter.sampling_rate_hz)
    z, p, k = filter.get_coefficients(FilterCoefficientsType.Zpk)
    k *= float(np.real(np.prod(1 + factor * z) / np.prod(1 + factor * p)))
    p = (factor + p) / (1 + factor * p)
    z = (factor + z) / (1 + factor * z)
    if len(p) > len(z):
        z = np.hstack([z, [factor] * (len(p) - len(z))])
    elif len(z) > len(p):
        p = np.hstack([p, [factor] * (len(z) - len(p))])
    return Filter.from_zpk(z, p, k, filter.sampling_rate_hz)
