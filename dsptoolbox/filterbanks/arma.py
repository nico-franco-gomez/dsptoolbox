"""ARMA filter approximation implementation."""

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import lstsq
from scipy.signal import freqz, tf2zpk

from ..classes import Filter, ImpulseResponse
from ..helpers.ar_estimation import (
    ArmaMethod,
    _burg_ar_estimation,
    _prony,
    _steiglitz_mcbride,
    _yw_ar_estimation,
)
from ..helpers.modal_estimation import (
    _lscf_poles,
    _matrix_pencil_poles,
    _reflect_unstable,
    _zpk_for_poles,
)


def __ma_parameters(
    time_data: NDArray[np.float64],
    order: int,
    ar_coefficients: NDArray[np.float64],
    cutoff_singular_values_percent: float = 0.0,
) -> NDArray[np.float64]:
    """Estimate the MA parameters with through a least-squares approximation
    using known AR parameters. This is done in the frequency domain.

    Parameters
    ----------
    time_data : NDArray[np.float64]
        Time data (single-channel).
    order : int
        Order of the MA parameters approximation.
    ar_coefficients : NDArray[np.float64]
        Autoregressive coefficients.
    cutoff_singular_values_percent : float, optional
        Leave out singular values below a given percentage relative to the largest one.
        This speeds up the computation on the expense of deteriorating the results.
        Default: 0 (no cutoff).

    """
    assert time_data.ndim == 1
    assert (
        cutoff_singular_values_percent >= 0.0 and cutoff_singular_values_percent < 1.0
    )
    spec = np.fft.rfft(time_data)
    N = len(time_data)

    num_coefficients = order + 1
    A: NDArray[np.complex128] = np.zeros(
        (N // 2 + 1, num_coefficients), dtype=np.complex128
    )
    target_sp = np.hstack([np.real(spec), np.imag(spec)])

    length = N // 2 + 1
    include_nyquist = N % 2 == 0
    for n in range(num_coefficients):
        A[:, n] = freqz(
            np.array([0.0] * n + [1.0]),
            ar_coefficients,
            worN=length,
            include_nyquist=include_nyquist,
        )[1]

    return lstsq(
        np.vstack([np.real(A), np.imag(A)]),
        target_sp,
        cond=(
            None
            if cutoff_singular_values_percent == 0.0
            else cutoff_singular_values_percent
        ),
        overwrite_a=True,
        overwrite_b=True,
    )[0]


def arma(
    ir: ImpulseResponse,
    order_a: int,
    order_b: int = 0,
    method: ArmaMethod = ArmaMethod.YuleWalker,
    n_iterations_steiglitz_mcbride: int = 5,
    pencil_fraction: float = 0.33,
) -> Filter:
    """Create an IIR filter approximation to an impulse response with an
    autoregressive (AR), moving-average (MA) process model estimation. Not all methods
    deliver stable filters consistently. See notes for details.

    Parameters
    ----------
    ir : ImpulseResponse
        Impulse response to be approximated. This should be done for a
        single-channel IR.
    order_a : int
        Order of the denominator coefficients of the IIR filter. These are the
        reflection or autoregressive coefficients.
    order_b : int, optional
        Order of the numerator coefficients. These are the moving-average
        coefficients. Pass 0 to obtain a pure AR estimation.
    method : ArmaMethod, optional
        Method to use for obtaining the AR or ARMA parameters. Burg's method is
        explained in [1] and the implementation was taken from [2]. See [3] and [4] for
        for Steiglitz-McBride and Prony methods respectively. Default: `YuleWalker`.
    n_iterations_steiglitz_mcbride : int, optional
        Define the number of iterations to compute when using the `SteiglitzMcBride`
        method. If another method is selected, this parameter is ignored. Default: 5.
    pencil_fraction : float, optional
        Pencil parameter of the `MatrixPencil` method relative to the IR length
        (columns of the Hankel matrix). Values between 0.25 and 0.5 are most
        robust against noise. If another method is selected, this parameter is
        ignored. Default: 0.33.

    Returns
    -------
    Filter
        IIR filter with the provided orders for the numerator and denominator
        coefficients.

    Notes
    -----
    - For `YuleWalker` and `Burg`: This function finds the autoregressive (AR)
      parameters first by solving the Yule-Walker equations through the Levinson-Durbin
      recursion or using Burg's method. Afterwards, the moving-average (MA) parameters
      are obtained through a least-squares approximation.
    - `Prony` and `SteiglitzMcBride` approximate both AR and MA parameters directly,
      whereas the initial estimate used by `SteiglitzMcBride` for the AR parameters
      is the output of `YuleWalker`.
    - Unstable poles are reflected inside the unit circle (z -> 1/z*) for every
      method, so the returned filter is always stable. `Prony` and `SteiglitzMcBride`
      can deliver unstable poles (`YuleWalker` and `Burg` only through numerical
      errors). For the methods with polynomial coefficients, the gain is corrected so
      that the magnitude response is kept, while the phase response changes. A filter
      with reflected poles is created from zeros, poles and gain, otherwise from its
      (b, a) coefficients. `SteiglitzMcBride` also reflects unstable poles in every
      iteration.
    - A number of iterations must be passed for `SteiglitzMcBride`.
    - `MatrixPencil` and `LSCF` deliver the poles. Their numerator is fitted after
      the reflection of unstable poles. For `order_b >= order_a - 1`, it is fitted in a
      partial-fraction basis (with an FIR part for `order_b >= order_a`) and the zeros
      are computed from a state-space realization, so that no polynomial is formed.
      Lower numerator orders are fitted with polynomial coefficients, which is only
      robust for low `order_b` (e.g., 0 for an all-pole filter). These filters are
      always created from zeros, poles and gain (second-order sections).
    - Polynomial coefficients are badly conditioned for high orders when poles are
      clustered, e.g., many low-frequency poles at a high sampling rate (close to
      z = 1). Then, rounding errors alone can move poles by several Hz and make the
      filter unstable already for orders around 10 to 20. `MatrixPencil` avoids
      polynomials altogether. `LSCF` finds the roots of a polynomial in a
      frequency-domain basis: it is accurate when the poles are spread over the
      whole frequency range, but not for clustered poles. Reducing the sampling rate
      helps every method.
    - `MatrixPencil` uses at most 1500 columns and 4000 rows of the Hankel matrix,
      i.e., only the first 5500 samples of the IR. At high sampling rates, this may
      be too short for slowly decaying low-frequency poles.
    - Due to the AR(MA) parameter estimation in the time domain, the phase response
      is also approximated.
    - Minimum-phase impulse responses deliver the best approximations.
    - AR or MA orders above 120 are not recommended for warping due to greater
      effects of numerical errors.

    References
    ----------
    - [1]: Larry Marple. A New Autoregressive Spectrum Analysis Algorithm. IEEE
      Transactions on Acoustics, Speech, and Signal Processing vol 28, no. 4,
      1980.
    - [2]: McFee, Brian, Colin Raffel, Dawen Liang, Daniel PW Ellis, Matt
      McVicar, Eric Battenberg, and Oriol Nieto. “librosa: Audio and music
      signal analysis in python.” In Proceedings of the 14th python in science
      conference, pp. 18-25. 2015.
    - [3]: K. Steiglitz and L. McBride, "A technique for the identification of linear
      systems," in IEEE Transactions on Automatic Control, vol. 10, no. 4, pp. 461-464,
      October 1965, doi: 10.1109/TAC.1965.1098181.
    - [4]: S. Hu, S.M. Wu, Prony estimation of AR parameters of an ARMA time series,
      Mechanical Systems and Signal Processing, Volume 3, Issue 2, 1989, Pages 207-211,
      ISSN 0888-3270, https://doi.org/10.1016/0888-3270(89)90017-4.
    - [5]: Y. Hua, T. K. Sarkar. Matrix pencil method for estimating parameters of
      exponentially damped/undamped sinusoids in noise. IEEE Transactions on
      Acoustics, Speech, and Signal Processing, vol. 38, no. 5, 1990.
    - [6]: P. Guillaume, P. Verboven, S. Vanlanduit, H. Van der Auweraer, B. Peeters.
      A poly-reference implementation of the least-squares complex frequency-domain
      estimator. Proceedings of IMAC 21, 2003.

    """
    assert ir.number_of_channels == 1, "This is only valid for single-channel IR"
    assert order_a >= 1, "Order of a must be at least 1"
    assert order_b >= 0, "Order of b should be at least 0"
    assert len(ir) > order_a, "The order should be lower than the IR length"

    if method.delivers_poles:
        td = ir.time_data[:, 0]
        if method == ArmaMethod.MatrixPencil:
            assert 0.0 < pencil_fraction < 1.0, "Pencil fraction must be in (0, 1)"
            poles = _matrix_pencil_poles(td, order_a, pencil_fraction)
        else:
            omega = np.linspace(0, np.pi, len(td) // 2 + 1)
            poles = _lscf_poles(omega, np.fft.rfft(td), order_a, 1.0)
        poles = _reflect_unstable(poles)[0]
        z, p, k = _zpk_for_poles(td, order_b, poles)
        return Filter.from_zpk(z, p, k, ir.sampling_rate_hz)

    match method:
        case ArmaMethod.YuleWalker | ArmaMethod.Burg:
            a = (
                _yw_ar_estimation(ir.time_data[:, 0], order_a)[0]
                if method == ArmaMethod.YuleWalker
                else _burg_ar_estimation(ir.time_data[:, 0], order_a)[0]
            )
            b = (
                __ma_parameters(ir.time_data[:, 0], order_b, a)
                if order_b > 0
                else np.array([1.0])
            )
        case ArmaMethod.Prony:
            b, a = _prony(ir.time_data[:, 0], order_b, order_a)
        case ArmaMethod.SteiglitzMcBride:
            b, a = _steiglitz_mcbride(
                ir.time_data[:, 0], order_b, order_a, n_iterations_steiglitz_mcbride
            )

    return _filter_with_stable_poles(b, a, ir.sampling_rate_hz)


def _filter_with_stable_poles(
    b: NDArray[np.float64], a: NDArray[np.float64], sampling_rate_hz: int
) -> Filter:
    """Filter from b and a. If there are unstable poles, they are reflected inside
    the unit circle (z -> 1/z*) and the gain is corrected by 1/|p| for every
    reflected pole p, which keeps the magnitude response. The filter is then created
    from zeros, poles and gain."""
    z, p, k = tf2zpk(b, a)
    p, reflected = _reflect_unstable(p)
    if not np.any(reflected):
        return Filter.from_ba(b, a, sampling_rate_hz)
    k = k * np.prod(np.abs(p[reflected]))
    return Filter.from_zpk(z, p, k, sampling_rate_hz)
