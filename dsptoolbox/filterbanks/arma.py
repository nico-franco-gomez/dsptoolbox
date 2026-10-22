"""ARMA filter approximation implementation."""

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import lstsq
from scipy.signal import freqz

from ..classes import Filter, ImpulseResponse
from ..helpers.ar_estimation import (
    ArmaMethod,
    _burg_ar_estimation,
    _prony,
    _steiglitz_mcbride,
    _yw_ar_estimation,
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
    - `YuleWalker` and `Burg` are ensured to deliver stable filters. `Prony` and
      `SteiglitzMcBride` could potentially give unstable filters in some cases. This
      should always be assessed.
    - A number of iterations must be passed for `SteiglitzMcBride`.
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

    """
    assert ir.number_of_channels == 1, "This is only valid for single-channel IR"
    assert order_a >= 1, "Order of a must be at least 1"
    assert order_b >= 0, "Order of b should be at least 0"
    assert len(ir) > order_a, "The order should be lower than the IR length"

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

    return Filter.from_ba(b, a, ir.sampling_rate_hz)
