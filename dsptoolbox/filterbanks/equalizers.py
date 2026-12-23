"""Equalizer filter design functions, including higher-order peaking and
shelving EQs."""

import numpy as np
from numpy.typing import NDArray
from scipy import optimize, special

from ..classes import Filter
from ..standard.enums import BiquadEqType, IirDesignMethod


def _get_matched_peaking_eq(
    f: float, g_db: float, q: float, q_factor: float | None, fs: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Analog-matched peaking eq coefficients."""
    if q_factor is None:
        # Manually extracted approximation for gains between -20 and 20
        # at normalized frequency = 0.02
        q_factor = np.max([np.abs(0.0868 * g_db + 1.264), 0.55])
    assert q_factor > 0, "Q-factor should be greater than 0"

    omega0 = 2 * np.pi * f / fs
    g = 10 ** (g_db / 20)
    q *= q_factor

    a, A, phi = __get_matched_eq_helpers(omega0, q)

    R1 = g**2 * (A @ phi)
    R2 = g**2 * (-A[0] + A[1] + 4 * (phi[0] - phi[1]) * A[2])
    B0 = A[0]
    B2 = (R1 - R2 * phi[1] - B0) / (4 * phi[1] ** 2)
    B1 = R2 + B0 + 4 * (phi[1] - phi[0]) * B2
    W = 0.5 * (B0**0.5 + B1**0.5)

    # b coefficients
    b0 = 0.5 * (W + (W**2 + B2) ** 0.5)
    b1 = 0.5 * (B0**0.5 - B1**0.5)
    b2 = -B2 / (4 * b0)
    return np.array([b0, b1, b2]), a


def _get_matched_lowpass_eq(
    f: float, g_db: float, q: float, fs: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Analog-matched lowpass eq coefficents."""
    omega0 = 2 * np.pi * f / fs
    Q = q

    a, A, phi = __get_matched_eq_helpers(omega0, q)

    R1 = Q**2 * (A @ phi)
    B0 = A[0]
    B1 = (R1 - B0 * phi[0]) / phi[1]
    b0 = 0.5 * (np.sum(a) + B1**0.5)
    b1 = np.sum(a) - b0
    b2 = 0

    b = np.array([b0, b1, b2]) * 10 ** (g_db / 20)
    return b, a


def _get_matched_highpass_eq(
    f: float, g_db: float, q: float, fs: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Analog-matched highpass eq coefficents."""
    omega0 = 2 * np.pi * f / fs
    Q = q
    a, A, phi = __get_matched_eq_helpers(omega0, q)

    b0 = (A @ phi) ** 0.5 / 4 / phi[1] * Q * 10 ** (g_db / 20)
    b1 = -2 * b0
    b2 = b0
    return np.array([b0, b1, b2]), a


def _get_matched_bandpass_eq(
    f: float, g_db: float, q: float, fs: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Analog-matched bandpass eq coefficents."""
    omega0 = 2 * np.pi * f / fs

    a, A, phi = __get_matched_eq_helpers(omega0, q)

    R1 = A @ phi
    R2 = -A[0] + A[1] + 4 * (phi[0] - phi[1]) * A[2]
    B2 = (R1 - R2 * phi[1]) / 4 / phi[1] ** 2
    B1 = R2 + 4 * (phi[1] - phi[0]) * B2
    b1 = -0.5 * B1**0.5
    b0 = 0.5 * ((B2 + b1**2) ** 0.5 - b1)
    b2 = -b0 - b1
    b = np.array([b0, b1, b2]) * 10 ** (g_db / 20)
    return b, a


def _get_matched_shelving_eq(
    f: float, g_db: float, fs: int, lowshelf: bool
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Analog-matched low/highshelf eq coefficients with fixed
    `q=np.sqrt(2)/2`.

    """
    fc = f / (fs / 2)

    G = 10 ** (g_db / 20)

    if lowshelf:
        G = 1 / G

    if np.abs(1 - G) < 1e-6:
        G = 1 + 1e-6

    f1 = fc / (0.16 + 1.543 * fc**2) ** 0.5
    f2 = fc / (0.947 + 3.806 * fc**2) ** 0.5
    hny = (fc**4 + G) / (fc**4 + 1 / G)

    phi1 = np.sin(np.pi / 2 * f1) ** 2
    phi2 = np.sin(np.pi / 2 * f2) ** 2
    h1 = (fc**4 + f1**4 * G) / (fc**4 + f1**4 / G)
    h2 = (fc**4 + f2**4 * G) / (fc**4 + f2**4 / G)

    d1 = (h1 - 1) * (1 - phi1)
    c11 = -phi1 * d1
    c12 = (hny - h1) * phi1**2

    d2 = (h2 - 1) * (1 - phi2)
    c21 = -phi2 * d2
    c22 = (hny - h2) * phi2**2

    alpha1 = (c22 * d1 - c12 * d2) / (c11 * c22 - c12 * c21)
    alpha2 = (d1 - c11 * alpha1) / c12

    beta1 = alpha1
    beta2 = hny * alpha2

    A0 = 1
    A1 = alpha2
    A2 = 0.25 * (alpha1 - alpha2)

    B0 = 1
    B1 = beta2
    B2 = 0.25 * (beta1 - beta2)

    V = 0.5 * (A0**0.5 + A1**0.5)
    a0 = 0.5 * (V + (V**2 + A2) ** 0.5)
    a1 = 1 - V
    a2 = -0.25 * A2 / a0

    W = 0.5 * (B0**0.5 + B1**0.5)
    b0 = 0.5 * (W + (W**2 + B2) ** 0.5)
    b1 = 1 - W
    b2 = -0.25 * B2 / b0
    return np.array([b0, b1, b2]) / (G if lowshelf else 1.0), np.array([a0, a1, a2])


def __get_matched_eq_helpers(
    omega0: float, q: float
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """Return the some general helpers for matched biquad filters. The
    normalized angular frequency and the quality factor (possibly scaled) are
    needed.

    Returns
    -------
    a, A, phi

    """
    q = 1 / (2 * q)
    # a coefficients
    if q <= 1:
        a1 = -2 * np.exp(-q * omega0) * np.cos((1 - q**2) ** 0.5 * omega0)
    else:
        a1 = -2 * np.exp(-q * omega0) * np.cosh((q**2 - 1) ** 0.5 * omega0)
    a2 = np.exp(-2 * q * omega0)

    # In-between factors
    A = np.array([(1 + a1 + a2) ** 2, (1 - a1 + a2) ** 2, -4 * a2]).squeeze()
    sin_omega = np.sin(omega0 / 2) ** 2
    phi = np.array([1 - sin_omega, sin_omega, 0])
    phi[2] = 4 * phi[0] * phi[1]
    return np.array([1, a1, a2]), A, phi


def matched_biquad(
    eq_type: BiquadEqType,
    freq_hz: float,
    gain_db: float,
    q: float,
    sampling_rate_hz: int,
    q_factor: float | None = None,
) -> Filter:
    """This returns a biquad digital filter (EQ) that is matched to better
    fit an analog prototype than the standard biquad implementation as defined
    in [1]. This is due to the frequency warping that occurs when the frequency
    approaches nyquist. See notes for details.

    Parameters
    ----------
    eq_type : BiquadEqType
        Type of biquad filter to create. Choose from "peaking", "lowpass",
        "highpass", "bandpass", "lowshelf", "highshelf".
    freq_hz : float
        Characteristic frequency in Hz.
    gain_db : float
        Characteristic gain in dB.
    q : float
        Quality factor. The frequency response differs in its bandwidth from
        the standard biquad implementation due to frequency warping. This
        is specially clear for normalized frequencies higher than 0.2.
        Beware that the implemented shelving filters do not support setting
        a quality factor. Analyzing the resulting magnitude response carefully
        is advised.
    sampling_rate_hz : int
        Sampling rate for the digital filter.
    q_factor : float, None, optional
        Factor by which to scale `q` for peaking filters. This is useful for
        attempting to obtain similar bandwidths as the standard biquad
        implementation in [1]. If None, an approximation formula is used, which
        works well in the gain range [-20, 20] dB and normalized frequency
        [0, 0.2]. With increasing frequency, the warping of the standard
        implementation produces larger errors, so approximating the bandwidth
        there would defeat the purpose of the matching biquad. It always should
        be greater than 0. Default: None.

    Returns
    -------
    `Filter`
        Matched biquad filter.

    Notes
    -----
    Frequency warping generates significant deformations of the frequency
    response of a digital filter near nyquist when compared to the analog
    prototype. These filters alleviate for this at the expense of a more
    involved computation. Using matched biquads is only useful when
    designing filters or filter banks that have normalized frequencies above
    0.15 or 0.2, e.g., above 7.2 kHz for 48 kHz sampling rate.

    The approach used here comes from [2], though there are others. See
    references.

    For shelving filters, [5] is implemented. This implementation does not
    support selecting a quality factor, i.e., q is fixed to `sqrt(2)/2`.

    References
    ----------
    - [1]: R. Bristow-Johnson, Cookbook formulae for audio EQ biquad filter
      coefficients.
    - [2]: M. Vicanek. Matched Second Order Digital Filters. 2016.
    - [3]: S. J. Orfanidis, Digital Parametric Equalizer Design With Prescribed
      Nyquist-Frequency Gain. 1997.
    - [4]: M. Massberg, Digital Low-Pass Filter Design with Analog-Matched
      Magnitude Response. 2011.
    - [5]: M. Vicanek. Matched Two-Pole Digital Shelving Filters. 2024.

    """
    assert freq_hz > 0 and freq_hz < sampling_rate_hz / 2, (
        f"{freq_hz} is not a valid frequency"
    )
    assert q > 0, "Quality factor must be greater than zero"

    match eq_type:
        case BiquadEqType.Peaking:
            ba = _get_matched_peaking_eq(
                freq_hz, gain_db, q, q_factor, sampling_rate_hz
            )
        case BiquadEqType.Lowpass:
            ba = _get_matched_lowpass_eq(freq_hz, gain_db, q, sampling_rate_hz)
        case BiquadEqType.Highpass:
            ba = _get_matched_highpass_eq(freq_hz, gain_db, q, sampling_rate_hz)
        case BiquadEqType.BandpassPeak:
            ba = _get_matched_bandpass_eq(freq_hz, gain_db, q, sampling_rate_hz)
        case BiquadEqType.BandpassSkirt:
            ba = _get_matched_bandpass_eq(freq_hz, gain_db, q, sampling_rate_hz)
        case BiquadEqType.Lowshelf:
            ba = _get_matched_shelving_eq(freq_hz, gain_db, sampling_rate_hz, True)
        case BiquadEqType.Highshelf:
            ba = _get_matched_shelving_eq(freq_hz, gain_db, sampling_rate_hz, False)
        case _:
            raise ValueError("Unsupported Eq type")

    return Filter.from_ba(ba[0], ba[1], sampling_rate_hz)


def _chebyshev1_poles(order: int, ripple_factor: float) -> NDArray[np.complex128]:
    """Return left-half-plane poles with a passband edge at one."""
    angle = (2 * np.arange(1, order + 1) - 1) * np.pi / (2 * order)
    scale = np.arcsinh(1 / ripple_factor) / order
    return -np.sinh(scale) * np.sin(angle) + 1j * np.cosh(scale) * np.cos(angle)


def _elliptic_degree(order: int, complementary_parameter: float) -> float:
    """Solve the elliptic degree equation using its nome series."""
    nome = np.exp(
        -np.pi
        * special.ellipkm1(complementary_parameter)
        / special.ellipk(complementary_parameter)
    ) ** (1 / order)
    indices = np.arange(8)
    return float(
        16
        * nome
        * (
            np.sum(nome ** (indices * (indices + 1)))
            / (1 + 2 * np.sum(nome ** ((indices + 1) ** 2)))
        )
        ** 4
    )


def _elliptic_poles(
    order: int, ripple_factor: float, complementary_parameter: float, parameter: float
) -> NDArray[np.complex128]:
    """Return poles of an elliptic filter for a given ripple factor."""
    complete_k, complete_k1 = (
        special.ellipk(parameter),
        special.ellipk(complementary_parameter),
    )
    v0 = (
        complete_k
        * special.ellipkinc(np.arctan(1 / ripple_factor), 1 - complementary_parameter)
        / (order * complete_k1)
    )
    sv, cv, dv, _ = special.ellipj(v0, 1 - parameter)
    indices = np.arange(1 - order % 2, order, 2)
    sn, cn, dn, _ = special.ellipj(indices * complete_k / order, parameter)
    poles = -(cn * dn * sv * cv + 1j * sn * dv) / (1 - (dn * sv) ** 2)
    return np.concatenate([poles, np.conj(poles[indices > 0])])


def _bessel_prototype(
    order: int, peak_gain: float, bandwidth_gain_squared: float
) -> tuple[NDArray[np.complex128], NDArray[np.complex128]]:
    """Return zeros and poles for a Bessel peaking prototype."""
    indices = np.arange(order + 1)
    coefficients = special.factorial(2 * order - indices) / (
        2.0 ** (order - indices)
        * special.factorial(indices)
        * special.factorial(order - indices)
    )
    even_polynomial = np.array(
        [
            sum(
                (-1) ** j * coefficients[i] * coefficients[j]
                for i in range(order + 1)
                for j in [2 * degree - i]
                if 0 <= j <= order
            )
            for degree in range(order + 1)
        ]
    )

    def magnitude_squared(argument: float) -> float:
        return float(
            sum(
                even_polynomial[degree] * (-1) ** degree * argument ** (2 * degree)
                for degree in range(order + 1)
            )
            / coefficients[0] ** 2
        )

    ratio = (peak_gain**2 - 1) / (bandwidth_gain_squared - 1)
    upper_bound = 1.0
    while magnitude_squared(upper_bound) < ratio:
        upper_bound *= 2
    scale = optimize.brentq(
        lambda argument: magnitude_squared(argument) - ratio, 0, upper_bound
    )
    poles = np.roots(coefficients[::-1]) / scale
    numerator = even_polynomial * scale ** (2 * np.arange(order + 1))
    numerator[0] += (peak_gain**2 - 1) * coefficients[0] ** 2
    zeros = -np.sqrt(np.roots(numerator[::-1]) + 0j)
    return zeros, poles


def _prototype(
    filter_design_method: IirDesignMethod,
    order: int,
    gain_db: float,
    bandwidth_gain_db: float,
    stopband_ripple_db: float | None,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128], float]:
    """Return analog prototype zeros, poles, and gain."""
    peak_gain = 10 ** (gain_db / 20)
    bandwidth_gain = 10 ** (bandwidth_gain_db / 20)
    bandwidth_gain_squared = bandwidth_gain**2
    ripple_factor = np.sqrt(
        (peak_gain**2 - bandwidth_gain_squared) / (bandwidth_gain_squared - 1)
    )

    if filter_design_method == IirDesignMethod.Butterworth:
        angles = np.pi / 2 + (2 * np.arange(1, order + 1) - 1) * np.pi / (2 * order)
        poles = ripple_factor ** (-1 / order) * np.exp(1j * angles)
        zeros = (peak_gain / ripple_factor) ** (1 / order) * np.exp(1j * angles)
        return zeros, poles, 1.0

    if filter_design_method == IirDesignMethod.Chebyshev1:
        return (
            _chebyshev1_poles(order, ripple_factor / peak_gain),
            _chebyshev1_poles(order, ripple_factor),
            1.0,
        )

    def unit_gain(
        zeros: NDArray[np.complex128], poles: NDArray[np.complex128]
    ) -> float:
        return float(abs(np.prod((1j - zeros) / (1j - poles))))

    if filter_design_method == IirDesignMethod.Bessel:
        zeros, poles = _bessel_prototype(order, peak_gain, bandwidth_gain_squared)
        return zeros, poles, bandwidth_gain / unit_gain(zeros, poles)

    if stopband_ripple_db is None:
        raise ValueError(
            "stopband_ripple_db is required for Chebyshev2 and Elliptic designs"
        )
    stopband_gain_squared = 10 ** (stopband_ripple_db / 10)
    stopband_ripple_factor = np.sqrt(
        (peak_gain**2 - stopband_gain_squared) / (stopband_gain_squared - 1)
    )

    if filter_design_method == IirDesignMethod.Chebyshev2:
        scale = np.cosh(np.arccosh(stopband_ripple_factor / ripple_factor) / order)
        poles = scale / _chebyshev1_poles(order, 1 / stopband_ripple_factor)
        zeros = scale / _chebyshev1_poles(order, peak_gain / stopband_ripple_factor)
        gain = peak_gain / np.prod(np.abs(zeros) / np.abs(poles))
        return zeros, poles, float(gain)

    if filter_design_method == IirDesignMethod.Elliptic:
        complementary_parameter = (ripple_factor / stopband_ripple_factor) ** 2
        parameter = _elliptic_degree(order, complementary_parameter)
        poles = _elliptic_poles(
            order, ripple_factor, complementary_parameter, parameter
        )
        zeros = _elliptic_poles(
            order, ripple_factor / peak_gain, complementary_parameter, parameter
        )
        return (
            zeros,
            poles,
            bandwidth_gain / unit_gain(zeros, poles),
        )

    raise ValueError(f"Unsupported IIR design method: {filter_design_method!r}")


def _conjugate_groups(
    roots: NDArray[np.complex128],
) -> tuple[NDArray[np.complex128], NDArray[np.float64]]:
    """Split the roots of a real polynomial into the upper halves of the
    complex-conjugate pairs (sorted by their damping) and the real roots."""
    is_real = np.abs(roots.imag) <= 1e-9 * np.abs(roots)
    upper = roots[~is_real & (roots.imag > 0)]
    order = np.argsort(np.abs(upper.real) / np.abs(upper))
    return upper[order], np.sort(roots[is_real].real)


def _lowpass_quadratics(roots: NDArray[np.complex128]) -> NDArray[np.float64]:
    """Factors ``a * s**2 + b * s + c`` with the given roots, one per row. For
    an odd number of roots, the last one is of first order (``a = 0``)."""
    upper, real = _conjugate_groups(roots)
    rows = [[1.0, -2.0 * root.real, abs(root) ** 2] for root in upper]
    for k in range(0, len(real) - 1, 2):
        rows.append([1.0, -(real[k] + real[k + 1]), real[k] * real[k + 1]])
    if len(real) % 2:
        rows.append([0.0, 1.0, -real[-1]])
    return np.array(rows)


def _bandpass_quadratics(
    roots: NDArray[np.complex128], center: float, bandwidth: float
) -> NDArray[np.float64]:
    """Factors ``a * s**2 + b * s + c``, one per row, of the lowpass prototype
    with the given roots after the lowpass-to-bandpass transform."""
    upper, real = _conjugate_groups(roots)
    rows = []
    for root in upper:
        # The two roots of s**2 - root * bandwidth * s + center**2 (each has its
        # conjugate from the conjugate root). The larger one is computed first
        # to avoid cancellation.
        half = root * bandwidth / 2
        difference = np.sqrt(half**2 - center**2)
        first = max(half + difference, half - difference, key=abs)
        for s in sorted([first, center**2 / first], key=abs):
            rows.append([1.0, -2.0 * s.real, abs(s) ** 2])
    rows += [[1.0, -root * bandwidth, center**2] for root in real]
    return np.array(rows)


def _bilinear_sos(
    numerators: NDArray[np.float64], denominators: NDArray[np.float64], gain: float
) -> NDArray[np.float64]:
    """Bilinear transform ``s = (1 - z**-1) / (1 + z**-1)`` of second-order (or
    first-order, ``a = 0``) analog factors to normalized second-order sections."""

    def transform(factors: NDArray[np.float64]) -> NDArray[np.float64]:
        a, b, c = factors.T
        first_order = a == 0.0
        return np.stack(
            [
                a + b + c,
                np.where(first_order, c - b, 2 * (c - a)),
                np.where(first_order, 0.0, a - b + c),
            ],
            axis=1,
        )

    b, a = transform(numerators), transform(denominators)
    sos = np.concatenate([b / a[:, :1], a / a[:, :1]], axis=1)
    sos[0, :3] *= gain
    return sos


_FLAT_SOS = np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]])


def _is_flat(gain_db: float) -> bool:
    """Whether an equalizer with this gain does nothing."""
    return abs(gain_db) < 1e-9


def _peaking_sos(
    filter_design_method: IirDesignMethod,
    order: int,
    frequency_hz: float,
    bandwidth_octaves: float,
    gain_db: float,
    bandwidth_gain_db: float,
    stopband_ripple_db: float | None,
    sampling_rate_hz: int,
) -> NDArray[np.float64]:
    zeros, poles, gain = _prototype(
        filter_design_method,
        order,
        gain_db,
        bandwidth_gain_db,
        stopband_ripple_db,
    )
    warped_center = np.tan(np.pi * frequency_hz / sampling_rate_hz)
    warped_lower_edge = np.tan(
        np.pi * frequency_hz * 2 ** (-bandwidth_octaves / 2) / sampling_rate_hz
    )
    warped_bandwidth = warped_center**2 / warped_lower_edge - warped_lower_edge
    return _bilinear_sos(
        _bandpass_quadratics(zeros, warped_center, warped_bandwidth),
        _bandpass_quadratics(poles, warped_center, warped_bandwidth),
        gain,
    )


def _invert_sos(sos: NDArray[np.float64]) -> NDArray[np.float64]:
    """Inverse of a minimum-phase filter, with normalized sections."""
    return np.concatenate([sos[:, 3:], sos[:, :3]], axis=1) / sos[:, :1]


def get_peaking_filter_high_order(
    order: int,
    frequency_hz: float,
    q: float,
    gain_db: float,
    sampling_rate_hz: int,
    filter_design_method: IirDesignMethod = IirDesignMethod.Butterworth,
    stopband_ripple_db: float | None = None,
) -> Filter:
    """Design a high-order minimum-phase peaking equalizer filter.

    The resulting filter has order ``2 * order`` and is represented in second-
    order sections. The design supports Bessel, Butterworth, Chebyshev I,
    Chebyshev II, and elliptic analog prototypes. A cut is the exact inverse of
    the boost with the same absolute gain.

    Parameters
    ----------
    order : int
        Order of the analog prototype. The resulting digital filter has twice
        this order.
    frequency_hz : float
        Center frequency in Hz.
    q : float
        Quality factor using the same definition as the library's peaking
        biquad. The octave bandwidth conversion accounts for bilinear
        frequency warping.
    gain_db : float
        Peak gain in dB, positive (boost) or negative (cut). The gain at the
        bandwidth edge is fixed to half this value in dB. With 0 dB, the
        filter does nothing.
    sampling_rate_hz : int
        Sampling rate in Hz.
    filter_design_method : IirDesignMethod, optional
        Analog prototype to use. Defaults to ``IirDesignMethod.Butterworth``.
    stopband_ripple_db : float, optional
        Stopband ripple level in dB, required for Chebyshev II and elliptic
        designs. Must be between 0 dB and half of the absolute ``gain_db``.

    Returns
    -------
    Filter
        Designed peaking filter in second-order sections.

    Raises
    ------
    TypeError
        If ``filter_design_method`` is not an ``IirDesignMethod``.
    ValueError
        If the design parameters are invalid or required stopband ripple is
        missing.

    """
    if not isinstance(filter_design_method, IirDesignMethod):
        raise TypeError("filter_design_method must be an IirDesignMethod")
    if not isinstance(order, int) or isinstance(order, bool) or order < 1:
        raise ValueError("order must be a positive integer")
    if sampling_rate_hz <= 0:
        raise ValueError("sampling_rate_hz must be positive")
    if not 0 < frequency_hz < sampling_rate_hz / 2:
        raise ValueError("frequency_hz must be between 0 and the Nyquist frequency")
    if not np.isfinite(q) or q <= 0:
        raise ValueError("q must be finite and positive")
    warped_center = np.tan(np.pi * frequency_hz / sampling_rate_hz)
    inverse_double_q = 0.5 / q
    warped_lower_edge = warped_center / (
        np.hypot(1.0, inverse_double_q) + inverse_double_q
    )
    lower_edge_hz = np.arctan(warped_lower_edge) * sampling_rate_hz / np.pi
    if not 0 < lower_edge_hz < frequency_hz:
        raise ValueError("q is outside the representable range for this frequency")
    bandwidth_octaves = 2 * np.log2(frequency_hz / lower_edge_hz)
    if not np.isfinite(gain_db):
        raise ValueError("gain_db must be finite")
    boost_db = abs(gain_db)
    bandwidth_gain_db = boost_db / 2

    uses_stopband_ripple = filter_design_method in (
        IirDesignMethod.Chebyshev2,
        IirDesignMethod.Elliptic,
    )
    if uses_stopband_ripple:
        if stopband_ripple_db is None:
            raise ValueError(
                "stopband_ripple_db is required for Chebyshev2 and Elliptic designs"
            )
        if not 0 < stopband_ripple_db < bandwidth_gain_db:
            raise ValueError(
                "stopband_ripple_db must be between 0 and bandwidth_gain_db"
            )
    elif stopband_ripple_db is not None:
        raise ValueError(
            "stopband_ripple_db is only used by Chebyshev2 and Elliptic designs"
        )

    if _is_flat(gain_db):
        return Filter.from_sos(_FLAT_SOS.copy(), sampling_rate_hz)

    sos = _peaking_sos(
        filter_design_method,
        order,
        frequency_hz,
        bandwidth_octaves,
        boost_db,
        bandwidth_gain_db,
        stopband_ripple_db,
        sampling_rate_hz,
    )
    return Filter.from_sos(_invert_sos(sos) if gain_db < 0 else sos, sampling_rate_hz)


def _shelving_filter(
    order: int,
    frequency_hz: float,
    gain_db: float,
    sampling_rate_hz: int,
    lowshelf: bool,
) -> Filter:
    """High-order Butterworth low or high shelf."""
    if not isinstance(order, int) or isinstance(order, bool) or order < 1:
        raise ValueError("order must be a positive integer")
    if sampling_rate_hz <= 0:
        raise ValueError("sampling_rate_hz must be positive")
    if not 0 < frequency_hz < sampling_rate_hz / 2:
        raise ValueError("frequency_hz must be between 0 and the Nyquist frequency")
    if not np.isfinite(gain_db):
        raise ValueError("gain_db must be finite")
    if _is_flat(gain_db):
        return Filter.from_sos(_FLAT_SOS.copy(), sampling_rate_hz)

    zeros, poles, gain = _prototype(
        IirDesignMethod.Butterworth, order, abs(gain_db), abs(gain_db) / 2, None
    )
    # Move the corner from 1 to the prewarped frequency with s -> s / w (low
    # shelf) or s -> w / s (high shelf)
    w = np.tan(np.pi * frequency_hz / sampling_rate_hz)

    def factors(roots: NDArray[np.complex128]) -> NDArray[np.float64]:
        out = _lowpass_quadratics(roots)
        if lowshelf:
            return out * np.array([1.0, w, w**2])
        out = out[:, ::-1] * np.array([1.0, w, w**2])
        # first order: (b * w / s + c) * s = c * s + b * w
        first_order = out[:, 2] == 0.0
        out[first_order] = np.roll(out[first_order], 1, axis=1)
        return out

    sos = _bilinear_sos(factors(zeros), factors(poles), gain)
    return Filter.from_sos(_invert_sos(sos) if gain_db < 0 else sos, sampling_rate_hz)


def get_lowshelf_filter_high_order(
    order: int, frequency_hz: float, gain_db: float, sampling_rate_hz: int
) -> Filter:
    """Design a high-order minimum-phase low-shelf equalizer filter with a
    Butterworth (maximally flat, monotonic) prototype [1], [2].

    Parameters
    ----------
    order : int
        Order of the filter. The slope between both levels approaches
        ``6 * order`` dB per octave for large gains.
    frequency_hz : float
        Corner frequency in Hz, where the gain is half of `gain_db` (in dB).
    gain_db : float
        Gain in dB below the corner (exact at 0 Hz), positive or negative. The
        gain at the Nyquist frequency is 0 dB. A cut is the exact inverse of
        the boost with the same absolute gain. With 0 dB, the filter does
        nothing.
    sampling_rate_hz : int
        Sampling rate in Hz.

    Returns
    -------
    Filter
        Low shelf in second-order sections.

    Raises
    ------
    ValueError
        If the design parameters are invalid.

    Notes
    -----
    - The corner frequency is prewarped for the bilinear transform, so its gain
      is exact.
    - With `order=2`, this is the low-shelf biquad of `Filter.biquad` with
      ``q=1/sqrt(2)``.

    References
    ----------
    - [1]: S. J. Orfanidis, High-Order Digital Parametric Equalizer Design.
      Journal of the Audio Engineering Society 53(11). 2005.
    - [2]: M. Holters, U. Zoelzer. Parametric Higher-Order Shelving Filters.
      EUSIPCO 2006.

    """
    return _shelving_filter(order, frequency_hz, gain_db, sampling_rate_hz, True)


def get_highshelf_filter_high_order(
    order: int, frequency_hz: float, gain_db: float, sampling_rate_hz: int
) -> Filter:
    """Design a high-order minimum-phase high-shelf equalizer filter with a
    Butterworth (maximally flat, monotonic) prototype [1], [2].

    Parameters
    ----------
    order : int
        Order of the filter. The slope between both levels approaches
        ``6 * order`` dB per octave for large gains.
    frequency_hz : float
        Corner frequency in Hz, where the gain is half of `gain_db` (in dB).
    gain_db : float
        Gain in dB above the corner (exact at the Nyquist frequency), positive
        or negative. The gain at 0 Hz is 0 dB. A cut is the exact inverse of
        the boost with the same absolute gain. With 0 dB, the filter does
        nothing.
    sampling_rate_hz : int
        Sampling rate in Hz.

    Returns
    -------
    Filter
        High shelf in second-order sections.

    Raises
    ------
    ValueError
        If the design parameters are invalid.

    Notes
    -----
    - The corner frequency is prewarped for the bilinear transform, so its gain
      is exact.
    - With `order=2`, this is the high-shelf biquad of `Filter.biquad` with
      ``q=1/sqrt(2)``.

    References
    ----------
    - [1]: S. J. Orfanidis, High-Order Digital Parametric Equalizer Design.
      Journal of the Audio Engineering Society 53(11). 2005.
    - [2]: M. Holters, U. Zoelzer. Parametric Higher-Order Shelving Filters.
      EUSIPCO 2006.

    """
    return _shelving_filter(order, frequency_hz, gain_db, sampling_rate_hz, False)
