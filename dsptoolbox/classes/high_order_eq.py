"""Backend for the equalizers of high order: analog prototypes and their
transformation to digital filters."""

import numpy as np
from numpy.typing import NDArray
from scipy import optimize, signal, special

from ..standard.enums import BiquadEqType, IirDesignMethod

_FLAT_SOS = np.array([[1.0, 0.0, 0.0, 1.0, 0.0, 0.0]])
_PASSBAND_RIPPLE = (IirDesignMethod.Chebyshev1, IirDesignMethod.Elliptic)
_STOPBAND_RIPPLE = (IirDesignMethod.Chebyshev2, IirDesignMethod.Elliptic)


def _chebyshev1_poles(order: int, ripple_factor: float) -> NDArray[np.complex128]:
    """Return left-half-plane poles with a passband edge at one."""
    angle = (2 * np.arange(1, order + 1) - 1) * np.pi / (2 * order)
    scale = np.arcsinh(1 / ripple_factor) / order
    return -np.sinh(scale) * np.sin(angle) + 1j * np.cosh(scale) * np.cos(angle)


def _elliptic_degree(order: int, complementary_parameter: float) -> tuple[float, float]:
    """Solve the elliptic degree equation using nome series. Returns the
    parameter and its complement to one, both with full precision."""

    def parameter_from_nome(nome: float) -> float:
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

    log_nome = (
        -np.pi
        * special.ellipkm1(complementary_parameter)
        / special.ellipk(complementary_parameter)
        / order
    )
    # The series converges slowly for a nome close to one, but then the one of
    # the complement, whose logarithm is pi**2 / log_nome, is very small
    if log_nome < -np.pi:
        parameter = parameter_from_nome(np.exp(log_nome))
        return parameter, 1 - parameter
    complement = parameter_from_nome(np.exp(np.pi**2 / log_nome))
    return 1 - complement, complement


def _elliptic_poles(
    order: int,
    ripple_factor: float,
    complementary_parameter: float,
    parameter: float,
    parameter_complement: float,
) -> NDArray[np.complex128]:
    """Return poles of an elliptic filter for a given ripple factor."""
    complete_k, complete_k1 = (
        special.ellipkm1(parameter_complement),
        special.ellipk(complementary_parameter),
    )
    v0 = (
        complete_k
        * special.ellipkinc(np.arctan(1 / ripple_factor), 1 - complementary_parameter)
        / (order * complete_k1)
    )
    sv, cv, dv, _ = special.ellipj(v0, parameter_complement)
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
        parameters = _elliptic_degree(order, complementary_parameter)
        poles = _elliptic_poles(
            order, ripple_factor, complementary_parameter, *parameters
        )
        zeros = _elliptic_poles(
            order, ripple_factor / peak_gain, complementary_parameter, *parameters
        )
        return (
            zeros,
            poles,
            bandwidth_gain / unit_gain(zeros, poles),
        )

    raise ValueError(f"Unsupported IIR design method: {filter_design_method!r}")


def _exact_conjugates(roots: NDArray[np.complex128]) -> NDArray[np.complex128]:
    """Roots of a real polynomial without round-off between the two of a pair and
    in real ones. Otherwise, `scipy.signal.zpk2sos` finds no matching conjugate
    for some broad filters, whose roots are nearly double."""
    is_real = np.abs(roots.imag) <= 1e-9 * np.abs(roots)
    upper = roots[~is_real & (roots.imag > 0)]
    return np.concatenate([upper, upper.conj(), roots[is_real].real])


def _scale_highest_q(
    roots: NDArray[np.complex128], factor: float
) -> NDArray[np.complex128]:
    """Scale the quality factor of the conjugate pair with the highest one. The
    absolute value of its product stays, so the gains at 0 Hz and at infinite
    frequency do not change. Without pairs, there is nothing to scale."""
    upper = roots[roots.imag > 0]
    real = roots[roots.imag == 0]
    if len(upper) == 0:
        return roots
    index = np.argmin(-upper.real / np.abs(upper))
    radius = np.abs(upper[index])
    damping = -upper[index].real / factor
    upper = np.delete(upper, index)
    if damping < radius:
        pair = -damping + 1j * np.sqrt((radius - damping) * (radius + damping))
        upper = np.append(upper, pair)
    else:
        outer = -damping - np.sqrt((damping - radius) * (damping + radius))
        real = np.append(real, [outer, radius**2 / outer])
    return np.concatenate([upper, upper.conj(), real])


def _half_gain_frequency(
    zeros: NDArray[np.complex128],
    poles: NDArray[np.complex128],
    gain: float,
    half_gain_db: float,
) -> float:
    """Angular frequency where an analog low shelf, whose slope is close to one,
    has half of its gain in dB."""

    def excess_db(log_frequency: NDArray[np.float64]) -> NDArray[np.float64]:
        s = 1j * np.exp(log_frequency)[:, None]
        # factor by factor, as the products could overflow
        response = np.prod((s - zeros) / (s - poles), axis=1)
        return 20 * np.log10(gain * np.abs(response)) - half_gain_db

    grid = np.linspace(-7.0, 7.0, 2001)
    crossings = np.flatnonzero(np.diff(excess_db(grid) > 0))
    index = crossings[np.argmin(np.abs(grid[crossings]))]
    return float(
        np.exp(
            optimize.brentq(
                lambda x: float(excess_db(np.array([x]))[0]),
                grid[index],
                grid[index + 1],
                xtol=1e-14,
            )
        )
    )


def _equalizer_prototype(
    filter_design_method: IirDesignMethod,
    order: int,
    gain_db: float,
    passband_ripple_db: float | None,
    stopband_ripple_db: float | None,
    q_factor: float = 1.0,
) -> tuple[NDArray[np.complex128], NDArray[np.complex128], float]:
    """Analog low shelf (boost) with half of its gain in dB at one. `q_factor`
    scales the highest quality factor of its sections."""
    # Chebyshev I and elliptic prototypes ripple between the peak gain and the
    # one at the band edge
    edge_gain_db = (
        gain_db / 2 if passband_ripple_db is None else gain_db - passband_ripple_db
    )
    zeros, poles, gain = _prototype(
        filter_design_method, order, gain_db, edge_gain_db, stopband_ripple_db
    )
    zeros = _scale_highest_q(_exact_conjugates(zeros), q_factor)
    poles = _scale_highest_q(_exact_conjugates(poles), q_factor)
    # The Butterworth prototype is symmetric around one for any quality factor
    if filter_design_method != IirDesignMethod.Butterworth:
        # There are as many zeros as poles: scaling both does not change the gain
        scale = _half_gain_frequency(zeros, poles, gain, gain_db / 2)
        zeros, poles = zeros / scale, poles / scale
    return zeros, poles, gain


def _check_ripple(
    name: str,
    ripple_db: float | None,
    gain_db: float,
    filter_design_method: IirDesignMethod,
    used_by: tuple[IirDesignMethod, IirDesignMethod],
) -> None:
    """A ripple is required for the designs that use it, and only for them."""
    designs = f"{used_by[0].name} and {used_by[1].name} designs"
    if filter_design_method not in used_by:
        if ripple_db is not None:
            raise ValueError(f"{name} is only used by {designs}")
        return
    if ripple_db is None:
        raise ValueError(f"{name} is required for {designs}")
    if not (np.isfinite(ripple_db) and ripple_db > 0):
        raise ValueError(f"{name} must be finite and positive")
    if gain_db != 0 and ripple_db >= abs(gain_db) / 2:
        raise ValueError(f"{name} must be below half of the absolute gain_db")


def _high_order_eq_sos(
    eq_type: BiquadEqType,
    order: int,
    frequency_hz: float,
    gain_db: float,
    q: float,
    sampling_rate_hz: int,
    filter_design_method: IirDesignMethod,
    passband_ripple_db: float | None,
    stopband_ripple_db: float | None,
) -> NDArray[np.float64]:
    """Second-order sections of a high-order equalizer (see
    `Filter.high_order_eq`)."""
    if eq_type not in (
        BiquadEqType.Peaking,
        BiquadEqType.Lowshelf,
        BiquadEqType.Highshelf,
    ):
        raise ValueError(
            f"{eq_type} is not supported: eq_type must be Peaking, Lowshelf or "
            + "Highshelf. See Filter.iir_filter and Filter.biquad for other types"
        )
    if not isinstance(filter_design_method, IirDesignMethod):
        raise TypeError("filter_design_method must be an IirDesignMethod")
    if not isinstance(order, int) or isinstance(order, bool) or order < 1:
        raise ValueError("order must be a positive integer")
    if sampling_rate_hz <= 0:
        raise ValueError("sampling_rate_hz must be positive")
    if not 0 < frequency_hz < sampling_rate_hz / 2:
        raise ValueError("frequency_hz must be between 0 and the Nyquist frequency")
    if not np.isfinite(gain_db):
        raise ValueError("gain_db must be finite")
    if not np.isfinite(q) or q <= 0:
        raise ValueError("q must be finite and positive")
    if abs(gain_db) < 1e-9:
        gain_db = 0.0
    _check_ripple(
        "passband_ripple_db",
        passband_ripple_db,
        gain_db,
        filter_design_method,
        _PASSBAND_RIPPLE,
    )
    _check_ripple(
        "stopband_ripple_db",
        stopband_ripple_db,
        gain_db,
        filter_design_method,
        _STOPBAND_RIPPLE,
    )
    if gain_db == 0:
        return _FLAT_SOS.copy()

    is_peaking = eq_type == BiquadEqType.Peaking
    prototype = _equalizer_prototype(
        filter_design_method,
        order,
        abs(gain_db),
        passband_ripple_db,
        stopband_ripple_db,
        1.0 if is_peaking else q * np.sqrt(2),
    )
    warped = np.tan(np.pi * frequency_hz / sampling_rate_hz)
    if is_peaking:
        analog = signal.lp2bp_zpk(*prototype, warped, warped / q)
    elif eq_type == BiquadEqType.Lowshelf:
        analog = signal.lp2lp_zpk(*prototype, warped)
    else:
        analog = signal.lp2hp_zpk(*prototype, warped)
    sos = signal.zpk2sos(*signal.bilinear_zpk(*analog, fs=0.5))
    if gain_db < 0:  # the inverse of the boost, which is minimum phase
        sos = np.concatenate([sos[:, 3:], sos[:, :3]], axis=1) / sos[:, :1]
    return sos
