"""Higher-order minimum-phase peaking equalizer filter design."""

import numpy as np
from numpy.typing import NDArray
from scipy import optimize, signal, special

from ..classes import Filter
from ..standard.enums import IirDesignMethod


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
    Chebyshev II, and elliptic analog prototypes.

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
        Peak gain in dB. This implementation designs boost filters only. The
        gain at the bandwidth edge is fixed to half this value in dB.
    sampling_rate_hz : int
        Sampling rate in Hz.
    filter_design_method : IirDesignMethod, optional
        Analog prototype to use. Defaults to ``IirDesignMethod.Butterworth``.
    stopband_ripple_db : float, optional
        Stopband ripple level in dB, required for Chebyshev II and elliptic
        designs. Must be between 0 dB and half of ``gain_db``.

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
    if not np.isfinite(gain_db) or gain_db <= 0:
        raise ValueError("gain_db must be finite and positive")
    bandwidth_gain_db = gain_db / 2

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

    sos = _peaking_sos(
        filter_design_method,
        order,
        frequency_hz,
        bandwidth_octaves,
        gain_db,
        bandwidth_gain_db,
        stopband_ripple_db,
        sampling_rate_hz,
    )
    return Filter.from_sos(sos, sampling_rate_hz)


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

    def lowpass_to_bandpass(roots: NDArray[np.complex128]) -> NDArray[np.complex128]:
        return np.concatenate(
            [
                np.roots([1, -root * warped_bandwidth, warped_center**2])
                for root in roots
            ]
        )

    analog_zeros = lowpass_to_bandpass(zeros)
    analog_poles = lowpass_to_bandpass(poles)
    digital_gain = (gain * np.prod(1 - analog_zeros) / np.prod(1 - analog_poles)).real
    digital_zeros = (1 + analog_zeros) / (1 - analog_zeros)
    digital_poles = (1 + analog_poles) / (1 - analog_poles)
    return signal.zpk2sos(digital_zeros, digital_poles, digital_gain)
