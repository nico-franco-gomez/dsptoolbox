"""Analog-matched biquad equalizers."""

import numpy as np
from numpy.typing import NDArray

from ..classes import Filter
from ..standard.enums import BiquadEqType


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
