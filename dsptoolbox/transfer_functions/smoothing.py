"""
Smoothing of complex spectra
"""

import numpy as np

from ..classes import ImpulseResponse, Spectrum
from ..standard.enums import Window, WindowType
from ._backend import _complex_smoothing_backend
from .enums import SmoothingDomain


def complex_smoothing(
    ir: ImpulseResponse,
    octave_fraction: float,
    smoothing_domain: SmoothingDomain,
    window: WindowType = Window.Hann,
) -> Spectrum:
    """Complex smoothing of an impulse response using logarithmic spacing given
    in octaves. This is done according to [1].

    Parameters
    ----------
    ir : ImpulseResponse
        Impulse response to apply smoothing to.
    octave_fraction : float
        Width of smoothing range in fraction of octaves.
    smoothing_domain : SmoothingDomain
        Domain to use during the smoothing step.
    window : WindowType
        Type of window to use.

    Returns
    -------
    Spectrum

    References
    ----------
    - [1]: GENERALIZED FRACTIONAL OCTAVE SMOOTHING OF  AUDIO / ACOUSTIC
      RESPONSES. PANAGIOTIS D. HATZIANTONIOU AND JOHN N. MOURJOPOULOS.

    """
    assert octave_fraction > 0.0, "Octave fraction must be greater than 0"
    f, sp = ir.get_spectrum()
    sp = sp.astype(sp.dtype, order="C")

    # Get a window prototype - mapping to logarithmic space is done through
    # interpolation
    window_values = window(3000, True).astype(np.float64, order="C")
    output_sp = np.zeros_like(sp, order="C")

    match smoothing_domain:
        case SmoothingDomain.RealImaginary:
            output_sp = _complex_smoothing_backend(
                octave_fraction, sp, output_sp, f, window_values
            )
        case SmoothingDomain.MagnitudePhase:
            sp = np.abs(sp) + 1j * np.unwrap(np.angle(sp), axis=0)
            output_sp = _complex_smoothing_backend(
                octave_fraction, sp, output_sp, f, window_values
            )
            output_sp = np.real(output_sp) * np.exp(1j * np.imag(output_sp))
        case SmoothingDomain.PowerPhase:
            sp = np.abs(sp) ** 2.0 + 1j * np.unwrap(np.angle(sp), axis=0)
            output_sp = _complex_smoothing_backend(
                octave_fraction, sp, output_sp, f, window_values
            )
            output_sp = np.real(output_sp) ** 0.5 * np.exp(1j * np.imag(output_sp))
        case SmoothingDomain.Power:
            sp_modified = (np.abs(sp) ** 2.0).astype(np.complex128)
            output_sp = _complex_smoothing_backend(
                octave_fraction, sp_modified, output_sp, f, window_values
            )
            output_sp = np.real(output_sp) ** 0.5 * np.exp(1j * np.angle(sp))
        case SmoothingDomain.Magnitude:
            sp_modified = np.abs(sp).astype(np.complex128)
            output_sp = _complex_smoothing_backend(
                octave_fraction, sp_modified, output_sp, f, window_values
            )
            output_sp = np.real(output_sp) * np.exp(1j * np.angle(sp))
        case SmoothingDomain.EquivalentComplex:
            # Apply complex smoothing
            output_sp = _complex_smoothing_backend(
                octave_fraction, sp, output_sp, f, window_values
            )

            # Apply power smoothing
            output2 = np.zeros_like(output_sp)
            output2 = _complex_smoothing_backend(
                octave_fraction,
                (np.abs(sp) ** 2.0).astype(np.complex128, order="C"),
                output2,
                f,
                window_values,
            )

            # Combine power with phase of complex smoothing
            output_sp = np.real(output2) ** 0.5 * np.exp(1j * np.angle(output_sp))
        case _:
            raise ValueError("Invalid smoothing domain")
    return Spectrum(f, output_sp)
