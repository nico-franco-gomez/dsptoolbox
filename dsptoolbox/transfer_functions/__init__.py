"""
Transfer functions
------------------
In this module there are functions used to obtain, modify or analyze
transfer functions (TF)/impulse responses (IR).

Acquire TF/IR from signals:

- `spectral_deconvolve()` (direct deconvolution)
- `compute_transfer_function()` (using welch's method for estimating auto- and
  cross correlation spectra from measurements of stochastic signals)

Modify TF/IR:

- `window_ir()` (Windows a TF in time domain)
- `apply_tukey_like_window()` (Windows a TF in time domain)
- `min_phase_ir()` (returns a minimum-phase version of the IR)
- `combine_ir_with_dirac()` (combines an IR with a time-aligned dirac impulse)
- `average_irs()` (averages all channels into a single IR)
- `trim_ir()` (trims the IR pruning it from noise samples before and after the
  impulse)

Generate TF/IR from magnitude spectrum:

- `min_phase_from_mag()` (generate an IR with minimum phase from a
  magnitude spectrum using the discrete hilbert transform)
- `lin_phase_from_mag()` (generate an IR with linear phase from a
  magnitude spectrum)

Analyze TF/IR:

- `group_delay()`
- `minimum_group_delay()`
- `excess_group_delay()`
- `minimum_phase()`
- `window_frequency_dependent()` (obtain a spectrum with a frequency-dependent
  window)
- `find_ir_latency()`
- `harmonics_from_chirp_ir()`
- `harmonic_distortion_analysis()`
- `complex_smoothing()`

"""

from .conversion import combine_ir_with_dirac, filter_to_ir, ir_to_filter
from .enums import (
    DiracNormalization,
    FirPhaseMode,
    SmoothingDomain,
    TransferFunctionType,
)
from .harmonic_distortion import harmonic_distortion_analysis, harmonics_from_chirp_ir
from .measurement import average_irs, compute_transfer_function, spectral_deconvolve
from .phase import (
    excess_group_delay,
    group_delay,
    lin_phase_from_mag,
    min_phase_from_mag,
    min_phase_ir,
    minimum_group_delay,
    minimum_phase,
)
from .smoothing import complex_smoothing
from .windowing import (
    find_ir_latency,
    trim_ir,
    window_centered_ir,
    window_frequency_dependent,
    window_ir,
    window_ir_tukey,
)

__all__ = [
    "spectral_deconvolve",
    "window_ir",
    "window_ir_tukey",
    "compute_transfer_function",
    "average_irs",
    "min_phase_from_mag",
    "lin_phase_from_mag",
    "min_phase_ir",
    "group_delay",
    "minimum_group_delay",
    "excess_group_delay",
    "minimum_phase",
    "window_frequency_dependent",
    "ir_to_filter",
    "filter_to_ir",
    "combine_ir_with_dirac",
    "window_centered_ir",
    "find_ir_latency",
    "harmonics_from_chirp_ir",
    "harmonic_distortion_analysis",
    "trim_ir",
    "complex_smoothing",
    "TransferFunctionType",
    "SmoothingDomain",
    "FirPhaseMode",
    "DiracNormalization",
]
