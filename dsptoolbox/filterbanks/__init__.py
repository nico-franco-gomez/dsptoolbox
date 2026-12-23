"""
Filter Banks
------------
This is a collection of useful filters and filter banks.

Perfect magnitude reconstruction:

- `linkwitz_riley_crossovers()`

Perfect reconstruction:

- `reconstructing_fractional_octave_bands()`

Psychoacoustics:

- `auditory_filters_gammatone()`

Other:

- `qmf_crossover()`: Quadrature mirror filters crossover.
- `fractional_octave_bands()`: Butterworth bandpass filter bank with signal
  energy conservation.
- `weighting_filter()`: A- or C-Weighting filter.
- `complementary_fir_filter()`: Create a complementary FIR filter from a
  linear-phase FIR prototype.
- `pinking_filter()`: Get a -3 dB/octave filter.
- `matched_biquad()`: Analog-matched biquad filters.
- `get_peaking_filter_high_order()`: Design a higher-order peaking EQ filter.
- `get_lowshelf_filter_high_order()`, `get_highshelf_filter_high_order()`:
  Design higher-order shelving EQ filters.
- `gaussian_kernel()`: IIR first-order approximation of a gaussian window.
- `fractional_delay()`: IIR filter with tunable, fractional delay.
- `arma()`: IIR filter approximation of an impulse response.
- `ArmaMethod`: Method used by `arma()`.

FIR designers:

- `FirDesigner`: Base class of the two designers below.
- `PhaseLinearizer()`: Design an FIR filter that linearizes a phase spectrum.
- `GroupDelayDesigner()`: Design an FIR filter that matches a target group
  delay.

The filter structures meant for sample- or block-wise processing live in
``dsptoolbox.realtime``.

"""

from ..classes.group_delay_designer_phase_linearizer import (
    FirDesigner,
    GroupDelayDesigner,
    PhaseLinearizer,
)
from .arma import ArmaMethod, arma
from .auditory import auditory_filters_gammatone
from .crossovers import (
    linkwitz_riley_crossovers,
    qmf_crossover,
)
from .equalizers import (
    get_highshelf_filter_high_order,
    get_lowshelf_filter_high_order,
    get_peaking_filter_high_order,
    matched_biquad,
)
from .filters import (
    complementary_fir_filter,
    fractional_delay,
    gaussian_kernel,
    pinking_filter,
    weighting_filter,
)
from .fractional_octave import (
    fractional_octave_bands,
    reconstructing_fractional_octave_bands,
)

__all__ = [
    "linkwitz_riley_crossovers",
    "reconstructing_fractional_octave_bands",
    "fractional_octave_bands",
    "auditory_filters_gammatone",
    "qmf_crossover",
    "weighting_filter",
    "complementary_fir_filter",
    "pinking_filter",
    "matched_biquad",
    "get_peaking_filter_high_order",
    "get_lowshelf_filter_high_order",
    "get_highshelf_filter_high_order",
    "gaussian_kernel",
    "arma",
    "fractional_delay",
    "ArmaMethod",
    "FirDesigner",
    "PhaseLinearizer",
    "GroupDelayDesigner",
]
