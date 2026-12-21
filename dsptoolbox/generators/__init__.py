"""
Generators
----------
This module contains some utility signal generators. Choose from:

- `chirp()` (linear or logarithmic sweep)
- `sync_log_chirp()` (synchronized logarithmic sweep)
- `noise()` (white, pink, red, blue, violet, grey; frequency-domain
  synthesis, peak level)
- `white_noise()`, `pink_noise()`, `red_noise()`, `blue_noise()` (filtered
  white noise with the pinking filter or its inverse, RMS level)
- `dirac()` (impulse)
- `oscillator()`

"""

from .enums import ChirpType, NoiseType, WaveForm
from .generators import (
    blue_noise,
    chirp,
    dirac,
    noise,
    oscillator,
    pink_noise,
    red_noise,
    sync_log_chirp,
    white_noise,
)

__all__ = [
    "chirp",
    "sync_log_chirp",
    "noise",
    "white_noise",
    "pink_noise",
    "red_noise",
    "blue_noise",
    "dirac",
    "oscillator",
    "NoiseType",
    "ChirpType",
    "WaveForm",
]
