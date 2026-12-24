"""
Room Acoustics
--------------
Here are contained some functions that are related to room acoustics.

- `reverb_time()`
- `convolve_rir_on_signal()`
- `find_ir_start()`
- `generate_synthetic_rir()`
- `descriptors()`
- `ShoeboxRoom`: class for shoebox rooms. It can be passed to
  `generate_synthetic_rir`.
- `Wall`, `AbsorptionMaterial`, `WallAbsorption`: absorption of the walls of a
  room, from materials or coefficients in octave bands.
- `Directivity`, `TabulatedDirectivity`, `DirectivityPattern`, `Orientation`: directivity of sources and
  receivers.

Modal analysis:

- `identify_modes()`: modes (and residues) of a set of impulse responses (or
  complex spectra for the frequency-domain estimators) with one of the
  estimators `CMIF`, `MatrixPencil`, `LSCF` (PolyMAX), `VectorFitting` or
  `AutoRegressive`.
- `iter_poles()`: poles for every model order of a parametric estimator
  (stabilization diagram).
- `stabilize_poles()`: modes among the poles of all model orders; other criteria
  can be tried without estimating the poles again.
- `modal_residues()`: residues of given poles (least-squares frequency
  domain).
- `ModalModel`, `ModeIdentification`, `OrderPoles`, `StabilizationOrder`,
  `StabilityCriteria`: results and settings.

"""

from .absorption import AbsorptionMaterial, WallAbsorption
from .directivity import Directivity, Orientation, TabulatedDirectivity
from .energy_decay import reverb_time
from .enums import DirectivityPattern, ReverbTime, RoomAcousticsDescriptor, Wall
from .image_sources import generate_synthetic_rir
from .modal_analysis import identify_modes, iter_poles, modal_residues, stabilize_poles
from .modal_estimators import (
    CMIF,
    LSCF,
    AutoRegressive,
    MatrixPencil,
    StabilityCriteria,
    VectorFitting,
)
from .modal_model import ModalModel, ModeIdentification, OrderPoles, StabilizationOrder
from .parameters import descriptors
from .room_impulse_response import convolve_rir_on_signal, find_ir_start
from .rooms import ShoeboxRoom

__all__ = [
    "reverb_time",
    "identify_modes",
    "iter_poles",
    "modal_residues",
    "stabilize_poles",
    "CMIF",
    "MatrixPencil",
    "LSCF",
    "VectorFitting",
    "AutoRegressive",
    "StabilityCriteria",
    "ModalModel",
    "ModeIdentification",
    "OrderPoles",
    "StabilizationOrder",
    "convolve_rir_on_signal",
    "find_ir_start",
    "generate_synthetic_rir",
    "ShoeboxRoom",
    "Wall",
    "AbsorptionMaterial",
    "WallAbsorption",
    "Directivity",
    "TabulatedDirectivity",
    "DirectivityPattern",
    "Orientation",
    "descriptors",
    "ReverbTime",
    "RoomAcousticsDescriptor",
]
