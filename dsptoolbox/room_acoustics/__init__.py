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

from .enums import ReverbTime, RoomAcousticsDescriptor
from .modal_analysis import (
    CMIF,
    LSCF,
    AutoRegressive,
    MatrixPencil,
    ModalModel,
    ModeIdentification,
    OrderPoles,
    StabilityCriteria,
    StabilizationOrder,
    VectorFitting,
    identify_modes,
    iter_poles,
    modal_residues,
    stabilize_poles,
)
from .room_acoustics import (
    ShoeboxRoom,
    convolve_rir_on_signal,
    descriptors,
    find_ir_start,
    generate_synthetic_rir,
    reverb_time,
)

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
    "descriptors",
    "ReverbTime",
    "RoomAcousticsDescriptor",
]
