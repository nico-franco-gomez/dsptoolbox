"""
Room Acoustics
--------------
Here are contained some functions that are related to room acoustics.

- `reverb_time()`
- `complex_mode_indicator_function()`
- `convolve_rir_on_signal()`
- `find_ir_start()`
- `generate_synthetic_rir()`
- `descriptors()`
- `ShoeboxRoom`: class for shoebox rooms. It can be passed to
  `generate_synthetic_rir`.

"""

from .enums import ReverbTime, RoomAcousticsDescriptor
from .room_acoustics import (
    ShoeboxRoom,
    complex_mode_indicator_function,
    convolve_rir_on_signal,
    descriptors,
    find_ir_start,
    generate_synthetic_rir,
    reverb_time,
)

__all__ = [
    "reverb_time",
    "complex_mode_indicator_function",
    "convolve_rir_on_signal",
    "find_ir_start",
    "generate_synthetic_rir",
    "ShoeboxRoom",
    "descriptors",
    "ReverbTime",
    "RoomAcousticsDescriptor",
]
