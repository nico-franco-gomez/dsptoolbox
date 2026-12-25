from enum import Enum, auto


class ReverbTime(Enum):
    """Types of computation of the reverberation time:

    - Adaptive: adapts the computation to the best linear fit of energy decay.
    - EDT: Early decay time.

    """

    Adaptive = auto()
    T20 = auto()
    T30 = auto()
    T60 = auto()
    EDT = auto()


class RoomAcousticsDescriptor(Enum):
    """Descriptors:

    - D50: Definition. It takes values between [0, 1] and should
      correlate (positively) with speech intelligibility.
    - C80: Clarity. It is a value in dB. The higher, the more energy
      arrives in the early part of the RIR compared to the later part.
    - BassRatio: It exposes the ratio of reverberation times
      of the lower-frequency octave bands (125, 250) to the higher ones
      (500, 1000). T20 is always used.
    - CenterTime: It is the first-order moment RIR's energy.

    """

    D50 = auto()
    C80 = auto()
    BassRatio = auto()
    CenterTime = auto()


class Wall(Enum):
    """Walls of a `ShoeboxRoom`, which starts at the origin of the
    coordinates:

    - West and East: at the start and at the end of x.
    - South and North: at the start and at the end of y.
    - Floor and Ceiling: at the start and at the end of z.

    """

    West = 0
    East = 1
    South = 2
    North = 3
    Floor = 4
    Ceiling = 5

    @property
    def axis(self) -> int:
        """Axis perpendicular to the wall (0: x, 1: y, 2: z)."""
        return self.value // 2


class DirectivityPattern(Enum):
    """First-order patterns for a `Directivity`, with the gain
    `p + (1 - p) * cos(theta)`. The value is the coefficient `p`:

    - Omnidirectional: 1.
    - Subcardioid: 0.75. The gain at the back is -6 dB.
    - Cardioid: 0.5. No sound at the back.
    - Supercardioid: 0.366. Highest ratio of the energy from the front to the
      one from the back.
    - Hypercardioid: 0.25. Highest directivity index (6 dB).
    - FigureOfEight: 0. No sound at the sides, inverted polarity at the back.

    """

    Omnidirectional = 1.0
    Subcardioid = 0.75
    Cardioid = 0.5
    Supercardioid = (3**0.5 - 1) / 2
    Hypercardioid = 0.25
    FigureOfEight = 0.0

    @property
    def coefficient(self) -> float:
        """Coefficient `p`, the omnidirectional part."""
        return self.value
