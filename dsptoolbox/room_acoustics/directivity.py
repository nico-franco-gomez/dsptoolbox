"""
Orientation and directivity of sources and receivers
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from .enums import DirectivityPattern
from .octave_bands import _MAX_BANDS


@dataclass(frozen=True)
class Orientation:
    """Direction in which a source or a receiver points.

    Attributes
    ----------
    azimuth_deg : float
        Angle in the horizontal plane in degrees: 0 points along x and 90
        along y. Default: 0.
    elevation_deg : float
        Angle above the horizontal plane in degrees: 90 points upwards (along
        z) and -90 downwards. Default: 0.

    """

    azimuth_deg: float = 0.0
    elevation_deg: float = 0.0

    def __post_init__(self) -> None:
        assert -90 <= self.elevation_deg <= 90, (
            "Elevation must be between -90 and 90 degrees"
        )

    @classmethod
    def from_vector(cls, vector: ArrayLike) -> Orientation:
        """Orientation along a vector (x, y, z) of any length.

        Parameters
        ----------
        vector : ArrayLike
            Vector with the components x, y and z.

        Returns
        -------
        Orientation

        """
        x, y, z = np.asarray(vector, dtype=np.float64)
        assert x != 0 or y != 0 or z != 0, "The vector has no direction"
        return cls(
            float(np.rad2deg(np.arctan2(y, x))),
            float(np.rad2deg(np.arctan2(z, np.hypot(x, y)))),
        )

    @classmethod
    def towards(cls, position_m: ArrayLike, target_m: ArrayLike) -> Orientation:
        """Orientation from a position to a target, e.g., of a loudspeaker
        towards the listener.

        Parameters
        ----------
        position_m : ArrayLike
            Position (x, y, z) of the source or the receiver.
        target_m : ArrayLike
            Position (x, y, z) to which it should point.

        Returns
        -------
        Orientation

        """
        return cls.from_vector(
            np.asarray(target_m, dtype=np.float64)
            - np.asarray(position_m, dtype=np.float64)
        )

    @property
    def vector(self) -> NDArray[np.float64]:
        """Unit vector (x, y, z)."""
        azimuth, elevation = np.deg2rad([self.azimuth_deg, self.elevation_deg])
        return np.array(
            [
                np.cos(elevation) * np.cos(azimuth),
                np.cos(elevation) * np.sin(azimuth),
                np.sin(elevation),
            ]
        )


@dataclass(frozen=True, init=False)
class Directivity:
    """First-order directivity of a source or a receiver. The gain for a sound
    that leaves or arrives with an angle `theta` to the orientation is::

        gain = p + (1 - p) * cos(theta)

    It is 1 on the axis, and negative gains invert the polarity. The coefficient
    `p` defines the pattern and can be different for each octave band.

    Attributes
    ----------
    coefficients : tuple[float, ...]
        Coefficient `p` for all frequencies or for each octave band from 125 Hz.
    orientation : Orientation
        Direction with a gain of 1.

    """

    coefficients: tuple[float, ...]
    orientation: Orientation

    def __init__(
        self,
        pattern: DirectivityPattern | float | Sequence[DirectivityPattern | float],
        orientation: Orientation | None = None,
    ) -> None:
        """Directivity from a pattern and an orientation.

        Parameters
        ----------
        pattern : DirectivityPattern, float or sequence of them
            Pattern, or any custom value of the coefficient `p` between 0
            (figure-of-eight) and 1 (omnidirectional). A single one is valid for all frequencies. With
            a sequence, there is one for each octave band (125, 250, 500, 1000,
            2000, 4000, 8000, 16000 Hz). The last one is also used for the
            higher bands.
        orientation : Orientation, None, optional
            Direction in which the source or the receiver points. Pass None to
            use the default orientation (along x). Default: None.

        Examples
        --------
        A pattern between omnidirectional and subcardioid::

            directivity = Directivity(0.85, Orientation(azimuth_deg=30))

        A loudspeaker that is omnidirectional at low frequencies and points to
        the listener::

            P = DirectivityPattern
            directivity = Directivity(
                [P.Omnidirectional, P.Omnidirectional, 0.85, P.Subcardioid, 0.6],
                Orientation.towards(source_position, receiver_position),
            )

        """
        patterns = list(pattern) if isinstance(pattern, Iterable) else [pattern]
        coefficients = tuple(
            float(p.coefficient if isinstance(p, DirectivityPattern) else p)
            for p in patterns
        )
        assert 1 <= len(coefficients) <= _MAX_BANDS, (
            f"There must be between 1 and {_MAX_BANDS} octave bands"
        )
        assert all(0 <= p <= 1 for p in coefficients), (
            "Coefficients of the directivity must be between 0 and 1"
        )
        object.__setattr__(self, "coefficients", coefficients)
        object.__setattr__(self, "orientation", orientation or Orientation())

    @property
    def number_of_bands(self) -> int:
        return len(self.coefficients)

    @property
    def directivity_factor(self) -> NDArray[np.float64]:
        """Ratio (Q) of the squared gain on the axis to its mean over all
        directions, for each band. The critical distance grows with its square
        root."""
        p = np.array(self.coefficients)
        return 1 / (p**2 + (1 - p) ** 2 / 3)

    @property
    def directivity_index_db(self) -> NDArray[np.float64]:
        """Directivity factor in dB for each band."""
        return 10 * np.log10(self.directivity_factor)

    def get_gain(self, directions: ArrayLike) -> NDArray[np.float64]:
        """Gain for sound that leaves a source, or arrives at a receiver, in
        some directions.

        Parameters
        ----------
        directions : ArrayLike
            Vectors that point away from the source or the receiver, with shape
            (..., 3). Their length is not relevant.

        Returns
        -------
        NDArray[np.float64]
            Linear gains with shape (..., band).

        """
        directions = np.asarray(directions, dtype=np.float64)
        cosine = (directions @ self.orientation.vector) / np.linalg.norm(
            directions, axis=-1
        )
        p = np.array(self.coefficients)
        return p + (1 - p) * cosine[..., None]
