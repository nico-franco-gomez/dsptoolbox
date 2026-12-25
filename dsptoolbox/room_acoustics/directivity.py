"""
Orientation and directivity of sources and receivers
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..classes import Signal
from .enums import DirectivityPattern
from .octave_bands import _MAX_BANDS, _center_frequencies, _expand_bands

_TABLE_LENGTH = 2049
"""Values over the cosine of the angle. Equal steps of the cosine are fine enough
close to the axis, since the gain of a beam is a smooth function of it."""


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


def _orientations(
    orientation: Orientation | Sequence[Orientation] | None,
) -> tuple[Orientation, ...]:
    if orientation is None:
        orientation = Orientation()
    orientations = (
        (orientation,) if isinstance(orientation, Orientation) else tuple(orientation)
    )
    assert 1 <= len(orientations) <= _MAX_BANDS, (
        f"There must be between 1 and {_MAX_BANDS} octave bands"
    )
    return orientations


class DirectivityType(ABC):
    """Base class for the directivities of sources and receivers. They are
    symmetric around the orientation, which can be different in each octave
    band."""

    orientations: tuple[Orientation, ...]

    @property
    @abstractmethod
    def number_of_bands(self) -> int:
        """Number of octave bands with their own pattern or orientation."""

    @property
    @abstractmethod
    def _is_omnidirectional(self) -> bool:
        """Whether the gain is always 1."""

    @abstractmethod
    def _gain_from_cosines(self, cosines: NDArray[np.float64]) -> NDArray[np.float64]:
        """Gains for the cosine of the angle to the orientation. The last
        dimension is the band."""

    def _orientation_vectors(self, number_of_bands: int) -> NDArray[np.float64]:
        """Unit vectors of the orientations with shape (band, xyz)."""
        vectors = np.array([o.vector for o in self.orientations])
        return _expand_bands(vectors.T, number_of_bands).T

    def _gain_table(self, number_of_bands: int) -> NDArray[np.float64]:
        """Gains with shape (cosine, band) for cosines from -1 to 1."""
        cosines = np.linspace(-1, 1, _TABLE_LENGTH)[:, None]
        return self._gain_from_cosines(np.repeat(cosines, number_of_bands, axis=1))

    @property
    def directivity_factor(self) -> NDArray[np.float64]:
        """Ratio (Q) of the squared gain on the axis to its mean over all
        directions, for each band. The critical distance grows with its square
        root."""
        gains = self._gain_table(self.number_of_bands) ** 2
        return gains[-1] / (np.trapezoid(gains, axis=0) / (len(gains) - 1))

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
        orientations = self._orientation_vectors(self.number_of_bands)
        distance = np.linalg.norm(directions, axis=-1, keepdims=True)
        return self._gain_from_cosines((directions @ orientations.T) / distance)


@dataclass(frozen=True, init=False)
class Directivity(DirectivityType):
    """First-order directivity of a source or a receiver, which can have a
    different pattern and a different orientation in each octave band. The gain
    for a sound that leaves or arrives with an angle `theta` to the orientation
    is::

        gain = p + (1 - p) * cos(theta)

    It is 1 on the axis, and negative gains invert the polarity. The coefficient
    `p` defines the pattern.

    Attributes
    ----------
    coefficients : tuple[float, ...]
        Coefficient `p` for all frequencies or for each octave band from 125 Hz.
    orientations : tuple[Orientation, ...]
        Direction with a gain of 1, for all frequencies or for each octave band.

    """

    coefficients: tuple[float, ...]
    orientations: tuple[Orientation, ...]

    def __init__(
        self,
        pattern: DirectivityPattern | float | Sequence[DirectivityPattern | float],
        orientation: Orientation | Sequence[Orientation] | None = None,
    ) -> None:
        """Directivity from a pattern and an orientation.

        Parameters
        ----------
        pattern : DirectivityPattern, float or sequence of them
            Pattern, or any custom value of the coefficient `p` between 0
            (figure-of-eight) and 1 (omnidirectional). A single one is valid for
            all frequencies. With a sequence, there is one for each octave band
            (125, 250, 500, 1000, 2000, 4000, 8000, 16000 Hz). The last one is
            also used for the higher bands.
        orientation : Orientation, sequence of them, None, optional
            Direction in which the source or the receiver points. With a
            sequence, there is one for each octave band as for `pattern`. Their
            lengths can be different. Pass None to use the default orientation
            (along x). Default: None.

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

        Cardioid that points upwards at 125 Hz and to the front above::

            directivity = Directivity(
                P.Cardioid, [Orientation(elevation_deg=90), Orientation()]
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
        object.__setattr__(self, "orientations", _orientations(orientation))

    @property
    def number_of_bands(self) -> int:
        """Number of octave bands with their own pattern or orientation."""
        return max(len(self.coefficients), len(self.orientations))

    @property
    def _is_omnidirectional(self) -> bool:
        return all(p == 1 for p in self.coefficients)

    def _gain_from_cosines(self, cosines: NDArray[np.float64]) -> NDArray[np.float64]:
        p = _expand_bands(np.array(self.coefficients), cosines.shape[-1])
        return p + (1 - p) * cosines

    @property
    def directivity_factor(self) -> NDArray[np.float64]:
        """Ratio (Q) of the squared gain on the axis to its mean over all
        directions, for each band. The critical distance grows with its square
        root."""
        p = _expand_bands(np.array(self.coefficients), self.number_of_bands)
        return 1 / (p**2 + (1 - p) ** 2 / 3)


@dataclass(frozen=True, eq=False, init=False)
class TabulatedDirectivity(DirectivityType):
    """Directivity of a source or a receiver from gains over the angle to the
    orientation, for all frequencies or for each octave band. This can be any
    model or a measurement, for instance of a loudspeaker with a beam that gets
    narrower with the frequency, which `Directivity` can not represent. The gains
    are the same all around the orientation.

    Attributes
    ----------
    angles_deg : NDArray[np.float64]
        Angles to the orientation, ascending from 0 to 180 degrees.
    gains : NDArray[np.float64]
        Linear gains with shape (angle, band).
    orientations : tuple[Orientation, ...]
        Direction of the angle 0, for all frequencies or for each octave band.

    """

    angles_deg: NDArray[np.float64]
    gains: NDArray[np.float64]
    orientations: tuple[Orientation, ...]

    def __init__(
        self,
        angles_deg: ArrayLike,
        gains: ArrayLike,
        orientation: Orientation | Sequence[Orientation] | None = None,
    ) -> None:
        """Directivity from gains over the angle.

        Parameters
        ----------
        angles_deg : ArrayLike
            Angles to the orientation between 0 and 180 degrees, ascending. The
            gain is interpolated linearly between them. Outside of their range,
            the gain of the nearest one is used.
        gains : ArrayLike
            Linear gains with shape (angle) for all frequencies, or (angle, band)
            for each octave band (125, 250, 500, 1000, 2000, 4000, 8000,
            16000 Hz). The last band is also used for the higher ones. Negative
            gains invert the polarity. They are not normalized: with a gain of 1
            on the axis, the direct sound there is that of an omnidirectional
            source.
        orientation : Orientation, sequence of them, None, optional
            Direction in which the source or the receiver points, for all
            frequencies or for each octave band. Pass None to use the default
            orientation (along x). Default: None.

        Examples
        --------
        Beam without a rear lobe that gets narrower with the frequency::

            angles_deg = np.arange(0, 181, 2)
            cardioid = (1 + np.cos(np.radians(angles_deg))) / 2
            exponents = np.array([0, 0, 0.5, 1, 2, 4, 6, 10])
            directivity = TabulatedDirectivity(
                angles_deg, cardioid[:, None] ** exponents
            )

        """
        angles = np.array(angles_deg, dtype=np.float64)
        values = np.array(gains, dtype=np.float64)
        if values.ndim == 1:
            values = values[:, None]
        assert angles.ndim == 1 and angles.size > 0, "Angles must be a vector"
        assert np.all(np.diff(angles) > 0), "Angles must be ascending"
        assert angles[0] >= 0 and angles[-1] <= 180, (
            "Angles must be between 0 and 180 degrees"
        )
        assert values.ndim == 2 and len(values) == len(angles), (
            "Gains must have the shape (angle, band)"
        )
        assert 1 <= values.shape[1] <= _MAX_BANDS, (
            f"There must be between 1 and {_MAX_BANDS} octave bands"
        )
        assert np.all(np.isfinite(values)), "Gains must be finite"
        angles.flags.writeable = False
        values.flags.writeable = False
        object.__setattr__(self, "angles_deg", angles)
        object.__setattr__(self, "gains", values)
        object.__setattr__(self, "orientations", _orientations(orientation))

    @classmethod
    def from_polar_measurement(
        cls,
        responses: Signal,
        angles_deg: ArrayLike,
        orientation: Orientation | Sequence[Orientation] | None = None,
    ) -> TabulatedDirectivity:
        """Directivity from impulse responses at several angles.

        The gains are the root of the energy in each octave band, relative to the
        angle that is the closest to the axis. They are always positive: the phase
        over the angle and interferences within a band are lost.

        Parameters
        ----------
        responses : Signal
            Impulse responses with one channel for each angle. Reflections of the
            measurement room should have been removed with a window. Bands whose
            period is longer than this window are not reliable.
        angles_deg : ArrayLike
            Angle of each channel, in any order and with any sign. The energies
            of both sides (for instance -30 and 30 degrees) are averaged.
        orientation : Orientation, sequence of them, None, optional
            Direction of the axis in the room, for all frequencies or for each
            octave band. Pass None to use the default orientation (along x).
            Default: None.

        Returns
        -------
        TabulatedDirectivity

        """
        angles = np.abs((np.asarray(angles_deg, dtype=np.float64) + 180) % 360 - 180)
        assert angles.shape == (responses.number_of_channels,), (
            "There must be one angle for each channel"
        )
        fs_hz = responses.sampling_rate_hz
        # At least some bins for the lowest band
        length = max(responses.length_samples, fs_hz // 10)
        energy = np.abs(np.fft.rfft(responses.time_data, length, axis=0)) ** 2
        f = np.fft.rfftfreq(length, 1 / fs_hz)
        center_hz = _center_frequencies(_MAX_BANDS)
        center_hz = center_hz[center_hz < fs_hz / 2]
        bands = np.array(
            [
                np.sum(energy[(f >= c / 2**0.5) & (f < c * 2**0.5)], axis=0)
                for c in center_hz
            ]
        )
        # Both sides together
        sides, index = np.unique(np.round(angles, 6), return_inverse=True)
        mean = np.array([bands[:, index == k].mean(axis=1) for k in range(len(sides))])
        assert np.all(mean[0] > 0), "There is no energy on the axis"
        return cls(sides, np.sqrt(mean / mean[0]), orientation)

    @property
    def number_of_bands(self) -> int:
        """Number of octave bands with their own gains or orientation."""
        return max(self.gains.shape[1], len(self.orientations))

    @property
    def _is_omnidirectional(self) -> bool:
        return bool(np.all(self.gains == 1))

    def _gain_from_cosines(self, cosines: NDArray[np.float64]) -> NDArray[np.float64]:
        angles = np.degrees(np.arccos(np.clip(cosines, -1, 1)))
        gains = _expand_bands(self.gains, cosines.shape[-1])
        output = np.empty_like(angles)
        for band in range(cosines.shape[-1]):
            output[..., band] = np.interp(
                angles[..., band], self.angles_deg, gains[:, band]
            )
        return output


def _gain_tables(
    directivities: Sequence[DirectivityType], number_of_bands: int
) -> NDArray[np.float64]:
    """Gains with shape (directivity, cosine, band)."""
    return np.array([d._gain_table(number_of_bands) for d in directivities])
