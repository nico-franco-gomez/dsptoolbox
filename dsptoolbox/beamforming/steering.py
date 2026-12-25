"""
Steering vectors
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from .enums import SteeringVectorType
from .geometry import Grid, MicArray


class SteeringVector:
    """This class hosts the main equation to be used for the steering
    vector.

    """

    # ======== Constructor ====================================================
    def __init__(
        self, formulation: SteeringVectorType = SteeringVectorType.TrueLocation
    ) -> None:
        """Initializes the SteeringVector using the passed formulation.

        Parameters
        ----------
        formulation : SteeringVectorType, optional
            Steering vector formulation to use. Default: TrueLocation.

        Methods
        -------
        - `get_vector()`: computes and returns steering vector for the passed
          frequencies, grid points and mic coordinates.

        References
        ----------
        - Sarradj, Ennes. (2012). Three-Dimensional Acoustic Source Mapping
          with Different Beamforming Steering Vector Formulations. Advances in
          Acoustics and Vibration. 2012. 10.1155/2012/292695.

        """
        match formulation:
            case SteeringVectorType.Classic:
                self.get_vector = classic_steering
            case SteeringVectorType.Inverse:
                self.get_vector = inverse_steering
            case SteeringVectorType.TruePower:
                self.get_vector = true_power_steering
            case SteeringVectorType.TrueLocation:
                self.get_vector = true_location_steering
            case _:
                raise ValueError(
                    "Incorrect formulation. Use either classic, inverse, "
                    + "true power or true location"
                )


def classic_steering(
    wave_number: NDArray[np.float64], grid: Grid, mic: MicArray
) -> NDArray[np.float64]:
    """Classic formulation for steering vector (formulation 1 in reference
    paper).

    Parameters
    ----------
    wave_number : float, array-like
        Wave number `k=omega/c` that represents frequency or frequency vector.
    grid : `Grid`
        Grid to be used for steering vector.
    mic : `MicArray`
        Microphone Array object.

    Returns
    -------
    steering_vector : NDArray[np.float64]
        Complex steering vector with shape (frequency, nmics, ngrid).

    References
    ----------
    - Sarradj, Ennes. (2012). Three-Dimensional Acoustic Source Mapping
      with Different Beamforming Steering Vector Formulations. Advances in
      Acoustics and Vibration. 2012. 10.1155/2012/292695.

    """
    wave_number = np.atleast_1d(wave_number)
    assert wave_number.ndim == 1, "Wave number should be a 1D-array"
    # Number of mics and grid points
    N = mic.number_of_points

    # rt0 with shape (ngrid)
    rt0 = grid.get_distances_to_point(mic.array_center_coordinates)

    # rti matrix with shape (nmic, ngrid)
    rti = grid.get_distances_to_point(mic.coordinates).T
    # Transpose because output is always (grid, other points)

    return (
        1
        / N
        * np.exp(
            -1j
            * wave_number[:, np.newaxis, np.newaxis]
            * (rti[np.newaxis, :, :] - rt0[np.newaxis, np.newaxis, :])
        )
    )


def inverse_steering(
    wave_number: NDArray[np.float64], grid: Grid, mic: MicArray
) -> NDArray[np.float64]:
    """Inverse formulation for steering vector (formulation 2 in reference
    paper).

    Parameters
    ----------
    wave_number : float, array-like
        Wave number `k=omega/c` that represents frequency or frequency vector.
    grid : `Grid`
        Grid to be used for steering vector.
    mic : `MicArray`
        Microphone Array object.

    Returns
    -------
    steering_vector : NDArray[np.float64]
        Complex steering vector with shape (frequency, nmics, ngrid).

    References
    ----------
    - Sarradj, Ennes. (2012). Three-Dimensional Acoustic Source Mapping
      with Different Beamforming Steering Vector Formulations. Advances in
      Acoustics and Vibration. 2012. 10.1155/2012/292695.

    """
    wave_number = np.atleast_1d(wave_number)
    assert wave_number.ndim == 1, "Wave number should be a 1D-array"
    # Number of mics and grid points
    N = mic.number_of_points

    # rt0 with shape (ngrid)
    rt0 = grid.get_distances_to_point(mic.array_center_coordinates)

    # rti matrix with shape (nmic, ngrid)
    rti = grid.get_distances_to_point(mic.coordinates).T

    # Formulate vector
    return (
        rti[np.newaxis, :, :]
        / N
        / rt0[np.newaxis, np.newaxis, :]
        * np.exp(
            -1j
            * wave_number[:, np.newaxis, np.newaxis]
            * (rti[np.newaxis, :, :] - rt0[np.newaxis, np.newaxis, :])
        )
    )


def true_power_steering(
    wave_number: NDArray[np.float64], grid: Grid, mic: MicArray
) -> NDArray[np.complex128]:
    """Formulation for true power steering vector (formulation 3 in reference
    paper).

    Parameters
    ----------
    wave_number : float, array-like
        Wave number `k=omega/c` that represents frequency or frequency vector.
    grid : `Grid`
        Grid to be used for steering vector.
    mic : `MicArray`
        Microphone Array object.

    Returns
    -------
    steering_vector : NDArray[np.complex128]
        Complex steering vector with shape (frequency, nmics, ngrid).

    References
    ----------
    - Sarradj, Ennes. (2012). Three-Dimensional Acoustic Source Mapping
      with Different Beamforming Steering Vector Formulations. Advances in
      Acoustics and Vibration. 2012. 10.1155/2012/292695.

    """
    wave_number = np.atleast_1d(wave_number)
    assert wave_number.ndim == 1, "Wave number should be a 1D-array"

    # rt0 with shape (ngrid)
    rt0 = grid.get_distances_to_point(mic.array_center_coordinates)

    # rti matrix with shape (nmic, ngrid)
    rti = grid.get_distances_to_point(mic.coordinates).T

    # rtj vector with shape (ngrid)
    rtj = np.sum(1 / mic.get_distances_to_point(grid.coordinates) ** 2, axis=0)

    # Formulate vector
    return (
        1
        / rt0[np.newaxis, np.newaxis, :]
        / rti[np.newaxis, :, :]
        / rtj[np.newaxis, np.newaxis, :]
        * np.exp(
            -1j
            * wave_number[:, np.newaxis, np.newaxis]
            * (rti[np.newaxis, :, :] - rt0[np.newaxis, np.newaxis, :])
        )
    )


def true_location_steering(
    wave_number: NDArray[np.float64], grid: Grid, mic: MicArray
) -> NDArray[np.float64]:
    """Formulation for true location steering vector (formulation 4 in
    reference paper).

    Parameters
    ----------
    wave_number : float, array-like
        Wave number `k=omega/c` that represents frequency or frequency vector.
    grid : `Grid`
        Grid to be used for steering vector.
    mic : `MicArray`
        Microphone Array object.

    Returns
    -------
    steering_vector : NDArray[np.float64]
        Complex steering vector with shape (frequency, ngrid, nmics).

    References
    ----------
    - Sarradj, Ennes. (2012). Three-Dimensional Acoustic Source Mapping
      with Different Beamforming Steering Vector Formulations. Advances in
      Acoustics and Vibration. 2012. 10.1155/2012/292695.

    """
    wave_number = np.atleast_1d(wave_number)
    assert wave_number.ndim == 1, "Wave number should be a 1D-array"
    # Number of mics and grid points
    N = mic.number_of_points

    # rt0 with shape (ngrid)
    rt0 = grid.get_distances_to_point(mic.array_center_coordinates)

    # rti matrix with shape (nmic, ngrid)
    rti = grid.get_distances_to_point(mic.coordinates).T

    # rtj vector with shape (ngrid)
    rtj = N * np.sum(1 / mic.get_distances_to_point(grid.coordinates) ** 2, axis=0)

    return (
        1
        / rti[np.newaxis, :, :]
        / np.sqrt(rtj[np.newaxis, np.newaxis, :])
        * np.exp(
            -1j
            * wave_number[:, np.newaxis, np.newaxis]
            * (rti[np.newaxis, :, :] - rt0[np.newaxis, np.newaxis, :])
        )
    )
