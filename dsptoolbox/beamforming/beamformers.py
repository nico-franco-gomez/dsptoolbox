"""
Beamformers in the frequency and time domain
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import simpson

from ..classes import Signal
from ..helpers.gain_and_level import from_db
from ..helpers.other import (
    _get_fractional_octave_bandwidth,
    _pad_trim,
    find_nearest_points_index_in_vector,
)
from ..plots._style import _get_pyplot
from .geometry import Grid, MicArray
from .steering import SteeringVector

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


def _clean_sc_deconvolve(
    map: NDArray[np.float64],
    csm: NDArray[np.float64],
    h: NDArray[np.float64],
    h_H: NDArray[np.float64],
    maximum_iterations: int,
    remove_diagonal_csm: bool,
    safety_factor: float,
) -> NDArray[np.float64]:
    """Computes and returns the degraded csm.

    Parameters
    ----------
    map : NDArray[np.float64]
        Initial beamforming map to be deconvolved for a single frequency
        with shape (point).
    csm : NDArray[np.float64]
        Cross-spectral matrix for a single frequency with shape (mic, mic).
    h : NDArray[np.float64]
        Steering vector for a single frequency with shape (mic, grid point).
    h_H : NDArray[np.float64]
        Steering vector (hermitian transposed) for a single frequency with
        shape (grid point, mic).
    maximum_iterations : int
        Maximum number of iterations to deconvolve.
    remove_diagonal_csm : bool
        When `True`, the main diagonal of the csm is removed in each
        computation.
    safety_factor : float
        Also called loop gain, the safety factor dampens the result from
        each iteration. Should be between 0 and 1.

    Returns
    -------
    NDArray[np.float64]
        Deconvolved beamforming map.

    References
    ----------
    - [1]: Sijtsma P. CLEAN Based on Spatial Source Coherence. International
      Journal of Aeroacoustics. 2007;6(4):357-374.
      doi:10.1260/147547207783359459.

    """
    # CSM without diagonal
    D = csm

    # Save last CSM to check stopping criterion given in [1]
    D = np.append(D[None, ...] * 2, D[None, ...], axis=0)

    second_map = np.zeros_like(map)

    # Deconvolve
    for _ in range(maximum_iterations):
        # Find maximum in map
        maximum_power_ind = np.argmax(map)
        maximum_power = map[maximum_power_ind]

        # Store maximum value
        second_map[maximum_power_ind] += maximum_power * safety_factor

        # Stopping criterion
        if np.linalg.norm(D[1, :, :], ord=1) >= np.linalg.norm(D[0, :, :], ord=1):
            break

        # Alternatively...
        # powers[itr] = maximum_power.real
        # if np.all(maximum_power > powers[itr-3:itr-1]):
        #     break

        # Steering vector to maximum point
        w_max = h[:, maximum_power_ind]
        h_ = w_max.copy()

        # For saving computations later in loop
        w_max_squared = w_max.conjugate() * w_max
        D_ = D[1, :, :] @ w_max / maximum_power

        # Computation of G, according to [1], only a couple iterations
        # are needed; following acoular, 20 are used here
        for _ in range(20):
            H = h_.conjugate() * h_
            h_ = (D_ + H * w_max) / np.sqrt(1 + H @ w_max_squared)

        G = np.outer(h_, h_.conjugate()) * maximum_power

        if remove_diagonal_csm:
            np.fill_diagonal(G, 0)

        # Clean all grid points in one matrix operation.
        projected = h_H @ G
        map -= np.sum(projected * h.T, axis=1).real * safety_factor

        # Swap degraded CSM
        temp = D[1, :, :].copy()
        D[1, :, :] = D[1, :, :] - safety_factor * G
        D[0, :, :] = temp

    return second_map


class BaseBeamformer:
    """Base class for a beamformer."""

    def __init__(
        self,
        multi_channel_signal: Signal,
        mic_array: MicArray,
        c: float = 343.0,
    ) -> None:
        """Base constructor for Beamformer.

        Parameters
        ----------
        multi_channel_signal : `Signal`
            Signal with multiple channels. It is assumed that the channel order
            matches the order in the MicArray object.
        mic_array : `MicArray`
            Microphone array object containing microphone positions.
        c : float, optional
            Speed of sound in m/s. Default: 343.

        """
        assert isinstance(multi_channel_signal, Signal), (
            "Multi-channel signal must be of type Signal"
        )
        assert type(mic_array) is MicArray, "mic_array should be of type MicArray"
        assert c > 0, "Speed of sound should be bigger than 0"
        assert multi_channel_signal.number_of_channels == mic_array.number_of_points, (
            "Number of channels in signal and microphone array do not match"
        )
        self.signal = multi_channel_signal
        self.mics = mic_array
        self.c = c
        self.beamformer_type = "Base"

    # ======== Prints and plots ===============================================
    def plot_setting(self) -> tuple[Figure, Axes]:
        """Plots spatial setting of microphones and grid.

        Returns
        -------
        fig : `matplotlib.figure.Figure`
            Figure.
        ax : `matplotlib.axes.Axes`
            Axes.

        """
        from mpl_toolkits.mplot3d import Axes3D

        fig, ax = _get_pyplot().subplots(
            1, 1, figsize=(8, 5), subplot_kw={"projection": "3d"}
        )
        assert isinstance(ax, Axes3D)
        ax.scatter(
            self.mics.coordinates[:, 0],
            self.mics.coordinates[:, 1],
            self.mics.coordinates[:, 2],
        )
        if hasattr(self, "grid"):
            if self.grid is not None:
                ax.scatter(
                    self.grid.coordinates[:, 0],
                    self.grid.coordinates[:, 1],
                    self.grid.coordinates[:, 2],
                )
        ax.scatter(
            self.mics.array_center_coordinates[0],
            self.mics.array_center_coordinates[1],
            self.mics.array_center_coordinates[2],
            c="xkcd:dark green",
        )
        ax.set_xlabel("$x$ / m")
        ax.set_ylabel("$y$ / m")
        ax.set_zlabel("$z$ / m")
        ax.legend(["Mic Array", "Grid", "Center Mic"])
        return fig, ax

    # ======== Helpers ========================================================
    def get_frequency_range_from_he(self, range_he: list | None = None) -> list:
        """Takes in frequency range in He (Helmholtz number) and returns it
        in Hz. This is done by taking the array's aperture and speed of
        sound as inputs.

        Parameters
        ----------
        range_he : array-like, optional
            Range in He (Helmholtz number [1]). Default: [4, 10].

        Returns
        -------
        frequency_range_hz : list
            Frequency range in Hz.

        """
        range_he = [4, 10] if range_he is None else range_he
        assert len(range_he) == 2, "Range in He should have length two"
        return [self.mics.he_to_hz(i, self.c) for i in range_he]

    def show_info(self) -> None:
        """Helper for creating a string containing metadata."""
        txt = f"""Beamformer: {self.beamformer_type}"""
        txt = "\n" + txt + "\n" + "-" * len(txt) + "\n"
        txt += f"""Aperture: {self.mics.aperture}\n"""
        txt += f"""Min mic distance: {self.mics.min_distance}\n"""
        txt += f"""Recommended f range: {self.mics.get_maximum_frequency_range()}\n"""
        txt += f"""Number of mics: {self.mics.number_of_points}\n"""
        if hasattr(self, "grid"):
            if self.grid is not None:
                txt += f"""Number of grid points: {self.grid.number_of_points}\n"""
        print(txt)


class BeamformerGridded(BaseBeamformer):
    """Base class for beamformers that use a grid."""

    def __init__(
        self,
        multi_channel_signal: Signal,
        mic_array: MicArray,
        grid: Grid,
        steering_vector: SteeringVector,
        c: float = 343.0,
    ) -> None:
        """Constructor for beamformer with grid and steering vector.

        Parameters
        ----------
        multi_channel_signal : `Signal`
            Signal with multiple channels. It is assumed that the channel order
            matches the order in the MicArray object.
        mic_array : `MicArray`
            Microphone array object containing microphone positions.
        grid : `Grid`
            Grid object with the information about the points to be sampled.
        steering_vector : `SteeringVector`
            Steering vector to be used for the beamforming.
        c : float, optional
            Speed of sound in m/s. Default: 343.

        Methods
        -------
        - `set_csm_parameters()`: passes all necessary parameters to configure
          the cross-spectral matrix acquired via the multi-channel signal
          object.
        - `get_beamformer_map()`: computes a map using all passed parameters.

        """
        super().__init__(multi_channel_signal, mic_array, c)
        assert type(steering_vector) is SteeringVector, (
            "steering_vector should be of type SteeringVector"
        )
        assert issubclass(type(grid), Grid), "grid should be a Grid object"
        self.grid = grid
        self.st_vec = steering_vector
        self._steering_vector_cache: (
            tuple[tuple[object, ...], NDArray[np.complex128]] | None
        ) = None

    @staticmethod
    def _array_cache_key(array: NDArray) -> tuple[tuple[int, ...], str, bytes]:
        array = np.asarray(array)
        return array.shape, array.dtype.str, array.tobytes()

    def _get_steering_vector(
        self, wave_numbers: NDArray[np.float64]
    ) -> NDArray[np.complex128]:
        steering_method = self.st_vec.get_vector
        steering_key = (
            id(self.st_vec),
            getattr(steering_method, "__func__", steering_method),
            self._array_cache_key(wave_numbers),
            self._array_cache_key(self.grid.coordinates),
            self._array_cache_key(self.mics.coordinates),
        )
        if (
            self._steering_vector_cache is not None
            and self._steering_vector_cache[0] == steering_key
        ):
            return self._steering_vector_cache[1]

        steering_vector = steering_method(wave_numbers, grid=self.grid, mic=self.mics)
        self._steering_vector_cache = (steering_key, steering_vector)
        return steering_vector

    def delete_cache(self) -> None:
        """Delete the cached steering vector."""
        self._steering_vector_cache = None


class BeamformerDASFrequency(BeamformerGridded):
    """This is the base class for beamforming in frequency-domain."""

    beamformer_type = "Delay-and-sum (Frequency)"

    # ======== Get beamforming map ============================================
    def get_beamformer_map(
        self,
        center_frequency_hz: float,
        octave_fraction: int = 3,
        remove_csm_diagonal: bool = True,
    ) -> NDArray[np.float64]:
        """Run delay-and-sum beamforming in the given frequency range.

        Parameters
        ----------
        center_frequency_hz : float
            Center frequency for which to compute map.
        octave_fraction : int, optional
            Fractional octave bandwidth for computing the map. For instance,
            8 means 1/8-octave bandwidth. Default: 3.
        remove_csm_diagonal : bool, optional
            When `True`, the diagonal of the cross-spectral matrix is removed.
            Default: `True`.

        Returns
        -------
        map : NDArray[np.float64]
            Beamforming map

        """
        self.center_frequency_hz = center_frequency_hz
        self.octave_fraction = octave_fraction
        self.f_range_hz = _get_fractional_octave_bandwidth(
            self.center_frequency_hz, self.octave_fraction
        )

        f, csm = self.signal.get_csm()
        if remove_csm_diagonal:
            # Account for energy loss
            csm *= self.signal.number_of_channels / (self.signal.number_of_channels - 1)
            for i in range(len(f)):
                np.fill_diagonal(csm[i, :, :], 0)

        # Frequency selection, wave numbers and steering vector
        ids = find_nearest_points_index_in_vector(self.f_range_hz, f)
        id1, id2 = ids[0], ids[1]
        # In case of only one frequency bin
        if id1 == id2:
            id2 += 1
        f = f[id1:id2]
        csm = csm[id1:id2]
        number_frequency_bins = id2 - id1
        wave_numbers = f * np.pi * 2 / self.c
        h = self._get_steering_vector(wave_numbers)
        h_H = np.swapaxes(h, 1, 2).conjugate()
        self.f_range_hz = np.array([f[0], f[-1]])

        map = np.einsum("fgm,fmn,fng->gf", h_H, csm, h, optimize=True).real

        # Unphysical values for removed diagonal of CSM
        if remove_csm_diagonal:
            map[map < 0] = 0

        # Integrate over all frequencies
        if number_frequency_bins > 1:
            map = simpson(map, dx=f[1] - f[0], axis=1)
        else:
            map = map.squeeze()
        self.map = self.grid.reconstruct_map_shape(map)
        return self.map.copy()


class BeamformerCleanSC(BeamformerGridded):
    """This class performs beamforming using the CLEAN-SC method presented in
    [1].

    References
    ----------
    - [1]: Sijtsma P. CLEAN Based on Spatial Source Coherence. International
      Journal of Aeroacoustics. 2007;6(4):357-374.
      doi: 10.1260/147547207783359459.

    """

    beamformer_type = "CleanSC"

    def get_beamformer_map(
        self,
        center_frequency_hz: float,
        octave_fraction: int = 3,
        maximum_iterations: int | None = None,
        safety_factor: float = 0.5,
        remove_csm_diagonal: bool = False,
    ) -> NDArray[np.float64]:
        """Returns a deconvolved beaforming map.

        Parameters
        ----------
        center_frequency_hz : float
            Center frequency for which to compute map.
        octave_fraction : int, optional
            Fractional octave bandwidth for computing the map. For instance,
            8 means 1/8-octave bandwidth. Default: 3.
        maximum_iterations : int, optional
            Set a maximum number of iterations for acquiring the degraded CSM.
            If `None` is passed, the double of the number of microphones is
            taken as the maximum iteration number. The stopping criterion
            given in [1] is always checked. Default: `None`.
        safety_factor : float, optional
            Also called loop gain, the safety factor dampens the result from
            each iteration during deconvolution. Should be between 0 and 1.
            See [1] for more details. Default: 0.5.
        remove_csm_diagonal : bool, optional
            When `True`, the main diagonal of the CSM is removed for a cleaner
            map (source powers might be wrongly estimated). Default: `False`.

        Returns
        -------
        map : NDArray[np.float64]
            Beamformer map.

        References
        ----------
        - [1]: Sijtsma P. CLEAN Based on Spatial Source Coherence.
          International Journal of Aeroacoustics. 2007;6(4):357-374.
          doi: 10.1260/147547207783359459.

        """
        if maximum_iterations is None:
            # Set maximum iterations to twice the number of channels
            maximum_iterations = self.signal.number_of_channels * 2
        else:
            assert maximum_iterations > 0, "Number of iterations must be positive"
        assert safety_factor > 0 and safety_factor <= 1, (
            f"{safety_factor} is not valid. The safety factor (loop gain) "
            + "should be in ]0, 1]"
        )

        self.center_frequency_hz = center_frequency_hz
        self.octave_fraction = octave_fraction
        self.f_range_hz = _get_fractional_octave_bandwidth(
            self.center_frequency_hz, self.octave_fraction
        )

        f, csm = self.signal.get_csm()

        # Frequency selection, wave numbers and steering vector
        ids = find_nearest_points_index_in_vector(self.f_range_hz, f)
        id1, id2 = ids[0], ids[1]
        # In case of only one frequency bin
        if id1 == id2:
            id2 += 1
        f = f[id1:id2]
        csm = csm[id1:id2]
        number_frequency_bins = id2 - id1

        # Steering vector
        wave_numbers = f * np.pi * 2 / self.c
        h = self._get_steering_vector(wave_numbers)
        h_H = np.swapaxes(h, 1, 2).conjugate()
        self.f_range_hz = np.array([f[0], f[-1]])

        # Remove diagonal CSM
        if remove_csm_diagonal:
            for find in range(len(f)):
                np.fill_diagonal(csm[find, :, :], 0)

        map = np.einsum("fgm,fmn,fng->gf", h_H, csm, h, optimize=True).real
        for find in range(len(f)):
            map[:, find] = _clean_sc_deconvolve(
                map[:, find],
                csm[find, :, :],
                h[find, :, :],
                h_H[find, :, :],
                maximum_iterations,
                remove_csm_diagonal,
                safety_factor,
            ).real

        # Integrate over all frequencies
        if number_frequency_bins > 1:
            map = simpson(map, dx=f[1] - f[0], axis=1)
        else:
            map = map.squeeze()
        self.map = self.grid.reconstruct_map_shape(map)
        return self.map.copy()


class BeamformerOrthogonal(BeamformerGridded):
    """This class performs orthogonal beamforming using the method presented in
    [1].

    References
    ----------
    - [1]: Ennes Sarradj, A fast signal subspace approach for the determination
      of absolute levels from phased microphone array measurements, Journal of
      Sound and Vibration, Volume 329, Issue 9, 2010, Pages 1553-1569,
      ISSN 0022-460X, https://doi.org/10.1016/j.jsv.2009.11.009.

    """

    beamformer_type = "Orthogonal (Grid)"

    def get_beamformer_map(
        self,
        center_frequency_hz: float,
        octave_fraction: int = 3,
        number_eigenvalues: int | None = None,
    ) -> NDArray[np.float64]:
        """Returns a beaforming map created with orthogonal beamforming.

        Parameters
        ----------
        center_frequency_hz : float
            Center frequency for which to compute map.
        octave_fraction : int, optional
            Fractional octave bandwidth for computing the map. For instance,
            8 means 1/8-octave bandwidth. Default: 3.
        number_eigenvalues : int, optional
            Set a number of eigenvalues to be regarded. Pass `None` to use at
            least half of what is possible (number of microphones).
            Default: `None`.

        Returns
        -------
        map : NDArray[np.float64]
            Beamformer map.

        References
        ----------
        - [1]: Ennes Sarradj, A fast signal subspace approach for the
          determination of absolute levels from phased microphone array
          measurements, Journal of Sound and Vibration, Volume 329, Issue 9,
          2010, Pages 1553-1569, ISSN 0022-460X,
          https://doi.org/10.1016/j.jsv.2009.11.009.

        """
        self.center_frequency_hz = center_frequency_hz
        self.octave_fraction = octave_fraction
        self.f_range_hz = _get_fractional_octave_bandwidth(
            self.center_frequency_hz, self.octave_fraction
        )

        if number_eigenvalues is None:
            number_eigenvalues = self.signal.number_of_channels // 2
        else:
            assert number_eigenvalues <= self.signal.number_of_channels, (
                "Number of eigenvalues cannot be more than number of " + "microphones"
            )
            assert number_eigenvalues > 0, (
                "At least one eigenvalue of the CSM must be regarded"
            )

        f, csm = self.signal.get_csm()

        # Frequency selection, wave numbers and steering vector
        ids = find_nearest_points_index_in_vector(self.f_range_hz, f)
        id1, id2 = ids[0], ids[1]
        # In case of only one frequency bin
        if id1 == id2:
            id2 += 1
        f = f[id1:id2]
        csm = csm[id1:id2]
        number_frequency_bins = id2 - id1
        wave_numbers = f * np.pi * 2 / self.c
        h = self._get_steering_vector(wave_numbers)
        self.f_range_hz = np.array([f[0], f[-1]])

        eig_map = np.zeros(
            (
                number_eigenvalues,
                self.grid.number_of_points,
                number_frequency_bins,
            )
        )
        map = np.zeros((self.grid.number_of_points, number_frequency_bins))

        for find in range(len(f)):
            # Spectral decomposition - eigenvalues are given in ascending order
            w, v = np.linalg.eigh(csm[find, :, :])
            for eig in range(number_eigenvalues):
                # Generate whole map
                product = h[find, :, :].conjugate().T @ v[:, -eig - 1]
                eig_map[eig, :, find] = np.abs(product) ** 2.0
                # Find largest value
                source_ind = np.argmax(eig_map[eig, :, find])
                # Scale by eigenvalue and pass to final map
                map[source_ind, find] = eig_map[eig, source_ind, find] * w[-eig - 1]

        # Integrate over all frequencies
        if number_frequency_bins > 1:
            map = simpson(map, dx=f[1] - f[0], axis=1)
        else:
            map = map.squeeze()
        self.map = self.grid.reconstruct_map_shape(map)
        return self.map.copy()


class BeamformerFunctional(BeamformerGridded):
    """This class performs functional beamforming using the method presented in
    [1].

    References
    ----------
    - [1]: Dougherty, Robert. (2014). Functional Beamforming.

    """

    beamformer_type = "Functional"

    def get_beamformer_map(
        self,
        center_frequency_hz: float,
        octave_fraction: int = 3,
        gamma: float = 10,
    ) -> NDArray[np.float64]:
        """Returns a beaforming map created with functional beamforming.

        Parameters
        ----------
        center_frequency_hz : float
            Center frequency for which to compute map.
        octave_fraction : int, optional
            Fractional octave bandwidth for computing the map. For instance,
            8 means 1/8-octave bandwidth. Default: 3.
        gamma : float, optional
            Set a gamma value as the power of the CSM. Default: 10.

        Returns
        -------
        map : NDArray[np.float64]
            Beamformer map.

        References
        ----------
        - [1]: Dougherty, Robert. (2014). Functional Beamforming.

        """
        self.center_frequency_hz = center_frequency_hz
        self.octave_fraction = octave_fraction
        self.f_range_hz = _get_fractional_octave_bandwidth(
            self.center_frequency_hz, self.octave_fraction
        )

        f, csm = self.signal.get_csm()

        # Frequency selection, wave numbers and steering vector
        ids = find_nearest_points_index_in_vector(self.f_range_hz, f)
        id1, id2 = ids[0], ids[1]
        # In case of only one frequency bin
        if id1 == id2:
            id2 += 1
        f = f[id1:id2]
        csm = csm[id1:id2]
        number_frequency_bins = id2 - id1
        wave_numbers = f * np.pi * 2 / self.c

        # Generate steering vectors
        h = self._get_steering_vector(wave_numbers)
        h_H = np.swapaxes(h, 1, 2).conjugate()
        self.f_range_hz = np.array([f[0], f[-1]])

        map = np.zeros((self.grid.number_of_points, number_frequency_bins))

        for find in range(len(f)):
            # SVD
            u, s, vh = np.linalg.svd(csm[find, :, :])
            s = np.diag(s ** (1 / gamma))
            # New CSM
            csm_ = np.linalg.multi_dot([u, s, vh])
            quadratic_form = np.einsum(
                "gm,mn,ng->g", h_H[find], csm_, h[find], optimize=True
            ).real
            steering_normalization = np.einsum(
                "gm,mg->g", h_H[find], h[find], optimize=True
            ).real
            map[:, find] = (
                quadratic_form / steering_normalization
            ) ** gamma * steering_normalization

        # Integrate over all frequencies
        if number_frequency_bins > 1:
            map = simpson(map, dx=f[1] - f[0], axis=1)
        else:
            map = map.squeeze()
        self.map = self.grid.reconstruct_map_shape(map)
        return self.map.copy()


class BeamformerMVDR(BeamformerGridded):
    """This class performs minimum variance distortionless response (MVDR)
    beamforming using the method presented in [1]. This formulation is
    also referred to as Capon beamformer.

    References
    ----------
    - [1]: J. Capon, "High-resolution frequency-wavenumber spectrum analysis,"
      in Proceedings of the IEEE, vol. 57, no. 8, pp. 1408-1418, Aug. 1969,
      doi: 10.1109/PROC.1969.7278.

    """

    beamformer_type = "MVDR"

    def get_beamformer_map(
        self,
        center_frequency_hz: float,
        octave_fraction: int = 3,
        diagonal_loading_db: float | None = 10.0,
    ) -> NDArray[np.float64]:
        """Returns a beaforming map created with MVDR beamforming.

        Parameters
        ----------
        center_frequency_hz : float
            Center frequency for which to compute map.
        octave_fraction : int, optional
            Fractional octave bandwidth for computing the map. For instance,
            8 means 1/8-octave bandwidth. Default: 3.
        diagonal_loading_db : float, None, optional
            Level of the diagonal loading applied to the cross-spectral matrix
            before its inversion, in dB relative to the mean sensor power of
            each frequency bin. Larger values mean less regularization. It
            makes the inversion robust against an ill-conditioned matrix, at
            the cost of resolution. Pass `None` to invert the matrix as it is.
            Default: 10.

        Returns
        -------
        map : NDArray[np.float64]
            Beamformer map.

        References
        ----------
        - [1]: J. Capon, "High-resolution frequency-wavenumber spectrum
          analysis," in Proceedings of the IEEE, vol. 57, no. 8,
          pp. 1408-1418, Aug. 1969, doi: 10.1109/PROC.1969.7278.
        - [2]: B. D. Carlson, "Covariance matrix estimation errors and
          diagonal loading in adaptive arrays," in IEEE Transactions on
          Aerospace and Electronic Systems, vol. 24, no. 4, pp. 397-401,
          Jul. 1988, doi: 10.1109/7.7181.

        """
        self.center_frequency_hz = center_frequency_hz
        self.octave_fraction = octave_fraction
        self.f_range_hz = _get_fractional_octave_bandwidth(
            self.center_frequency_hz, self.octave_fraction
        )

        f, csm = self.signal.get_csm()

        # Frequency selection, wave numbers and steering vector
        ids = find_nearest_points_index_in_vector(self.f_range_hz, f)
        id1, id2 = ids[0], ids[1]
        # In case of only one frequency bin
        if id1 == id2:
            id2 += 1
        f = f[id1:id2]
        csm = csm[id1:id2]
        number_frequency_bins = id2 - id1
        wave_numbers = f * np.pi * 2 / self.c

        # Generate steering vectors
        h = self._get_steering_vector(wave_numbers)
        h_H = np.swapaxes(h, 1, 2).conjugate()
        self.f_range_hz = np.array([f[0], f[-1]])

        if diagonal_loading_db is not None:
            mean_sensor_power = (
                np.trace(csm, axis1=1, axis2=2).real / csm.shape[-1]
            ) * from_db(-diagonal_loading_db, False)
            csm = csm + mean_sensor_power[:, None, None] * np.eye(csm.shape[-1])

        map = (
            1.0
            / np.einsum(
                "fgm,fmn,fng->gf", h_H, np.linalg.inv(csm), h, optimize=True
            ).real
        )

        # Integrate over all frequencies
        if number_frequency_bins > 1:
            map = simpson(map, dx=f[1] - f[0], axis=1)
        else:
            map = map.squeeze()
        self.map = self.grid.reconstruct_map_shape(map)
        return self.map.copy()


class BeamformerDASTime(BaseBeamformer):
    """Conventional delay-and-sum beamformer in time-domain."""

    def __init__(
        self,
        multi_channel_signal: Signal,
        mic_array: MicArray,
        grid: Grid,
        c: float = 343.0,
    ) -> None:
        """Constructor for the traditional Delay-and-sum beamforming approach
        in time domain.

        Parameters
        ----------
        multi_channel_signal : `Signal`
            Signal with multiple channels. It is assumed that the channel order
            matches the order in the MicArray object.
        mic_array : `MicArray`
            Microphone array object containing microphone positions.
        grid : `Grid`
            Grid object with the information about the points to be sampled.
        c : float, optional
            Speed of sound in m/s. Default: 343.

        """
        super().__init__(multi_channel_signal, mic_array, c)
        assert issubclass(type(grid), Grid), "grid should be a Grid object"
        self.grid = grid
        self.beamformer_type = "Delay-and-sum (Time)"

    def get_beamformer_output(self, fractional_delay: bool = True) -> Signal:
        """Triggers the computation for beamforming in time domain.

        Parameters
        ----------
        fractional_delay : bool, optional
            When True, fractional delay is applied to the beamformer output. This
            increases the quality of the output at the expense of a considerably longer
            computation time. Default: True.

        Returns
        -------
        out_sig : `Signal`
            Output signal focused to the points of the grid.

        """
        # Start Signal from one channel
        out_sig = self.signal.get_channels(0)

        # Get maximal distance in order to delay all signals to that
        ds = self.mics.get_distances_to_point(self.grid.coordinates)
        min_distance: float = float(np.min(ds))
        r0: float = float(np.max(ds))

        # Get longest delay in order to pad all signals accordingly
        longest_delay_samples = (
            (r0 - min_distance) / self.c * self.signal.sampling_rate_hz
        )
        longest_delay_samples = int(longest_delay_samples + 2)
        total_length_samples = out_sig.time_data.shape[0] + longest_delay_samples
        out_sig = out_sig.pad_trim(total_length_samples)

        output_time_data = np.zeros((total_length_samples, self.grid.number_of_points))
        channels = [
            self.signal.get_channels(im) for im in range(self.mics.number_of_points)
        ]

        # Start computation for each grid point
        for ig in range(self.grid.number_of_points):
            delays_s = (r0 - ds[:, ig]) / self.c
            # Accumulator
            new_time_data = np.zeros((total_length_samples, 1))
            for im in range(self.mics.number_of_points):
                channel = channels[im]
                ntd = (
                    channel.fractional_delay(delays_s[im])
                    if fractional_delay
                    else channel.delay(
                        int(delays_s[im] * channel.sampling_rate_hz + 0.5)
                    )
                ).time_data * ds[im, ig]
                new_time_data += _pad_trim(ntd, total_length_samples)
            new_time_data /= self.mics.number_of_points
            output_time_data[:, ig] = new_time_data[:, 0]
        return out_sig.copy_with_new_time_data(output_time_data)
