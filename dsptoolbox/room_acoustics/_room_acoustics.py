"""
Low-level methods for room acoustics
"""

from typing import Literal, overload
from warnings import warn

import numpy as np
from numpy.typing import NDArray

from ..helpers.gain_and_level import from_db, to_db
from ..helpers.other import _fit_line, _pearson_r_growing
from ..plots import general_plot
from ..tools import time_smoothing
from ..transfer_functions._transfer_functions import _trim_ir
from .enums import ReverbTime


@overload
def _reverb(
    h: NDArray[np.float64],
    fs_hz: int,
    mode: ReverbTime,
    ir_start: int | None,
    return_ir_start: Literal[False],
    automatic_trimming: bool,
) -> tuple[float, float]: ...


@overload
def _reverb(
    h: NDArray[np.float64],
    fs_hz: int,
    mode: ReverbTime,
    ir_start: int | None,
    return_ir_start: Literal[True],
    automatic_trimming: bool,
) -> tuple[float, float, int]: ...


def _reverb(
    h: NDArray[np.float64],
    fs_hz: int,
    mode: ReverbTime,
    ir_start: int | None,
    return_ir_start: bool,
    automatic_trimming: bool,
) -> tuple[float, float] | tuple[float, float, int | None]:
    """Computes reverberation time of signal.

    Parameters
    ----------
    h : NDArray[np.float64]
        Time series.
    fs_hz : int
        Sampling rate in Hz.
    mode : ReverbTime
        Parameter for the reverberation time.
    ir_start : int
        When not `None`, the index is used as the start of the impulse
        response.
    return_ir_start : bool
        When `True`, it returns not only reverberation time but also the
        index of the sample with the start of the impulse response.
    automatic_trimming : bool
        When `True`, signal's power is trimmed to the first point falling below
        a threshold before computing the energy decay curve.

    Returns
    -------
    float
        Reverberation time in seconds.
    int
        Index of the start of the RIR. Only returned when
        `return_ir_start = True`.

    References
    ----------
    Regarding start of RIR: ISO 3382-1:2009-10, Acoustics - Measurement of
    the reverberation time of rooms with reference to other
    acoustical parameters. pp. 22.

    """
    edc = _compute_energy_decay_curve(h, automatic_trimming, fs_hz)
    time_vector = np.arange(len(edc), dtype=np.float64) / fs_hz

    # Reverb
    if mode == ReverbTime.Adaptive:
        time, corr = _obtain_optimal_reverb_time(time_vector, edc)
        if return_ir_start:
            return time, corr, ir_start
        return time, corr

    if mode == ReverbTime.T20:
        p, corr = _get_polynomial_coeffs_from_edc(time_vector, edc, -5, -25)
    elif mode == ReverbTime.T30:
        p, corr = _get_polynomial_coeffs_from_edc(time_vector, edc, -5, -35)
    elif mode == ReverbTime.T60:
        p, corr = _get_polynomial_coeffs_from_edc(time_vector, edc, -5, -65)
    elif mode == ReverbTime.EDT:
        p, corr = _get_polynomial_coeffs_from_edc(time_vector, edc, 0, -10)
    else:
        raise ValueError("Supported modes are only T20, T30, T60 and EDT")

    factor = 60 if mode != ReverbTime.EDT else 10

    if return_ir_start:
        return (factor / np.abs(p[0])), corr, ir_start
    return factor / np.abs(p[0]), corr


def _find_ir_start(ir: NDArray[np.float64], threshold_dbfs: float = -20) -> int:
    """Find start of an IR using a threshold. Done for 1D-arrays.

    Parameters
    ----------
    ir : NDArray[np.float64]
        IR as a 1D-array.
    threshold_dbfs : float, optional
        Threshold that should be surpassed at the start of the IR in dB
        relative to peak. Default: -20.

    Returns
    -------
    int
        Index of the start of the IR. It is the sample before the given
        threshold is surpassed for the first time.

    """
    ir_abs = np.abs(ir)
    start_ir = int(np.argmax(ir_abs))

    # -20 dB distance from peak value according to ISO 3382-1:2009-10
    threshold = ir_abs[start_ir] * from_db(-np.abs(threshold_dbfs), True)

    peak_index = start_ir
    for start_ir in range(peak_index, -1, -1):
        if ir_abs[start_ir] < threshold:
            break
    return start_ir


def _complex_mode_identification(
    spectra: NDArray[np.complex128],
) -> NDArray[np.float64]:
    """Complex mode indicator function (CMIF) from the frequency response
    function matrix, see [1].

    At every frequency, the singular value decomposition of the FRF matrix
    H(omega) with shape (outputs, inputs) is computed. The CMIF curves are the
    squared singular values (eigenvalues of H^H H), sorted in descending
    order.

    Parameters
    ----------
    spectra : NDArray[np.complex128]
        Complex spectra with shape (frequency, output) for a single input or
        (frequency, output, input) for multiple inputs.

    Returns
    -------
    cmif : NDArray[np.float64]
        CMIF with shape (frequency, min(outputs, inputs)). Column 0 is the
        largest (primary) curve.

    Notes
    -----
    - For a single input (or a single output), there is only one non-zero
      singular value and the CMIF reduces to the sum of squared magnitudes
      over all responses.

    References
    ----------
    - [1]: R. J. Allemang, D. L. Brown. A complete review of the complex mode
      indicator function (CMIF) with applications. ISMA 2006.
      http://papers.vibetech.com/Paper17-CMIF.pdf

    """
    if spectra.ndim == 1:
        spectra = spectra[:, None, None]
    elif spectra.ndim == 2:
        spectra = spectra[..., None]
    assert spectra.ndim == 3, (
        "Spectra must have shape (frequency, output) or (frequency, output, input)"
    )
    # Batched SVD over the frequency axis, singular values in descending order
    s = np.linalg.svd(spectra, compute_uv=False)
    return s**2


try:
    import numba as nb

    @nb.njit(parallel=True, cache=True, fastmath=False, nogil=True)
    def _generate_rir_numba_backend(
        reflection_vectors: NDArray[np.float64],
        source_terms: NDArray[np.float64],
        room_dim: NDArray[np.float64],
        beta_1: NDArray[np.float64],
        beta_2_powers: NDArray[np.float64],
        sr: float,
        partial_rir: NDArray[np.float64],
        u_vectors: NDArray[np.int64],
    ) -> None:
        for reflection_index in nb.prange(reflection_vectors.shape[0]):
            thread_index = nb.get_thread_id()
            sample_indices: NDArray[np.int64] = np.empty(8, dtype=np.int64)
            contributions: NDArray[np.float64] = np.empty(8, dtype=np.float64)
            for image_index in range(8):
                distance_squared = 0.0
                for coordinate in range(3):
                    delta = (
                        source_terms[image_index, coordinate]
                        + 2.0
                        * reflection_vectors[reflection_index, coordinate]
                        * room_dim[coordinate]
                    )
                    distance_squared += delta * delta
                distance = np.sqrt(distance_squared)
                sample_indices[image_index] = int(distance * sr / 343.0 + 0.5)
                damping = beta_2_powers[reflection_index]
                for coordinate in range(3):
                    damping *= beta_1[coordinate] ** abs(
                        reflection_vectors[reflection_index, coordinate]
                        - u_vectors[image_index, coordinate]
                    )
                contributions[image_index] = damping / (4.0 * np.pi * distance)

            for image_index in range(8):
                is_last_duplicate = True
                for later_image in range(image_index + 1, 8):
                    if sample_indices[later_image] == sample_indices[image_index]:
                        is_last_duplicate = False
                        break
                if is_last_duplicate:
                    partial_rir[thread_index, sample_indices[image_index]] += (
                        contributions[image_index]
                    )

except ModuleNotFoundError:
    nb = None
    _generate_rir_numba_backend = None


def _generate_rir(
    room_dim: NDArray[np.float64],
    alpha: float | NDArray[np.float64],
    s_pos: NDArray[np.float64],
    r_pos: NDArray[np.float64],
    rt: float,
    mo: int | None,
    sr: int,
) -> NDArray[np.float64]:
    """Generate RIR using image source model according to Brinkmann, et al.

    Parameters
    ----------
    room_dim : NDArray[np.float64]
        Room dimensions in meters.
    alpha : float or NDArray[np.float64]
        Mean absorption coefficient of the room or array with the absorption
        coefficient for each wall (length 6. Ordered as north, south, east,
        west, floor, ceiling).
    s_pos : NDArray[np.float64]
        Source position.
    r_pos : NDArray[np.float64]
        Receiver position.
    rt : float
        Desired reverberation time to achieve in RIR.
    mo : int
        Maximum order of reflections.
    sr : int
        Sampling rate in Hz.

    Returns
    -------
    rir : NDArray[np.float64]
        Time vector of the RIR.

    References
    ----------
    - Brinkmann, Fabian & Erbes, Vera & Weinzierl, Stefan. (2018). Extending
      the closed form image source model for source directivity.

    """
    # Beta coefficient for all walls
    beta = np.atleast_1d(np.sqrt(1 - alpha))
    if len(beta) == 1:
        beta_1 = np.ones(3) * beta
        beta_2 = np.ones(3) * beta
    elif len(beta) == 6:
        beta_1 = np.array([beta[1], beta[3], beta[4]])  # South  # West  # Floor
        beta_2 = np.array([beta[0], beta[2], beta[5]])  # North  # East  # Ceiling
    else:
        raise ValueError("Wrong length for absorption coefficients")

    # Speed of sound
    c = 343
    # Estimated maximum order for computation based on reverberation time
    t_max = rt * 1.1
    l_max = c * t_max / 2 / room_dim
    limit = int(np.ceil(np.sqrt(l_max @ l_max)))
    if mo is not None:
        limit = min(limit, mo)

    # Vectorized computation of nested sums U (Eq. 2)
    u_vectors = np.array(
        [
            [0, 0, 0],
            [0, 0, 1],
            [0, 1, 0],
            [1, 0, 0],
            [0, 1, 1],
            [1, 0, 1],
            [1, 1, 0],
            [1, 1, 1],
        ]
    )

    # Precompute terms that do not depend on the reflection cell. Processing
    # the cells in batches keeps the temporary distance arrays bounded.
    source_terms = (1 - 2 * u_vectors) * s_pos - r_pos

    # The order is the same in all directions, so the images along the longest
    # side can arrive long after `t_max`: the vector must reach to the farthest
    # one. (The numba backend does not check its bounds)
    max_distance = np.linalg.norm(
        np.max(np.abs(source_terms), axis=0) + 2 * limit * room_dim
    )
    rir_vec = np.zeros(int(max_distance * sr / c + 0.5) + 1)

    reflection_vectors = np.stack(
        np.meshgrid(
            np.arange(-limit, limit + 1),
            np.arange(-limit, limit + 1),
            np.arange(-limit, limit + 1),
            indexing="ij",
        ),
        axis=-1,
    ).reshape(-1, 3)
    beta_2_powers = np.prod(beta_2 ** np.abs(reflection_vectors), axis=1)

    if _generate_rir_numba_backend is not None:
        partial_rir = np.zeros((nb.get_num_threads(), len(rir_vec)), dtype=np.float64)
        _generate_rir_numba_backend(
            reflection_vectors.astype(np.float64),
            source_terms,
            room_dim,
            beta_1,
            beta_2_powers,
            float(sr),
            partial_rir,
            u_vectors,
        )
        return np.sum(partial_rir, axis=0)

    batch_size = 8192
    # Core computation (Eq. 1)
    for start in range(0, len(reflection_vectors), batch_size):
        stop = start + batch_size
        lvec = reflection_vectors[start:stop]
        distances = np.sqrt(
            np.sum(
                (source_terms[None, :, :] + 2 * lvec[:, None, :] * room_dim) ** 2,
                axis=-1,
            )
        )
        sample_indices = (distances * sr / c + 0.5).astype(int)
        damping = np.prod(
            beta_1 ** np.abs(lvec[:, None, :] - u_vectors[None, :, :]),
            axis=-1,
        )
        damping *= beta_2_powers[start:stop, None]
        keep = np.ones(sample_indices.shape, dtype=bool)
        for image_index in range(1, sample_indices.shape[1]):
            keep[:, :image_index] &= (
                sample_indices[:, :image_index] != sample_indices[:, image_index, None]
            )
        np.add.at(
            rir_vec,
            sample_indices[keep],
            (damping / (4 * np.pi * distances))[keep],
        )
    return rir_vec


class Room:
    """This class contains a room with its parameters and metadata."""

    def __init__(
        self,
        volume_m3: float,
        area_m2: float,
        t60_s: float | None = None,
        absorption_coefficient: float | None = None,
    ) -> None:
        """Constructor for a generic Room. The passed reverberation time
        is checked for the volume and area.

        Parameters
        ----------
        volume_m3 : float
            Room volume in cubic meters.
        area_m2 : float
            Room area in square meters.
        t60_s : float, optional
            Reverberation time T60 in seconds. Pass `None` to define it from
            a mean absorption coefficient. Default: `None`.
        absorption_coefficient : float, optional
            Mean absorption coefficient for the room. It should be between 0
            and 1. Pass `None` to compute automatically from the reverberation
            time. Default: `None`.

        Attributes
        ----------
        - volume, area, t60_s (reverberation time in seconds),
          schroeders_frequency (in Hz), critical_distance_m (in meters, for an
          omnidirectional source).

        """
        assert area_m2 > 0, "Room surface area has to be positive"
        self.volume = volume_m3
        self.area = area_m2

        if t60_s is None:
            assert absorption_coefficient is not None, (
                "Absorption coefficient should not be None"
            )
            assert absorption_coefficient > 0 and absorption_coefficient <= 1, (
                "Absorption coefficient should be ]0, 1]"
            )
            self.absorption_coefficient = absorption_coefficient
            self.t60_s = 0.161 * self.volume / self.area / self.absorption_coefficient
        if absorption_coefficient is None:
            assert t60_s is not None, "T60 should not be None"
            absorption_coefficient = 0.161 * self.volume / self.area / t60_s
            assert absorption_coefficient > 0 and absorption_coefficient <= 1, (
                "Given reverberation time is not valid. Absorption "
                + "coefficient should be ]0, 1] and not "
                + f"{absorption_coefficient}"
            )
            self.t60_s = t60_s
            self.absorption_coefficient = absorption_coefficient

        # Derived values
        self.schroeders_frequency = 2000 * np.sqrt(self.t60_s / self.volume)

        # Critical distance
        self.critical_distance_m = 0.057 * np.sqrt(self.volume / self.t60_s)

    # ============== Properties ===============================================
    @property
    def volume(self) -> float:
        return self.__volume

    @volume.setter
    def volume(self, new_volume: float) -> None:
        assert new_volume > 0, "Room volume has to be positive"
        self.__volume = new_volume

    @property
    def area(self) -> float:
        return self.__area

    @area.setter
    def area(self, new_area: float) -> None:
        assert new_area > 0, "Room volume has to be positive"
        self.__area = new_area

    def modal_density(
        self, f_hz: float | NDArray[np.float64], c: float = 343
    ) -> float | NDArray[np.float64]:
        """Compute and return the modal density for a given cut-off frequency
        and speed of sound.

        Parameters
        ----------
        f_hz : float or NDArray[np.float64]
            Frequency or array of frequencies.
        c : float, optional
            Speed of sound in m/s. Default: 343.

        Returns
        -------
        float or NDArray[np.float64]
            Modal density.

        """
        return (
            4 * np.pi * f_hz**2 * self.volume / c**3
            + np.pi * f_hz * self.area / 2 / c**2
        )


class ShoeboxRoom(Room):
    """Class for a shoebox room."""

    def __init__(
        self,
        dimensions_m: NDArray[np.float64],
        t60_s: float | None = None,
        absorption_coefficient: float | None = None,
    ) -> None:
        """Constructor for a shoebox-type room.

        Parameters
        ----------
        dimensions_m : array-like
            Dimensions in meters. It should be a vector containing x, y and z
            dimensions. It is assumed that the room starts at the origin
            and a right-hand cartesian system is used.
        t60_s : float, optional
            Reverberation time T60 in seconds. Pass `None` to compute it
            through the absorption coefficient using Sabine's formula.
            Default: `None`.
        absorption_coefficient : float, optional
            Mean absorption coefficient for the room. Here it is frequency-
            and wall-independent. Pass `None` to compute it from the passed
            reverberation time using Sabine's formula. An assertion error is
            raised if the computed value for the absorption coefficient is
            larger than 1. Default: `None`.

        Attributes
        ----------
        - General: volume, area.
        - Acoustics: t60_s (reverberation time in seconds),
          absorption_coefficient (mean absorption, frequency- and
          wall-independent), schroeders_frequency (in Hz), critical_distance_m
          (for an omnidirectional source), mixing_time_s
          (mixing time in seconds), modes_hz.

        Methods
        -------
        - check_if_in_room, get_mixing_time, get_room_modes,
          get_analytical_transfer_function.

        """
        dimensions_m = np.asarray(np.atleast_1d(np.squeeze(dimensions_m)), dtype=float)
        assert len(dimensions_m) == 3, (
            "Dimensions for a shoebox room should have length 3 (x, y, z)"
        )
        assert np.all(dimensions_m > 0), "Room dimensions must be positive"
        self.dimensions_m = dimensions_m
        volume = np.prod(dimensions_m)
        area = np.roll(dimensions_m, 1) @ dimensions_m * 2
        super().__init__(float(volume), float(area), t60_s, absorption_coefficient)

    def check_if_in_room(self, coordinates_m: NDArray[np.float64]) -> bool:
        """Checks if a given point is inside the room.

        Parameters
        ----------
        coordinates_m : array-like
            Coordinates of point in meters. It is assumed that the order is
            x, y, z.

        Returns
        -------
        bool
            `True` if point is in the room, `False` otherwise.

        """
        coordinates_m = np.squeeze(coordinates_m)
        return bool(np.all(coordinates_m <= self.dimensions_m))

    def get_mixing_time(
        self,
        use_physical_model: bool = False,
        n_reflections: int = 400,
        c: float = 343.0,
    ) -> float:
        """Computes and returns mixing time defined as the time where early
        reflections end and late reflections start. For this, two options are
        implemented: either a perceptual estimation presented in [1]
        (eq. 13) or a physical model that takes into account the reflections
        density after which the late reverberant tail of the IR starts
        (corresponds to eq.1 in [1]).

        The result will be saved in the `mixing_time_s` object's property.

        Parameters
        ----------
        use_physical_model : bool, optional
            When `True`, the physical model is used instead of the perceptual
            estimation. Default: `False`.
        n_reflections : int, optional
            Necessary only for the physical model. This is the reflections
            density that is reached when the late reverberation starts.
            Default: 400.
        c : float, optional
            Necessary only for the physical model. Speed of sound.
            Default: 343.

        Returns
        -------
        mixing_time_s : float
            Mixing time in seconds.

        References
        ----------
        - [1]: Lindau A.; Kosanke, L.; Weinzierl S. (2012): "Perceptual
          evaluation of model- and signalbased predictors of the mixing time
          in binaural room impulse responses", In: J. Audio Eng. Soc. 60
          (11), pp. 887-898.

        """
        if use_physical_model:
            assert n_reflections > 0, "n_reflections must be positive"
            mixing_time_s = np.sqrt(n_reflections * self.volume / (4 * np.pi * c**3))
        else:
            mixing_time_s = (np.sqrt(self.volume) * 0.58 + 21.2) * 1e-3
        self.mixing_time_s = mixing_time_s
        return self.mixing_time_s

    def get_room_modes(
        self, max_order: int = 6, c: float = 343.0
    ) -> NDArray[np.float64]:
        """Computes and returns room modes for a shoebox room assuming
        hard reflecting walls.

        The result is returned and saved in the `modes_hz` property of this
        ShoeboxRoom.

        Parameters
        ----------
        max_order : int, optional
            Maximum mode order to compute. Default: 6.
        c : float, optional
            Speed of sound in meters/seconds. Default: 343.

        Returns
        -------
        modes : NDArray[np.float64]
            Array containing the frequencies of the room modes as well as
            their characteristics (orders in each room dimension. This is
            necessary to know if it is an axial, a tangential or oblique mode).
            Its shape is (mode frequency, order x, order y, order z).

        """
        max_order += 1
        modes = np.zeros((max_order**3, 4))
        counter = 0

        max_order_loop = np.arange(max_order)
        for nx in max_order_loop:
            for ny in max_order_loop:
                for nz in max_order_loop:
                    freq = (
                        c
                        / 2
                        * np.sqrt(
                            (nx / self.dimensions_m[0]) ** 2
                            + (ny / self.dimensions_m[1]) ** 2
                            + (nz / self.dimensions_m[2]) ** 2
                        )
                    )
                    modes[counter, :] = np.array([freq, nx, ny, nz])
                    counter += 1
        modes = modes[1:]  # Prune first (trivial) entry
        self.modes_hz = modes[modes[:, 0].argsort()]
        return self.modes_hz

    def get_analytical_transfer_function(
        self,
        source_pos: NDArray[np.float64],
        receiver_pos: NDArray[np.float64],
        freqs: NDArray[np.float64],
        max_mode_order: int = 10,
        generate_plot: bool = True,
        c: float = 343.0,
    ) -> tuple[NDArray[np.complex128], NDArray[np.float64], tuple | None]:
        """Compute and return the analytical transfer function for the room.

        Parameters
        ----------
        source_pos : array-like
            Source position in meters. It must be inside the room, otherwise
            an assertion error is raised.
        receiver_pos : array-like
            Receiver position in meters. It must be inside the room, otherwise
            an assertion error is raised.
        freqs : NDArray[np.float64]
            Frequency vector for which to compute the transfer function.
        max_mode_order : int, optional
            Maximum mode order to be regarded. It should be high enough to
            represent the frequency response at the relevant frequencies.
            Default: 10.
        generate_plot : bool, optional
            Generates and returns a plot showing the transfer function
            (normalized by peak value). Default: `True`.
        c : float, optional
            Speed of sound in meters/seconds. Default: 343.

        Returns
        -------
        p : NDArray[np.float64]
            Complex transfer function, non-normalized.
        modes : NDArray[np.float64]
            Modes for which the transfer function was computed. It has shape
            (mode, frequency and order xyz) and it is sorted by
            frequency.
        plot : tuple
            When `generate_plot=True`, this is a tuple containing two entries:
            `(matplotlib.figure.Figure, matplotlib.axes.Axes)`. When `False`,
            `None` is returned as the content of the tuple

        """
        source_pos = np.asarray(source_pos).squeeze()
        receiver_pos = np.asarray(receiver_pos).squeeze()
        assert self.check_if_in_room(source_pos), (
            "Given source position is not in the room"
        )
        assert self.check_if_in_room(receiver_pos), (
            "Given receiver position is not in the room"
        )

        if hasattr(self, "detailed_absorption"):
            # Absorption for each mode taken from the respective octave band
            mode_damping = np.log(1e3) / self.detailed_absorption["t60_s_per_frequency"]
            alpha_freq_dep = True
            octave_bands = self.detailed_absorption["center_frequencies"]
        else:
            # Damping for all modes is assumed to be equal
            alpha_freq_dep = False
            mode_damping = np.log(1e3) / self.t60_s

        # Frequency vectors
        f = np.asarray(freqs).squeeze()
        omega = 2 * np.pi * f
        omega_2 = omega**2

        # Lookup table for some values
        cn_vals = np.array([4, 2, 1])

        # Maximum order
        max_mode_order += 1

        p: NDArray[np.complex128] = np.zeros(len(omega), dtype=np.complex128)
        counter = 0
        modes = np.zeros((max_mode_order**3, 4))

        # Compute response
        max_order_loop = np.arange(max_mode_order)
        for nx in max_order_loop:
            for ny in max_order_loop:
                for nz in max_order_loop:
                    if counter == 0:
                        counter += 1
                        continue
                    ks = np.array(
                        [
                            nx / self.dimensions_m[0] * np.pi,
                            ny / self.dimensions_m[1] * np.pi,
                            nz / self.dimensions_m[2] * np.pi,
                        ]
                    )
                    # Frequency of mode
                    omega_n = c * np.sqrt(ks @ ks)
                    mode_freq = omega_n / 2 / np.pi

                    # Mode damping
                    if alpha_freq_dep:
                        temp_ind = np.argmin(np.abs(mode_freq - octave_bands))
                        eta = mode_damping[temp_ind]
                    else:
                        eta = mode_damping

                    # Coefficient based on type of mode
                    tom = np.sum(np.array([nx, ny, nz]).astype(bool)) - 1
                    cn = cn_vals[tom]

                    # Compute
                    p += np.prod(
                        np.cos(ks * source_pos) * np.cos(ks * receiver_pos)
                    ) / (cn * (omega_n**2 + 2j * eta * omega_n - omega_2))

                    # Save mode
                    modes[counter] = np.array([mode_freq, nx, ny, nz])
                    counter += 1
        # Factor
        p *= 8 * c**2 / np.prod(self.dimensions_m)

        # Modes
        modes = modes[1:]
        modes = modes[modes[:, 0].argsort()]

        if generate_plot:
            p_db = to_db(p, True)
            p_db -= np.max(p_db)
            plot = general_plot(f, p_db, range_x=(f[0], f[-1]), tight_layout=True)
            plot[1].set_ylabel("Magnitude / dBFS (norm @ Peak)")
        else:
            plot = None
        return p, modes, plot

    def add_detailed_absorption(self, detailed_absorption: dict) -> None:
        """This method allows for the room to take in a more complex
        description of the absorption in each wall. This updates the
        attributes `t60_s` and `absorption_coefficient`.

        The dictionary `detailed_absorption` must have keys `'north'`,
        `'south'`, `'east'`, `'west'`, `'floor'`, `'ceiling'`. These represent
        the six walls of the room (south, west and floor start at origin).
        For each key, absorption coefficients for up to 8 octave bands
        (with center frequencies 125, 250, 500, 1000, 2000, 4000, 8000, 16000)
        must be passed as an array. The total number of bands is derived from
        the longest coefficients array passed. Alternatively, only one
        absorption coefficient can be passed and it is then regarded as a
        frequency-independent absorption for that particular wall. If one wall
        has more than one value but less than another band, its last value is
        used for the rest of the frequency bands.

        The method `get_analytical_transfer_function` uses the updated
        coefficients and `generate_synthetic_rir` can also use them.

        Parameters
        ----------
        detailed_absorption : dict
            Dictionary containing the absorption coefficients for 8 octave
            bands of each wall of the room. A valid dictionary would be::

                detailed_absorption = {
                    'north': [0.5, 0.2, 0.3, 0.4],
                    'south': 0.47,
                    'east': [0.3, 0.1],  # This wall would be completed as
                                         # [0.3, 0.1, 0.1, 0.1]
                    'west': ... ,}

            and so forth for the remaining bands.

        Notes
        -----
        All computed parameters get saved in the detailed_absorption dictionary
        of the `ShoeboxRoom`. This dictionary also has a 'README' key with
        an information string about all other keys.

        """
        # Assertions of input
        assert len(detailed_absorption) == 6, (
            "The detailed absorption dictionary must have 6 entries (for "
            + "each wall)"
        )
        walls = set(["north", "south", "east", "west", "floor", "ceiling"])
        assert walls == set(detailed_absorption.keys()), (
            f"Keys of dictionary: {set(detailed_absorption.keys())}\ndo not"
            + f" match with the necessary keys: {walls}"
        )

        # Check absorption values and derive number of bands
        number_of_bands = 1
        for i in detailed_absorption:
            ab = np.atleast_1d(detailed_absorption[i])
            if len(ab) == 1:
                detailed_absorption[i] = ab * np.ones(8)
            elif len(ab) <= 8:
                detailed_absorption[i] = ab
                number_of_bands = (
                    number_of_bands if len(ab) < number_of_bands else len(ab)
                )
            else:
                raise ValueError(
                    "The absorption coefficient must be passed "
                    "with either 1 or less than 8 coefficients"
                )
            assert np.all(ab < 1) and np.all(ab > 0), (
                "Absorption must be between 0 and 1 (exclusively)"
            )
        # Trim or pad for every wall
        for i in detailed_absorption:
            if len(detailed_absorption[i]) >= number_of_bands:
                detailed_absorption[i] = detailed_absorption[i][:number_of_bands]
            else:
                detailed_absorption[i] = np.pad(
                    detailed_absorption[i],
                    (0, number_of_bands - len(detailed_absorption[i])),
                    "edge",
                )

        # Get coefficients and generate mean absorption etc.
        walls_dict = {
            "north": 0,
            "south": 1,
            "east": 2,
            "west": 3,
            "floor": 4,
            "ceiling": 5,
        }
        # Matrix with shape (wall, absorption)
        absorption_matrix = np.zeros((6, number_of_bands))
        for wall in detailed_absorption:
            absorption_matrix[walls_dict[wall], :] = detailed_absorption[wall]

        # Equivalent absorption area (per frequency band)
        absorption_area = np.zeros(number_of_bands)
        xy = self.dimensions_m[0] * self.dimensions_m[1]
        absorption_area += xy * (
            absorption_matrix[walls_dict["ceiling"], :]
            + absorption_matrix[walls_dict["floor"], :]
        )
        xz = self.dimensions_m[0] * self.dimensions_m[2]
        absorption_area += xz * (
            absorption_matrix[walls_dict["south"], :]
            + absorption_matrix[walls_dict["north"], :]
        )
        yz = self.dimensions_m[1] * self.dimensions_m[2]
        absorption_area += yz * (
            absorption_matrix[walls_dict["east"], :]
            + absorption_matrix[walls_dict["west"], :]
        )

        # Get all parameters into one dictionary
        self.detailed_absorption = detailed_absorption
        self.detailed_absorption["absorption_matrix"] = absorption_matrix
        self.detailed_absorption["absorption_area"] = absorption_area
        self.detailed_absorption["mean_absorption_coefficients_per_frequency"] = (
            acpf
        ) = absorption_area / self.area
        self.detailed_absorption["center_frequencies"] = 125 * 2 ** np.arange(
            number_of_bands
        )
        self.detailed_absorption["t60_s_per_frequency"] = (
            0.161 * self.volume / absorption_area
        )
        self.detailed_absorption["index_wall_dictionary"] = walls_dict
        self.detailed_absorption[
            "README"
        ] = """This dictionary contains all information about the room's
absorption properties. Its keys are:

- absorption_matrix : array containing absorption with shape
(wall, frequency band) = (6, number of bands). Frequencies are in increasing
order and walls indices can be retrieved with the
index_wall_dictionary.
- index_wall_dictionary : dictionary with indices for each wall.
- center_frequencies : band center frequencies.
- mean_absorption_coefficients_per_frequency.
- t60_s_per_frequency.
"""

        # Get mean absorption coefficient by a weighted average with
        # logarithmic weights
        weights = 2.0 ** np.arange(number_of_bands)
        weights /= np.sum(weights)
        self.absorption_coefficient = np.sum(acpf * weights)
        # Get new T60
        self.t60_s = 0.161 * self.volume / (self.absorption_coefficient * self.area)


def _add_reverberant_tail_noise(
    rir: NDArray[np.float64],
    mixing_time_s: int,
    t60: float,
    sr: int,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    """Adds a reverberant tail as noise to an IR.

    Parameters
    ----------
    rir : NDArray[np.float64]
        Impulse response as 1D-array.
    mixing_time_s : int
        Mixing time in samples.
    t60 : float
        Reverberation time in seconds.
    sr : int
        Sampling rate in Hz.
    rng : numpy.random.Generator
        Generator for the noise tail.

    Returns
    -------
    rir_late : NDArray[np.float64]
        RIR with added decaying noise as late reverberant tail.

    """
    # Find first sample
    ind_direct = np.squeeze(np.where(rir != 0))[0]

    # Define noise length
    mixing_time_samples = int(mixing_time_s * sr)
    noise_length = len(rir) - ind_direct - mixing_time_samples

    # Generate decaying noise (normalized)
    noise = np.abs(rng.normal(0, 1, noise_length))
    delta = 0.02 * 343 / t60
    noise *= np.exp(-delta * np.arange(noise_length) / sr)
    noise /= np.max(noise)

    # Find right amplitude by looking at a window around start of noise
    window_length = 100
    window = rir[
        -noise_length - window_length // 2 : -noise_length + window_length // 2
    ]
    gain = np.median(window[window != 0]) * 0.5
    noise *= gain

    # Apply noise
    indexes = rir[-noise_length:] == 0
    rir[-noise_length:][indexes] += noise[indexes]
    return rir


def _d50_from_rir(td: NDArray[np.float64], fs: int, automatic_trimming: bool) -> float:
    """Compute definition D50 from a given RIR (1D-Array).

    Parameters
    ----------
    td : NDArray[np.float64]
        IR.
    fs : int
        Sampling rate in Hz.
    automatic_trimming : bool
        When `True`, the RIR is trimmed before computing.

    Returns
    -------
    float
        Definition D50 (no unit).

    """
    assert td.ndim == 1, "Only supported for 1D-Arrays"
    ind = _find_ir_start(td)
    td = td[ind:]
    window = int(50e-3 * fs)
    if automatic_trimming:
        _, stop, _ = _trim_ir(
            td,
            fs,
            0,
        )
        stop = np.max([window, stop])
    else:
        stop = len(td)
    td **= 2
    return np.sum(td[:window]) / np.sum(td[:stop])


def _c80_from_rir(td: NDArray[np.float64], fs: int, automatic_trimming: bool) -> float:
    """Compute clarity C80 from a given RIR (1D-Array).

    Parameters
    ----------
    td : NDArray[np.float64]
        IR.
    fs : int
        Sampling rate in Hz.
    automatic_trimming : bool
        When `True`, the RIR is trimmed before computing.

    Returns
    -------
    float
        Clarity C80 in dB.

    """
    assert td.ndim == 1, "Only supported for 1D-Arrays"
    # Trim IR
    ind = _find_ir_start(td)
    td = td[ind:]
    # Time window
    window = int(80e-3 * fs)
    if automatic_trimming:
        _, stop, _ = _trim_ir(
            td,
            fs,
            0,
        )
        stop = np.max([window, stop])
    else:
        stop = len(td)
    td **= 2
    return to_db(np.sum(td[:window]) / np.sum(td[window:stop]), False)


def _ts_from_rir(td: NDArray[np.float64], fs: int, automatic_trimming: bool) -> float:
    """Compute center time from a given RIR (1D-Array).

    Parameters
    ----------
    td : NDArray[np.float64]
        IR.
    fs : int
        Sampling rate in Hz.
    automatic_trimming : bool
        When `True`, the RIR is trimmed before computing.

    Returns
    -------
    float
        Center time (in seconds).

    """
    assert td.ndim == 1, "Only supported for 1D-Arrays"
    # Trim IR
    ind = _find_ir_start(td)
    td = td[ind:]

    if automatic_trimming:
        _, stop, _ = _trim_ir(
            td,
            fs,
            0,
        )
    else:
        stop = len(td)

    td = td[:stop] ** 2

    time_vec = np.arange(len(td), dtype=np.float64) / fs
    return np.sum(td * time_vec) / np.sum(td)


def _obtain_optimal_reverb_time(
    time_vector: NDArray[np.float64], edc: NDArray[np.float64]
) -> tuple[float, float]:
    """Compute the optimal reverberation time by analyzing the best linear
    fit (with the smallest least-squares error) from T10 until T60. If EDT
    is much smaller than T30, the intersection of the two regression lines is
    taken as the start. Otherwise, -5 dB is the start.

    Parameters
    ----------
    time_vector : NDArray[np.float64]
        Time vector corresponding to the edc.
    edc : NDArray[np.float64]
        Energy decay curve in dB and normalized so that 0 dB corresponds to
        the impulse.

    Returns
    -------
    float
        Optimal reverberation time.
    r : float
        Pearson (linear) correlation coefficient for the regression fit.
        The closer it is to -1, the better.

    References
    ----------
    - Algorithm based on Room-EQ-Wizard's Topt. Same idea, though results might
      differ slightly.

    """
    # Invert edc for speed while using searchsorted

    coeff_edt = _get_polynomial_coeffs_from_edc(time_vector, edc, 0, -10)[0]
    coeff_t30 = _get_polynomial_coeffs_from_edc(time_vector, edc, -5, -35)[0]

    # Check EDT*60 is still smaller than T30
    very_short_edt = (-6 * 10 / coeff_edt[0]) * 10 < -60 / coeff_t30[0]

    if very_short_edt:
        x_intersection = (coeff_edt[1] - coeff_t30[1]) / (coeff_t30[0] - coeff_edt[0])
        start: float = float(np.polyval(coeff_edt, [x_intersection]).squeeze())
    else:
        start = -5.0

    steps: NDArray[np.float64] = np.arange(start - 20, start - 60, -1)
    end, r = _get_best_linear_fit_for_edc(time_vector, edc, start, steps)
    if r > -0.95:
        warn(
            f"Correlation coefficient for reverb computation is {r} "
            + "(larger than -0.95). Computation might be invalid. "
            + "-1 is the ideal value.",
            stacklevel=2,
        )
    coefficients = _get_polynomial_coeffs_from_edc(time_vector, edc, start, end)[0]
    return 60 / np.abs(coefficients[0]), r


def _get_best_linear_fit_for_edc(
    time_vector: NDArray[np.float64],
    edc: NDArray[np.float64],
    start_value: float,
    steps: NDArray[np.float64],
) -> tuple[float, float]:
    """Obtain the best end value for a linear regression of the EDC based on
    the lowest pearson correlation coefficient, i.e., with the maximum of
    linear correlation.

    Parameters
    ----------
    time_vector : NDArray[np.float64]
        Time vector.
    edc : NDArray[np.float64]
        Energy decay curve.
    start_value : float
        Start value of the EDC in dB for the regression.
    steps : NDArray[np.float64]
        Array of all ending values of the EDC in dB to take into account.

    Returns
    -------
    float
        Best end value for the linear regression in dB.
    float
        Corresponding pearson correlation coefficient.

    """
    # Invert for using searchsorted which is faster than other alternatives
    edc_inverted = edc[::-1]
    i1 = len(edc) - np.searchsorted(edc_inverted, start_value)
    i2 = len(edc) - np.searchsorted(edc_inverted, steps)
    rs = _pearson_r_growing(time_vector[i1:], edc[i1:], i2 - i1)

    ind_min = np.argmin(rs)
    return steps[ind_min], rs[ind_min]


def _get_polynomial_coeffs_from_edc(
    time_vector: NDArray[np.float64],
    edc: NDArray[np.float64],
    start_value: float,
    end_value: float,
) -> tuple[NDArray[np.float64], float]:
    """Return the polynomial coefficients from the energy decay curve for
    given starting and ending values. This can be used for all reverberation
    time computations.

    Parameters
    ----------
    time_vector : NDArray[np.float64]
        Time vector in seconds corresponding to the energy decay curve.
    edc : NDArray[np.float64]
        Energy decay curve in dB normalized to 0 dB at the point of the
        impulse.
    start_value : float
        Value in dB from which to start the polynomial fit.
    end_value : float
        Value in dB at which to end the polynomial fit.

    Returns
    -------
    coeff : NDArray[np.float64]
        Polynomial coefficients for x^1 and x^0, respectively.
    r_coefficient : float
        Pearson's correlation coefficient r. It takes values between [-1, 1]
        and the closest it is to -1, the better the fit.

    """
    L = len(edc)

    edc_inverted = edc[::-1]
    i1 = L - np.searchsorted(edc_inverted, start_value)
    i2 = L - np.searchsorted(edc_inverted, end_value)

    slope, intercept, r_coefficient = _fit_line(time_vector[i1:i2], edc[i1:i2])

    return np.array([slope, intercept]), r_coefficient


def _compute_energy_decay_curve(
    time_data: NDArray[np.float64],
    trim_automatically: bool,
    fs_hz: int,
) -> NDArray[np.float64]:
    """Get the energy decay curve. The start is found at -20 dB relative to
    peak according to DIN EN ISO 3382. A noise correction term according to [1]
    is applied, and the compensation energy for a truncated IR according to [2]
    is also regarded.

    References
    ----------
    - [1]: W. T. Chu. “Comparison of reverberation measurements using
      Schroeder's impulse method and decay-curve averaging method”. In:
      Journal of the Acoustical Society of America 63.5 (1978), pp. 1444-1450.
    - [2]: Lundeby, Virgran, Bietz and Vorlaender - Uncertainties of
      Measurements in Room Acoustics - ACUSTICA Vol. 81 (1995).

    """
    # start_index might be the last index below -20 dB relative to peak value.
    # If so, the normalization of the edc should be done with the beginning
    if trim_automatically:
        _, stopping_index, _ = _trim_ir(
            time_data,
            fs_hz,
            offset_start_s=1e-3,
        )
    else:
        stopping_index = len(time_data)

    # Find start
    start_index = _find_ir_start(time_data)

    # Get noise estimation
    if stopping_index != len(time_data):
        # Either from the end
        noise_power = np.var(time_data[stopping_index:])
    else:
        # Assume there is no noise in the end, take at least until the start
        noise_power = np.var(time_data[:start_index])

    signal_power = time_data[start_index:stopping_index] ** 2.0

    # Use only half of the dynamic range for the linear fitting
    dynamic_range_db = (to_db(np.max(signal_power) / noise_power, False)) / 2.0

    # Find compensation energy according to [2]
    signal_db = to_db(time_smoothing(signal_power, fs_hz, 20e-3), False)
    start_index_int = np.where(dynamic_range_db + np.min(signal_db) > signal_db)[0][0]
    time_vector = np.arange(len(signal_power), dtype=np.float64) / fs_hz
    start_index_int = min(start_index_int, len(signal_db) - 2)
    slope, intercept, _ = _fit_line(
        time_vector[start_index_int:], signal_db[start_index_int:]
    )
    # The level must decay and be above the noise at the start
    avoid_corrections = not (slope < 0.0 and intercept > to_db(noise_power, False))

    # Lundeby's compensation energy: integral of the fitted decay B*exp(A*t),
    # from the end of the integrated signal to infinity. (In [2], the signal is
    # truncated at the intersection with the noise, here it might not be)
    e_comp = 0.0
    if not avoid_corrections:
        A = slope * np.log(10.0) / 10.0
        t_end = len(signal_power) / fs_hz
        e_comp = -from_db(intercept + slope * t_end, False) / A

    # Correct noise
    signal_power -= noise_power

    # Backwards integration with compensation energy
    e_comp *= fs_hz  # Scale by sampling rate due to integration
    edc = np.sum(signal_power) + e_comp - np.cumsum(signal_power)

    # Avoid "negative" energies due to noise
    indices = np.where(edc <= 0)[0]

    if len(indices) > 0:
        avoid_corrections |= indices[0] <= int(30e-3 * fs_hz + 0.5)
        if not avoid_corrections:
            edc = edc[: indices[0]]

    if avoid_corrections:
        # Some estimation went wrong
        signal_power += noise_power
        length = int(len(signal_power) * 0.95)  # discard 5% for safety
        edc = np.sum(signal_power) - np.cumsum(signal_power)[:length]

    edc = to_db(edc, False)
    return edc - edc[0]
