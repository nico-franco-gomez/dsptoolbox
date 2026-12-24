"""
Synthetic room impulse responses with the image source model
"""

import numpy as np
from numpy.typing import NDArray
from scipy.signal import butter, sosfiltfilt

from ..classes import Filter, ImpulseResponse
from ..helpers.rng import RngLike, _get_rng
from ..standard.enums import FilterPassType, IirDesignMethod
from .rooms import ShoeboxRoom


def _generate_rir(
    room_dim: NDArray[np.float64],
    alpha: float | NDArray[np.float64],
    s_pos: NDArray[np.float64],
    r_pos: NDArray[np.float64],
    length_samples: int,
    mo: int | None,
    sr: int,
) -> NDArray[np.float64]:
    """Generate RIR using image source model according to Brinkmann, et al.
    All reflections that arrive within the length are regarded.

    Parameters
    ----------
    room_dim : NDArray[np.float64]
        Room dimensions in meters.
    alpha : float or NDArray[np.float64]
        Mean absorption coefficient of the room or array with the absorption
        coefficients of the walls and shape (wall, band). The walls are
        ordered as north, south, east, west, floor, ceiling.
    s_pos : NDArray[np.float64]
        Source position.
    r_pos : NDArray[np.float64]
        Receiver position.
    length_samples : int
        Length of the RIR in samples.
    mo : int, None
        Maximum order of reflections in each direction. None: no limit.
    sr : int
        Sampling rate in Hz.

    Returns
    -------
    rir : NDArray[np.float64]
        Time vector of the RIR with shape (time sample, band).

    References
    ----------
    - Brinkmann, Fabian & Erbes, Vera & Weinzierl, Stefan. (2018). Extending
      the closed form image source model for source directivity.

    """
    alpha = np.asarray(alpha, dtype=np.float64)
    if alpha.ndim == 0:
        alpha = np.full((6, 1), alpha)
    assert alpha.ndim == 2 and alpha.shape[0] == 6, (
        "Wrong shape for absorption coefficients"
    )
    north, south, east, west, floor, ceiling = np.sqrt(1 - alpha)

    # Speed of sound
    c = 343
    # Farthest image that is still rounded to a sample of the RIR
    radius = (length_samples - 0.5) * c / sr

    # The images form a grid (Eq. 2): their coordinates relative to the
    # receiver and the reflections at the two walls of each direction are
    # independent of the other directions.
    coordinates, gains = [], []
    for length, source, receiver, beta_1, beta_2 in zip(
        room_dim,
        s_pos,
        r_pos,
        (west, south, floor),
        (east, north, ceiling),
        strict=True,
    ):
        limit = int(np.ceil(radius / (2 * length))) + 1
        if mo is not None:
            limit = min(limit, mo)
        order = np.arange(-limit, limit + 1)[:, None]
        u = np.array([0, 1])
        x = ((1 - 2 * u) * source - receiver + 2 * order * length).ravel()
        gain = (
            beta_1[:, None, None] ** np.abs(order - u)
            * beta_2[:, None, None] ** np.abs(order)
        ).reshape(len(beta_1), -1)
        near = np.abs(x) < radius
        coordinates.append(x[near])
        gains.append(gain[:, near])

    # All combinations of two directions, sorted by their distance
    (x, y, z), (gain_x, gain_y, gain_z) = coordinates, gains
    yz = (y[:, None] ** 2 + z**2).ravel()
    order_yz = np.argsort(yz)
    yz = yz[order_yz]
    gain_yz = (gain_y[:, :, None] * gain_z[:, None, :]).reshape(len(gain_y), -1)
    gain_yz = gain_yz[:, order_yz]

    # Core computation (Eq. 1) for the images inside the radius. Several can
    # arrive in the same sample
    rir = np.zeros((length_samples, alpha.shape[1]))
    for x_image, gain_image in zip(x, gain_x.T, strict=True):
        n = np.searchsorted(yz, radius**2 - x_image**2)
        distance = np.sqrt(x_image**2 + yz[:n])
        samples = (distance * sr / c + 0.5).astype(np.int64)
        spreading = 1 / (4 * np.pi * distance)
        for band, gain in enumerate(gain_image):
            rir[:, band] += np.bincount(
                samples, gain * gain_yz[band, :n] * spreading, length_samples
            )[:length_samples]
    return rir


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


def generate_synthetic_rir(
    room: ShoeboxRoom,
    source_position: NDArray[np.float64],
    receiver_position: NDArray[np.float64],
    sampling_rate_hz: int,
    total_length_seconds: float = 0.5,
    add_noise_reverberant_tail: bool = False,
    apply_bandpass: bool = False,
    use_detailed_absorption: bool = False,
    max_order: int | None = None,
    rng: RngLike = None,
) -> ImpulseResponse:
    """This function returns a synthetized RIR in a shoebox-room using the
    image source model. The implementation is based on Brinkmann,
    et al. See References for limitations and advantages of this method.

    Parameters
    ----------
    room : `ShoeboxRoom`
        Room object with the information about the room properties.
    source_position : array-like
        Vector with length 3 corresponding to the source's position (x, y, z)
        in meters.
    receiver_position : array-like
        Vector with length 3 corresponding to the receiver's position (x, y, z)
        in meters.
    sampling_rate_hz : int
        Sampling rate of the generated impulse (in Hz). Default: `None`.
    total_length_seconds : float, optional
        Total length of the output RIR in seconds. Default: 0.5.
    add_noise_reverberant_tail : bool, optional
        When `True`, decaying noise is added to the IR in order to model
        the late reflections of the room. Default: `True`.
    apply_bandpass : bool, optional
        When `True`, a bandpass filter is applied to signal in order to obtain
        a realistic audio representation of the RIR. Default: `True`.
    use_detailed_absorption : bool, optional
        When `True`, The detailed absorption data of the room is used to
        generate the impulse response: every octave band is computed with the
        absorption of each wall, and the bands are joined with zero-phase
        crossovers. Default: `False`.
    max_order : int, optional
        Limit for the order of the reflections in each direction. Pass `None`
        to regard all reflections that arrive within the total length.
        Default: `None`.
    rng : numpy.random.Generator, int, None, optional
        Random number generator or seed for the noise of
        `add_noise_reverberant_tail=True`, so that the output can be
        reproduced. Pass None to use a new, unpredictably seeded generator.
        Default: None.

    Returns
    -------
    rir : `ImpulseResponse`
        Newly generated RIR.

    References
    ----------
    - Brinkmann, Fabian & Erbes, Vera & Weinzierl, Stefan. (2018). Extending
      the closed form image source model for source directivity.
    - pyroomacoustics: https://github.com/LCAV/pyroomacoustics

    Notes
    -----
    The number of reflections, and with it the runtime, grows with the third
    power of the total length and is inversely proportional to the volume.

    """
    assert sampling_rate_hz is not None, "Sampling rate can not be None"
    assert type(room) is ShoeboxRoom, "Room must be of type ShoeboxRoom"
    source_position = np.asarray(source_position)
    receiver_position = np.asarray(receiver_position)
    assert room.check_if_in_room(source_position), (
        "Source is not located inside the room"
    )
    assert room.check_if_in_room(receiver_position), (
        "Receiver is not located inside the room"
    )
    assert not np.allclose(source_position, receiver_position), (
        "Source and receiver must be at different positions"
    )

    total_length_samples = int(total_length_seconds * sampling_rate_hz)

    if use_detailed_absorption:
        assert hasattr(room, "detailed_absorption"), (
            "Given room has no detailed absorption dictionary"
        )
        alpha = room.detailed_absorption["absorption_matrix"]
        t60_s = room.detailed_absorption["t60_s_per_frequency"]
    else:
        alpha = room.absorption_coefficient
        t60_s = np.array([room.t60_s])

    bands = _generate_rir(
        room_dim=room.dimensions_m,
        alpha=alpha,
        s_pos=source_position,
        r_pos=receiver_position,
        length_samples=total_length_samples,
        mo=max_order,
        sr=sampling_rate_hz,
    )

    # Add decaying noise as reverberant tail
    if add_noise_reverberant_tail:
        if getattr(room, "mixing_time_s", None) is None:
            room.get_mixing_time(True, n_reflections=1000)
        generator = _get_rng(rng)
        for band, t60_band in zip(bands.T, t60_s, strict=True):
            _add_reverberant_tail_noise(
                band, room.mixing_time_s, t60_band, sr=sampling_rate_hz, rng=generator
            )

    # Join the bands with zero-phase Linkwitz-Riley crossovers (a Butterworth
    # filter forwards and backwards), from the highest band downwards. The
    # high-pass of such a crossover is what the low-pass leaves
    rir = bands[:, -1]
    if bands.shape[1] > 1:
        crossovers_hz = room.detailed_absorption["center_frequencies"][:-1] * 2**0.5
        assert crossovers_hz[-1] < sampling_rate_hz / 2, (
            "The sampling rate is too low for the bands of the detailed absorption"
        )
        for ind in reversed(range(len(crossovers_hz))):
            low = butter(6, crossovers_hz[ind], fs=sampling_rate_hz, output="sos")
            rir = rir + sosfiltfilt(low, bands[:, ind] - rir)

    rir_output = ImpulseResponse(None, rir, sampling_rate_hz)

    # Bandpass signal in order to have a realistic audio signal representation
    if apply_bandpass:
        f = Filter.iir_filter(
            order=12,
            frequency_hz=[20.0, (sampling_rate_hz // 2) * 0.9],
            filter_design_method=IirDesignMethod.Butterworth,
            type_of_pass=FilterPassType.Bandpass,
            sampling_rate_hz=sampling_rate_hz,
        )
        filtered_rir = f.filter_signal(rir_output)
        rir_output = ImpulseResponse.from_time_data(
            filtered_rir.time_data, sampling_rate_hz
        )

    return rir_output
