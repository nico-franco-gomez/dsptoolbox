"""
Synthetic room impulse responses with the image source model
"""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from ..classes import Filter, FilterBank, ImpulseResponse, MultiBandSignal, Signal
from ..helpers.rng import RngLike, _get_rng
from ..standard.enums import FilterBankMode
from .directivity import Directivity, DirectivityType, _gain_tables
from .octave_bands import _MAX_BANDS, _expand_bands, _join_bands, _split_bands
from .rooms import ShoeboxRoom

_sum_images_rust: Callable | None
try:
    from .._rust import sum_image_sources as _sum_images_rust
except ImportError:
    _sum_images_rust = None

_SPEED_OF_SOUND = 343.0


def generate_synthetic_rir(
    room: ShoeboxRoom,
    source_position: NDArray[np.float64],
    receiver_position: NDArray[np.float64],
    sampling_rate_hz: int,
    total_length_seconds: float = 0.5,
    add_noise_reverberant_tail: bool = False,
    post_filter: Filter | FilterBank | None = None,
    max_order: int | None = None,
    rng: RngLike = None,
    source_directivity: DirectivityType | None = None,
    receiver_directivity: DirectivityType | None = None,
    return_bands: bool = False,
) -> ImpulseResponse | MultiBandSignal:
    """This function returns a synthetized RIR in a shoebox-room using the
    image source model. The implementation is based on Brinkmann,
    et al. See References for limitations and advantages of this method.

    The absorption of the walls and the directivities can depend on the
    frequency. Every octave band is then computed on its own, and the bands are
    joined with zero-phase crossovers.

    Parameters
    ----------
    room : `ShoeboxRoom`
        Room object with the information about the room properties. If it has
        a `wall_absorption`, the coefficients of each wall and octave band are
        used, otherwise the mean absorption coefficient.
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
    post_filter : Filter, FilterBank, None, optional
        Filter for the finished RIR, for instance a high-pass against the excess
        of low frequencies in this model or the response of a loudspeaker. The
        filters of a filter bank are applied sequentially. Pass None to apply no
        filter. Default: None.
    max_order : int, optional
        Limit for the order of the reflections in each direction. Pass `None`
        to regard all reflections that arrive within the total length.
        Default: `None`.
    rng : numpy.random.Generator, int, None, optional
        Random number generator or seed for the noise of
        `add_noise_reverberant_tail=True`, so that the output can be
        reproduced. Pass None to use a new, unpredictably seeded generator.
        Default: None.
    source_directivity : Directivity, TabulatedDirectivity, None, optional
        Directivity and orientation of the source. The level of the direct sound
        on its axis is the one of an omnidirectional source. Pass None for an
        omnidirectional source. Default: None.
    receiver_directivity : Directivity, TabulatedDirectivity, None, optional
        Directivity and orientation of the receiver. Pass None for an
        omnidirectional receiver. Default: None.
    return_bands : bool, optional
        When `True`, the contribution of each octave band to the RIR is returned.
        Default: `False`.

    Returns
    -------
    rir : `ImpulseResponse` or `MultiBandSignal`
        Newly generated RIR. With `return_bands=True`, a multi-band signal with
        one impulse response for each octave band from 125 Hz up to 16 kHz or
        the Nyquist frequency. Their sum is the RIR. The lowest band contains
        everything below it.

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
    assert post_filter is None or post_filter.sampling_rate_hz == sampling_rate_hz, (
        "Sampling rate of the filter does not match"
    )
    source_position = np.asarray(source_position, dtype=np.float64)
    receiver_position = np.asarray(receiver_position, dtype=np.float64)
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

    if room.wall_absorption is not None:
        alpha = room.wall_absorption.coefficients
        t60_s = room.wall_absorption.t60_s
    else:
        alpha = np.full((6, 1), room.absorption_coefficient)
        t60_s = np.array([room.t60_s])

    bands = _generate_rir(
        room_dim=room.dimensions_m,
        alpha=alpha,
        s_pos=source_position,
        r_pos=receiver_position,
        length_samples=total_length_samples,
        mo=max_order,
        sr=sampling_rate_hz,
        source_directivity=source_directivity,
        receiver_directivity=receiver_directivity,
    )

    # Add decaying noise as reverberant tail
    if add_noise_reverberant_tail:
        if getattr(room, "mixing_time_s", None) is None:
            room.get_mixing_time(True, n_reflections=1000)
        direct_s = np.linalg.norm(source_position - receiver_position) / _SPEED_OF_SOUND
        start = int((direct_s + room.mixing_time_s) * sampling_rate_hz + 0.5)
        generator = _get_rng(rng)
        t60_s = _expand_bands(t60_s, bands.shape[1])
        for band, t60_band in zip(bands.T, t60_s, strict=True):
            _add_reverberant_tail_noise(
                band, start, t60_band, sampling_rate_hz, generator
            )

    if return_bands:
        bands = _split_bands(_expand_bands(bands, _MAX_BANDS), sampling_rate_hz)
        rirs: list[Signal] = [
            ImpulseResponse(None, band, sampling_rate_hz) for band in bands.T
        ]
        if post_filter is not None:
            rirs = [_apply_post_filter(r, post_filter) for r in rirs]
        return MultiBandSignal(rirs)
    rir = _join_bands(bands, sampling_rate_hz)
    rir_output = ImpulseResponse(None, rir, sampling_rate_hz)
    if post_filter is None:
        return rir_output
    return _apply_post_filter(rir_output, post_filter)


def _apply_post_filter(
    rir: Signal, post_filter: Filter | FilterBank
) -> ImpulseResponse:
    if isinstance(post_filter, FilterBank):
        filtered = post_filter.filter_signal(rir, FilterBankMode.Sequential)
    else:
        filtered = post_filter.filter_signal(rir)
    return ImpulseResponse.from_time_data(filtered.time_data, rir.sampling_rate_hz)


def _generate_rir(
    room_dim: NDArray[np.float64],
    alpha: NDArray[np.float64],
    s_pos: NDArray[np.float64],
    r_pos: NDArray[np.float64],
    length_samples: int,
    mo: int | None,
    sr: int,
    source_directivity: DirectivityType | None = None,
    receiver_directivity: DirectivityType | None = None,
) -> NDArray[np.float64]:
    """Generate RIR using image source model according to Brinkmann, et al.
    All reflections that arrive within the length are regarded.

    Parameters
    ----------
    room_dim : NDArray[np.float64]
        Room dimensions in meters.
    alpha : NDArray[np.float64]
        Absorption coefficients of the walls with shape (wall, band). The walls
        are ordered as in `Wall`.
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
    source_directivity, receiver_directivity : Directivity, TabulatedDirectivity, None, optional
        None: omnidirectional. Default: None.

    Returns
    -------
    rir : NDArray[np.float64]
        Time vector of the RIR with shape (time sample, band). The number of
        bands is the highest one of the walls and the directivities.

    References
    ----------
    - Brinkmann, Fabian & Erbes, Vera & Weinzierl, Stefan. (2018). Extending
      the closed form image source model for source directivity.

    """
    assert alpha.ndim == 2 and alpha.shape[0] == 6, (
        "Wrong shape for absorption coefficients"
    )
    directivities = [
        (d, is_source)
        for d, is_source in ((source_directivity, True), (receiver_directivity, False))
        if d is not None and not d._is_omnidirectional
    ]
    number_of_bands = max(
        [alpha.shape[1]] + [d.number_of_bands for d, _ in directivities]
    )
    reflection = np.sqrt(1 - _expand_bands(alpha, number_of_bands))
    # Gain of a first-order directivity for the band b and the direction n, with
    # the orientation o: p[b] + n @ ((1 - p[b]) * o[b]). With any other one, all
    # gains are taken from tables over the cosine of the angle, n @ o[b]
    coefficients = np.ones((len(directivities), number_of_bands))
    axes_of_directivities = []
    first_order = all(isinstance(d, Directivity) for d, _ in directivities)
    for ind, (directivity, _) in enumerate(directivities):
        orientations = directivity._orientation_vectors(number_of_bands)
        if first_order and isinstance(directivity, Directivity):
            p = _expand_bands(np.array(directivity.coefficients), number_of_bands)
            coefficients[ind] = p
            orientations = (1 - p[:, None]) * orientations
        axes_of_directivities.append(orientations)
    tables = (
        None
        if first_order
        else _gain_tables([d for d, _ in directivities], number_of_bands)
    )

    # Farthest image that is still rounded to a sample of the RIR
    radius = (length_samples - 0.5) * _SPEED_OF_SOUND / sr

    # The images form a grid (Eq. 2): their coordinates relative to the
    # receiver, their part of the projections on the orientations, and the
    # reflections at the two walls of each axis are independent of the other
    # axes.
    coordinates, gains = [], []
    projections: list[list[NDArray[np.float64]]] = [[] for _ in directivities]
    for axis in range(3):
        beta_1, beta_2 = reflection[2 * axis], reflection[2 * axis + 1]
        limit = int(np.ceil(radius / (2 * room_dim[axis]))) + 1
        if mo is not None:
            limit = min(limit, mo)
        order = np.arange(-limit, limit + 1)[:, None]
        u = np.array([0, 1])
        x = (1 - 2 * u) * s_pos[axis] - r_pos[axis] + 2 * order * room_dim[axis]
        gain = (
            beta_1 ** np.abs(order - u)[..., None]
            * beta_2 ** (np.abs(order)[..., None])
        )
        near = np.abs(x) < radius
        coordinates.append(x[near])
        gains.append(np.broadcast_to(gain, x.shape + (number_of_bands,))[near])
        for ind, (_, is_source) in enumerate(directivities):
            # Sound arrives from the direction of the image. It leaves the image
            # towards the receiver, and the image is mirrored for odd orders
            direction = -x * (1 - 2 * u) if is_source else x
            projections[ind].append(
                direction[near][:, None] * axes_of_directivities[ind][:, axis]
            )
    sum_images = _sum_images_rust or _sum_images_python
    return sum_images(
        coordinates,
        gains,
        projections,
        coefficients,
        tables,
        radius,
        sr / _SPEED_OF_SOUND,
        length_samples,
    )


def _sum_images_python(
    coordinates: list[NDArray[np.float64]],
    gains: list[NDArray[np.float64]],
    projections: list[list[NDArray[np.float64]]],
    coefficients: NDArray[np.float64],
    tables: NDArray[np.float64] | None,
    radius: float,
    samples_per_meter: float,
    length_samples: int,
) -> NDArray[np.float64]:
    """Core computation (Eq. 1) for all combinations of the three axes. This is
    the fallback of the Rust backend, with the same parameters.

    Parameters
    ----------
    coordinates : list[NDArray[np.float64]]
        For each axis, coordinates of the images relative to the receiver.
    gains : list[NDArray[np.float64]]
        For each axis, gains by reflection with shape (image, band).
    projections : list[list[NDArray[np.float64]]]
        For each directivity and axis, part of the images in the directional
        gain times the distance, with shape (image, band).
    coefficients : NDArray[np.float64]
        Omnidirectional gain with shape (directivity, band).
    tables : NDArray[np.float64], None
        Gains with shape (directivity, cosine, band) for cosines from -1 to 1
        with equal steps. The projections are then the cosine times the
        distance, and the coefficients are not used.
    radius : float
        Images from this distance on are left out.
    samples_per_meter : float
        Delay in samples for each meter.
    length_samples : int
        Length of the output.

    Returns
    -------
    NDArray[np.float64]
        Sum with shape (time sample, band).

    """
    # All combinations of two axes, sorted by their distance
    (x, y, z), (gain_x, gain_y, gain_z) = coordinates, gains
    number_of_bands = gain_x.shape[1]
    yz = (y[:, None] ** 2 + z**2).ravel()
    order_yz = np.argsort(yz)
    yz = yz[order_yz]
    gain_yz = (gain_y[:, None] * gain_z).reshape(-1, number_of_bands)[order_yz].T
    projections_yz = [
        (p_y[:, None] + p_z).reshape(-1, number_of_bands)[order_yz].T
        for _, p_y, p_z in projections
    ]

    # Several images can arrive in the same sample
    rir = np.zeros((length_samples, number_of_bands))
    for ind, x_image in enumerate(x):
        n = np.searchsorted(yz, radius**2 - x_image**2)
        distance = np.sqrt(x_image**2 + yz[:n])
        samples = (distance * samples_per_meter + 0.5).astype(np.int64)
        spreading = 1 / (4 * np.pi * distance)
        for band in range(number_of_bands):
            weights = gain_x[ind, band] * gain_yz[band, :n] * spreading
            for d, (p_xyz, p_yz) in enumerate(
                zip(projections, projections_yz, strict=True)
            ):
                directional = (p_xyz[0][ind, band] + p_yz[band, :n]) / distance
                if tables is None:
                    weights *= coefficients[d, band] + directional
                else:
                    cosines = np.linspace(-1, 1, tables.shape[1])
                    weights *= np.interp(directional, cosines, tables[d, :, band])
            rir[:, band] += np.bincount(samples, weights, length_samples)[
                :length_samples
            ]
    return rir


def _add_reverberant_tail_noise(
    rir: NDArray[np.float64],
    start: int,
    t60: float,
    sr: int,
    rng: np.random.Generator,
) -> None:
    """Adds a reverberant tail as noise to an IR, in the samples without
    reflections.

    Parameters
    ----------
    rir : NDArray[np.float64]
        Impulse response as 1D-array. It is changed.
    start : int
        First sample of the tail, where the late reflections start.
    t60 : float
        Reverberation time in seconds.
    sr : int
        Sampling rate in Hz.
    rng : numpy.random.Generator
        Generator for the noise tail.

    """
    # Find right amplitude by looking at a window around start of noise, or at
    # the next reflections if there are none in it
    half_window = 50
    reflections = rir[max(start - half_window, 0) :]
    window = reflections[: 2 * half_window]
    window = window[window != 0]
    if len(window) == 0:
        window = reflections[reflections != 0][:10]
    if start >= len(rir) or len(window) == 0:
        return

    # Generate decaying noise (normalized)
    noise_length = len(rir) - start
    noise = np.abs(rng.normal(0, 1, noise_length))
    delta = 0.02 * 343 / t60
    noise *= np.exp(-delta * np.arange(noise_length) / sr)
    noise /= np.max(noise)
    noise *= np.median(np.abs(window)) * 0.5

    # Apply noise
    tail = rir[start:]
    empty = tail == 0
    tail[empty] = noise[empty]
