"""Backend for pole (mode) estimation and residue fitting.

It is shared by `filterbanks.arma()` (full-band filter design) and the modal
analysis in `room_acoustics` (band-limited mode identification). Poles are
returned in the z-plane of the basis that was used; conversion to the
continuous s-plane is done by the callers.

References
----------
- [1]: Y. Hua, T. K. Sarkar. Matrix pencil method for estimating parameters of
  exponentially damped/undamped sinusoids in noise. IEEE Transactions on
  Acoustics, Speech, and Signal Processing, vol. 38, no. 5, 1990.
- [2]: B. Peeters, H. Van der Auweraer, P. Guillaume, J. Leuridan. The PolyMAX
  frequency-domain method: a new standard for modal parameter estimation?
  Shock and Vibration, vol. 11, 2004.
- [3]: R. J. Allemang, D. L. Brown. A complete review of the complex mode
  indicator function (CMIF) with applications. ISMA 2006.
- [4]: B. Gustavsen, A. Semlyen. Rational approximation of frequency domain
  responses by vector fitting. IEEE Transactions on Power Delivery, vol. 14,
  no. 3, 1999.
- [5]: B. Gustavsen. Improving the pole relocating properties of vector
  fitting. IEEE Transactions on Power Delivery, vol. 21, no. 3, 2006.
- [6]: D. Deschrijver, M. Mrozowski, T. Dhaene, D. De Zutter. Macromodeling
  of multiport systems using a fast implementation of the vector fitting
  method. IEEE Microwave and Wireless Components Letters, vol. 18, no. 6,
  2008.

"""

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from scipy.linalg import eigvals
from scipy.signal import find_peaks, resample_poly

MAX_PENCIL_ROWS = 4000
MAX_PENCIL_WIDTH = 1500


def _reflect_unstable(
    z: NDArray[np.complex128],
) -> tuple[NDArray[np.complex128], NDArray[np.bool_]]:
    """Reflect poles on or outside the unit circle inside (z -> 1/z*).

    Returns
    -------
    NDArray[np.complex128]
        Poles inside the unit circle.
    NDArray[np.bool_]
        Mask of the poles that were reflected.

    """
    z = np.asarray(z, dtype=np.complex128)
    outside = np.abs(z) >= 1.0
    safe = np.where(outside & (z != 0), z, 1.0)
    return np.where(outside, 1.0 / np.conj(safe), z), outside


def _poles_in_band(
    s: NDArray[np.complex128], f_min_hz: float, f_max_hz: float
) -> NDArray[np.int64]:
    """Indices of the continuous poles in the upper half plane with a positive
    decay rate and a (damped) frequency within [f_min, f_max], sorted by
    frequency."""
    s = np.asarray(s, dtype=np.complex128).reshape(-1)
    f = s.imag / (2 * np.pi)
    keep = np.flatnonzero(
        (s.imag > 0) & (s.real < 0) & (f >= f_min_hz) & (f <= f_max_hz)
    )
    return keep[np.argsort(s.imag[keep])]


def _decimation_factor(
    sampling_rate_hz: float, f_max_hz: float, oversampling: float
) -> int:
    """Integer factor that brings the Nyquist frequency down to about
    `oversampling * f_max`."""
    return max(int(np.floor(sampling_rate_hz / (2 * f_max_hz * oversampling))), 1)


def _band_decimate(x: NDArray[np.float64], factor: int) -> NDArray[np.float64]:
    """Low-pass and decimate along axis 0 (polyphase). No-op for 1."""
    if factor <= 1:
        return x
    return resample_poly(x, 1, factor, axis=0)


def _hankel(y: NDArray[np.float64], width: int) -> NDArray[np.float64]:
    """Hankel matrix with rows y[k : k + width + 1]."""
    rows = y.size - width
    idx = np.arange(rows)[:, None] + np.arange(width + 1)[None, :]
    return y[idx]


def _pencil_width(length: int, pencil_fraction: float) -> int:
    """Pencil parameter (number of columns - 1) for a response length."""
    return int(min(round(pencil_fraction * length), MAX_PENCIL_WIDTH))


def _pencil_right_vectors(
    signals: NDArray[np.float64], width: int, max_order: int
) -> NDArray[np.float64]:
    """Right singular vectors of the stacked Hankel matrices of all signals.

    Parameters
    ----------
    signals : NDArray[np.float64]
        Signals with shape (time samples, channel).
    width : int
        Pencil parameter.
    max_order : int
        Largest model order that will be requested.

    Returns
    -------
    NDArray[np.float64]
        Right singular vectors with shape (width + 1, <= max_order), sorted by
        decreasing singular value.

    """
    n = min(signals.shape[0], width + MAX_PENCIL_ROWS)
    stacked = np.concatenate(
        [_hankel(signals[:n, ch], width) for ch in range(signals.shape[1])], axis=0
    )
    _, _, vt = np.linalg.svd(stacked, full_matrices=False)
    return vt[: min(max_order, vt.shape[0])].T


def _pencil_poles(v: NDArray[np.float64], order: int) -> NDArray[np.complex128]:
    """z-plane poles from the first `order` right singular vectors [1]."""
    vm = v[:, :order]
    return np.linalg.eigvals(np.linalg.pinv(vm[:-1]) @ vm[1:])


def _matrix_pencil_poles(
    signals: NDArray[np.float64], order: int, pencil_fraction: float
) -> NDArray[np.complex128]:
    """z-plane poles of a matrix pencil fit with common poles for all
    channels of `signals` (time samples, channel)."""
    if signals.ndim == 1:
        signals = signals[:, None]
    width = _pencil_width(signals.shape[0], pencil_fraction)
    assert width > order, (
        "The pencil parameter must be larger than the order. Use a longer "
        + "response or a larger pencil fraction"
    )
    return _pencil_poles(_pencil_right_vectors(signals, width, order), order)


def _lscf_reduced_matrix(
    omega_rad: NDArray[np.float64],
    h: NDArray[np.complex128],
    order: int,
    dt: float,
) -> NDArray[np.float64]:
    """Reduced normal equations M = sum_o (T_o - S_o^T R^-1 S_o) of the
    right matrix-fraction model with polynomial basis exp(j omega dt r), r =
    0, ..., order [2].

    Parameters
    ----------
    omega_rad : NDArray[np.float64]
        Angular frequencies with shape (frequency,).
    h : NDArray[np.complex128]
        Frequency responses with shape (frequency, output, input).
    order : int
        Polynomial order.
    dt : float
        Sampling time of the basis. The fitted band must lie within
        [0, 1/(2 dt)].

    """
    n_f, n_out, m = h.shape
    basis = np.exp(1j * omega_rad[:, None] * dt * np.arange(order + 1)[None, :])
    r_inv = np.linalg.pinv((basis.conj().T @ basis).real)
    size = m * (order + 1)
    total = np.zeros((size, size))
    for o in range(n_out):
        y = -(basis[:, :, None] * h[:, o, None, :]).reshape(n_f, size)
        s = (basis.conj().T @ y).real
        total += (y.conj().T @ y).real - s.T @ r_inv @ s
    return total


def _lscf_poles(
    omega_rad: NDArray[np.float64],
    h: NDArray[np.complex128],
    order: int,
    dt: float,
) -> NDArray[np.complex128]:
    """Poles (roots of the matrix denominator in the basis' z-plane) of an
    LSCF fit. `h` has shape (frequency, output, input); with several inputs,
    this is the polyreference (PolyMAX) variant."""
    if h.ndim == 1:
        h = h[:, None, None]
    elif h.ndim == 2:
        h = h[..., None]
    m = h.shape[2]
    m_red = _lscf_reduced_matrix(omega_rad, h, order, dt)
    k = m * order
    alpha = -np.linalg.lstsq(m_red[:k, :k], m_red[:k, k:], rcond=None)[0]
    companion = np.zeros((k, k))
    if order > 1:
        companion[: k - m, m:] = np.eye(k - m)
    for r in range(order):
        companion[k - m :, r * m : (r + 1) * m] = -alpha[r * m : (r + 1) * m].T
    return np.linalg.eigvals(companion)


def _vf_basis(
    s: NDArray[np.complex128], poles: NDArray[np.complex128]
) -> NDArray[np.complex128]:
    """Partial fractions of conjugate pole pairs with real coefficients:
    1/(s-p) + 1/(s-p*) and j/(s-p) - j/(s-p*) for every pole p in the upper
    half plane. Shape (frequency, 2 poles)."""
    direct = 1 / (s[:, None] - poles[None, :])
    conjugate = 1 / (s[:, None] - poles.conj()[None, :])
    basis: NDArray[np.complex128] = np.empty(
        (len(s), 2 * len(poles)), dtype=np.complex128
    )
    basis[:, 0::2] = direct + conjugate
    basis[:, 1::2] = 1j * (direct - conjugate)
    return basis


def _stack_real(x: NDArray[np.complex128]) -> NDArray[np.float64]:
    """Real and imaginary parts stacked along the first axis."""
    return np.concatenate([x.real, x.imag])


def _vf_initial_poles(
    n_pairs: int, omega_min: float, omega_max: float
) -> NDArray[np.complex128]:
    """Lightly damped poles spread over the band (rad/s)."""
    beta = np.linspace(omega_min, omega_max, n_pairs)
    return -beta / 100 + 1j * beta


def _vf_add_pairs(
    poles: NDArray[np.complex128], n_pairs: int, omega_min: float, omega_max: float
) -> NDArray[np.complex128]:
    """Extend the poles to n_pairs by placing new lightly damped poles in the
    largest frequency gaps."""
    poles = poles.copy()
    while len(poles) < n_pairs:
        edges = np.sort(np.concatenate([[omega_min, omega_max], poles.imag]))
        gap = int(np.argmax(np.diff(edges)))
        beta = 0.5 * (edges[gap] + edges[gap + 1])
        poles = np.append(poles, -beta / 100 + 1j * beta)
    return poles


def _vf_relocate(
    s: NDArray[np.complex128],
    h: NDArray[np.complex128],
    poles: NDArray[np.complex128],
    n_iterations: int,
) -> NDArray[np.complex128]:
    """Relaxed vector fitting [4], [5] with common poles for all responses,
    using the fast QR-based solution [6].

    Parameters
    ----------
    s : NDArray[np.complex128]
        j omega with shape (frequency,).
    h : NDArray[np.complex128]
        Responses with shape (frequency, response).
    poles : NDArray[np.complex128]
        Starting poles (upper half plane, rad/s).
    n_iterations : int
        Number of pole relocations.

    Returns
    -------
    NDArray[np.complex128]
        Relocated stable poles in the upper half plane. Real zeros of the
        weighting function are replaced by new starting poles.

    """
    n_pairs = len(poles)
    n_f, n_responses = h.shape
    omega_min, omega_max = float(s[0].imag), float(s[-1].imag)
    scale = np.sqrt(np.sum(np.abs(h) ** 2)) / n_f
    for _ in range(n_iterations):
        basis = _vf_basis(s, poles)
        numerator = np.column_stack([basis, np.ones(n_f), s])
        weighting = np.column_stack([basis, np.ones(n_f)])
        n_num = numerator.shape[1]
        rows = []
        for k in range(n_responses):
            r = np.linalg.qr(
                _stack_real(np.column_stack([numerator, -h[:, k, None] * weighting])),
                mode="r",
            )
            rows.append(r[n_num:, n_num:])
        relaxation = np.sum(weighting, axis=0).real * scale * n_responses
        lhs = np.vstack([*rows, relaxation[None, :]])
        rhs = np.zeros(lhs.shape[0])
        rhs[-1] = n_f * scale * n_responses
        x = np.linalg.lstsq(lhs, rhs, rcond=None)[0]
        c, d = x[:-1], x[-1]
        if abs(d) < 1e-8:
            d = 1e-8 if d >= 0 else -1e-8
        system = np.zeros((2 * n_pairs, 2 * n_pairs))
        b = np.zeros(2 * n_pairs)
        for k, p in enumerate(poles):
            system[2 * k : 2 * k + 2, 2 * k : 2 * k + 2] = [
                [p.real, p.imag],
                [-p.imag, p.real],
            ]
            b[2 * k] = 2.0
        zeros = np.linalg.eigvals(system - np.outer(b, c) / d)
        zeros = zeros[zeros.imag > 0]
        poles = -np.abs(zeros.real) + 1j * zeros.imag
        poles = _vf_add_pairs(poles, n_pairs, omega_min, omega_max)
    return poles


def _vf_peak_amplitudes(
    s: NDArray[np.complex128],
    h: NDArray[np.complex128],
    poles: NDArray[np.complex128],
) -> NDArray[np.float64]:
    """Largest peak magnitude |residue| / decay rate of every pole over all
    responses (frequency, response), from a linear fit with fixed poles."""
    basis = np.column_stack([_vf_basis(s, poles), np.ones(len(s)), s])
    x = np.linalg.lstsq(_stack_real(basis), _stack_real(h), rcond=None)[0]
    residues = x[0 : 2 * len(poles) : 2] + 1j * x[1 : 2 * len(poles) : 2]
    return np.max(np.abs(residues), axis=1) / np.maximum(-poles.real, 1e-12)


def _split_poles(
    poles_z: NDArray[np.complex128],
) -> tuple[NDArray[np.complex128], NDArray[np.float64]]:
    """Complex poles in the upper half plane (one per conjugate pair) and real
    poles."""
    poles_z = np.asarray(poles_z, dtype=np.complex128)
    tol = 1e-12 * np.maximum(np.abs(poles_z), 1e-300)
    real = np.abs(poles_z.imag) <= tol
    return poles_z[~real & (poles_z.imag > 0)], poles_z[real].real


def _parallel_fit(
    time_data: NDArray[np.float64],
    pairs: NDArray[np.complex128],
    reals: NDArray[np.float64],
    n_direct: int,
) -> tuple[NDArray[np.complex128], NDArray[np.float64], NDArray[np.float64]]:
    """Least-squares fit of

        H(z) = sum_k [r_k / (1 - p_k z^-1) + r_k* / (1 - p_k* z^-1)]
               + sum_l g_l / (1 - q_l z^-1) + sum_m d_m z^-m

    to the spectrum of `time_data`. This partial-fraction basis stays well
    conditioned for clustered poles, unlike polynomial coefficients.

    Returns
    -------
    residues : NDArray[np.complex128]
        r_k of the complex pole pairs.
    real_residues : NDArray[np.float64]
        g_l of the real poles.
    direct : NDArray[np.float64]
        d_m, m = 0, ..., n_direct - 1.

    """
    spec = np.fft.rfft(time_data)
    zinv = np.exp(-1j * np.linspace(0, np.pi, len(spec)))[:, None]
    p = pairs[None, :]
    cols = [
        1 / (1 - p * zinv) + 1 / (1 - np.conj(p) * zinv),
        1j / (1 - p * zinv) - 1j / (1 - np.conj(p) * zinv),
        1 / (1 - reals[None, :] * zinv),
        zinv ** np.arange(n_direct)[None, :],
    ]
    basis = np.concatenate(cols, axis=1)
    a_real = np.vstack([basis.real, basis.imag])
    target = np.concatenate([spec.real, spec.imag])
    scale = np.linalg.norm(a_real, axis=0)
    scale[scale == 0] = 1.0
    x = np.linalg.lstsq(a_real / scale, target, rcond=None)[0] / scale
    k, n_r = len(pairs), len(reals)
    return x[:k] + 1j * x[k : 2 * k], x[2 * k : 2 * k + n_r], x[2 * k + n_r :]


def _zpk_from_partial_fractions(
    pairs: NDArray[np.complex128],
    residues: NDArray[np.complex128],
    reals: NDArray[np.float64],
    real_residues: NDArray[np.float64],
    direct: NDArray[np.float64],
) -> tuple[NDArray[np.complex128], NDArray[np.complex128], float]:
    """Zeros, poles and gain (positive powers of z) of the partial-fraction
    model of `_parallel_fit()`.

    The zeros are the finite generalized eigenvalues of the system matrix of a
    real state-space realization (as in vector fitting), so that no polynomial
    is ever formed.

    """
    n = 2 * len(pairs) + len(reals) + max(len(direct) - 1, 0)
    a = np.zeros((n, n))
    b = np.zeros(n)
    c = np.zeros(n)
    d = float(np.sum(2 * residues.real) + np.sum(real_residues))
    i = 0
    for p, r in zip(pairs, residues, strict=True):
        g = r * p
        a[i : i + 2, i : i + 2] = [[p.real, p.imag], [-p.imag, p.real]]
        b[i] = 1.0
        c[i : i + 2] = [2 * g.real, 2 * g.imag]
        i += 2
    for p, r in zip(reals, real_residues, strict=True):
        a[i, i] = p
        b[i] = 1.0
        c[i] = r * p
        i += 1
    if len(direct) > 0:
        d += float(direct[0])
        n_delay = len(direct) - 1
        if n_delay > 0:
            b[i] = 1.0
            for j in range(1, n_delay):
                a[i + j, i + j - 1] = 1.0
            c[i:] = direct[1:]

    poles = np.concatenate(
        [
            pairs,
            np.conj(pairs),
            reals.astype(np.complex128),
            np.zeros(n - len(pairs) * 2 - len(reals)),
        ]
    )
    if n == 0:
        return np.array([], dtype=np.complex128), poles, d

    system = np.block([[a, b[:, None]], [c[None, :], np.array([[d]])]])
    mass = np.zeros((n + 1, n + 1))
    mass[:n, :n] = np.eye(n)
    zeros = eigvals(system, mass)
    zeros = zeros[np.isfinite(zeros)]
    z0 = np.exp(1j * np.pi * 0.987654321)
    h0 = d + np.sum(c * np.linalg.solve(z0 * np.eye(n) - a, b))
    ratio = (
        np.prod(z0 - poles) / np.prod(z0 - zeros) if len(zeros) else np.prod(z0 - poles)
    )
    k = float(np.real(h0 * ratio))
    return zeros.astype(np.complex128), poles, k


def _zpk_for_poles(
    time_data: NDArray[np.float64], order_b: int, poles_z: NDArray[np.complex128]
) -> tuple[NDArray[np.complex128], NDArray[np.complex128], float]:
    """Zeros, poles and gain of a filter with given poles whose numerator (of
    order `order_b` in z^-1) is fitted to `time_data` by least squares.

    For `order_b >= len(poles) - 1`, the numerator is fitted in a
    partial-fraction basis (robust). Lower numerator orders constrain the
    model and are fitted with polynomial coefficients; these are only
    well conditioned for low `order_b` (e.g., 0 for an all-pole model).

    """
    order_a = len(poles_z)
    if order_b >= order_a - 1:
        pairs, reals = _split_poles(poles_z)
        residues, real_residues, direct = _parallel_fit(
            time_data, pairs, reals, order_b - order_a + 1
        )
        return _zpk_from_partial_fractions(
            pairs, residues, reals, real_residues, direct
        )

    spec = np.fft.rfft(time_data)
    zinv = np.exp(-1j * np.linspace(0, np.pi, len(spec)))
    denominator = np.prod(1.0 - poles_z[None, :] * zinv[:, None], axis=1)
    basis = zinv[:, None] ** np.arange(order_b + 1)[None, :] / denominator[:, None]
    a_real = np.vstack([basis.real, basis.imag])
    target = np.concatenate([spec.real, spec.imag])
    scale = np.linalg.norm(a_real, axis=0)
    scale[scale == 0] = 1.0
    b = np.linalg.lstsq(a_real / scale, target, rcond=None)[0] / scale

    nonzero = np.flatnonzero(b)
    if len(nonzero) == 0:
        return np.array([], dtype=np.complex128), poles_z, 0.0
    delay = int(nonzero[0])
    b = b[delay:]
    zeros = np.roots(b).astype(np.complex128)
    excess = order_a - (len(b) - 1) - delay
    if excess > 0:
        zeros = np.concatenate([zeros, np.zeros(excess)])
    elif excess < 0:
        poles_z = np.concatenate([poles_z, np.zeros(-excess)])
    return zeros, poles_z, float(b[0])


def _join_drifting(
    clusters: list[list[int]],
    pole_of: Callable[[list[int]], complex],
    orders_of: Callable[[list[int]], set[int]],
    per_order: list[NDArray[np.complex128]],
    frequency_tolerance: float,
    damping_tolerance: float,
) -> list[list[int]]:
    """Join clusters that belong to a single mode. The decay rate of its pole
    can drift over the model orders by more than the tolerance, which splits
    it. Two modes of similar frequency are kept: most orders of the smaller
    cluster have a pole for each of them.

    Parameters
    ----------
    clusters : list[list[int]]
        Indices of the members of each cluster.
    pole_of : Callable[[list[int]], complex]
        Pole of a cluster.
    orders_of : Callable[[list[int]], set[int]]
        Indices of the model orders of a cluster.
    per_order : list[NDArray[np.complex128]]
        All poles of each order, stable or not.
    frequency_tolerance, damping_tolerance : float
        Relative tolerances of the stabilization.

    Returns
    -------
    list[list[int]]
        Clusters, one for each mode.

    """

    def are_one(a: list[int], b: list[int]) -> bool:
        pa, pb = pole_of(a), pole_of(b)
        f_lo, f_hi = sorted((pa.imag, pb.imag))
        if f_hi - f_lo > frequency_tolerance * f_lo:
            return False
        s_lo, s_hi = sorted((-pa.real, -pb.real))
        f_margin = frequency_tolerance * f_lo
        s_margin = 1.0 + 2.0 * damping_tolerance
        smaller = min(orders_of(a), orders_of(b), key=len)
        both = 0
        for k in smaller:
            f, sigma = per_order[k].imag, -per_order[k].real
            near = (f >= f_lo - f_margin) & (f <= f_hi + f_margin)
            near &= (sigma >= s_lo / s_margin) & (sigma <= s_hi * s_margin)
            both += int(np.sum(near) > 1)
        return 2 * both < len(smaller)

    clusters = list(clusters)
    while True:
        pairs = [
            (abs(pole_of(a) - pole_of(b)), i, j)
            for i, a in enumerate(clusters)
            for j, b in enumerate(clusters[:i])
            if are_one(a, b)
        ]
        if not pairs:
            return clusters
        _, i, j = min(pairs)  # the closest ones first
        clusters[j] = clusters[j] + clusters.pop(i)


def _stabilize(
    per_order: list[NDArray[np.complex128]],
    frequency_tolerance: float,
    damping_tolerance: float,
    min_stable_orders: int,
) -> tuple[list[NDArray[np.bool_]], NDArray[np.complex128], NDArray[np.int64]]:
    """Stabilization over model orders.

    A pole is stable when the previous order has a pole within the relative
    frequency and decay-rate tolerances. Stable poles are clustered by
    frequency and decay rate; every cluster that spans at least
    `min_stable_orders` orders yields one pole (median frequency and decay).
    Clusters among which the decay rate of a single pole drifted are joined.

    Parameters
    ----------
    per_order : list[NDArray[np.complex128]]
        Continuous poles (upper half plane) for each order, in ascending
        order.
    frequency_tolerance : float
        Relative frequency tolerance.
    damping_tolerance : float
        Relative tolerance of the decay rate.
    min_stable_orders : int
        Minimum number of orders of a cluster.

    Returns
    -------
    stable : list[NDArray[np.bool_]]
        Stability mask for the poles of each order.
    poles_s : NDArray[np.complex128]
        Clustered poles sorted by frequency.
    stable_orders : NDArray[np.int64]
        Number of orders in each cluster.

    """
    stable_masks: list[NDArray[np.bool_]] = []
    stable_f, stable_sigma, stable_order = [], [], []
    for k, s in enumerate(per_order):
        f, sigma = s.imag, -s.real
        mask: NDArray[np.bool_] = np.zeros(len(s), dtype=bool)
        if k > 0 and len(s) > 0 and len(per_order[k - 1]) > 0:
            prev = per_order[k - 1]
            df = np.abs(f[:, None] - prev.imag[None, :])
            dsig = np.abs(sigma[:, None] - (-prev.real)[None, :])
            mask = np.any(
                (df < frequency_tolerance * f[:, None])
                & (dsig < damping_tolerance * sigma[:, None]),
                axis=1,
            )
        stable_masks.append(mask)
        stable_f.extend(f[mask])
        stable_sigma.extend(sigma[mask])
        stable_order.extend([k] * int(mask.sum()))

    clusters: list[list[int]] = []
    centres: list[tuple[float, float]] = []
    for i in np.argsort(stable_f):
        best, best_dist = -1, np.inf
        for c, (fc, sc) in enumerate(centres):
            dist = abs(stable_f[i] - fc)
            if dist > frequency_tolerance * fc or dist >= best_dist:
                continue
            if abs(stable_sigma[i] - sc) > 2 * damping_tolerance * max(
                sc, stable_sigma[i]
            ):
                continue
            best, best_dist = c, dist
        if best < 0:
            clusters.append([int(i)])
            centres.append((stable_f[i], stable_sigma[i]))
        else:
            clusters[best].append(int(i))
            members = clusters[best]
            centres[best] = (
                float(np.median([stable_f[j] for j in members])),
                float(np.median([stable_sigma[j] for j in members])),
            )

    def orders_of(members: list[int]) -> set[int]:
        return {stable_order[j] for j in members}

    def pole_of(members: list[int]) -> complex:
        return complex(
            -np.median([stable_sigma[j] for j in members]),
            np.median([stable_f[j] for j in members]),
        )

    clusters = [c for c in clusters if len(orders_of(c)) >= min_stable_orders]
    clusters = _join_drifting(
        clusters,
        pole_of,
        orders_of,
        per_order,
        frequency_tolerance,
        damping_tolerance,
    )
    poles = [pole_of(c) for c in clusters]
    counts = [len(orders_of(c)) for c in clusters]
    order = np.argsort(np.imag(poles)) if poles else np.array([], dtype=int)
    return (
        stable_masks,
        np.asarray(poles, dtype=np.complex128)[order],
        np.asarray(counts, dtype=np.int64)[order],
    )


def _indicator_peaks(
    f: NDArray[np.float64],
    power: NDArray[np.float64],
    prominence_db: float,
    min_distance_hz: float,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Peaks of a power-like indicator curve.

    Returns
    -------
    frequency_hz : NDArray[np.float64]
        Peak frequencies (parabolic interpolation on the dB curve).
    decay_rate_1_per_s : NDArray[np.float64]
        sigma = pi * (half-power bandwidth). NaN where the curve does not
        fall to half power on both sides before rising again.

    """
    y_db = 10 * np.log10(np.maximum(power, 1e-300))
    df = f[1] - f[0]
    distance = max(int(np.ceil(min_distance_hz / df)), 1)
    idx, _ = find_peaks(y_db, prominence=prominence_db, distance=distance)
    freqs = np.array([_interpolate_peak(f, y_db, i) for i in idx])
    sigmas = np.array([_half_power_decay(f, power, i) for i in idx])
    return freqs.astype(np.float64), sigmas.astype(np.float64)


def _interpolate_peak(
    f: NDArray[np.float64], y_db: NDArray[np.float64], i: int
) -> float:
    """Parabolic interpolation of a peak position on a dB curve."""
    if 0 < i < y_db.size - 1:
        a, b, c = y_db[i - 1], y_db[i], y_db[i + 1]
        denominator = a - 2 * b + c
        if denominator < 0:
            return float(f[i] + 0.5 * (a - c) / denominator * (f[1] - f[0]))
    return float(f[i])


def _half_power_decay(
    f: NDArray[np.float64], power: NDArray[np.float64], i: int
) -> float:
    """sigma = pi * delta f from the half-power bandwidth of a peak, or NaN."""
    half = power[i] / 2
    lo = i
    while lo > 0 and power[lo] > half:
        if power[lo - 1] > power[lo]:
            return np.nan
        lo -= 1
    hi = i
    while hi < power.size - 1 and power[hi] > half:
        if power[hi + 1] > power[hi]:
            return np.nan
        hi += 1
    if power[lo] > half or power[hi] > half:
        return np.nan

    def cross(a: int, b: int) -> float:
        return float(f[a] + (half - power[a]) * (f[b] - f[a]) / (power[b] - power[a]))

    width = cross(hi - 1, hi) - cross(lo, lo + 1)
    return float(np.pi * width) if width > 0 else np.nan


def _modal_basis(
    omega_rad: NDArray[np.float64],
    poles_s: NDArray[np.complex128],
    residual_terms: bool,
) -> NDArray[np.complex128]:
    """Columns for Re{R} and Im{R} of every mode pair, followed (optionally)
    by the residual terms 1, j omega (modes above the band) and 1/(j omega),
    1/(j omega)^2 (modes below the band)."""
    jw = 1j * omega_rad[:, None]
    p = poles_s[None, :]
    cols = [
        1 / (jw - p) + 1 / (jw - np.conj(p)),
        1j / (jw - p) - 1j / (jw - np.conj(p)),
    ]
    if residual_terms:
        cols += [np.ones((omega_rad.size, 1), dtype=np.complex128), jw]
        cols += [1 / jw, 1 / jw**2]
    return np.concatenate(cols, axis=1)


def _fit_residues(
    omega_rad: NDArray[np.float64],
    h: NDArray[np.complex128],
    poles_s: NDArray[np.complex128],
    residual_terms: bool,
) -> tuple[NDArray[np.complex128], NDArray[np.float64], NDArray[np.float64]]:
    """Least-squares residues for fixed poles.

    Parameters
    ----------
    omega_rad : NDArray[np.float64]
        Angular frequencies (without 0) with shape (frequency,).
    h : NDArray[np.complex128]
        Responses with shape (frequency, channel).
    poles_s : NDArray[np.complex128]
        Continuous poles (upper half plane) with shape (mode,).
    residual_terms : bool
        Fit the residual terms for out-of-band modes.

    Returns
    -------
    residues : NDArray[np.complex128]
        Shape (mode, channel).
    upper : NDArray[np.float64]
        Coefficients of 1 and j omega with shape (2, channel).
    lower : NDArray[np.float64]
        Coefficients of 1/(j omega) and 1/(j omega)^2 with shape (2, channel).

    """
    k = len(poles_s)
    basis = _modal_basis(omega_rad, poles_s, residual_terms)
    a_real = np.concatenate([basis.real, basis.imag], axis=0)
    b_real = np.concatenate([h.real, h.imag], axis=0)
    scale = np.linalg.norm(a_real, axis=0)
    scale[scale == 0] = 1.0
    x = np.linalg.lstsq(a_real / scale, b_real, rcond=None)[0] / scale[:, None]
    residues = x[:k] + 1j * x[k : 2 * k]
    n_ch = h.shape[1]
    upper = x[2 * k : 2 * k + 2] if residual_terms else np.zeros((2, n_ch))
    lower = x[2 * k + 2 : 2 * k + 4] if residual_terms else np.zeros((2, n_ch))
    return residues, upper, lower


def _synthesize_modal(
    omega_rad: NDArray[np.float64],
    poles_s: NDArray[np.complex128],
    residues: NDArray[np.complex128],
    upper: NDArray[np.float64] | None,
    lower: NDArray[np.float64] | None,
) -> NDArray[np.complex128]:
    """Modal frequency response with shape (frequency, channel)."""
    jw = 1j * omega_rad[:, None]
    response = np.zeros((len(omega_rad), residues.shape[1]), dtype=np.complex128)
    for p, r in zip(poles_s, residues, strict=True):
        response += r[None, :] / (jw - p) + np.conj(r)[None, :] / (jw - np.conj(p))
    if upper is not None:
        response += upper[0][None, :] + upper[1][None, :] * jw
    if lower is not None:
        with np.errstate(divide="ignore", invalid="ignore"):
            response += lower[0][None, :] / jw + lower[1][None, :] / jw**2
    return response
