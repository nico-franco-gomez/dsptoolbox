"""
Modal analysis: identification of modes (poles) and their residues from a set
of impulse responses or spectra arranged as a frequency response function (FRF)
matrix.
"""

from collections.abc import Iterable, Iterator

import numpy as np
from numpy.typing import NDArray

from ..classes import ImpulseResponse, Spectrum
from ..helpers.ar_estimation import ArmaMethod, _ar_denominator
from ..helpers.modal_estimation import (
    _band_decimate,
    _decimation_factor,
    _fit_residues,
    _indicator_peaks,
    _lscf_poles,
    _pencil_poles,
    _pencil_right_vectors,
    _pencil_width,
    _poles_in_band,
    _reflect_unstable,
    _stabilize,
    _vf_add_pairs,
    _vf_initial_poles,
    _vf_peak_amplitudes,
    _vf_relocate,
)
from ..helpers.other import find_nearest_points_index_in_vector
from ..standard.enums import FrequencySpacing
from .modal_estimators import (
    CMIF,
    LSCF,
    AutoRegressive,
    MatrixPencil,
    StabilityCriteria,
    VectorFitting,
)
from .modal_model import ModalModel, ModeIdentification, OrderPoles, StabilizationOrder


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


ParametricEstimator = MatrixPencil | LSCF | VectorFitting | AutoRegressive


ModeEstimator = CMIF | MatrixPencil | LSCF | VectorFitting | AutoRegressive


FrfData = ImpulseResponse | list[ImpulseResponse] | Spectrum | list[Spectrum]


def _split_inputs(data: FrfData) -> tuple[list[ImpulseResponse], list[Spectrum]]:
    """Impulse responses or complex spectra (one per input). Exactly one of the
    returned lists is not empty."""
    items: list = list(data) if isinstance(data, list) else [data]
    assert len(items) > 0, "At least one input is needed"
    if isinstance(items[0], Spectrum):
        spectra: list[Spectrum] = items
        for sp in spectra:
            assert type(sp) is Spectrum, "Do not mix spectra and impulse responses"
            assert sp.is_complex, "Spectra must be complex"
            assert sp.number_of_channels == spectra[0].number_of_channels, (
                "All spectra must have the same number of channels"
            )
            assert np.array_equal(
                sp.frequency_vector_hz, spectra[0].frequency_vector_hz
            ), "All spectra must have the same frequency vector"
        return [], spectra
    irs: list[ImpulseResponse] = items
    for ir in irs:
        assert type(ir) is ImpulseResponse, (
            "Only impulse responses or spectra are valid"
        )
        assert ir.sampling_rate_hz == irs[0].sampling_rate_hz, (
            "Sampling rates do not match"
        )
        assert ir.number_of_channels == irs[0].number_of_channels, (
            "All impulse responses must have the same number of channels"
        )
        assert ir.length_samples == irs[0].length_samples, (
            "All impulse responses must have the same length"
        )
    return irs, []


def _check_range(
    f_range_hz: tuple[float, float],
    irs: list[ImpulseResponse],
    spectra: list[Spectrum],
) -> None:
    assert len(f_range_hz) == 2, (
        "Range of frequencies must have a minimum and a maximum value"
    )
    upper = (
        irs[0].sampling_rate_hz / 2
        if irs
        else float(spectra[0].frequency_vector_hz[-1])
    )
    assert 0 <= f_range_hz[0] < f_range_hz[1] <= upper, (
        "Frequency range must be ascending and between 0 Hz and Nyquist (or the "
        + "highest frequency of the spectra)"
    )


def _time_matrix(irs: list[ImpulseResponse]) -> NDArray[np.float64]:
    """Time data with shape (time samples, output, input)."""
    return np.stack([ir.time_data for ir in irs], axis=-1)


def _frf_matrix(
    irs: list[ImpulseResponse],
    spectra: list[Spectrum],
    f_range_hz: tuple[float, float] | None,
    frequency_resolution_hz: float | None,
) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
    """Frequency vector and FRF matrix with shape (frequency, output, input).
    `frequency_resolution_hz` only applies to impulse responses."""
    if spectra:
        f = spectra[0].frequency_vector_hz
        h = np.stack([sp.spectral_data for sp in spectra], axis=-1)
        if f_range_hz is not None:
            band = (f >= f_range_hz[0]) & (f <= f_range_hz[1])
            f, h = f[band], h[band]
        return f, h.astype(np.complex128)

    fs = irs[0].sampling_rate_hz
    length = irs[0].length_samples
    n_fft = length
    if frequency_resolution_hz is not None:
        n_fft = max(length, int(np.ceil(fs / frequency_resolution_hz)))
    h = np.fft.rfft(_time_matrix(irs), n=n_fft, axis=0)
    f = np.fft.rfftfreq(n_fft, 1 / fs)
    if f_range_hz is not None:
        ids = find_nearest_points_index_in_vector(f_range_hz, f)
        f = f[ids[0] : ids[1] + 1]
        h = h[ids[0] : ids[1] + 1]
    return f, h


def _order_poles(
    order: int,
    s: NDArray[np.complex128],
    reflected: NDArray[np.bool_],
    f_min: float,
    f_max: float,
) -> OrderPoles:
    idx = _poles_in_band(s, f_min, f_max)
    return OrderPoles(order, s[idx], reflected[idx])


def _empty(order: int) -> OrderPoles:
    return OrderPoles(
        order, np.array([], dtype=np.complex128), np.array([], dtype=bool)
    )


def _warp(
    signals: NDArray[np.float64], sampling_rate_hz: float, warping_factor: float
) -> NDArray[np.float64]:
    """Warped signals (time samples, channel), stretched to keep the decay of
    the low frequencies."""
    from ..standard.enums import WarpingFactor
    from ..transforms import warp

    stretch = (1 + abs(warping_factor)) / (1 - abs(warping_factor))
    ir = ImpulseResponse(
        None, signals, int(round(sampling_rate_hz)), constrain_amplitude=False
    )
    warped = warp(
        ir,
        WarpingFactor.Custom.with_factor(warping_factor),
        shift_ir=False,
        total_length=int(signals.shape[0] * stretch),
    )
    return warped.time_data


def _vector_fitting_orders(
    irs: list[ImpulseResponse],
    spectra: list[Spectrum],
    estimator: VectorFitting,
    f_min: float,
    f_max: float,
) -> Iterator[OrderPoles]:
    """Poles of every order of the vector fitting estimator."""
    f, h = _frf_matrix(irs, spectra, (f_min, f_max), estimator.frequency_resolution_hz)
    positive = f > 0
    f = f[positive]
    h = h[positive].reshape(len(f), -1)
    rms = np.sqrt(np.mean(np.abs(h) ** 2, axis=0))
    h = h / np.maximum(rms, 1e-300)[None, :]
    s = 2j * np.pi * f
    omega_min, omega_max = 2 * np.pi * f[0], 2 * np.pi * f[-1]
    poles: NDArray[np.complex128] | None = None
    for order in estimator.orders:
        n_pairs = order // 2
        if 2 * len(f) < 4 * n_pairs + 3:
            poles = None
            yield _empty(order)
            continue
        if poles is None or len(poles) > n_pairs:
            start = _vf_initial_poles(n_pairs, omega_min, omega_max)
            n_iterations = 3 * estimator.n_iterations
        else:
            start = _vf_add_pairs(poles, n_pairs, omega_min, omega_max)
            n_iterations = estimator.n_iterations
        try:
            poles = _vf_relocate(s, h, start, n_iterations)
        except np.linalg.LinAlgError:
            poles = None
            yield _empty(order)
            continue
        kept = poles
        if estimator.amplitude_range_db is not None:
            in_band = _poles_in_band(poles, f_min, f_max)
            if len(in_band) > 0:
                peak = _vf_peak_amplitudes(s, h, poles)
                limit = peak[in_band].max() * 10 ** (-estimator.amplitude_range_db / 20)
                kept = poles[peak >= limit]
        yield _order_poles(order, kept, np.zeros(len(kept), dtype=bool), f_min, f_max)


def iter_poles(
    data: FrfData,
    estimator: ParametricEstimator,
    f_range_hz: tuple[float, float],
) -> Iterator[OrderPoles]:
    """Estimate the poles for every model order of a parametric estimator.
    This is the raw data of a stabilization diagram. Since it is a generator,
    the caller can stop (or report progress) between orders.

    Parameters
    ----------
    data : `ImpulseResponse`, `Spectrum` or a list of them
        A single `ImpulseResponse` (or complex `Spectrum`) is interpreted as
        one input (e.g., a source) with its channels as outputs (e.g.,
        receivers). A list is interpreted as one element per input, all of them
        with the same outputs (channels) and sampling rate and length (or
        frequency vector). The IRs should start at their onset and be trimmed
        before the noise floor dominates. Spectra are only valid for `LSCF`
        and `VectorFitting`.
    estimator : `MatrixPencil`, `LSCF`, `VectorFitting` or `AutoRegressive`
        Estimator and its settings, including the model orders.
    f_range_hz : tuple[float, float]
        Band of interest. It defines the decimation (time-domain estimators)
        or the fitted frequencies (`LSCF`, `VectorFitting`). Only poles
        within it are returned.

    Yields
    ------
    OrderPoles
        Model order, poles in the band and the mask of reflected poles. Orders
        that do not fit the (decimated) length of the IRs yield no poles.

    """
    irs, spectra = _split_inputs(data)
    _check_range(f_range_hz, irs, spectra)
    f_min, f_max = f_range_hz

    if isinstance(estimator, LSCF):
        f, h = _frf_matrix(irs, spectra, f_range_hz, estimator.frequency_resolution_hz)
        rms = np.sqrt(np.mean(np.abs(h) ** 2, axis=0))
        h = h / np.maximum(rms, 1e-300)[None, ...]
        dt = 1.0 / (2.0 * f_max)
        for order in estimator.orders:
            try:
                z = _lscf_poles(2 * np.pi * f, h, order, dt)
            except np.linalg.LinAlgError:
                yield _empty(order)
                continue
            z = z[(np.abs(z) < 1) & (np.abs(z) > 0)]
            yield _order_poles(
                order, np.log(z) / dt, np.zeros(len(z), dtype=bool), f_min, f_max
            )
        return

    if isinstance(estimator, VectorFitting):
        yield from _vector_fitting_orders(irs, spectra, estimator, f_min, f_max)
        return

    assert isinstance(estimator, (MatrixPencil, AutoRegressive)), (
        f"{type(estimator).__name__} is not a parametric estimator"
    )
    assert irs, f"{type(estimator).__name__} needs impulse responses, not spectra"
    fs = irs[0].sampling_rate_hz
    factor = _decimation_factor(fs, f_max, estimator.oversampling)
    fs_d = fs / factor
    td = _time_matrix(irs)
    signals = _band_decimate(td.reshape(td.shape[0], -1), factor)

    if isinstance(estimator, MatrixPencil):
        width = _pencil_width(signals.shape[0], estimator.pencil_fraction)
        assert width > estimator.orders[0] and signals.shape[0] - width >= 2, (
            "The (decimated) impulse responses are too short for these orders"
        )
        v = _pencil_right_vectors(signals, width, max(estimator.orders))
        for order in estimator.orders:
            if order > v.shape[1] or order >= width:
                yield _empty(order)
                continue
            z, reflected = _reflect_unstable(_pencil_poles(v, order))
            nonzero = np.abs(z) > 0
            yield _order_poles(
                order, np.log(z[nonzero]) * fs_d, reflected[nonzero], f_min, f_max
            )
        return

    if estimator.warping_factor != 0.0:
        signals = _warp(signals, fs_d, estimator.warping_factor)
    assert signals.shape[0] > estimator.orders[0], (
        "The (decimated) impulse responses are too short for these orders"
    )
    polynomial_only = estimator.method in (ArmaMethod.YuleWalker, ArmaMethod.Burg)
    lam = estimator.warping_factor
    for order in estimator.orders:
        if order >= signals.shape[0]:
            yield _empty(order)
            continue
        order_b = 0 if polynomial_only else max(order - estimator.numerator_offset, 0)
        found, flags = [], []
        for ch in range(signals.shape[1]):
            try:
                with np.errstate(all="ignore"):
                    a = _ar_denominator(
                        signals[:, ch],
                        order,
                        order_b,
                        estimator.method,
                        estimator.n_iterations_steiglitz_mcbride,
                    )
                if not np.all(np.isfinite(a)):
                    continue
                z, reflected = _reflect_unstable(np.roots(a))
            except (np.linalg.LinAlgError, ValueError):
                continue
            if lam != 0.0:
                z = (z - lam) / (1 - lam * z)
            nonzero = np.abs(z) > 0
            found.append(np.log(z[nonzero]) * fs_d)
            flags.append(reflected[nonzero])
        if not found:
            yield _empty(order)
            continue
        yield _order_poles(
            order, np.concatenate(found), np.concatenate(flags), f_min, f_max
        )


def stabilize_poles(
    order_poles: Iterable[OrderPoles], stability: StabilityCriteria | None = None
) -> tuple[list[StabilizationOrder], NDArray[np.complex128], NDArray[np.int64]]:
    """Find the modes among the poles of several model orders. This is the
    second step of `identify_modes()`. Other criteria can be tried with the
    same poles, which take much longer to estimate.

    Parameters
    ----------
    order_poles : Iterable[OrderPoles]
        Poles of every model order in ascending order, from `iter_poles()`.
    stability : `StabilityCriteria`, optional
        Stabilization over model orders. `None` uses `StabilityCriteria()`.
        Default: `None`.

    Returns
    -------
    stabilization : list[StabilizationOrder]
        Stabilization diagram with an entry for every model order.
    poles_s : NDArray[np.complex128]
        Continuous poles of the modes, sorted by frequency. Their residues can
        be fitted with `modal_residues()`.
    stable_orders : NDArray[np.int64]
        Number of model orders over which each mode was stable.

    """
    if stability is None:
        stability = StabilityCriteria()
    diagram = list(order_poles)
    masks, poles_s, stable_orders = _stabilize(
        [entry.poles_s for entry in diagram],
        stability.frequency_tolerance,
        stability.damping_tolerance,
        stability.required_orders(len(diagram)),
    )
    stabilization = [
        StabilizationOrder(entry.order, entry.poles_s, entry.reflected, m)
        for entry, m in zip(diagram, masks, strict=True)
    ]
    return stabilization, poles_s, stable_orders


def modal_residues(
    data: FrfData,
    poles_s: NDArray[np.complex128],
    f_range_hz: tuple[float, float] | None = None,
    residual_terms: bool = True,
    frequency_resolution_hz: float | None = None,
) -> ModalModel:
    """Fit the residues of given poles to the FRF matrix in a band
    (least-squares frequency domain, LSFD).

    Every FRF is modelled as

        H(omega) = sum_k [R_k / (j omega - s_k) + R_k* / (j omega - s_k*)]
                   + U_0 + U_1 j omega + L_1 / (j omega) + L_2 / (j omega)^2

    with complex residues R_k and real residual terms U (modes above the band)
    and L (modes below the band). Both pairs of residual terms are needed to
    represent out-of-band modes with any residue phase. The problem is linear
    and solved for all responses at once.

    Parameters
    ----------
    data : `ImpulseResponse`, `Spectrum` or a list of them
        A single `ImpulseResponse` (or complex `Spectrum`) is interpreted as
        one input with its channels as outputs. A list is interpreted as one
        element per input. The responses should be aligned at their onset: a
        remaining delay is only partially absorbed by the complex residues.
        Spectra allow fitting FRFs that were processed in the frequency domain
        (e.g., transfer functions of `transfer_functions.compute_transfer_function()`
        or spectra with a phase correction).
    poles_s : NDArray[np.complex128]
        Continuous poles s = -sigma + j 2 pi f. Poles in the lower half plane
        are mirrored. Poles with a non-finite value get NaN residues.
    f_range_hz : tuple[float, float], optional
        Band of the fit. `None` uses all frequencies of the spectra (required
        for impulse responses). Default: `None`.
    residual_terms : bool, optional
        Fit the residual terms. Default: `True`.
    frequency_resolution_hz : float, optional
        The IRs are zero-padded to reach this resolution, but never truncated.
        Not valid for spectra. Default: `None`.

    Returns
    -------
    ModalModel

    Notes
    -----
    - The residues have the scaling of the FRFs. `ModalModel.to_ir()` assumes
      the unscaled DFT of the IRs (as obtained from impulse responses), which
      also holds for transfer functions.
    - Any frequency vector is valid. The fit weights every frequency bin
      equally, so that a logarithmic frequency vector gives more weight to the
      lower frequencies.
    - Frequency-domain processing that smooths the FRFs (e.g., short windows of
      Welch's method) widens resonances and biases the residues.

    """
    irs, spectra = _split_inputs(data)
    if spectra:
        assert frequency_resolution_hz is None, (
            "The frequency resolution only applies to impulse responses"
        )
        if f_range_hz is None:
            f_all = spectra[0].frequency_vector_hz
            f_range_hz = (float(f_all[0]), float(f_all[-1]))
    assert f_range_hz is not None, "A frequency range is needed for impulse responses"
    _check_range(f_range_hz, irs, spectra)
    poles_s = np.atleast_1d(np.asarray(poles_s, dtype=np.complex128))
    poles_s = np.where(poles_s.imag < 0, np.conj(poles_s), poles_s)
    f, h = _frf_matrix(irs, spectra, f_range_hz, frequency_resolution_hz)
    f_mask = f > 0
    f, h = f[f_mask], h[f_mask]
    assert len(f) > 0, "There are no frequencies above 0 Hz in the range"
    _, n_out, n_in = h.shape

    usable = np.isfinite(poles_s)
    residues = np.full((len(poles_s), n_out * n_in), np.nan + 0j)
    r, upper, lower = _fit_residues(
        2 * np.pi * f, h.reshape(len(f), -1), poles_s[usable], residual_terms
    )
    residues[usable] = r
    return ModalModel(
        poles_s=poles_s,
        residues=residues.reshape(-1, n_out, n_in),
        upper_residuals=upper.reshape(2, n_out, n_in) if residual_terms else None,
        lower_residuals=lower.reshape(2, n_out, n_in) if residual_terms else None,
        f_range_hz=(float(f_range_hz[0]), float(f_range_hz[1])),
    )


def identify_modes(
    data: FrfData,
    estimator: ModeEstimator,
    f_range_hz: tuple[float, float],
    stability: StabilityCriteria | None = None,
    fit_residues: bool = True,
    residual_terms: bool = True,
) -> ModeIdentification:
    """Identify the modes of an FRF matrix in a band.

    Parameters
    ----------
    data : `ImpulseResponse`, `Spectrum` or a list of them
        A single `ImpulseResponse` (or complex `Spectrum`) is interpreted as
        one input (e.g., a source) with its channels as outputs (e.g.,
        receivers). A list is interpreted as one element per input, all of them
        with the same outputs (channels) and sampling rate and length (or
        frequency vector). The IRs should start at their onset and, for the
        time-domain estimators, be trimmed before the noise floor dominates.
        Spectra are valid for the frequency-domain estimators `CMIF` (with a
        linear frequency vector), `LSCF` and `VectorFitting`.
    estimator : `CMIF`, `MatrixPencil`, `LSCF`, `VectorFitting` or
        `AutoRegressive`
        Estimator and its settings.
    f_range_hz : tuple[float, float]
        Band of interest.
    stability : `StabilityCriteria`, optional
        Stabilization over model orders (ignored for `CMIF`). `None` uses
        `StabilityCriteria()`. Default: `None`.
    fit_residues : bool, optional
        Fit the residues of the modes with `modal_residues()`. Default: `True`.
    residual_terms : bool, optional
        Fit residual terms for out-of-band modes. Default: `True`.

    Returns
    -------
    ModeIdentification

    Notes
    -----
    - `CMIF` is fast and robust, but it only resolves modes that produce a
      peak, and its decay rates come from the half-power bandwidth. With
      several inputs, the secondary curves (in the result) reveal repeated or
      closely-spaced modes.
    - The parametric estimators fit a model for every order of the estimator.
      Spurious poles change from order to order, physical poles remain:
      only poles that are stable over several orders are kept.
    - The singular values of the CMIF are invariant to a phase factor per
      output or per input (e.g., a delay per receiver or per source), but not
      to arbitrary phase differences between single responses.

    Examples
    --------
    >>> result = dsp.room_acoustics.identify_modes(
    ...     rirs, dsp.room_acoustics.MatrixPencil(), f_range_hz=(20, 200)
    ... )
    >>> result.model.frequency_hz, result.model.t60_s

    """
    irs, spectra = _split_inputs(data)
    _check_range(f_range_hz, irs, spectra)

    if isinstance(estimator, CMIF):
        if spectra:
            assert estimator.frequency_resolution_hz is None, (
                "The frequency resolution only applies to impulse responses"
            )
            assert spectra[0].frequency_vector_type == FrequencySpacing.Linear, (
                "The CMIF estimator needs a linear frequency vector"
            )
        f, h = _frf_matrix(irs, spectra, f_range_hz, estimator.frequency_resolution_hz)
        if estimator.antiresonances:
            h = 1 / h
        curves = _complex_mode_identification(h)
        freqs, sigmas = _indicator_peaks(
            f, curves[:, 0], estimator.prominence_db, estimator.min_distance_hz
        )
        poles_s = -sigmas + 2j * np.pi * freqs
        stable_orders: NDArray[np.int64] = np.zeros(len(poles_s), dtype=np.int64)
        stabilization: list[StabilizationOrder] = []
        cmif = (f, curves)
        if estimator.antiresonances:
            fit_residues = False
    else:
        stabilization, poles_s, stable_orders = stabilize_poles(
            iter_poles(data, estimator, f_range_hz), stability
        )
        cmif = None

    if fit_residues and len(poles_s) > 0:
        resolution = (
            estimator.frequency_resolution_hz
            if isinstance(estimator, (CMIF, LSCF, VectorFitting)) and not spectra
            else None
        )
        model = modal_residues(data, poles_s, f_range_hz, residual_terms, resolution)
    else:
        model = ModalModel(
            poles_s, None, None, None, (float(f_range_hz[0]), float(f_range_hz[1]))
        )
    return ModeIdentification(model, stable_orders, stabilization, cmif)
