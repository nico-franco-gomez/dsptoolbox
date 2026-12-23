"""
Modal analysis: identification of modes (poles) and their residues from a set
of impulse responses or spectra arranged as a frequency response function (FRF)
matrix.
"""

from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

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
    _parallel_fit,
    _pencil_poles,
    _pencil_right_vectors,
    _pencil_width,
    _poles_in_band,
    _reflect_unstable,
    _stabilize,
    _synthesize_modal,
    _vf_add_pairs,
    _vf_initial_poles,
    _vf_peak_amplitudes,
    _vf_relocate,
)
from ..helpers.other import find_nearest_points_index_in_vector

if TYPE_CHECKING:
    from ..realtime import ParallelFilter
from ..standard.enums import FrequencySpacing
from ._room_acoustics import _complex_mode_identification


def _check_orders(orders: tuple[int, ...]) -> None:
    assert len(orders) > 0, "At least one model order is needed"
    assert all(o >= 1 for o in orders), "Model orders must be positive"
    assert all(a < b for a, b in zip(orders[:-1], orders[1:], strict=True)), (
        "Model orders must be strictly ascending"
    )


@dataclass(frozen=True)
class CMIF:
    """Peaks of the primary complex mode indicator function (CMIF) [1].

    At every frequency, the singular values of the FRF matrix H(omega) with
    shape (outputs, inputs) are computed. Peaks of the primary curve (largest
    squared singular value) are modes. Their decay rates are obtained from the
    half-power bandwidth of the peak (NaN when it can not be determined, e.g.,
    for overlapping modes).

    Attributes
    ----------
    frequency_resolution_hz : float, optional
        The IRs are zero-padded to reach this resolution, but never truncated.
        `None` uses the natural resolution. Default: `None`.
    prominence_db : float, optional
        Minimum prominence of a peak. Default: 3.
    min_distance_hz : float, optional
        Minimum distance between peaks. Default: 1.
    antiresonances : bool, optional
        When `True`, the spectra are inverted (element-wise) so that the peaks
        are antiresonances. No residues are fitted then. Default: `False`.

    References
    ----------
    - [1]: R. J. Allemang, D. L. Brown. A complete review of the complex mode
      indicator function (CMIF) with applications. ISMA 2006.

    """

    frequency_resolution_hz: float | None = None
    prominence_db: float = 3.0
    min_distance_hz: float = 1.0
    antiresonances: bool = False

    def __post_init__(self) -> None:
        if self.frequency_resolution_hz is not None:
            assert self.frequency_resolution_hz > 0, (
                "Frequency resolution must be positive"
            )
        assert self.prominence_db >= 0, "Prominence must not be negative"
        assert self.min_distance_hz >= 0, "Minimum distance must not be negative"


@dataclass(frozen=True)
class MatrixPencil:
    """Matrix pencil fit of the IRs with common poles for all responses [1].

    The IRs are low-pass filtered and decimated to the band of interest. The
    Hankel matrices of all responses are stacked and decomposed once by an
    SVD; every model order uses the corresponding number of singular vectors.
    Poles outside the unit circle are reflected inside.

    Attributes
    ----------
    orders : tuple[int, ...], optional
        Model orders (number of poles, including conjugates) in ascending
        order. Default: 8, 12, ..., 100.
    pencil_fraction : float, optional
        Pencil parameter relative to the (decimated) IR length. It is limited
        to 1500 columns; at most 4000 rows per response are used. Default:
        0.33.
    oversampling : float, optional
        The decimated Nyquist frequency is about `oversampling` times the upper
        frequency of the band. Default: 1.3.

    References
    ----------
    - [1]: Y. Hua, T. K. Sarkar. Matrix pencil method for estimating parameters
      of exponentially damped/undamped sinusoids in noise. IEEE Transactions
      on Acoustics, Speech, and Signal Processing, vol. 38, no. 5, 1990.

    """

    orders: tuple[int, ...] = tuple(range(8, 101, 4))
    pencil_fraction: float = 0.33
    oversampling: float = 1.3

    def __post_init__(self) -> None:
        _check_orders(self.orders)
        assert 0.0 < self.pencil_fraction < 1.0, "Pencil fraction must be in (0, 1)"
        assert self.oversampling >= 1.0, "Oversampling must be at least 1"


@dataclass(frozen=True)
class LSCF:
    """Least-squares complex frequency-domain estimator. With several inputs
    (sources), it is the polyreference variant PolyMAX [1], [2].

    A right matrix-fraction model is fitted to all FRFs in the band. The
    z-domain basis maps the band [0, f_max] to [0, pi]. Every response is
    normalized to equal RMS. Unstable roots are dropped.

    Attributes
    ----------
    orders : tuple[int, ...], optional
        Polynomial orders in ascending order. Default: 10, 12, ..., 120.
    frequency_resolution_hz : float, optional
        The IRs are zero-padded to reach this resolution, but never truncated.
        `None` uses the natural resolution. Default: `None`.

    References
    ----------
    - [1]: P. Guillaume, P. Verboven, S. Vanlanduit, H. Van der Auweraer, B.
      Peeters. A poly-reference implementation of the least-squares complex
      frequency-domain estimator. Proceedings of IMAC 21, 2003.
    - [2]: B. Peeters, H. Van der Auweraer, P. Guillaume, J. Leuridan. The
      PolyMAX frequency-domain method: a new standard for modal parameter
      estimation? Shock and Vibration, vol. 11, 2004.

    """

    orders: tuple[int, ...] = tuple(range(10, 121, 2))
    frequency_resolution_hz: float | None = None

    def __post_init__(self) -> None:
        _check_orders(self.orders)
        if self.frequency_resolution_hz is not None:
            assert self.frequency_resolution_hz > 0, (
                "Frequency resolution must be positive"
            )


@dataclass(frozen=True)
class VectorFitting:
    """Vector fitting estimator [1], [2], [3]. All FRFs share one set of poles,
    so several inputs (sources) are used jointly, as with PolyMAX.

    The FRFs in the band are fitted with a sum of partial fractions (one per
    pole pair) instead of polynomials, which keeps the problem well
    conditioned for closely-spaced modes. The poles are relocated
    iteratively; each order starts from the poles of the previous one, with
    new poles in the largest frequency gaps. Every response is normalized to
    equal RMS.

    Attributes
    ----------
    orders : tuple[int, ...], optional
        Numbers of poles (two per pair, odd numbers are rounded down) in
        ascending order. Default: 10, 12, ..., 120.
    n_iterations : int, optional
        Pole relocations per order. The first order uses three times as many.
        Default: 3.
    frequency_resolution_hz : float, optional
        The IRs are zero-padded to reach this resolution, but never truncated.
        `None` uses the natural resolution, which is faster and, since zero
        padding adds no information, usually as accurate. Default: `None`.
    amplitude_range_db : float, optional
        Poles whose peak magnitude (largest |residue| / decay rate over all
        responses) is more than this below the strongest pole in the band are
        dropped. They usually fit noise. `None` keeps all poles. Default: 30.

    Notes
    -----
    - Since it is a frequency-domain fit, IRs that are truncated before they
      decay bias the decay rates (leakage). Matrix pencil or autoregressive
      estimators are preferable for short IRs if the decay rates matter.

    References
    ----------
    - [1]: B. Gustavsen, A. Semlyen. Rational approximation of frequency
      domain responses by vector fitting. IEEE Transactions on Power
      Delivery, vol. 14, no. 3, 1999.
    - [2]: B. Gustavsen. Improving the pole relocating properties of vector
      fitting. IEEE Transactions on Power Delivery, vol. 21, no. 3, 2006.
    - [3]: D. Deschrijver, M. Mrozowski, T. Dhaene, D. De Zutter.
      Macromodeling of multiport systems using a fast implementation of the
      vector fitting method. IEEE Microwave and Wireless Components Letters,
      vol. 18, no. 6, 2008.

    """

    orders: tuple[int, ...] = tuple(range(10, 121, 2))
    n_iterations: int = 3
    frequency_resolution_hz: float | None = None
    amplitude_range_db: float | None = 30.0

    def __post_init__(self) -> None:
        _check_orders(self.orders)
        assert self.orders[0] >= 2, "Vector fitting needs at least two poles"
        assert self.n_iterations >= 1, "At least one iteration is needed"
        if self.frequency_resolution_hz is not None:
            assert self.frequency_resolution_hz > 0, (
                "Frequency resolution must be positive"
            )
        if self.amplitude_range_db is not None:
            assert self.amplitude_range_db > 0, "Amplitude range must be positive"


@dataclass(frozen=True)
class AutoRegressive:
    """Denominator of an AR(MA) model of each IR, see `filterbanks.arma()`.

    The IRs are low-pass filtered and decimated to the band of interest. Each
    response is fitted separately and the poles of all responses are pooled
    for every order. Poles outside the unit circle are reflected inside.

    Attributes
    ----------
    orders : tuple[int, ...], optional
        Denominator orders in ascending order. Default: 8, 12, ..., 100.
    method : ArmaMethod, optional
        One of `SteiglitzMcBride`, `Prony`, `YuleWalker` or `Burg`. The latter
        two assume a stationary process and bias decay rates upwards. Default:
        `SteiglitzMcBride`.
    numerator_offset : int, optional
        The numerator order is `order - numerator_offset` (only for `Prony`
        and `SteiglitzMcBride`). Default: 1.
    n_iterations_steiglitz_mcbride : int, optional
        Iterations of `SteiglitzMcBride`. Default: 5.
    oversampling : float, optional
        The decimated Nyquist frequency is about `oversampling` times the upper
        frequency of the band. Default: 1.3.
    warping_factor : float, optional
        Factor of the frequency warping applied to the decimated IRs before the
        fit, see `transforms.warp()`. A negative factor gives more resolution
        (model order) to the lower frequencies. The poles are mapped back to
        the linear frequency axis. 0 means no warping. Default: 0.

    Notes
    -----
    - The poles are the roots of the denominator polynomial, which is badly
      conditioned for high orders. Band decimation reduces the problem, but
      `MatrixPencil` or `LSCF` are more accurate at high orders.

    """

    orders: tuple[int, ...] = tuple(range(8, 101, 4))
    method: ArmaMethod = ArmaMethod.SteiglitzMcBride
    numerator_offset: int = 1
    n_iterations_steiglitz_mcbride: int = 5
    oversampling: float = 1.3
    warping_factor: float = 0.0

    def __post_init__(self) -> None:
        _check_orders(self.orders)
        assert not self.method.delivers_poles, (
            "Use the MatrixPencil or LSCF estimators for these methods"
        )
        assert self.numerator_offset >= 0, "Numerator offset must not be negative"
        assert self.n_iterations_steiglitz_mcbride >= 1, "At least one iteration"
        assert self.oversampling >= 1.0, "Oversampling must be at least 1"
        assert -1.0 < self.warping_factor < 1.0, "Warping factor must be in ]-1; 1["


ParametricEstimator = MatrixPencil | LSCF | VectorFitting | AutoRegressive
ModeEstimator = CMIF | MatrixPencil | LSCF | VectorFitting | AutoRegressive


@dataclass(frozen=True)
class StabilityCriteria:
    """Criteria of the stabilization over model orders.

    A pole is stable when the previous order has a pole within the relative
    tolerances of frequency and decay rate. Stable poles are clustered; every
    cluster that spans enough orders becomes a mode (median frequency and decay
    rate). The required number of orders is the larger of `min_stable_orders`
    and `min_stable_fraction` times the number of model orders.

    Attributes
    ----------
    frequency_tolerance : float, optional
        Relative frequency tolerance. Default: 0.01.
    damping_tolerance : float, optional
        Relative tolerance of the decay rate. Default: 0.05.
    min_stable_orders : int, optional
        Minimum number of orders. Default: 3.
    min_stable_fraction : float, optional
        Minimum number of orders relative to the number of model orders of the
        estimator. At high orders, there are many spurious poles in the band, so
        that some of them are stable over a few orders by chance. Lower this
        value when weak modes only appear at the highest orders. Default: 0.2.

    """

    frequency_tolerance: float = 0.01
    damping_tolerance: float = 0.05
    min_stable_orders: int = 3
    min_stable_fraction: float = 0.2

    def required_orders(self, number_of_orders: int) -> int:
        """Number of orders a cluster must span for a sweep with
        `number_of_orders` model orders."""
        return max(
            self.min_stable_orders,
            int(np.ceil(self.min_stable_fraction * number_of_orders)),
        )

    def __post_init__(self) -> None:
        assert self.frequency_tolerance > 0, "Tolerances must be positive"
        assert self.damping_tolerance > 0, "Tolerances must be positive"
        assert self.min_stable_orders >= 1, "At least one order is needed"
        assert 0.0 <= self.min_stable_fraction <= 1.0, (
            "Minimum stable fraction must be in [0, 1]"
        )


@dataclass(frozen=True, eq=False)
class ModalModel:
    """Modal model of an FRF matrix with shape (outputs, inputs):

    H(omega) = sum_k [R_k / (j omega - s_k) + R_k* / (j omega - s_k*)]
               + U_0 + U_1 j omega + L_1 / (j omega) + L_2 / (j omega)^2

    The residues R_k refer to the discrete-time FRF (DFT of the IRs), so that
    they do not depend on the sampling rate. The residual terms (U for modes
    above the band, L for modes below it) are only valid within the band.

    Attributes
    ----------
    poles_s : NDArray[np.complex128]
        Continuous poles s = -sigma + j 2 pi f (upper half plane) with shape
        (mode,). The decay rate sigma can be NaN when it is unknown.
    residues : NDArray[np.complex128] or None
        Residues with shape (mode, output, input). Rows of modes without a
        decay rate are NaN.
    upper_residuals : NDArray[np.float64] or None
        Coefficients of 1 and j omega with shape (2, output, input).
    lower_residuals : NDArray[np.float64] or None
        Coefficients of 1/(j omega) and 1/(j omega)^2 with shape (2, output,
        input).
    f_range_hz : tuple[float, float]
        Band of the fit.

    """

    poles_s: NDArray[np.complex128]
    residues: NDArray[np.complex128] | None
    upper_residuals: NDArray[np.float64] | None
    lower_residuals: NDArray[np.float64] | None
    f_range_hz: tuple[float, float]

    @property
    def number_of_modes(self) -> int:
        return len(self.poles_s)

    @property
    def frequency_hz(self) -> NDArray[np.float64]:
        """Damped natural frequencies Im{s} / (2 pi)."""
        return self.poles_s.imag / (2 * np.pi)

    @property
    def decay_rate_1_per_s(self) -> NDArray[np.float64]:
        """Decay rates sigma = -Re{s} (envelope exp(-sigma t))."""
        return -self.poles_s.real

    @property
    def damping_ratio(self) -> NDArray[np.float64]:
        """Damping ratios sigma / |s|."""
        return self.decay_rate_1_per_s / np.abs(self.poles_s)

    @property
    def q_factor(self) -> NDArray[np.float64]:
        """Quality factors |s| / (2 sigma)."""
        return np.abs(self.poles_s) / (2 * self.decay_rate_1_per_s)

    @property
    def t60_s(self) -> NDArray[np.float64]:
        """Modal reverberation times 3 ln(10) / sigma."""
        return 3 * np.log(10) / self.decay_rate_1_per_s

    def _usable(self) -> NDArray[np.bool_]:
        assert self.residues is not None, "The model has no residues"
        return np.all(np.isfinite(self.residues), axis=(1, 2)) & np.isfinite(
            self.poles_s
        )

    def frequency_response(
        self, frequency_hz: NDArray[np.float64], include_residuals: bool = True
    ) -> NDArray[np.complex128]:
        """Frequency response of the model with shape (frequency, output,
        input). Modes without a decay rate are left out.

        Parameters
        ----------
        frequency_hz : NDArray[np.float64]
            Frequencies.
        include_residuals : bool, optional
            Include the residual terms. They are only valid within the band of
            the fit. Default: `True`.

        """
        frequency_hz = np.atleast_1d(np.asarray(frequency_hz, dtype=np.float64))
        assert self.residues is not None, "The model has no residues"
        usable = self._usable()
        _, n_out, n_in = self.residues.shape
        flat = self.residues[usable].reshape(-1, n_out * n_in)
        upper = lower = None
        if include_residuals and self.upper_residuals is not None:
            upper = self.upper_residuals.reshape(2, -1)
        if include_residuals and self.lower_residuals is not None:
            lower = self.lower_residuals.reshape(2, -1)
        response = _synthesize_modal(
            2 * np.pi * frequency_hz, self.poles_s[usable], flat, upper, lower
        )
        return response.reshape(-1, n_out, n_in)

    def to_ir(
        self, sampling_rate_hz: int, length_samples: int
    ) -> ImpulseResponse | list[ImpulseResponse]:
        """Impulse responses of the modes (without residual terms):
        h[n] = (1/fs) sum_k 2 Re{R_k exp(s_k n / fs)}.

        Returns
        -------
        ImpulseResponse or list[ImpulseResponse]
            One IR with a channel per output for a single input, otherwise a
            list with one IR per input.

        """
        assert self.residues is not None, "The model has no residues"
        usable = self._usable()
        t = np.arange(length_samples) / sampling_rate_hz
        decays = np.exp(self.poles_s[usable][:, None] * t[None, :])
        td = (
            2
            * np.real(np.einsum("kt,koi->toi", decays, self.residues[usable]))
            / sampling_rate_hz
        )
        irs = [
            ImpulseResponse(
                None, td[..., i], sampling_rate_hz, constrain_amplitude=False
            )
            for i in range(td.shape[2])
        ]
        return irs[0] if len(irs) == 1 else irs

    def to_parallel_filter(
        self,
        sampling_rate_hz: int,
        output: int = 0,
        input: int = 0,
        impulse_response: ImpulseResponse | None = None,
        n_fir: int = 0,
    ) -> "ParallelFilter":
        """Parallel filter (one second-order section per mode) of one
        response of the model.

        The poles are mapped with z = exp(s / fs). Without an impulse
        response, the numerators follow from the residues by impulse
        invariance, so that the filter's IR equals `to_ir()` (the residual
        terms are not included). With an impulse response, the numerators
        and an FIR part are fitted to it by least squares with the poles
        fixed (vector fitting with fixed poles in the z-domain), which also
        represents what the modes do not, e.g., the direct sound.

        Parameters
        ----------
        sampling_rate_hz : int
            Sampling rate of the filter. All modes must lie below the Nyquist
            frequency.
        output : int, optional
            Output (channel) of the residues. Default: 0.
        input : int, optional
            Input of the residues. Default: 0.
        impulse_response : `ImpulseResponse`, optional
            Single-channel IR to fit the numerators to. `None` uses the
            residues of the model. Default: `None`.
        n_fir : int, optional
            Number of FIR coefficients (only with an impulse response).
            Default: 0.

        Returns
        -------
        `ParallelFilter`
            Real-time parallel filter with the sections in the order of
            `poles_s` (modes without a decay rate are left out).

        """
        from ..realtime import ParallelFilter

        usable = (
            self._usable() if self.residues is not None else np.isfinite(self.poles_s)
        )
        poles_s = self.poles_s[usable]
        assert len(poles_s) > 0, "The model has no usable poles"
        assert np.all(poles_s.imag / (2 * np.pi) < sampling_rate_hz / 2), (
            "All modes must lie below the Nyquist frequency"
        )
        assert n_fir >= 0, "Number of FIR coefficients must not be negative"
        poles_z = np.exp(poles_s / sampling_rate_hz)
        fir = None
        if impulse_response is None:
            assert self.residues is not None, "The model has no residues"
            assert n_fir == 0, "An FIR part needs an impulse response to fit"
            residues_z = self.residues[usable, output, input] / sampling_rate_hz
        else:
            assert impulse_response.number_of_channels == 1, (
                "The impulse response must have a single channel"
            )
            assert impulse_response.sampling_rate_hz == sampling_rate_hz, (
                "Sampling rates do not match"
            )
            residues_z, _, direct = _parallel_fit(
                impulse_response.time_data[:, 0], poles_z, np.array([]), n_fir
            )
            fir = direct if n_fir > 0 else None
        numerators = np.zeros((len(poles_z), 3))
        numerators[:, 0] = 2 * residues_z.real
        numerators[:, 1] = -2 * np.real(residues_z * np.conj(poles_z))
        return ParallelFilter(poles_z, n_fir, sampling_rate_hz).set_coefficients(
            numerators, fir
        )


class OrderPoles(NamedTuple):
    """Poles of one model order, yielded by `iter_poles()`.

    Attributes
    ----------
    order : int
        Model order.
    poles_s : NDArray[np.complex128]
        Continuous poles s = -sigma + j 2 pi f in the upper half plane with a
        positive decay rate and a frequency within the band, sorted by
        frequency.
    reflected : NDArray[np.bool_]
        True for the poles that were outside the unit circle (z-plane) and were
        reflected inside.

    """

    order: int
    poles_s: NDArray[np.complex128]
    reflected: NDArray[np.bool_]


class StabilizationOrder(NamedTuple):
    """Poles of one model order of a stabilization diagram.

    Attributes
    ----------
    order : int
        Model order.
    poles_s : NDArray[np.complex128]
        Continuous poles in the band, sorted by frequency.
    reflected : NDArray[np.bool_]
        True for the poles that were reflected inside the unit circle.
    stable : NDArray[np.bool_]
        True for the poles that are stable with respect to the previous order.

    """

    order: int
    poles_s: NDArray[np.complex128]
    reflected: NDArray[np.bool_]
    stable: NDArray[np.bool_]


@dataclass(frozen=True, eq=False)
class ModeIdentification:
    """Result of `identify_modes()`.

    Attributes
    ----------
    model : ModalModel
        Identified modes (and residues, if fitted).
    stable_orders : NDArray[np.int64]
        Number of model orders over which each mode was stable. Zeros for the
        `CMIF` estimator.
    stabilization : list[StabilizationOrder]
        Stabilization diagram with an entry for every model order. Empty for
        the `CMIF` estimator.
    cmif : tuple[NDArray[np.float64], NDArray[np.float64]] or None
        Frequency vector and CMIF curves (squared singular values) with shape
        (frequency, min(outputs, inputs)), sorted in descending order. Only for
        the `CMIF` estimator.

    """

    model: ModalModel
    stable_orders: NDArray[np.int64]
    stabilization: list[StabilizationOrder]
    cmif: tuple[NDArray[np.float64], NDArray[np.float64]] | None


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
