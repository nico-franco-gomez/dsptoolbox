"""
Settings of the estimators for the modal analysis
"""

from dataclasses import dataclass

import numpy as np

from ..helpers.ar_estimation import ArmaMethod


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
        Poles whose peak magnitude (largest ``|residue|`` / decay rate over all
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
