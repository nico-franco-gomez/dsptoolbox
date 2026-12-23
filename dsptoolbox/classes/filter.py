"""
Contains Filter class
"""

from __future__ import annotations

from collections.abc import Sequence
from copy import deepcopy
from fractions import Fraction
from pickle import HIGHEST_PROTOCOL, dump
from typing import TYPE_CHECKING, Any, Literal, Self, overload
from warnings import warn

import numpy as np
import scipy.signal as sig
from numpy.typing import ArrayLike, NDArray

from ..helpers.gain_and_level import from_db, to_db
from ..helpers.other import (
    _check_path_format,
    _pad_trim,
    find_nearest_points_index_in_vector,
)
from ..plots import general_plot
from ..standard.enums import (
    BiquadEqType,
    FilterCoefficientsType,
    FilterPassType,
    IirDesignMethod,
    MagnitudeNormalization,
    Window,
    WindowType,
)
from .filter_helpers import (
    _biquad_coefficients,
    _filter_and_downsample,
    _filter_and_upsample,
    _filter_on_signal,
    _filter_on_signal_ba,
    _group_delay_filter,
    _impulse,
)
from .high_order_eq import _high_order_eq_sos
from .impulse_response import ImpulseResponse
from .plots import _zp_plot
from .signal import Signal

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

_UNIT_CIRCLE_TOL = 1e-12
"""Poles and zeros closer than this to the unit circle count as on it."""


class Filter:
    """Class for creating and storing linear digital filters with all their
    metadata.

    """

    # ======== Constructor and initializers ===================================
    def __init__(
        self,
        sampling_rate_hz: int,
        _coefficients: dict,
    ) -> None:
        """Filters are not constructed directly. Use one of the factory
        methods, which validate what they are given: `from_ba`, `from_sos`,
        `from_zpk`, `fir_from_file`, `iir_filter`, `fir_filter` or `biquad`.

        Parameters
        ----------
        sampling_rate_hz : int
            Sampling rate in Hz for the digital filter.
        _coefficients : dict
            Private. Dictionary that must contain exactly one of the
            `FilterCoefficientsType` keys.

        """
        self.warning_if_complex = True
        self.sampling_rate_hz = sampling_rate_hz
        assert (
            sum(
                (
                    FilterCoefficientsType.Ba in _coefficients,
                    FilterCoefficientsType.Sos in _coefficients,
                    FilterCoefficientsType.Zpk in _coefficients,
                )
            )
            == 1
        ), (
            "Only (and at least) one type of filter coefficients "
            + "should be passed to create a filter"
        )
        if FilterCoefficientsType.Zpk in _coefficients:
            self.zpk = _coefficients[FilterCoefficientsType.Zpk]
            self.sos = sig.zpk2sos(*self.zpk, analog=False)
        elif FilterCoefficientsType.Sos in _coefficients:
            self.sos = _coefficients[FilterCoefficientsType.Sos]
        elif FilterCoefficientsType.Ba in _coefficients:
            b, a = _coefficients[FilterCoefficientsType.Ba]
            self.ba = [np.atleast_1d(b), np.atleast_1d(a)]

    @staticmethod
    def iir_filter(
        order: int,
        frequency_hz: float | ArrayLike,
        type_of_pass: FilterPassType,
        sampling_rate_hz: int,
        filter_design_method: IirDesignMethod = IirDesignMethod.Butterworth,
        passband_ripple_db: float | None = None,
        stopband_attenuation_db: float | None = None,
    ) -> Filter:
        """Return an IIR filter using `scipy.signal.iirfilter`. IIR filters are
        always implemented as SOS by default.

        Parameters
        ----------
        order : int
            Filter order.
        frequency_hz : float | ArrayLike
            Frequency or frequencies of the filter in Hz.
        type_of_pass : FilterPassType
            Type of pass.
        sampling_rate_hz : int
            Sampling rate in Hz.
        filter_design_method : IirDesignMethod, optional
            Design method for the IIR filter. Default: Butterworth.
        passband_ripple_db : float, None, optional
            Passband ripple in dB for Chebyshev1 and Elliptic. Default: None.
        stopband_attenuation_db : float, None, optional
            Minimum stopband attenuation in dB for Chebyshev2 and Elliptic.
            Default: None.

        Returns
        -------
        Filter

        """
        zpk = sig.iirfilter(
            N=order,
            Wn=frequency_hz,
            btype=type_of_pass.to_str(),
            analog=False,
            fs=sampling_rate_hz,
            ftype=filter_design_method.to_scipy_str(),
            rp=passband_ripple_db,
            rs=stopband_attenuation_db,
            output="zpk",
        )
        return Filter(
            sampling_rate_hz,
            {FilterCoefficientsType.Zpk: zpk},
        )

    @staticmethod
    def biquad(
        eq_type: BiquadEqType,
        frequency_hz: float,
        gain_db: float,
        q: float,
        sampling_rate_hz: int,
    ) -> Filter:
        """Return a biquad filter according to [1].

        Parameters
        ----------
        eq_type : BiquadEqType
            EQ type.
        frequency_hz : float
            Frequency of the biquad in Hz.
        gain_db : float
            Gain of biquad in dB.
        q : float
            Quality factor.
        sampling_rate_hz : int
            Sampling rate in Hz.

        Returns
        -------
        Filter

        References
        ----------
        - [1]: https://webaudio.github.io/Audio-EQ-Cookbook/audio-eq-cookbook.html

        """
        return Filter(
            sampling_rate_hz,
            {
                FilterCoefficientsType.Ba: _biquad_coefficients(
                    eq_type=eq_type,
                    frequency_hz=frequency_hz,
                    gain_db=gain_db,
                    q=q,
                    fs_hz=sampling_rate_hz,
                )
            },
        )

    @staticmethod
    def high_order_eq(
        eq_type: BiquadEqType,
        order: int,
        frequency_hz: float,
        gain_db: float,
        q: float,
        sampling_rate_hz: int,
        filter_design_method: IirDesignMethod = IirDesignMethod.Butterworth,
        passband_ripple_db: float | None = None,
        stopband_ripple_db: float | None = None,
    ) -> Filter:
        """Return a minimum-phase peaking or shelving equalizer of any order from
        an analog prototype [1], [2]. It is always implemented as SOS.

        Parameters
        ----------
        eq_type : BiquadEqType
            EQ type: `Peaking`, `Lowshelf` or `Highshelf`. See `iir_filter` and
            `biquad` for the others.
        order : int
            Order of the analog prototype. The slopes get steeper with it. A
            shelving filter has this order, a peaking filter twice this order
            (one slope on each side).
        frequency_hz : float
            Center frequency of a peaking filter, or corner frequency of a
            shelving filter, where its gain is half of `gain_db` (in dB).
        gain_db : float
            Gain in dB, positive or negative. A cut is the exact inverse of the
            boost with the same absolute gain. With 0 dB, the filter does
            nothing.
        q : float
            Quality factor. For peaking filters, it sets the bandwidth between
            the frequencies with half of the gain (in dB). For shelving
            filters, ``1/sqrt(2)`` leaves the design as it is. Higher values
            make the slope steeper with an overshoot on both sides, lower values
            make it broader. It has no effect on shelving filters with an order
            of 1. See Notes.
        sampling_rate_hz : int
            Sampling rate in Hz.
        filter_design_method : IirDesignMethod, optional
            Analog prototype to use. Default: Butterworth.
        passband_ripple_db : float, None, optional
            Ripple in dB of the peak or shelf, required for Chebyshev1 and
            Elliptic. Must be between 0 dB and half of the absolute `gain_db`.
            Default: None.
        stopband_ripple_db : float, None, optional
            Ripple in dB where the filter should have no gain, required for
            Chebyshev2 and Elliptic. Must be between 0 dB and half of the
            absolute `gain_db`. Default: None.

        Returns
        -------
        Filter

        Notes
        -----
        - With Butterworth designs, peaking filters of ``order=1`` and shelving
          filters of ``order=2`` are the ones of `biquad` with the same `q`.
        - A shelving filter of high order consists of sections with fixed quality
          factors. `q` scales the highest one by ``q * sqrt(2)``. In this way,
          the overshoot of a Butterworth design hardly depends on its order.
        - Designs of even order end at the limit of their ripple: the shelf, or
          the center of the peak, of Chebyshev1 and Elliptic is
          `passband_ripple_db` below the gain. Chebyshev2 and Elliptic have
          `stopband_ripple_db` instead of 0 dB far away from it. (For a boost;
          a cut has the opposite signs).
        - Very steep designs (above all elliptic ones of high order) can exceed
          the precision of the coefficients. There is a warning if the filter is
          unstable.

        References
        ----------
        - [1]: S. J. Orfanidis, High-Order Digital Parametric Equalizer Design.
          Journal of the Audio Engineering Society 53(11). 2005.
        - [2]: M. Holters, U. Zoelzer. Parametric Higher-Order Shelving Filters.
          EUSIPCO 2006.

        """
        filt = Filter.from_sos(
            _high_order_eq_sos(
                eq_type,
                order,
                frequency_hz,
                gain_db,
                q,
                sampling_rate_hz,
                filter_design_method,
                passband_ripple_db,
                stopband_ripple_db,
            ),
            sampling_rate_hz,
        )
        if not filt.is_stable:
            warn(
                "The equalizer is too steep for the precision of its coefficients "
                + "and unstable. Use a lower order, quality factor or ripple",
                stacklevel=2,
            )
        return filt

    @staticmethod
    def fir_filter(
        order: int,
        frequency_hz: float | ArrayLike,
        type_of_pass: FilterPassType,
        sampling_rate_hz: int,
        window: WindowType = Window.Hamming,
    ) -> Filter:
        """Design an FIR filter using `scipy.signal.firwin`.

        Parameters
        ----------
        order : int
            Filter order. It corresponds to the number of taps - 1.
        frequency_hz : float | ArrayLike
            Frequency or frequencies of the filter in Hz.
        type_of_pass : FilterPassType
            Type of filter pass.
        sampling_rate_hz : int
            Sampling rate in Hz.
        window : WindowType, optional
            Window to apply to the FIR filter. Default: Hamming.

        Returns
        -------
        Filter

        """
        return Filter(
            sampling_rate_hz,
            {
                FilterCoefficientsType.Ba: [
                    sig.firwin(
                        numtaps=order + 1,
                        cutoff=frequency_hz,
                        window=(
                            window.to_scipy_format()
                            if window is not None
                            else Window.Hamming.to_scipy_format()
                        ),
                        pass_zero=type_of_pass.to_str(),
                        fs=sampling_rate_hz,
                    ),
                    np.asarray([1.0]),
                ]
            },
        )

    @staticmethod
    def from_ba(
        b: ArrayLike,
        a: ArrayLike,
        sampling_rate_hz: int,
    ) -> Filter:
        """Create a filter from some b (numerator) and a (denominator)
        coefficients.

        Parameters
        ----------
        b : ArrayLike
            Numerator coefficients.
        a : ArrayLike
            Denominator coefficients.
        sampling_rate_hz : int
            Sampling rate in Hz.

        Returns
        -------
        Filter

        """
        return Filter(sampling_rate_hz, {FilterCoefficientsType.Ba: [b, a]})

    @staticmethod
    def from_sos(
        sos: NDArray[np.float64],
        sampling_rate_hz: int,
    ) -> Filter:
        """Create a filter from second-order sections.

        Parameters
        ----------
        sos : NDArray[np.float64]
            Second-order sections.
        sampling_rate_hz : int
            Sampling rate in Hz.

        Returns
        -------
        Filter

        """
        return Filter(sampling_rate_hz, {FilterCoefficientsType.Sos: sos})

    @staticmethod
    def from_zpk(
        z: NDArray[np.complex128] | NDArray[np.float64],
        p: NDArray[np.complex128] | NDArray[np.float64],
        k: float,
        sampling_rate_hz: int,
    ) -> Filter:
        """Create a filter from zero-pole representation.

        Parameters
        ----------
        z : NDArray[np.complex128]
            Zeros
        p : NDArray[np.complex128]
            Poles
        k : float
            Gain
        sampling_rate_hz : int
            Sampling rate in Hz.

        Returns
        -------
        Filter

        """
        return Filter(sampling_rate_hz, {FilterCoefficientsType.Zpk: [z, p, k]})

    @staticmethod
    def fir_from_file(path: str, channel: int = 0) -> Filter:
        """Read an FIR filter from an audio file.

        Parameters
        ----------
        path : str
            Path to audio file. It will be read using Signal.from_file().
        channel : int, optional
            Channel to take from the audio file for the FIR filter. Default: 0.

        Returns
        -------
        Filter
            FIR filter.

        """
        ir = ImpulseResponse.from_file(path)
        return Filter.from_ba(ir.time_data[:, channel], [1.0], ir.sampling_rate_hz)

    # ================
    def initialize_zi(self, number_of_channels: int = 1) -> Filter:
        """Initializes zi for steady-state filtering. The number of parallel
        zi's can be defined externally.

        Parameters
        ----------
        number_of_channels : int, optional
            Number of channels is needed for the number of filter's zi's.
            Default: 1.

        """
        assert number_of_channels > 0, (
            """Zi's have to be initialized for at least one channel"""
        )
        self.zi = []
        if hasattr(self, "sos"):
            for _ in range(number_of_channels):
                self.zi.append(sig.sosfilt_zi(self.sos))
        else:
            for _ in range(number_of_channels):
                self.zi.append(sig.lfilter_zi(self.ba[0], self.ba[1]))

        return self

    @property
    def metadata(self) -> dict:
        """Get a dictionary with metadata about the filter properties."""
        info: dict = {}
        info["order"] = self.order
        info["sampling_rate_hz"] = self.sampling_rate_hz
        info["filter_type"] = "iir" if self.is_iir else "fir"
        info["has_sos"] = self.has_sos
        info["has_zpk"] = self.has_zpk
        return info

    @property
    def metadata_str(self) -> str:
        """Get a string with metadata about the filter properties."""
        title = "Filter:"
        txt = title + "\n" + "-" * len(title) + "\n"
        metadata = self.metadata
        for k in metadata:
            txt += f"""{str(k).replace("_", " ").capitalize()}: {metadata[k]}\n"""
        return txt

    @property
    def sampling_rate_hz(self) -> int:
        """Get the sampling rate in Hz.

        Returns
        -------
        int
            Sampling rate in Hz.

        """
        return self.__sampling_rate_hz

    @sampling_rate_hz.setter
    def sampling_rate_hz(self, new_sampling_rate_hz: int) -> None:
        """Set the sampling rate in Hz.

        Parameters
        ----------
        new_sampling_rate_hz : int
            New sampling rate in Hz. Must be a positive integer and cannot be None.

        Raises
        ------
        AssertionError
            If new_sampling_rate_hz is None or not an integer.

        """
        assert new_sampling_rate_hz is not None, "Sampling rate can not be None"
        assert type(new_sampling_rate_hz) is int, "Sampling rate can only be an integer"
        self.__sampling_rate_hz = new_sampling_rate_hz

    @property
    def warning_if_complex(self) -> bool:
        """Get the warning flag for complex-valued filters.

        Returns
        -------
        bool
            When True, a warning is issued if a complex-valued filter is used.

        """
        return self.__warning_if_complex

    @warning_if_complex.setter
    def warning_if_complex(self, new_warning: bool) -> None:
        """Set the warning flag for complex-valued filters.

        Parameters
        ----------
        new_warning : bool
            When True, a warning is issued if a complex-valued filter is used.
            When False, no warning is issued.

        Raises
        ------
        AssertionError
            If new_warning is not a boolean.

        """
        assert type(new_warning) is bool, "This attribute must be of boolean type"
        self.__warning_if_complex = new_warning

    @property
    def is_iir(self) -> bool:
        """Check if the filter is an infinite impulse response (IIR) filter.

        Returns
        -------
        bool
            True if this is an IIR filter, False if it is FIR.

        """
        if self.has_sos:
            return True

        a = self.ba[1]
        return not (len(a) == 1 and a[0] == 1.0)

    @property
    def is_fir(self) -> bool:
        """Check if the filter is a finite impulse response (FIR) filter.

        Returns
        -------
        bool
            True if this is an FIR filter, False if it is IIR.

        """
        return not self.is_iir

    @property
    def is_stable(self) -> bool:
        """Check if the filter is stable, i.e., all its poles lie strictly
        inside the unit circle. FIR filters are always stable.

        Returns
        -------
        bool
            True if every pole has a magnitude below `1 - 1e-12`.

        Notes
        -----
        - Poles are taken from the zpk representation when available, from
          each second-order section otherwise (more accurate than the roots
          of the expanded denominator), or from the ba coefficients.
        - Poles on the unit circle (marginally stable filters such as
          integrators or undamped resonators) count as unstable.

        """
        if self.is_fir:
            return True
        return bool(np.all(np.abs(self.__roots(poles=True)) < 1.0 - _UNIT_CIRCLE_TOL))

    @property
    def is_minimum_phase(self) -> bool:
        """Check if the filter is minimum phase, i.e., all its zeros lie
        strictly inside the unit circle.

        Returns
        -------
        bool
            True if every zero has a magnitude below `1 - 1e-12`.

        Notes
        -----
        - Zeros on the unit circle (e.g., at DC for a high-pass or at Nyquist
          for many low-pass designs) do not count as inside: such filters
          have no stable inverse.
        - Only the zeros are checked. A causal minimum-phase system is also
          stable; use `is_stable` for the poles. When both are True, the
          inverse filter (`get_inverse()`) is stable as well.
        - For long FIR filters the zeros are the roots of a high-order
          polynomial, which is slow and numerically sensitive.

        """
        return bool(np.all(np.abs(self.__roots(poles=False)) < 1.0 - _UNIT_CIRCLE_TOL))

    def __roots(self, poles: bool) -> NDArray[np.complex128]:
        """Poles or zeros of the filter (in the z-plane)."""
        if self.has_zpk:
            return np.atleast_1d(
                np.asarray(self.zpk[1 if poles else 0], dtype=np.complex128)
            )
        if self.has_sos:
            out = []
            for section in self.sos:
                coeff = section[3:] if poles else section[:3]
                coeff = np.trim_zeros(np.asarray(coeff), "b")
                if len(coeff) > 1:
                    out.append(np.roots(coeff))
            return np.concatenate(out) if out else np.zeros(0, dtype=np.complex128)
        coeff = self.ba[1] if poles else self.ba[0]
        coeff = np.trim_zeros(np.trim_zeros(np.asarray(coeff), "f"), "b")
        if len(coeff) > 500:
            warn(
                "Finding the roots of a polynomial of order above 500 might take a "
                + "long time and be numerically inaccurate",
                stacklevel=3,
            )
        return np.roots(coeff) if len(coeff) > 1 else np.zeros(0, dtype=np.complex128)

    def get_inverse(self) -> Filter:
        """Return the inverse filter `1 / H(z)` (numerator and denominator
        swapped).

        The representation of the filter is kept: zpk (zeros and poles
        swapped, gain inverted), second-order sections (each section
        inverted and normalized) or ba (b and a swapped and normalized).

        Returns
        -------
        `Filter`
            Inverse filter.

        Raises
        ------
        ValueError
            If the inverse is not causal: the leading numerator coefficient
            (of the filter or of any second-order section) is zero, or the
            gain is zero.

        Notes
        -----
        - The inverse is stable only if the filter is minimum phase (see
          `is_minimum_phase`). A warning is raised otherwise.
        - For zpk filters with different numbers of zeros and poles, the
          second-order sections are padded with zeros or poles at the
          origin (`scipy.signal.zpk2sos`), i.e., the inverse might be
          delayed in order to stay causal.
        - An FIR filter becomes an all-pole IIR filter, and vice versa.

        """
        if not self.is_minimum_phase:
            warn(
                "The filter is not minimum phase: its inverse is not stable",
                stacklevel=2,
            )
        fs = self.sampling_rate_hz
        if self.has_zpk:
            z, p, k = self.zpk
            if k == 0:
                raise ValueError("A filter with zero gain cannot be inverted")
            inverse = Filter.from_zpk(np.atleast_1d(p), np.atleast_1d(z), 1 / k, fs)
        elif self.has_sos:
            sos = np.array(self.sos, copy=True)
            if np.any(sos[:, 0] == 0):
                raise ValueError(
                    "A second-order section has b0 = 0: the inverse is not causal"
                )
            inverted = np.hstack([sos[:, 3:], sos[:, :3]])
            inverted /= inverted[:, 3:4]
            inverse = Filter.from_sos(inverted, fs)
        else:
            b, a = self.ba
            if b[0] == 0:
                raise ValueError("b[0] = 0: the inverse filter is not causal")
            inverse = Filter.from_ba(a / b[0], b / b[0], fs)
        inverse.warning_if_complex = self.warning_if_complex
        return inverse

    @property
    def ba(self) -> list[NDArray[np.float64 | np.complex128]]:
        """Get the filter coefficients in ba (b, a) form.

        Returns
        -------
        list[NDArray]
            List containing [b, a] where b are numerator coefficients and
            a are denominator coefficients.

        """
        return self.__ba

    @ba.setter
    def ba(self, new_ba: Sequence[ArrayLike]) -> None:
        """Set the ba (b, a) filter coefficients.

        Parameters
        ----------
        new_ba : tuple or list
            Filter coefficients as [b, a] where b are numerator coefficients
            and a are denominator coefficients. Each element is converted to
            either np.float64 or np.complex128 depending on the input type.

        Raises
        ------
        AssertionError
            If coefficients are not a list/tuple of length 2, or if array
            dimensions are incorrect.

        Notes
        -----
        The a coefficients are trimmed of trailing zeros. If only one a
        coefficient remains, the filter is converted to FIR form.

        """
        ba: list[NDArray] = list(new_ba)
        assert len(ba) == 2, "ba coefficients must be a list of length two"
        for ind in range(len(ba)):
            coeff = np.atleast_1d(ba[ind])
            assert coeff.ndim == 1
            if np.issubdtype(coeff.dtype, np.complexfloating):
                coeff = coeff.astype(np.complex128)
            else:
                coeff = coeff.astype(np.float64)
            ba[ind] = coeff

        # Check lengths while trimming
        b, a = ba
        # Trim zeros for a
        a = np.atleast_1d(np.trim_zeros(a.copy(), "b"))
        # Change to FIR and normalize if only one a coefficient
        if len(a) == 1:
            b /= a[0]
            a = a / a[0]
            self.__ba = [b, a]
        else:
            self.__ba = ba

    @property
    def sos(self) -> NDArray[np.float64 | np.complex128]:
        """Get the filter coefficients in second-order sections (SOS) form.

        Returns
        -------
        NDArray[np.float64 | np.complex128]
            Second-order sections array with shape (n_sections, 6).
            Each row contains [b0, b1, b2, a0, a1, a2] for one section.

        """
        return self.__sos

    @sos.setter
    def sos(self, sos: NDArray[np.float64]) -> None:
        """Set the second-order sections (SOS) filter coefficients.

        Parameters
        ----------
        sos : NDArray
            Second-order sections array with shape (n_sections, 6).
            Each row contains [b0, b1, b2, a0, a1, a2] for one section.

        Raises
        ------
        AssertionError
            If sos is not a 2D numpy array or if the number of columns is not 6.

        """
        assert isinstance(sos, np.ndarray)
        assert sos.ndim == 2
        assert sos.shape[1] == 6
        self.__sos = sos

    @property
    def has_sos(self) -> bool:
        """Check if the filter has second-order sections (SOS) representation.

        Returns
        -------
        bool
            True if SOS representation is available, False otherwise.

        """
        return hasattr(self, "sos")

    @property
    def has_zpk(self) -> bool:
        """Check if the filter has zero-pole-gain (zpk) representation.

        Returns
        -------
        bool
            True if ZPK representation is available, False otherwise.

        """
        return hasattr(self, "zpk")

    @property
    def zpk(self) -> list:
        """Get the filter coefficients in zero-pole-gain (zpk) form.

        Returns
        -------
        list
            List containing [zeros, poles, gain] where zeros and poles are
            array-like and gain is a scalar.

        """
        return self.__zpk

    @zpk.setter
    def zpk(self, new_zpk: Sequence) -> None:
        """Set the zero-pole-gain (zpk) representation of the filter.

        Parameters
        ----------
        new_zpk : list or tuple
            Zero-pole-gain representation as [zeros, poles, gain] where
            zeros and poles are array-like sequences and gain is a scalar.

        Raises
        ------
        AssertionError
            If new_zpk cannot be converted to a list.

        """
        self.__zpk = list(new_zpk)

    @property
    def order(self) -> int:
        """Get the order of the filter.

        Returns
        -------
        int
            Filter order (highest power of the transfer function).

        """
        if hasattr(self, "zpk"):
            return max(len(self.zpk[0]), len(self.zpk[1]))
        if hasattr(self, "sos"):
            n_first_order_sos: int = int(
                np.sum((self.sos[:, 2] == 0.0) & (self.sos[:, 5] == 0.0))
            )
            return self.sos.shape[0] * 2 - n_first_order_sos
        if hasattr(self, "ba"):
            return max(len(self.ba[0]), len(self.ba[1])) - 1
        raise ValueError("No order found")

    def __len__(self) -> int:
        return self.order + 1

    def __str__(self) -> str:
        return self.metadata_str

    # ======== Filtering ======================================================
    def filter_signal(
        self,
        signal: Signal,
        channels: int | ArrayLike | None = None,
        activate_zi: bool = False,
        zero_phase: bool = False,
    ) -> Signal:
        """Takes in a `Signal` object and filters selected channels. Exports a
        new `Signal` object.

        Parameters
        ----------
        signal : `Signal`
            Signal to be filtered.
        channels : int or array-like, optional
            Channel or array of channels to be filtered. When `None`, all
            channels are filtered. If only some channels are selected, these
            will be filtered and the others will be bypassed (and returned).
            Default: `None`.
        activate_zi : bool, optional
            Gives the zi to update the filter values. Default: `False`.
        zero_phase : bool, optional
            Uses zero-phase filtering on signal. Be aware that the filter
            is applied twice in this case. Default: `False`.

        Returns
        -------
        new_signal : `Signal`
            New Signal object.

        """
        # Check sampling rates
        assert self.sampling_rate_hz == signal.sampling_rate_hz, (
            "Sampling rates do not match"
        )
        # Zero phase and zi
        assert not (activate_zi and zero_phase), (
            "Filter initial and final values cannot be updated when "
            + "filtering with zero-phase"
        )
        # Channels
        if channels is None:
            channel_indices = np.arange(signal.number_of_channels)
        else:
            channel_indices = np.atleast_1d(np.asarray(channels, dtype=int))
            assert channel_indices.ndim == 1, (
                "channels can be only a 1D-array or an int"
            )
            assert all(channel_indices < signal.number_of_channels), (
                f"Selected channels ({channel_indices}) are not valid for the "
                + f"signal with {signal.number_of_channels} channels"
            )

        # Zi - create always for all channels and selected channels will get
        # updated while filtering
        zi_old: list[Any] | None
        if activate_zi:
            if not hasattr(self, "zi"):
                self.initialize_zi(signal.number_of_channels)
            if len(self.zi) != signal.number_of_channels:
                warn(
                    "zi values of the filter have not been correctly "
                    + "intialized for the number of channels. They have now"
                    + " been corrected",
                    stacklevel=2,
                )
                self.initialize_zi(signal.number_of_channels)
            zi_old = self.zi
        else:
            zi_old = None

        # Check filter length compared to signal
        if self.order > signal.time_data.shape[0]:
            warn(
                "Filter is longer than signal, results might be " + "meaningless!",
                stacklevel=2,
            )

        # Filter with SOS when possible
        if hasattr(self, "sos"):
            new_signal, zi_new = _filter_on_signal(
                signal=signal,
                sos=self.sos,
                channels=channel_indices,
                zi=zi_old,
                zero_phase=zero_phase,
                warning_on_complex_output=self.warning_if_complex,
            )
        else:
            # Filter with ba
            new_signal, zi_new = _filter_on_signal_ba(
                signal=signal,
                ba=self.ba,
                channels=channel_indices,
                zi=zi_old,
                zero_phase=zero_phase,
                is_fir=self.is_fir,
                warning_on_complex_output=self.warning_if_complex,
            )
        if activate_zi:
            assert zi_new is not None
            self.zi = zi_new
        return new_signal

    def filter_and_resample_signal(
        self, signal: Signal, new_sampling_rate_hz: int
    ) -> Signal:
        """Filters and resamples signal. This is only available for all
        channels and sampling rates that are achievable by (only) down- or
        upsampling. This method is for allowing specific filters to be
        decimators/interpolators. If you just want to resample a signal,
        use the function in the standard module.

        If this filter is iir, standard resampling is applied. If it is
        fir, an efficient polyphase representation will be used.

        NOTE: Beware that no additional lowpass filter is used in the
        resampling step which can lead to aliases or other effects if this
        Filter is not adequate!

        Parameters
        ----------
        signal : `Signal`
            Signal to be filtered and resampled.
        new_sampling_rate_hz : int
            New sampling rate to resample to.

        Returns
        -------
        new_sig : `Signal`
            New down- or upsampled signal.

        """
        fraction = Fraction(
            new_sampling_rate_hz, signal.sampling_rate_hz
        ).as_integer_ratio()
        assert fraction[0] == 1 or fraction[1] == 1, (
            f"{new_sampling_rate_hz} is not valid because it needs down- "
            + f"AND upsampling (Up/Down: {fraction[0]}/{fraction[1]})"
        )

        # Check if standard or polyphase representation is to be used
        if self.is_fir:
            polyphase = True
        else:
            if not hasattr(self, "ba"):
                self.ba: list = list(sig.sos2tf(self.sos))
            polyphase = False

        # Check if down- or upsampling is required
        if fraction[0] == 1:
            assert signal.sampling_rate_hz == self.sampling_rate_hz, (
                "Sampling rates do not match"
            )
            new_time_data = _filter_and_downsample(
                time_data=signal.time_data,
                down_factor=fraction[1],
                ba_coefficients=self.ba,
                polyphase=polyphase,
            )
        elif fraction[1] == 1:
            assert signal.sampling_rate_hz * fraction[0] == self.sampling_rate_hz, (
                "Sampling rates do not match. For the upsampler, the "
                + """sampling rate of the filter should match the output's"""
            )
            new_time_data = _filter_and_upsample(
                time_data=signal.time_data,
                up_factor=fraction[0],
                ba_coefficients=self.ba,
                polyphase=polyphase,
            )

        new_sig = signal.copy_with_new_time_data(new_time_data)
        new_sig.sampling_rate_hz = new_sampling_rate_hz
        return new_sig

    # ======== Getters ========================================================
    def get_ir(self, length_samples: int, zero_phase: bool = False) -> ImpulseResponse:
        """Gets an impulse response of the filter with given length.

        Parameters
        ----------
        length_samples : int
            Length for the impulse response in samples.
        zero_phase : bool, optional
            When `True`, zero-phase filtering is applied to the IR. Default: `False`.

        Returns
        -------
        ir_filt : `ImpulseResponse`
            Impulse response of the filter.

        """
        # FIR with no zero phase filtering
        if self.is_fir and not zero_phase:
            b = self.ba[0].copy()
            if length_samples < len(b):
                warn(
                    f"{length_samples} is not enough for filter with "
                    + f"length {len(b)}. IR will have the latter length.",
                    stacklevel=2,
                )
                length_samples = len(b)
            b = _pad_trim(b, length_samples)
            return ImpulseResponse(
                None, b, self.sampling_rate_hz, constrain_amplitude=False
            )

        # IIR or zero phase IR
        ir_filt = ImpulseResponse(
            None,
            _impulse(length_samples),
            self.sampling_rate_hz,
            constrain_amplitude=False,
        )
        filtered = self.filter_signal(ir_filt, zero_phase=zero_phase)
        assert isinstance(filtered, ImpulseResponse)
        return filtered

    def get_transfer_function(
        self, frequency_vector_hz: NDArray[np.float64]
    ) -> NDArray[np.complex128]:
        """Obtain the complex transfer function of the filter analytically
        evaluated for a given frequency vector.

        Parameters
        ----------
        frequency_vector_hz : NDArray[np.float64]
            Frequency vector for which to compute the transfer function

        Returns
        -------
        NDArray[np.complex128]
            Complex transfer function

        Notes
        -----
        - This method uses scipy's freqz to compute the transfer function. In
          the case of FIR filters, it might be significantly faster and more
          precise to use a direct FFT approach.

        """
        assert frequency_vector_hz.ndim == 1, (
            "Frequency vector can only have one dimension"
        )
        assert frequency_vector_hz.max() <= self.sampling_rate_hz / 2, (
            "Queried frequency vector has values larger than nyquist"
        )

        if self.is_iir and hasattr(self, "sos"):
            return sig.sosfreqz(
                self.sos, frequency_vector_hz, fs=self.sampling_rate_hz
            )[1]

        # IIR ba and FIR
        return sig.freqz(
            self.ba[0],
            self.ba[1],
            frequency_vector_hz,
            fs=self.sampling_rate_hz,
        )[1]

    def get_group_delay(
        self, frequency_vector_hz: NDArray[np.float64], in_seconds: bool = True
    ) -> NDArray[np.float64]:
        """Obtain the group delay of the filter using
        `scipy.signal.group_delay`. To this end, filter coefficients in ba-form
        are always used. This could lead to numerical imprecisions in case the
        filter has a large order.

        Parameters
        ----------
        frequency_vector_hz : NDArray[np.float64]
            Frequency vector for which to compute the group delay.
        in_seconds : bool, optional
            When True, the output is given in seconds. Otherwise it is in
            samples. Default: True.

        Returns
        -------
        group_delay : NDArray[np.float64]
            Group delay with shape (frequency).

        """
        ba = self.get_coefficients(FilterCoefficientsType.Ba)
        gd = sig.group_delay(ba, w=frequency_vector_hz, fs=self.sampling_rate_hz)[1]
        return gd / self.sampling_rate_hz if in_seconds else gd

    @overload
    def get_coefficients(
        self, coefficients_mode: Literal[FilterCoefficientsType.Sos]
    ) -> NDArray[np.float64]: ...

    @overload
    def get_coefficients(
        self, coefficients_mode: Literal[FilterCoefficientsType.Ba]
    ) -> list[NDArray[np.float64]]: ...

    @overload
    def get_coefficients(
        self, coefficients_mode: Literal[FilterCoefficientsType.Zpk]
    ) -> tuple[NDArray[np.complex128], NDArray[np.complex128], float]: ...

    def get_coefficients(
        self, coefficients_mode: FilterCoefficientsType
    ) -> NDArray[np.float64] | list[NDArray[np.float64]] | tuple:
        """Return a copy of the filter coefficients.

        Parameters
        ----------
        coefficients_mode : FilterCoefficients
            Type of filter coefficients to be returned.

        Returns
        -------
        coefficients : array-like
            Array with filter coefficients with shape depending on mode:

            - ba: list(b, a) with b and a of type NDArray[np.float64].
            - sos: NDArray[np.float64] with shape (n_sections, 6).
            - zpk: tuple(z, p, k) with z, p, k of type
              NDArray[np.complex128] and float

        """
        if coefficients_mode == FilterCoefficientsType.Sos:
            if self.has_sos:
                return self.sos.copy()
            if self.order > 500:
                warn(
                    "Order is above 500. Computing SOS might take a " + "long time",
                    stacklevel=2,
                )
            return sig.tf2sos(self.ba[0], self.ba[1])
        elif coefficients_mode == FilterCoefficientsType.Ba:
            if self.has_sos:
                return sig.sos2tf(self.sos)
            return deepcopy(self.ba)
        elif coefficients_mode == FilterCoefficientsType.Zpk:
            if self.has_zpk:
                return tuple(deepcopy(self.zpk))
            elif self.has_sos:
                return sig.sos2zpk(self.sos)

            # Check if filter is too long
            if self.order > 500:
                warn(
                    "Order is above 500. Computing zpk might take a " + "long time",
                    stacklevel=2,
                )
            return sig.tf2zpk(self.ba[0], self.ba[1])
        else:
            raise ValueError(f"{coefficients_mode} is not valid. Use sos, ba or zpk")

    # ======== Plots and prints ===============================================
    def show_info(self) -> None:
        """Prints all the filter parameters to the console."""
        print(self.metadata_str)

    def __adapt_length_to_order(self, length_samples: int) -> int:
        """Extend the requested IR length when it is shorter than the filter
        order."""
        if self.order <= length_samples:
            return length_samples

        new_length_samples = self.order + 100
        warn(
            f"length_samples ({length_samples}) is shorter than the filter "
            + f"order {self.order}. It is extended to {new_length_samples}.",
            stacklevel=3,
        )
        return new_length_samples

    def plot_magnitude(
        self,
        length_samples: int,
        range_hz: tuple[float, float] | None = (20.0, 20e3),
        normalize: MagnitudeNormalization = MagnitudeNormalization.NoNormalization,
        zero_phase: bool = False,
        show_info_box: bool = True,
        ax: Axes | None = None,
    ) -> tuple[Figure, Axes]:
        """Plots magnitude spectrum.
        Change parameters of spectrum with set_spectrum_parameters.

        Parameters
        ----------
        length_samples : int
            Length of IR for magnitude plot. See notes for details.
        range_hz : array-like with length 2, None, optional
            Range for which to plot the magnitude response. Use None to avoid
            setting any specific range. Default: [20, 20000].
        normalize : MagnitudeNormalization, optional
            Mode for normalization. Default: NoNormalization.
        zero_phase : bool, optional
            Plots magnitude for zero phase filtering. Default: `False`.
        show_info_box : bool, optional
            Shows an information box on the plot. Default: `True`.

        ax : `matplotlib.axes.Axes`, None, optional
            Axes to draw on, so that several plots can share one axis. A new
            figure is created when None. Default: None.

        Returns
        -------
        fig : `matplotlib.figure.Figure`
            Figure.
        ax : `matplotlib.axes.Axes`
            Axes.

        Notes
        -----
        - An IR of the filter is obtained by filtering a dirac impulse in the
          case of IIR filters. For FIR filters, the taps are used and,
          if necessary, zero-padded. The IR length determines the frequency
          resolution.

        """
        length_samples = self.__adapt_length_to_order(length_samples)
        ir = self.get_ir(length_samples=length_samples, zero_phase=zero_phase)
        fig, ax = ir.plot_magnitude(range_hz, normalize, show_info_box=False, ax=ax)
        if show_info_box:
            txt = self.metadata_str
            ax.text(
                0.1,
                0.5,
                txt,
                transform=ax.transAxes,
                verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="grey", alpha=0.75),
            )
        return fig, ax

    def plot_group_delay(
        self,
        length_samples: int,
        range_hz: tuple[float, float] | None = (20.0, 20e3),
        show_info_box: bool = False,
        ax: Axes | None = None,
    ) -> tuple[Figure, Axes]:
        """Plots group delay of the filter. Different methods are used for
        FIR or IIR filters.

        Parameters
        ----------
        length_samples : int
            Length of ir for magnitude plot.
        range_hz : array-like with length 2, None, optional
            Range for which to plot the magnitude response. Pass None to avoid
            setting any range. Default: [20, 20000].
        show_info_box : bool, optional
            Shows an information box on the plot. Default: `False`.

        ax : `matplotlib.axes.Axes`, None, optional
            Axes to draw on, so that several plots can share one axis. A new
            figure is created when None. Default: None.

        Returns
        -------
        fig : `matplotlib.figure.Figure`
            Figure.
        ax : `matplotlib.axes.Axes`
            Axes.

        """
        length_samples = self.__adapt_length_to_order(length_samples)
        if hasattr(self, "sos"):
            ba = sig.sos2tf(self.sos)
        else:
            ba = self.ba
        f, gd = _group_delay_filter(ba, length_samples, self.sampling_rate_hz)
        gd *= 1e3
        range_y: tuple[float, float] | None = None
        if any(abs(gd) > 50):
            range_y = (-2.0, 50.0)

        if range_hz is not None:
            inds = find_nearest_points_index_in_vector(range_hz, f)
            f = f[inds[0] : inds[1]]
            gd = gd[inds[0] : inds[1], ...]

        fig, ax = general_plot(
            x=f,
            matrix=gd[..., None],
            range_x=range_hz,
            range_y=range_y,
            ylabel="Group delay / ms",
            ax=ax,
        )
        if show_info_box:
            txt = self.metadata_str
            ax.text(
                0.1,
                0.5,
                txt,
                transform=ax.transAxes,
                verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="grey", alpha=0.75),
            )
        return fig, ax

    def plot_phase(
        self,
        length_samples: int,
        range_hz: tuple[float, float] | None = (20.0, 20e3),
        unwrap: bool = False,
        show_info_box: bool = False,
        ax: Axes | None = None,
    ) -> tuple[Figure, Axes]:
        """Plots phase spectrum.

        Parameters
        ----------
        length_samples : int, optional
            Length of IR for phase plot. See notes for details.
        range_hz : array-like with length 2, None, optional
            Range for which to plot the magnitude response.
            Default: [20, 20000].
        unwrap : bool, optional
            Unwraps the phase to show. Default: `False`.
        show_info_box : bool, optional
            Shows an information box on the plot. Default: `False`.

        ax : `matplotlib.axes.Axes`, None, optional
            Axes to draw on, so that several plots can share one axis. A new
            figure is created when None. Default: None.

        Returns
        -------
        fig : `matplotlib.figure.Figure`
            Figure.
        ax : `matplotlib.axes.Axes`
            Axes.

        Notes
        -----
        - An IR of the filter is obtained by filtering a dirac impulse in the
          case of IIR filters. For FIR filters, the taps are used and,
          if necessary, zero-padded. The IR length determines the frequency
          resolution.

        """
        length_samples = self.__adapt_length_to_order(length_samples)
        ir = self.get_ir(length_samples=length_samples)
        fig, ax = ir.plot_phase(range_hz, unwrap, ax=ax)
        if show_info_box:
            txt = self.metadata_str
            ax.text(
                0.1,
                0.5,
                txt,
                transform=ax.transAxes,
                verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="grey", alpha=0.75),
            )
        return fig, ax

    def plot_zp(
        self,
        show_info_box: bool = False,
        ax: Axes | None = None,
    ) -> tuple[Figure, Axes]:
        """Plots zeros and poles with the unit circle.

        Parameters
        ----------
        show_info_box : bool, optional
            Shows an information box on the plot. Default: `False`.

        ax : `matplotlib.axes.Axes`, None, optional
            Axes to draw on, so that several plots can share one axis. A new
            figure is created when None. Default: None.

        Returns
        -------
        fig : `matplotlib.figure.Figure`
            Figure.
        ax : `matplotlib.axes.Axes`
            Axes.

        """
        if self.has_zpk:
            z, p, k = self.zpk
        elif self.has_sos:
            z, p, k = sig.sos2zpk(self.sos)
        else:
            # Ask explicitly if filter is very long
            if self.order > 500:
                warn(
                    "Filter order is over 500. Computing zpk might take long",
                    stacklevel=2,
                )
            z, p, k = sig.tf2zpk(self.ba[0], self.ba[1])
        fig, ax = _zp_plot(z, p, ax=ax)
        ax.text(
            0.75,
            0.91,
            rf"$k={k:.1e}$",
            transform=ax.transAxes,
            verticalalignment="top",
        )
        if show_info_box:
            txt = self.metadata_str
            ax.text(
                0.1,
                0.5,
                txt,
                transform=ax.transAxes,
                verticalalignment="top",
                bbox=dict(boxstyle="round", facecolor="grey", alpha=0.75),
            )
        return fig, ax

    def plot_taps(
        self,
        show_info_box: bool = False,
        in_db: bool = False,
        ax: Axes | None = None,
    ) -> tuple[Figure, Axes]:
        """Plots filter taps for an FIR filter. IIR filters will raise an
        assertion error.

        Parameters
        ----------
        show_info_box : bool, optional
            Shows an information box on the plot. Default: `False`.
        in_db : bool, optional
            When True, the FIR coefficients are shown in dB. Default: `False`.

        ax : `matplotlib.axes.Axes`, None, optional
            Axes to draw on, so that several plots can share one axis. A new
            figure is created when None. Default: None.

        Returns
        -------
        fig : `matplotlib.figure.Figure`
            Figure.
        ax : `matplotlib.axes.Axes`
            Axes.

        """
        assert self.is_fir, "Plotting taps is only valid for FIR filters"
        t = np.arange(0, len(self)) / self.sampling_rate_hz
        txt = self.metadata_str if show_info_box else None
        return general_plot(
            t,
            to_db(self.ba[0], True) if in_db else self.ba[0],
            log_x=False,
            xlabel="Time / s",
            ylabel="Taps / 1",
            info_box=txt,
            tight_layout=True,
            ax=ax,
        )

    # ======== Saving and export ==============================================
    def save_filter(self, path: str) -> Self:
        """Saves the Filter object as a pickle.

        Parameters
        ----------
        path : str
            Path for the filter to be saved with format `.pkl`.

        """
        _check_path_format(path, "pkl")
        with open(path, "wb") as data_file:
            dump(self, data_file, HIGHEST_PROTOCOL)
        return self

    def copy(self) -> Self:
        """Returns a copy of the object.

        Returns
        -------
        new_sig : `Filter`
            Copy of filter.

        """
        return deepcopy(self)

    def apply_gain(self, gain_db: float | NDArray[np.float64]) -> Filter:
        """Return a copy of the filter with gain applied.

        Parameters
        ----------
        gain_db : float, NDArray[np.float64]
            Gain in dB to be applied.

        Returns
        -------
        Filter
            Filter with new gain.

        """
        filt = self.copy()
        gain_linear = from_db(np.atleast_1d(gain_db), True)
        if len(gain_linear) == 1:
            gain_linear = gain_linear[0]
        if filt.has_zpk:
            zpk = filt.zpk
            zpk[-1] = zpk[-1] * gain_linear
            filt.zpk = zpk
        if filt.has_sos:
            sos = filt.sos.copy()
            sos[-1, :3] *= gain_linear
            filt.sos = sos
        else:
            ba = filt.ba
            filt.ba = [ba[0] * gain_linear, ba[1]]
        return filt

    def resample_filter(self, new_sampling_rate_hz: int) -> Filter:
        """Return a copy of the filter resampled by mapping its zpk
        representation to the s-plane and reapplying the bilinear transform
        to the new sampling rate. This approach can deliver satisfactory
        results for filters whose poles and zeros correspond to low
        normalized frequencies (~0.1), but higher frequencies will get
        significantly distorted due to the bilinear mapping.

        Parameters
        ----------
        new_sampling_rate_hz : int
            Target sampling rate in Hz.

        Returns
        -------
        Filter
            Filter with new sampling rate.

        """
        z, p, k = self.get_coefficients(FilterCoefficientsType.Zpk)
        add_to_poles = max(0, len(z) - len(p))
        add_to_zeros = max(0, len(p) - len(z))

        f = 2 * self.sampling_rate_hz
        p = f * (p - 1) / (p + 1)
        z = z[z != -1.0]
        z = f * (z - 1) / (z + 1)

        if add_to_poles:
            p = np.hstack([p, [-f] * (len(z) - len(p))])
        if add_to_zeros:
            z = np.hstack([z, [-f] * (len(p) - len(z))])

        k /= np.real(np.prod(f - z) / np.prod(f - p))

        z, p, k = sig.bilinear_zpk(z, p, k, new_sampling_rate_hz)
        return Filter.from_zpk(z, p, k, new_sampling_rate_hz)
