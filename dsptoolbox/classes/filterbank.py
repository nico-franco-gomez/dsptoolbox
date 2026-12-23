from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy
from pickle import HIGHEST_PROTOCOL, dump
from typing import TYPE_CHECKING, Literal, Self, overload
from warnings import warn

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import convolve

from ..generators import dirac
from ..helpers.other import _check_path_format
from ..helpers.spectrum_utilities import _get_normalized_spectrum
from ..plots import general_plot
from ..standard._standard_backend import _group_delay_direct
from ..standard.enums import (
    FilterBankMode,
    FilterCoefficientsType,
    MagnitudeNormalization,
    SpectrumMethod,
    SpectrumScaling,
)
from .filter import Filter
from .filter_helpers import _filterbank_on_signal
from .impulse_response import ImpulseResponse
from .multibandsignal import MultiBandSignal
from .signal import Signal

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


class FilterBank:
    """Standard template for filter banks containing filters, filters' initial
    values, metadata and some useful plotting methods.

    """

    __sampling_rate_hz: int | list[int]

    # ======== Constructor and initializers ===================================
    def __init__(
        self,
        filters: list[Filter] | None = None,
        same_sampling_rate: bool = True,
        info: dict | None = None,
    ) -> None:
        """FilterBank object saves multiple filters and some metadata.
        It also allows for easy filtering with multiple filters.
        Since the digital filters that are supported are linear systems,
        the order in which they are saved and applied to a signal is not
        relevant.

        Parameters
        ----------
        filters : list, optional
            List containing filters.
        same_sampling_rate : bool, optional
            When `True`, every Filter should have the same sampling rate.
            Set to `False` for a multirate system. Default: `True`.
        info : dict, optional
            Dictionary containing general information about the filter bank.
            Some parameters of the filter bank are automatically read from
            the filters dictionary.

        Methods
        -------
        General
            add_filter, remove_filter, swap_filters, copy, save_filterbank.
        Prints and plots
            plot_magnitude, plot_phase, plot_group_delay, show_info.

        """
        if info is None:
            info = {}
        self.same_sampling_rate = same_sampling_rate
        self.filters: list[Filter] = filters if filters is not None else []
        self.info: dict = info

    @staticmethod
    def firs_from_file(path: str) -> FilterBank:
        """Read an audio file and return each channel as an FIR filter in a
        FilterBank.

        Parameters
        ----------
        path : str
            Path to audio file.

        """
        ir = ImpulseResponse.from_file(path)
        return FilterBank(
            [Filter.from_ba(ch, [1.0], ir.sampling_rate_hz) for ch in iter(ir)]
        )

    @property
    def metadata(self) -> dict:
        """Get a dictionary with metadata about the filter bank properties."""
        info: dict[str, object] = {}
        info["number_of_filters"] = self.number_of_filters
        info["same_sampling_rate"] = self.same_sampling_rate
        if self.same_sampling_rate:
            if hasattr(self, "sampling_rate_hz"):
                info["sampling_rate_hz"] = self.sampling_rate_hz
        info["types_of_filters"] = tuple(
            set([f.metadata["filter_type"] for f in self.filters])
        )
        return info

    @property
    def metadata_str(self) -> str:
        """Get a string with metadata about the filter bank properties."""
        header = "Filter Bank:"
        info = self.metadata
        for k in info:
            header += f""" | {str(k).replace("_", " ").capitalize()}: {info[k]}"""
        txt = header + "\n" + "–" * len(header)
        for ind, f1 in enumerate(self.filters):
            txt += "\n"
            txt += f"Filter {ind}:"
            filter_metadata = f1.metadata
            for kf in filter_metadata:
                txt += f""" | {str(kf).replace("_", " ").capitalize()}: {
                    filter_metadata[kf]
                }"""
        return txt

    def initialize_zi(self, number_of_channels: int = 1) -> Self:
        """Initiates the zi of the filters for the given number of channels.

        Parameters
        ----------
        number_of_channels : int, optional
            Number of channels is needed for the number of filters' zi's.
            Default: 1.

        """
        for f in self.filters:
            f.initialize_zi(number_of_channels)
        return self

    @property
    def sampling_rate_hz(self) -> int | list[int]:
        """Get the sampling rate(s) in Hz.

        Returns
        -------
        int | list[int]
            Sampling rate in Hz. Returns a single integer if
            `same_sampling_rate` is True, otherwise a list of integers.

        """
        return self.__sampling_rate_hz

    @sampling_rate_hz.setter
    def sampling_rate_hz(self, new_sampling_rate_hz: int | ArrayLike) -> None:
        """Set the sampling rate(s) in Hz.

        Parameters
        ----------
        new_sampling_rate_hz : int or array-like
            Sampling rate(s) in Hz. If `same_sampling_rate` is True, must be
            a single integer. If False, can be a sequence of integers with
            length matching the number of filters.

        Raises
        ------
        AssertionError
            If a scalar is not provided when `same_sampling_rate` is True.

        Notes
        -----
        When `same_sampling_rate` is False, allows each filter to have a
        different sampling rate.

        """
        new_sampling_rate_hz = np.asarray(new_sampling_rate_hz).squeeze()
        if self.same_sampling_rate:
            assert new_sampling_rate_hz.ndim == 0, (
                "Sampling rate should be only an integer"
            )
            self.__sampling_rate_hz = int(new_sampling_rate_hz)
        else:
            new_sampling_rate_hz = np.atleast_1d(new_sampling_rate_hz)
            self.__sampling_rate_hz = [int(s) for s in new_sampling_rate_hz]

    @property
    def filters(self) -> list[Filter]:
        """Get the list of filters in the FilterBank.

        Returns
        -------
        list[Filter]
            List of Filter objects contained in this FilterBank.

        """
        return self.__filters

    @filters.setter
    def filters(self, new_filters: list[Filter] | None) -> None:
        """Set the list of filters in the FilterBank.

        Parameters
        ----------
        new_filters : list of Filter or None
            List of Filter objects. If None or empty, the filters list is
            cleared. When filters are set, their sampling rates are extracted
            and must be consistent with the `same_sampling_rate` setting.

        Raises
        ------
        AssertionError
            If filters are not passed as a list, contain non-Filter objects,
            or if sampling rates don't match when `same_sampling_rate` is True.

        Notes
        -----
        When filters are set, the FilterBank's sampling_rate property is
        automatically updated from the filter(s).

        """
        if new_filters is None:
            new_filters = []
        if type(new_filters) is tuple:
            new_filters = list(new_filters)
        assert type(new_filters) is list, "Filters have to be passed as a list"
        if new_filters:
            if self.same_sampling_rate:
                self.sampling_rate_hz = new_filters[0].sampling_rate_hz
            else:
                sr = []
                for f in new_filters:
                    sr.append(f.sampling_rate_hz)
                self.sampling_rate_hz = sr
            for ind, f in enumerate(new_filters):
                assert type(f) is Filter, (
                    f"Object at index {ind} is not a supported Filter"
                )
                if self.same_sampling_rate:
                    assert f.sampling_rate_hz == self.sampling_rate_hz, (
                        "Sampling rates do not match"
                    )
        self.__filters = new_filters

    @property
    def number_of_filters(self) -> int:
        """Get the number of filters in the FilterBank.

        Returns
        -------
        int
            Number of Filter objects contained.

        """
        return len(self.__filters)

    def __len__(self) -> int:
        return len(self.__filters)

    def __iter__(self) -> Iterator[Filter]:
        return iter(self.filters)

    def __str__(self) -> str:
        return self.metadata_str

    @property
    def same_sampling_rate(self) -> bool:
        """Get whether all filters share the same sampling rate.

        Returns
        -------
        bool
            True if all filters have the same sampling rate, False otherwise
            (multirate system).

        """
        return self.__same_sampling_rate

    @same_sampling_rate.setter
    def same_sampling_rate(self, new_same: bool) -> None:
        """Set whether all filters share the same sampling rate.

        Parameters
        ----------
        new_same : bool
            When True, all filters in this FilterBank must have the same
            sampling rate. When False, allows filters with different sampling
            rates (multirate system).

        Raises
        ------
        AssertionError
            If new_same is not a boolean.

        """
        assert type(new_same) is bool, "same_sampling_rate must be a boolean"
        self.__same_sampling_rate = new_same

    # ======== Add and remove =================================================
    def add_filter(self, filt: Filter, index: int | None = None) -> Self:
        """Return a copy of the filter bank with a new filter added at the
        given index.

        Parameters
        ----------
        filt : `Filter`
            Filter to be added to the FilterBank.
        index : int, None, optional
            Index at which to insert the new Filter. Pass None to append it
            at the end. Default: None.

        Returns
        -------
        Self
            New filter bank with the filter added.

        """
        new = self.copy()
        if not new.filters:
            new.sampling_rate_hz = filt.sampling_rate_hz
            new.filters = [filt]
            return new

        fs = new.filters.copy()
        if new.same_sampling_rate:
            assert new.sampling_rate_hz == filt.sampling_rate_hz, (
                "Sampling rates do not match"
            )
        if index is None:
            fs.append(filt)
        else:
            fs.insert(index, filt)
        new.filters = fs
        return new

    def remove_filter(self, index: int | None = None) -> Self:
        """Return a copy of the filter bank with a filter removed.

        Parameters
        ----------
        index : int, None, optional
            Index in the filters list at which the filter will be erased.
            Pass None to remove the last filter. Default: None.

        Returns
        -------
        Self
            New filter bank with the filter removed.

        Notes
        -----
        - Use `pop_filter()` to also get the removed filter back.

        """
        return self.pop_filter(index)[0]

    def pop_filter(self, index: int | None = None) -> tuple[Self, Filter]:
        """Return a copy of the filter bank with a filter removed, together
        with the removed filter.

        Parameters
        ----------
        index : int, None, optional
            Index in the filters list at which the filter will be erased.
            Pass None to remove the last filter. Default: None.

        Returns
        -------
        new_filter_bank : FilterBank
            New filter bank with the filter removed.
        removed_filter : Filter
            The filter that was removed.

        """
        assert self.filters, "There are no filters to remove"
        if index is None:
            index = len(self.filters) - 1
        assert index in range(len(self.filters)), (
            f"There is no filter at index {index}."
        )
        new = self.copy()
        n_f = new.filters.copy()
        removed_filter = n_f.pop(index)
        new.filters = n_f
        return new, removed_filter

    def swap_filters(self, new_order: ArrayLike) -> Self:
        """Return a copy of the filter bank with the filters rearranged in
        the new given order.

        Parameters
        ----------
        new_order : array-like
            New rearrangement of filters.

        Returns
        -------
        Self
            New filter bank with the filters rearranged.

        """
        new_order = np.array(new_order).squeeze()
        assert new_order.ndim == 1, (
            "Too many or too few dimensions are given in the new "
            + "arrangement vector"
        )
        assert self.number_of_filters == len(new_order), (
            "The number of filters does not match"
        )
        assert all(new_order < self.number_of_filters) and all(new_order >= 0), (
            "Indexes of new filters have to be in "
            + f"[0, {self.number_of_filters - 1}]"
        )
        assert len(np.unique(new_order)) == len(new_order), (
            "There are repeated indexes in the new order vector"
        )
        new = self.copy()
        new.filters = [self.filters[i] for i in new_order]
        return new

    # ======== Filtering ======================================================
    @overload
    def filter_signal(
        self,
        signal: Signal,
        mode: Literal[FilterBankMode.Sequential, FilterBankMode.Summed],
        activate_zi: bool = False,
        zero_phase: bool = False,
    ) -> Signal:
        pass

    @overload
    def filter_signal(
        self,
        signal: Signal,
        mode: Literal[FilterBankMode.Parallel],
        activate_zi: bool = False,
        zero_phase: bool = False,
    ) -> MultiBandSignal:
        pass

    @overload
    def filter_signal(
        self,
        signal: Signal,
        mode: FilterBankMode,
        activate_zi: bool = False,
        zero_phase: bool = False,
    ) -> Signal | MultiBandSignal:
        pass

    def filter_signal(
        self,
        signal: Signal,
        mode: FilterBankMode,
        activate_zi: bool = False,
        zero_phase: bool = False,
    ) -> Signal | MultiBandSignal:
        """Applies the filter bank to a signal and returns a multiband signal
        or a `Signal` object.

        Parameters
        ----------
        signal : `Signal`
            Signal to be filtered.
        mode : FilterBankMode
            Way to apply filter bank to the signal.
        activate_zi : bool, optional
            Takes in the filter initial values and updates them for
            streaming purposes. Default: `False`.
        zero_phase : bool, optional
            Activates zero_phase filtering for the filter bank. It cannot be
            used at the same time with `zi=True`. Default: `False`.

        Returns
        -------
        new_sig : `Signal` or `MultiBandSignal`
            New signal after filtering. It is a `MultiBandSignal` for the
            Parallel mode and a `Signal` for Sequential and Summed.

        """
        if type(signal) is MultiBandSignal:
            raise TypeError(
                "This method only supports Signal objects. Use "
                + "filter_multiband_signal() for multirate parallel filtering"
            )

        if mode in (FilterBankMode.Sequential, FilterBankMode.Summed):
            assert self.same_sampling_rate, (
                "Multirate filtering is not valid for sequential or summed "
                + "filtering"
            )
        assert np.all(signal.sampling_rate_hz == self.sampling_rate_hz), (
            "Sampling rates do not match"
        )
        if zero_phase:
            assert not activate_zi, (
                "Zero-phase filtering and zi cannot be used at " + "the same time"
            )
        if activate_zi:
            if not hasattr(self.filters[0], "zi"):
                self.initialize_zi(signal.number_of_channels)
            if len(self.filters[0].zi) != signal.number_of_channels:
                self.initialize_zi(signal.number_of_channels)

        new_sig = _filterbank_on_signal(
            signal,
            self.filters,
            mode=mode,
            activate_zi=activate_zi,
            zero_phase=zero_phase,
            same_sampling_rate=self.same_sampling_rate,
        )
        return new_sig

    def filter_multiband_signal(
        self,
        mbsignal: MultiBandSignal,
        activate_zi: bool = False,
        zero_phase: bool = False,
    ) -> MultiBandSignal:
        """Applies the filter bank to a `MultiBandSignal` and returns the
        output as a `MultiBandSignal` as well. Only `'parallel'` mode is
        supported.

        NOTE: all channels contained in the `MultiBandSignal` are filtered.

        Parameters
        ----------
        mbsignal : `MultiBandSignal`
            Signal to be filtered.
        activate_zi : bool, optional
            Takes in the filter initial values and updates them for
            streaming purposes. Default: `False`.
        zero_phase : bool, optional
            Activates zero_phase filtering for the filter bank. It cannot be
            used at the same time with `zi=True`. Default: `False`.

        Returns
        -------
        new_sig : `MultiBandSignal`.
            New signal after filtering.

        """
        assert np.all(mbsignal.sampling_rate_hz == self.sampling_rate_hz), (
            "Sampling rates do not match"
        )
        if zero_phase:
            assert not activate_zi, (
                "Zero-phase filtering and zi cannot be used at " + "the same time"
            )
        if activate_zi:
            if not hasattr(self.filters[0], "zi"):
                self.initialize_zi(mbsignal.number_of_channels)
            if len(self.filters[0].zi) != mbsignal.number_of_channels:
                self.initialize_zi(mbsignal.number_of_channels)

        new_sig = mbsignal.copy()

        for n in range(mbsignal.number_of_bands):
            new_sig.bands[n] = self.filters[n].filter_signal(
                mbsignal.bands[n],
                channels=None,
                activate_zi=activate_zi,
                zero_phase=zero_phase,
            )
        return new_sig

    # ======== Get impulse ====================================================
    @overload
    def get_ir(
        self,
        length_samples: int,
        mode: Literal[FilterBankMode.Parallel],
        zero_phase: bool = False,
    ) -> MultiBandSignal:
        pass

    @overload
    def get_ir(
        self,
        length_samples: int,
        mode: Literal[FilterBankMode.Sequential, FilterBankMode.Summed],
        zero_phase: bool = False,
    ) -> Signal:
        pass

    def get_ir(
        self, length_samples: int, mode: FilterBankMode, zero_phase: bool = False
    ) -> Signal | MultiBandSignal:
        """Returns impulse response from the filter bank.

        Parameters
        ----------
        length_samples : int
            Length of the impulse response to be generated. If some filter
            is longer than the given length, then the length is adapted.
        mode : FilterBankMode
            Filtering mode.
        zero_phase : bool, optional
            When `True`, zero phase filtering is activated. Default: `False`.

        Returns
        -------
        ir : `MultiBandSignal` or `Signal`
            Impulse response of the filter bank.

        """
        if not self.same_sampling_rate:
            assert mode == FilterBankMode.Parallel, (
                "Multirate filter bank can only deliver an IR in parallel mode"
            )
            mb = MultiBandSignal(same_sampling_rate=False)
            sr = self.sampling_rate_hz
            assert isinstance(sr, list)
            for ind, f in enumerate(self.filters):
                d = dirac(
                    length_samples,
                    delay_samples=0,
                    sampling_rate_hz=sr[ind],
                    number_of_channels=1,
                )
                mb = mb.add_band(f.filter_signal(d, zero_phase=zero_phase))
            return mb

        sampling_rate_hz = self.sampling_rate_hz
        assert isinstance(sampling_rate_hz, int)
        d = dirac(
            length_samples=self.__adapt_length_to_filters(length_samples),
            number_of_channels=1,
            sampling_rate_hz=sampling_rate_hz,
        )
        return self.filter_signal(d, mode, zero_phase=zero_phase)

    def __adapt_length_to_filters(self, length_samples: int) -> int:
        """Extend the requested length when a filter is longer than it."""
        max_order = max(f.order for f in self.filters)
        if max_order > length_samples:
            warn(
                f"Filter order {max_order} is longer than {length_samples}."
                + " The length will be adapted to be 100 samples longer than"
                + " the longest filter",
                stacklevel=3,
            )
            length_samples = max_order + 100
        return length_samples

    def __skip_plot_for_multirate(self) -> bool:
        """Plotting a multirate filter bank on a single axis is not
        meaningful, since each band has its own frequency axis."""
        if self.same_sampling_rate:
            return False
        warn(
            "Plotting for multirate FilterBank is not supported, skipping plots",
            stacklevel=3,
        )
        return True

    def get_transfer_function(
        self, frequency_vector_hz: NDArray[np.float64], mode: FilterBankMode
    ) -> NDArray[np.complex128]:
        """Compute the complex transfer function of the filter bank for
        specified frequencies. The output is based on the filter bank filtering
        mode.

        Parameters
        ----------
        frequency_vector_hz : NDArray[np.float64]
            Frequency vector to evaluate frequencies at.
        mode : FilterBankMode
            Way of applying the filter bank. If `"parallel"`, the resulting
            transfer function will have shape (frequency, filter). In the cases
            of `"sequential"` and `"summed"`, it will have shape (frequency).

        Returns
        -------
        NDArray[np.complex128]
            Complex transfer function of the filter bank.

        """
        match mode:
            case FilterBankMode.Parallel:
                h: NDArray[np.complex128] = np.zeros(
                    (len(frequency_vector_hz), self.number_of_filters),
                    dtype=np.complex128,
                )
                for ind, f in enumerate(self.filters):
                    h[:, ind] = f.get_transfer_function(frequency_vector_hz)
            case FilterBankMode.Sequential:
                h = np.ones(len(frequency_vector_hz), dtype=np.complex128)
                for f in self.filters:
                    h *= f.get_transfer_function(frequency_vector_hz)
            case FilterBankMode.Summed:
                h = np.zeros(len(frequency_vector_hz), dtype=np.complex128)
                for f in self.filters:
                    h += f.get_transfer_function(frequency_vector_hz)
            case _:
                raise ValueError("No valid mode")
        return h

    # ======== Prints and plots ===============================================
    def show_info(self) -> Self:
        """Show information about the filter bank."""
        print(self.metadata_str)
        return self

    def plot_magnitude(
        self,
        length_samples: int,
        mode: FilterBankMode,
        range_hz: tuple[float, float] | None = (20.0, 20e3),
        zero_phase: bool = False,
        ax: Axes | None = None,
    ) -> tuple[Figure, Axes] | None:
        """Plots the magnitude response of each filter.

        Parameters
        ----------
        length_samples : int
            Length (in samples) of the IR to be generated for the plot.
        mode : FilterBankMode
            Type of plot. `'parallel'` plots every filter's frequency response,
            `'sequential'` plots the frequency response after having filtered
            one impulse with every filter in the FilterBank. `'summed'`
            sums up every frequency response.
        range_hz : array-like, None, optional
            Range of Hz to plot. Use None to avoid any specific range.
            Default: [20., 20e3].
        zero_phase : bool, optional
            When `True`, zero-phase filtering is used. Default: `False`.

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
        if self.__skip_plot_for_multirate():
            return None
        # Filtering and plot
        if mode == FilterBankMode.Parallel:
            mb = self.get_ir(length_samples, mode, zero_phase)
            specs = []
            for b in mb.bands:
                b.spectrum_method = SpectrumMethod.FFT
                b.spectrum_scaling = SpectrumScaling.FFTBackward
                f, sp = _get_normalized_spectrum(
                    *b.get_spectrum(),
                    b.spectrum_scaling.is_amplitude_scaling(),
                    f_range_hz=range_hz,
                    normalize=MagnitudeNormalization.NoNormalization,
                    smoothing=0.0,
                    phase=False,
                    calibrated_data=False,
                )
                specs.append(np.squeeze(sp))
            specs = np.array(specs).T
            if np.min(specs) < np.max(specs) - 50:
                range_y = (float(np.max(specs) - 50), float(np.max(specs) + 2))
            else:
                range_y = None
            fig, ax = general_plot(
                f,
                specs,
                range_hz,
                ylabel="Magnitude / dB",
                labels=[f"Filter {h}" for h in range(mb.number_of_bands)],
                range_y=range_y,
                tight_layout=False,
                ax=ax,
            )
        elif mode == FilterBankMode.Sequential:
            bs = self.get_ir(length_samples, mode, zero_phase)
            bs.spectrum_method = SpectrumMethod.FFT
            bs.spectrum_scaling = SpectrumScaling.FFTBackward
            f, sp = _get_normalized_spectrum(
                *bs.get_spectrum(),
                bs.spectrum_scaling.is_amplitude_scaling(),
                f_range_hz=range_hz,
                normalize=MagnitudeNormalization.NoNormalization,
                smoothing=0.0,
                phase=False,
                calibrated_data=False,
            )
            fig, ax = general_plot(
                f,
                sp,
                range_hz,
                ylabel="Magnitude / dB",
                labels=[
                    f"Sequential - Channel {n}" for n in range(bs.number_of_channels)
                ],
                ax=ax,
            )
        elif mode == FilterBankMode.Summed:
            bs = self.get_ir(length_samples, mode, zero_phase)
            bs.spectrum_method = SpectrumMethod.FFT
            bs.spectrum_scaling = SpectrumScaling.FFTBackward
            f, sp = bs.get_spectrum()
            f, sp = _get_normalized_spectrum(
                f,
                sp,
                bs.spectrum_scaling.is_amplitude_scaling(),
                f_range_hz=range_hz,
                normalize=MagnitudeNormalization.NoNormalization,
                smoothing=0.0,
                phase=False,
                calibrated_data=False,
            )
            fig, ax = general_plot(
                f,
                sp,
                range_hz,
                ylabel="Magnitude / dB",
                labels=["Summed"],
                ax=ax,
            )
        else:
            raise ValueError("Invalid filter bank mode")
        return fig, ax

    def plot_phase(
        self,
        length_samples: int,
        mode: FilterBankMode,
        range_hz: tuple[float, float] | None = (20, 20e3),
        unwrap: bool = False,
        zero_phase: bool = False,
        ax: Axes | None = None,
    ) -> tuple[Figure, Axes] | None:
        """Plots the phase response of each filter.

        Parameters
        ----------
        length_samples : int
            Length (in samples) of the IR to be generated for the plot.
        mode : FilterBankMode
            Type of plot. `'parallel'` plots every filter's frequency response,
            `'sequential'` plots the frequency response after having filtered
            one impulse with every filter in the FilterBank. `'summed'`
            sums up every filter output.
        range_hz : array-like, optional
            Range of Hz to plot. Default: [20, 20e3].
        unwrap : bool, optional
            When `True`, unwrapped phase is plotted. Default: `False`.
        zero_phase : bool, optional
            When `True`, zero-phase filtering is used to generate the IR.
            Default: `False`.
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
        if self.__skip_plot_for_multirate():
            return None
        # Plot
        if mode == FilterBankMode.Parallel:
            mb = self.get_ir(length_samples, mode, zero_phase)
            phase = []
            f = mb.bands[0].get_spectrum()[0]
            for b in mb.bands:
                phase.append(np.angle(b.get_spectrum()[1]))
            phase_plot = np.squeeze(np.array(phase).T)
            if unwrap:
                phase_plot = np.unwrap(phase_plot, axis=0)
            fig, ax = general_plot(
                f,
                phase_plot,
                range_hz,
                ylabel="Phase / rad",
                labels=[f"Filter {h}" for h in range(mb.number_of_bands)],
                tight_layout=False,
                ax=ax,
            )
        elif mode == FilterBankMode.Sequential:
            bs = self.get_ir(length_samples, mode, zero_phase)
            f, sp = bs.get_spectrum()
            ph = np.angle(sp)
            if unwrap:
                ph = np.unwrap(ph, axis=0)
            fig, ax = general_plot(
                f,
                ph,
                range_hz,
                ylabel="Phase / rad",
                labels=[
                    f"Sequential - Channel {n}" for n in range(bs.number_of_channels)
                ],
                ax=ax,
            )
        elif mode == FilterBankMode.Summed:
            bs = self.get_ir(length_samples, mode, zero_phase)
            f, sp = bs.get_spectrum()
            ph = np.angle(sp)
            if unwrap:
                ph = np.unwrap(ph, axis=0)
            fig, ax = general_plot(
                f,
                ph,
                range_hz,
                ylabel="Phase / rad",
                labels=["Summed"],
                ax=ax,
            )
        else:
            raise ValueError("Invalid filter bank mode")
        return fig, ax

    def plot_group_delay(
        self,
        length_samples: int,
        mode: FilterBankMode,
        range_hz: tuple[float, float] | None = (20.0, 20e3),
        zero_phase: bool = False,
        ax: Axes | None = None,
    ) -> tuple[Figure, Axes] | None:
        """Plots the group delay of each filter.

        Parameters
        ----------
        length_samples : int
            Length (in samples) of the IR to be generated for the plot.
        mode : FilterBankMode
            Type of plot. `'parallel'` plots every filter's frequency response,
            `'sequential'` plots the frequency response after having filtered
            one impulse with every filter in the FilterBank. `'summed'`
            sums up every filter output.
        range_hz : array-like, optional
            Range of Hz to plot. Default: [20, 20e3].
        zero_phase : bool, optional
            When `True`, zero phase filtering is activated. Default: `False`.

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
        if self.__skip_plot_for_multirate():
            return None
        # Plot
        if mode == FilterBankMode.Parallel:
            mb = self.get_ir(length_samples, mode, zero_phase)
            gd = []
            f = mb.bands[0].get_spectrum()[0]
            for b in mb.bands:
                gd.append(
                    _group_delay_direct(
                        np.squeeze(b.get_spectrum()[1]), delta_f=f[1] - f[0]
                    )
                )
            gd_plot = np.squeeze(np.array(gd).T) * 1e3
            fig, ax = general_plot(
                f,
                gd_plot,
                range_hz,
                ylabel="Group delay / ms",
                labels=[f"Filter {h}" for h in range(mb.number_of_bands)],
                tight_layout=False,
                ax=ax,
            )
        elif mode == FilterBankMode.Sequential:
            bs = self.get_ir(length_samples, mode, zero_phase)
            f, sp = bs.get_spectrum()
            gd = _group_delay_direct(sp.squeeze(), f[1] - f[0]) * 1e3
            fig, ax = general_plot(
                f,
                gd[..., None],
                range_hz,
                ylabel="Group delay / ms",
                labels=[
                    f"Sequential - Channel {n}" for n in range(bs.number_of_channels)
                ],
                ax=ax,
            )
        elif mode == FilterBankMode.Summed:
            bs = self.get_ir(length_samples, mode, zero_phase)
            f, sp = bs.get_spectrum()
            gd = _group_delay_direct(sp.squeeze(), f[1] - f[0]) * 1e3
            fig, ax = general_plot(
                f,
                gd[..., None],
                range_hz,
                ylabel="Group delay / ms",
                labels=["Summed"],
                ax=ax,
            )
        else:
            raise ValueError("Invalid filter bank mode")
        return fig, ax

    # ======== Saving and export ==============================================
    def save_filterbank(self, path: str) -> Self:
        """Saves the FilterBank object as a pickle.

        Parameters
        ----------
        path : str
            Path for the filter bank to be saved with format `.pkl`.

        """
        _check_path_format(path, "pkl")
        with open(path, "wb") as data_file:
            dump(self, data_file, HIGHEST_PROTOCOL)
        return self

    def copy(self) -> Self:
        """Returns a copy of the object.

        Returns
        -------
        Self
            Copy of filter bank.

        """
        return deepcopy(self)

    def apply_gain(self, gain_db: float | NDArray[np.float64]) -> Self:
        """Return a copy of the filter bank with gain applied to its
        filters. When passing a single gain value, this will be applied to
        all filters. See notes for details.

        Parameters
        ----------
        gain_db : float, NDArray[np.float64]
            Gain in dB to be applied. If it is an array, it should have as
            many elements as there are filters in the filter bank.

        Returns
        -------
        Self
            Filter bank with new gain.

        Notes
        -----
        - It should be regarded how the filter bank will be used. If the
          intended mode is "parallel", then a single gain value will modify
          each band. If "sequential", the gain value will be applied to the
          output signal for each filter. In the latter case, a single filter
          should get the gain modification.

        """
        gain = np.atleast_1d(gain_db)
        assert len(gain) == 1 or len(gain) == self.number_of_filters, (
            "Incompatible number of gains"
        )
        if len(gain) == 1:
            gain = np.repeat(gain, self.number_of_filters)
        new = self.copy()
        new.filters = [f.apply_gain(g) for f, g in zip(new.filters, gain, strict=True)]
        return new

    def merge_filters(self) -> Filter:
        """Return a filter that concatenates all filters in the bank. For
        FIR filters, it is the result of convolving all FIR filters. For
        IIR, their SOS are concatenated. Mixed types will raise an error.

        Returns
        -------
        Filter
            Combined filter.

        """
        filts = self.filters
        assert len(filts) > 1, "There must be at least two filters to combine"
        assert all([filts[0].sampling_rate_hz == f.sampling_rate_hz for f in filts]), (
            "Sampling rates do not match"
        )

        if filts[0].is_fir:
            assert all([f.is_fir for f in filts]), "Some filter is not FIR"
            b_coefficients = filts[0].ba[0].copy()
            for ind in range(1, len(filts)):
                b_coefficients = convolve(
                    b_coefficients, filts[ind].ba[0], mode="full", method="auto"
                )
            return Filter.from_ba(b_coefficients, [1.0], filts[0].sampling_rate_hz)

        assert all([f.is_iir for f in filts]), "Some filter is not IIR"
        sos = filts[0].get_coefficients(FilterCoefficientsType.Sos)
        for ind in range(1, len(filts)):
            sos = np.concatenate(
                [sos, filts[ind].get_coefficients(FilterCoefficientsType.Sos)],
                axis=0,
            )
        return Filter.from_sos(sos, filts[0].sampling_rate_hz)

    def append_filterbanks(self, others: list[FilterBank]) -> Self:
        """Return a copy of the filter bank with the filters of other filter
        banks appended.

        Parameters
        ----------
        others : list[FilterBank]
            Other filter banks whose filters should be appended.

        Returns
        -------
        Self
            New filter bank with all filters.

        """
        fbs = [self] + list(others)
        assert len(fbs) > 1, "At least one other filter bank should be passed"
        for f in fbs:
            assert f.same_sampling_rate == fbs[0].same_sampling_rate, (
                "Sampling rates do not match"
            )
            assert f.sampling_rate_hz == fbs[0].sampling_rate_hz, (
                "Sampling rates do not match"
            )

        new_fb = self.copy()
        for other in others:
            new_fb.filters += deepcopy(other.filters)
        return new_fb
