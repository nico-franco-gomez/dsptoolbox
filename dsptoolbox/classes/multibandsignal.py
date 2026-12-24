from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy
from pickle import HIGHEST_PROTOCOL, dump
from typing import TYPE_CHECKING, Any, Self, cast
from warnings import warn

import numpy as np
from numpy import array, atleast_1d, complex128, unique, zeros
from numpy.typing import ArrayLike, NDArray

from ..helpers.other import _check_path_format
from ._multibandsignal_processing import MultiBandSignalProcessing
from ._multichannel_data import MultichannelData
from .signal import Signal

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


class MultiBandSignal(MultiBandSignalProcessing, MultichannelData):
    """The `MultiBandSignal` class contains multiple Signal objects which are
    to be interpreted as frequency bands of the same signal. Since every
    signal has also multiple channels, the object resembles somewhat a
    3D-Matrix representation of a signal.

    The `MultiBandSignal` can be multirate system if the attribute
    `same_sampling_rate` is set to `False`. A dictionary called `info` can
    also carry all kinds of metadata that might characterize the signals.

    """

    # ======== Constructor and initializers ===================================
    def __init__(
        self,
        bands: list[Signal] | None = None,
        same_sampling_rate: bool = True,
        info: dict | None = None,
    ) -> None:
        """`MultiBandSignal` contains a composite band list where each index
        is a Signal object with the same number of channels. For multirate
        systems, the parameter `same_sampling_rate` has to be set to `False`.

        Parameters
        ----------
        bands : list, optional
            List or tuple containing different Signal objects. All of them
            should be associated to the same Signal. This means that the
            channel numbers have to match. Set to `None` for initializing the
            object. Default: `None`.
        same_sampling_rate : bool, optional
            When `True`, every Signal should have the same sampling rate.
            Set to `False` for a multirate system. Default: `True`.
        info : dict, optional
            A dictionary with generic information about the `MultiBandSignal`
            can be passed. Default: `None`.

        """
        if info is None:
            info = {}
        self.same_sampling_rate = same_sampling_rate
        self.bands = bands if bands is not None else []
        self.info: dict = info

    # ======== Properties and setters =========================================
    @property
    def sampling_rate_hz(self) -> int | list[int]:
        """Get the sampling rate(s) in Hz.

        Returns
        -------
        int | list[int]
            Sampling rate(s) in Hz. Returns a single integer if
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
            length matching the number of bands.

        Raises
        ------
        AssertionError
            If the number of sampling rates does not match the number of bands
            when `same_sampling_rate` is False, or if a scalar is not provided
            when `same_sampling_rate` is True.

        """
        new_sampling_rate_hz = array(new_sampling_rate_hz)
        if self.same_sampling_rate:
            new_sampling_rate_hz = new_sampling_rate_hz.squeeze()
            assert new_sampling_rate_hz.ndim == 0, (
                "MultiBandSignal has only one sample rate"
            )
            self.__sampling_rate_hz: int | list[int] = int(new_sampling_rate_hz)
        else:
            new_sampling_rate_hz = atleast_1d(new_sampling_rate_hz)
            if hasattr(self, "_MultiBandSignal__bands"):
                assert self.number_of_bands == len(new_sampling_rate_hz), (
                    "Number of bands does not match number of sampling rates"
                )
            self.__sampling_rate_hz = [int(s) for s in new_sampling_rate_hz]

    @property
    def bands(self) -> list[Signal]:
        """Get the list of signal bands.

        Returns
        -------
        list[Signal]
            List of Signal objects representing the bands.

        """
        return self.__bands

    @bands.setter
    def bands(self, new_bands: list[Signal] | None) -> None:
        """Set the list of signal bands.

        Parameters
        ----------
        new_bands : list of Signal or None
            List of Signal objects representing the bands. If None or empty,
            the bands list is cleared. All signals must have:
            - The same number of channels
            - Consistent complex/real type
            - If `same_sampling_rate` is True: same sampling rate and duration

        Raises
        ------
        AssertionError
            If bands are not a list, contain non-Signal objects, have
            inconsistent channel counts, mixed complex/real types, or if
            sampling rates/durations don't match when required.

        Notes
        -----
        Setting bands automatically updates the sampling_rate property and
        validates consistency constraints based on the `same_sampling_rate` setting.

        """
        if new_bands is None:
            new_bands = []
        if type(new_bands) is tuple:
            new_bands = list(new_bands)
        assert type(new_bands) is list, "bands has to be a list"
        if new_bands:
            # Validate before mutating: the sampling rate setter cross-checks
            # against the band count, so the bands must be stored first
            number_of_channels = new_bands[0].number_of_channels
            complex_data = new_bands[0].time_data_imaginary is not None
            expected_length_samples = new_bands[0].length_samples
            sr = []
            for s in new_bands:
                assert isinstance(s, Signal), (
                    f"{type(s)} is not a valid " + "band type. Use Signal objects"
                )
                assert s.number_of_channels == number_of_channels, (
                    "Signals have different number of channels. This "
                    + "behavior is not supported"
                )
                assert (s.time_data_imaginary is not None) == complex_data, (
                    "Some bands have imaginary time data and others do "
                    + "not. This behavior is not supported."
                )
                if self.same_sampling_rate:
                    assert s.sampling_rate_hz == new_bands[0].sampling_rate_hz, (
                        "Not all Signals have the same sampling rate. "
                        + "If you wish to create a multirate system, set "
                        + "same_sampling_rate to False"
                    )
                    assert s.time_data.shape[0] == expected_length_samples, (
                        "The length of the bands is not always the same. "
                        + "This behavior is not supported if there is a "
                        + "constant sampling rate"
                    )
                sr.append(s.sampling_rate_hz)

            self.__number_of_channels = number_of_channels
            self.__bands: list[Signal] = new_bands
            self.sampling_rate_hz = (
                new_bands[0].sampling_rate_hz if self.same_sampling_rate else sr
            )
        else:
            self.__number_of_channels = 0
            self.__bands = new_bands

    @property
    def same_sampling_rate(self) -> bool:
        """Get whether all bands share the same sampling rate.

        Returns
        -------
        bool
            True if all bands have the same sampling rate, False otherwise
            (multirate system).

        """
        return self.__same_sampling_rate

    @same_sampling_rate.setter
    def same_sampling_rate(self, new_same: bool) -> None:
        """Set whether all bands share the same sampling rate.

        Parameters
        ----------
        new_same : bool
            When True, all bands in this MultiBandSignal must have the same
            sampling rate. When False, allows bands with different sampling
            rates (multirate system).

        Raises
        ------
        AssertionError
            If new_same is not a boolean.

        Notes
        -----
        When `same_sampling_rate` is True, all bands must also have the same
        duration in samples.

        """
        assert type(new_same) is bool, "Same sampling rate attribute must be a boolean"
        self.__same_sampling_rate = new_same

    @property
    def number_of_bands(self) -> int:
        """Get the number of bands in the MultiBandSignal.

        Returns
        -------
        int
            Number of Signal objects (bands) contained.

        """
        return len(self.bands)

    @property
    def number_of_channels(self) -> int:
        """Get the number of channels in each band.

        Returns
        -------
        int
            Number of channels. All bands must have the same number
            of channels. It is 0 when there are no bands.

        """
        return self.__number_of_channels

    @property
    def length_seconds(self) -> float:
        """Get the duration of the signal in seconds.

        Returns
        -------
        float
            Duration in seconds. Returns 0.0 if there are no bands.
            Only valid when `same_sampling_rate` is True.

        """
        return self.bands[0].length_seconds if self.bands else 0.0

    @property
    def is_complex_signal(self) -> bool:
        """Check if the signal has complex (imaginary) time data.

        Returns
        -------
        bool
            True if the bands contain complex time data, False otherwise.
            Returns False if there are no bands.

        """
        if not self.bands:
            return False
        return self.bands[0].is_complex_signal

    @property
    def length_samples(self) -> list[int] | int:
        """Get the number of samples in each band.

        Returns
        -------
        int | list[int]
            If `same_sampling_rate` is True, returns a single integer
            representing the number of samples in each band. If False,
            returns a list of integers with the number of samples for
            each band respectively. Returns 0 if there are no bands.

        """
        if not self.bands:
            return 0

        return (
            self.bands[0].length_samples
            if self.same_sampling_rate
            else [b.length_samples for b in self.bands]
        )

    def __get_type_of_signal_bands(self) -> type[Signal]:
        """Return type of saved bands (either Signal or ImpulseResponse)."""
        return type(self.bands[0])

    def __len__(self) -> int:
        return len(self.bands)

    def __iter__(self) -> Iterator[Signal]:
        return iter(self.bands)

    def __str__(self) -> str:
        return self.metadata_str

    @property
    def metadata(self) -> dict:
        """Get a dictionary with metadata about the multibandsignal.

        Returns
        -------
        dict
            Metadata

        """
        info: dict[str, Any] = {}
        info["number_of_bands"] = self.number_of_bands
        if self.bands:
            info["same_sampling_rate"] = self.same_sampling_rate
            if self.same_sampling_rate:
                if hasattr(self, "sampling_rate_hz"):
                    info["sampling_rate_hz"] = self.sampling_rate_hz
                info["length_samples"] = self.length_samples
            info["number_of_channels"] = self.number_of_channels
        return info

    # ======== Add and remove =================================================
    def add_band(self, sig: Signal, index: int | None = None) -> Self:
        """Return a copy of the `MultiBandSignal` with a new band added.

        Parameters
        ----------
        sig : `Signal`
            Signal to be added.
        index : int, None, optional
            Index at which to insert the new Signal. Pass None to append it
            at the end. Default: None.

        Returns
        -------
        Self
            New multiband signal with the band added.

        """
        new = self.copy()
        bs = new.bands.copy()
        if index is None or not bs:
            bs.append(sig)
        else:
            bs.insert(index, sig)
        new.bands = bs
        return new

    def remove_band(self, index: int | None = None) -> Self:
        """Return a copy of the `MultiBandSignal` with a band removed.

        Parameters
        ----------
        index : int, None, optional
            Index in the bands list at which the band will be erased. Pass
            None to remove the last band. Default: None.

        Returns
        -------
        Self
            New multiband signal with the band removed.

        Notes
        -----
        - Use `pop_band()` to also get the removed band back.

        """
        return cast(Self, self.pop_band(index)[0])

    def pop_band(self, index: int | None = None) -> tuple[MultiBandSignal, Signal]:
        """Return a copy of the `MultiBandSignal` with a band removed,
        together with the removed band.

        Parameters
        ----------
        index : int, None, optional
            Index in the bands list at which the band will be erased. Pass
            None to remove the last band. Default: None.

        Returns
        -------
        new_multiband_signal : MultiBandSignal
            New multiband signal with the band removed.
        removed_band : Signal
            The band that was removed.

        """
        assert self.bands, "There are no bands to remove"
        if index is None:
            index = len(self.bands) - 1
        assert index in range(len(self.bands)), f"There is no band at index {index}."
        new = self.copy()
        bs = new.bands.copy()
        removed_band = bs.pop(index)
        new.bands = bs
        return new, removed_band

    def swap_bands(self, new_order: ArrayLike) -> Self:
        """Return a copy of the `MultiBandSignal` with the bands rearranged
        in the new given order.

        Parameters
        ----------
        new_order : array-like
            New rearrangement of bands.

        Returns
        -------
        MultiBandSignal
            New multiband signal with the bands rearranged.

        """
        new_order = array(new_order).squeeze()
        assert new_order.ndim == 1, (
            "Too many or too few dimensions are given in the new "
            + "arrangement vector"
        )
        assert self.number_of_bands == len(new_order), (
            "The number of bands does not match"
        )
        assert all(new_order < self.number_of_bands) and all(new_order >= 0), (
            "Indexes of new bands have to be in " + f"[0, {self.number_of_bands - 1}]"
        )
        assert len(unique(new_order)) == len(new_order), (
            "There are repeated indexes in the new order vector"
        )
        new = self.copy()
        new.bands = [self.bands[i] for i in new_order]
        return new

    def collapse(self) -> Signal:
        """Collapses MultiBandSignal by summing all of its bands and returning
        one Signal (possibly multichannel).

        Returns
        -------
        new_sig : `Signal`
            Collapsed Signal.

        """
        assert self.same_sampling_rate, (
            "Collapsing is only available for same sampling rate bands"
        )
        if self.bands[0].time_data_imaginary is None:
            # Copy, otherwise `+=` accumulates into the band's own array
            initial = self.bands[0].time_data.copy()
            for n in range(1, len(self.bands)):
                initial += self.bands[n].time_data
        else:
            initial = zeros(self.bands[0].time_data.shape, dtype=complex128)
            for n in range(len(self.bands)):
                initial += self.bands[n].time_data
                imaginary = self.bands[n].time_data_imaginary
                assert imaginary is not None
                initial += imaginary * 1j
        return self.bands[0].copy_with_new_time_data(initial)

    def show_info(self) -> Self:
        """Show information about the `MultiBandSignal`."""
        print(self.metadata_str)
        return self

    @property
    def metadata_str(self) -> str:
        """Get a formatted string representation of the metadata.

        Returns
        -------
        str
            Formatted metadata string containing information about the
            MultiBandSignal and all its bands.

        """
        header = "Multiband signal:"
        md = self.metadata | self.info
        for k in md:
            header += f""" | {str(k).replace("_", " ").capitalize()}: {md[k]}"""
        txt = header + "\n" + "–" * len(header)
        for ind, band in enumerate(self.bands):
            txt += "\n"
            txt += f"Signal {ind}:"
            band_metadata = band.metadata
            for kf in band_metadata:
                txt += (
                    f""" | {str(kf).replace("_", " ").capitalize()}: """
                    f"""{band_metadata[kf]}"""
                )
        return txt

    # ======== Getters ========================================================
    def get_all_bands(self, channel: int = 0) -> Signal:
        """Broadcasts and returns the `MultiBandSignal` as a `Signal` object
        with all bands as channels in the output. This is done only for a
        single channel of the original signal.

        Parameters
        ----------
        channel : int, optional
            Channel to choose from the band signals.

        Returns
        -------
        Signal
            Multichannel signal with all the bands as channels.

        Notes
        -----
        - This requires a common sampling rate. Use
          `get_all_bands_multirate()` otherwise.

        """
        assert self.same_sampling_rate, (
            "The bands do not share a sampling rate and cannot be joined into "
            + "a single signal, use get_all_bands_multirate()"
        )
        sampling_rate_hz = self.sampling_rate_hz
        assert isinstance(sampling_rate_hz, int)

        # Check if there is complex time data
        if self.bands[0].time_data_imaginary is None:
            new_time_data = zeros((self.bands[0].time_data.shape[0], len(self.bands)))
            for n in range(len(self.bands)):
                new_time_data[:, n] = self.bands[n].time_data[:, channel].copy()
        else:
            new_time_data = zeros(
                (self.bands[0].time_data.shape[0], len(self.bands)),
                dtype=complex128,
            )
            for n in range(len(self.bands)):
                imaginary = self.bands[n].time_data_imaginary
                assert imaginary is not None
                new_time_data[:, n] = (
                    self.bands[n].time_data[:, channel] + imaginary[:, channel] * 1j
                )
        return self.__get_type_of_signal_bands()(None, new_time_data, sampling_rate_hz)

    def get_all_bands_multirate(
        self, channel: int = 0
    ) -> tuple[list[NDArray[np.float64]], list[int]]:
        """Return the time data of one channel of every band together with the
        sampling rate of each band. Unlike `get_all_bands()`, this does not
        require a common sampling rate.

        Parameters
        ----------
        channel : int, optional
            Channel to choose from the band signals.

        Returns
        -------
        time_data : list of NDArray[np.float64]
            Time data of the selected channel for each band.
        sampling_rates_hz : list of int
            Sampling rate of each band.

        """
        new_time_data = []
        sampling_rates_hz = []
        complex_data = self.bands[0].time_data_imaginary is not None

        for band in self.bands:
            imaginary = band.time_data_imaginary
            new_time_data.append(
                band.time_data[:, channel]
                if imaginary is None
                else band.time_data[:, channel] + imaginary[:, channel] * 1j
            )
            sampling_rates_hz.append(band.sampling_rate_hz)

        if complex_data:
            warn("Output is complex since signal data had imaginary part", stacklevel=2)
        return new_time_data, sampling_rates_hz

    def get_all_time_data(self) -> tuple[NDArray[np.float64], int]:
        """Get all time data saved in the MultiBandSignal as a single array
        with shape (time samples, band, channel).

        Returns
        -------
        time_data : NDArray[np.float64]
            Time samples with shape (time samples, band, channel).
        sampling_rate_hz : int
            Sampling rate in Hz.

        Notes
        -----
        - This requires a common sampling rate and length. Use
          `get_all_time_data_multirate()` otherwise.

        """
        assert self.same_sampling_rate, (
            "The bands do not share a sampling rate and cannot be stacked "
            + "into a single array, use get_all_time_data_multirate()"
        )

        complex_data = self.bands[0].time_data_imaginary is not None
        td: NDArray[Any] = zeros(
            (
                self.length_samples,
                self.number_of_bands,
                self.number_of_channels,
            ),
            dtype=(complex128 if complex_data else "float"),
        )
        for ind, b in enumerate(self.bands):
            imaginary = b.time_data_imaginary
            td[:, ind, :] = (
                b.time_data if imaginary is None else b.time_data + imaginary * 1j
            )
        sampling_rate_hz = self.sampling_rate_hz
        assert isinstance(sampling_rate_hz, int)
        return td, sampling_rate_hz

    def get_all_time_data_multirate(
        self,
    ) -> list[tuple[NDArray[np.float64], int]]:
        """Get the time data and sampling rate of every band. Unlike
        `get_all_time_data()`, this does not require a common sampling rate or
        length.

        Returns
        -------
        list[tuple[NDArray[np.float64], int]]
            One entry per band with its time samples, shaped (time samples,
            channel), and its sampling rate in Hz.

        """
        return [
            (
                b.time_data
                if b.time_data_imaginary is None
                else b.time_data + b.time_data_imaginary * 1j,
                b.sampling_rate_hz,
            )
            for b in self.bands
        ]

    # ======== Multichannel Data Base Class Implementation ====================
    def _get_data(self) -> NDArray[np.float64 | np.complex128]:
        """Get the time data of every band with shape (time samples, band,
        channel)."""
        return self.get_all_time_data()[0]

    def _set_data(self, data: NDArray[np.float64 | np.complex128]) -> None:
        """Set the time data of every band from an array with shape (time
        samples, band, channel)."""
        new_bands = []
        for index, band in enumerate(self.bands):
            new_bands.append(band.copy_with_new_time_data(data[:, index, :]))
        self.bands = new_bands

    def _create_copy_with_new_data(
        self, data: NDArray[np.float64 | np.complex128]
    ) -> Self:
        """Create a copy with new time data for every band."""
        new = self.copy()
        new._set_data(data)
        return new

    def _update_state(self) -> None:
        """The bands own their state, so there is nothing to update here."""

    # ======== Signal operations per band =====================================

    def plot_magnitude(self, **kwargs: Any) -> tuple[Figure, Axes]:
        """Plot the magnitude response of every band as channels of a single
        signal. See `Signal.plot_magnitude()` for the accepted arguments.

        Returns
        -------
        fig : `matplotlib.figure.Figure`
            Figure.
        ax : `matplotlib.axes.Axes`
            Axes.

        """
        return self.get_all_bands().plot_magnitude(**kwargs)

    def plot_time(self, **kwargs: Any) -> tuple[Figure, list[Axes]]:
        """Plot the time signal of every band as channels of a single signal.
        See `Signal.plot_time()` for the accepted arguments.

        Returns
        -------
        fig : `matplotlib.figure.Figure`
            Figure.
        ax : list of `matplotlib.axes.Axes`
            Axes.

        """
        return self.get_all_bands().plot_time(**kwargs)

    # ======== Saving and copying =============================================
    def save_signal(self, path: str) -> Self:
        """Saves the `MultiBandSignal` object as a pickle.

        Parameters
        ----------
        path : str
            Path for the multiband signal to be saved with format `.pkl`.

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
            Copy of Signal.

        """
        return deepcopy(self)

    # ======== Transforms (returning a new MultiBandSignal) ===================
