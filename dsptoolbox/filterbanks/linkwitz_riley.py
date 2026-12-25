"""Linkwitz-Riley crossover filterbank implementation."""

from __future__ import annotations

from copy import deepcopy
from pickle import HIGHEST_PROTOCOL, dump
from typing import TYPE_CHECKING, Literal, Self, overload
from warnings import warn

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.signal import bilinear, butter, sosfilt, sosfiltfilt, tf2sos

from ..classes import ImpulseResponse, MultiBandSignal, Signal
from ..generators import dirac
from ..helpers.other import _check_path_format, find_nearest_points_index_in_vector
from ..helpers.spectrum_utilities import _get_normalized_spectrum
from ..plots import general_plot
from ..standard._standard_backend import _group_delay_direct
from ..standard.enums import (
    FilterBankMode,
    MagnitudeNormalization,
    SpectrumMethod,
    SpectrumScaling,
)

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


class LRFilterBank:
    """This is specially crafted class for a Linkwitz-Riley crossovers filter
    bank since its implementation might be hard to generalize or inherit from
    the FilterBank class.

    It is a cascaded structure that handles every band and its respective
    initial values for the filters to work in streaming applications. Since
    the crossovers need allpasses at every other crossover frequency, the
    structure used for the zi's is somewhat convoluted.

    For 4th order crossovers, two cascaded topology-preserving filters can
    be used.

    """

    # ======== Constructor and initiliazers ===================================
    def __init__(
        self,
        freqs: ArrayLike,
        order: ArrayLike | int = 4,
        sampling_rate_hz: int = 48000,
        info: dict | None = None,
    ) -> None:
        """Constructor for a linkwitz-riley crossovers filter bank. This is a
        near perfect magnitude reconstruction filter bank.

        Parameters
        ----------
        freqs : array-like
            Frequencies at which to set the crossovers.
        order : array-like or int, optional
            Order for the crossover filters. If one `int` is passed, it is
            used for all the crossovers. Default: 4.
        sampling_rate_hz : int, optional
            Sampling rate for the filter bank. Default: 48000.
        info : dict, optional
            Dictionary containing additional information about the filter
            bank.
            It is empty by default and updated after the filter bank is
            created.

        """
        if info is None:
            info = {}
        frequencies = np.atleast_1d(np.asarray(freqs).squeeze())
        orders = np.atleast_1d(np.asarray(order).squeeze())
        if len(orders) == 1:
            orders = np.ones(len(frequencies)) * orders
        assert np.max(frequencies) <= sampling_rate_hz // 2, (
            "Highest frequency is above nyquist frequency for the given "
            + "sampling rate"
        )
        assert len(frequencies) == len(orders), (
            "Number of frequencies and number of order of the crossovers "
            + "do not match"
        )
        for o in orders:
            if o % 2 != 0 and o != 1:
                warn(
                    "Order of the crossovers is recommended to be even. "
                    + "Odd orders have band crossing at -3 dB and are not "
                    + "really Linkwitz-Riley crossovers, although they have "
                    + "perfect magnitude reconstruction.",
                    stacklevel=2,
                )
        freqs_order = frequencies.argsort()
        self.freqs: NDArray = frequencies[freqs_order]
        self.order: NDArray = orders[freqs_order]
        self.number_of_cross = len(frequencies)
        self.number_of_bands = self.number_of_cross + 1
        self.sampling_rate_hz = sampling_rate_hz
        # Center Frequencies
        self._compute_center_frequencies()
        #
        self._create_filters_sos()
        self._generate_metadata()
        self.info: dict = self.info | info

    def _compute_center_frequencies(self) -> None:
        """Compute center frequencies from crossover frequencies."""
        val = 0
        center_frequencies = []
        for cr in self.freqs:
            center_frequencies.append((val + cr) / 2)
            val = cr
        center_frequencies.append((val + self.sampling_rate_hz // 2) / 2)
        self.center_frequencies = np.asarray(center_frequencies)

    def _generate_metadata(self) -> None:
        """Internal method to update metadata about the filter bank."""
        if not hasattr(self, "info"):
            self.info = {}
        self.info["crossover_frequencies"] = self.freqs
        self.info["crossover_orders"] = self.order
        self.info["number_of_crossovers"] = self.number_of_cross
        self.info["number_of_bands"] = self.number_of_bands
        self.info["sampling_rate_hz"] = self.sampling_rate_hz

    def _create_filters_sos(self) -> None:
        """Creates and saves filter's sos representations in a list with
        ascending order. For zero-phase filtering, Butterworth filters of half
        the (even) order are applied twice: their squared magnitudes are the
        bands of a Linkwitz-Riley crossover.

        """
        self.sos = []
        self._sos_zero_phase = []
        for i in range(self.number_of_cross):
            self._sos_zero_phase.append(
                [
                    butter(
                        self.order[i] / (2 if self.order[i] % 2 == 0 else 1),
                        self.freqs[i],
                        btype=btype,
                        fs=self.sampling_rate_hz,
                        output="sos",
                    )
                    for btype in ("lowpass", "highpass")
                ]
            )
            if self.order[i] == 2:
                lp, hp = _get_2nd_order_linkwitz_riley(
                    self.freqs[i], self.sampling_rate_hz
                )
                self.sos.append([lp, hp])
                continue

            if self.order[i] % 2 == 0:
                assert self.order[i] % 4 == 0, (
                    f"{int(self.order[i])} order is not supported for crossover"
                )
                order = self.order[i] // 2
            else:
                order = self.order[i]

            lp = butter(
                order,
                self.freqs[i],
                btype="lowpass",
                fs=self.sampling_rate_hz,
                output="sos",
            )
            hp = butter(
                order,
                self.freqs[i],
                btype="highpass",
                fs=self.sampling_rate_hz,
                output="sos",
            )
            if self.order[i] % 2 == 0:
                lp = np.vstack([lp, lp])
                hp = np.vstack([hp, hp])
            self.sos.append([lp, hp])

    def initialize_zi(self, number_of_channels: int = 1) -> None:
        """Initiates the zi of the filters for the given number of channels.
        The filters start at rest.

        Parameters
        ----------
        number_of_channels : int, optional
            Number of channels is needed for the number of filters' zi's.
            Default: 1.

        """
        # total signal separates low band from the rest (2 zi)
        # all_cross_zi = [[cross0_zi], [cross1_zi], [cross2_zi], ...]
        # cross0_zi = [[low_zi, high_zi], [allpass1_zi], [allpass2_zi], ...]
        # allpass1_zi = [low_zi, high_zi]
        self.channels_zi: list = []
        for _ in range(number_of_channels):
            cross_zi: list = []
            allpass_zi: list = []
            for i in range(self.number_of_cross):
                cross_zi.append([np.zeros((len(sos), 2)) for sos in self.sos[i]])
                al = []
                for i2 in range(self.number_of_cross):
                    al.append([np.zeros((len(sos), 2)) for sos in self.sos[i2]])
                allpass_zi.append(al)
            self.channels_zi.append([cross_zi, allpass_zi])

    # ======== Filtering ======================================================
    @overload
    def filter_signal(
        self,
        s: Signal,
        mode: Literal[FilterBankMode.Parallel] = FilterBankMode.Parallel,
        activate_zi: bool = False,
        zero_phase: bool = False,
    ) -> MultiBandSignal: ...

    @overload
    def filter_signal(
        self,
        s: Signal,
        mode: Literal[FilterBankMode.Summed],
        activate_zi: bool = False,
        zero_phase: bool = False,
    ) -> Signal: ...

    @overload
    def filter_signal(
        self,
        s: Signal,
        mode: FilterBankMode = FilterBankMode.Parallel,
        activate_zi: bool = False,
        zero_phase: bool = False,
    ) -> MultiBandSignal | Signal: ...

    def filter_signal(
        self,
        s: Signal,
        mode: FilterBankMode = FilterBankMode.Parallel,
        activate_zi: bool = False,
        zero_phase: bool = False,
    ) -> MultiBandSignal | Signal:
        """Filters a signal regarding the zi's of the filters and returns
        a MultiBandSignal. Only `'parallel'` mode is available for this type
        of filter bank.

        Parameters
        ----------
        s : `Signal`
            Signal to be filtered.
        mode : FilterBankMode, optional
            Way to apply filter bank to the signal. Default: Parallel.
        activate_zi : bool, optional
            When `True`, the zi's are activated for filtering.
            Default: `False`.
        zero_phase : bool, optional
            Activates zero phase filtering. Default: `False`.

        Returns
        -------
        outsig : `MultiBandSignal`
            A MultiBandSignal object containing all bands and all channels.

        """
        if mode == FilterBankMode.Sequential:
            warn(
                "sequential mode is not supported for this filter bank. "
                + "It is automatically changed to summed",
                stacklevel=2,
            )
            mode = FilterBankMode.Summed
        assert s.sampling_rate_hz == self.sampling_rate_hz, (
            "Sampling rates do not match"
        )
        assert not (activate_zi and zero_phase), (
            "Zero phase filtering and activating zi is not a valid setting"
        )
        new_time_data = np.zeros(
            (s.time_data.shape[0], s.number_of_channels, self.number_of_bands)
        )
        in_sig = s.time_data.copy()

        # Filter with zi
        if activate_zi:
            if not hasattr(self, "channels_zi"):
                self.initialize_zi(s.number_of_channels)
            elif len(self.channels_zi) != s.number_of_channels:
                self.initialize_zi(s.number_of_channels)
            for ch in range(s.number_of_channels):
                for cn in range(self.number_of_cross):
                    band, in_sig[:, ch] = self._two_way_split_zi(
                        in_sig[:, ch], channel_number=ch, cross_number=cn
                    )
                    for ap_n in range(cn + 1, self.number_of_cross):
                        band = self._allpass_zi(
                            band,
                            channel_number=ch,
                            cross_number=cn,
                            ap_number=ap_n,
                        )
                    new_time_data[:, ch, cn] = band
                # Last high frequency component
                new_time_data[:, ch, cn + 1] = in_sig[:, ch]

        # Zero phase
        elif zero_phase:
            for cn in range(self.number_of_cross):
                low, high = self._sos_zero_phase[cn]
                new_time_data[:, :, cn] = sosfiltfilt(low, in_sig, axis=0)
                in_sig = sosfiltfilt(high, in_sig, axis=0)
            # Last high frequency component
            new_time_data[:, :, cn + 1] = in_sig

        # Standard filtering
        else:
            for cn in range(self.number_of_cross):
                band, in_sig = self._filt(in_sig, cn)
                for ap_n in range(cn + 1, self.number_of_cross):
                    band = self._filt(band, ap_n, split=False)
                new_time_data[:, :, cn] = band
            # Last high frequency component
            new_time_data[:, :, cn + 1] = in_sig

        b = []
        for n in range(self.number_of_bands):
            # Extract if signal is ImpulseResponse or Signal and create
            # accordingly
            b.append(s.copy_with_new_time_data(new_time_data[:, :, n]))
        d = dict(
            readme="MultiBandSignal made using Linkwitz-Riley filter bank",
            filterbank_freqs=self.freqs,
            filterbank_order=self.order,
        )
        out_sig = MultiBandSignal(bands=b, same_sampling_rate=True, info=d)
        if mode == FilterBankMode.Summed:
            return out_sig.collapse()

        return out_sig

    # ======== Update zi's and backend filtering ============================
    def _allpass_zi(
        self,
        s: NDArray[np.float64],
        channel_number: int,
        cross_number: int,
        ap_number: int,
    ) -> NDArray[np.float64]:
        """Handles the allpass filtering while updating the filter states."""
        # Unpack zi's
        ap_zi = self.channels_zi[channel_number][1][cross_number][ap_number]
        zi_l = ap_zi[0]
        zi_h = ap_zi[1]
        # Low band
        s_l, zi_l = sosfilt(self.sos[ap_number][0], x=s, zi=zi_l)
        # High band
        s_h, zi_h = sosfilt(self.sos[ap_number][1], x=s, zi=zi_h)
        # Pack zi's
        ap_zi[0] = zi_l
        ap_zi[1] = zi_h
        self.channels_zi[channel_number][1][cross_number][ap_number] = ap_zi
        return s_l + s_h

    def _two_way_split_zi(
        self, s: NDArray[np.float64], channel_number: int, cross_number: int
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Filters the signal while updating the filter states."""
        # Unpack zi's
        cross_zi = self.channels_zi[channel_number][0][cross_number]
        zi_l = cross_zi[0]
        zi_h = cross_zi[1]
        # Low band
        s_l, zi_l = sosfilt(self.sos[cross_number][0], x=s, zi=zi_l)
        # High band
        s_h, zi_h = sosfilt(self.sos[cross_number][1], x=s, zi=zi_h)
        # Pack zi's
        cross_zi[0] = zi_l
        cross_zi[1] = zi_h
        self.channels_zi[channel_number][0][cross_number] = cross_zi
        return s_l, s_h

    def _filt(
        self, s: NDArray[np.float64], f_number: int, split: bool = True
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]] | NDArray[np.float64]:
        """Filters signal with the sos corresponding to f_number.
        `split=True` returns two bands; when `False`, the summed bands are
        returned (allpass).

        """
        # Low band
        s_l = sosfilt(self.sos[f_number][0], x=s, axis=0)
        # High band
        s_h = sosfilt(self.sos[f_number][1], x=s, axis=0)
        if split:
            return s_l, s_h
        else:
            return s_l + s_h

    # ======== IR =============================================================
    def get_ir(
        self,
        length_samples: int,
        mode: FilterBankMode = FilterBankMode.Parallel,
        zero_phase: bool = False,
    ) -> ImpulseResponse | MultiBandSignal:
        """Returns impulse response from the filter bank. For this filter
        bank only `mode='parallel'` is valid and there is no zero phase
        filtering.

        Parameters
        ----------
        length_samples : int
            Impulse length in samples. This defines the resolution of the
            plot.
        mode : FilterBankMode, optional
            Way to apply filter bank to the signal. Supported modes are:
            `'parallel'`, `'summed'`. Default: Parallel.
        zero_phase : bool, optional
            When `True`, zero-phase filtering is done. Default: `False`.

        Returns
        -------
        ir : `ImpulseResponse`, `MultiBandSignal`
            Impulse response of the filter bank.

        """
        assert mode is FilterBankMode.Parallel, "Only parallel mode is supported"
        sampling_rate_hz = self.sampling_rate_hz
        assert isinstance(sampling_rate_hz, int)
        d = dirac(
            length_samples=length_samples,
            number_of_channels=1,
            sampling_rate_hz=sampling_rate_hz,
        )
        return self.filter_signal(
            d, mode=mode, zero_phase=zero_phase, activate_zi=False
        )

    # ======== Prints and plots ===============================================
    def plot_magnitude(
        self,
        length_samples: int,
        mode: FilterBankMode = FilterBankMode.Parallel,
        range_hz: tuple[float, float] | None = (20.0, 20e3),
        zero_phase: bool = False,
        ax: Axes | None = None,
    ) -> tuple[Figure, Axes]:
        """Plots the magnitude response of each filter.

        Parameters
        ----------
        length_samples : int
            Impulse length in samples. This defines the resolution of the plot.
        mode : FilterBankMode, optional
            Way to apply filter bank to the signal. Default: Parallel.
        range_hz : array_like, None, optional
            Range of Hz to plot. Default: [20, 20e3].
        zero_phase : bool, optional
            Activates zero phase filtering. Default: `False`.

        ax : `matplotlib.axes.Axes`, None, optional
            Axes to draw on, so that several plots can share one axis. A new
            figure is created when None. Default: None.

        Returns
        -------
        fig, ax
            Figure and axes of the plot

        """
        if mode != FilterBankMode.Parallel:
            warn(
                "Plotting for LRFilterBank is only supported with parallel "
                + "mode. Setting to parallel",
                stacklevel=2,
            )
        delay_samples = int(0.5 * length_samples) if zero_phase else 0
        d = dirac(
            length_samples=length_samples,
            number_of_channels=1,
            delay_samples=delay_samples,
            sampling_rate_hz=self.sampling_rate_hz,
        )
        bs = self.filter_signal(
            d,
            mode=FilterBankMode.Parallel,
            zero_phase=zero_phase,
        )
        specs = []
        f = bs.bands[0].get_spectrum()[0]
        summed = []
        for b in bs.bands:
            b.spectrum_method = SpectrumMethod.FFT
            b.spectrum_scaling = SpectrumScaling.FFTBackward
            summed.append(b.time_data[:, 0])
            f, sp_band = b.get_spectrum()
            f, sp = _get_normalized_spectrum(
                f,
                sp_band,
                is_amplitude_scaling=b.spectrum_scaling.is_amplitude_scaling(),
                f_range_hz=range_hz,
                normalize=MagnitudeNormalization.NoNormalization,
                smoothing=0,
                phase=False,
                calibrated_data=False,
            )
            specs.append(np.squeeze(sp))
        spectra = np.array(specs).T
        fig, ax = general_plot(
            f,
            spectra,
            range_hz,
            ylabel="Magnitude / dB",
            labels=[f"Filter {h}" for h in range(bs.number_of_bands)],
            range_y=(-30.0, 10.0),
            ax=ax,
        )
        # Summed signal
        summed_time_data = np.sum(np.array(summed).T, axis=1)
        sp_summed = np.fft.rfft(summed_time_data)
        f_s, sp_summed = _get_normalized_spectrum(
            f,
            sp_summed,
            is_amplitude_scaling=True,
            f_range_hz=range_hz,
            normalize=MagnitudeNormalization.NoNormalization,
            smoothing=0,
            phase=False,
            calibrated_data=False,
        )
        ax.plot(
            f_s,
            sp_summed,
            alpha=0.7,
            linestyle="dashed",
            label="Summed signal",
        )
        ax.legend()
        return fig, ax

    def plot_phase(
        self,
        length_samples: int,
        mode: FilterBankMode = FilterBankMode.Parallel,
        range_hz: tuple[float, float] | None = (20.0, 20e3),
        unwrap: bool = False,
        ax: Axes | None = None,
    ) -> tuple[Figure, Axes]:
        """Plots the phase response of each filter.

        Parameters
        ----------
        length_samples : int
            Impulse length in samples. This defines the resolution of the
            plot.
        mode : FilterBankMode, optional
            Way to apply filter bank to the signal. Default: Parallel.
        range_hz : array-like, None, optional
            Range of Hz to plot. Default: [20, 20e3].
        unwrap : bool, optional
            When `True`, unwrapped phase is plotted. Default: `False`.

        ax : `matplotlib.axes.Axes`, None, optional
            Axes to draw on, so that several plots can share one axis. A new
            figure is created when None. Default: None.

        Returns
        -------
        fig, ax
            Figure and axes of the plot

        """
        assert mode in (
            FilterBankMode.Parallel,
            FilterBankMode.Summed,
        ), f"{mode} is not supported. Use either parallel or summed"
        sampling_rate_hz = self.sampling_rate_hz
        assert isinstance(sampling_rate_hz, int)
        d = dirac(
            length_samples=length_samples,
            number_of_channels=1,
            sampling_rate_hz=sampling_rate_hz,
        )

        if mode == FilterBankMode.Parallel:
            mb = self.filter_signal(d, mode=mode)
            phases = []
            f = mb.bands[0].get_spectrum()[0]
            for b in mb.bands:
                phases.append(np.angle(b.get_spectrum()[1]))
            phase = np.squeeze(np.array(phases).T)
            labels = [f"Filter {h}" for h in range(mb.number_of_bands)]
        elif mode == FilterBankMode.Summed:
            summed = self.filter_signal(d, mode=mode)
            f, spectrum = summed.get_spectrum()
            phase = np.angle(spectrum)
            labels = ["Summed"]

        if unwrap:
            phase = np.unwrap(phase, axis=0)
        fig, ax = general_plot(
            f,
            phase,
            range_hz,
            ylabel="Phase / rad",
            labels=labels,
            ax=ax,
        )
        return fig, ax

    def plot_group_delay(
        self,
        length_samples: int,
        mode: FilterBankMode = FilterBankMode.Parallel,
        range_hz: tuple[float, float] | None = (20.0, 20e3),
        ax: Axes | None = None,
    ) -> tuple[Figure, Axes]:
        """Plots the phase response of each filter.

        Parameters
        ----------
        length_samples : int
            Impulse length in samples. This defines the resolution of the
            plot.
        mode : FilterBankMode, optional
            Way to apply filter bank to the signal. Default: Parallel.
        range_hz : array-like, None, optional
            Range of Hz to plot. Use None to avoid any range.
            Default: [20, 20e3].

        ax : `matplotlib.axes.Axes`, None, optional
            Axes to draw on, so that several plots can share one axis. A new
            figure is created when None. Default: None.

        Returns
        -------
        fig, ax

        """
        assert mode in (
            FilterBankMode.Parallel,
            FilterBankMode.Summed,
        ), f"{mode} is not supported. Use either parallel or summed"
        sampling_rate_hz = self.sampling_rate_hz
        assert isinstance(sampling_rate_hz, int)
        d = dirac(
            length_samples=length_samples,
            number_of_channels=1,
            sampling_rate_hz=sampling_rate_hz,
        )
        if mode == FilterBankMode.Parallel:
            mb = self.filter_signal(d, mode=mode)
            group_delays = []
            f = mb.bands[0].get_spectrum()[0]
            for b in mb.bands:
                group_delays.append(
                    _group_delay_direct(
                        np.squeeze(b.get_spectrum()[1]), delta_f=f[1] - f[0]
                    )
                )
            gd = np.squeeze(np.array(group_delays).T) * 1e3
            labels = [f"Filter {h}" for h in range(mb.number_of_bands)]
        elif mode == FilterBankMode.Summed:
            summed = self.filter_signal(d, mode=mode)
            f, sp = summed.get_spectrum()
            gd = _group_delay_direct(sp.squeeze(), delta_f=f[1] - f[0]) * 1e3
            labels = ["Summed"]

        if range_hz is not None:
            inds = find_nearest_points_index_in_vector(range_hz, f)
            f = f[inds[0] : inds[1]]
            gd = gd[inds[0] : inds[1], ...]

        return general_plot(
            f,
            gd,
            range_hz,
            ylabel="Group delay / ms",
            labels=labels,
            ax=ax,
        )

    def show_info(self) -> None:
        """Prints out information about the filter bank."""
        print()
        for k in self.info.keys():
            print(str(k).replace("_", " ").capitalize(), end="")
            print(f": {self.info[k]}")

    def save_filterbank(self, path: str) -> None:
        """Saves the FilterBank object as a pickle.

        Parameters
        ----------
        path : str
            Path for the filter bank to be saved. It must end in `'.pkl'`.

        """
        _check_path_format(path, "pkl")
        with open(path, "wb") as data_file:
            dump(self, data_file, HIGHEST_PROTOCOL)

    def copy(self) -> Self:
        """Returns a copy of the object.

        Returns
        -------
        new_sig : `LRFilterBank`
            Copy of filter bank.

        """
        return deepcopy(self)


def _get_2nd_order_linkwitz_riley(
    f0: float, sampling_rate_hz: int
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Return filters (SOS representation) for a 2nd-order linkwitz-riley
    crossover. These are based on sallen-key filters (with Q=0.5). In order to
    obtain an allpass sum response, one band must be phase-inverted. Here,
    the high band is phase-inverted.

    Parameters
    ----------
    f0 : float
        Crossover frequency.
    sampling_rate_hz : int
        Sampling rate in Hz.

    Returns
    -------
    low_sos : NDArray[np.float64]
        SOS for low band.
    high_sos : NDArray[np.float64]
        SOS for high band.

    """
    # Q = 0.5 so damping coefficient is 1.
    omega_0 = 2 * np.pi * f0
    omega_02 = omega_0**2
    warped = np.pi * f0 / np.tan(np.pi * f0 / sampling_rate_hz)

    # Lowpass
    a_s = [1, 2 * omega_0, omega_02]
    b_s = [omega_02]
    b, a = bilinear(b_s, a_s, warped)
    low_sos = tf2sos(b, a)

    # Highpass
    b_s = [-1, 0, 0]  # Phase-inversion here
    b, a = bilinear(b_s, a_s, warped)
    high_sos = tf2sos(b, a)
    return low_sos, high_sos
