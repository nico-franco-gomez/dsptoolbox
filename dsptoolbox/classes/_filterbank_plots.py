"""
Plots of a filter bank
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, overload
from warnings import warn

import numpy as np

from ..helpers.spectrum_utilities import _get_normalized_spectrum
from ..plots import general_plot
from ..standard._standard_backend import _group_delay_direct
from ..standard.enums import (
    FilterBankMode,
    MagnitudeNormalization,
    SpectrumMethod,
    SpectrumScaling,
)
from .multibandsignal import MultiBandSignal
from .signal import Signal

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


class FilterBankPlots:
    """Plots of `FilterBank`."""

    if TYPE_CHECKING:  # what the class provides
        same_sampling_rate: bool

        @overload
        def get_ir(
            self,
            length_samples: int,
            mode: Literal[FilterBankMode.Parallel],
            zero_phase: bool = False,
        ) -> MultiBandSignal: ...
        @overload
        def get_ir(
            self,
            length_samples: int,
            mode: Literal[FilterBankMode.Sequential, FilterBankMode.Summed],
            zero_phase: bool = False,
        ) -> Signal: ...
        def get_ir(
            self, length_samples: int, mode: FilterBankMode, zero_phase: bool = False
        ) -> Signal | MultiBandSignal: ...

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
