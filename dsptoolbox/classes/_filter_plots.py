"""
Plots of a filter
"""

from __future__ import annotations

from typing import TYPE_CHECKING
from warnings import warn

import numpy as np
import scipy.signal as sig
from numpy.typing import NDArray

from ..helpers.gain_and_level import to_db
from ..helpers.other import find_nearest_points_index_in_vector
from ..plots import general_plot
from ..standard.enums import MagnitudeNormalization
from .filter_helpers import _group_delay_filter, _sos_to_ba
from .impulse_response import ImpulseResponse
from .plots import _zp_plot

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


class FilterPlots:
    """Plots of `Filter`."""

    if TYPE_CHECKING:  # what the class provides
        ba: list[NDArray[np.float64 | np.complex128]]

        def get_ir(
            self, length_samples: int, zero_phase: bool = False
        ) -> ImpulseResponse: ...
        @property
        def has_sos(self) -> bool: ...
        @property
        def has_zpk(self) -> bool: ...
        @property
        def is_fir(self) -> bool: ...
        def __len__(self) -> int: ...
        @property
        def metadata_str(self) -> str: ...
        @property
        def order(self) -> int: ...

        sampling_rate_hz: int
        sos: NDArray[np.float64 | np.complex128]
        zpk: list

        def _adapt_length_to_order(self, length_samples: int) -> int: ...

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
        length_samples = self._adapt_length_to_order(length_samples)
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
        length_samples = self._adapt_length_to_order(length_samples)
        if hasattr(self, "sos"):
            ba = _sos_to_ba(self.sos)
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
        length_samples = self._adapt_length_to_order(length_samples)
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
