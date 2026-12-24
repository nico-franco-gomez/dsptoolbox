"""
Delay effects
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np

from ..classes import Signal
from ..helpers.gain_and_level import to_db
from ..plots import general_plot
from .base import AudioEffect
from .enums import SaturationType

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


class DigitalDelay(AudioEffect):
    """This applies a basic digital delay to a signal."""

    def __init__(self, delay_time_ms: float = 300, feedback: float = 0.1) -> None:
        """Constructor for a digital delay effect.

        Parameters
        ----------
        delay_time_ms : float, optional
            Delay time in milliseconds.
        feedback : float, optional
            This controls the amount of repetitions to be generated.
            The bigger the feedback, the more extreme the effect. It is
            constrained to the range [0, 1[. Default: 0.1.

        Notes
        -----
        - Peak levels of each channel are always kept after applying the
          effect.
        - The resulting signal is always longer than the input.

        """
        super().__init__("Digital Delay")
        self.__set_parameters(delay_time_ms, feedback)
        self.set_advanced_parameters()

    def __set_parameters(
        self, delay_time_ms: float | None, feedback: float | None
    ) -> None:
        """Internal method to change parameters. `None` leaves each parameter
        unchanged."""
        if delay_time_ms is not None:
            assert delay_time_ms > 0, "Delay time must be larger than 0"
            self.delay_ms = delay_time_ms

        if feedback is not None:
            assert feedback > 0, "Feedback must be larger than zero"
            self.feedback = feedback

    def set_parameters(
        self, delay_time_ms: float | None = None, feedback: float | None = None
    ) -> None:
        """Set the parameters for the tremolo effect. Passing `None` in this
        function leaves them unchanged.

        Parameters
        ----------
        delay_time_ms : float, optional
            Delay time in milliseconds.
        feedback : float, optional
            This controls the amount of repetitions to be generated.
            The bigger the feedback, the more extreme the effect. It is
            constrained to the range [0, 1[. Default: 0.1.

        """
        self.__set_parameters(delay_time_ms, feedback)
        assert self.delay_ms is not None
        assert self.feedback is not None

    def set_advanced_parameters(
        self, saturation: SaturationType | Callable | None = None
    ) -> None:
        """This function sets the advanced parameters for the delay effect.

        Parameters
        ----------
        saturation : SaturationType, Callable, optional
            If `None`, a linear digital delay line is applied
            (`SaturationType.Digital`). If `SaturationType.Arctan`, some
            arctan saturation is added to the delayed signal. Pass a
            callable if a custom saturation should be applied. It must
            take in 1 float and return 1 float in order to be valid.
            Default: `None`.

        """
        if saturation is None:
            saturation = SaturationType.Digital

        if saturation == SaturationType.Digital:

            def func(x: float) -> float:
                return x

        elif saturation == SaturationType.Arctan:

            def func(x: float) -> float:
                return 0.5 * np.arctan(2 * x)

        else:
            assert callable(saturation), (
                "saturation must be a SaturationType or a callable"
            )
            assert isinstance(saturation(1.0), float), (
                "Saturation function might not be valid"
            )

            def func(x: float) -> float:
                return saturation(x)

        self.saturation_func = func

    def plot_delay(self) -> tuple[Figure, Axes]:
        """Plots the delay decay with the selected parameters.

        Returns
        -------
        fig : `matplotlib.figure.Figure`
            Figure.
        ax : `matplotlib.axes.Axes`
            Axes.

        """
        fs = 2_000
        delay_samples: int = int(np.round(self.delay_ms * 1e-3 * fs))

        imp = np.zeros(delay_samples * 10)
        imp[0] = 1

        for i in np.arange(delay_samples, len(imp)):
            imp[i] = imp[i] + self.feedback * self.saturation_func(
                imp[i - delay_samples]
            )

        imp = to_db(imp, True)

        x = np.arange(len(imp)) / fs * 1e3
        fig, ax = general_plot(
            x,
            imp[..., None],
            log_x=False,
            xlabel="Time / ms",
            ylabel="Amplitude [dB]",
        )
        ax.set_ylim((-100.0, 1.0))
        ax.set_title("Delay – Repetitions decay")
        fig.tight_layout()
        return fig, ax

    def _apply_this_effect(self, signal: Signal) -> Signal:
        """Apply delay effect."""
        delay_samples: int = int(
            np.round(self.delay_ms * 1e-3 * signal.sampling_rate_hz)
        )

        td = signal.time_data
        peak_values = self._get_peak_values(td)

        # Pad signal in the end so that some repetitions are added
        padding = int(delay_samples * (1 + self.feedback * 15))
        td = np.append(td, np.zeros((padding, td.shape[1])), axis=0)

        for i in np.arange(delay_samples, len(td)):
            td[i, :] = td[i, :] + self.feedback * self.saturation_func(
                td[i - delay_samples, :]
            )

        td = self._restore_peak_values(td, peak_values)

        return signal.copy_with_new_time_data(td)
