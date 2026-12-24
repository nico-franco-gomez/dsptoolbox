"""
State variable filter topology-Preserving (trapezoidal integrators)
2-Pole multimode filter
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Self

import numpy as np
from numpy.typing import NDArray

from ..classes.multibandsignal import MultiBandSignal
from ..classes.signal import Signal
from ..generators import dirac
from ..standard.enums import MagnitudeNormalization, SpectrumMethod
from .realtime_filter import RealtimeFilter, _in_place

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

_state_variable_filtering_block_rust: Callable | None
try:
    from .._rust import (
        state_variable_filtering_block as _state_variable_filtering_block_rust,
    )
except ImportError:
    _state_variable_filtering_block_rust = None


class StateVariableFilter(RealtimeFilter[tuple[float, float, float, float]]):
    """This is a state variable filter discretized using the
    topology-preserving transform (trapezoidal integrator)."""

    def __init__(
        self, frequency_hz: float, resonance: float, sampling_rate_hz: int
    ) -> None:
        """Construct a state variable, 2-pole multimode filter. The
        implementation is based on [1], but the resonance parameter is here
        equal to 2R.

        Parameters
        ----------
        frequency_hz : float
            Cutoff frequency for the filter.
        resonance : float
            Resonance parameter. The filter becomes unstable for R = 0.
        sampling_rate_hz : int
            Sampling rate in Hz.

        Notes
        -----
        - Resonance can be linked to Quality factor as Q = 1/2R, i.e.,
          Q = 1/resonance.
        - This filter type has several modes as outputs: lowpass, highpass, bandpass
          and allpass. From these, it is possible to combine and obtain peaking,
          low- and highshelf filters, as well as notches. See [1] for details.

        References
        ----------
        - [1]: Zavalishin, V.: The Art of VA Filter Design. Page 81.

        """
        self.sampling_rate_hz = sampling_rate_hz
        self.set_parameters(frequency_hz, resonance, 1)

    def set_parameters(
        self, frequency_hz: float, resonance: float, n_channels: int
    ) -> Self:
        """Set filter parameters.

        Parameters
        ----------
        frequency_hz : float
            Cutoff frequency.
        resonance : float
            Resonance parameter.
        n_channels : int
            Number of channels to be filtered (Necessary for the filter's
            states).

        """
        assert frequency_hz > 0 and frequency_hz < self.sampling_rate_hz // 2
        self.g = np.tan(np.pi * frequency_hz / self.sampling_rate_hz)
        self.resonance = resonance
        self.intermediate_value = 1 / (1 + self.resonance * self.g + self.g**2)
        self.set_n_channels(n_channels)
        return self

    def set_n_channels(self, n_channels: int) -> None:
        assert n_channels > 0
        self.n_channels = n_channels
        self.state = np.zeros((2, self.n_channels))

    def reset_state(self) -> None:
        """Reset filter states."""
        self.state.fill(0)

    def process_sample(
        self, sample: float, channel: int = 0
    ) -> tuple[float, float, float, float]:
        """Process a single sample using a specific channel. Outputs are
        lowpass, highpass, bandpass, allpass.

        Parameters
        ----------
        sample : float
            Sample to filter.
        channel : int
            Channel to filter with. Default: 0.

        Returns
        -------
        lowpass : float
        highpass : float
        bandpass : float
        allpass : float

        Notes
        -----
        - Combining the outputs of these filters, as well as the unfiltered signal,
          can be done in order to obtain other filter types. Here is an overview:

            - Peaking filter: lowpass - highpass
            - Lowshelf: unfiltered + K * lowpass. K is a linear gain which can be used
              to tune the shelving gain.
            - Highshelf: unfiltered + K * highpass.

        """
        yh = (
            sample
            - (self.resonance + self.g) * self.state[0, channel]
            - self.state[1, channel]
        ) * self.intermediate_value

        yb = self.g * yh + self.state[0, channel]
        self.state[0, channel] = self.g * yh + yb

        yl = self.g * yb + self.state[1, channel]
        self.state[1, channel] = self.g * yb + yl

        return yl, yh, yb, yl - self.resonance * yb + yh

    def process_block(self, block: NDArray[np.float64], channel: int) -> None:
        """Process a block of samples of a channel in place. Nothing is
        allocated.

        Parameters
        ----------
        block : NDArray[np.float64]
            Block with shape (time samples, 4), whose first column has the new
            samples. Unlike the other realtime filters, this one is a multimode
            filter: the columns are replaced by the four outputs of
            `process_sample`, lowpass, highpass, bandpass and allpass.
        channel : int
            Channel to which the block belongs.

        Notes
        -----
        - Combining the outputs of these filters, as well as the unfiltered signal,
            can be done in order to obtain other filter types. Here is an overview:

            - Peaking filter: lowpass - highpass
            - Lowshelf: unfiltered + K * lowpass. K is a linear gain which can be used
                to tune the shelving gain.
            - Highshelf: unfiltered + K * highpass.

        """
        if _in_place(_state_variable_filtering_block_rust, block):
            assert _state_variable_filtering_block_rust is not None
            _state_variable_filtering_block_rust(
                self.g,
                self.resonance,
                self.intermediate_value,
                block,
                self.state,
                channel,
            )
            return
        for index in range(len(block)):
            block[index, :] = self.process_sample(block[index, 0], channel)

    def __process_vector(self, input: NDArray[np.float64]) -> NDArray[np.float64]:
        """Process a whole multichannel array. The outputs are a 3d-array with
        shape (time sample, band, channel). There are 4 bands: lowpass,
        highpass, bandpass and allpass. They are returned in this order.

        """
        input = np.atleast_2d(input)
        assert input.ndim < 3, "Too many dimensions for input array"
        outputs = np.zeros((max(input.shape), 4, min(input.shape)))
        if self.n_channels != input.shape[1]:
            self.set_n_channels(input.shape[1])

        for ch in range(input.shape[1]):
            for i in np.arange(len(input)):
                outputs[i, :, ch] = self.process_sample(input[i, ch], channel=ch)
        return outputs

    def filter_signal(self, signal: Signal) -> MultiBandSignal:
        """Filter a signal.

        Parameters
        ----------
        signal : `Signal`
            Input signal to be filtered.

        Returns
        -------
        `MultiBandSignal`
            Multiband signal containing the four outputs of the filter:
            lowpass, highpass, bandpass and allpass (saved in this order in
            the multiband signal).

        Notes
        -----
        - Current filter states are used and they are NOT set to zero
          afterwards.

        """
        assert self.sampling_rate_hz == signal.sampling_rate_hz, (
            "Sampling rates do not match"
        )
        td = self.__process_vector(signal.time_data)
        return MultiBandSignal(
            [
                type(signal)(None, td[:, i, :], sampling_rate_hz=self.sampling_rate_hz)
                for i in range(4)
            ]
        )

    def get_ir(self, length_samples: int) -> MultiBandSignal:
        """Get an IR from the VS-Filter.

        Parameters
        ----------
        length_samples : int
            Length of the IR in samples.

        Returns
        -------
        `MultiBandSignal`
            Impulse responses of the filter in following order: lowpass,
            highpass, bandpass and allpass.

        """
        d = dirac(length_samples, sampling_rate_hz=self.sampling_rate_hz)
        self.reset_state()
        return self.filter_signal(d)

    def plot_magnitude(
        self,
        length_samples: int,
        range_hz: tuple[float, float] | None = (20.0, 20e3),
        range_db: tuple[float, float] | None = None,
        ax: Axes | None = None,
    ) -> tuple[Figure, Axes]:
        """Plot the magnitude response of each band output of the filter.

        Parameters
        ----------
        length_samples : int
            Length of the IR.
        range_hz : list, None, optional
            Range of Hz to plot. Default: [20, 20e3].
        range_db : list, None, optional
            Range of dB to plot. Pass `None` to plot automatically. Default: `None`.

        ax : `matplotlib.axes.Axes`, None, optional
            Axes to draw on, so that several plots can share one axis. A new
            figure is created when None. Default: None.

        Returns
        -------
        Figure, Axes
            Matplotlib's figure and axes.

        """
        d = self.get_ir(length_samples).get_all_bands()
        d.spectrum_method = SpectrumMethod.FFT
        fig, ax = d.plot_magnitude(
            range_hz=range_hz,
            normalize=MagnitudeNormalization.NoNormalization,
            range_db=range_db,
            smoothing=0,
            ax=ax,
        )
        ax.legend(["Lowpass", "Highpass", "Bandpass", "Allpass"])
        return fig, ax

    def plot_group_delay(
        self,
        length_samples: int,
        range_hz: tuple[float, float] | None = (20.0, 20e3),
        ax: Axes | None = None,
    ) -> tuple[Figure, Axes]:
        """Plot the group delay of each band output of the filter.

        Parameters
        ----------
        length_samples : int
            Length of the IR.
        range_hz : list, None, optional
            Range of Hz to plot. Default: [20, 20e3].

        ax : `matplotlib.axes.Axes`, None, optional
            Axes to draw on, so that several plots can share one axis. A new
            figure is created when None. Default: None.

        Returns
        -------
        Figure, Axes
            Matplotlib's figure and axes.

        """
        d = self.get_ir(length_samples).get_all_bands()
        d.spectrum_method = SpectrumMethod.FFT
        fig, ax = d.plot_group_delay(range_hz=range_hz, ax=ax)
        ax.legend(["Lowpass", "Highpass", "Bandpass", "Allpass"])
        return fig, ax

    def plot_phase(
        self,
        length_samples: int,
        range_hz: tuple[float, float] | None = (20.0, 20e3),
        unwrap: bool = False,
        ax: Axes | None = None,
    ) -> tuple[Figure, Axes]:
        """Plot the phase of each band output of the filter.

        Parameters
        ----------
        length_samples : int
            Length of the IR.
        range_hz : list, None, optional
            Range of Hz to plot. Default: [20, 20e3].
        unwrap : bool, optional
            When `True`, the phase response is unwrapped. Default: `False`.
        ax : `matplotlib.axes.Axes`, None, optional
            Axes to draw on, so that several plots can share one axis. A new
            figure is created when None. Default: None.

        Returns
        -------
        Figure, Axes
            Matplotlib's figure and axes.

        """
        d = self.get_ir(length_samples).get_all_bands()
        d.spectrum_method = SpectrumMethod.FFT
        fig, ax = d.plot_phase(range_hz=range_hz, unwrap=unwrap, ax=ax)
        ax.legend(["Lowpass", "Highpass", "Bandpass", "Allpass"])
        return fig, ax
