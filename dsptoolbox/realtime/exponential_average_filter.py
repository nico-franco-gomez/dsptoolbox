from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

from ..helpers.smoothing import _get_smoothing_factor_ema
from .realtime_filter import RealtimeFilter

_exponential_average_block_rust: Callable | None
try:
    from .._rust import exponential_average_block as _exponential_average_block_rust
except ImportError:
    _exponential_average_block_rust = None


class ExponentialAverageFilter(RealtimeFilter[float]):
    def __init__(
        self,
        increase_time_s: float,
        decrease_time_s: float,
        sampling_rate_hz: int,
        accuracy_step_response: float = 0.95,
    ) -> None:
        """The exponential average filter is a one-pole IIR filter which
        smoothes the input (lowpass filter). It can have a different
        coefficients for increasing and decreasing values.

        Parameters
        ----------
        increase_time_s : float
            Time it would take the filter to obtain the given `accuracy` in
            the step response. This is applied for increasing values.
        decrease_time_s : float
            Time it would take the filter to obtain the given `accuracy` in
            the step response. This is applied for decreasing values.
        sampling_rate_hz : int
            Sampling rate of the filter.
        accuracy_step_response : float, optional
            This represents the value that the step response should reach after
            the increase or decrease time. It has to in ]0; 1[. Default: 0.95.
            Pass `1 - 1/e` for times that are the time constants of the
            exponential, e.g., 0.125 s for the time weighting "Fast" of a sound
            level meter.

        """
        self.sampling_rate_hz = sampling_rate_hz
        self.increase_coefficient = _get_smoothing_factor_ema(
            increase_time_s, self.sampling_rate_hz, accuracy_step_response
        )
        self.decrease_coefficient = _get_smoothing_factor_ema(
            decrease_time_s, self.sampling_rate_hz, accuracy_step_response
        )
        self.set_n_channels(1)

    def set_n_channels(self, n_channels: int) -> None:
        self.state = np.zeros((1, n_channels))

    def reset_state(self) -> None:
        self.state.fill(0.0)

    def process_sample(self, x: float, channel: int) -> float:
        if x > self.state[0, channel]:  # Ascending
            y = (
                x * self.increase_coefficient
                + (1 - self.increase_coefficient) * self.state[0, channel]
            )
        else:  # Descending
            y = (
                x * self.decrease_coefficient
                + (1 - self.decrease_coefficient) * self.state[0, channel]
            )
        self.state[0, channel] = y
        return y

    def process_block(
        self, block: NDArray[np.float64], channel: int
    ) -> NDArray[np.float64]:
        if (
            _exponential_average_block_rust is None
            or getattr(block, "dtype", None) != np.float64
            or not 0 <= channel < self.state.shape[1]
        ):
            return super().process_block(block, channel)
        output: NDArray[np.float64] = np.empty(len(block), dtype=np.float64)
        _exponential_average_block_rust(
            self.increase_coefficient,
            self.decrease_coefficient,
            block,
            output,
            self.state,
            channel,
        )
        return output
