import abc
from collections.abc import Callable
from typing import Generic, TypeVar

import numpy as np
from numpy.typing import NDArray

# Most structures produce one output sample per input sample, but a multimode
# filter produces one per mode, so the sample type is a parameter of the class
SampleT = TypeVar("SampleT", bound=float | tuple[float, ...])


class RealtimeFilter(abc.ABC, Generic[SampleT]):
    @abc.abstractmethod
    def process_sample(self, x: float, channel: int) -> SampleT:
        """Process a sample with the filter for a given channel. Channel index
        is not checked for speed."""

    @abc.abstractmethod
    def reset_state(self) -> None:
        """Reset all filter states to 0."""

    @abc.abstractmethod
    def set_n_channels(self, n_channels: int) -> None:
        """Set the number of channels to be filtered."""

    def process_block(self, block: NDArray[np.float64], channel: int) -> None:
        """Filter a block of samples of a channel in place. The filter state is
        carried over between calls, so filtering a signal in blocks delivers the
        same result as filtering it at once.

        Parameters
        ----------
        block : NDArray[np.float64]
            New samples with a single dimension. They are replaced by the
            output of the filter.
        channel : int
            Channel to which the block belongs. It is not checked for speed.

        Notes
        -----
        - Nothing is allocated, see the rule in the documentation of this module.
          Pass a copy to keep the input.
        - This generic implementation calls `process_sample` for every sample.
          Structures that can filter a whole block at once override it.
        - Only valid for filters that produce a single sample per input
          sample. Multimode structures override it with their own layout.

        """
        for index in range(len(block)):
            block[index] = self.process_sample(block[index], channel)


def _in_place(function: Callable | None, block: NDArray[np.float64]) -> bool:
    """Whether a compiled function is there that can change this block."""
    return function is not None and block.dtype == np.float64
