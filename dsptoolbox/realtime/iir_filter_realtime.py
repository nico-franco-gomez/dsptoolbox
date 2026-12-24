from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray
from scipy.signal import lfilter

from ..classes.filter import Filter
from ..standard.enums import FilterCoefficientsType
from .realtime_filter import RealtimeFilter, _in_place

_iir_filtering_sample_rust: Callable | None
try:
    from .._rust import iir_filtering_sample as _iir_filtering_sample_rust
except ImportError:
    _iir_filtering_sample_rust = None

_iir_filtering_block_rust: Callable | None
try:
    from .._rust import (
        iir_filtering_block as _iir_filtering_block_rust,
    )
except ImportError:
    _iir_filtering_block_rust = None


class IIRFilter(RealtimeFilter[float]):
    """IIR filter implemented as a transposed direct form 2. This class is
    written for experimentation purposes and realtime applications, but using
    `scipy.signal.lfilter` should be preferred for common offline filtering
    tasks."""

    def __init__(self, b: NDArray[np.float64], a: NDArray[np.float64]) -> None:
        """Instantiate an IIR filter from b (numerator) and a (denominator)
        coefficients.

        Parameters
        ----------
        b : NDArray[np.float64]
            Numerator coefficients
        a : NDArray[np.float64]
            Denominator coefficients

        Notes
        -----
        - The passed coefficients are copied, so the caller's arrays are left
          untouched by the normalization to `a[0]`.

        """
        b = np.asarray(b, dtype=np.float64).copy()
        a = np.asarray(a, dtype=np.float64).copy()
        assert a[0] != 0.0, "The first denominator coefficient cannot be 0"
        b /= a[0]
        a /= a[0]
        self.order = max(len(b), len(a)) - 1
        self.b = np.pad(b, ((0, self.order + 1 - len(b))))
        self.a = np.pad(a, ((0, self.order + 1 - len(a))))

        self.set_n_channels(1)

    @staticmethod
    def from_filter(iir: Filter) -> "IIRFilter":
        """Instantiate IIR filter.

        Parameters
        ----------
        iir : Filter
            IIR filter.

        Returns
        -------
        IIRFilter

        """
        assert iir.is_iir, "Only valid for IIR filters"
        b, a = iir.get_coefficients(FilterCoefficientsType.Ba)
        return IIRFilter(b, a)

    def set_n_channels(self, n_channels: int) -> None:
        self.state = np.zeros((self.order, n_channels))

    def reset_state(self) -> None:
        self.state.fill(0.0)

    def process_sample(self, x: float, channel: int) -> float:
        if (
            _iir_filtering_sample_rust is not None
            and self.b.dtype == np.dtype(np.float64)
            and self.a.dtype == np.dtype(np.float64)
            and self.state.dtype == np.dtype(np.float64)
            and 0 <= channel < self.state.shape[1]
        ):
            return _iir_filtering_sample_rust(self.b, self.a, x, self.state, channel)

        y = self.b[0] * x + self.state[0, channel]
        for i in range(self.order - 1):
            self.state[i, channel] = (
                x * self.b[i + 1] - y * self.a[i + 1] + self.state[i + 1, channel]
            )
        self.state[-1, channel] = x * self.b[-1] - y * self.a[-1]
        return y

    def process_block(self, block: NDArray[np.float64], channel: int) -> None:
        if _in_place(_iir_filtering_block_rust, block):
            assert _iir_filtering_block_rust is not None
            _iir_filtering_block_rust(self.b, self.a, block, self.state, channel)
        elif self.order == 0:
            block *= self.b[0]
        else:
            # The state of a transposed direct form 2 is exactly lfilter's zi
            block[:], self.state[:, channel] = lfilter(
                self.b, self.a, block, zi=self.state[:, channel]
            )
