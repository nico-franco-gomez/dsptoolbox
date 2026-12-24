"""
Compiled backends: Rust, and numba if available
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
from numpy.typing import NDArray

_laguerre_rust: Callable | None


_warp_time_series_rust: Callable | None


_squeeze_scale_rust: Callable | None


_morlet_wavelet_rust: Callable | None


try:
    from .._rust import morlet_wavelet as _morlet_wavelet_rust  # noqa: I001
    from .._rust import laguerre as _laguerre_rust  # noqa: I001
    from .._rust import warp_time_series as _warp_time_series_rust  # noqa: I001
    from .._rust import squeeze_scale as _squeeze_scale_rust  # noqa: I001
except ImportError:
    _morlet_wavelet_rust = None
    _laguerre_rust = None
    _warp_time_series_rust = None
    _squeeze_scale_rust = None


try:
    import numba as nb

    @nb.jit(
        nb.types.Array(nb.complex128, 2, "C")(
            nb.types.Array(nb.complex128, 2, "C"),
            nb.types.Array(nb.complex128, 1, "C"),
            nb.types.Array(nb.complex128, 1, "C"),
            nb.types.Array(nb.complex128, 2, "C"),
        ),
        parallel=True,
        cache=True,
    )
    def _dft_backend(
        time_data: NDArray[np.complex128],
        freqs_normalized: NDArray[np.complex128],
        dft_factor: NDArray[np.complex128],
        spectrum: NDArray[np.complex128],
    ) -> NDArray[np.complex128]:
        for ind in nb.prange(len(freqs_normalized)):
            spectrum[ind, :] = np.exp(dft_factor * freqs_normalized[ind]) @ time_data
        return spectrum

except ModuleNotFoundError as e:
    str(e)

    def _dft_backend(
        time_data: NDArray[np.complex128],
        freqs_normalized: NDArray[np.complex128],
        dft_factor: NDArray[np.complex128],
        spectrum: NDArray[np.complex128],
    ) -> NDArray[np.complex128]:
        for ind in range(len(freqs_normalized)):
            spectrum[ind, :] = np.exp(dft_factor * freqs_normalized[ind]) @ time_data
        return spectrum
