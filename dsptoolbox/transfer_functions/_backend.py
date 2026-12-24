"""
Backends of the smoothing and the frequency-dependent window (numba, if available)
"""

import numpy as np
from numpy.typing import NDArray

try:
    import numba as nb

    @nb.jit(
        nb.types.Array(nb.complex128, 2, "C")(
            nb.types.float64,
            nb.types.Array(nb.complex128, 2, "C"),
            nb.types.Array(nb.complex128, 2, "C"),
            nb.types.Array(nb.float64, 1, "C"),
            nb.types.Array(nb.float64, 1, "C"),
        ),
        parallel=True,
        cache=True,
        nopython=True,
        nogil=True,
    )
    def _complex_smoothing_backend(
        octave_fraction: np.float64,
        input_spectrum: NDArray[np.complex128],
        spectrum: NDArray[np.complex128],
        frequency_vector: NDArray[np.float64],
        window_y: NDArray[np.float64],
    ) -> NDArray[np.complex128]:
        """Parallel backend of complex smoothing. This function expects a
        linearly-spaced frequency vector."""
        window_x = np.linspace(np.float64(-1.0), np.float64(1.0), len(window_y))
        delta_f = frequency_vector[1] - frequency_vector[0]
        factor = 2.0 ** (1.0 / octave_fraction / 2.0)
        max_index = len(frequency_vector)
        for i in nb.prange(len(input_spectrum)):
            f0 = frequency_vector[i]
            f_low = f0 / factor
            f_high = f0 * factor
            ind_low: int = int(i - int((f0 - f_low) / delta_f + 0.5))
            ind_high: int = int(i + int((f_high - f0) / delta_f + 0.5) + 1)

            # Necessary window length for right shape
            window_length = ind_high - ind_low

            # Boundaries of window
            ind_low = max(int(ind_low), 0)
            ind_high = min(int(ind_high), int(max_index))

            # Selection
            effective_window_length = ind_high - ind_low

            if ind_low + 2 >= ind_high:
                spectrum[i, ...] = input_spectrum[i, ...].copy()
                continue

            window = np.interp(
                (
                    np.logspace(np.log10(3.0), np.log10(1.0), window_length)[
                        :effective_window_length
                    ]
                    - 2.0
                ),
                window_x,
                window_y,
            ).astype(np.complex128)
            window /= window.sum()
            spectrum[i, ...] = window @ input_spectrum[ind_low:ind_high]
        return spectrum

    @nb.jit(
        nb.types.Array(nb.complex128, 2, "C")(
            nb.types.Array(nb.complex128, 2, "C"),  # Time data
            nb.types.Array(nb.complex128, 1, "C"),  # Frequencies (normalized)
            nb.types.Array(nb.complex128, 2, "C"),  # DFT factor
            nb.types.Array(nb.complex128, 2, "C"),  # Spectrum
            nb.types.Array(nb.complex128, 1, "C"),  # Alpha (Gaussian window)
            nb.types.Array(nb.complex128, 2, "C"),  # Peak index vector (window)
        ),
        parallel=True,
        cache=True,
    )
    def _fdw_backend(
        time_data: NDArray[np.complex128],
        freqs_normalized: NDArray[np.complex128],
        dft_factor: NDArray[np.complex128],
        spectrum: NDArray[np.complex128],
        alpha: NDArray[np.complex128],
        n: NDArray[np.complex128],
    ) -> NDArray[np.complex128]:
        """Parallel backend for frequency-dependent windowing."""
        for ind in nb.prange(len(freqs_normalized)):
            spectrum[ind, :] = np.sum(
                np.exp(dft_factor * freqs_normalized[ind] + alpha[ind] * n) * time_data,
                axis=0,
            )
        return spectrum

except ModuleNotFoundError as e:
    str(e)

    def _complex_smoothing_backend(
        octave_fraction: np.float64,
        input_spectrum: NDArray[np.complex128],
        spectrum: NDArray[np.complex128],
        frequency_vector: NDArray[np.float64],
        window_y: NDArray[np.float64],
    ) -> NDArray[np.complex128]:
        """Sequential backend of complex smoothing. This function expects a
        linearly-spaced frequency vector."""
        window_x = np.linspace(-1.0, 1.0, len(window_y), endpoint=True)
        delta_f = frequency_vector[1] - frequency_vector[0]
        factor = 2.0 ** (1.0 / octave_fraction / 2.0)
        max_index = len(frequency_vector)
        for i in np.arange(len(input_spectrum)):
            f0 = frequency_vector[i]
            f_low = f0 / factor
            f_high = f0 * factor
            ind_low: int = int(i - int((f0 - f_low) / delta_f + 0.5))
            ind_high: int = int(i + int((f_high - f0) / delta_f + 0.5) + 1)

            # Necessary window length for right shape
            window_length = ind_high - ind_low

            # Boundaries of window
            ind_low = max(ind_low, 0)
            ind_high = min(ind_high, max_index)

            # Selection
            effective_window_length = ind_high - ind_low

            if ind_low + 2 >= ind_high:
                spectrum[i, ...] = input_spectrum[i, ...].copy()
                continue

            window = np.interp(
                (
                    np.logspace(np.log10(3.0), np.log10(1.0), window_length)[
                        :effective_window_length
                    ]
                    - 2.0
                ),
                window_x,
                window_y,
            ).astype(np.complex128)
            window /= window.sum()
            spectrum[i, ...] = window @ input_spectrum[ind_low:ind_high]
        return spectrum

    def _fdw_backend(
        time_data: NDArray[np.complex128],
        freqs_normalized: NDArray[np.complex128],
        dft_factor: NDArray[np.complex128],
        spectrum: NDArray[np.complex128],
        alpha: NDArray[np.complex128],
        n: NDArray[np.complex128],
    ) -> NDArray[np.complex128]:
        """Sequential backend for frequency-dependent windowing."""
        for ind in np.arange(len(freqs_normalized)):
            spectrum[ind, :] = np.sum(
                np.exp(dft_factor * freqs_normalized[ind] + alpha[ind] * n) * time_data,
                axis=0,
            )
        return spectrum


def _get_frequency_vector_with_frequency_resolution(
    delta_f_hz: float, sampling_rate_hz: int
) -> tuple[NDArray[np.float64], float, int]:
    """Generate a frequency vector based on a given frequency resolution. The
    returned frequency resolution can differ slightly. Nyquist is always
    contained, i.e., frequency vector corresponds to an even-length time
    signal.

    Parameters
    ----------
    delta_f_hz : float
        Desired frequency resolution.
    sampling_rate_hz : int
        Sampling rate to regard.

    Returns
    -------
    NDArray[np.float64]
        Frequency vector in Hz.
    delta_f_hz : float
        Final frequency resolution in Hz.
    length_time_data_samples : int
        Corresponding length of time data to the frequency vector

    """
    nyquist_hz = sampling_rate_hz / 2.0
    length_f_vec = int(nyquist_hz / delta_f_hz + 0.5)
    if length_f_vec % 2 == 0:
        length_f_vec += 1  # Ensure odd length
    f_vec = np.linspace(0.0, nyquist_hz, length_f_vec, endpoint=True)
    delta_f_hz = float(f_vec[1])
    length_time_data_samples = (length_f_vec - 1) * 2
    return f_vec, delta_f_hz, length_time_data_samples
