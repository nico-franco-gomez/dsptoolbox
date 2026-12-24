"""
Continuous wavelet transform
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from numpy.typing import NDArray
from scipy.signal import get_window, oaconvolve, resample_poly

from ..classes.signal import Signal
from ._backend import _morlet_wavelet_rust, _squeeze_scale_rust


class Wavelet:
    """Base class for a wavelet function."""

    def __init__(self) -> None:
        """Constructor for the base wavelet class. It's not supposed to be
        used directly.

        """
        pass

    def get_base_wavelet(
        self,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Abstract method to get the mother wavelet. It must be implemented
        in each Wavelet class.

        """
        raise NotImplementedError("Wavelet function has not been implemented")

    def get_wavelet(
        self, f: float | NDArray[np.float64], fs: int
    ) -> NDArray[np.float64] | list[NDArray[np.float64]]:
        """Abstract method to get the sampled wavelet. It must be implemented
        in each Wavelet class.

        """
        raise NotImplementedError("Wavelet function has not been implemented")

    def get_center_frequency(self) -> float:
        """Returns the center frequency of the wavelet (normalized,
        i.e., with fs=1).

        """
        x, func = self.get_base_wavelet()
        ind = np.argmax(np.abs(np.fft.fft(func)))
        # Maybe for some wavelets it might be necessary to mirror around nyquist
        domain = x[-1] - x[0]
        return ind / domain

    def get_scale_lengths(
        self, frequencies: NDArray[np.float64], fs: int
    ) -> NDArray[np.int_]:
        """Returns the lengths of the queried frequencies.

        Parameters
        ----------
        frequencies : NDArray[np.float64]
            Frequencies for which to scale the wavelet.
        fs : int
            Sampling rate in Hz.

        Returns
        -------
        NDArray[np.float64]
            Lengths of wavelets in samples.

        """
        scales = np.atleast_1d(self.get_center_frequency() / frequencies * fs)
        x, _ = self.get_base_wavelet()
        return (scales * (x[-1] - x[0]) + 1).astype(int)


class MorletWavelet(Wavelet):
    """Complex morlet wavelet."""

    def __init__(
        self,
        b: float | None = None,
        h: float | None = None,
        scale: float = 1.0,
        precision_bounds: float = 1e-5,
        step: float = 5e-3,
        interpolation: bool = True,
    ) -> None:
        """Instantiate a complex morlet wavelet based on the given parameters.
        Bandwidth can be defined through `b` or `h` (see Notes for the
        difference).

        Parameters
        ----------
        b : float, optional
            Bandwidth for the wavelet. Defines effectively the opening of the
            gaussian. Default: `None`.
        h : float, optional
            Alternative definition for `b`, see Notes. It overwrites `b` when
            different than `None`. Default: `None`.
        scale : float, optional
            Scale for the base wavelet. Default: 1.
        precision_bounds : float, optional
            Precision for the bounds of the mother wavelet. This is the
            smallest value that must be reached at the bounds,
            approaching zero. Default: 1e-5.
        step : float, optional
            Step x for the mother wavelet. Small values are recommended
            if there are no memory constraints. Default: 5e-3.
        interpolation : bool, optional
            When `True`, linear interpolation is activated when sampling
            scales from the motherwavelet. This improves the result but also
            increases the computational load. Default: `True`.

        Notes
        -----
        - The relation between `b` and `h` is b=h**2/(4*np.log(2)). `h` is
          the full-width at half-maximum (FWHM) as defined by [1].

        References
        ----------
        - [1]: Michael X Cohen, A better way to define and describe Morlet
          wavelets for time-frequency analysis.

        """
        assert b is not None or h is not None, "Either b or h must be passed"
        if h is not None:
            self.b = h**2 / np.log(2) / 4
        else:
            self.b = b
        self.scale = scale

        t = np.sqrt(self.b * np.log(1 / precision_bounds))
        self.bounds = [-t, t]

        self.step = step
        self.interpolation = interpolation

    def _get_x(self) -> NDArray[np.float64]:
        """Returns x vector for the mother wavelet."""
        return np.arange(self.bounds[0], self.bounds[1] + self.step, self.step)

    def get_base_wavelet(
        self,
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Return complex morlet wavelet."""
        x = self._get_x()
        return x, 1 / np.sqrt(np.pi * self.b) * np.exp(
            2j * np.pi / self.scale * x
        ) * np.exp(-(x**2) / self.b)

    def get_center_frequency(self) -> float:
        """Return center frequency for the complex morlet wavelet."""
        return 1 / self.scale

    def get_wavelet(
        self, f: float | NDArray[np.float64], fs: int
    ) -> NDArray[np.float64] | list[NDArray[np.float64]]:
        """Return wavelet scaled for a specific frequency and sampling rate.
        The wavelet values can also be linearly interpolated for a higher
        accuracy at the expense of computation time.

        Parameters
        ----------
        f : float or NDArray[np.float64]
            Queried frequency or array of frequencies.
        fs : int
            Sampling rate in Hz.

        Returns
        -------
        wave : NDArray[np.float64] or list of NDArray[np.float64]
            Wavelet function. It is either a 1d-array for a single frequency
            or a list of arrays for multiple frequencies.

        """
        scales = np.atleast_1d(self.get_center_frequency() / f * fs)
        x, base = self.get_base_wavelet()
        wave = []

        for scale in scales:
            inds = np.arange(scale * (x[-1] - x[0]) + 1) / (scale * self.step)
            if self.interpolation:
                wavef = self._get_interpolated_wave(base, inds)
            else:
                # 0-th interpolation
                inds = inds.astype(int)
                inds = inds[inds < len(base)]
                wavef = base[inds]

            # Accumulate or return directly
            if len(scales) == 1:
                return wavef
            else:
                wave.append(wavef)
        return wave

    def _get_interpolated_wave(
        self, base: NDArray[np.complex128], inds: NDArray[np.float64]
    ) -> NDArray[np.complex128]:
        """Return the wavelet function for a selection of index using
        linear interpolation.

        """
        if _morlet_wavelet_rust is not None:
            return _morlet_wavelet_rust(base, inds)
        return _morlet_wavelet_python(base, inds)


def _morlet_wavelet_python(
    base: NDArray[np.complex128], inds: NDArray[np.float64]
) -> NDArray[np.complex128]:
    """Interpolate a sampled Morlet base wavelet using the Python fallback."""
    # Truncate indices and select only valid ones
    trunc = inds.astype(int)
    trunc = trunc[trunc < len(base)]

    accumulator: NDArray[np.complex128] = np.zeros(len(trunc), dtype=np.complex128)

    for i in range(len(trunc) - 1):
        if trunc[i] + 1 >= len(base):
            accumulator[i] = 0.0
            continue

        accumulator[i] = base[trunc[i]] + (base[trunc[i] + 1] - base[trunc[i]]) * (
            inds[i] - trunc[i]
        )
    accumulator[-1] = base[trunc[-1]]
    return accumulator


def _squeeze_scale_python(
    sync: NDArray[np.complex128],
    scale: NDArray[np.complex128],
    edges: NDArray[np.float64],
    delay: float,
    weight: float,
) -> None:
    """Add one scale of the CWT to a synchrosqueezed scalogram, in place: at
    every time sample, its value goes to the frequency at which its phase turns.

    Parameters
    ----------
    sync : NDArray[np.complex128]
        Synchrosqueezed scalogram with shape (frequency, time sample, channel).
    scale : NDArray[np.complex128]
        Complex values of the scale with shape (time sample, channel). At least
        two time samples are needed.
    edges : NDArray[np.float64]
        Limits between the frequencies of `sync`, including the outer ones, in
        radians per sample and ascending.
    delay : float
        Time in samples by which the values are late.
    weight : float
        Factor for the values.

    Notes
    -----
    - The instantaneous frequency is the phase step between neighbouring
      samples, which is exact up to the Nyquist frequency. (A central
      difference of the scalogram would give fs/(2 pi) * sin(2 pi f / fs).)
    - Values with a frequency beyond the outer limits are dropped.

    """
    steps = scale[1:] * np.conj(scale[:-1])
    # Mean direction of the steps before and after every sample
    turns = np.zeros_like(scale)
    turns[1:] += steps
    turns[:-1] += steps
    phase = np.angle(turns)

    valid = (phase >= edges[0]) & (phase < edges[-1])
    valid &= scale.real**2 + scale.imag**2 > 1e-40
    times, channels = np.nonzero(valid)
    phase = phase[valid]
    target = np.searchsorted(edges, phase, side="right") - 1
    sync[target, times, channels] += weight * scale[valid] * np.exp(-1j * phase * delay)


def _synchrosqueezed_cwt(
    scales: Iterable[NDArray[np.complex128]],
    shape: tuple[int, int],
    freqs: NDArray[np.float64],
    fs: float,
    wavelet: Wavelet | MorletWavelet,
    apply_frequency_normalization: bool = False,
) -> NDArray[np.complex128]:
    """Synchrosqueeze a CWT scale by scale, preferring the Rust implementation.

    Parameters
    ----------
    scales : Iterable[NDArray[np.complex128]]
        For each frequency, the complex values of the CWT with shape (time
        sample, channel) and `mode="same"`. The wavelets must have been
        normalized by the sum of their magnitude.
    shape : tuple[int, int]
        Shape of each scale.
    freqs : NDArray[np.float64]
        Frequency vector in Hz, in any order but without repetitions.
    fs : float
        Sampling rate in Hz.
    wavelet : `Wavelet` or `MorletWavelet`
        Wavelet of the scalogram.
    apply_frequency_normalization : bool, optional
        When `True`, the result is the density over angular frequency
        according to Eq. (2.4) of [1]. When `False`, a sinusoid has the same
        level as in the scalogram without squeezing. Default: `False`.

    Returns
    -------
    sync : NDArray[np.complex128]
        Synchrosqueezed scalogram with shape (frequency, time sample,
        channel).

    References
    ----------
    - https://dsp.stackexchange.com/questions/71398/synchrosqueezing-wavelet
      -transform-explanation
    - [1]: Ingrid Daubechies, Jianfeng Lu, Hau-Tieng Wu. Synchrosqueezed
      wavelet transforms: An empirical mode decomposition-like tool. 2011.

    """
    assert shape[0] > 1, "Synchrosqueezing needs at least two time samples"
    freqs = np.asarray(freqs, dtype=np.float64)
    order = np.argsort(freqs)
    f = freqs[order]
    assert np.all(np.diff(f) > 0), "Frequencies must not be repeated"

    # Limits halfway between the frequencies
    if len(f) == 1:
        edges = f[0] * np.array([0.95, 1.05])
    else:
        middle = (f[1:] + f[:-1]) / 2
        edges = np.concatenate(
            [[2 * f[0] - middle[0]], middle, [2 * f[-1] - middle[-1]]]
        )

    x, base = wavelet.get_base_wavelet()
    f_center = wavelet.get_center_frequency()
    if apply_frequency_normalization:
        # W a^(-3/2) da / dw. The scalogram has the factor a^(-1/2) already
        weights = np.zeros(len(f))
        weights[order] = np.diff(edges) / f
        divisor = 2 * np.pi * np.diff(edges)
    else:
        weights = np.ones(len(f))
        divisor = _sum_of_scales(x, base, f_center, f)

    squeeze = (
        _squeeze_scale_python if _squeeze_scale_rust is None else _squeeze_scale_rust
    )
    sync = np.zeros((len(f), *shape), dtype=np.complex128)
    for frequency, weight, scale in zip(freqs, weights, scales, strict=True):
        # The middle of the wavelet (x=0) lies between samples, at another
        # place for every scale
        stretch = f_center / frequency * fs
        length = len(wavelet.get_wavelet(frequency, fs))
        delay = (length - 1) // 2 + x[0] * stretch
        scale = scale.astype(np.complex128, copy=False)
        squeeze(sync, scale, edges * (2 * np.pi / fs), float(delay), float(weight))
    sync /= divisor[:, None, None]
    return sync if np.all(np.diff(order) == 1) else sync[np.argsort(order)]


def _sum_of_scales(
    x: NDArray[np.float64],
    base: NDArray[np.complex128],
    center_frequency: float,
    freqs: NDArray[np.float64],
) -> NDArray[np.float64]:
    """What the wavelets of all frequencies together give for a complex
    exponential with amplitude 1 at each of the frequencies."""
    length = 2 ** int(np.ceil(np.log2(32 * len(base))))
    response = np.abs(np.fft.fft(base, length)) / np.sum(np.abs(base))
    f_response = np.arange(length) / length / (x[1] - x[0])
    half = length // 2
    ratios = freqs[:, None] / freqs[None, :]
    return np.interp(
        center_frequency * ratios, f_response[:half], response[:half], right=0.0
    ).sum(axis=1)


def _get_length_longest_wavelet(
    wave: Wavelet | MorletWavelet, f: NDArray[np.float64], fs: int
) -> int:
    """Get longest wavelet for a frequency vector. This is useful information
    for zero-padding to avoid boundary effects.

    Parameters
    ----------
    wave : `Wavelet` or `MorletWavelet`
        Wavelet object.
    f : NDArray[np.float64]
        Frequency vector.
    fs : int
        Sampling rate in Hz.

    Returns
    -------
    length : int
        Length of longest wavelet in samples.

    """
    return len(wave.get_wavelet(np.min(f), fs))


def _get_kernels_vqt(
    q: float,
    highest_f: float,
    bins_per_octave: int,
    sampling_rate_hz: int,
    window_type: str | tuple,
    gamma: float,
) -> list[NDArray[np.complex128]]:
    """Compute the complex kernels for the VQT from the highest frequency
    and the sampling rate.

    Parameters
    ----------
    q : float
        Q factor.
    highest_f : float
        Highest frequency for which to compute the kernel.
    bins_per_octave : int
        Number of bins contained in each octave.
    sampling_rate_hz : int
        Sampling rate in Hz.
    window_type : str or tuple
        Window specification to pass to `scipy.signal.get_window()`.
    gamma : float
        Factor for variable Q.

    Returns
    -------
    kernels : list
        List containing the complex kernels arranged from high frequency to
        lower frequency.

    """
    freqs = highest_f * 2 ** (-1 / bins_per_octave * np.arange(bins_per_octave))
    factor = 2 ** (1 / bins_per_octave) - 1
    lengths = np.round(q * sampling_rate_hz / ((freqs * factor) + gamma)).astype(int)

    kernels = []

    for ind in range(len(lengths)):
        w = get_window(window_type, lengths[ind], fftbins=False)
        # Normalize window
        w /= w.sum()
        # Generate kernel centered in window
        kernels.append(
            w
            * np.exp(
                1j
                * freqs[ind]
                * 2
                * np.pi
                / sampling_rate_hz
                * np.arange(-lengths[ind] // 2, lengths[ind] // 2)
            )
        )

    return kernels


def cwt(
    signal: Signal,
    frequencies: NDArray[np.float64],
    wavelet: Wavelet | MorletWavelet,
    channel: NDArray[np.float64] | None = None,
    synchrosqueezed: bool = False,
    apply_synchrosqueezed_normalization: bool = False,
) -> NDArray[np.complex128]:
    """Returns a scalogram by means of the continuous wavelet transform.

    Parameters
    ----------
    signal : `Signal`
        Signal for which to compute the cwt.
    frequencies : NDArray[np.float64]
        Frequencies to query with the wavelet.
    wavelet : `Wavelet` or `MorletWavelet`
        Type of wavelet to use. It must be a class inherited from the
        `Wavelet` class.
    channel : NDArray[np.float64], optional
        Channel for which to compute the cwt. If `None`, all channels are
        computed. Default: `None`.
    synchrosqueezed : bool, optional
        When `True`, the scalogram is synchrosqueezed using the phase
        transform: at every time sample, the value of each scale moves to the
        frequency at which its phase turns. Values at negative frequencies or
        outside of `frequencies` are dropped. Default: `False`.
    apply_synchrosqueezed_normalization : bool, optional
        When `True`, the synchrosqueezed scalogram is the density over angular
        frequency as shown in Eq. (2.4) of [1]. When `False`, a sinusoid has
        the same level as without synchrosqueezing, for any number of
        frequencies. This is only done for synchrosqueezed scalograms.
        Default: `False`.

    Returns
    -------
    scalogram : NDArray[np.complex128]
        Complex scalogram with shape (frequency, time sample,
        channel).

    Notes
    -----
    - Zero-padding in the beginning is done for reducing boundary effects.

    References
    ----------
    - [1]: Ingrid Daubechies, Jianfeng Lu, Hau-Tieng Wu. Synchrosqueezed
      wavelet transforms: An empirical mode decomposition-like tool. 2011.
    - General information about synchrosqueezing:
      https://dsp.stackexchange.com/questions/71398/synchrosqueezing-wavelet
      -transform-explanation

    """
    if channel is None:
        channel = np.arange(signal.number_of_channels)
    channel = np.atleast_1d(channel)
    td = signal.time_data[:, channel]

    def get_scale(frequency: float) -> NDArray[np.complex128]:
        wv = np.array(wavelet.get_wavelet(frequency, signal.sampling_rate_hz))
        wv /= np.abs(wv).sum()
        return oaconvolve(td, wv[..., None], axes=0, mode="same")

    if synchrosqueezed:
        return _synchrosqueezed_cwt(
            map(get_scale, frequencies),
            td.shape,
            frequencies,
            signal.sampling_rate_hz,
            wavelet,
            apply_synchrosqueezed_normalization,
        )

    scalogram = np.zeros((len(frequencies), *td.shape), dtype=np.complex128)
    for ind_f, f in enumerate(frequencies):
        scalogram[ind_f, ...] = get_scale(f)
    return scalogram


def vqt(
    signal: Signal,
    channel: NDArray[np.int_] | None = None,
    q: float = 1,
    gamma: float = 50,
    octaves: tuple = (1, 5),
    bins_per_octave: int = 24,
    a4_tuning: int = 440,
    window: str | tuple = "hann",
) -> tuple[NDArray[np.float64], NDArray[np.complex128]]:
    """Variable-Q Transform. This is a special case of the continuous wavelet
    transform with complex morlet wavelets for the time-frequency analysis.
    Constant-Q Transform can be obtained by setting `gamma = 0`.

    Parameters
    ----------
    signal : `Signal`
        Signal for which to compute the cqt coefficients.
    channel : NDArray[np.float64] or int, optional
        Channel(s) for which to compute the cqt coefficients. If `None`,
        all channels are computed. Default: `None`.
    q : float, optional
        Q-factor. 1 would be the optimal value but setting it to something
        lower might increase temporal resolution at the expense of frequency
        resolution. Default: 1.
    gamma : float, optional
        This is the factor for the bandwidth adaptation (in Hz). This extends
        the bandwidth of each kernel. Set to 0 for obtaining the Constant-Q
        Transform. Default: 50.
    octaves : list with length 2, optional
        Range of musical octaves for which to compute the cqt coefficients.
        [1, 4] computes all corresponding frequencies from C1 up until B4.
        Exact frequencies are adapted from the a4-tuning parameter.
        Default: [1, 5].
    bins_per_octave : int, optional
        Number of frequency bins to divide an octave. Default: 24.
    a4_tuning : int, optional
        Frequency for A4 in Hz. Default: 440.
    window : str or tuple, optional
        Type of window to use for the kernels. This is directly passed
        to `scipy.signal.get_window()`, so that a tuple containing a window
        type and an additional parameter can be used. Default: `'hann'`.

    Returns
    -------
    f : NDArray[np.float64]
        Frequency vector.
    vqt : NDArray[np.complex128]
        VQT coefficients with shape (frequency, time samples, channel).

    References
    ----------
    - Schörkhuber and Klapuri: CONSTANT-Q TRANSFORM TOOLBOX FOR MUSIC
      PROCESSING.
    - Schörkhuber et. al.: A Matlab Toolbox for Efficient Perfect
      Reconstruction Time-Frequency Transforms with Log-Frequency Resolution.

    """
    if channel is None:
        channel = np.arange(signal.number_of_channels)
    channel = np.atleast_1d(channel)

    td = signal.time_data[:, channel]

    # Highest frequency corresponds to the B of the last octave
    highest_f = a4_tuning * 2 ** (octaves[1] - 4 + 2 / 12)

    # Find necessary sampling rate, i.e., one with nyquist just above
    # highest frequency. This delivers the necessary decimation factor.
    decimation = max(1, int((signal.sampling_rate_hz // 2) / (highest_f * 1.1)))
    mid_fs = signal.sampling_rate_hz // decimation
    td = resample_poly(td, up=1, down=decimation, axis=0)

    # Gamma adaptation
    gamma = gamma / signal.sampling_rate_hz * mid_fs

    kernels = _get_kernels_vqt(q, highest_f, bins_per_octave, mid_fs, window, gamma)

    octs = octaves[1] - octaves[0] + 1
    cqt = np.zeros(
        (octs * len(kernels), signal.time_data.shape[0], td.shape[1]),
        dtype=np.complex128,
    )

    for oc in np.arange(octs):
        # Accumulator for octave
        acc = np.zeros((len(kernels), td.shape[0], td.shape[1]), dtype=np.complex128)

        for ind, k in enumerate(kernels):
            acc[ind, ...] = oaconvolve(td, k[..., None], mode="same", axes=0)

        # Resample back to original sampling rate and save
        if oc != 0:
            acc = resample_poly(acc, up=2**oc, down=1, axis=1)

        if decimation != 1:
            acc = resample_poly(acc, up=decimation, down=1, axis=1)

        length_diff = acc.shape[1] - cqt.shape[1]
        if length_diff > 0:
            acc = acc[:, : cqt.shape[1], :]
        elif length_diff < 0:
            acc = np.pad(acc, ((0, 0), (0, -length_diff), (0, 0)))
        cqt[oc * len(kernels) : (oc + 1) * len(kernels), ...] = acc
        # Decimate for further computation
        td = resample_poly(td, up=1, down=2, axis=0)

    # Invert frequency axis
    cqt = np.flip(cqt, axis=0)
    n_bins = octs * bins_per_octave
    f = a4_tuning * 2 ** (
        np.linspace(
            octaves[0] - 4 - 9 / 12, octaves[1] - 4 + 2 / 12, n_bins, endpoint=False
        )
    )
    return f, cqt
