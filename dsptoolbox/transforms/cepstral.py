"""
Cepstrum and its inverse
"""

from __future__ import annotations

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..classes.signal import Signal
from ..helpers.minimum_phase import _log_magnitude


def cepstrum(
    signal: Signal,
    complex: bool = True,
    remove_delay: bool = False,
) -> (
    NDArray[np.float64]
    | NDArray[np.complex128]
    | tuple[NDArray[np.complex128], NDArray[np.int64]]
):
    """Returns the cepstrum of a given signal in the Quefrency domain.

    Parameters
    ----------
    signal : Signal
        Signal to compute the cepstrum from.
    complex : bool, optional
        When True, the complex cepstrum is returned, otherwise, the real
        cepstrum is computed. Default: True.
    remove_delay : bool, optional
        Only for the complex cepstrum. When True, the linear phase of an
        integer delay is removed before the transform (see notes) and the
        delays are returned as well. Default: False.

    Returns
    -------
    ceps : NDArray[np.float64] or NDArray[np.complex128]
        Cepstrum with shape (quefrency, channel). It is complex when
        `complex=True` and real otherwise.
    delay_samples : NDArray[np.int64]
        Only with `remove_delay=True`: the removed delay of each channel, to
        be passed to `from_complex_cepstrum`.

    Notes
    -----
    - The complex cepstrum is the inverse transform of
      `log|X| + j·arg(X)` with the unwrapped phase `arg(X)`. For a real
      signal without delay (or with `remove_delay=True`) its values are
      real up to the residual phase at Nyquist.
    - A delay adds a linear phase whose cepstrum decays slowly over all
      quefrencies and hides the features of the signal (e.g., the peaks of
      its reflections). `remove_delay=True` removes it as the integer number
      of samples `r` for which the unwrapped phase at Nyquist is `-π·r`
      (as MATLAB's `cceps`).

    References
    ----------
    - https://de.wikipedia.org/wiki/Cepstrum
    - Oppenheim, Schafer: Discrete-Time Signal Processing, chapter 13.

    """
    td = signal.time_data
    if not complex:
        sp = np.fft.fft(td, axis=0)
        # The log magnitude is even, so its inverse transform is real up to
        # numerical noise
        return np.fft.ifft(_log_magnitude(sp), axis=0).real

    n = td.shape[0]
    sp = np.fft.rfft(td, axis=0)
    phase = np.unwrap(np.angle(sp), axis=0)
    k = np.arange(sp.shape[0])[:, None]
    # The phase at Nyquist (or at the last bin for an odd length) gives the
    # linear-phase term of an integer delay
    half = n / 2
    delays = np.round(-phase[-1] * half / (np.pi * k[-1, 0])).astype(np.int64)
    if remove_delay:
        phase = phase + np.pi * k * delays[None, :] / half
    log_half = _log_magnitude(sp) + 1j * phase
    # Two-sided log spectrum with conjugate symmetry, so that
    # `from_complex_cepstrum` inverts it exactly (also at Nyquist, where an
    # odd delay leaves a phase of ±π)
    log_sp = np.zeros((n, td.shape[1]), dtype=np.complex128)
    log_sp[: log_half.shape[0]] = log_half
    idx = np.arange(1, (n + 1) // 2)
    log_sp[n - idx] = np.conj(log_half[idx])
    ceps = np.fft.ifft(log_sp, axis=0)
    if remove_delay:
        return ceps, delays
    return ceps


def from_complex_cepstrum(
    cepstrum: NDArray[np.complex128],
    sampling_rate_hz: int,
    delay_samples: ArrayLike | None = None,
) -> Signal:
    """Compute the real signal from the complex cepstrum.

    Parameters
    ----------
    cepstrum : NDArray[np.complex128]
        Complex cepstrum to convert into a signal. The expected shape is
        (quefrency, channel).
    sampling_rate_hz : int
        Sampling rate of cepstrum and output signal.
    delay_samples : array-like, optional
        The delays that `cepstrum(..., remove_delay=True)` removed, one per
        channel (or one for all). They are applied again (circularly). Pass
        None for no delay. Default: None.

    Returns
    -------
    Signal

    """
    cepstrum = np.asarray(cepstrum)
    if cepstrum.ndim == 1:
        cepstrum = cepstrum[:, None]
    n = cepstrum.shape[0]
    log_sp = np.fft.fft(cepstrum, axis=0)
    if delay_samples is not None:
        d = np.broadcast_to(
            np.atleast_1d(np.asarray(delay_samples, dtype=np.float64)),
            (cepstrum.shape[1],),
        )
        k = np.fft.fftfreq(n, 1 / n)[:, None]
        log_sp = log_sp - 2j * np.pi * k * d[None, :] / n
    return Signal.from_time_data(
        np.fft.ifft(np.exp(log_sp), axis=0).real, sampling_rate_hz
    )
