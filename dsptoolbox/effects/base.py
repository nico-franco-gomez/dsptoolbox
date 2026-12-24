"""
Base class of the audio effects
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from warnings import warn

import numpy as np
from numpy.typing import NDArray

from ..classes import MultiBandSignal, Signal
from ..helpers.gain_and_level import _inverse_level, _rms


class AudioEffect(ABC):
    """Base class for audio effects. Applying an effect always returns a new
    object and leaves the input untouched."""

    def __init__(self, description: str | None = None) -> None:
        """Base constructor for an audio effect.

        Parameters
        ----------
        description : str, optional
            A string containing a general description about the audio effect.
            Default: `None`.

        """
        self.description = description

    def apply(self, signal: Signal | MultiBandSignal) -> Signal | MultiBandSignal:
        """Apply audio effect on a given signal.

        Parameters
        ----------
        signal : `Signal` or `MultiBandSignal`
            Signal to which the effect should be applied. It is not modified.

        Returns
        -------
        modified_signal : `Signal` or `MultiBandSignal`
            Modified signal of the same type as the input.

        """
        if isinstance(signal, Signal):
            return self._apply_this_effect(signal)

        if isinstance(signal, MultiBandSignal):
            new_mbs = signal.copy()
            new_mbs.bands = [self._apply_this_effect(b) for b in signal.bands]
            return new_mbs

        raise TypeError("Audio effect can only be applied to Signal or MultiBandSignal")

    @abstractmethod
    def _apply_this_effect(self, signal: Signal) -> Signal:
        """Apply the audio effect on a given signal and return a new one."""

    @staticmethod
    def _add_gain_in_db(
        time_data: NDArray[np.float64], gain_db: float | None
    ) -> NDArray[np.float64]:
        """General gain stage.

        Parameters
        ----------
        time_data : NDArray[np.float64]
            Time samples of the signal.
        gain_db : float, None
            Gain in dB. None leaves the data unchanged.

        Returns
        -------
        new_time_data : NDArray[np.float64]
            Time data with new gain. It is always a new array.

        """
        if gain_db is None:
            return time_data.copy()
        return time_data * 10 ** (gain_db / 20)

    @staticmethod
    def _get_peak_values(inp: NDArray[np.float64]) -> NDArray[np.float64]:
        """Peak value of each channel."""
        return np.max(np.abs(inp), axis=0)

    @staticmethod
    def _restore_peak_values(
        inp: NDArray[np.float64], peak_values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Scale each channel back to the given peak values."""
        if len(peak_values) != inp.shape[1]:
            warn(
                "Number of saved peak values does not match number of "
                + "channels. Restoring is ignored",
                stacklevel=2,
            )
            return inp
        return inp * peak_values * _inverse_level(np.max(np.abs(inp), axis=0))

    @staticmethod
    def _restore_rms_values(
        inp: NDArray[np.float64], rms_values: NDArray[np.float64]
    ) -> NDArray[np.float64]:
        """Scale each channel back to the given RMS values."""
        if len(rms_values) != inp.shape[1]:
            warn(
                "Number of saved RMS values does not match number of "
                + "channels. Restoring is ignored",
                stacklevel=2,
            )
            return inp
        return inp * rms_values * _inverse_level(_rms(inp))
