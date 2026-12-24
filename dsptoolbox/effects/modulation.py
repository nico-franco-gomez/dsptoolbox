"""
Effects modulated by an oscillator
"""

from __future__ import annotations

from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..classes import Signal
from ..helpers.other import _pad_trim
from .base import AudioEffect
from .enums import Waveform
from .oscillators import LFO


class Tremolo(AudioEffect):
    """Tremolo effect that varies the amplitude of a signal according to a
    low-frequency oscillator or another modulation signal.

    """

    def __init__(
        self,
        depth: float = 0.5,
        modulator: LFO | NDArray[np.float64] | None = None,
    ) -> None:
        """Constructor for a tremolo effect.

        Parameters
        ----------
        depth : float, optional
            Depth of the amplitude variation. This must be a positive value.
            Default: 0.5.
        modulator : `LFO` or NDArray[np.float64]
            This is the modulator signal that modifies the amplitude of the
            carrier signal. It can either be a LFO or a numpy array. If the
            length of the numpy array is different to that of the carrier
            signal, it is zero-padded or trimmed in the end to match the
            length. Passing `None` in the constructor generates a harmonic
            LFO with frequency 1 Hz. Default: `None`.

        """
        super().__init__("Modulation effect: Tremolo")
        if modulator is None:
            modulator = LFO(1, Waveform.Harmonic)
        self.__set_parameters(depth, modulator)

    def __set_parameters(
        self, depth: float | None, modulator: LFO | NDArray[np.float64] | None
    ) -> None:
        """Internal method to change parameters."""
        if modulator is not None:
            assert isinstance(modulator, (LFO, np.ndarray)), (
                "Unsupported modulator type. Use LFO or numpy.ndarray"
            )
            if isinstance(modulator, np.ndarray):
                modulator = modulator.squeeze()
                assert modulator.ndim == 1, "Modulator signal can have only one channel"
            self.modulator = modulator

        if depth is not None:
            if isinstance(self.modulator, LFO):
                assert depth > 0 and depth <= 1, "Depth must be in ]0, 1]"
            self.depth = depth

    def set_parameters(
        self,
        depth: float | None = None,
        modulator: LFO | NDArray[np.float64] | None = None,
    ) -> None:
        """Set the parameters for the tremolo effect. Passing `None` in this
        function leaves them unchanged.

        Parameters
        ----------
        depth : float, optional
            Depth of the amplitude variation. This must be a positive value.
            Default: `None`.
        modulator : `LFO` or NDArray[np.float64], optional
            This is the modulator signal that modifies the amplitude of the
            carrier signal. It can either be a LFO or a numpy array. If the
            length of the numpy array is different to that of the carrier
            signal, it is zero-padded or trimmed in the end to match the
            length. Default: `None`.

        """
        self.__set_parameters(depth, modulator)
        assert self.depth is not None
        assert self.modulator is not None

    def _apply_this_effect(self, signal: Signal) -> Signal:
        """Apply tremolo effect."""
        modulator = self.modulator
        assert modulator is not None
        if isinstance(modulator, LFO):
            modulation_signal = modulator.get_waveform(
                signal.sampling_rate_hz, len(signal)
            )
        else:
            modulation_signal = _pad_trim(modulator.copy(), len(signal))
        modulation_signal = np.abs(modulation_signal * self.depth + 1)
        return signal.copy_with_new_time_data(
            signal.time_data * modulation_signal[..., None]
        )


class Chorus(AudioEffect):
    """Basic chorus effect."""

    depths_ms: NDArray[np.float64] | None
    base_delays_ms: NDArray[np.float64] | None
    modulators: list[Any] | tuple[Any, ...] | NDArray[np.float64] | None
    number_of_voices: int

    def __init__(
        self,
        depths_ms: float | NDArray[np.float64] = 5,
        base_delays_ms: float | NDArray[np.float64] = 15,
        modulators: LFO | list | tuple | NDArray[np.float64] | None = None,
        mix_percent: float = 100,
    ) -> None:
        """Constructor for a chorus effect. Multiple voices with modulated
        delays are generated. The number of voices is inferred by the length
        of largest parameter.

        Parameters
        ----------
        depths_ms : float or array-like, optional
            This represents the amplitude of the delay variation in ms
            around the base delay. The bigger, the more dramatic the effect.
            Each voice can have a different depth. If a single value
            is passed, it is used for all voices. Default: 5.
        base_delays_ms : NDArray[np.float64], optional
            Base delays for each voice. By default, 15 ms are used for all
            voices but different values can be passed per voice.
            Default: 15.
        modulators : `LFO` or list or tuple or NDArray[np.float64], optional
            This is the modulators signal that modifies the delay of the
            carrier signal. It can either be an LFO, a list or tuple of LFOs or
            a numpy array with delay values in milliseconds, which replaces
            base delays and depths. Its shape is (time samples, voices), or
            (time samples) for a single voice. If the length of the numpy array
            is different to that of the carrier signal, it is zero-padded or
            trimmed in the end to match the length.
            Passing `None` in the constructor generates a harmonic LFO with
            frequency 2 Hz which uses a random phase for each voice to be
            delayed with. Frequency values between 0.1 Hz and 4 Hz are
            recommended. Default: `None`.
        mix_percent : float, optional
            Amount of signal (in percent) with effect in the final mix.
            Default: 100.

        Notes
        -----
        - The effect is equally applied to all channels.
        - The duration of the signal is always maintained: what is delayed
          beyond the end is lost.
        - Delays that would be negative (depth larger than the base delay, or
          values of an array) are set to 0.
        - Signal's peak values are always kept.
        - Setting a low base delay and low depth results in a flanger sound.

        """
        super().__init__("Modulation effect: Chorus/Flanger")
        if modulators is None:
            modulators = LFO(2, Waveform.Harmonic, random_phase=True)
        self.__set_parameters(depths_ms, base_delays_ms, modulators, mix_percent)

    def __set_parameters(
        self,
        depths_ms: float | NDArray[np.float64] | None,
        base_delays_ms: float | NDArray[np.float64] | None,
        modulators: LFO | list | tuple | NDArray[np.float64] | None,
        mix_percent: float | None,
    ) -> None:
        """Internal method to change parameters."""
        # Check lengths
        nv_base = nv_depths = nv_mod = 0

        if base_delays_ms is not None:
            base_delays_array = np.atleast_1d(base_delays_ms)
            nv_base = len(base_delays_array)
        else:
            assert self.base_delays_ms is not None
            nv_base = len(self.base_delays_ms)

        if depths_ms is not None:
            depths_array = np.atleast_1d(depths_ms)
            nv_depths = len(depths_array)
        else:
            assert self.depths_ms is not None
            nv_depths = len(self.depths_ms)

        if modulators is not None:
            if isinstance(modulators, np.ndarray):
                modulators_array = (
                    modulators[:, None] if modulators.ndim == 1 else modulators
                )
                assert modulators_array.ndim == 2, (
                    "The modulators must have the shape (time samples, voices)"
                )
                nv_mod = modulators_array.shape[1]
            elif isinstance(modulators, (list, tuple)):
                nv_mod = len(modulators)
            else:
                nv_mod = 1
        else:
            assert self.modulators is not None
            nv_mod = (
                self.modulators.shape[1]
                if isinstance(self.modulators, np.ndarray)
                else len(self.modulators)
            )

        # Extract number of voices
        self.number_of_voices = max(nv_base, nv_depths, nv_mod)

        # Asserts for base delays
        if base_delays_ms is not None:
            assert np.all(base_delays_array > 0), "Base delays must be above 0"
            assert len(base_delays_array) in (
                1,
                self.number_of_voices,
            ), "Base delays can only be length 1 or number of voices"
            self.base_delays_ms = base_delays_array
            if len(self.base_delays_ms) == 1:
                self.base_delays_ms = np.repeat(
                    self.base_delays_ms, self.number_of_voices
                )

        if modulators is not None:
            assert isinstance(modulators, (LFO, list, tuple, np.ndarray)), (
                "Unsupported modulators type. Use LFO or numpy.ndarray"
            )
            if isinstance(modulators, np.ndarray):
                assert modulators_array.shape[1] == self.number_of_voices, (
                    "The modulators signal must "
                    + "have the same number of channels as there are "
                    + f"voices {self.number_of_voices}"
                )
                self.modulators = modulators_array
            elif isinstance(modulators, LFO):
                self.modulators = [modulators] * self.number_of_voices
            else:
                assert len(modulators) in (1, self.number_of_voices), (
                    "The number of modulators signals does not match the "
                    + f"number of voices {self.number_of_voices}"
                )
                assert all([isinstance(i, LFO) for i in modulators]), (
                    "All modulators signals have to be of type LFO"
                )
                self.modulators = modulators
                if len(self.modulators) == 1:
                    self.modulators = [self.modulators[0]] * self.number_of_voices

        if depths_ms is not None:
            if type(self.modulators) is LFO:
                assert depths_ms >= 0, "Depth must be above 0"
            self.depths_ms = depths_array
            assert len(self.depths_ms) in (1, self.number_of_voices), (
                "Depth must be of length 1 or number of "
                + f"voices {self.number_of_voices}"
            )
            if len(self.depths_ms) == 1:
                self.depths_ms = np.repeat(self.depths_ms, self.number_of_voices)

        if mix_percent is not None:
            mix_percent /= 100
            assert mix_percent <= 1 and mix_percent > 0, (
                "Mix percent must be below 100 and above 0"
            )
            self.mix = mix_percent

    def set_parameters(
        self,
        depths_ms: float | NDArray[np.float64] | None = None,
        base_delays_ms: float | NDArray[np.float64] | None = None,
        modulators: LFO | list | tuple | NDArray[np.float64] | None = None,
        mix_percent: float | None = None,
    ) -> None:
        """Sets the advanced parameters for the chorus effect. By passing
        multiple base delays, depths and LFOs, the effect can be fine-tuned.
        The number of voices is always extracted from the maximal length of
        the arrays. Pass `None` to leave a parameter unchanged.

        Parameters
        ----------
        depths_ms : float, NDArray[np.float64], optional
            Depth of the delay variation in ms. This must be a positive value.
            Default: `None`.
        base_delays_ms : float, NDArray[np.float64], optional
            Delay around which each voice is modulated, in ms. It must be
            positive and of length 1 or number of voices. Default: `None`.
        modulators : LFO or list or tuple or NDArray[np.float64], optional
            This defines the modulators signal. It can be a single LFO object
            or a list containing an LFO for each voice. Alternatively, a
            numpy.ndarray with the delays in ms and the shape (time samples,
            voices), or (time samples) for a single voice, can be passed. If
            the length in the time axis does not match, it is zero-padded or
            trimmed in the end. Default: `None`.
        mix_percent : float, optional
            Amount of the modulated signal in the final mix, in percent. It
            must be in ]0, 100]. Default: `None`.

        """
        self.__set_parameters(depths_ms, base_delays_ms, modulators, mix_percent)
        assert self.depths_ms is not None
        assert self.modulators is not None
        assert self.number_of_voices is not None
        assert self.base_delays_ms is not None, "Base delay cannot be None"

    def _apply_this_effect(self, signal: Signal) -> Signal:
        """Apply chorus effect."""
        fs = signal.sampling_rate_hz
        le = len(signal)
        assert self.depths_ms is not None
        assert self.base_delays_ms is not None
        assert self.modulators is not None

        # Get valid modulation signals
        if not isinstance(self.modulators, np.ndarray):
            modulation = np.zeros((le, self.number_of_voices))
            modulators = self.modulators
            if isinstance(modulators, LFO):
                modulators = [modulators] * self.number_of_voices
            for ind, m in enumerate(modulators):
                modulation[:, ind] = (
                    m.get_waveform(fs, le) * self.depths_ms[ind]
                    + self.base_delays_ms[ind]
                )
        else:
            modulation = _pad_trim(self.modulators.copy(), len(signal))

        # Delays in samples
        delays = np.maximum(np.round(modulation * 1e-3 * fs).astype(int), 0)
        max_delay_samples = np.max(delays)

        td = signal.time_data
        peak_values = self._get_peak_values(td)

        # Add modulated voices, with silence before the start of the signal
        padded = np.pad(td, ((max_delay_samples, 0), (0, 0)))
        now = np.arange(le) + max_delay_samples
        new_td = td.copy()
        for v in range(self.number_of_voices):
            new_td += padded[now - delays[:, v], :]

        # Mix with clean signal
        new_td = new_td * self.mix + td * (1 - self.mix)

        new_td = self._restore_peak_values(new_td, peak_values)

        return signal.copy_with_new_time_data(new_td)
