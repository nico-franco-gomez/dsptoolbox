"""
Low-frequency oscillator and musical rhythm
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray

from ..helpers.rng import RngLike, _get_rng
from ..plots import general_plot
from .enums import Waveform

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


class LFO:
    """Low-frequency oscillator."""

    def __init__(
        self,
        frequency_hz: float | tuple[str, float],
        waveform: Waveform = Waveform.Harmonic,
        random_phase: bool = False,
        smooth: float = 0,
        rng: RngLike = None,
    ) -> None:
        """Constructor for a low-frequency oscillator.

        Parameters
        ----------
        frequency_hz : float
            Frequency for the oscillator. If a tuple is passed, it should have
            a string representing the type of note and a number with
            corresponding to bpm. An example would be
            `frequency_hz=('quarter', 60)`, meaning that the frequency should
            be set to a quarter note at 60 bpm. See Notes for more details.
        waveform : Waveform, optional
            Type of waveform to use. Default: `Waveform.Harmonic`.
        random_phase : bool, optional
            When `True`, a random phase shift is applied every time the LFO
            is called. Default: `False`.
        smooth : float, optional
            For the non-differentiable waveforms, it is possible to generate
            smooth, i.e. differentiable, equivalents. The higher the smooth
            parameter, the rounder the resulting waveform. The usable range
            is set between 0 and 10 though any value can be passed. Scaling
            might be different depending on the waveform. If 0 is passed,
            the standard, non-differentiable waveform is produced. Default: 0.
        rng : numpy.random.Generator, int, None, optional
            Random number generator or seed for the phase shifts of
            `random_phase=True`, so that the output can be reproduced. Pass
            None to use a new, unpredictably seeded generator. Default: None.

        Notes
        -----
        The frequency of the LFO can be set to a musical rhythm. The time
        signature is always assumed to be 4/4. Choose from:

        - `'quarter'`, `'half'`, `'whole'`, `'eighth'`, `'sixteenth'`.
        - `'eighth 3'` means triplets. It can be used for getting triplets of
          any other duration.
        - `'half dotted'` refers to a dotted duration. It can be added to a
          string of any duration.

        """
        self.rng = _get_rng(rng)
        self.__set_parameters(frequency_hz, waveform, random_phase, smooth)

    def __set_parameters(
        self,
        frequency_hz: float | tuple[str, float] | None,
        waveform: Waveform | None,
        random_phase: bool | None,
        smooth: float | None,
    ) -> None:
        """Internal method to set parameters."""
        if frequency_hz is not None:
            if type(frequency_hz) in (float, int):
                self.frequency_hz = np.abs(frequency_hz)
            elif isinstance(frequency_hz, tuple):
                assert len(frequency_hz) == 2, (
                    "frequency_hz as tuple must have length 2"
                )
                self.frequency_hz = get_frequency_from_musical_rhythm(
                    frequency_hz[0], frequency_hz[1]
                )
            else:
                raise TypeError("frequency_hz does not have a valid type")

        if waveform is not None:
            if waveform == Waveform.Harmonic:
                self.oscillator = _harmonic_oscillator
            elif waveform == Waveform.Sawtooth:
                self.oscillator = _sawtooth_oscillator
            elif waveform == Waveform.Square:
                self.oscillator = _square_oscillator
            elif waveform == Waveform.Triangle:
                self.oscillator = _triangle_oscillator
            else:
                raise ValueError("Selected waveform is not valid")

        if smooth is not None:
            self.smooth = smooth

        if random_phase is not None:
            self.random_phase = random_phase

    def set_parameters(
        self,
        frequency_hz: float | tuple | None = None,
        waveform: Waveform | None = None,
        random_phase: bool | None = None,
        smooth: float | None = None,
    ) -> None:
        """Set the parameters of the LFO."""
        self.__set_parameters(frequency_hz, waveform, random_phase, smooth)

    def get_waveform(
        self, sampling_rate_hz: int, length_samples: int | None = None
    ) -> NDArray[np.float64]:
        """Get the waveform of the oscillator for a sampling frequency and a
        specified duration. If `length_samples` is `None`, only one oscillation
        is returned.

        """
        if length_samples is None:
            length_samples = int(sampling_rate_hz / self.frequency_hz)
        return self.oscillator(
            self.frequency_hz,
            sampling_rate_hz,
            length_samples,
            self.random_phase,
            self.smooth,
            self.rng,
        )

    def plot_waveform(self) -> tuple[Figure, Axes]:
        """Plot the waveform (2 periods).

        Returns
        -------
        fig : `matplotlib.figure.Figure`
            Figure.
        ax : `matplotlib.axes.Axes`
            Axes.

        """
        osc = self.oscillator(2, 1000, 1000, self.random_phase, self.smooth, self.rng)
        fig, ax = general_plot(None, osc, log_x=False, xlabel=None)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title("Waveform")
        return fig, ax


def _harmonic_oscillator(
    freq: float,
    fs: int,
    length: int | None,
    random_phase: bool,
    smooth: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    if length is None:
        length = int(fs / freq)
    norm_freq = freq / fs
    phase_shift = rng.uniform(-np.pi, np.pi) if random_phase else 0
    return np.sin(norm_freq * 2 * np.pi * np.arange(length) + phase_shift)


def _square_oscillator(
    freq: float,
    fs: int,
    length: int | None,
    random_phase: bool,
    smooth: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    # https://tinyurl.com/4d634xnk
    if length is None:
        length = int(fs / freq)
    phase_shift = rng.uniform(-np.pi, np.pi) if random_phase else 0
    x = freq / fs * 2 * np.pi * np.arange(length) + phase_shift
    x = np.sin(x)
    if smooth == 0:
        waveform = np.sign(x)
    else:
        smooth *= 0.25 / 10  # Adapt to some useful range
        waveform = np.arctan(x / smooth) / np.arctan(1 / smooth)
    return waveform


def _sawtooth_oscillator(
    freq: float,
    fs: int,
    length: int | None,
    random_phase: bool,
    smooth: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    # https://tinyurl.com/5e8actzp
    if length is None:
        length = int(fs / freq)
    norm_freq = freq / fs
    if smooth == 0:
        phase_shift = rng.uniform(0, 1) if random_phase else 0
        x = norm_freq * np.arange(length) + phase_shift
        waveform = (x % 1 - 0.5) * 2
    else:
        phase_shift = rng.uniform(-np.pi, np.pi) if random_phase else 0
        x = np.pi * norm_freq * np.arange(length) + phase_shift
        # Adapt range
        smooth = (12 - smooth) ** 1.5
        smooth = max(1, smooth)
        waveform = np.arcsin(np.tanh(np.cos(x) * smooth) * np.sin(x))
        waveform /= np.abs(np.max(waveform))
    return waveform


def _triangle_oscillator(
    freq: float,
    fs: int,
    length: int | None,
    random_phase: bool,
    smooth: float,
    rng: np.random.Generator,
) -> NDArray[np.float64]:
    # https://tinyurl.com/4d634xnk
    if length is None:
        length = int(fs / freq)
    phase_shift = rng.uniform(-np.pi, np.pi) if random_phase else 0
    x = freq / fs * 2 * np.pi * np.arange(length) + phase_shift
    x = np.sin(x)
    if smooth == 0:
        waveform = 2 / np.pi * np.arcsin(x)
    else:
        smooth *= 0.08 / 10  # Adapt to some useful range
        waveform = 1 - 2 / np.pi * np.arccos((1 - smooth) * x)
    waveform /= np.max(np.abs(waveform))
    return waveform


def get_frequency_from_musical_rhythm(note: str, bpm: float) -> float:
    """Method to compute frequency from a musical rhythm notation. The time
    signature is always assumed to be 4/4. Choose from:

    - `'quarter'`, `'half'`, `'whole'`, `'eighth'`, `'sixteenth'`,
        `'32th'`, `'quintuplet'`.
    - `'eighth 3'` means eight note triplets. It can be used for getting
        triplets of any other duration.
    - `'half dotted'` refers to a dotted duration. It can be added to a
        string of any duration.

    Parameters
    ----------
    note : str
        String
    bpm : float
        Beats per minute to define rhythm.

    Returns
    -------
    float
        Frequency in Hz corresponding to the musical rhythm.

    """
    assert type(note) is str and type(bpm) in (
        float,
        int,
    ), "Wrong data types for note duration and bpm"
    # Duration relative to a quarter note, which is one beat
    factor = 0.0
    if "quarter" in note:
        factor = 1
    if "half" in note:
        factor = 2
    if "whole" in note:
        factor = 4
    if "eighth" in note:
        factor = 1 / 2
    if "sixteenth" in note:
        factor = 1 / 4
    if "32th" in note:
        factor = 1 / 8
    if "quintuplet" in note:
        factor = 1 / 5
    if "3" in note.replace("32th", ""):
        factor *= 2 / 3
    if "dotted" in note:
        factor *= 1.5
    if factor == 0:
        raise ValueError("No valid note description was passed")
    return bpm / 60 / factor


def get_time_period_from_musical_rhythm(note: str, bpm: float) -> float:
    """Method to compute time period from a musical rhythm notation. The time
    signature is always assumed to be 4/4. Choose from:

    - `'quarter'`, `'half'`, `'whole'`, `'eighth'`, `'sixteenth'`,
        `'32th'`, `'quintuplet'`.
    - `'eighth 3'` means eight note triplets. It can be used for getting
        triplets of any other duration.
    - `'half dotted'` refers to a dotted duration. It can be added to a
        string of any duration.

    Parameters
    ----------
    note : str
        String
    bpm : float
        Beats per minute to define rhythm.

    Returns
    -------
    float
        Time period in s corresponding to the musical rhythm.

    """
    return 1 / get_frequency_from_musical_rhythm(note, bpm)
