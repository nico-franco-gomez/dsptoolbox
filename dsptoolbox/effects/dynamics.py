"""
Dynamic range compression
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING
from warnings import warn

import numpy as np
from numpy.typing import NDArray

from ..classes import Signal
from ..helpers.gain_and_level import _rms
from ..helpers.smoothing import _get_smoothing_factor_ema
from ..plots import general_plot
from ..tools import from_db
from .base import AudioEffect

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


def _compressor(
    x: NDArray[np.float64],
    threshold_db: float,
    ratio: float,
    knee_factor_db: float,
    attack_samples: int,
    release_samples: int,
    mix_compressed: float,
    downward_compression: bool,
) -> NDArray[np.float64]:
    """Compresses the dynamic range of a signal.

    Parameters
    ----------
    x : NDArray[np.float64]
        Signal to compress.
    threshold_db : float
        Threshold level.
    ratio : float
        Compression ratio.
    knee_factor_db : float
        Knee width in dB.
    attack_samples : int
        Time of attack in samples.
    release_samples : int
        Time of release in samples.
    mix_compressed : float
        Amount of compressed signal in the output. Must be between 0 and 1
        where 1 means there is only compressed signal in the output.
    downward_compression : bool
        When `True`, downward compression is applied. Otherwise, upward
        compression is applied.

    Returns
    -------
    x_ : NDArray[np.float64]
        Compressed signal.

    """
    if mix_compressed > 1:
        mix_compressed = 1
    x_ = x.copy()
    single_channel = False
    if x_.ndim == 1:
        x_ = x_[..., None]
        single_channel = True

    # Get function
    compression_func = _get_knee_func(
        threshold_db, ratio, knee_factor_db, downward_compression
    )

    # RMS detector
    attack_coeff = _get_smoothing_factor_ema(attack_samples, 1)
    release_coeff = _get_smoothing_factor_ema(release_samples, 1)

    min_value_power = from_db(-300.0, False)

    # Iterate process over channels
    for n in range(x_.shape[1]):
        momentary_rms = 0
        momentary_gain = 1
        for i in np.arange(len(x)):
            # RMS Detection - if peaks, directly take rms
            samp = x[i, n] ** 2
            if samp > momentary_rms:
                coeff = 1.0
            else:
                coeff = 0.01
            momentary_rms = coeff * samp + (1 - coeff) * momentary_rms

            # Amount of required compression
            samp_db = 10 * np.log10(max(samp, min_value_power))
            samp_db_comp = compression_func(samp_db)
            gain_factor = 10 ** ((samp_db_comp - samp_db) / 20)

            # Gain depending on attack and release
            if gain_factor > momentary_gain:
                coeff = attack_coeff
            else:
                coeff = release_coeff
            momentary_gain = coeff * gain_factor + (1 - coeff) * momentary_gain

            # Apply gain, mixed with the dry (uncompressed) signal
            x_[i, n] = x[i, n] * (1 - mix_compressed + mix_compressed * momentary_gain)

    if single_channel:
        x_ = x_.squeeze()
    return x_


def _get_knee_func(
    threshold_db: float,
    ratio: float,
    knee_factor_db: float,
    downward_compression: bool,
) -> Callable[[NDArray[np.float64] | float], NDArray[np.float64] | float]:
    """This function returns a callable that acts as the compression function
    in logarithmic space.

    https://tinyurl.com/2uh9rjs7

    """
    T = threshold_db
    R = ratio
    W = knee_factor_db

    if downward_compression:

        def compress_in_db(
            x: NDArray[np.float64] | float,
        ) -> NDArray[np.float64] | float:
            if not isinstance(x, np.ndarray):
                if x - T < -W / 2:
                    return x
                elif np.abs(x - T) <= W / 2:
                    return x - (1 / R - 1) * (x - T - W / 2) ** 2 / 2 / W
                elif x - T > W / 2:
                    return T + (x - T) / R

            y = np.zeros_like(x)
            assert isinstance(x, np.ndarray)
            first_section = x - T < -W / 2
            y[first_section] = x[first_section]

            second_section = np.abs(x - T) <= W / 2
            y[second_section] = (
                x[second_section]
                + (1 / R - 1) * (x[second_section] - T + W / 2) ** 2 / 2 / W
            )

            third_section = x - T > W / 2
            y[third_section] = T + (x[third_section] - T) / R
            return y

    else:

        def compress_in_db(
            x: NDArray[np.float64] | float,
        ) -> NDArray[np.float64] | float:
            if not isinstance(x, np.ndarray):
                if x - T < -W / 2:
                    return T + (x - T) / R
                elif np.abs(x - T) <= W / 2:
                    return x - (1 / R - 1) * (x - T - W / 2) ** 2 / 2 / W
                elif x - T > W / 2:
                    return x

            y = np.zeros_like(x)
            assert isinstance(x, np.ndarray)
            first_section = x - T < -W / 2
            y[first_section] = T + (x[first_section] - T) / R

            second_section = np.abs(x - T) <= W / 2
            y[second_section] = (
                x[second_section]
                - (1 / R - 1) * (x[second_section] - T - W / 2) ** 2 / 2 / W
            )

            third_section = x - T > W / 2
            y[third_section] = x[third_section]
            return y

    return compress_in_db


def _find_attack_hold_release(
    x: NDArray[np.float64],
    threshold_db: float,
    attack_samples: int,
    hold_samples: int,
    release_samples: int,
    side_chain: NDArray[np.float64],
    indices_above: bool,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """This function finds the indices corresponding to attack, hold and
    release. It returns boolean arrays. It can only handle 1D-arrays as input!

    """
    # Number of samples that have to be above the threshold to trigger the
    # effect - Should data be smoothed or just set to a couple samples?
    surpass_samples = 2

    hold_samples = max(1, hold_samples)
    release_samples = max(1, release_samples)

    # Smoothed
    # x = np.convolve(x, np.ones(2)/2)

    # Select if above or below threshold (depending on upward or downward
    # compression)
    if indices_above:

        def trigger(x: NDArray[np.float64], ind1: int, ind2: int, y: float) -> bool:
            return bool(np.all(x[ind1:ind2] > y))

    else:

        def trigger(x: NDArray[np.float64], ind1: int, ind2: int, y: float) -> bool:
            return bool(np.all(x[ind1:ind2] < y))

    if side_chain is None:
        # Accumulate global activations
        global_activation = np.zeros_like(x).astype(bool)
        for i in range(1, len(x)):
            ind = max(0, i - surpass_samples)
            if trigger(x, ind, i, threshold_db):
                global_activation[
                    i : i + attack_samples + hold_samples + release_samples
                ] = True
    else:
        global_activation = side_chain

    # Extract release, attack and hold
    attack = np.zeros_like(x).astype(bool)
    release = np.zeros_like(x).astype(bool)
    temp_attack = np.zeros_like(x).astype(bool)
    release[:-1] = np.bitwise_and(
        global_activation[:-1], np.bitwise_not(global_activation[1:])
    )
    temp_attack[1:] = np.bitwise_and(
        np.bitwise_not(global_activation[:-1]), global_activation[1:]
    )
    for i in range(len(x)):
        if release[i]:
            release[i - release_samples : i] = True
        if temp_attack[i]:
            attack[i : i + attack_samples] = True
    hold = (
        global_activation.astype(int) - attack.astype(int) - release.astype(int)
    ).astype(bool)
    return attack, hold, release


class Compressor(AudioEffect):
    """This is a standard compressor that can also function as a multi-band
    compressor if the input is a MultiBandSignal.

    """

    def __init__(
        self,
        threshold_dbfs: float = -10,
        attack_time_ms: float = 0.5,
        release_time_ms: float = 20,
        ratio: float = 3,
        relative_to_peak_level: bool = True,
    ) -> None:
        """This effect compresses the dynamic range of a signal based on
        a threshold in dBFS.

        Parameters
        ----------
        threshold_dbfs : float, optional
            Threshold in dB above which compression is triggered. Default: -10.
        attack_time_ms : float, optional
            Attack time in milliseconds. Default: 0.5.
        release_time_ms : float, optional
            Release time in milliseconds. Default: 20.
        ratio : float, optional
            Compression ratio. When setting the compression to a value larger
            than 10, the compressor will start acting as a limiter. Values
            below 1 are not permitted since it would amplify the signal.
            Default: 3.
        relative_to_peak_level : bool, optional
            When `True`, the threshold is relative to the signal's peak level.
            Otherwise, it is an absolute value. Default: `True`.

        """
        super().__init__("Compressor")
        self.__set_parameters(
            threshold_dbfs,
            attack_time_ms,
            release_time_ms,
            ratio,
            relative_to_peak_level,
        )
        self.set_advanced_parameters()

    def __set_parameters(
        self,
        threshold_dbfs: float | None,
        attack_time_ms: float | None,
        release_time_ms: float | None,
        ratio: float | None,
        relative_to_peak_level: bool | None,
    ) -> None:
        """Internal method to set the parameters."""
        if threshold_dbfs is not None:
            if threshold_dbfs > 0:
                warn(
                    "Threshold is above 0 dBFS, this might lead to "
                    + "unexpected results",
                    stacklevel=2,
                )
            self.threshold_dbfs = threshold_dbfs

        if attack_time_ms is not None:
            assert attack_time_ms >= 0, "Attack time has to be 0 or above"
            self.attack_time_ms = attack_time_ms

        if release_time_ms is not None:
            assert release_time_ms >= 0, "Release time has to be 0 or above"
            self.release_time_ms = release_time_ms

        if ratio is not None:
            assert ratio >= 1, "Compression ratio must be above 1"
            self.ratio = ratio

        if relative_to_peak_level is not None:
            self.relative_to_peak_level = relative_to_peak_level

    def set_parameters(
        self,
        threshold_dbfs: float | None = None,
        attack_time_ms: float | None = None,
        release_time_ms: float | None = None,
        ratio: float | None = None,
        relative_to_peak_level: bool | None = None,
    ) -> None:
        """This effect compresses the dynamic range of a signal based on
        a threshold in dBFS. Pass `None` to leave the previoulsy selected
        values unchanged.

        Parameters
        ----------
        threshold_dbfs : float
            Threshold in dB above which compression is triggered.
        attack_time_ms : float
            Attack time in milliseconds.
        release_time_ms : float
            Release time in milliseconds.
        ratio : float
            Compression ratio. When setting the compression to a value larger
            than 10, the compressor will start acting as a limiter. Values
            below 1 are not permitted since it would amplify the signal.
        relative_to_peak_level : bool
            When `True`, the threshold is relative to the signal's peak level.
            Otherwise, it is an absolute value.

        """
        self.__set_parameters(
            threshold_dbfs,
            attack_time_ms,
            release_time_ms,
            ratio,
            relative_to_peak_level,
        )
        assert self.threshold_dbfs is not None, "None is not a valid value"
        assert self.attack_time_ms is not None, "None is not a valid value"
        assert self.release_time_ms is not None, "None is not a valid value"
        assert self.ratio is not None, "None is not a valid value"
        assert self.relative_to_peak_level is not None, "None is not a valid value"

    def set_advanced_parameters(
        self,
        knee_factor_db: float = 0,
        pre_gain_db: float = 0,
        post_gain_db: float = 0,
        mix_percent: float = 100,
        automatic_make_up_gain: bool = True,
        downward_compression: bool = True,
    ) -> None:
        """The advanced parameters of the compressor.

        Parameters
        ----------
        knee_factor_db : float, optional
            The knee factor in dB changes the triggering of the compressor.
            A value of 0 is a hard knee while increasing it produces a smoother
            knee. Default: 0.
        pre_gain_db : float, optional
            Pre-compression gain in dB. Default: 0.
        post_gain_db : float, optional
            Post-compression gain in dB. Default: 0.
        mix_percent : float, optional
            Mix percent is the amount of the compressed signal that is mixed
            with the clean signal at the output. 100 means for instance that
            only compressed signal is returned. Values near 100 are advisable.
            Default: 100.
        automatic_make_up_gain : bool, optional
            When `True`, the RMS value of the signal is kept after compression.
            Default: `True`.
        downward_compression : bool, optional
            When `True`, the compressor acts as a downward compressor where
            signal above the threshold level gets attenuated. If `False`,
            it acts as an upward compressor (expander) where the signal below
            the threshold gets amplified. Default: `True`.

        Notes
        -----
        - The compression function with its threshold, ratio and knee can be
          plotted with the method `show_compression()`.

        """
        assert knee_factor_db >= 0, "Knee factor must be 0 or above"
        self.knee_factor_db = knee_factor_db

        assert mix_percent > 0 and mix_percent <= 100, "Mix percent must be in ]0, 100]"
        self.mix = mix_percent / 100

        self.pre_gain_db = pre_gain_db
        self.post_gain_db = post_gain_db
        self.automatic_make_up_gain = automatic_make_up_gain

        self.downward_compression = downward_compression

    def show_compression(self) -> tuple[Figure, Axes]:
        """Plot the compressor with the actual settings.

        Returns
        -------
        fig : `matplotlib.figure.Figure`
            Figure.
        ax : `matplotlib.axes.Axes`
            Axes.

        """
        gains_db = np.linspace(self.threshold_dbfs - 20, 0, 2_000)
        func = _get_knee_func(
            self.threshold_dbfs,
            self.ratio,
            self.knee_factor_db,
            self.downward_compression,
        )
        gains_db_after = func(gains_db)
        gains_mixed = 10 ** (gains_db_after / 20) * self.mix + 10 ** (gains_db / 20) * (
            1 - self.mix
        )
        gains_mixed = 20 * np.log10(gains_mixed)

        fig, ax = general_plot(
            gains_db,
            gains_db,
            log_x=False,
            xlabel="Input Gain / dB",
            ylabel="Output Gain / dB",
        )
        ax.plot(gains_db, gains_mixed)
        ax.axvline(
            self.threshold_dbfs,
            alpha=0.5,
            color="xkcd:greenish",
            linestyle="dashed",
        )
        ax.axhline(
            self.threshold_dbfs,
            alpha=0.5,
            color="xkcd:greenish",
            linestyle="dashed",
        )
        ax.legend(["Input", "Output", "Threshold"])

        fig.tight_layout()
        return fig, ax

    def _apply_this_effect(self, signal: Signal) -> Signal:
        """Apply compression to a passed signal."""
        fs_hz = signal.sampling_rate_hz
        td = signal.time_data

        # Pre-compression gain
        td = self._add_gain_in_db(td, self.pre_gain_db)

        rms_values = _rms(td)
        peak_values = self._get_peak_values(td)

        # If normalize or absolute
        if self.relative_to_peak_level:
            td = td / peak_values

        attack_time_samples = int(self.attack_time_ms * 1e-3 * fs_hz)
        release_time_samples = int(self.release_time_ms * 1e-3 * fs_hz)

        td = _compressor(
            td,
            self.threshold_dbfs,
            self.ratio,
            self.knee_factor_db,
            attack_time_samples,
            release_time_samples,
            self.mix,
            self.downward_compression,
        )

        # Restore original signal level
        if self.relative_to_peak_level:
            td = td * peak_values

        # Restore RMS
        if self.automatic_make_up_gain:
            td = self._restore_rms_values(td, rms_values)

        # Post-compression gain
        td = self._add_gain_in_db(td, self.post_gain_db)

        return signal.copy_with_new_time_data(td)
