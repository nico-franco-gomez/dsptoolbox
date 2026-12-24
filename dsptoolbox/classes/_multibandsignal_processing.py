"""
Methods that return a processed multi-band signal
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Self, cast

import numpy as np
from numpy.typing import ArrayLike, NDArray

from ..standard.enums import FadeType
from ._multichannel_data import MultichannelData
from .signal import Signal

if TYPE_CHECKING:
    from .multibandsignal import MultiBandSignal


class MultiBandSignalProcessing(MultichannelData):
    """Methods of `MultiBandSignal` that return a processed copy."""

    if TYPE_CHECKING:  # what the class provides
        sampling_rate_hz: int | list[int]

        @property
        def length_samples(self) -> list[int] | int: ...
        @property
        def number_of_bands(self) -> int: ...
        def copy(self) -> Self: ...

        bands: list[Signal]
        same_sampling_rate: bool

    def resample(self, desired_sampling_rate_hz: int, rescaling: bool = False) -> Self:
        """Return a copy where every band has been resampled to the desired
        sampling rate.

        Parameters
        ----------
        desired_sampling_rate_hz : int
            Sampling rate to convert the bands to.
        rescaling : bool, optional
            When True, the data is rescaled by dividing by the resampling
            factor. This retains the magnitude scaling when regarding the
            unscaled spectrum. Default: False.

        Returns
        -------
        Self
            Resampled multiband signal.

        Notes
        -----
        - Every band ends up with the same sampling rate, so the result is
          never a multirate signal.

        """
        new = self.copy()
        new.same_sampling_rate = True
        new.bands = [
            b.resample(desired_sampling_rate_hz, rescaling) for b in self.bands
        ]
        return new

    def fade(
        self,
        fade_type: FadeType,
        length_fade_seconds: float | None = None,
        at_start: bool = True,
        at_end: bool = True,
    ) -> Self:
        """Return a copy with fading applied to every band.

        Parameters
        ----------
        fade_type : FadeType
            Type of fading to be applied.
        length_fade_seconds : float, optional
            Fade length in seconds. If `None`, 2.5% of each band's length is
            used for the fade. Default: `None`.
        at_start : bool, optional
            When `True`, the start of each band is faded. Default: `True`.
        at_end : bool, optional
            When `True`, the ending of each band is faded. Default: `True`.

        Returns
        -------
        Self
            Faded multiband signal.

        """
        new = self.copy()
        new.bands = [
            b.fade(fade_type, length_fade_seconds, at_start, at_end) for b in self.bands
        ]
        return new

    def trim_with_level_threshold(
        self, threshold_db: float, at_start: bool = True, at_end: bool = True
    ) -> tuple[Self, int, int]:
        """Return a copy trimmed by discarding the edge samples below a
        certain threshold. The trimming boundaries are taken from the band
        with the earliest start and the latest end, so that every band is
        trimmed identically and stays aligned.

        Parameters
        ----------
        threshold_db : float
            (Inclusive) Threshold for trimming, generally in dBFS.
        at_start : bool, optional
            Activate trimming in the beginning. Default: True.
        at_end : bool, optional
            Activate trimming in the end. Default: True.

        Returns
        -------
        new_multiband_signal : MultiBandSignal
            Trimmed multiband signal.
        start_index : int
            First sample of the original signal that was kept.
        stop_index : int
            Last sample (exclusive) of the original signal that was kept.

        """
        assert self.same_sampling_rate, (
            "Trimming with a level threshold needs a common sampling rate, "
            + "otherwise the bands cannot stay aligned"
        )

        boundaries = [
            b.trim_with_level_threshold(threshold_db, at_start, at_end)[1:]
            for b in self.bands
        ]
        start_index = min(b[0] for b in boundaries)
        stop_index = max(b[1] for b in boundaries)

        new = self.copy()
        new.bands = [
            b.copy_with_new_time_data(b.time_data[start_index:stop_index])
            for b in self.bands
        ]
        return new, start_index, stop_index

    def pad_trim(self, desired_length_samples: int, in_the_end: bool = True) -> Self:
        """Return a copy of the multiband signal with padded or trimmed time
        data in each band. Only valid for `same_sampling_rate=True`.

        Parameters
        ----------
        desired_length_samples : int
            Length of resulting signal.
        in_the_end : bool, optional
            Defines if padding or trimming should be done in the beginning or
            in the end of the signal. Default: `True`.

        Returns
        -------
        Self
            New padded or trimmed multiband signal.

        """
        assert self.same_sampling_rate, (
            "Padding or trimming is not supported for multirate signals"
        )
        new = self.copy()
        new.bands = [b.pad_trim(desired_length_samples, in_the_end) for b in self.bands]
        return new

    def modify_signal_length(
        self, start_seconds: float | None, end_seconds: float | None
    ) -> Self:
        """Return a copy of the multiband signal with added silence at the
        beginning or the end of each band. Time samples can also be trimmed
        when using negative time values.

        Parameters
        ----------
        start_seconds : float, None
            Seconds to add or remove from the start. Positive values append
            samples while negative ones remove them. Pass None to avoid any
            modification.
        end_seconds : float, None
            Seconds to add or remove from the end. Positive values append
            samples while negative ones remove them. Pass None to avoid any
            modification.

        Returns
        -------
        Self
            Copy of the multiband signal with new length.

        """
        new = self.copy()
        new.bands = [
            b.modify_signal_length(start_seconds, end_seconds) for b in self.bands
        ]
        return new

    def trim_with_time_selection(
        self,
        start_time_s: float | None,
        end_time_s: float | None,
        inclusive: bool = True,
    ) -> Self:
        """Return a copy of the multiband signal trimmed to a selected time
        window in each band.

        Parameters
        ----------
        start_time_s : float, None
            Start time for the window. Pass None to start the time window
            at the beginning of the signal.
        end_time_s : float, None
            End time for the window. Pass None to place the end of the time
            window at the end of the signal.
        inclusive : bool, optional
            When True, the bounds are inclusive. Default: True.

        Returns
        -------
        Self
            Trimmed copy.

        """
        new = self.copy()
        new.bands = [
            b.trim_with_time_selection(start_time_s, end_time_s, inclusive)
            for b in self.bands
        ]
        return new

    def normalize(
        self,
        norm_dbfs: float,
        peak_normalization: bool = True,
        each_channel: bool = False,
    ) -> Self:
        """Return a copy of the multiband signal normalized to a given dBFS
        value in each band. It either normalizes each channel or each band
        as a whole.

        Parameters
        ----------
        norm_dbfs : float
            Value in dBFS to reach after normalization.
        peak_normalization : bool, optional
            When True, signal is normalized at peak. False uses RMS value.
            Default: True.
        each_channel : bool, optional
            When `True`, each channel on its own is normalized. When
            `False`, the peak or rms value across all channels is regarded.
            Default: `False`.

        Returns
        -------
        Self
            Normalized multiband signal.

        """
        new = self.copy()
        new.bands = [
            b.normalize(norm_dbfs, peak_normalization, each_channel) for b in self.bands
        ]
        return new

    def apply_gain(self, gain_db: float | NDArray[np.float64]) -> Self:
        """Return a copy of the multiband signal with gain applied to each
        band.

        Parameters
        ----------
        gain_db : float, NDArray[np.float64]
            Gain in dB to be applied. If it is an array, it should have as
            many elements as there are channels in the signal.

        Returns
        -------
        Self
            Multiband signal with new gain.

        """
        new = self.copy()
        new.bands = [b.apply_gain(gain_db) for b in self.bands]
        return new

    def detrend(self, polynomial_order: int = 0) -> Self:
        """Return the detrended multiband signal.

        Parameters
        ----------
        polynomial_order : int, optional
            Polynomial order of the fitted polynomial that will be removed
            from time data. 0 is equal to mean removal. Default: 0.

        Returns
        -------
        Self
            Detrended multiband signal.

        """
        new = self.copy()
        new.bands = [b.detrend(polynomial_order) for b in self.bands]
        return new

    def fractional_delay(
        self,
        delay_seconds: float,
        channels: int | ArrayLike | None = None,
        keep_length: bool = False,
        order: int = 30,
        side_lobe_suppression_db: float = 60,
    ) -> Self:
        """Return a copy of the multiband signal with fractional time delay
        applied to each band.

        Parameters
        ----------
        delay_seconds : float
            Delay in seconds.
        channels : int or array-like, optional
            Channels to be delayed. Pass `None` to delay all channels.
            Default: `None`.
        keep_length : bool, optional
            When `True`, the signal retains its original length and loses
            information for the latest samples. Default: `False`.
        order : int, optional
            Order of the sinc filter, higher order yields better results at
            the expense of computation time. Default: 30.
        side_lobe_suppression_db : float, optional
            Side lobe suppression in dB for the Kaiser window. Default: 60.

        Returns
        -------
        Self
            Delayed multiband signal.

        """
        new = self.copy()
        new.bands = [
            b.fractional_delay(
                delay_seconds, channels, keep_length, order, side_lobe_suppression_db
            )
            for b in self.bands
        ]
        return new

    def delay(
        self,
        delay_samples: int,
        channels: int | ArrayLike | None = None,
        keep_length: bool = False,
    ) -> Self:
        """Return a copy of the multiband signal with a time delay applied
        to each band. This method is faster than `fractional_delay` because
        it only applies integer delay by zero-padding.

        Parameters
        ----------
        delay_samples : int
            Delay in samples.
        channels : int or array-like, optional
            Channels to be delayed. Pass `None` to delay all channels.
            Default: `None`.
        keep_length : bool, optional
            When `True`, the signal retains its original length and loses
            information for the latest samples. Default: `False`.

        Returns
        -------
        Self
            Delayed multiband signal.

        """
        new = self.copy()
        new.bands = [b.delay(delay_samples, channels, keep_length) for b in self.bands]
        return new

    def append_signals(
        self,
        others: list[MultiBandSignal],
        allow_padding_trimming: bool = True,
        at_end: bool = True,
    ) -> Self:
        """Return a copy of the multiband signal with the channels of other
        multiband signals appended to each band. If their lengths are not
        the same, trimming or padding can be applied to match this signal's
        length.

        Parameters
        ----------
        others : list[MultiBandSignal]
            Other multiband signals whose channels should be appended.
        allow_padding_trimming : bool, optional
            If the signals do not have the same length, all are trimmed or
            zero-padded to match this signal's length, when this is True.
            Otherwise, an error will be raised if the lengths do not match.
            Default: `True`.
        at_end : bool, optional
            When `True` and `allow_padding_trimming=True`, padding or
            trimming is done at the end of the signals. Otherwise, it is
            done in the beginning. Default: `True`.

        Returns
        -------
        Self
            Multiband signal with all channels.

        """
        from .multibandsignal import MultiBandSignal

        signals = [self] + list(others)
        assert len(signals) > 1, "At least one other signal should be passed"
        for s in signals:
            assert isinstance(s, MultiBandSignal), (
                "All signals must be of type MultiBandSignal"
            )
            assert s.same_sampling_rate == signals[0].same_sampling_rate, (
                "Sampling rates do not match"
            )
            assert s.sampling_rate_hz == signals[0].sampling_rate_hz, (
                "Sampling rates do not match"
            )
            if not allow_padding_trimming:
                assert s.length_samples == signals[0].length_samples, (
                    "Lengths do not match and padding or trimming " + "is not activated"
                )
            assert s.number_of_bands == signals[0].number_of_bands, (
                "Number of bands does not match"
            )
        new_bands = []
        signals_without_first = signals[1:]
        for n in range(signals[0].number_of_bands):
            new_band = signals[0].bands[n].copy()
            for s in signals_without_first:
                new_band = new_band.append_signals(
                    [s.bands[n]], allow_padding_trimming, at_end
                )
            new_bands.append(new_band)
        return cast(
            Self,
            MultiBandSignal(
                new_bands, same_sampling_rate=signals[0].same_sampling_rate
            ),
        )
