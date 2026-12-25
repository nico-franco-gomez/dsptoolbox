"""
Distortion
"""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray

from ..classes import Signal
from ..helpers.gain_and_level import _inverse_level
from .base import AudioEffect
from .enums import DistortionType


def _arctan_distortion(
    inp: NDArray[np.float64], distortion_level_db: float, offset_db: float
) -> NDArray[np.float64]:
    """Applies arctan distortion."""
    offset_linear = 10 ** (offset_db / 20)
    distortion_level_linear = 10 ** (distortion_level_db / 20)
    normalized = inp * _inverse_level(np.max(np.abs(inp), axis=0))
    return np.arctan(normalized * distortion_level_linear + offset_linear) * (2 / np.pi)


def _hard_clip_distortion(
    inp: NDArray[np.float64], distortion_level_db: float, offset_db: float
) -> NDArray[np.float64]:
    """Applies hard clipping distortion."""
    offset_linear = 10 ** (offset_db / 20)
    distortion_level_linear = 10 ** (distortion_level_db / 20)
    normalized = inp * _inverse_level(np.max(np.abs(inp), axis=0))
    return np.clip(
        normalized * distortion_level_linear + offset_linear, a_min=-1, a_max=1
    )


def _soft_clip_distortion(
    inp: NDArray[np.float64], distortion_level_db: float, offset_db: float
) -> NDArray[np.float64]:
    """Applies non-linear cubic distortion. The cubic function has its maximum
    at 1: the input is limited there, so that it saturates instead of folding
    back."""
    offset_linear = 10 ** (offset_db / 20)
    distortion_level_linear = 10 ** (distortion_level_db / 20)
    normalized = inp * _inverse_level(np.max(np.abs(inp), axis=0)) * (2 / 3)
    normalized += offset_linear
    normalized *= distortion_level_linear
    normalized = np.clip(normalized, a_min=-1, a_max=1)
    return normalized - normalized**3 / 3


def _clean_signal(
    inp: NDArray[np.float64], distortion_level_db: float, offset_db: float
) -> NDArray[np.float64]:
    """Returns the unchanged clean signal."""
    return inp


class Distortion(AudioEffect):
    """This implements a basic distortion effect that can be expanded by the
    user by passing a non-linear functions that can be applied to the waveform.
    Multiple distortions can be linearly combined.

    """

    def __init__(
        self,
        distortion_level: float = 20,
        post_gain_db: float = 0,
        type_of_distortion: DistortionType = DistortionType.Arctan,
    ) -> None:
        """This effect adds non-linear distortion to an audio signal by
        clipping its waveform according to some specific function and
        parameters. Use `set_advanced_parameters` for more control.

        Parameters
        ----------
        distortion_level : float, optional
            This parameter defines the amount of distortion in the signal.
            Depending on the type of distortion, its usable range is between
            0 and 50, though any value can be passed, even below 0.
            Default: 20.
        post_gain_db : float, optional
            This is an additional gain stage in dB after the distortion has
            been applied. Default: 0.
        type_of_distortion : DistortionType, optional
            This sets the type of non-linear distortion to be applied. Default:
            Arctan.

        References
        ----------
        - The distortion functions implemented here are partly taken from
          https://www.dsprelated.com/freebooks/pasp/Nonlinear_Distortion.html.

        Notes
        -----
        - The distortion_level is scale-invariant, meaning that the signal is
          always normalized to peak value before applying distortion. If it was
          not the case, the effect would largely depend on both the distortion
          level and the input gain.

        """
        super().__init__("Distortion")
        self.set_advanced_parameters(
            type_of_distortion=type_of_distortion,
            distortion_levels_db=distortion_level,
            post_gain_db=post_gain_db,
        )

    def set_advanced_parameters(
        self,
        type_of_distortion: (
            DistortionType | list[DistortionType]
        ) = DistortionType.Arctan,
        distortion_levels_db: float | NDArray[np.float64] = 20.0,
        mix_percent: float | NDArray[np.float64] = 100.0,
        offset_db: float | NDArray[np.float64] = -np.inf,
        post_gain_db: float = 0,
    ) -> None:
        r"""This sets the parameters of the distortion. Multiple
        non-linear distortions can be combined with the clean signal and among
        each other. In that case, `distortion_levels`, `mix_percent` and
        `offset_db` must be arrays. Furthermore, the original peak levels of
        each channel in the signal are kept after applying the distortion.

        Parameters
        ----------
        type_of_distortion : DistortionType, list[DistortionType], optional
            Type of distortion to be applied. If it is a single DistortionType,
            it is applied to the signal and mixed with the clean signal
            according to the mixed parameter. If a list is passed, each entry
            must be either a string corresponding to the supported modes.
            Default: Arctan.
        distortion_levels_db : NDArray[np.float64], optional
            This defines how strong the distortion effect is applied. It can
            vary according to the non-linear function. Usually, a range
            between 0 and 50 should be reasonable, though any value is
            possible. If multiple types of distortion are being used, this
            should be an array corresponding to each distortion. Default: 20.
        mix_percent : NDArray[np.float64], optional
            This defines how much of each distortion is used in the final
            mix. If `type_of_distortion` is only one string or callable,
            mix_percent is its amount in the final mix with the clean signal.
            This means that 100 leads to only using the distorted signal while
            40 leads to 40% distorted, 60% clean. If multiple types of
            distortion are being used, this should be an array corresponding
            to each distortion and its sum must be 100. Default: 100.
        offset_db : NDArray[np.float64], optional
            This offset corresponds to the offset shown in [1]. It must be a
            value between -np.inf and 0. The bigger this value, the more even
            harmonics are caused by the distortion. Pass -np.inf to avoid any
            offset If multiple types of distortion are being used, this should
            be an array corresponding to each distortion. Default: `-np.inf`.
        post_gain_db : float, optional
            This is an additional gain stage in dB after the distortion has
            been applied. Peak values of the original clean signal are always
            maintained after distortion. Default: 0.

        Returns
        -------
        distorted_signal : `Signal`
            Distorted signal.

        References
        ----------
        - [1]: https://tinyurl.com/Non-linear-distortions.

        """
        # Assert ranges
        mix_percent = np.atleast_1d(mix_percent)
        assert np.all(mix_percent <= 100), (
            "No value of mix_percent can be greater than 100"
        )

        # Set distortions to use
        self.__select_distortions(type_of_distortion)
        n = len(self.__distortion_funcs)

        # Rearrange the other
        self.mix = mix_percent / 100
        self.distortion_levels = np.atleast_1d(distortion_levels_db)
        self.offset_db = np.atleast_1d(offset_db)

        # Add extra 'clean' stage if only one distortion type is passed
        if n == 1:
            self.__distortion_funcs.append(_clean_signal)
            self.mix = np.append(self.mix, 1 - self.mix[0])
            self.distortion_levels = np.append(self.distortion_levels, 0)
            self.offset_db = np.append(self.offset_db, -np.inf)
            n += 1

        # Check that all parameters have right lengths
        assert n == len(self.mix), "Length of mix_percent does not match distortions"
        assert np.isclose(np.sum(self.mix), 1), "mix_percent does not sum up to 100"
        assert n == len(self.distortion_levels), (
            "Length of distortion_levels does not match distortions"
        )
        assert n == len(self.offset_db), (
            "Length of offset_db does not match distortions"
        )

        self.post_gain_db = post_gain_db

    def __select_distortions(
        self, type_of_distortion: DistortionType | list[DistortionType]
    ) -> None:
        """This sets `self.__distortion_funcs` which is a list containing the
        callables corresponding to the selected distortion functions.

        """
        distortions = (
            type_of_distortion
            if isinstance(type_of_distortion, list)
            else [type_of_distortion]
        )

        self.__distortion_funcs = []
        for dist in distortions:
            match dist:
                case DistortionType.Arctan:
                    self.__distortion_funcs.append(_arctan_distortion)
                case DistortionType.HardClip:
                    self.__distortion_funcs.append(_hard_clip_distortion)
                case DistortionType.SoftClip:
                    self.__distortion_funcs.append(_soft_clip_distortion)
                case DistortionType.NoDistortion:
                    self.__distortion_funcs.append(_clean_signal)
                case _:
                    raise ValueError("The type of distortion is not implemented.")

    def _apply_this_effect(self, signal: Signal) -> Signal:
        """Internal method which applies distortion to the passed signal.

        Parameters
        ----------
        signal : `Signal`
            Signal to apply distortion to.

        Returns
        -------
        distorted_signal : `Signal`
            Distorted signal.

        """
        td = signal.time_data
        peak_values = self._get_peak_values(td)

        new_td = np.zeros_like(td)
        for i in range(len(self.__distortion_funcs)):
            if self.mix[i] == 0.0:
                continue
            # Mix at the same peak level, whatever the distortion does to it
            new_td += self.mix[i] * self._restore_peak_values(
                self.__distortion_funcs[i](
                    td, self.distortion_levels[i], self.offset_db[i]
                ),
                peak_values,
            )
        new_td = self._restore_peak_values(new_td, peak_values)

        new_td = self._add_gain_in_db(new_td, self.post_gain_db)

        return signal.copy_with_new_time_data(new_td)
