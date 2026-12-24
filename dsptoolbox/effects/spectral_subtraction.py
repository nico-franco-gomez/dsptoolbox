"""
Noise reduction by spectral subtraction
"""

from __future__ import annotations

from warnings import warn

import numpy as np
from numpy.typing import NDArray
from scipy.signal.windows import get_window

from ..classes import Signal
from ..helpers.gain_and_level import to_db
from ..helpers.other import _get_next_power_2, _pad_trim
from ..standard._framed_signal_representation import (
    _get_framed_signal,
    _reconstruct_framed_signal,
)
from ..standard.enums import SpectrumMethod, SpectrumScaling, Window, WindowType
from .base import AudioEffect


class SpectralSubtractor(AudioEffect):
    """This class implements a classical spectral subtraction for denoising
    or other purposes that can act adaptively (in adaptive mode) or globally
    (static mode). It is possible to pass either a Signal or a MultiBandSignal
    to denoise in different frequency bands.

    """

    def __init__(
        self,
        adaptive_mode: bool = True,
        threshold_rms_dbfs: float = -40,
        block_length_s: float = 0.1,
        spectrum_to_subtract: NDArray[np.float64] | None = None,
    ) -> None:
        """Constructor for a spectral subtractor denoising effect. More
        parameters can be passed using the method `set_advanced_parameters`.

        Parameters
        ----------
        adaptive_mode : bool, optional
            When `True`, the subtracted spectrum is dynamic and gets updated
            during the signal's passing. Otherwise, the spectrum of the
            noise in the whole signal is computed and applied statically. This
            could be advantageous when the noise in the signal is thought to be
            stationary and the least possible audible distortions are expected.
            In order to separate signal from noise,
            `Signal.activity_detector` is used. Default: `True`.
        threshold_rms_dbfs : float, optional
            Threshold for the RMS value of a signal segment in dBFS that has
            to separates signal from noise. This means, when below the
            threshold, the signal segment is regarded as noise. Default: -40.
        block_length_s : float, optional
            Block length in seconds. The spectral subtraction is done over
            blocks of the signal. The real block length in samples is always
            clipped to the closest power of 2 for efficiency of the FFT.
            Default: 0.1.
        spectrum_to_subtract : NDArray[np.float64], optional
            If a spectrum is passed, it is used as the one to subtract and
            all other parameters are ignored. This should be the result of the
            squared magnitude of the FFT without any scaling in order to avoid
            scaling discrepancies. It should be only the spectrum corresponding
            to the positive frequencies (including 0). Pass `None` to estimate
            the noise from the signal itself. Default: `None`.

        Methods
        -------
        - `set_parameters()`: Basic parameters used.
        - `set_advanced_parameters()`: fine-tuning parameters for both adaptive
          and static mode.
        - `clear_spectrum_to_subtract()`: Go back to estimating the noise
          spectrum from the signal.
        - `apply()`: Apply effect on a given signal.

        """
        super().__init__(description="Spectral Subtraction (Denoiser)")
        self.clear_spectrum_to_subtract()
        self.__set_parameters(
            adaptive_mode,
            threshold_rms_dbfs,
            block_length_s,
            spectrum_to_subtract,
        )
        self.set_advanced_parameters()

    def __set_parameters(
        self,
        adaptive_mode: bool | None,
        threshold_rms_dbfs: float | None,
        block_length_s: float | None,
        spectrum_to_subtract: NDArray[np.float64] | None,
    ) -> None:
        """Internal method to set the parameters for the spectral
        subtraction. `None` leaves each parameter unchanged.

        """
        if adaptive_mode is not None:
            assert type(adaptive_mode) is bool, "Adaptive mode must be of boolean type"
            self.adaptive_mode = adaptive_mode

        if threshold_rms_dbfs is not None:
            assert type(threshold_rms_dbfs) in (
                int,
                float,
            ), "Threshold must be of type int or float"
            if threshold_rms_dbfs >= 0:
                warn("Threshold is positive. This might be a wrong input", stacklevel=2)
            self.threshold_rms_dbfs = threshold_rms_dbfs

        if block_length_s is not None:
            assert type(block_length_s) in (
                int,
                float,
            ), "Block length should be of type int or float"
            self.block_length_s = block_length_s

        if spectrum_to_subtract is not None:
            assert type(spectrum_to_subtract) is np.ndarray, (
                "Spectrum to subtract must be of type numpy.ndarray"
            )
            spectrum_to_subtract = np.squeeze(spectrum_to_subtract)
            assert spectrum_to_subtract.ndim == 1, (
                "Spectrum to subtract could not be broadcasted to a 1D-Array"
            )
            if self.adaptive_mode:
                warn(
                    "A spectrum to subtract was passed but adaptive "
                    + "mode was selected. This is unsupported. Setting "
                    + "adaptive mode to False",
                    stacklevel=2,
                )
                self.adaptive_mode = False
            self.spectrum_to_subtract = spectrum_to_subtract

    def set_advanced_parameters(
        self,
        overlap_percent: int = 50,
        window_type: WindowType = Window.Hann,
        noise_forgetting_factor: float = 0.9,
        subtraction_factor: float = 2,
        subtraction_exponent: float = 2,
        ad_attack_time_ms: float = 0.5,
        ad_release_time_ms: float = 30,
    ) -> None:
        """This allows for setting up the advanced parameters of the spectral
        subtraction.

        Parameters
        ----------
        overlap_percent : int, optional
            Window overlap in percent. Default: 50.
        window_type : WindowType, optional
            Window type to use. Default: Hann.
        noise_forgetting_factor : float, optional
            This factor is used to average the noise spectrum in order to
            reduce distortions at the expense of responsiveness. It should
            be between 0 and 1. The lower this value, the faster the algorithm
            responds to changes in the noise. Default: 0.5.
        subtraction_factor : float, optional
            The subtraction factor defines how strongly noise is subtracted
            from the signal. It can take values larger than one leading to
            a strong noise subtraction with possibly more distortion.
            Default: 2.
        subtraction_exponent : float, optional
            The subtraction exponent defines the exponent to which the spectral
            are scaled during the subtraction. 2 means it is a power
            subtraction and 1 is an amplitude subtraction. Other values are
            also possible. Default: 2.
        ad_attack_time_ms : float, optional
            Attack time in ms for the activity detector (static mode).
            Default: 0.9.
        ad_release_time_ms : float, optional
            Release time for the activity detector (static mode).
            Default: 30.

        Notes
        -----
        Parameters in use according to mode:

            - Adaptive mode:
                - overlap_percent
                - window_type
                - noise_forgetting_factor
                - subtraction_factor
                - subtraction_exponent

            - Static Mode:
                - overlap_percent
                - window_type
                - subtraction_factor
                - subtraction_exponent
                - ad_attack_time_ms
                - ad_release_time_ms

        """
        assert (0 <= overlap_percent) and (100 > overlap_percent), (
            "Overlap should be in [0, 100["
        )
        self.overlap = overlap_percent / 100

        self.window_type = window_type

        assert (0 < noise_forgetting_factor) and (noise_forgetting_factor <= 1), (
            "Noise forgetting factor must be in ]0, 1]"
        )
        self.noise_forgetting_factor = noise_forgetting_factor

        assert subtraction_factor > 0, "The subtraction factor must be positive"
        self.subtraction_factor = subtraction_factor

        assert subtraction_exponent > 0, "Subtraction exponent should be above zero"
        self.subtraction_exponent = subtraction_exponent

        # === Static Mode
        assert ad_attack_time_ms >= 0, (
            "Attack time for activity detector must be 0 or above"
        )
        self.ad_attack_time_ms = ad_attack_time_ms

        assert ad_release_time_ms >= 0, (
            "Release time for activity detector must be 0 or above"
        )
        self.ad_release_time_ms = ad_release_time_ms

    def set_parameters(
        self,
        adaptive_mode: bool | None = None,
        threshold_rms_dbfs: float | None = None,
        block_length_s: float | None = None,
        spectrum_to_subtract: NDArray[np.float64] | None = None,
    ) -> None:
        """Sets the audio effects parameters. Pass `None` to leave the
        previously selected value for each parameter unchanged.

        Parameters
        ----------
        adaptive_mode : bool, optional
            When `True`, the subtracted spectrum is dynamic and gets updated
            during the signal's passing. Otherwise, the spectrum of the
            noise in the whole signal is computed and applied statically. This
            could be advantageous when the noise in the signal is thought to be
            stationary and the least possible audible distortions are expected.
            In order to separate signal from noise,
            `Signal.activity_detector` is used. Default: `True`.
        threshold_rms_dbfs : float, optional
            Threshold for the RMS value of a signal segment in dBFS that has
            to separates signal from noise. This means, when below the
            threshold, the signal segment is regarded as noise. Default: -40.
        block_length_s : float, optional
            Block length in seconds. The spectral subtraction is done over
            blocks of the signal. The real block length in samples is always
            clipped to the closest power of 2 for efficiency of the FFT.
            Default: 0.1.
        spectrum_to_subtract : NDArray[np.float64], optional
            If a spectrum is passed, it is used as the one to subtract and
            all other parameters are ignored. This should be the result of the
            squared magnitude of the FFT without any scaling in order to avoid
            scaling discrepancies. It should be only the spectrum corresponding
            to the positive frequencies (including 0). Use
            `clear_spectrum_to_subtract()` to drop a previously set spectrum.
            Default: `None`.

        """
        self.__set_parameters(
            adaptive_mode,
            threshold_rms_dbfs,
            block_length_s,
            spectrum_to_subtract,
        )
        assert self.adaptive_mode is not None, "None is not a valid value"
        assert self.threshold_rms_dbfs is not None, "None is not a valid value"
        assert self.block_length_s is not None, "None is not a valid value"

    def clear_spectrum_to_subtract(self) -> None:
        """Drop a previously set spectrum, so that the noise is estimated
        from the signal that the effect is applied to.

        """
        self.spectrum_to_subtract = None

    def _compute_window(self, sampling_rate_hz: int) -> None:
        """Internal method to compute the window and step size in samples."""
        self.window_length: int
        if self.spectrum_to_subtract is None:
            self.window_length = _get_next_power_2(
                self.block_length_s * sampling_rate_hz
            )
        else:
            self.window_length = (len(self.spectrum_to_subtract) - 1) * 2
        self.window = get_window(self.window_type.to_scipy_format(), self.window_length)
        self.window = np.clip(
            get_window(self.window_type.to_scipy_format(), self.window_length),
            a_min=1e-6,
            a_max=None,
        )
        self.step_size = int(self.window_length * (1 - self.overlap))

    def _apply_this_effect(self, signal: Signal) -> Signal:
        """Internal method to trigger the effect on a given signal."""
        peak_values = self._get_peak_values(signal.time_data)
        if self.adaptive_mode:
            out = self._apply_adaptive_mode(signal)
        else:
            out = self._apply_offline(signal)
        out.time_data = self._restore_peak_values(out.time_data, peak_values)
        return out

    def _apply_offline(self, signal: Signal) -> Signal:
        """Spectral Subtraction in static mode (offline)."""
        # Lengths according to sampling rate
        self._compute_window(signal.sampling_rate_hz)

        # Pad zeros in beginning and end to avoid window instabilities
        td = signal.time_data
        td = _pad_trim(td, td.shape[0] + len(self.window), in_the_end=True)
        td = _pad_trim(td, td.shape[0] + len(self.window), in_the_end=False)
        original_length = td.shape[0]

        # Frame initial time data
        td_framed = _get_framed_signal(td, len(self.window), self.step_size)

        # Windowed signal
        td_windowed = td_framed * self.window[:, np.newaxis, np.newaxis]
        td_spec = np.fft.rfft(td_windowed, axis=0)

        # Phase
        td_spec_phase = np.angle(td_spec)
        td_spec_power = np.abs(td_spec) ** self.subtraction_exponent

        for n in range(signal.number_of_channels):
            if self.spectrum_to_subtract is None:
                # Obtain noise psd
                _, noise = signal.activity_detector(
                    channel=n,
                    threshold_dbfs=self.threshold_rms_dbfs,
                    attack_time_ms=self.ad_attack_time_ms,
                    release_time_ms=self.ad_release_time_ms,
                )
                noise["noise"] = noise["noise"].set_spectrum_parameters(
                    method=SpectrumMethod.WelchPeriodogram,
                    window_length_samples=len(self.window),
                    overlap_percent=self.overlap * 100,
                    window_type=self.window_type,
                    scaling=SpectrumScaling.FFTBackward,
                )
                _, noise_psd = noise["noise"].get_spectrum()
            else:
                noise_psd = self.spectrum_to_subtract.copy()
            # It is already raised to the power of 2!
            noise_psd = np.abs(noise_psd).squeeze() ** (self.subtraction_exponent / 2)
            for i in range(td_spec.shape[1]):
                temp = np.clip(
                    td_spec_power[:, i, n] - self.subtraction_factor * noise_psd,
                    a_min=0,
                    a_max=None,
                )
                td_framed[:, i, n] = np.fft.irfft(
                    temp ** (1 / self.subtraction_exponent)
                    * np.exp(1j * td_spec_phase[:, i, n])
                )

        # Reconstruct signal from time frames
        new_td = _reconstruct_framed_signal(
            td_framed, self.step_size, self.window, original_length, None
        )

        # Trim back to original length
        new_td = _pad_trim(new_td, new_td.shape[0] - len(self.window), in_the_end=True)
        new_td = _pad_trim(new_td, new_td.shape[0] - len(self.window), in_the_end=False)

        return signal.copy_with_new_time_data(new_td)

    def _apply_adaptive_mode(self, signal: Signal) -> Signal:
        """Spectral Subtraction in adaptive mode."""
        # Lengths and window
        self._compute_window(signal.sampling_rate_hz)

        td = signal.time_data
        td = _pad_trim(td, td.shape[0] + len(self.window), in_the_end=True)
        td = _pad_trim(td, td.shape[0] + len(self.window), in_the_end=False)
        original_length = td.shape[0]

        # Framed signal
        td = _get_framed_signal(td, len(self.window), self.step_size)

        # Get RMS values in dB for each time frame and channel
        td_rms_db = to_db(np.var(td, axis=0), False)

        # Windowed signal
        td_windowed = td * self.window[:, np.newaxis, np.newaxis]
        td_spec = np.fft.rfft(td_windowed, axis=0)

        # Phase
        td_spec_phase = np.angle(td_spec)
        td_spec = np.abs(td_spec)

        # Power spectrum
        td_spec_power = td_spec**self.subtraction_exponent

        # Iterate over frames
        for n in range(signal.number_of_channels):
            # Noise estimate
            noise_psd = np.zeros(len(self.window) // 2 + 1)

            for i in range(td_spec.shape[1]):
                if td_rms_db[i, n] < self.threshold_rms_dbfs:
                    noise_psd = noise_psd * self.noise_forgetting_factor + td_spec[
                        :, i, n
                    ] * (1 - self.noise_forgetting_factor)
                temp = np.clip(
                    td_spec_power[:, i, n]
                    - self.subtraction_factor * noise_psd**self.subtraction_exponent,
                    a_min=0,
                    a_max=None,
                )
                td[:, i, n] = np.fft.irfft(
                    temp ** (1 / self.subtraction_exponent)
                    * np.exp(1j * td_spec_phase[:, i, n])
                )

        # Reconstruct signal from time frames
        new_td = _reconstruct_framed_signal(
            td, self.step_size, self.window, original_length
        )

        # Trim back to original length
        new_td = _pad_trim(new_td, new_td.shape[0] - len(self.window), in_the_end=True)
        new_td = _pad_trim(new_td, new_td.shape[0] - len(self.window), in_the_end=False)

        return signal.copy_with_new_time_data(new_td)
