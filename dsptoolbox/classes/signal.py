"""
Signal class
"""

from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy
from pickle import HIGHEST_PROTOCOL, dump
from typing import Any, Self, cast
from warnings import warn

import numpy as np
import soundfile as sf
from numpy.typing import ArrayLike, NDArray
from scipy.fft import next_fast_len, rfft

from ..helpers.other import (
    _get_path_extension,
    _pad_trim,
)
from ..helpers.smoothing import _fractional_octave_smoothing
from ..helpers.spectrum_utilities import (
    _scale_spectrum,
)
from ..standard._spectral_methods import _csm_fft, _csm_welch, _stft, _welch
from ..standard.enums import (
    SpectrumAverageMethod,
    SpectrumMethod,
    SpectrumScaling,
    Window,
    WindowType,
)
from ..standard.parameters import SpectrogramParameters, SpectrumParameters
from ._multichannel_data import MultichannelData
from ._signal_plots import SignalPlots
from ._signal_processing import SignalProcessing


class Signal(SignalProcessing, SignalPlots, MultichannelData):
    """Class for general signals (time series). Most of the methods and
    supported computations are focused on audio signals, but some features
    might be generalizable to all kinds of time series. It is assumed that
    audio is always represented in floating point type.

    """

    # Only present after a windowing method has set it; `hasattr` is the
    # presence check, so this stays an annotation and creates no attribute
    window: NDArray[np.float64]

    # ======== Constructor and State handler ==================================
    def __init__(
        self,
        path: str | None = None,
        time_data: ArrayLike | None = None,
        sampling_rate_hz: int | None = None,
        constrain_amplitude: bool = False,
        activate_cache: bool = False,
    ) -> None:
        """Signal class that saves time data, channel and sampling rate
        information as well as spectrum, cross-spectral matrix and more.

        Parameters
        ----------
        path : str, optional
            A path to audio files. Reading is done with the soundfile library.
            Wave and Flac audio files are accepted. Default: `None`.
        time_data : array-like, NDArray[np.float64], optional
            Time data of the signal. It is saved as a matrix with the form
            (time samples, channel number). Default: `None`.
        sampling_rate_hz : int, optional
            Sampling rate of the signal in Hz. Default: `None`.
        constrain_amplitude : bool, optional
            When `True`, audio is normalized to 0 dBFS peak level in case that
            there are amplitude values greater than 1. Otherwise, there is no
            normalization and the audio data is not constrained to [-1, 1].
            A warning is always shown when audio gets normalized and the used
            normalization factor is saved as `amplitude_scale_factor`.
            Default: `False`.
        activate_cache : bool, optional
            When True, spectra, CSM and STFT will be cached. They will not
            be computed again if no parameters have changed. Set to False to
            avoid caching altogether. Default: False.

        """
        # Handling amplitude
        self.constrain_amplitude = constrain_amplitude
        self.calibrated_signal = False
        self.activate_cache = activate_cache
        # State tracker
        self.__update_state()
        # Import data
        if path is not None:
            assert time_data is None, (
                "Constructor cannot take a path and " + "a vector at the same time"
            )
            assert sampling_rate_hz is None, (
                "Constructor cannot take a path and a sampling rate at the"
                + " same time"
            )
            time_data, sampling_rate_hz = sf.read(path)
        else:
            assert time_data is not None, (
                "Either a path to an audio file or a time vector has to be " + "passed"
            )
            assert sampling_rate_hz is not None, "A sampling rate should be passed!"
        self.sampling_rate_hz = sampling_rate_hz
        self.time_data = time_data
        self._set_spectrum_parameters()
        self._set_spectrogram_parameters()

    @staticmethod
    def from_file(
        path: str,
        constrain_amplitude: bool = False,
        activate_cache: bool = False,
    ) -> Signal:
        """Create a signal from a path to a wav or flac audio file.

        Parameters
        ----------
        path : str
            Path to file.
        constrain_amplitude : bool, optional
            When `True`, audio is normalized to 0 dBFS peak level in case that
            there are amplitude values greater than 1. Otherwise, there is no
            normalization and the audio data is not constrained to [-1, 1].
            A warning is always shown when audio gets normalized and the used
            normalization factor is saved as `amplitude_scale_factor`.
            Default: `False`.
        activate_cache : bool, optional
            When True, spectra, CSM and STFT will be cached. They will not
            be computed again if no parameters have changed. Set to False to
            avoid caching altogether. Default: False.

        Returns
        -------
        Signal

        """
        return Signal(
            path,
            constrain_amplitude=constrain_amplitude,
            activate_cache=activate_cache,
        )

    @staticmethod
    def from_time_data(
        time_data: NDArray[np.float64],
        sampling_rate_hz: int,
        constrain_amplitude: bool = False,
        activate_cache: bool = False,
    ) -> Signal:
        """Create a signal from an array of PCM samples.

        Parameters
        ----------
        time_data : array-like, NDArray[np.float64]
            Time data of the signal. It is saved as a matrix with the form
            (time samples, channel number).
        sampling_rate_hz : int
            Sampling rate of the signal in Hz.
        constrain_amplitude : bool, optional
            When `True`, audio is normalized to 0 dBFS peak level in case that
            there are amplitude values greater than 1. Otherwise, there is no
            normalization and the audio data is not constrained to [-1, 1].
            A warning is always shown when audio gets normalized and the used
            normalization factor is saved as `amplitude_scale_factor`.
            Default: `False`.
        activate_cache : bool, optional
            When True, spectra, CSM and STFT will be cached. They will not
            be computed again if no parameters have changed. Set to False to
            avoid caching altogether. Default: False.

        Returns
        -------
        Signal

        """
        return Signal(
            None, time_data, sampling_rate_hz, constrain_amplitude, activate_cache
        )

    def __update_state(self) -> None:
        """Internal update of object state. If for instance time data gets
        added, new spectrum, csm or stft has to be computed.

        """
        self.__spectrum_state_update = True
        self.__csm_state_update = True
        self.__spectrogram_state_update = True
        self.__time_vector_update = True

    @property
    def metadata(self) -> dict:
        """Return dictionary with metadata about the signal."""
        info: dict[str, Any] = {}
        info["sampling_rate_hz"] = self.sampling_rate_hz
        info["number_of_channels"] = self.number_of_channels
        info["signal_length_samples"] = self.length_samples
        info["signal_length_seconds"] = self.length_seconds
        info["constrain_amplitude"] = self.constrain_amplitude
        info["amplitude_scale_factor"] = self.amplitude_scale_factor
        info["is_complex_signal"] = self.is_complex_signal
        return info

    @property
    def metadata_str(self) -> str:
        """Generate string with metadata about the signal."""
        metadata = self.metadata
        title = "Signal:"
        txt = title + "\n" + "-" * len(title) + "\n"
        for k in metadata.keys():
            txt += f"""{str(k).replace("_", " ").capitalize()}: {metadata[k]}\n"""
        return txt

    def _generate_time_vector(self) -> None:
        """Internal method to generate a time vector on demand."""
        self.__time_vector_update = False
        self.__time_vector_s = (
            np.arange(len(self.time_data), dtype=np.float64) / self.sampling_rate_hz
        )

    # ======== Properties and setters =========================================
    @property
    def time_data(self) -> NDArray[np.float64]:
        """Get the time domain signal data.

        Returns
        -------
        NDArray[np.float64]
            Time data as a 2D array with shape (time_samples, number_of_channels).
            Real part of the signal. Use `time_data_imaginary` for the imaginary
            part if it exists.

        """
        return self.__time_data

    @time_data.setter
    def time_data(self, new_time_data: ArrayLike) -> None:
        """Set the time data for the signal.

        Parameters
        ----------
        new_time_data : ArrayLike
            Time data as a 1D or 2D array with shape (time_samples, channels).
            If 1D, it is treated as a single-channel signal. If 2D, the array
            is automatically transposed if needed to ensure the dimension with
            more samples is interpreted as time. Complex-valued data is supported
            and will be stored with real and imaginary parts separated.

        Raises
        ------
        AssertionError
            If the array has more than 2 dimensions.

        Notes
        -----
        - Complex-valued input is automatically separated into real and imaginary
          parts and stored internally.
        - If `constrain_amplitude` is True, the signal is automatically normalized
          to 0 dBFS peak level if any amplitude exceeds 1.0. A warning is issued
          when this occurs.
        - When complex data is present, amplitude constraining uses the maximum
          of the peaks from both real and imaginary parts as the normalization
          factor.
        - Setting new time data triggers internal state updates for spectrum,
          cross-spectral matrix, and spectrogram computations.
        - Any existing time window is cleared when new time data is set.

        """
        # Shape of Time Data array
        new_time_data = np.atleast_1d(np.squeeze(new_time_data))
        assert new_time_data.ndim <= 2, (
            f"{new_time_data.ndim} are "
            + "too many dimensions for time data. Dimensions should"
            + " be [time samples, channels]"
        )
        if new_time_data.ndim < 2:
            new_time_data = new_time_data[..., None]

        # Assume always that there are more time samples than channels
        if new_time_data.shape[1] > new_time_data.shape[0]:
            new_time_data = new_time_data.T

        # Handle complex data
        if np.iscomplexobj(new_time_data):
            new_time_data_imag = np.imag(new_time_data)
            new_time_data = np.real(new_time_data)
        else:
            new_time_data_imag = None

        # Normalization
        if self.constrain_amplitude:
            time_data_max: float = float(np.max(np.abs(new_time_data)))
            if new_time_data_imag is not None:
                time_data_max = max(
                    time_data_max, float(np.max(np.abs(new_time_data_imag)))
                )
            if time_data_max > 1.0:
                new_time_data /= time_data_max
                warn(
                    "Signal was over 0 dBFS, normalizing to 0 dBFS "
                    + "peak level was triggered",
                    stacklevel=2,
                )
                # Imaginary part is also scaled by same factor as real part
                if new_time_data_imag is not None:
                    new_time_data_imag /= time_data_max
                self.__amplitude_scale_factor = 1.0 / time_data_max
            else:
                self.__amplitude_scale_factor = 1.0
        else:
            self.__amplitude_scale_factor = 1.0

        # Set time data (real and imaginary)
        self.__time_data = new_time_data
        self.time_data_imaginary = new_time_data_imag
        self.__update_state()

        if hasattr(self, "window"):
            del self.window

    @property
    def amplitude_scale_factor(self) -> float:
        """This is the scaling factor (multiplied) when the amplitude is
        automatically constrained to the range [-1., 1.].

        This factor is computed by checking peak amplitude of the real and
        imaginary parts of the time signal independently. The largest peak
        value is then used as the normalization factor for both.

        """
        return self.__amplitude_scale_factor

    @property
    def sampling_rate_hz(self) -> int:
        """Get the sampling rate in Hz.

        Returns
        -------
        int
            Sampling rate in Hz.

        """
        return self.__sampling_rate_hz

    @sampling_rate_hz.setter
    def sampling_rate_hz(self, new_sampling_rate_hz: int) -> None:
        """Set the sampling rate in Hz.

        Parameters
        ----------
        new_sampling_rate_hz : int
            New sampling rate in Hz. Must be a positive integer.

        Raises
        ------
        AssertionError
            If new_sampling_rate_hz is not an integer.

        Notes
        -----
        Setting a new sampling rate triggers an internal state update.

        """
        assert type(new_sampling_rate_hz) is int, "Sampling rate can only be an integer"
        self.__sampling_rate_hz = new_sampling_rate_hz
        self.__update_state()

    @property
    def length_seconds(self) -> float:
        """Get the duration of the signal in seconds.

        Returns
        -------
        float
            Signal duration in seconds.

        """
        return len(self) / self.sampling_rate_hz

    @property
    def length_samples(self) -> int:
        """Get the number of samples in the signal.

        Returns
        -------
        int
            Number of time samples.

        """
        return len(self)

    @property
    def time_vector_s(self) -> NDArray[np.float64]:
        """Corresponding time vector for the signal."""
        if self.__time_vector_update:
            self._generate_time_vector()
        return self.__time_vector_s

    @property
    def time_data_imaginary(self) -> NDArray[np.float64] | None:
        """Imaginary part of the time data saved as np.float64. It can be None
        meaning that the signal is purely real."""
        if self.__time_data_imaginary is None:
            return None
        return self.__time_data_imaginary

    @time_data_imaginary.setter
    def time_data_imaginary(self, new_imag: NDArray[np.float64] | None) -> None:
        """Set the imaginary part of the time data.

        Parameters
        ----------
        new_imag : NDArray[np.float64] or None
            Imaginary part of the time data. If provided, must have the same
            shape as the real part. Can be None to remove imaginary data.

        Raises
        ------
        AssertionError
            If the shape of new_imag does not match the shape of the real part.

        """
        if new_imag is not None:
            assert new_imag.shape == self.__time_data.shape, (
                "Shape of imaginary part time data does not match"
            )
        self.__time_data_imaginary: NDArray[np.float64] | None = new_imag

    @property
    def is_complex_signal(self) -> bool:
        """When True, this signal contains an imaginary part."""
        return self.time_data_imaginary is not None

    @property
    def constrain_amplitude(self) -> bool:
        """When True, the amplitude of the signal is always constrained to the
        [-1., 1.] range. It will be automatically scaled if it surpasses these
        values so that peak values are either -1. or 1. Use False to avoid
        any amplitude scaling.

        If this is triggered, the scaling factor is also saved in the signal.

        """
        return self.__constrain_amplitude

    @constrain_amplitude.setter
    def constrain_amplitude(self, nca: bool) -> None:
        """Set whether to constrain the signal amplitude to [-1., 1.].

        Parameters
        ----------
        nca : bool
            When True, the signal's amplitude is constrained to the [-1., 1.]
            range with automatic scaling if needed. When False, no amplitude
            scaling is applied.

        Raises
        ------
        AssertionError
            If nca is not a boolean.

        Notes
        -----
        When enabling amplitude constraining, the signal is automatically
        rescaled to fit within the [-1., 1.] range if needed, and the
        scaling factor is saved in the signal.

        """
        assert type(nca) is bool, "constrain_amplitude must be of type boolean"
        self.__constrain_amplitude = nca
        # Restart time data setter for triggering normalization if needed
        if nca and hasattr(self, "time_data"):
            ntd = self.time_data
            self.time_data = ntd

    @property
    def calibrated_signal(self) -> bool:
        """When True, this signal has been (amplitude) calibrated, so that it
        represents sound pressure in Pa."""
        return self.__calibrated_signal

    @calibrated_signal.setter
    def calibrated_signal(self, ncs: bool) -> None:
        """Set whether the signal is (amplitude) calibrated.

        Parameters
        ----------
        ncs : bool
            When True, indicates that this signal has been amplitude calibrated
            and represents sound pressure in Pa. When False, the signal is
            not calibrated.

        Raises
        ------
        AssertionError
            If ncs is not a boolean.

        """
        assert type(ncs) is bool, "calibrated_signal must be of type boolean"
        self.__calibrated_signal = ncs

    def __len__(self) -> int:
        """Length of time signal in samples."""
        return self.time_data.shape[0]

    def __str__(self) -> str:
        """Metadata of the signal."""
        return self.metadata_str

    def __iter__(self) -> Iterator[NDArray[np.float64 | np.complex128]]:
        """Iterate over the channels of the signal. Modifications to the
        samples can be done through these slices."""
        return iter([self.time_data[:, x] for x in range(self.number_of_channels)])

    def _set_spectrum_parameters(
        self,
        method: SpectrumMethod = SpectrumMethod.WelchPeriodogram,
        smoothing: int = 0,
        pad_to_fast_length: bool = True,
        window_length_samples: int = 1024,
        window_type: WindowType = Window.Hann,
        overlap_percent: float = 50,
        detrend: bool = True,
        average: SpectrumAverageMethod = SpectrumAverageMethod.Mean,
        scaling: SpectrumScaling = SpectrumScaling.FFTBackward,
    ) -> None:
        """Set spectrum parameters in place. Private: used by `__init__` and
        internally where a disposable/owned object is already being mutated.
        Public API is `set_spectrum_parameters`.
        """
        self._replace_spectrum_parameters(
            SpectrumParameters(
                method=method,
                smoothing=smoothing,
                pad_to_fast_length=pad_to_fast_length,
                window_length_samples=window_length_samples,
                window_type=window_type,
                overlap_percent=overlap_percent,
                detrend=detrend,
                average=average,
                scaling=scaling,
            )
        )

    @property
    def spectrum_parameters(self) -> SpectrumParameters:
        """The frozen parameter set used by `get_spectrum()`."""
        return self._spectrum_parameters

    @property
    def spectrogram_parameters(self) -> SpectrogramParameters:
        """The frozen parameter set used by `get_spectrogram()`."""
        return self._spectrogram_parameters

    def with_spectrum_parameters(self, parameters: SpectrumParameters) -> Self:
        """Return a copy of the signal with a whole parameter set applied.

        Parameters
        ----------
        parameters : SpectrumParameters
            Parameters for the spectrum computation.

        Returns
        -------
        Self
            Copy with the new parameters.

        """
        new = self.copy()
        new._replace_spectrum_parameters(parameters)
        return new

    def with_spectrogram_parameters(self, parameters: SpectrogramParameters) -> Self:
        """Return a copy of the signal with a whole parameter set applied.

        Parameters
        ----------
        parameters : SpectrogramParameters
            Parameters for the spectrogram computation.

        Returns
        -------
        Self
            Copy with the new parameters.

        """
        new = self.copy()
        new._replace_spectrogram_parameters(parameters)
        return new

    def _replace_spectrum_parameters(self, parameters: SpectrumParameters) -> None:
        """Store new spectrum parameters in place and invalidate the caches
        when they actually changed."""
        if not hasattr(self, "_spectrum_parameters"):
            self._spectrum_parameters = parameters
            self.__spectrum_state_update = True
            return

        if self._spectrum_parameters != parameters:
            self._spectrum_parameters = parameters
            self.__spectrum_state_update = True
            # Also CSM
            self.__csm_state_update = True

    def set_spectrum_parameters(
        self,
        method: SpectrumMethod = SpectrumMethod.WelchPeriodogram,
        smoothing: int = 0,
        pad_to_fast_length: bool = True,
        window_length_samples: int = 1024,
        window_type: WindowType = Window.Hann,
        overlap_percent: float = 50,
        detrend: bool = True,
        average: SpectrumAverageMethod = SpectrumAverageMethod.Mean,
        scaling: SpectrumScaling = SpectrumScaling.FFTBackward,
    ) -> Self:
        """Return a copy of the signal with new parameters set for the
        computation of the spectrum.

        Parameters
        ----------
        method : SpectrumMethod, optional
            Method to use in order to acquire the spectrum. See notes for
            details. Default: WelchPeriodogram.
        smoothing : int, optional
            Smoothing across (`1/smoothing`) octave bands. It will only be
            applied on the spectrum, not on the cross-spectral matrix of
            Welch's method. Smoothes magnitude AND phase (if there is one).
            For accesing the smoothing algorithm, refer to
            `dsptoolbox.tools.fractional_octave_smoothing()`.
            If smoothing is applied here, `Signal.get_spectrum()` returns
            the smoothed spectrum, but plotting ignores this parameter.
            Default: 0 (no smoothing).
        pad_to_fast_length : bool, optional
            When True and `method=FFT`, the spectrum will be zero-padded to
            have a length that is fast for computing the FFT. Default: True.
        window_length_samples : int, optional
            Window size. Default: 1024.
        window_type : WindowType, optional
            Choose type of window. Default: Hann.
        overlap_percent : float, optional
            Overlap in percent. Default: 50.
        detrend : bool, optional
            Detrending (subtracting mean). Default: True.
        average : SpectrumAverageMethod, optional
            Statistic used to average the periodograms. Default: Mean.
        scaling : SpectrumScaling, optional
            Scaling of spectrum. See references for details about scaling.
            Default: FFTBackward.

        Returns
        -------
        Self
            New signal with the new spectrum parameters.

        References
        ----------
        - Heinzel, G., Rüdiger, A., & Schilling, R. (2002). Spectrum and
          spectral density estimation by the Discrete Fourier transform (DFT),
          including a comprehensive list of window functions and some new
          at-top windows.

        Notes
        -----
        - On the SpectrumComputation:
            - FFT should be done for deterministic signals and impulse
              responses.
            - WelchPeriodogram can be applied to stochastic signals and as an
              averaged spectrum for non-stationary signals.

        """
        new = self.copy()
        new._set_spectrum_parameters(
            method=method,
            smoothing=smoothing,
            pad_to_fast_length=pad_to_fast_length,
            window_length_samples=window_length_samples,
            window_type=window_type,
            overlap_percent=overlap_percent,
            detrend=detrend,
            average=average,
            scaling=scaling,
        )
        return new

    @property
    def spectrum_scaling(self) -> SpectrumScaling:
        """Get the spectrum scaling method.

        Returns
        -------
        SpectrumScaling
            The scaling method used for spectrum computation.

        """
        """Selected scaling for the spectrum."""
        return self._spectrum_parameters.scaling

    @spectrum_scaling.setter
    def spectrum_scaling(self, new_scaling: SpectrumScaling) -> None:
        """Set the spectrum scaling method.

        Parameters
        ----------
        new_scaling : SpectrumScaling
            The scaling method to use for spectrum computation.
            See `SpectrumScaling` enum for available options.

        Raises
        ------
        AssertionError
            If new_scaling is not a SpectrumScaling instance.

        Notes
        -----
        Changing the spectrum scaling triggers a state update for both
        the spectrum and the cross-spectral matrix.

        """
        assert isinstance(new_scaling, SpectrumScaling)
        self._spectrum_parameters = self._spectrum_parameters.replace(
            scaling=new_scaling
        )
        self.__spectrum_state_update = True
        self.__csm_state_update = True

    @property
    def spectrum_method(self) -> SpectrumMethod:
        """Get the spectrum computation method.

        Returns
        -------
        SpectrumMethod
            The method used for spectrum computation (e.g., FFT, WelchPeriodogram).

        """
        return self._spectrum_parameters.method

    @spectrum_method.setter
    def spectrum_method(self, new_method: SpectrumMethod) -> None:
        """Set the spectrum computation method.

        Parameters
        ----------
        new_method : SpectrumMethod
            The method to use for spectrum computation.
            See `SpectrumMethod` enum for available options
            (e.g., FFT, WelchPeriodogram).

        Raises
        ------
        AssertionError
            If new_method is not a SpectrumMethod instance.

        Notes
        -----
        Changing the spectrum method triggers a state update for both
        the spectrum and the cross-spectral matrix.

        """
        assert isinstance(new_method, SpectrumMethod)
        self._spectrum_parameters = self._spectrum_parameters.replace(method=new_method)
        self.__spectrum_state_update = True
        self.__csm_state_update = True

    @property
    def spectrum_smoothing(self) -> float:
        """Get the spectrum smoothing parameter in fraction of octaves.

        Returns
        -------
        float
            Smoothing parameter. 0 means no smoothing. Positive values indicate
            smoothing in fractions of octaves.

        """
        return self._spectrum_parameters.smoothing

    @spectrum_smoothing.setter
    def spectrum_smoothing(self, new_smoothing: float) -> None:
        """Set the spectrum smoothing parameter.

        Parameters
        ----------
        new_smoothing : float or int
            Smoothing parameter in fraction of octaves. Determines the width
            of the smoothing window applied to the spectrum. Must be zero or
            positive. Zero (default) means no smoothing.

        Raises
        ------
        AssertionError
            If new_smoothing is negative.

        Notes
        -----
        The smoothing is applied across 1/smoothing octave bands.
        This smoothes both magnitude and phase of the spectrum.

        """
        assert new_smoothing >= 0.0, "Smoothing must be positive or zero"
        self._spectrum_parameters = self._spectrum_parameters.replace(
            smoothing=float(new_smoothing)
        )
        self.__spectrum_state_update = True

    def _set_spectrogram_parameters(
        self,
        window_length_samples: int = 1024,
        window_type: WindowType = Window.Hann,
        overlap_percent: float = 50.0,
        fft_length_samples: int | None = None,
        detrend: bool = False,
        padding: bool = True,
        scaling: SpectrumScaling = SpectrumScaling.FFTBackward,
    ) -> None:
        """Set spectrogram parameters in place. Private: used by `__init__`
        and internally where a disposable/owned object is already being
        mutated. Public API is `set_spectrogram_parameters`.
        """
        self._replace_spectrogram_parameters(
            SpectrogramParameters(
                window_length_samples=window_length_samples,
                window_type=window_type,
                overlap_percent=overlap_percent,
                fft_length_samples=fft_length_samples,
                detrend=detrend,
                padding=padding,
                scaling=scaling,
            )
        )

    def _replace_spectrogram_parameters(
        self, parameters: SpectrogramParameters
    ) -> None:
        """Store new spectrogram parameters in place and invalidate the cache
        when they actually changed."""
        if not hasattr(self, "_spectrogram_parameters"):
            self._spectrogram_parameters = parameters
            self.__spectrogram_state_update = True
            return

        if self._spectrogram_parameters != parameters:
            self._spectrogram_parameters = parameters
            self.__spectrogram_state_update = True

    def set_spectrogram_parameters(
        self,
        window_length_samples: int = 1024,
        window_type: WindowType = Window.Hann,
        overlap_percent: float = 50.0,
        fft_length_samples: int | None = None,
        detrend: bool = False,
        padding: bool = True,
        scaling: SpectrumScaling = SpectrumScaling.FFTBackward,
    ) -> Self:
        """Return a copy of the signal with new parameters set for the
        computation of the spectrogram.

        Parameters
        ----------
        window_length_samples : int, optional
            Window size. Default: 1024.
        window_type : WindowType, optional
            Type of window to use. Default: Hann.
        overlap_percent : float, optional
            Overlap in percent. Default: 50.
        fft_length_samples : int, optional
            Length of the FFT window for each time window. This affects
            the frequency resolution and can also crop the time window. Pass
            `None` to use the window length. Default: `None`.
        detrend : bool, optional
            Detrending (subtracting mean) for each time frame.
            Default: `False`.
        padding : bool, optional
            Padding signal in the beginning and end to center it in order
            to avoid losing energy because of windowing. Default: `True`.
        scaling : SpectrumScaling, optional
            Scaling of spectrum. Default: `FFTBackwards`.

        Returns
        -------
        Self
            New signal with the new spectrogram parameters.

        References
        ----------
        - Heinzel, G., Rüdiger, A., & Schilling, R. (2002). Spectrum and
          spectral density estimation by the Discrete Fourier transform (DFT),
          including a comprehensive list of window functions and some new
          at-top windows.

        """
        new = self.copy()
        new._set_spectrogram_parameters(
            window_length_samples=window_length_samples,
            window_type=window_type,
            overlap_percent=overlap_percent,
            fft_length_samples=fft_length_samples,
            detrend=detrend,
            padding=padding,
            scaling=scaling,
        )
        return new

    # ======== Add, remove and reorder channels ===============================
    def add_channel(
        self,
        path: str | None = None,
        new_time_data: NDArray[np.float64] | None = None,
        sampling_rate_hz: int | None = None,
        allow_padding_trimming: bool = True,
    ) -> Self:
        """Return a copy of the signal with new channels added.

        Parameters
        ----------
        path : str, optional
            Path to the file containing new channel information.
        new_time_data : NDArray[np.float64], optional
            np.array with new channel data.
        sampling_rate_hz : int, optional
            Sampling rate for the new data
        allow_padding_trimming : bool, optional
            Activates padding or trimming at the end of signal in case the
            new data does not match previous data. Default: `True`.

        Returns
        -------
        Self
            New signal with the added channels.

        """
        if path is not None:
            assert new_time_data is None, (
                "Only path or new time data is " + "accepted, not both."
            )
            new_time_data, sampling_rate_hz = sf.read(path)
        else:
            if new_time_data is not None:
                assert path is None, (
                    "Only path or new time data is " + "accepted, not both."
                )
        assert sampling_rate_hz == self.sampling_rate_hz, (
            f"{sampling_rate_hz} does not match {self.sampling_rate_hz} "
            + "as the sampling rate"
        )
        new_time_data = np.asarray(new_time_data)
        if new_time_data.ndim > 2:
            new_time_data = new_time_data.squeeze()
        assert new_time_data.ndim <= 2, (
            f"{new_time_data.ndim} are "
            + "too many dimensions for time data. Dimensions should"
            + " be (time samples, channels)"
        )
        if new_time_data.ndim < 2:
            new_time_data = new_time_data[..., None]
        if new_time_data.shape[1] > new_time_data.shape[0]:
            new_time_data = new_time_data.T

        diff = new_time_data.shape[0] - self.time_data.shape[0]
        if diff != 0:
            txt = "Padding" if diff < 0 else "Trimming"
            if allow_padding_trimming:
                new_time_data = _pad_trim(
                    new_time_data,
                    self.time_data.shape[0],
                    axis=0,
                    in_the_end=True,
                )
                warn(
                    f"{txt} has been performed "
                    + "on the end of the new signal to match original one.",
                    stacklevel=2,
                )
            else:
                raise AttributeError(
                    f"{new_time_data.shape[0]} does not match "
                    + f"{self.time_data.shape[0]}. Activate allow_padding_trimming "
                    + "for allowing this channel to be added"
                )
        return self.copy_with_new_time_data(
            np.concatenate([self.time_data, new_time_data], axis=1)
        )

    def clear_time_window(self) -> Self:
        """Return a copy of the signal with the time window removed, if any."""
        new = self.copy()
        if hasattr(new, "window"):
            del new.window
        return new

    # ======== Getters ========================================================
    def get_spectrum(
        self, force_computation: bool = False
    ) -> tuple[NDArray[np.float64], NDArray[np.complex128 | np.float64]]:
        """Returns spectrum according to the stored parameters.

        Parameters
        ----------
        force_computation : bool, optional
            Forces spectrum computation.

        Returns
        -------
        spectrum_freqs : NDArray[np.float64]
            Frequency vector.
        spectrum : NDArray[np.complex128 | np.float64]
            Spectrum matrix for each channel.

        """
        condition = (
            not hasattr(self, "spectrum")
            or self.__spectrum_state_update
            or force_computation
        )

        if condition:
            if self.spectrum_method == SpectrumMethod.WelchPeriodogram:
                spectrum = _welch(
                    self.time_data,
                    None,
                    self.sampling_rate_hz,
                    self._spectrum_parameters.window_type,
                    self._spectrum_parameters.window_length_samples,
                    self._spectrum_parameters.overlap_percent,
                    self._spectrum_parameters.detrend,
                    self._spectrum_parameters.average,
                    self._spectrum_parameters.scaling,
                )
                fft_length = self._spectrum_parameters.window_length_samples

                # Smoothing of the magnitude, also for the power scalings
                if self._spectrum_parameters.smoothing != 0:
                    amplitude = self.spectrum_scaling.is_amplitude_scaling()
                    spectrum = _fractional_octave_smoothing(
                        spectrum if amplitude else spectrum**0.5,
                        None,
                        self._spectrum_parameters.smoothing,
                        clip_values=True,
                    )
                    if not amplitude:
                        spectrum = spectrum**2
            else:  # FFT
                fft_length = (
                    next_fast_len(self.length_samples, True)
                    if self._spectrum_parameters.pad_to_fast_length
                    else self.length_samples
                )
                # Get spectrum
                spectrum = rfft(
                    self.time_data,
                    axis=0,
                    norm=self.spectrum_scaling.fft_norm(),
                    n=fft_length,
                )

                # Smoothing
                if self._spectrum_parameters.smoothing != 0:
                    # Smoothing the magnitude
                    temp_abs = _fractional_octave_smoothing(
                        np.abs(spectrum),
                        None,
                        self._spectrum_parameters.smoothing,
                        clip_values=True,
                    )
                    # Smoothing the phase is not shift-invariant...
                    temp_phase = _fractional_octave_smoothing(
                        np.unwrap(np.angle(spectrum), axis=0),
                        None,
                        self._spectrum_parameters.smoothing,
                    )
                    spectrum = temp_abs * np.exp(1j * temp_phase)

                # Length of signal for frequency vector and scaling
                if self.spectrum_scaling.has_physical_units():
                    spectrum = _scale_spectrum(
                        spectrum,
                        self.spectrum_scaling,
                        fft_length,
                        self.sampling_rate_hz,
                        None if not hasattr(self, "window") else self.window,
                    )

            freqs = np.fft.rfftfreq(fft_length, 1 / self.sampling_rate_hz)
            if self.activate_cache:
                self.spectrum = [freqs.copy(), spectrum.copy()]
                self.__spectrum_state_update = False
            return freqs, spectrum

        return self.spectrum[0].copy(), self.spectrum[1].copy()

    def get_csm(
        self, force_computation: bool = False
    ) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
        """Get Cross spectral matrix for all channels with the shape
        (frequencies, channels, channels). It uses the parameters stored in
        `set_spectrum_parameters`.

        Parameters
        ----------
        force_computation : bool, optional
            When `True`, computation is forced even if there is cached data.
            Default: `False`.

        Returns
        -------
        f_csm : NDArray[np.float64]
            Frequency vector.
        csm : NDArray[np.float64]
            Cross spectral matrix with shape (frequency, channels, channels).

        Notes
        -----
        - The matrix always contains squared quantities. For the amplitude
          scalings, the square of their factor is used, e.g.,
          `AmplitudeSpectrum` gives the same matrix as `PowerSpectrum`.

        """
        assert self.number_of_channels > 1, (
            "Cross spectral matrix can only be computed when at least two "
            + "channels are available"
        )
        condition = (
            not hasattr(self, "csm") or force_computation or self.__csm_state_update
        )

        if condition:
            if self.spectrum_method == SpectrumMethod.WelchPeriodogram:
                f, csm = _csm_welch(
                    self.time_data,
                    self.sampling_rate_hz,
                    self._spectrum_parameters.window_length_samples,
                    self._spectrum_parameters.window_type,
                    self._spectrum_parameters.overlap_percent,
                    self._spectrum_parameters.detrend,
                    self._spectrum_parameters.average,
                    self._spectrum_parameters.scaling,
                )
            else:
                # Ensure a complex type of scaling during computation of
                # spectrum
                old_scaling = self.spectrum_scaling
                self.spectrum_scaling = SpectrumScaling.FFTBackward

                f, sp = self.get_spectrum()
                csm = _csm_fft(
                    sp,
                    old_scaling,
                    self.window if hasattr(self, "window") else None,
                    (
                        next_fast_len(self.length_samples, True)
                        if self._spectrum_parameters.pad_to_fast_length
                        else self.length_samples
                    ),
                    self.sampling_rate_hz,
                )
                self.spectrum_scaling = old_scaling
            if self.activate_cache:
                self.csm = [f.copy(), csm.copy()]
                self.__csm_state_update = False
            return f, csm
        return self.csm[0].copy(), self.csm[1].copy()

    def get_spectrogram(
        self, force_computation: bool = False
    ) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.complex128]]:
        """Returns a matrix containing the STFT of a specific channel.

        Parameters
        ----------
        force_computation : bool, optional
            Forces new computation of the STFT. Default: False.

        Returns
        -------
        t_s : NDArray[np.float64]
            Time vector.
        f_hz : NDArray[np.float64]
            Frequency vector.
        spectrogram : NDArray[np.complex128]
            Complex spectrogram with shape (frequency, time, channel).

        """
        condition = (
            not hasattr(self, "spectrogram")
            or force_computation
            or self.__spectrogram_state_update
        )

        if condition:
            spectrogram = _stft(
                self.time_data,
                self.sampling_rate_hz,
                self._spectrogram_parameters.window_length_samples,
                self._spectrogram_parameters.window_type,
                self._spectrogram_parameters.overlap_percent,
                self._spectrogram_parameters.fft_length_samples,
                self._spectrogram_parameters.detrend,
                self._spectrogram_parameters.padding,
                self._spectrogram_parameters.scaling,
            )
            if self.activate_cache:
                self.spectrogram = deepcopy(spectrogram)
                self.__spectrogram_state_update = False
            return spectrogram[0], spectrogram[1], spectrogram[2]

        return (
            self.spectrogram[0].copy(),
            self.spectrogram[1].copy(),
            self.spectrogram[2].copy(),
        )

    # ======== Plots ==========================================================

    # ======== Saving and copy ================================================
    def save_signal(self, path: str, bit_depth: int = 32) -> Self:
        """Saves the Signal object as wav, flac or pickle. The saving format
        is inferred from the file extension in `path`.

        Parameters
        ----------
        path : str
            Path for the signal to be saved. Its extension (`'.wav'`,
            `'.flac'` or `'.pkl'`) determines the saving format.
        bit_depth : int, optional
            Bit depth when saving a signal in `'wav'` or `'flac'` format.
            Only 16, 24, 32 and 64 are valid. 32 and 64 are only valid for
            `'wav'`. Default: 32.

        """
        extension = _get_path_extension(path)
        if extension in ("wav", "flac"):
            if bit_depth == 32:
                subtype = "FLOAT"
            elif bit_depth == 64:
                subtype = "DOUBLE"
            elif bit_depth == 24:
                subtype = "PCM_24"
            elif bit_depth == 16:
                subtype = "PCM_16"
            else:
                raise ValueError(
                    "Selected bit depth is not valid. " + "Use either 16, 24, 32 or 64"
                )
            sf.write(path, self.time_data, self.sampling_rate_hz, subtype=subtype)
        elif extension == "pkl":
            with open(path, "wb") as data_file:
                dump(self, data_file, HIGHEST_PROTOCOL)
        else:
            raise ValueError(
                f"'{extension}' is not a supported saving format. Use a path "
                "ending in .wav, .flac or .pkl"
            )
        return self

    def copy(self) -> Self:
        """Returns a copy of the object.

        Returns
        -------
        Self
            Copy of Signal.

        """
        return deepcopy(self)

    # ======== Multichannel Data Base Class Implementation ====================
    def _get_data(self) -> NDArray[np.float64 | np.complex128]:
        """Get the time data for multichannel operations."""
        imaginary = self.time_data_imaginary
        return self.time_data if imaginary is None else self.time_data + 1j * imaginary

    def _set_data(self, data: NDArray[np.float64 | np.complex128]) -> None:
        """Set the time data for multichannel operations."""
        self.time_data = data

    def _create_copy_with_new_data(
        self, data: NDArray[np.float64 | np.complex128]
    ) -> Self:
        """Create a copy with new time data."""
        return self.copy_with_new_time_data(data)

    def _update_state(self) -> None:
        """Update internal state after data modification."""
        self.__update_state()

    def copy_with_new_time_data(self, new_time_data: ArrayLike) -> Self:
        """Copy all attributes of the signal but with new time data.

        Parameters
        ----------
        new_time_data : ArrayLike
            New valid time data.

        Returns
        -------
        Self
            Signal of the same type with new time data.

        Notes
        -----
        - This signal object will own the time data alone, so when passing an
          array, it is checked whether its memory belongs to another array or
          not. If so, a copy is made.

        """
        # Copy if the underlying memory belongs to another array
        if isinstance(new_time_data, np.ndarray):
            new_time_data = (
                new_time_data if new_time_data.base is None else new_time_data.copy()
            )
        new_signal = cast(
            Self,
            type(self).from_time_data(
                new_time_data, self.sampling_rate_hz, self.constrain_amplitude
            ),
        )
        new_signal.calibrated_signal = self.calibrated_signal
        new_signal.activate_cache = self.activate_cache
        new_signal._spectrum_parameters = deepcopy(self._spectrum_parameters)
        new_signal._spectrogram_parameters = deepcopy(self._spectrogram_parameters)
        return new_signal

    # ======== Transforms (returning a new Signal) ============================

    def show_info(self) -> Self:
        """Prints all the signal information to the console."""
        print(self.metadata_str)
        return self
