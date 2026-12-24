"""
Plots of a signal
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from numpy.typing import NDArray
from scipy.signal import oaconvolve

from ..helpers.gain_and_level import to_db
from ..helpers.latency import _apply_ir_latency_removal_to_phase
from ..helpers.other import find_nearest_points_index_in_vector
from ..helpers.smoothing import _fractional_octave_smoothing
from ..helpers.spectrum_utilities import _get_normalized_spectrum, _wrap_phase
from ..plots import general_matrix_plot, general_plot, general_subplots_line
from ..standard._standard_backend import _group_delay_direct
from ..standard.enums import (
    IrLatencyRemoval,
    IrLatencyRemovalType,
    MagnitudeNormalization,
    SpectrumAverageMethod,
    SpectrumMethod,
    SpectrumScaling,
    Window,
    WindowType,
)
from ..standard.parameters import SpectrogramParameters, SpectrumParameters
from ._multichannel_data import MultichannelData
from .plots import _csm_plot

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure

# Dynamic range used when converting a momentary level to dB, so that silence
# does not become -inf
CLIPPING_RANGE_DB = 500.0


class SignalPlots(MultichannelData):
    """Plots of `Signal`."""

    if TYPE_CHECKING:  # what the class provides

        def get_spectrum(
            self, force_computation: bool = False
        ) -> tuple[NDArray[np.float64], NDArray[np.complex128 | np.float64]]: ...
        def get_csm(
            self, force_computation: bool = False
        ) -> tuple[NDArray[np.float64], NDArray[np.float64]]: ...
        def get_spectrogram(
            self, force_computation: bool = False
        ) -> tuple[
            NDArray[np.float64], NDArray[np.float64], NDArray[np.complex128]
        ]: ...
        @property
        def is_complex_signal(self) -> bool: ...

        sampling_rate_hz: int
        spectrum_method: SpectrumMethod
        spectrum_scaling: SpectrumScaling
        spectrum_smoothing: float
        time_data: NDArray[np.float64]
        time_data_imaginary: NDArray[np.float64] | None

        @property
        def time_vector_s(self) -> NDArray[np.float64]: ...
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
        ) -> None: ...

        calibrated_signal: bool
        _spectrum_parameters: SpectrumParameters
        _spectrogram_parameters: SpectrogramParameters

    def plot_magnitude(
        self,
        range_hz: tuple[float, float] | None = (20.0, 20e3),
        normalize: MagnitudeNormalization = MagnitudeNormalization.NoNormalization,
        range_db: tuple[float, float] | None = None,
        smoothing: int = 0,
        show_info_box: bool = False,
        ax: Axes | None = None,
    ) -> tuple[Figure, Axes]:
        """Plots magnitude spectrum.
        Change parameters of spectrum with set_spectrum_parameters.

        Parameters
        ----------
        range_hz : array-like with length 2, None, optional
            Range for which to plot the magnitude response. Use None to avoid
            setting any specific range. Default: [20, 20000].
        normalize : MagnitudeNormalization, optional
            Mode for normalization. Default: NoNormalization.
        range_db : array-like with length 2, optional
            Range in dB for which to plot the magnitude response.
            Default: `None`.
        smoothing : int, optional
            Smoothing across the (1/smoothing) octave band. It only applies to
            the plot data and not to `get_spectrum()`. Default: 0 (no
            smoothing).
        show_info_box : bool, optional
            Plots a info box regarding spectrum parameters and plot parameters.
            If it is str, it overwrites the standard message.
            Default: `False`.

        ax : `matplotlib.axes.Axes`, None, optional
            Axes to draw on, so that several plots can share one axis. A new
            figure is created when None. Default: None.

        Returns
        -------
        fig : `matplotlib.figure.Figure`
            Figure.
        ax : `matplotlib.axes.Axes`
            Axes.

        Notes
        -----
        - Smoothing is only applied on the plot data.
        - In case the signal has been calibrated and the time data is given in
          Pascal, the plotted values in dB will be scaled by p0=(20e-6 Pa)**2
          when no normalization is active.

        """
        # Handle smoothing
        prior_smoothing = self._spectrum_parameters.smoothing
        self.spectrum_smoothing = 0

        # Get spectrum
        f, sp = self.get_spectrum()

        self.spectrum_smoothing = prior_smoothing

        f, mag_db = _get_normalized_spectrum(
            f=f,
            spectra=sp,
            is_amplitude_scaling=self.spectrum_scaling.is_amplitude_scaling(),
            f_range_hz=range_hz,
            normalize=normalize,
            smoothing=smoothing,
            phase=False,
            calibrated_data=self.calibrated_signal,
        )

        if show_info_box:
            txt = "Info"
            txt += f"""\nMode: {self._spectrum_parameters.method}"""
            if range_hz is not None:
                txt += f"\nRange: [{range_hz[0]}, {range_hz[1]}]"
            txt += f"\nNormalized: {normalize}"
            txt += f"""\nSmoothing: {smoothing}"""
        else:
            txt = None

        match normalize:
            case MagnitudeNormalization.NoNormalization:
                y_extra = "" if self.calibrated_signal else "FS"
            case MagnitudeNormalization.OneKhz:
                y_extra = " (normalized @ 1 kHz)"
            case MagnitudeNormalization.OneKhzFirstChannel:
                y_extra = " (normalized @ 1 kHz for first channel)"
            case MagnitudeNormalization.Max:
                y_extra = " (normalized @ peak)"
            case MagnitudeNormalization.MaxFirstChannel:
                y_extra = " (normalized @ peak for first channel)"
            case MagnitudeNormalization.Energy:
                y_extra = " (normalized with average energy)"
            case MagnitudeNormalization.EnergyFirstChannel:
                y_extra = " (normalized with average energy of first channel)"
            case _:
                raise ValueError("No valid normalization")

        fig, ax = general_plot(
            f,
            mag_db,
            range_hz,
            ylabel="Magnitude / dB" + y_extra,
            info_box=txt,
            labels=[f"Channel {n}" for n in range(self.number_of_channels)],
            range_y=range_db,
            ax=ax,
        )
        return fig, ax

    def plot_time(
        self,
        ax: list[Axes] | None = None,
    ) -> tuple[Figure, list[Axes]]:
        """Plots time signals.

        ax : list of `matplotlib.axes.Axes`, None, optional
            Axes to draw on, one per channel. New ones are created when None.
            Default: None.

        Returns
        -------
        fig : `matplotlib.figure.Figure`
            Figure.
        ax : list of `matplotlib.axes.Axes`
            Axes.

        """
        fig, ax = general_subplots_line(
            self.time_vector_s,
            self.time_data,
            sharex=True,
            ylabels=[f"Channel {n}" for n in range(self.number_of_channels)],
            xlabels="Time / s",
            ax=ax,
        )

        imaginary = self.time_data_imaginary
        for n in range(self.number_of_channels):
            mx = np.max(np.abs(self.time_data[:, n])) * 1.1
            if imaginary is not None:
                ax[n].plot(
                    self.time_vector_s,
                    imaginary[:, n],
                    alpha=0.9,
                    linestyle="dotted",
                )
            ax[n].set_ylim((-mx, mx))
        return fig, ax

    def plot_spl(
        self,
        normalize_at_peak: bool = False,
        dynamic_range_db: float | None = 100.0,
        window_length_s: float = 0.0,
        ax: list[Axes] | None = None,
    ) -> tuple[Figure, list[Axes]]:
        """Plots the momentary sound pressure level (dB or dBFS) of each
        channel. If the signal is calibrated and not normalized at peak, the
        values correspond to dB, otherwise they are dBFS.

        Parameters
        ----------
        normalize_at_peak : bool, optional
            When `True`, each channel gets normalize by its peak value.
            Default: `False`.
        dynamic_range_db : float, optional
            This is the range in dB used for plotting. Each plot will be in the
            range [peak + 1 - dynamic_range_db, peak + 1]. Pass `None` to avoid
            setting any range. Default: 100.
        window_length_s : float, optional
            When different than 0, a moving average along the time axis is done
            with the given length. Default: 0.

        ax : list of `matplotlib.axes.Axes`, None, optional
            Axes to draw on, one per channel. New ones are created when None.
            Default: None.

        Returns
        -------
        fig : `matplotlib.figure.Figure`
            Figure.
        ax : list of `matplotlib.axes.Axes`
            Axes.

        Notes
        -----
        - All values are clipped to at most 500 dB below the peak.
        - If it is an analytic signal and normalization is applied, the peak
          value of the real part is used as the normalization factor.
        - If the time window is not 0, effects at the edges of the signal might
          be present due to zero-padding.

        """
        td_squared = self.time_data**2

        if window_length_s > 0:
            window = np.ones((int(window_length_s * self.sampling_rate_hz + 0.5), 1))
            window /= len(window)
            td_squared = oaconvolve(td_squared, window, mode="same", axes=0)

        imaginary = self.time_data_imaginary
        if imaginary is not None:
            td_squared_imaginary = imaginary**2.0
            if window_length_s > 0:
                td_squared_imaginary = oaconvolve(
                    td_squared_imaginary, window, mode="same", axes=0
                )
            complex_etc = to_db(td_squared_imaginary, False, CLIPPING_RANGE_DB)

        etc = to_db(td_squared, False, CLIPPING_RANGE_DB)
        peak_values = np.max(etc, axis=0)

        if normalize_at_peak:
            etc -= peak_values
            if self.is_complex_signal:
                complex_etc -= peak_values

        db_type = "dBFS"
        if self.calibrated_signal and not normalize_at_peak:
            # Convert to dB
            factor = 20 * np.log10(2e-5)
            etc -= factor
            peak_values -= factor
            db_type = "dB"
            if self.is_complex_signal:
                complex_etc -= factor

        fig, ax = general_subplots_line(
            self.time_vector_s,
            etc,
            sharex=True,
            ylabels=[
                f"Channel {n} / {db_type}" for n in range(self.number_of_channels)
            ],
            xlabels="Time / s",
            ax=ax,
        )

        add_to_peak = 1  # Add 1 dB for better plotting
        max_values = (
            peak_values + add_to_peak
            if not normalize_at_peak
            else np.ones(self.number_of_channels)
        )

        for n in range(self.number_of_channels):
            if self.is_complex_signal:
                ax[n].plot(self.time_vector_s, complex_etc[:, n], alpha=0.75)
            if dynamic_range_db is not None:
                ax[n].set_ylim(
                    (
                        float(max_values[n] - np.abs(dynamic_range_db)),
                        float(max_values[n]),
                    )
                )
        return fig, ax

    def plot_group_delay(
        self,
        range_hz: tuple[float, float] | None = (20.0, 20e3),
        smoothing: int = 0,
        remove_ir_latency: IrLatencyRemovalType = IrLatencyRemoval.NoRemoval,
        ax: Axes | None = None,
    ) -> tuple[Figure, Axes]:
        """Plots group delay of each channel.

        Parameters
        ----------
        range_hz : array-like with length 2, None, optional
            Range of frequencies for which to show group delay. Pass None to
            avoid any specific range. Default: [20, 20e3].
        smoothing : int, optional
            When different than 0, smoothing is applied to the group delay
            along the (1/smoothing) octave band. This only affects the values
            in the plot. Default: 0.
        remove_ir_latency : IrLatencyRemoval, optional
            If the signal is an impulse response, the delay of the impulse can
            be removed. The delay is either estimated from the minimum-phase
            equivalent or from the peak in the time signal, or passed
            explicitly with `IrLatencyRemoval.Custom.with_delay_samples()`.
            Default: NoRemoval.

        ax : `matplotlib.axes.Axes`, None, optional
            Axes to draw on, so that several plots can share one axis. A new
            figure is created when None. Default: None.

        Returns
        -------
        fig : `matplotlib.figure.Figure`
            Figure.
        ax : `matplotlib.axes.Axes`
            Axes.

        """
        # Handle spectrum parameters
        prior_spectrum_parameters = self._spectrum_parameters
        self._set_spectrum_parameters(
            SpectrumMethod.FFT,
            scaling=SpectrumScaling.FFTBackward,
            smoothing=0,
        )
        f, sp = self.get_spectrum()
        self._spectrum_parameters = prior_spectrum_parameters

        ph = np.angle(sp)

        ph = _apply_ir_latency_removal_to_phase(
            remove_ir_latency, f, ph, self.time_data, self.sampling_rate_hz
        )

        gd = _group_delay_direct(ph, f[1] - f[0])

        if smoothing != 0:
            gd = _fractional_octave_smoothing(gd, None, smoothing)

        if range_hz is not None:
            inds = find_nearest_points_index_in_vector(range_hz, f)
            f = f[inds[0] : inds[1]]
            gd = gd[inds[0] : inds[1], ...]

        fig, ax = general_plot(
            f,
            gd * 1e3,
            range_hz,
            labels=[f"Channel {n}" for n in range(self.number_of_channels)],
            ylabel="Group delay / ms",
            ax=ax,
        )
        return fig, ax

    def plot_spectrogram(
        self,
        channel_number: int = 0,
        log_freqs: bool = True,
        dynamic_range_db: float = 50,
        ax: Axes | None = None,
    ) -> tuple[Figure, Axes]:
        """Plots STFT matrix of the given channel.

        Parameters
        ----------
        channel_number : int, optional
            Selected channel to plot spectrogram. Default: 0 (first).
        log_freqs : bool, optional
            When `True`, frequency axis is plotted logarithmically.
            Default: `True`.
        dynamic_range_db : float, optional
            This sets the dynamic range to show for the spectrogram. The
            plotted colormap goes from the maximum down to maximum minus
            dynamic range. For example, dynamic_range_db=50 plots for a peak
            value of 30 dB the colormap of the spectrogram between
            [30, -20] dB. Default: 50.

        ax : `matplotlib.axes.Axes`, None, optional
            Axes to draw on, so that several plots can share one axis. A new
            figure is created when None. Default: None.

        Returns
        -------
        fig : `matplotlib.figure.Figure`
            Figure.
        ax : `matplotlib.axes.Axes`
            Axes.

        """
        # Get whole spectrogram
        t, f, stft = self.get_spectrogram()

        # Select channel
        stft = stft[:, :, channel_number]

        # Start above DC, otherwise the logarithmic frequency axis has no lower
        # bound
        start_index = max(int(find_nearest_points_index_in_vector(20.0, f)[0]), 1)
        f = f[start_index:]
        stft = stft[start_index:, :]

        zlabel = "dBFS"
        stft_db = to_db(
            stft,
            self._spectrogram_parameters.scaling.is_amplitude_scaling(),
        )

        if self.calibrated_signal:
            stft_db -= 20 * np.log10(2e-5)
            zlabel = "dB(SPL)"

        stft_db = np.nan_to_num(stft_db, nan=np.min(stft_db))
        fig, ax = general_matrix_plot(
            matrix=stft_db,
            range_x=(t[0], t[-1]),
            range_y=(f[0], f[-1]),
            range_z=np.abs(dynamic_range_db),
            xlabel="Time / s",
            ylabel="Frequency / Hz",
            zlabel=zlabel,
            xlog=False,
            ylog=log_freqs,
            colorbar=True,
            ax=ax,
        )
        return fig, ax

    def plot_phase(
        self,
        range_hz: tuple[float, float] | None = (20.0, 20e3),
        unwrap: bool = False,
        smoothing: int = 0,
        remove_ir_latency: IrLatencyRemovalType = IrLatencyRemoval.NoRemoval,
        ax: Axes | None = None,
    ) -> tuple[Figure, Axes]:
        """Plots phase of the frequency response, only available if the method
        for the spectrum is FFT.

        Parameters
        ----------
        range_hz : array-like with length 2, None, optional
            Range of frequencies for which to show group delay.
            Default: [20, 20e3].
        unwrap : bool, optional
            When `True`, the unwrapped phase is plotted. Default: `False`.
        smoothing : int, optional
            When different than 0, the phase response is smoothed across the
            1/smoothing-octave band. This only applies smoothing to the plot
            data. Default: 0.
        remove_ir_latency : IrLatencyRemoval, optional
            If the signal is an impulse response, the delay of the impulse can
            be removed. The delay is either estimated from the minimum-phase
            equivalent or from the peak in the time signal, or passed
            explicitly with `IrLatencyRemoval.Custom.with_delay_samples()`.
            Default: NoRemoval.

        ax : `matplotlib.axes.Axes`, None, optional
            Axes to draw on, so that several plots can share one axis. A new
            figure is created when None. Default: None.

        Returns
        -------
        fig : `matplotlib.figure.Figure`
            Figure.
        ax : `matplotlib.axes.Axes`
            Axes.

        """
        assert self.spectrum_method == SpectrumMethod.FFT, (
            "Phase cannot be plotted since the spectrum is welch."
        )

        prior_smoothing = self._spectrum_parameters.smoothing
        self.spectrum_smoothing = 0

        # Get spectrum
        f, sp = self.get_spectrum()
        ph = np.angle(sp)

        self.spectrum_smoothing = prior_smoothing

        ph = _apply_ir_latency_removal_to_phase(
            remove_ir_latency, f, ph, self.time_data, self.sampling_rate_hz
        )

        if smoothing != 0:
            ph = _wrap_phase(
                _fractional_octave_smoothing(np.unwrap(ph, axis=0), None, smoothing)
            )

        if unwrap:
            ph = np.unwrap(ph, axis=0)

        if range_hz is not None:
            inds = find_nearest_points_index_in_vector(range_hz, f)
            f = f[inds[0] : inds[1]]
            ph = ph[inds[0] : inds[1], ...]

        fig, ax = general_plot(
            x=f,
            matrix=ph,
            range_x=range_hz,
            labels=[f"Channel {n}" for n in range(self.number_of_channels)],
            ylabel="Phase / rad",
            ax=ax,
        )
        return fig, ax

    def plot_csm(
        self,
        range_hz: tuple[float, float] | None = (20, 20e3),
        with_phase: bool = True,
        ax: NDArray | None = None,
    ) -> tuple[Figure, NDArray]:
        """Plots the cross spectral matrix of the multichannel signal.

        Parameters
        ----------
        range_hz : array-like with length 2, optional
            Range of Hz to be showed. Default: [20, 20e3].
        with_phase : bool, optional
            When `True`, the unwrapped phase is also plotted. Default: `True`.

        ax : list of `matplotlib.axes.Axes`, None, optional
            Axes to draw on, one per channel. New ones are created when None.
            Default: None.

        Returns
        -------
        fig : `matplotlib.figure.Figure`
            Figure.
        ax : `matplotlib.axes.Axes`
            Axes.

        """
        f, csm = self.get_csm()
        return _csm_plot(f, csm, range_hz, True, with_phase, ax=ax)
