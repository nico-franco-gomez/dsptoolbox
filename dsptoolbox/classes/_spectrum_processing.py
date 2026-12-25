"""
Methods that return a processed spectrum
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Self, cast

import numpy as np
from numpy.typing import NDArray

from ..helpers.gain_and_level import from_db
from ..helpers.spectrum_utilities import _warp_frequency_vector
from ..standard.enums import (
    FrequencySpacing,
    InterpolationDomain,
    SpectrumType,
    WarpingFactorType,
    Window,
    WindowType,
)
from ..tools import fractional_octave_smoothing
from ._multichannel_data import MultichannelData
from .signal import Signal

if TYPE_CHECKING:
    from .spectrum import Spectrum


class SpectrumProcessing(MultichannelData):
    """Methods of `Spectrum` that return a processed copy."""

    if TYPE_CHECKING:  # what the class provides

        def get_energy(
            self, f_lower_hz: float | None = None, f_upper_hz: float | None = None
        ) -> NDArray[np.float64]: ...
        def copy(self) -> Self: ...

        frequency_vector_hz: NDArray[np.float64]

        @property
        def frequency_vector_type(self) -> FrequencySpacing: ...
        @property
        def is_magnitude(self) -> bool: ...
        @property
        def number_frequency_bins(self) -> int: ...

        spectral_data: NDArray[np.float64 | np.complex128]

        def get_interpolated_spectrum(
            self, requested_frequency: NDArray[np.float64], output_type: SpectrumType
        ) -> NDArray: ...

    def trim(
        self,
        f_lower_hz: float | None,
        f_upper_hz: float | None,
        inclusive: bool = True,
    ) -> Self:
        """Return a copy of the spectrum trimmed to the new boundaries.

        Parameters
        ----------
        f_lower_hz : float, None
            Lowest frequency point in Hz.
        f_upper_hz : float, None
            Highest frequency point in Hz.
        inclusive : bool, optional
            When True, the given frequencies are included in the result\
            vector. Default: True.

        Returns
        -------
        Self
            New, trimmed spectrum.

        """
        s = self._freqs_to_slice(f_lower_hz, f_upper_hz, inclusive)
        new = self.copy()
        new.frequency_vector_hz = new.frequency_vector_hz[s]
        new.spectral_data = new.spectral_data[s, ...]
        return new

    def normalize(
        self,
        reference_frequency_hz: float,
        reference_channel: int | None = None,
    ) -> Self:
        """Return a copy of the spectrum normalized to be 0 dB at the
        specified frequency.

        Parameters
        ----------
        reference_frequency_hz : float
            Frequency at which to normalize.
        reference_channel : int, None, optional
            Reference channel to normalize to. If None, each channel is normalized
            by itself at the reference frequency. Default: None.

        Returns
        -------
        Self
            New, normalized spectrum.

        """
        values = self.get_interpolated_spectrum(
            np.array([reference_frequency_hz]), SpectrumType.Magnitude
        )
        normalization_value = (
            values if reference_channel is None else values[0, reference_channel]
        )
        new = self.copy()
        new.spectral_data = new.spectral_data / normalization_value
        return new

    def apply_gain(self, gain_db: float | NDArray[np.float64]) -> Self:
        """Return a copy of the spectrum with gain applied.

        Parameters
        ----------
        gain_db : float, NDArray[np.float64]
            Gain to apply. It should be either a single value for all channels or
            a vector with a gain for each channel.

        Returns
        -------
        Self
            New spectrum with gain applied.

        """
        gains = np.atleast_1d(gain_db)
        assert len(gains) == 1 or len(gains) == self.number_of_channels, (
            "Number of gains is not compatible"
        )
        new = self.copy()
        new.spectral_data = new.spectral_data * from_db(gains, True)
        return new

    def warp(self, warping_factor: WarpingFactorType, sampling_rate_hz: int) -> Self:
        """Return a copy of the spectrum warped through interpolation with
        the stored interpolation parameters. This is done according to the
        formula shown in [1].

        Parameters
        ----------
        warping_factor : WarpingFactor
            Warping factor to apply. Use `WarpingFactor.Custom.with_factor()`
            to pass an explicit value in ]-1; 1[.
        sampling_rate_hz : int
            Assumed sampling rate while warping. It must be valid for the
            current frequency vector, i.e., no aliasing is to be expected.

        Returns
        -------
        Self
            New, warped spectrum.

        References
        ----------
        - [1]: Germán Ramos, José J. López, Basilio Pueo. Cascaded warped-FIR
          and FIR filter structure for loudspeaker equalization with low
          computational cost requirements. Digital Signal Processing, Volume
          19, Issue 3, 2009, Pages 393-409, ISSN 1051-2004,
          https://doi.org/10.1016/j.dsp.2008.01.003.

        Notes
        -----
        - The formula presented in [1] has been modified with a negative sign for
          lambda in order to match the warping formulation used in this python package.
        - Negative lambda values increase the resolution for lower frequencies, while
          positive values expand higher frequencies.

        """
        if not np.isclose(sampling_rate_hz / 2, self.frequency_vector_hz[-1]):
            assert sampling_rate_hz / 2 >= self.frequency_vector_hz[-1], (
                "Invalid sampling rate for frequency vector"
            )

        new = self.copy()
        new.frequency_vector_hz = _warp_frequency_vector(
            new.frequency_vector_hz,
            sampling_rate_hz,
            warping_factor.get_factor(sampling_rate_hz),
        )
        return new

    def apply_octave_smoothing(
        self, octave_fraction: float, window_type: WindowType = Window.Hann
    ) -> Self:
        """Return a copy of the spectrum with octave smoothing applied to
        the spectral data. When complex, the smoothing happens on the
        magnitude and phase representation. Otherwise, the smoothing happens
        on the magnitude spectrum.

        Parameters
        ----------
        octave_fraction : float
            Octave fraction across which to apply smoothing.
        window_type : WindowType, optional
            Type of window to use. Default: Hann.

        Returns
        -------
        Self
            New, smoothed spectrum.

        Notes
        -----
        - If the frequency vector was other than logarithmic or linear, the
          resulting data will have a linear frequency vector with around
          1 Hz resolution. Interpolation using the saved interpolator
          parameters will be used.

        """
        beta = (
            np.log2(self.frequency_vector_hz[-1] / self.frequency_vector_hz[-2])
            if self.frequency_vector_type == FrequencySpacing.Logarithmic
            else None
        )

        new = self.copy()

        if self.frequency_vector_type in (
            FrequencySpacing.Linear,
            FrequencySpacing.Logarithmic,
        ):
            data = self.spectral_data
        else:  # Other: map to linear and interpolate
            linear_freqs = np.linspace(
                self.frequency_vector_hz[0],
                self.frequency_vector_hz[-1],
                max(
                    int(self.frequency_vector_hz[-1] - self.frequency_vector_hz[0]),
                    2,
                ),
                endpoint=True,
            )
            data = self.get_interpolated_spectrum(
                linear_freqs,
                (SpectrumType.Magnitude if self.is_magnitude else SpectrumType.Complex),
            )
            new.frequency_vector_hz = linear_freqs

        # The FFT-based convolution leaves round-off errors that can turn
        # magnitudes of a large dynamic range slightly negative: clip them.
        if self.is_magnitude:
            new.spectral_data = fractional_octave_smoothing(
                data,
                beta,
                octave_fraction,
                window_type.to_scipy_format(),
                clip_values=True,
            )
            return new

        mag = fractional_octave_smoothing(
            np.abs(data),
            beta,
            octave_fraction,
            window_type.to_scipy_format(),
            clip_values=True,
        )
        ph = fractional_octave_smoothing(
            np.unwrap(np.angle(data), axis=0),
            beta,
            octave_fraction,
            window_type.to_scipy_format(),
        )
        new.spectral_data = mag * np.exp(1j * ph)
        return new

    def spectral_difference(
        self,
        other: Signal | Spectrum,
        octave_fraction_smoothing: float = 0.0,
        energy_normalization: bool = True,
        complex: bool = False,
        dynamic_range_db: float | None = 100.0,
    ) -> Self:
        """Compute the spectral difference between this and another signal
        or spectrum. Their number of channels must match. It is computed as
        `self / other`.

        Parameters
        ----------
        other : Signal, Spectrum
        octave_fraction_smoothing : float, optional
            Smoothing can be applied prior to computing the difference.
            Default: 0 (no smoothing).
        energy_normalization : bool, optional
            When True, each channel is energy normalized before computing
            the difference. Default: True.
        complex : bool, optional
            When True, the output will be complex. This is only supported if
            the inputs are complex (for signals, the saved spectrum
            parameters must deliver a complex spectrum). Default: False.
        dynamic_range_db : float, None, optional
            Dynamic range in dB to regard when building the difference. Pass
            None to avoid limiting the range. Default: 100.

        Returns
        -------
        Self
            Difference spectrum.

        """
        from .spectrum import Spectrum

        assert self.number_of_channels == other.number_of_channels, (
            "Number of channels does not match"
        )

        inp1 = self.copy()
        if not complex and not inp1.is_magnitude:
            # The result must not be complex when a magnitude difference was
            # requested
            inp1.spectral_data = np.abs(inp1.spectral_data)

        if isinstance(other, Signal):
            inp2 = Spectrum.from_signal(other, complex)
        else:
            if complex:
                assert not other.is_magnitude, "Input data should be complex"
            inp2 = other.copy()

        if energy_normalization:
            inp1.spectral_data = inp1.spectral_data / inp1.get_energy() ** 0.5
            inp2.spectral_data = inp2.spectral_data / inp2.get_energy() ** 0.5

        if octave_fraction_smoothing != 0:
            inp1 = inp1.apply_octave_smoothing(octave_fraction_smoothing)
            inp2 = inp2.apply_octave_smoothing(octave_fraction_smoothing)

        inp2 = inp2.set_interpolator_parameters(
            InterpolationDomain.MagnitudePhase if complex else InterpolationDomain.Power
        )
        mag2 = inp2.get_interpolated_spectrum(
            inp1.frequency_vector_hz,
            SpectrumType.Complex if complex else SpectrumType.Magnitude,
        )

        if dynamic_range_db is not None:
            dynamic_range_factor = from_db(-abs(dynamic_range_db), True)
            mag2 = np.clip(mag2, np.max(mag2, axis=0) * dynamic_range_factor, None)

        inp1.spectral_data = inp1.spectral_data / mag2
        return inp1

    def append_spectra(
        self, others: list[Spectrum], complex_if_available: bool = True
    ) -> Self:
        """Return a new spectrum joining this and other spectra by
        appending their channels.

        Parameters
        ----------
        others : list[Spectrum]
            Other spectra to be appended. All will be interpolated to this
            spectrum's frequency vector.
        complex_if_available : bool, optional
            If this spectrum is complex and this is set to True, all other
            spectra are expected to be complex as well and will be appended.
            In any other case, only magnitude spectra will be appended.
            Default: True.

        Returns
        -------
        Self
            New spectrum with all channels.

        """
        from .spectrum import Spectrum

        spectra = [self] + list(others)
        assert len(spectra) > 1, "There must be at least one other spectrum to join"
        complex_append = complex_if_available and not spectra[0].is_magnitude
        if complex_append:
            assert all([not s.is_magnitude for s in spectra]), (
                "At least one spectrum is not complex"
            )

        total_channels = sum([s.number_of_channels for s in spectra])
        freqs = spectra[0].frequency_vector_hz
        spec: NDArray[Any] = np.zeros(
            (len(freqs), total_channels),
            dtype=np.complex128 if complex_append else np.float64,
        )

        ch_ind = 0
        for s in spectra:
            spec[:, ch_ind : ch_ind + s.number_of_channels] = (
                s.get_interpolated_spectrum(
                    freqs,
                    (
                        SpectrumType.Complex
                        if complex_append
                        else SpectrumType.Magnitude
                    ),
                )
            )
            ch_ind += s.number_of_channels

        return cast(Self, Spectrum(freqs, spec))

    def _freqs_to_slice(
        self,
        f_lower_hz: float | None,
        f_upper_hz: float | None,
        inclusive: bool,
    ) -> slice:
        """Return a slice of the given frequency boundaries."""
        ind_low = (
            int(np.searchsorted(self.frequency_vector_hz, f_lower_hz))
            if f_lower_hz is not None
            else 0
        )
        ind_high = (
            int(np.searchsorted(self.frequency_vector_hz, f_upper_hz))
            if f_upper_hz is not None
            else self.number_frequency_bins
        )
        if inclusive:
            if f_upper_hz is not None:
                ind_high += 1
                ind_high = min(ind_high, self.number_frequency_bins)
            if f_lower_hz is not None:
                if (
                    ind_low == self.number_frequency_bins
                    or self.frequency_vector_hz[ind_low] != f_lower_hz
                ):
                    ind_low -= 1
                    ind_low = max(ind_low, 0)
        else:
            if f_lower_hz is not None:
                ind_low += 1
        assert ind_low < ind_high, "Slice is invalid"
        return slice(ind_low, ind_high)
