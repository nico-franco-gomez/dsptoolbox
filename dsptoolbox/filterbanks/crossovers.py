"""Crossover filterbank design and processing."""

from __future__ import annotations

from typing import TYPE_CHECKING, Literal, overload
from warnings import warn

import numpy as np
from numpy.typing import ArrayLike

from ..classes import Filter, FilterBank, MultiBandSignal, Signal
from ..generators import dirac
from ..helpers.spectrum_utilities import _get_normalized_spectrum
from ..plots import general_plot
from ..standard.enums import (
    FilterBankMode,
    FilterCoefficientsType,
    MagnitudeNormalization,
    SpectrumMethod,
)
from .linkwitz_riley import LRFilterBank

if TYPE_CHECKING:
    from matplotlib.axes import Axes
    from matplotlib.figure import Figure


class BaseCrossover(FilterBank):
    """This base class for crossovers is used to hold all maximally decimated
    crossover classes together.

    """

    def __init__(
        self,
        analysis_filters: list[Filter],
        synthesis_filters: list[Filter],
        info: dict | None = None,
    ) -> None:
        """Constructor for a crossover. Analysis and synthesis filters are
        needed for creating an instance.

        Parameters
        ----------
        analysis_filters : list
            List containing two filters that correspond to lowpass and highpass
            analysis filters.
        synthesis_filters : list
            List containing two filters that correspond to low- and highpass
            synthesis filters
        info : dict, optional
            Dictionary containing generic information about the crossover.

        Attributes and methods
        ----------------------
        - All of attributes and methods of `FilterBank`.
        - `filters_synthesis`: list with synthesis filters.
        - `reconstruct_signal()`: reconstructs a signal by taking in a multi-
          band signal.

        """
        assert len(analysis_filters) == 2, (
            "Exactly two filters are needed for a valid crossover"
        )
        self.filters_synthesis = synthesis_filters
        super().__init__(filters=analysis_filters, same_sampling_rate=True, info=info)

    # ======== Extra properties ===============================================
    @property
    def filters_synthesis(self) -> list[Filter]:
        return self.__filters_synthesis

    @filters_synthesis.setter
    def filters_synthesis(self, new_filters: list[Filter]) -> None:
        assert len(new_filters) == 2, "Two synthesis filters are needed in a crossover"
        assert all([type(n) is Filter for n in new_filters]), (
            "Filters have to be of type Filter"
        )
        self.__filters_synthesis = new_filters

    # ======== Filtering ======================================================
    @overload
    def filter_signal(
        self,
        signal: Signal,
        mode: Literal[FilterBankMode.Sequential, FilterBankMode.Summed],
        activate_zi: bool = False,
        zero_phase: bool = False,
        downsample: bool = False,
    ) -> Signal: ...

    @overload
    def filter_signal(
        self,
        signal: Signal,
        mode: Literal[FilterBankMode.Parallel],
        activate_zi: bool = False,
        zero_phase: bool = False,
        downsample: bool = False,
    ) -> MultiBandSignal: ...

    @overload
    def filter_signal(
        self,
        signal: Signal,
        mode: FilterBankMode,
        activate_zi: bool = False,
        zero_phase: bool = False,
        downsample: bool = False,
    ) -> Signal | MultiBandSignal: ...

    def filter_signal(
        self,
        signal: Signal,
        mode: FilterBankMode,
        activate_zi: bool = False,
        zero_phase: bool = False,
        downsample: bool = False,
    ) -> Signal | MultiBandSignal:
        """Filter a signal. `downsample` additionally halves the sampling rate
        of each band; see `FilterBank.filter_signal` for the other arguments.
        Combining it with `FilterBankMode.Sequential` is invalid, since the
        first filter already changes the sampling rate that the second one
        expects. With `zero_phase`, each band is filtered forward and backward
        at the original sampling rate and decimated afterwards, so the
        efficient polyphase path is not available. The same applies to
        `activate_zi`, where the length of the signal must be even and the delay
        of FIR filters is not compensated.

        """
        if not downsample:
            return super().filter_signal(
                signal, mode, activate_zi, zero_phase=zero_phase
            )
        # ========== In case of downsampling while filtering ==================
        assert not (activate_zi and zero_phase), (
            "Zero-phase filtering and updating filter states is not supported"
        )
        assert signal.sampling_rate_hz == self.sampling_rate_hz, (
            "Sampling rates do not match"
        )
        if activate_zi:
            assert len(signal) % 2 == 0, (
                "Blocks must have an even length to be downsampled"
            )
            if len(getattr(self.filters[0], "zi", [])) != signal.number_of_channels:
                self.initialize_zi(signal.number_of_channels)
        return _crossover_downsample(
            signal,
            self.filters,
            mode=mode,
            zero_phase=zero_phase,
            activate_zi=activate_zi,
            down_factor=2,
        )

    # ======== Reconstructing =================================================
    def reconstruct_signal(
        self, signal: MultiBandSignal, upsample: bool = False
    ) -> Signal:
        """Reconstructs a two band signal using the synthesis filters of the
        crossover.

        Parameters
        ----------
        signal : `MultiBandSignal`
            Multi-band signal containing two bands from which to reconstruct
            the original signal. It is assumed that the first band is the
            low-frequency content.
        upsample : bool, optional
            When `True`, the signal's sampling rate is doubled.
            Default: `False`.

        Returns
        -------
        reconstructed : `Signal`
            Reconstructed signal.

        """
        assert signal.number_of_bands == 2, (
            "There must be exactly two bands in order to reconstruct "
            + "signal using a crossover"
        )
        uf = 2 if upsample else 1
        return _reconstruct_from_crossover_upsample(
            signal.bands[0],
            signal.bands[1],
            self.filters_synthesis,
            up_factor=uf,
        )

    # ======== Plotting =======================================================
    def plot_magnitude(
        self,
        length_samples: int,
        mode: FilterBankMode = FilterBankMode.Parallel,
        range_hz: tuple[float, float] | None = (20.0, 20e3),
        zero_phase: bool = False,
        ax: Axes | None = None,
        downsample: bool = True,
    ) -> tuple[Figure, Axes] | None:
        """Plots the magnitude response of each filter.

        Parameters
        ----------
        length_samples : int
            Impulse length in samples. This defines the resolution of the plot.
        mode : FilterBankMode, optional
            Way to apply filter bank to the signal. Default: Parallel.
        range_hz : array_like, None, optional
            Range of Hz to plot. Default: [20, 20e3].
        zero_phase : bool, optional
            When `True`, zero-phase filtering is used. Default: `False`.
        ax : `matplotlib.axes.Axes`, None, optional
            Axes to draw on, so that several plots can share one axis. A new
            figure is created when None. Default: None.
        downsample : bool, optional
            When `True`, downsampling during filtering will be automatically
            activated. Default: `True`.

        Returns
        -------
        fig, ax
            Figure and axes of the plot

        """
        if not downsample:
            return super().plot_magnitude(
                length_samples, mode, range_hz, zero_phase, ax
            )

        # If downsampling is activated
        max_order = 0
        for b in self.filters:
            max_order = max(max_order, b.order)
        if max_order > length_samples:
            warn(
                f"Filter order {max_order} is longer than {length_samples}."
                + " The length will be adapted to be 100 samples longer than"
                + " the longest filter",
                stacklevel=2,
            )
            length_samples = max_order + 100

        # Impulse
        sampling_rate_hz = self.sampling_rate_hz
        assert isinstance(sampling_rate_hz, int)
        d = dirac(
            length_samples=length_samples,
            number_of_channels=1,
            sampling_rate_hz=sampling_rate_hz,
        )

        # Filtering and plot
        if mode == FilterBankMode.Parallel:
            mb = self.filter_signal(
                d, mode=FilterBankMode.Parallel, zero_phase=zero_phase
            )
            assert isinstance(mb, MultiBandSignal)
            specs = []
            f = mb.bands[0].get_spectrum()[0]
            for band in mb.bands:
                band.spectrum_method = SpectrumMethod.FFT
                f, sp = _get_normalized_spectrum(
                    f=f,
                    spectra=np.squeeze(band.get_spectrum()[1]),
                    is_amplitude_scaling=band.spectrum_scaling.is_amplitude_scaling(),
                    f_range_hz=range_hz,
                    normalize=MagnitudeNormalization.NoNormalization,
                    smoothing=0,
                    phase=False,
                    calibrated_data=False,
                )
                specs.append(np.squeeze(sp))
            spectra = np.array(specs).T
            if np.min(spectra) < np.max(spectra) - 50:
                range_y = (float(np.max(spectra) - 50), float(np.max(spectra) + 2))
            else:
                range_y = None
            fig, ax = general_plot(
                f,
                spectra,
                range_hz,
                ylabel="Magnitude / dB",
                labels=[f"Filter {h}" for h in range(mb.number_of_bands)],
                range_y=range_y,
                tight_layout=False,
                ax=ax,
            )
        elif mode == FilterBankMode.Sequential:
            bs = self.filter_signal(
                d, mode=mode, zero_phase=zero_phase, downsample=True
            )
            bs.spectrum_method = SpectrumMethod.FFT
            f, sp = bs.get_spectrum()
            f, sp = _get_normalized_spectrum(
                f=f,
                spectra=np.squeeze(sp),
                is_amplitude_scaling=bs.spectrum_scaling.is_amplitude_scaling(),
                f_range_hz=range_hz,
                normalize=MagnitudeNormalization.NoNormalization,
                smoothing=0,
                phase=False,
                calibrated_data=False,
            )
            fig, ax = general_plot(
                f,
                sp,
                range_hz,
                ylabel="Magnitude / dB",
                labels=[
                    f"Sequential - Channel {n}" for n in range(bs.number_of_channels)
                ],
                ax=ax,
            )
        elif mode == FilterBankMode.Summed:
            bs = self.filter_signal(
                d, mode=mode, zero_phase=zero_phase, downsample=True
            )
            bs.spectrum_method = SpectrumMethod.FFT
            f, sp = bs.get_spectrum()
            f, sp = _get_normalized_spectrum(
                f=f,
                spectra=np.squeeze(sp),
                is_amplitude_scaling=bs.spectrum_scaling.is_amplitude_scaling(),
                f_range_hz=range_hz,
                normalize=MagnitudeNormalization.NoNormalization,
                smoothing=0,
                phase=False,
                calibrated_data=False,
            )
            fig, ax = general_plot(
                f,
                sp,
                range_hz,
                ylabel="Magnitude / dB",
                labels=["Summed"],
                ax=ax,
            )
        else:
            raise ValueError("Invalid filter bank mode")
        return fig, ax


class QMFCrossover(BaseCrossover):
    """This class contains methods for the creation of quadrature mirror
    filters, with which near-perfect signal reconstruction can be achieved.

    """

    def __init__(self, lowpass: Filter) -> None:
        """Create a quadrature mirror filters crossover based on a lowpass
        filter prototype.

        Parameters
        ----------
        lowpass : `Filter`
            Lowpass filter prototype. Cut-off frequency for lowpass filter
            should be half the nyquist frequency.

        References
        ----------
        - https://tinyurl.com/2a3frbyv

        """
        # Create FilterBank
        super().__init__(
            analysis_filters=self._get_analysis_filters(lowpass),
            synthesis_filters=self._get_synthesis_filters(lowpass),
            info=dict(Info="Quadrature mirror filters crossover"),
        )

    def _get_analysis_filters(self, lowpass: Filter) -> list[Filter]:
        """Create and return analysis filters based on a lowpass prototype.

        Parameters
        ----------
        lowpass : `Filter`
            Lowpass prototype.

        Returns
        -------
        analysis_filters : list
            List containing exactly two analysis filters. The first one is
            the passed lowpass prototype.

        References
        ----------
        - https://tinyurl.com/2a3frbyv

        """
        if not lowpass.is_iir:
            # Create highpass filter based on lowpass
            b_base, _ = lowpass.get_coefficients(
                coefficients_mode=FilterCoefficientsType.Ba
            )
            b_high = b_base.copy()
            # H1(z) = H0(-z) <-> odd coefficients are multiplied by -1
            b_high[1::2] *= -1
            # Create filter
            highpass = Filter.from_ba(b_high, [1.0], lowpass.sampling_rate_hz)
            # Type of filter bank
            self.fir_filterbank = True
        else:
            z_base, p_base, k_base = lowpass.get_coefficients(
                coefficients_mode=FilterCoefficientsType.Zpk
            )
            highpass = Filter.from_zpk(
                z_base * -1, p_base * -1, k_base, lowpass.sampling_rate_hz
            )
            # Type of filter bank
            self.fir_filterbank = False
        return [lowpass, highpass]

    def _get_synthesis_filters(self, lowpass: Filter) -> list[Filter]:
        """Create and return synthesis filters based on a lowpass prototype.

        For QMF perfect reconstruction:
        - G0(z) = H0(z) (synthesis lowpass = analysis lowpass)
        - G1(z) = -H1(z) where H1(z) = H0(-z) is the analysis highpass

        Parameters
        ----------
        lowpass : `Filter`
            Lowpass prototype.

        Returns
        -------
        synthesis_filters : list
            List containing exactly two synthesis filters. The first one is
            the passed lowpass prototype (synthesis lowpass).
            The second is the synthesis highpass: G1(z) = -H1(z).

        References
        ----------
        - https://tinyurl.com/2a3frbyv

        """
        if not lowpass.is_iir:
            # FIR case: construct synthesis highpass from lowpass prototype
            b_low, _ = lowpass.get_coefficients(
                coefficients_mode=FilterCoefficientsType.Ba
            )
            # Create analysis highpass: H1(z) = H0(-z)
            # (odd-indexed coefficients are negated)
            b_high = b_low.copy()
            b_high[1::2] *= -1

            # Create synthesis highpass: G1(z) = -H1(z)
            # (negate all coefficients of the analysis highpass)
            b_high_synthesis = -b_high

            hp_filter = Filter.from_ba(
                b_high_synthesis, [1.0], lowpass.sampling_rate_hz
            )
        else:
            # IIR case: construct synthesis highpass using zpk representation
            z_low, p_low, k_low = lowpass.get_coefficients(
                coefficients_mode=FilterCoefficientsType.Zpk
            )
            # Create synthesis highpass: G1(z) = -H1(z) where H1(z) = H0(-z)
            # H1(z) = H0(-z) has zpk: (-z_low, -p_low, k_low)
            # G1(z) = -H1(z) has zpk: (-z_low, -p_low, -k_low)
            hp_filter = Filter.from_zpk(
                z_low * -1, p_low * -1, -k_low, lowpass.sampling_rate_hz
            )

        return [lowpass, hp_filter]


def _crossover_downsample(
    signal: Signal,
    filters: list[Filter],
    mode: FilterBankMode,
    zero_phase: bool = False,
    activate_zi: bool = False,
    down_factor: int = 2,
) -> Signal | MultiBandSignal:
    """Apply crossover and downsample on signal.

    Parameters
    ----------
    signal : `Signal`
        Signal to which to apply the crossover.
    filters : list[Filter]
        List containing filters to use. Since it is a crossover, it should
        have 2 filters.
    mode : FilterBankMode
        Mode of filtering.
    zero_phase : bool, optional
        When `True`, each band is filtered forward and backward at the
        original sampling rate before being decimated. Default: `False`.
    activate_zi : bool, optional
        When `True`, the states of the filters are used and updated. The bands
        are then also decimated after filtering. Default: `False`.
    down_factor : int, optional
        Down factor for decimation. Default: 2.

    Returns
    -------
    new_signal : `Signal` or `MultiBandSignal`
        New Signal object.

    """
    assert len(filters) == 2, "A crossover should contain exactly 2 filters"
    if mode == FilterBankMode.Sequential:
        # The first filter already downsamples, so the second one would no
        # longer match the sampling rate of what it is handed
        raise ValueError(
            "Sequential filtering combined with downsampling is an invalid "
            + "operation"
        )
    new_sampling_rate_hz = signal.sampling_rate_hz // down_factor

    def filter_and_downsample(filt: Filter) -> Signal:
        if not (zero_phase or activate_zi):
            return filt.filter_and_resample_signal(signal, new_sampling_rate_hz)

        # Forward-backward filtering and the states need the whole band at the
        # original sampling rate, so the decimation can only happen afterwards
        band = filt.filter_signal(
            signal, activate_zi=activate_zi, zero_phase=zero_phase
        )
        band = band.copy_with_new_time_data(band.time_data[::down_factor, :])
        band.sampling_rate_hz = new_sampling_rate_hz
        return band

    bands = [filter_and_downsample(f) for f in filters]
    if mode == FilterBankMode.Parallel:
        return MultiBandSignal(bands, same_sampling_rate=True)

    out_sig = signal.copy_with_new_time_data(
        np.sum([b.time_data for b in bands], axis=0)
    )
    out_sig.sampling_rate_hz = new_sampling_rate_hz
    return out_sig


def _reconstruct_from_crossover_upsample(
    sig_low: Signal, sig_high: Signal, filters: list[Filter], up_factor: int = 2
) -> Signal:
    """Reconstructs signal from crossover.

    Parameters
    ----------
    sig_low : `Signal`
        Low-frequency band.
    sig_high : `Signal`
        High-frequency band.
    filters : list[Filter]
        List containing the two synthesis filters.
    up_factor : int, optional
        Factor by which to upsample. Default: 2.

    Returns
    -------
    rec_sig : `Signal`
        Reconstructed signal.

    """
    n_filt = len(filters)
    assert n_filt == 2, "A crossover should contain exactly 2 filters"
    rec_sig = filters[0].filter_and_resample_signal(
        sig_low, new_sampling_rate_hz=sig_low.sampling_rate_hz * up_factor
    )
    temp_sig = filters[1].filter_and_resample_signal(
        sig_high, new_sampling_rate_hz=sig_low.sampling_rate_hz * up_factor
    )
    rec_sig.time_data = rec_sig.time_data + temp_sig.time_data
    return rec_sig


def linkwitz_riley_crossovers(
    crossover_frequencies_hz: ArrayLike,
    order: ArrayLike | int,
    sampling_rate_hz: int,
) -> LRFilterBank:
    """Returns a linkwitz-riley crossovers filter bank.

    Parameters
    ----------
    crossover_frequencies_hz : array-like
        Frequencies at which to set the crossovers.
    order : array-like
        Order of the crossovers. The higher, the steeper. See notes for
        more details.
    sampling_rate_hz : int
        Sampling rate for the filterbank.

    Returns
    -------
    `LRFilterBank`
        Filter bank in form of LRFilterBank class which contains the same
        methods as the FilterBank class but is generated with different
        internal implementations.

    Notes
    -----
    - Only even orders correspond to Linkwitz-Riley crossovers, but odd orders
      are still supported, since they deliver perfect magnitude reconstruction
      as well. Odd orders have band crossing at -3 dB, even orders at -6 dB.
    - All crossovers are butterworth filters except for 2nd order which are
      based on sallen-key filters (Q=0.5) with phase-inverted high band.
    - Slopes:
        - Order -> -x dB / Octave
        - 1 -> -6 dB / Octave
        - 2 -> -12 dB / Octave
        - 3 -> -18 dB / Octave
        - 4 -> -24 dB / Octave
        - 5 -> -30 dB / Octave
        - 7 -> -42 dB / Octave
        - 8 -> -48 dB / Octave
        - etc...

    """
    return LRFilterBank(crossover_frequencies_hz, order, sampling_rate_hz)


def qmf_crossover(lowpass: Filter) -> QMFCrossover:
    """This creates quadrature mirror filters that work as a two band,
    maximally decimated filter bank. For a 1st order FIR filter, this filter
    bank is ensured to have perfect reconstruction capabilities.

    Parameters
    ----------
    lowpass : `Filter`
        Lowpass filter prototype with which to create the other filters.

    Returns
    -------
    fb : `QMFCrossover`
        Quadrature mirror filters crossover.

    Notes
    -----
    - The best results for avoiding imperfections in the reconstructed magnitude when
      using FIR filters are obtained by using a lowpass whose corresponding highpass's
      power sums to be approximately 1, i.e., `1 = |H0(z)| ** 2 + |H1(z)| ** 2`, where
      `H0` is the lowpass and `H1` is the highpass response.

    References
    ----------
    - https://ccrma.stanford.edu/~jos/sasp/Quadrature_Mirror_Filters_QMF.html

    """
    return QMFCrossover(lowpass)
