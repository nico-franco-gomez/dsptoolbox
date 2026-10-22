"""Auditory filterbank implementation and design functions."""

import numpy as np
from numpy.typing import NDArray

from ..classes import Filter, FilterBank, MultiBandSignal, Signal
from ..generators import dirac
from ..standard.enums import FilterBankMode
from ..tools import erb_frequencies


class GammaToneFilterBank(FilterBank):
    """This class extends the FilterBank to the reconstruction
    possibilites of the Gamma Tone Filter Bank."""

    def __init__(
        self,
        filters: list,
        info: dict,
        frequencies: NDArray[np.float64],
        coefficients: NDArray[np.float64],
        normalizations: NDArray[np.float64],
    ) -> None:
        """Constructor for the Gamma Tone Filter Bank. It is only available as
        a constant sampling rate filter bank.

        Parameters
        ----------
        filters : list
            List with gamma tone filters.
        info : dict
            Dictionary containing basic information about the filter bank.
        frequencies : NDArray[np.float64]
            Frequencies used for the filters.
        coefficients : NDArray[np.float64]
            Filter coefficients.
        normalizations : NDArray[np.float64]
            Normalizations.

        """
        super().__init__(filters, same_sampling_rate=True, info=info)

        self._frequencies = frequencies
        self._coefficients = coefficients
        self._normalizations = normalizations

        self._delay = 0.004  # Delay in ms
        self._compute_delays_and_phase_factors()
        self._compute_gains()

    # ======== Extra methods for the GammaToneFilterBank ======================
    def _compute_delays_and_phase_factors(self) -> None:
        """Section 4 in Hohmann 2002 describes how to derive these values. This
        is a direct Python port of the corresponding function in the AMT
        toolbox `hohmann2002_process.m`.

        """
        sampling_rate_hz = self.sampling_rate_hz
        assert isinstance(sampling_rate_hz, int)

        # the delay in samples
        delay_samples = int(np.round(self._delay * sampling_rate_hz))

        # apply filterbank to impulse to estimate the required values
        d = dirac(
            length_samples=sampling_rate_hz // 2,
            delay_samples=delay_samples + 3,
            sampling_rate_hz=sampling_rate_hz,
        )
        bands = self.filter_signal(d, mode=FilterBankMode.Parallel)
        all_bands = bands.get_all_bands(channel=0)
        imaginary = all_bands.time_data_imaginary
        assert imaginary is not None, "The gammatone bands must be complex"
        ir = all_bands.time_data.T + 1j * imaginary.T
        env = np.abs(ir)

        # sample at which the maximum occurs
        # (excluding last sample for a safe calculation of the slope below)
        idx_max = np.argmax(env[:, : delay_samples + 1], axis=-1)
        delays = delay_samples - idx_max

        # calculate the phase factor from the slopes
        slopes = np.array(
            [ir[bb, idx + 1] - ir[bb, idx - 1] for bb, idx in enumerate(idx_max)]
        )

        phase_factors = 1j / (slopes / np.abs(slopes))

        self._delays = delays
        self._phase_factors = phase_factors

    def _compute_gains(self) -> None:
        """Section 4 in Hohmann 2002 describes how to derive these values. This
        is a direct Python port of the corresponding function in the AMT
        toolbox `hohmann2002_process.m`.

        """
        # positive and negative center frequencies in the z-plane
        z = np.atleast_2d(
            np.exp(2j * np.pi * self._frequencies / self.sampling_rate_hz)
        ).T
        z_conj = np.conjugate(z)

        # calculate transfer function at all center frequencies for all bands
        # (matrixes contain center frequencies along first dimension and
        h_pos = (1 - np.atleast_2d(self._coefficients) / z) ** (-4) * np.atleast_2d(
            self._normalizations
        )
        h_neg = (1 - np.atleast_2d(self._coefficients) / z_conj) ** (
            -4
        ) * np.atleast_2d(self._normalizations)

        # apply delay and phase correction
        phase_factors = np.atleast_2d(self._phase_factors)
        delays = np.atleast_2d(self._delays)
        h_pos *= phase_factors * z ** (-delays)
        h_neg *= phase_factors * np.conjugate(z) ** (-delays)

        # combine positive and negative spectrum
        h = (h_pos + np.conjugate(h_neg)) / 2

        # iteratively find gains
        gains = np.ones((self.number_of_filters, 1))
        for _ in range(100):
            h_fin = np.matmul(h, gains)
            gains /= np.abs(h_fin)

        self._gains = gains.flatten()

    # ======== Reconstruct signal =============================================
    def reconstruct(self, signal: MultiBandSignal) -> Signal:
        """This method reconstructs a signal filtered with the gamma tone
        filter bank. The passed signal should be a MultiBandSignal and have
        imaginary time data.

        The summation process is described in Section 4 of Hohmann 2002 and
        uses the pre-calculated delays, phase factors and gains.

        Parameters
        ----------
        signal : `MultiBandSignal`
            Signal with multiple bands and imaginary time data needed to
            reconstruct the original filtered signal.

        Returns
        -------
        reconstructed_sig : `Signal`
            The summed input.

        """
        condition = all(
            [
                signal.bands[n].time_data_imaginary is not None
                for n in range(signal.number_of_bands)
            ]
        )
        assert condition, (
            "Not all bands have imaginary time data. Reconstruction cannot " + "be done"
        )
        shape = (
            signal.number_of_bands,
            signal.bands[0].time_data.shape[0],
            signal.number_of_channels,
        )
        # (bands, time samples, channels)
        time = np.empty(shape, dtype=np.complex128)
        for ind, b in enumerate(signal.bands):
            imaginary = b.time_data_imaginary
            assert imaginary is not None
            time[ind, :, :] = b.time_data + imaginary * 1j

        # Reordering axis for later to (bands, channels, time samples) or
        # (bands, time samples) when single channel
        if time.shape[-1] == 1:
            time = time.squeeze()
        else:
            time = np.moveaxis(time, -1, 1)

        reconstructed_sig = signal.bands[0].copy()

        # apply phase shift, delay, and gain
        for bb, (phase_factor, delay, gain) in enumerate(
            zip(self._phase_factors, self._delays, self._gains, strict=True)
        ):
            time[bb] = np.real(np.roll(time[bb], delay, axis=-1) * phase_factor) * gain

        # sum and squeeze first axis (the signal is already real, but the data
        # type is still complex)
        reconstructed_sig.time_data = np.sum(np.real(time), axis=0)
        return reconstructed_sig


def auditory_filters_gammatone(
    frequency_range_hz: tuple[float, float] | None = (20, 20000),
    resolution: float = 1,
    sampling_rate_hz: int | None = None,
) -> GammaToneFilterBank:
    """Generate an auditory filter bank for analysis purposes. This code was
    taken and adapted from the pyfar package. In this implementation, the
    reference frequency is fixed to 1000 Hz and delay to 4 ms.

    For a more general implementation of this filter bank please refer to the
    pyfar package or the octave/matlab auditory modelling toolbox.
    See references.

    Parameters
    ----------
    frequency_range_hz : array-like, optional
        The upper and lower frequency in Hz between which the filter bank is
        constructed. Values must be larger than 0 and not exceed half the
        sampling rate. Default: [20, 20e3].
    resolution : number, optional
        The frequency resolution of the filter bands in equivalent rectangular
        bandwidth (ERB) units. The bands of the filter bank are distributed
        linearly on the ERB scale. The default value of 1 results in one
        filter band per ERB. Default: 1.
    sampling_rate_hz : int
        The sampling rate of the filter bank in Hz. Default: `None`.

    Returns
    -------
    gammatone_fb : GammaToneFilterBank
        Auditory filters, gamma tone filter bank.

    Methods
    -------
    Apart from all the methods of the `FilterBank` class, there is also the
    `reconstruct()` method, which takes a `MultiBandSignal` and recreates
    the original `Signal` from it.

    References
    ----------
    - pyfar: https://github.com/pyfar/pyfar
    - auditory modelling toolbox: https://www.amtoolbox.org

    """
    assert sampling_rate_hz is not None, (
        "A sampling rate must be passed to create the filter bank"
    )
    assert np.max(frequency_range_hz) <= sampling_rate_hz // 2, (
        "Highest frequency should not be higher than the nyquist frequency"
    )
    # Create frequencies
    frequencies_hz = erb_frequencies(frequency_range_hz, resolution)
    n_bands = len(frequencies_hz)

    # Eq. (13) in Hohmann 2002
    erb_aud = 24.7 + frequencies_hz / 9.265

    # Eq. (14.3) in Hohmann 2002 (precomputed values for order=4)
    a_gamma = np.pi * 720 * 2 ** (-6) / 36
    # Eq. (14.2) in Hohmann 2002
    b = erb_aud / a_gamma
    # Eq. (14.1) in Hohmann 2002
    lam = np.exp(-2 * np.pi * b / sampling_rate_hz)
    # Eq. (10) in Hohmann 2002
    beta = 2 * np.pi * frequencies_hz / sampling_rate_hz
    # Eq. (1) in Hohmann 2002 (these are the a_1 coefficients)
    coefficients = lam * np.exp(1j * beta)
    # normalization from Sec. 2.2 in Hohmann 2002
    # (this is the b_0 coefficient)
    normalizations = 2 * (1 - np.abs(coefficients)) ** 4

    filters = []
    for bb in range(n_bands):
        sos_section = np.tile(np.atleast_2d([1, 0, 0, 1, -coefficients[bb], 0]), (4, 1))
        sos_section[3, 0] = normalizations[bb]
        f = Filter.from_sos(sos_section, sampling_rate_hz)
        f.warning_if_complex = False
        filters.append(f)

    gammatone_fb = GammaToneFilterBank(
        filters,
        info={"Type of filter bank": "Gammatone filter bank"},
        frequencies=frequencies_hz,
        coefficients=coefficients,
        normalizations=normalizations,
    )
    return gammatone_fb
