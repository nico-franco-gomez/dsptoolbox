"""
Conversion between impulse responses and filters, and combination with a dirac
"""

import numpy as np
from numpy.typing import NDArray

from ..classes import Filter, FilterBank, ImpulseResponse, Spectrum
from ..filterbanks import linkwitz_riley_crossovers
from ..generators import dirac
from ..helpers.gain_and_level import from_db
from ..helpers.latency import _get_fractional_impulse_peak_index
from .enums import (
    DiracNormalization,
    DiracNormalizationType,
    FirPhaseMode,
    ParametrizedDiracNormalization,
)
from .phase import lin_phase_from_mag, min_phase_from_mag


def combine_ir_with_dirac(
    ir: ImpulseResponse,
    crossover_frequency: float,
    take_lower_band: bool,
    order: int = 8,
    normalization: DiracNormalizationType = DiracNormalization.NoNormalization,
) -> ImpulseResponse:
    """Combine an IR with a perfect impulse at a given crossover frequency
    using a linkwitz-riley crossover. Forward-Backward filtering is done so
    that no phase distortion occurs. They can optionally be energy matched
    using RMS or peak value.

    Parameters
    ----------
    ir : `dsp.Signal`
        Impulse Response.
    crossover_frequency : float
        Frequency at which to combine the impulse response with the perfect
        impulse.
    take_lower_band : bool
        When `True`, the part below the crossover frequency corresponds to the
        passed impulse response and above corresponds to the perfect impulse.
        `False` delivers the opposite result.
    order : int, optional
        Crossover order. Default: 8.
    normalization : DiracNormalization, optional
        Normalization of the dirac part relative to the impulse response. The
        impulse response is always normalized prior to the computation. Use
        `DiracNormalization.Custom.with_gain_db()` to scale the dirac part by
        an explicit gain in dB. Default: NoNormalization.

    Returns
    -------
    combined_ir : `dsp.Signal`
        New IR.

    Notes
    -----
    - The algorithm checks for the fractional delay of the IR and adds a
      fractional delayed dirac. For ensuring good results, it is
      recommended that the IR has some delay, so that the first part of the
      added dirac impulse has time to grow smoothly.

    """
    assert type(ir) is ImpulseResponse, "This is only valid for an impulse response"
    if normalization.needs_gain():
        raise ValueError(
            "Custom requires an explicit gain. Pass it with "
            + "DiracNormalization.Custom.with_gain_db(...)"
        )
    ir = ir.normalize(0.0)
    latencies_samples = _get_fractional_impulse_peak_index(ir.time_data)

    # Make impulse
    imp = dirac(
        len(ir.time_data),
        delay_samples=0,
        number_of_channels=1,
        sampling_rate_hz=ir.sampling_rate_hz,
    )

    # Regard polarity
    polarity = np.ones(ir.number_of_channels)

    for ch in range(ir.number_of_channels):
        delay_seconds = latencies_samples[ch] / ir.sampling_rate_hz
        imp_ch = imp.get_channels(ch)
        imp_ch = imp_ch.fractional_delay(delay_seconds=delay_seconds, keep_length=True)
        imp = imp.append_signals([imp_ch])

        # Save polarity for each channel using sample prior to peak
        polarity[ch] *= np.sign(ir.time_data[int(latencies_samples[ch] + 0.5), ch])
    imp = imp.remove_channel(0)

    # Filter crossover for both
    fb = linkwitz_riley_crossovers([crossover_frequency], order, ir.sampling_rate_hz)
    ir_multi = fb.filter_signal(ir, zero_phase=True)
    imp_multi = fb.filter_signal(imp, zero_phase=True)
    if take_lower_band:
        band_ir = 0
        band_imp = 1
    else:
        band_ir = 1
        band_imp = 0
    td_ir = ir_multi.bands[band_ir].time_data
    td_imp = imp_multi.bands[band_imp].time_data

    if isinstance(normalization, ParametrizedDiracNormalization):
        td_imp *= from_db(normalization.gain_db, True)
    elif normalization == DiracNormalization.Energy:
        ir_rms = np.sqrt(np.mean(td_ir**2, axis=0))
        imp_rms = np.sqrt(np.mean(td_imp**2, axis=0))
        td_imp *= ir_rms / imp_rms
    elif normalization == DiracNormalization.Peak:
        ir_peak = np.max(np.abs(td_ir), axis=0)
        imp_peak = np.max(np.abs(td_imp), axis=0)
        td_imp *= ir_peak / imp_peak

    # Combine
    combined_ir = ir.copy_with_new_time_data(td_ir + td_imp * polarity[None, ...])
    return combined_ir.normalize(0.0)


def ir_to_filter(
    signal: ImpulseResponse,
    channel: int | None = 0,
    phase_mode: FirPhaseMode = FirPhaseMode.Direct,
) -> Filter | FilterBank:
    """This function takes in an impulse response and turns the selected
    channel into an FIR filter. With `phase_mode` it is possible
    to use minimum phase or minimum linear phase.

    Parameters
    ----------
    signal : `Signal`
        Signal to be converted into a filter.
    channel : int, optional
        Channel of the signal to be used. If None, all channels are used and
        the return is a FilterBank with each channel as an FIR filter. This
        also applies for a signal with a single channel. Default: 0.
    phase_mode : FirPhaseMode, optional
        Phase of the FIR filter. Default: Direct.

    Returns
    -------
    filt : Filter or FilterBank
        (FIR) Filter from a single channel or FilterBank with FIR filters from
        each channel.

    """
    assert type(signal) is ImpulseResponse, "This is only valid for an impulse response"

    # Choose channel
    signal = signal.get_channels(channel) if channel is not None else signal

    # Change phase
    if phase_mode == FirPhaseMode.Minimum:
        signal = min_phase_from_mag(
            Spectrum.from_signal(signal), signal.sampling_rate_hz, len(signal)
        )
    elif phase_mode == FirPhaseMode.Linear:
        signal = lin_phase_from_mag(
            Spectrum.from_signal(signal), signal.sampling_rate_hz, len(signal)
        )

    filters = []
    for ch in signal:
        filt = Filter.from_ba(ch, [1.0], signal.sampling_rate_hz)
        if channel is not None:
            return filt
        filters.append(filt)
    return FilterBank(filters)


def filter_to_ir(fir: Filter | FilterBank) -> ImpulseResponse:
    """Takes in an FIR filter or multiple filters in a filter bank and converts
    them into an IR by taking its b coefficients.

    Parameters
    ----------
    fir : Filter or FilterBank
        Filter containing an FIR filter. In case of a FilterBank, all filters
        should be FIR.

    Returns
    -------
    new_sig : ImpulseResponse
        New IR. If the input was a FilterBank, the ImpulseResponse has multiple
        channels. Its length always corresponds to the longest filter.

    """
    if isinstance(fir, Filter):
        assert not fir.is_iir, "This is only valid for FIR filters"
        return ImpulseResponse.from_time_data(
            fir.ba[0].copy(), sampling_rate_hz=fir.sampling_rate_hz
        )
    elif isinstance(fir, FilterBank):
        assert all([not f.is_iir for f in fir]), "Filter types must be fir"
        assert fir.same_sampling_rate, (
            "Only valid for filter banks with consistent sampling rate"
        )
        length_samples = max([len(f) for f in fir])
        td: NDArray[np.float64] = np.zeros((length_samples, len(fir)), dtype=np.float64)
        for ind, f in enumerate(fir):
            td[: len(f), ind] = f.ba[0].copy()
        sampling_rate_hz = fir.sampling_rate_hz
        assert isinstance(sampling_rate_hz, int)
        return ImpulseResponse.from_time_data(td, sampling_rate_hz)
    else:
        raise TypeError("Unsupported type")
