"""
Phase and group delay of impulse responses: minimum, linear and excess phase
"""

import numpy as np
from numpy.typing import NDArray
from scipy.fft import next_fast_len as next_fast_length_fft
from scipy.fft import rfft as rfft_scipy
from scipy.signal import minimum_phase as min_phase_scipy

from ..classes import ImpulseResponse, Signal, Spectrum
from ..classes.filter_helpers import _group_delay_filter
from ..helpers.minimum_phase import (
    _get_minimum_phase_spectrum_from_real_cepstrum,
    _min_phase_ir_from_real_cepstrum,
    _remove_ir_latency_from_phase_min_phase,
)
from ..helpers.other import _pad_trim
from ..helpers.smoothing import _fractional_octave_smoothing
from ..helpers.spectrum_utilities import (
    _correct_for_real_phase_spectrum,
    _interpolate_fr,
)
from ..standard._standard_backend import _group_delay_direct, _minimum_phase
from ..standard.enums import SpectrumType
from ._backend import _get_frequency_vector_with_frequency_resolution


def min_phase_from_mag(
    spectrum: Spectrum,
    sampling_rate_hz: int,
    ir_length_samples: int | None = None,
) -> ImpulseResponse:
    """Returns a minimum-phase signal from a magnitude spectrum using
    the discrete hilbert transform.

    Parameters
    ----------
    spectrum : Spectrum
        Spectrum with only positive frequencies.
    sampling_rate_hz : int
        Sampling rate in Hz for output impulse response.
    ir_length_samples : int, None, optional
        Pass to define the frequency resolution during computation and the
        final length of the impulse response. Pass None to use some estimate
        which might suffice for most cases. Default: None.

    Returns
    -------
    `ImpulseResponse`
        Signal with same magnitude spectrum but minimum phase.

    References
    ----------
    - https://en.wikipedia.org/wiki/Minimum_phase

    """
    # Use very conservative estimate for most cases
    delta_f_hz = (
        0.5 if ir_length_samples is None else sampling_rate_hz / ir_length_samples
    )

    # Frequency vector
    f_vec, delta_f_hz, original_length_time_data = (
        _get_frequency_vector_with_frequency_resolution(delta_f_hz, sampling_rate_hz)
    )

    # Get interpolated magnitude spectrum
    mag_spectrum = spectrum.get_interpolated_spectrum(f_vec, SpectrumType.Magnitude)

    phase = _minimum_phase(
        mag_spectrum, False, True, original_length_time_data % 2 == 1
    )
    time_data = np.fft.irfft(
        mag_spectrum * np.exp(1j * phase), axis=0, n=original_length_time_data
    )
    return ImpulseResponse.from_time_data(time_data, sampling_rate_hz)


def lin_phase_from_mag(
    spectrum: Spectrum,
    sampling_rate_hz: int,
    group_delay_ms: float | None = None,
    check_causality: bool = True,
    minimum_group_delay_factor: float = 1.0,
) -> ImpulseResponse:
    """Returns a linear phase signal from a magnitude spectrum. It is possible
    to return the smallest causal group delay by checking the minimum phase
    version of the signal and choosing a constant group delay that is never
    lower than minimum group delay (for each channel). A value for the group
    delay can be also passed directly and applied to all channels. If check
    causility is activated, it is assessed that the given group delay is not
    less than each minimum group delay. If deactivated, the generated phase
    could lead to a non-causal system!

    Parameters
    ----------
    spectrum : Spectrum
        Spectrum with only positive frequencies and 0.
    sampling_rate_hz : int
        Sampling rate in Hz for the output impulse response.
    group_delay_ms : float, None, optional
        Constant group delay that the phase should have for all channels
        (in ms). Pass None to create a signal with the minimum linear
        phase possible by regarding the minimum-phase response (it is different
        for each channel). Default: None.
    check_causality : bool, optional
        When `True`, it is assessed for each channel that the given group
        delay is not lower than the minimum group delay. Default: `True`.
    minimum_group_delay_factor : float, optional
        When computing from the group delay from the minimum group delay, the
        magnitude response can be distorted for low frequencies. Increase this
        factor to add delay and correct this distortion. Default: 1.

    Returns
    -------
    `ImpulseResponse`
        Impulse response with same magnitude spectrum but linear phase. Its
        length is always twice the delay.

    """
    # Check group delay ms parameter
    minimum_group_delay = group_delay_ms is None
    # Only check causality when necessary and requested
    check_causality = not minimum_group_delay and check_causality
    if group_delay_ms is not None:
        group_delay_s = group_delay_ms / 1000.0

    if minimum_group_delay:
        # Use very conservative estimate for most cases
        delta_f_hz = 0.5
    else:
        # Get minimum frequency resolution
        delta_f_hz = (
            1.0 / (group_delay_s * 2.0) * 0.9
        )  # Ensure good resolution by taking 0.9 of minimum

    # Frequency vector
    f_vec, delta_f_hz, original_length_time_data = (
        _get_frequency_vector_with_frequency_resolution(delta_f_hz, sampling_rate_hz)
    )

    # Get interpolated magnitude spectrum
    mag_spectrum = spectrum.get_interpolated_spectrum(f_vec, SpectrumType.Magnitude)

    if check_causality or minimum_group_delay:
        assert minimum_group_delay_factor >= 1.0, (
            "Minimum group delay factor should at least be 1"
        )
        min_phase = _minimum_phase(
            mag_spectrum,
            odd_length=original_length_time_data % 2 == 1,
        )
        min_gd = _group_delay_direct(min_phase, delta_f_hz)
        group_delay_to_use_s = minimum_group_delay_factor * (
            np.max(min_gd, axis=0) + 1e-3
        )  # add 1 ms as safety factor

        if check_causality:
            for n in range(len(group_delay_to_use_s)):
                assert group_delay_to_use_s[n] <= group_delay_s, (
                    f"Given group delay {group_delay_s * 1000} ms is lower "
                    + "than minimal group delay "
                    + f"{group_delay_to_use_s * 1000} ms for "
                    + f"channel {n}"
                )
            group_delay_to_use_s = np.ones(spectrum.number_of_channels) * group_delay_s

        if np.any(
            group_delay_to_use_s * 2 > original_length_time_data / sampling_rate_hz
        ):
            # New resolution
            delta_f_hz = 1.0 / (max(group_delay_to_use_s) * 2) * 0.9
            f_vec, delta_f_hz, original_length_time_data = (
                _get_frequency_vector_with_frequency_resolution(
                    delta_f_hz, sampling_rate_hz
                )
            )
            mag_spectrum = spectrum.get_interpolated_spectrum(
                f_vec, SpectrumType.Magnitude
            )
    else:
        group_delay_to_use_s = np.ones(spectrum.number_of_channels) * group_delay_s

    # New spectrum
    time_data = np.fft.irfft(
        mag_spectrum
        * np.exp(
            1j
            * _correct_for_real_phase_spectrum(
                -2 * np.pi * f_vec[:, None] * group_delay_to_use_s[None, :]
            )
        ),
        axis=0,
        n=original_length_time_data,
    )
    time_data = _pad_trim(
        time_data, int(2 * max(group_delay_to_use_s) * sampling_rate_hz + 0.5)
    )
    return ImpulseResponse.from_time_data(time_data, sampling_rate_hz)


def min_phase_ir(
    sig: ImpulseResponse,
    use_real_cepstrum: bool = True,
    padding_factor: int = 8,
    alpha: float = 1.0,
) -> ImpulseResponse:
    """Returns same IR with minimum phase. Two methods are available for
    computing the minimum phase version of the IR: `'real cepstrum'` (using
    filtering the real-cepstral domain) and `'equiripple'` (for
    symmetric IR, uses `scipy.signal.minimum_phase`).

    Parameters
    ----------
    sig : `ImpulseResponse`
        IR for which to compute minimum phase IR.
    use_real_cepstrum : bool, optional
        Set to True for general cases. If the IR is symmetric (like a
        linear-phase filter), False is recommended. Default: True.
    padding_factor : int, optional
        Zero-padding to a length corresponding to
        `current_length * padding_factor` can be done, in order to avoid time
        aliasing errors. Default: 8.
    alpha : float, optional
        This value can be used to premultiply the IR with `alpha**n`, where `n`
        is the index of the time sample. This is done such that the zeroes
        of the transfer function are pushed towards the origin of the z-plane,
        thus ensuring minimum phase outputs. This value should be very close
        to 1. Useful values are around 1-1e-4 and 1-1e-8. See [1] and [2] for
        details. Default: 1. (No scaling is used).

    Returns
    -------
    `ImpulseResponse`
        Minimum-phase IR as time signal.

    References
    ----------
    - [1]: Adrian D. Smith, Robert J. Ferguson. Minimum-phase signal
      calculation using the real cepstrum.
    - [2]: Soo-Chang Pei, Huei-Shan Lin. MINIMUM-PHASE FIR FILTER DESIGN USING
      REAL CEPSTRUM.

    """
    assert type(sig) is ImpulseResponse, "This is only valid for an impulse response"
    assert padding_factor > 1, "Padding factor should be at least 1"
    assert alpha <= 1.0 and alpha > 0.0, "Alpha must be in the range ]0, 1]"
    new_time_data = sig.time_data.copy()

    if alpha != 1.0:
        new_time_data *= (alpha ** (np.arange(new_time_data.shape[0])))[:, None]

    if use_real_cepstrum:
        new_time_data = _min_phase_ir_from_real_cepstrum(new_time_data, padding_factor)
    else:
        length_fft = next_fast_length_fft(
            max(
                new_time_data.shape[0] * padding_factor,
                new_time_data.shape[0],
            ),
            False,
        )
        for ch in range(new_time_data.shape[1]):
            new_time_data[:, ch] = min_phase_scipy(
                sig.time_data[:, ch], method="hilbert", n_fft=length_fft
            )[: new_time_data.shape[0]]

    if alpha != 1.0:
        new_time_data *= (alpha ** (-np.arange(new_time_data.shape[0])))[:, None]

    return sig.copy_with_new_time_data(new_time_data[: len(sig)])


def group_delay(
    signal: Signal,
    analytic_computation: bool = True,
    smoothing: int = 0,
    remove_ir_latency: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Computes and returns group delay.

    Parameters
    ----------
    signal : `Signal`
        Signal for which to compute group delay.
    analytic_computation : bool, optional
        When True, this implementation is used: \
        https://www.dsprelated.com/freebooks/filters/Phase_Group_Delay.html.
        Otherwise, the numerical gradient of the unwrapped phase response is
        used. Default: True.
    smoothing : int, optional
        Octave fraction by which to apply smoothing. `0` avoids any smoothing
        of the group delay. Default: `0`.
    remove_ir_latency : bool, optional
        If the signal is of type `"ir"` or `"rir"`, the impulse delay can be
        removed by analyzing the minimum phase equivalent. This uses the
        padding factor 8 by default. Default: `False`.

    Returns
    -------
    freqs : NDArray[np.float64]
        Frequency vector in Hz.
    group_delays : NDArray[np.float64]
        Matrix containing group delays in seconds with shape (gd, channel).

    """
    length_time_signal = (
        next_fast_length_fft(signal.time_data.shape[0] * 8, True)
        if remove_ir_latency
        else signal.time_data.shape[0]
    )
    td = _pad_trim(signal.time_data, length_time_signal)
    f = np.fft.rfftfreq(td.shape[0], 1 / signal.sampling_rate_hz)

    if not analytic_computation:
        sp = rfft_scipy(td, axis=0)

        if remove_ir_latency:
            assert type(signal) is ImpulseResponse, (
                "This is only valid for an impulse response"
            )
            sp = _remove_ir_latency_from_phase_min_phase(
                f, np.angle(sp), signal.time_data, signal.sampling_rate_hz, 1
            )
        group_delays = _group_delay_direct(sp, f[1] - f[0])
    else:
        group_delays = np.zeros((length_time_signal // 2 + 1, td.shape[1]))
        for n in range(signal.number_of_channels):
            b = td[:, n]
            if remove_ir_latency:
                b = b[max(int(np.argmax(np.abs(b))) - 1, 0) :]
            a = [1]
            _, group_delays[:, n] = _group_delay_filter(
                [b, a], len(f), signal.sampling_rate_hz
            )

    if smoothing != 0:
        group_delays = _fractional_octave_smoothing(group_delays, None, smoothing)

    return f, group_delays


def minimum_phase(
    signal: ImpulseResponse,
    use_real_cepstrum: bool = True,
    padding_factor: int = 8,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Gives back a matrix containing the minimum phase signal for each
    channel. Two methods are available for computing the minimum phase of a
    system: `'real cepstrum'` (windowing in the cepstral domain) or
    `'equiripple'` (for symmetric IR's, uses `scipy.signal.minimum_phase`).

    Parameters
    ----------
    signal : `Signal`
        IR for which to compute the minimum phase.
    use_real_cepstrum : bool, optional
        Set to True for general cases. If the IR is symmetric (like a
        linear-phase filter), False is recommended. Default: True.
    padding_factor : int, optional
        Zero-padding to a length corresponding to at least
        `current_length * padding_factor` can be done in order to avoid time
        aliasing errors. Default: 8.

    Returns
    -------
    f : NDArray[np.float64]
        Frequency vector.
    min_phases : NDArray[np.float64]
        Minimum phases as matrix with shape (phase, channel).

    """
    assert type(signal) is ImpulseResponse, "This is only valid for an impulse response"

    if not use_real_cepstrum:
        f = np.fft.rfftfreq(signal.time_data.shape[0], d=1 / signal.sampling_rate_hz)
        min_phases: NDArray[np.float64] = np.zeros(
            (len(f), signal.number_of_channels), dtype="float"
        )
        for n in range(signal.number_of_channels):
            temp = min_phase_scipy(
                signal.time_data[:, n],
                method="hilbert",
                n_fft=padding_factor * len(signal),
            )
            min_phases[:, n] = np.angle(
                np.fft.rfft(_pad_trim(temp, signal.time_data.shape[0]))
            )
    else:
        sp = _get_minimum_phase_spectrum_from_real_cepstrum(
            signal.time_data, padding_factor
        )
        f = np.fft.fftfreq(sp.shape[0], 1 / signal.sampling_rate_hz)
        if sp.shape[0] % 2 == 0:
            f[sp.shape[0] // 2] *= -1
        inds = f >= 0
        f = f[inds]
        min_phases = np.angle(sp[inds, ...])
    return f, min_phases


def minimum_group_delay(
    signal: ImpulseResponse,
    smoothing: int = 0,
    padding_factor: int = 8,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Computes minimum group delay of given IR using the real cepstrum method.

    Parameters
    ----------
    signal : `ImpulseResponse`
        IR for which to compute minimal group delay.
    smoothing : int, optional
        Octave fraction by which to apply smoothing. `0` avoids any smoothing
        of the group delay. Default: `0`.
    padding_factor : int, optional
        Zero-padding to a length corresponding to at least
        `current_length * padding_factor` can be done in order to avoid time
        aliasing errors. Default: 8.

    Returns
    -------
    f : NDArray[np.float64]
        Frequency vector.
    min_gd : NDArray[np.float64]
        Minimum group delays in seconds as matrix with shape (gd, channel).

    References
    ----------
    - https://www.roomeqwizard.com/help/help_en-GB/html/minimumphase.html

    """
    assert type(signal) is ImpulseResponse, "This is only valid for an impulse response"
    f, min_phases = minimum_phase(signal, padding_factor=padding_factor)
    min_gd = _group_delay_direct(min_phases, f[1] - f[0])
    if smoothing != 0:
        min_gd = _fractional_octave_smoothing(min_gd, None, smoothing)
    return f, min_gd


def excess_group_delay(
    signal: ImpulseResponse,
    smoothing: int = 0,
    remove_ir_latency: bool = False,
    analytic_computation: bool = False,
) -> tuple[NDArray[np.float64], NDArray[np.float64]]:
    """Computes excess group delay of an IR.

    Parameters
    ----------
    signal : `ImpulseResponse`
        IR for which to compute minimal group delay.
    smoothing : int, optional
        Octave fraction by which to apply smoothing. `0` avoids any smoothing
        of the group delay. Default: `0`.
    remove_ir_latency : bool, optional
        When True, the impulse delay will be removed by checking the peak
        latency. Default: `False`.
    analytic_computation : bool, optional
        When True, the analytic computation of group delay is performed instead
        of the numerical one. This is significantly slower. Default: False.

    Returns
    -------
    f : NDArray[np.float64]
        Frequency vector.
    ex_gd : NDArray[np.float64]
        Excess group delays in seconds with shape (excess_gd, channel).

    References
    ----------
    - https://www.roomeqwizard.com/help/help_en-GB/html/minimumphase.html
    - No zero-padding is performed when computing the minimum-phase equivalent

    """
    assert type(signal) is ImpulseResponse, "This is only valid for an impulse response"
    f_min, min_gd = minimum_group_delay(signal, smoothing=0, padding_factor=1)
    f, gd = group_delay(
        signal,
        smoothing=0,
        analytic_computation=analytic_computation,
        remove_ir_latency=remove_ir_latency,
    )

    # Min GD has fast FFT length, GD has fast RFFT length
    # => Interpolate if they do not match
    if len(f) != len(f_min):
        gd = _interpolate_fr(f, gd, f_min)

    ex_gd = gd - min_gd

    if smoothing != 0:
        ex_gd = _fractional_octave_smoothing(ex_gd, None, smoothing)

    return f_min, ex_gd
