"""
Harmonic distortion from chirp measurements
"""

import numpy as np
from numpy.typing import NDArray
from scipy.interpolate import interp1d

from ..classes import ImpulseResponse, Signal, Spectrum
from ..helpers.gain_and_level import to_db
from ..standard.enums import MagnitudeNormalization, SpectrumType
from .windowing import _trim_ir, window_ir


def _get_chirp_rate(range_hz: list, length_seconds: float) -> float:
    """Compute the chirp rate based on the frequency range of the exponential
    chirp and its duration.

    Parameters
    ----------
    range_hz : list with length 2
        Range of the exponential chirp.
    length_seconds : float
        Chirp's length in seconds.

    Returns
    -------
    float
        The chirp rate in octaves/second.

    """
    range_hz_array = np.atleast_1d(range_hz)
    assert range_hz_array.shape == (2,), "Range must contain exactly two elements."
    range_hz_array = np.sort(range_hz_array)
    return np.log2(range_hz_array[1] / range_hz_array[0]) / length_seconds


def _get_harmonic_times(
    chirp_range_hz: list,
    chirp_length_s: float,
    n_harmonics: int,
    time_offset_seconds: float = 0.0,
) -> NDArray[np.float64]:
    """Get the time at which each harmonic IR occur relative to the fundamental
    IR in a measurement with an exponential chirp. This is computed according
    to [1]. If the fundamental happens at time `t=0`, all harmonics will be at
    a negative time.

    Parameters
    ----------
    chirp_range_hz : list of length 2
        The frequency range of the chirp.
    chirp_length_s : float
        Length of chirp in seconds (without zero-padding).
    n_harmonics : int
        Number of harmonics to analyze.
    time_offset_seconds : float, optional
        Time at which the fundamental occurs. Default: 0.

    Returns
    -------
    NDArray[np.float64]
        Array with the times for each harmonic in ascending order. The values
        are given in seconds.

    References
    ----------
    - [1]: Weinzierl, S. Handbuch der Audiotechnik. Chapter 21.

    """
    rate = _get_chirp_rate(chirp_range_hz, chirp_length_s)
    return time_offset_seconds - np.log2(np.arange(n_harmonics) + 2) / rate


def harmonics_from_chirp_ir(
    ir: ImpulseResponse,
    chirp_range_hz: list,
    chirp_length_s: float,
    n_harmonics: int = 5,
    offset_percentage: float = 0.05,
) -> list[ImpulseResponse]:
    """Get the individual harmonics (distortion) IRs of an IR computed with
    an exponential chirp.

    Parameters
    ----------
    ir : `ImpulseResponse`
        Impulse response obtained through deconvolution with an exponential
        chirp.
    chirp_range_hz : list of length 2
        The frequency range of the chirp.
    chirp_length_s : float
        Length of chirp in seconds (without zero-padding).
    n_harmonics : int, optional
        Number of harmonics to analyze. Default: 5.
    offset_percentage : float, optional
        When this is larger than zero, each IR will also contain some samples
        prior to the impulse. Their amount corresponds to a percentage of the
        time length between that harmonic and their adjacent ones.
        All samples are gathered in a mutually exclusive manner, such they are
        never passed to two different harmonics. Default: 0.05.

    Returns
    -------
    harmonics : list[ImpulseResponse]
        List containing the IRs of each harmonic in ascending order. The
        fundamental is not in the list.

    Notes
    -----
    - This will only work if the IR was gained utilizing an exponential
      chirp that has also been zero padded during the deconvolution. This will
      not be checked in this function.

    """
    assert type(ir) is ImpulseResponse, "This is only valid for an impulse response"
    assert offset_percentage < 1 and offset_percentage >= 0, (
        "Offset must be smaller than one"
    )
    assert ir.number_of_channels == 1, "Only an IR with a single channel is supported"

    # Get offsets
    td = ir.time_data
    offsets = -np.argmax(np.abs(td), axis=0) + 1
    td = np.roll(td, offsets, axis=0)

    # Get times of each harmonic
    ts = _get_harmonic_times(chirp_range_hz, chirp_length_s, n_harmonics + 1)
    time_harmonics_samples = len(td) + (ts * ir.sampling_rate_hz + 0.5).astype(int)

    time_harmonics_samples = np.insert(time_harmonics_samples, 0, len(td))

    # Dummy to obtain all metadata of the IR
    ir_dummy = ir.copy_with_new_time_data(ir.time_data[:10])

    harmonics = []
    for nh in range(n_harmonics):
        max_ind = int(
            time_harmonics_samples[nh]
            - (time_harmonics_samples[nh] - time_harmonics_samples[nh + 1])
            * offset_percentage
        )
        min_ind = int(
            time_harmonics_samples[nh + 1]
            - (time_harmonics_samples[nh + 1] - time_harmonics_samples[nh + 2])
            * offset_percentage
        )
        snippet = td[min_ind:max_ind, 0]
        harmonics.append(ir_dummy.copy_with_new_time_data(snippet))
    return harmonics


def harmonic_distortion_analysis(
    ir: ImpulseResponse | list[ImpulseResponse],
    chirp_range_hz: list | None = None,
    chirp_length_s: float | None = None,
    n_harmonics: int | None = 8,
    smoothing: int = 12,
    generate_plot: bool = True,
) -> dict:
    """Analyze non-linear distortion coming from an IR measured with an
    exponential chirp. The range of the chirp and its length must be known.
    The distortion spectra of each harmonic, as well as THD+N and THD, are
    returned. Optionally, a plot can be generated.

    Parameters
    ----------
    ir : `ImpulseResponse` or list[`ImpulseResponse`]
        Impulse response. It should only have one channel. Alternatively,
        a list containing the fundamental IR and all harmonics can be passed,
        in which case `chirp_range_hz`, `chirp_length_s` and `n_harmonics`
        will be ignored or inferred. In the second case, no windowing or
        trimming will be applied to either the fundamental or the harmonics.
    chirp_range_hz : list
        List with length 2 containing the lowest and highest frequency of the
        exponential chirp.
    chirp_length_s : float
        Length of the chirp (time from lowest to highest frequency) in seconds.
    n_harmonics : int, optional
        Number of harmonics to analyze. Default: 8.
    smoothing : int, optional
        Smoothing as fraction of an octave band to apply to all spectra.
        Default: 12.
    generate_plot : bool, optional
        When `True`, a plot with all the distortion spectra is generated.
        Default: `True`.

    Returns
    -------
    dict
        A dictionary containing each spectrum is returned. Each item is of type
        Spectrum. Its keys are:

            - "1": spectrum of the fundamental.
            - "2": spectrum of the second harmonic.
            - "3": ...
            - "thd": Total harmonic distortion. The spectrum is shifted to the
              frequency that caused the distortion.
            - "thd_percent": Total harmonic distortion normalized by the linear
              response. It is shifted as `thd` and returned in percent.
            - "thd_n": Total harmonic distortion + noise. This spectrum is not
              shifted to the frequency that caused the distortion.
            - "plot": a list with matplotlib's [figure, axes]. This is only
              returned if the plot was generated.

    Notes
    -----
    - The scaling of the spectrum is always done as set with
      `set_spectrum_parameters()` of the original IR.
    - THD in percent is usually defined in audio by the amplitude ratios
      instead of the power ratios, as is common for other fields. See
      https://de.wikipedia.org/wiki/Total_Harmonic_Distortion.
    - Passing `chirp_range_hz` with a list of IRs will still have an effect on
      the upper limit frequency of each harmonic.

    """
    if type(ir) is list:
        for each_ir in ir:
            assert isinstance(each_ir, ImpulseResponse), "Unsupported type"
            assert each_ir.number_of_channels == 1, (
                "Only single-channel IRs are supported"
            )

        ir2 = ir[0].copy()
        ir2.spectrum_smoothing = smoothing

        harm = ir[1:]
        n_harmonics = len(harm)
        if chirp_range_hz is None:
            chirp_range_hz = [0, ir2.sampling_rate_hz // 2]

        passed_harmonics = True
    elif isinstance(ir, ImpulseResponse):
        assert (
            chirp_length_s is not None
            and chirp_range_hz is not None
            and n_harmonics is not None
        ), "Chirp parameters and number of harmonics cannot be None"

        # Get different harmonics
        harm = harmonics_from_chirp_ir(
            ir, chirp_range_hz, chirp_length_s, n_harmonics, 0.01
        )

        # Trim and window IR. The deconvolution is circular: the samples before
        # the impulse can be at the end
        td = ir.time_data
        offset = int(10e-3 * ir.sampling_rate_hz)
        td = np.roll(td, offset - int(np.argmax(np.abs(td))), axis=0)
        start, stop, _ = _trim_ir(td[:, 0], ir.sampling_rate_hz, 10e-3)
        ir2 = ir.copy_with_new_time_data(td[start:stop])
        ir2 = window_ir(ir2, len(ir2), constant_percentage=0.9)[0]
        ir2.spectrum_smoothing = smoothing

        passed_harmonics = False
    else:
        raise TypeError("Type for ir is not supported")

    # At least 5 Hz frequency resolution for base spectrum
    pad_length = max(ir2.sampling_rate_hz // 5, len(ir2)) - len(ir2)
    ir2.time_data = np.pad(ir2.time_data, ((0, pad_length), (0, 0)))

    # Accumulator for THD time samples and dictionary
    thd = np.zeros(np.sum([len(h) for h in harm]))
    pos_thd = len(thd)
    d: dict = {}

    # Spectrum of fundamental
    quadratic_spectrum = not ir2.spectrum_scaling.is_amplitude_scaling()
    freqs, base_spectrum = ir2.get_spectrum()
    d["1"] = Spectrum(
        freqs, (base_spectrum**0.5 if quadratic_spectrum else base_spectrum)
    )

    # Accumulator for spectrum of harmonics
    sp_thd = np.zeros(len(freqs))

    if generate_plot:
        fig, ax = ir2.plot_magnitude(
            smoothing=smoothing,
            normalize=MagnitudeNormalization.NoNormalization,
        )

    for i in range(len(harm)):
        if not passed_harmonics:
            harm[i] = window_ir(harm[i], len(harm[i]), constant_percentage=0.9)[0]
        harm[i] = harm[i].with_spectrum_parameters(ir2.spectrum_parameters)
        f, sp = harm[i].get_spectrum()

        # Select frequencies that really were excited by chirp and fftshift
        # for true excitation frequency
        inds = f < chirp_range_hz[-1]
        f = f[inds]
        sp = sp[inds]
        f /= i + 2

        # Get power
        sp_power = sp.squeeze() if quadratic_spectrum else np.abs(sp.squeeze()) ** 2

        # Save in dictionary
        d[f"{i + 2}"] = Spectrum(f, sp**0.5 if quadratic_spectrum else sp)

        # Make plot
        if generate_plot:
            ax.plot(f, to_db(sp_power, False))

        # Accumulate time samples for THD+N
        thd[pos_thd - len(harm[i]) : pos_thd] = harm[i].time_data.squeeze()
        pos_thd -= len(harm[i])

        # Sum power of each harmonic
        sp_thd += interp1d(
            f,
            sp_power,
            kind="linear",
            bounds_error=False,
            fill_value=0,
            assume_sorted=True,
        )(freqs)

    # THD
    ind_end = np.argmin(np.abs(freqs - chirp_range_hz[-1] / 2))
    sp_thd = sp_thd[:ind_end]
    freqs_thd = freqs[:ind_end]
    if generate_plot:
        sp_thd[sp_thd == 0] = np.nan
        ax.plot(freqs_thd, to_db(sp_thd, False), label="THD")
        np.nan_to_num(sp_thd, False, 0)

    # THD+N
    thd_n = Signal(None, thd, ir2.sampling_rate_hz)
    thd_n = thd_n.with_spectrum_parameters(ir2.spectrum_parameters)
    f_thd_n, sp_thd_n = thd_n.get_spectrum()
    if not quadratic_spectrum:
        sp_thd_n = np.abs(sp_thd_n) ** 2.0

    if generate_plot:
        ax.plot(
            f_thd_n,
            to_db(sp_thd_n, False),
            label="THD+N",
        )
        ax.legend(
            ["Fundamental"]
            + [f"{i + 2} Harmonic" for i in range(n_harmonics)]
            + ["THD", "THD+N"]
        )
        d["plot"] = [fig, ax]

    d["thd_n"] = Spectrum(f_thd_n, sp_thd_n**0.5)
    d["thd"] = Spectrum(freqs_thd, sp_thd**0.5)
    d["thd_percent"] = Spectrum(
        d["thd"].frequency_vector_hz,
        # (Magnitude) ratio of `THD / fundamental`
        d["thd"].spectral_data
        / d["1"].get_interpolated_spectrum(
            d["thd"].frequency_vector_hz, SpectrumType.Magnitude
        )
        * 100.0,
    )

    return d
