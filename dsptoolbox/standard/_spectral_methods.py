from warnings import warn

import numpy as np
from numpy.typing import NDArray
from scipy.signal import check_COLA, windows

from ..helpers.other import _pad_trim
from ..standard._framed_signal_representation import _get_framed_signal
from ..standard.enums import SpectrumAverageMethod, SpectrumScaling, WindowType


def _get_overlap_samples(overlap_percent: float, window_length_samples: int) -> int:
    """Overlap between the frames of the STFT, rounded to samples."""
    return int(overlap_percent / 100 * window_length_samples + 0.5)


def _get_power_scaling_factor(
    scaling: SpectrumScaling,
    length_time_data_samples: int,
    sampling_rate_hz: int,
    window: NDArray[np.float64] | None,
) -> NDArray[np.float64]:
    """Scaling factor for squared data, also for the amplitude scalings."""
    factor = scaling.get_scaling_factor(
        length_time_data_samples, sampling_rate_hz, window
    )
    return factor**2.0 if scaling.is_amplitude_scaling() else factor


def _welch(
    x: NDArray[np.float64],
    y: NDArray[np.float64] | None,
    fs_hz: int,
    window_type: WindowType,
    window_length_samples: int,
    overlap_percent: float,
    detrend: bool,
    average: SpectrumAverageMethod,
    scaling: SpectrumScaling,
    squared: bool = False,
) -> NDArray[np.float64]:
    """Cross spectral density computation with Welch's method.

    Parameters
    ----------
    x : NDArray[np.float64]
        First signal with shape (time samples, channel).
    y : NDArray[np.float64] or `None`
        Second signal with shape (time samples, channel). If `None`, the auto-
        spectrum of `x` will be computed.
    fs_hz : int
        Sampling rate in Hz.
    window_type : WindowType
        Window type to be used.
    window_length_samples : int
        Window length to be used. Determines frequency resolution in the end.
    overlap_percent : float
        Overlap in percentage.
    detrend : bool
        Detrending from each time segment (removing mean).
    average : SpectrumAverageMethod
        Statistic used to average the periodograms.
    scaling : SpectrumScaling
        Scaling. See references for details about scaling.
    squared : bool, optional
        When `True`, the auto-spectrum is always returned as a squared
        quantity, even if the scaling is for amplitudes. Default: `False`.

    Returns
    -------
    csd : NDArray[np.float64]
        Complex cross spectral density vector if y is passed. It is always a
        squared quantity: the amplitude scalings use the square of their
        factor. Alternatively, the (real) auto-spectrum, whose square root is
        taken for the amplitude scalings. If density or spectrum depends on
        scaling.
        Depending on the input, the output shape is (time samples) or
        (time samples, channel).

    References
    ----------
    - Heinzel, G., Rüdiger, A., & Schilling, R. (2002). Spectrum and spectral
      density estimation by the Discrete Fourier transform (DFT), including a
      comprehensive list of window functions and some new at-top windows.
    - Allen, B., Anderson, W. G., Brady, P. R., Brown, D. A., & Creighton,
      J. D. E. (2005). FINDCHIRP: an algorithm for detection of gravitational
      waves from inspiraling compact binaries.
      See http://arxiv.org/abs/gr-qc/0509116.

    """
    autospectrum = y is None

    x = np.asarray(x)
    assert x.ndim <= 2, (
        f"{x.shape} are too many dimensions. Use flat" + " arrays or 2D-Arrays instead"
    )
    # A single-channel input is kept as one channel, so that the output always
    # has the same number of dimensions as the input
    one_dimensional = x.ndim == 1
    if one_dimensional:
        x = x[..., None]

    if not autospectrum:
        y = np.asarray(y)
        if y.ndim == 1:
            y = y[..., None]
        assert x.shape == y.shape, "Shapes of data do not match"
        # NOTE: Computing the spectrum in a vectorized manner for all channels
        # simultaneously does not seem to be faster than doing it sequentially
        # for each channel. Maybe parallelizing with something like numba could
        # be advantageous...

    assert overlap_percent >= 0 and overlap_percent < 100, (
        "overlap_percent should be between 0 and 100"
    )
    # Window and step
    window = windows.get_window(
        window_type.to_scipy_format(), window_length_samples, fftbins=True
    )
    overlap_samples = int(overlap_percent / 100 * window_length_samples)
    step = window_length_samples - overlap_samples

    # Check COLA
    if not check_COLA(window, nperseg=len(window), noverlap=overlap_samples):
        warn(
            "Selected window type and overlap do not meet the constant "
            + "overlap and add constraint! Results might be distorted",
            stacklevel=2,
        )

    # Only complete frames: one that is filled up with zeros ends abruptly within
    # the window, which spreads its energy over all frequencies and lowers the
    # average level. A signal shorter than the window gives a single, padded frame
    if x.shape[0] < window_length_samples:
        x = _pad_trim(x, window_length_samples)
        if not autospectrum:
            y = _pad_trim(y, window_length_samples)
    x_frames = _get_framed_signal(x, window_length_samples, step, False)
    if not autospectrum:
        y_frames = _get_framed_signal(y, window_length_samples, step, False)

    # Detrend: before the window, which would spread the mean over the main lobe
    if detrend:
        x_frames -= np.mean(x_frames, axis=0)
        if not autospectrum:
            y_frames -= np.mean(y_frames, axis=0)

    # Window
    x_frames *= window[:, np.newaxis, np.newaxis]
    if not autospectrum:
        y_frames *= window[:, np.newaxis, np.newaxis]

    if not autospectrum:
        sp_frames = np.fft.rfft(
            x_frames, axis=0, norm=scaling.fft_norm()
        ).conjugate() * np.fft.rfft(y_frames, axis=0, norm=scaling.fft_norm())
    else:
        sp_frames = (
            np.abs(np.fft.rfft(x_frames, axis=0, norm=scaling.fft_norm())) ** 2.0
        )

    # Direct averaging (much faster than averaging magnitude and phase)
    if average == SpectrumAverageMethod.Mean:
        csd = np.mean(sp_frames, axis=1)
    else:
        csd = np.median(sp_frames.real, axis=1)
        if not autospectrum:
            csd = csd + 1j * np.median(sp_frames.imag, axis=1)
        # Bias according to reference (Allen et al., appendix B): alternating
        # harmonic series up to the (odd) number of frames
        n = (
            sp_frames.shape[1]
            if sp_frames.shape[1] % 2 == 1
            else sp_frames.shape[1] - 1
        )
        k = np.arange(1, n + 1)
        bias: float = float(np.sum((-1.0) ** (k + 1) / k))
        csd /= bias

    # Weighting (with 2 because one-sided). Only an even length has a Nyquist bin
    if scaling.has_physical_units():
        csd *= _get_power_scaling_factor(scaling, window_length_samples, fs_hz, window)
        csd[0, ...] /= 2
        if window_length_samples % 2 == 0:
            csd[-1, ...] /= 2

    if autospectrum and scaling.is_amplitude_scaling() and not squared:
        csd = np.sqrt(csd)

    return csd[..., 0] if one_dimensional else csd


def _stft(
    x: NDArray[np.float64],
    fs_hz: int,
    window_length_samples: int,
    window_type: WindowType,
    overlap_percent: float,
    fft_length_samples: int | None,
    detrend: bool,
    padding: bool,
    scaling: SpectrumScaling,
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.complex128]]:
    """Computes the STFT of a signal. Output matrix has (freqs_hz, seconds_s).

    Parameters
    ----------
    x : NDArray[np.float64]
        (Multichannel) Time series.
    fs_hz : int
        Sampling rate in Hz.
    window_length_samples : int
        Window length to be used. Determines frequency resolution in the end.
    window_type : WindowType
        Window type to be used. Refer to scipy.signal.windows for available
        ones.
    overlap_percent : int
        Overlap in percentage.
    fft_length_samples : int
        Length of the FFT window for each time window. This affects
        the frequency resolution and can also crop the time window. Pass
        `None` to use the window length.
    detrend : bool
        Detrending from each time segment (removing mean).
    padding : bool
        When `True`, the original signal is padded in the beginning and ending
        so that no energy is lost due to windowing when the COLA constraint is
        met. Otherwise, only complete frames are used: the samples after the
        last one are left out.
    scaling : SpectrumScaling, optional
        Spectrum scaling.

    Returns
    -------
    time_s : NDArray[np.float64]
        Time vector in seconds for each frame.
    freqs_hz : NDArray[np.float64]
        Frequency vector.
    stft : NDArray[np.float64]
        STFT matrix with shape (frequency, time, channel).

    References
    ----------
    - Heinzel, G., Rüdiger, A., & Schilling, R. (2002). Spectrum and spectral
      density estimation by the Discrete Fourier transform (DFT), including a
      comprehensive list of window functions and some new at-top windows.

    Notes
    -----
    - Each frame is placed at the time of its window centre, relative to the
      start of the passed time series. When padding is active, the first
      frames are centred before the signal starts, so their time is negative.

    """
    assert overlap_percent >= 0 and overlap_percent < 100, (
        "overlap_percent" + " should be between 0 and 100"
    )

    if fft_length_samples is None:
        fft_length_samples = window_length_samples

    # Window and step
    window = windows.get_window(
        window_type.to_scipy_format(), window_length_samples, fftbins=True
    )
    overlap_samples = _get_overlap_samples(overlap_percent, window_length_samples)
    step = window_length_samples - overlap_samples

    # Check COLA
    if not check_COLA(window, nperseg=len(window), noverlap=overlap_samples):
        warn(
            "Selected window type and overlap do not meet the constant "
            + "overlap and add constraint! Results might be distorted",
            stacklevel=2,
        )

    # Padding
    if padding:
        x = np.pad(x, ((overlap_samples, overlap_samples), (0, 0)))
    else:
        assert len(x) >= window_length_samples, (
            "Without padding, the signal must be at least as long as the window"
        )
    # Framed signal
    time_x = _get_framed_signal(x, window_length_samples, step, padding)
    # Detrend
    if detrend:
        time_x -= np.mean(time_x, axis=0)
    # Windowing
    time_x *= window[..., np.newaxis, np.newaxis]
    # Spectra
    stft = np.fft.rfft(time_x, axis=0, n=fft_length_samples, norm=scaling.fft_norm())

    # Scaling
    if scaling.has_physical_units():
        stft[0, ...] /= 2**0.5
        if fft_length_samples % 2 == 0:
            stft[-1, ...] /= 2**0.5
        factor = scaling.get_scaling_factor(fft_length_samples, fs_hz, window)
        if not scaling.is_amplitude_scaling():
            stft = np.abs(stft) ** 2.0
        stft *= factor

    time_s = (
        np.arange(stft.shape[1], dtype=np.float64) * step
        + (window_length_samples - 1) / 2
        - (overlap_samples if padding else 0)
    ) / fs_hz
    freqs_hz = np.fft.rfftfreq(fft_length_samples, 1 / fs_hz)
    return time_s, freqs_hz, stft


def _csm_welch(
    time_data: NDArray[np.float64],
    sampling_rate_hz: int,
    window_length_samples: int,
    window_type: WindowType,
    overlap_percent: float,
    detrend: bool,
    average: SpectrumAverageMethod,
    scaling: SpectrumScaling,
) -> NDArray[np.complex128]:
    """Computes the cross spectral matrix of a multichannel signal using
    welch's method for a periodogram. Output matrix has (frequency, channels,
    channels).

    Parameters
    ----------
    time_data : NDArray[np.float64]
        Signal
    sampling_rate_hz : int
        Sampling rate in Hz.
    window_length_samples : int
        Window length to be used. Determines frequency resolution in the end.
        Only powers of 2 are accepted.
    window_type : WindowType
        Window type to be used. Refer to scipy.signal.windows for available
        ones.
    overlap_percent : int
        Overlap in percentage.
    detrend : bool
        Detrending from each time segment (removing mean).
    average : SpectrumAverageMethod
        Statistic used to average the periodograms.
    scaling : SpectrumScaling
        Scaling. See references for details about scaling. The matrix always
        contains squared quantities: the amplitude scalings use the square of
        their factor.

    Returns
    -------
    f : NDArray[np.float64]
        Frequency vector
    csm : NDArray[np.float64]
        Cross spectral matrix with shape (frequency, channels, channels).

    References
    ----------
    - Heinzel, G., Rüdiger, A., & Schilling, R. (2002). Spectrum and spectral
      density estimation by the Discrete Fourier transform (DFT), including a
      comprehensive list of window functions and some new at-top windows.

    """
    # ===== Remarks on speed =============
    # It has been tried to vectorize the whole computation of the CSM by using
    # a multi-channel approach in the _welch() function or with a class. This
    # leads to a dramatic drop in performance and an elevated memory cost.
    # Maybe using some parallel computing framework like numba would make it
    # faster, but less readable and it would be a new dependency of the
    # package... So far the double loop has been best solution
    # =====================================
    number_of_channels = time_data.shape[1]
    csm = np.zeros(
        (
            window_length_samples // 2 + 1,
            number_of_channels,
            number_of_channels,
        ),
        dtype=np.complex128,
    )
    for ind1 in range(number_of_channels):
        for ind2 in range(ind1, number_of_channels):
            # Complex conjugate second signal and not first (like transposing
            # the matrix)
            csm[:, ind2, ind1] = _welch(
                time_data[:, ind1],
                time_data[:, ind2] if ind1 != ind2 else None,
                sampling_rate_hz,
                window_length_samples=window_length_samples,
                window_type=window_type,
                overlap_percent=overlap_percent,
                detrend=detrend,
                average=average,
                scaling=scaling,
                squared=True,
            )
            # Half for summing the csm
            if ind1 == ind2:
                csm[:, ind1, ind2] *= 0.5
    csm += np.swapaxes(csm, 1, 2).conjugate()
    f = np.fft.rfftfreq(window_length_samples, 1 / sampling_rate_hz)
    return f, csm


def _csm_fft(
    spectrum: NDArray[np.complex128],
    scaling: SpectrumScaling,
    window: NDArray[np.float64] | None,
    time_length_samples: int,
    sampling_rate_hz: int,
) -> NDArray[np.complex128]:
    """Compute the cross-spectral matrix from a multichannel complex spectrum.
    It is assumed that the input spectrum has no scaling, i.e., FFTBackward
    normalization.

    Parameters
    ----------
    spectrum : NDArray[np.complex128]
        Complex spectrum from which to compute the cross-spectral matrix.
    scaling : SpectrumScaling
        Output scaling.
    window : NDArray[np.float64], None
        Time window if it has been applied.
    time_length_samples : int
        Length of the time data (of the FFT) of the spectrum.
    sampling_rate_hz : int
        Sampling rate.

    Returns
    -------
    np.complex128
        Cross-spectral matrix with shape (frequency, channels, channels).

    Notes
    -----
    - The matrix always contains squared quantities: the amplitude scalings
      use the square of their factor.

    """
    if window is not None:
        assert window.shape[1] == spectrum.shape[1], "Number of channels does not match"

    number_of_channels = spectrum.shape[1]
    csm = np.zeros(
        (
            spectrum.shape[0],
            number_of_channels,
            number_of_channels,
        ),
        dtype=np.complex128,
    )
    for ind1 in range(number_of_channels):
        for ind2 in range(ind1, number_of_channels):
            # Complex conjugate second signal and not first (like transposing
            # the matrix)
            csm[:, ind2, ind1] = spectrum[:, ind1].conjugate() * spectrum[:, ind2]
            # Half for summing the csm
            if ind1 == ind2:
                csm[:, ind1, ind2] *= 0.5
    csm += np.swapaxes(csm, 1, 2).conjugate()

    # Fix DC and Nyquist because one-sided
    if scaling.has_physical_units():
        csm[0, ...] /= 2.0
        if time_length_samples % 2 == 0:
            csm[-1, ...] /= 2.0

    # Each channel can have its own window, and thus its own factor
    factor = _get_power_scaling_factor(
        scaling, time_length_samples, sampling_rate_hz, window
    )
    factor = np.broadcast_to(np.squeeze(factor), number_of_channels)
    csm *= np.sqrt(np.outer(factor, factor))
    return csm
