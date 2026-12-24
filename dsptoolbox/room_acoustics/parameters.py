"""
Room acoustics descriptors
"""

import numpy as np
from numpy.typing import NDArray

from ..classes import MultiBandSignal, Signal
from ..filterbanks import fractional_octave_bands
from ..helpers.gain_and_level import to_db
from ..standard.enums import FilterBankMode
from ..transfer_functions.windowing import _trim_ir
from .energy_decay import reverb_time
from .enums import RoomAcousticsDescriptor
from .room_impulse_response import _find_ir_start


def _d50_from_rir(td: NDArray[np.float64], fs: int, automatic_trimming: bool) -> float:
    """Compute definition D50 from a given RIR (1D-Array).

    Parameters
    ----------
    td : NDArray[np.float64]
        IR.
    fs : int
        Sampling rate in Hz.
    automatic_trimming : bool
        When `True`, the RIR is trimmed before computing.

    Returns
    -------
    float
        Definition D50 (no unit).

    """
    assert td.ndim == 1, "Only supported for 1D-Arrays"
    ind = _find_ir_start(td)
    td = td[ind:]
    window = int(50e-3 * fs)
    if automatic_trimming:
        _, stop, _ = _trim_ir(
            td,
            fs,
            0,
        )
        stop = np.max([window, stop])
    else:
        stop = len(td)
    td **= 2
    return np.sum(td[:window]) / np.sum(td[:stop])


def _c80_from_rir(td: NDArray[np.float64], fs: int, automatic_trimming: bool) -> float:
    """Compute clarity C80 from a given RIR (1D-Array).

    Parameters
    ----------
    td : NDArray[np.float64]
        IR.
    fs : int
        Sampling rate in Hz.
    automatic_trimming : bool
        When `True`, the RIR is trimmed before computing.

    Returns
    -------
    float
        Clarity C80 in dB.

    """
    assert td.ndim == 1, "Only supported for 1D-Arrays"
    # Trim IR
    ind = _find_ir_start(td)
    td = td[ind:]
    # Time window
    window = int(80e-3 * fs)
    if automatic_trimming:
        _, stop, _ = _trim_ir(
            td,
            fs,
            0,
        )
        stop = np.max([window, stop])
    else:
        stop = len(td)
    td **= 2
    return to_db(np.sum(td[:window]) / np.sum(td[window:stop]), False)


def _ts_from_rir(td: NDArray[np.float64], fs: int, automatic_trimming: bool) -> float:
    """Compute center time from a given RIR (1D-Array).

    Parameters
    ----------
    td : NDArray[np.float64]
        IR.
    fs : int
        Sampling rate in Hz.
    automatic_trimming : bool
        When `True`, the RIR is trimmed before computing.

    Returns
    -------
    float
        Center time (in seconds).

    """
    assert td.ndim == 1, "Only supported for 1D-Arrays"
    # Trim IR
    ind = _find_ir_start(td)
    td = td[ind:]

    if automatic_trimming:
        _, stop, _ = _trim_ir(
            td,
            fs,
            0,
        )
    else:
        stop = len(td)

    td = td[:stop] ** 2

    time_vec = np.arange(len(td), dtype=np.float64) / fs
    return np.sum(td * time_vec) / np.sum(td)


def descriptors(
    rir: Signal | MultiBandSignal,
    descriptor: RoomAcousticsDescriptor,
    automatic_trimming_rir: bool = True,
) -> NDArray[np.float64]:
    """Returns a desired room acoustics descriptor from an RIR.

    Parameters
    ----------
    rir : `ImpulseResponse` or `MultiBandSignal`
        Room impulse response. If it is a multi-channel signal, the descriptor
        given back has the shape (channel). If it is a `MultiBandSignal`,
        the descriptor has shape (band, channel).
    descriptor : RoomAcousticsDescriptor
        This defines the descriptor to be computed.
    automatic_trimming_rir : bool, optional
        When `True`, the RIR is automatically trimmed after a certain energy
        threshold relative to the peak value has been surpassed. See notes
        for details on the algorithm. This parameter is ignored when computing
        the bass ratio. Default: `True`.

    Returns
    -------
    output_descriptor : NDArray[np.float64]
        Array containing the output descriptor. If RIR is a `Signal`,
        it has shape (channel). If RIR is a `MultiBandSignal`, the array has
        shape (band, channel).

    Notes
    -----
    - For defining the ending of the IR automatically, `trim_rir` is used.
      Refer to the documentation for more details.

    """
    if isinstance(rir, Signal):
        if descriptor == RoomAcousticsDescriptor.D50:
            func = _d50_from_rir
        elif descriptor == RoomAcousticsDescriptor.C80:
            func = _c80_from_rir
        elif descriptor == RoomAcousticsDescriptor.CenterTime:
            func = _ts_from_rir
        else:
            # Bass ratio
            return _bass_ratio(rir)

        desc = np.zeros(rir.number_of_channels)
        for ch in range(rir.number_of_channels):
            desc[ch] = func(
                rir.time_data[:, ch].copy(),
                rir.sampling_rate_hz,
                automatic_trimming_rir,
            )
    elif type(rir) is MultiBandSignal:
        assert descriptor != RoomAcousticsDescriptor.BassRatio, (
            "Bass-ratio is not a valid descriptor to be used on a "
            + "MultiBandSignal. Pass a RIR as Signal to compute it"
        )
        desc = np.zeros((rir.number_of_bands, rir.number_of_channels))
        for ind, b in enumerate(rir):
            desc[ind, :] = descriptors(b, descriptor, automatic_trimming_rir)
    else:
        raise TypeError("RIR must be of type Signal or MultiBandSignal")
    return desc


def _bass_ratio(rir: Signal) -> NDArray[np.float64]:
    """Core computation of bass ratio.

    Parameters
    ----------
    rir : `ImpulseResponse`
        RIR.

    Returns
    -------
    br : NDArray[np.float64]
        Bass ratio per channel.

    """
    fb = fractional_octave_bands(
        (125, 1000), filter_order=10, sampling_rate_hz=rir.sampling_rate_hz
    )[0]
    rir_multi = fb.filter_signal(rir, FilterBankMode.Parallel, zero_phase=True)
    rt, _ = reverb_time(rir_multi)
    br = np.zeros(rir.number_of_channels)
    for ch in range(rir.number_of_channels):
        br[ch] = (rt[0, ch] + rt[1, ch]) / (rt[2, ch] + rt[3, ch])
    return br
