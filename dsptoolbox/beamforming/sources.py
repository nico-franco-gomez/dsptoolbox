"""
Simulated sources
"""

from __future__ import annotations

from warnings import warn

import numpy as np
from numpy.typing import NDArray

from ..classes import Signal
from .geometry import MicArray


class MonopoleSource:
    """Base class for all sources. It has a monopole characteristic by
    default.

    """

    def __init__(self, signal: Signal, coordinates: NDArray[np.float64]) -> None:
        """Constructor for a monopole source. It is defined by an emitted
        signal and spatial coordinates. Its emission characteristic is
        omnidirectional.

        Parameters
        ----------
        signal : `Signal`
            Emitted signal by the source. It is restricted to one channel.
        coordinates : array-like
            Array with room coordinates (in meters) defining source's position
            with shape (x, y, z).

        """
        assert signal.number_of_channels == 1, (
            "Only signals with a single channel are supported"
        )
        coordinates = np.squeeze(coordinates)
        assert len(coordinates) == 3 and coordinates.ndim == 1, (
            "Coordinates should have exactly three values"
        )
        self.emitted_signal = signal
        self.coordinates = coordinates

    def get_signals_on_array(self, mics: MicArray, c: float = 343) -> Signal:
        """Simulate transmission of emitted signal onto microphone array.

        Parameters
        ----------
        mics : `MicArray`
            Microphone array.
        c : float, optional
            Speed of sound in m/s. Default: 343.

        Returns
        -------
        multi_channel_signal : `Signal`
            Multi-channel signal corresponding array's microphones.

        """
        distances = mics.get_distances_to_point(self.coordinates)
        delays = distances / c

        multi_channel_signal = self.emitted_signal.copy()
        for i in range(len(distances)):
            # Delay
            ns = self.emitted_signal.fractional_delay(delays[i], keep_length=True)
            # Amplitude scaling - 1 on point and decays with distance
            ns.time_data = ns.time_data / (1.0 + distances[i])
            # Append to final signal
            multi_channel_signal = multi_channel_signal.append_signals(
                [ns], allow_padding_trimming=True
            )
        # Remove original signal
        multi_channel_signal = multi_channel_signal.remove_channel(0)
        return multi_channel_signal


def mix_sources_on_array(
    sources: list | MonopoleSource, mics: MicArray, c: float = 343
) -> Signal:
    """This function takes in a list containing multiple sources and gives back
    the multi-channel signal on the array of the combined sources.

    Parameters
    ----------
    sources : list or `MonopoleSource`
        List containing sources of object type `MonopoleSource`. It is also
        possible to pass a Source directly.
    mics : `MicArray`
        Microphone array on which to mixed the sources.
    c : float, optional
        Speed of sound in m/s. Default: 343.

    Returns
    -------
    multi_channel_sig : `Signal`
        Multi-channel signal containing combined source's signals.

    """
    # Convert to list if only Monopole source is passed
    all_sources = [sources] if isinstance(sources, MonopoleSource) else list(sources)
    assert len(all_sources) > 0, "There must be at least one source to project on array"
    assert all([type(i) is MonopoleSource for i in all_sources]), (
        "All sources in list should be of type Source"
    )
    # Take first source
    multi_channel_sig = all_sources[0].get_signals_on_array(mics, c)
    total_length_samples = multi_channel_sig.time_data.shape[0]

    # Add all other sources progressively checking for shortest duration
    for s in all_sources[1:]:
        # Warning if lengths do not match
        if total_length_samples != s.emitted_signal.time_data.shape[0]:
            warn(
                "Emitted signals from sources differ in length. Trimming to "
                "shortest will be done",
                stacklevel=2,
            )
            total_length_samples = min(
                total_length_samples, s.emitted_signal.time_data.shape[0]
            )
            multi_channel_sig = multi_channel_sig.pad_trim(total_length_samples)
            s.emitted_signal = s.emitted_signal.pad_trim(total_length_samples)
        # Add to multi-channel data
        ns = s.get_signals_on_array(mics, c)
        multi_channel_sig.time_data = multi_channel_sig.time_data + ns.time_data
    return multi_channel_sig
