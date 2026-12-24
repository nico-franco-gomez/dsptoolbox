"""
Tests for the MultiBandSignal class.
"""

import pickle
import tempfile
from os.path import join

import numpy as np
import pytest

import dsptoolbox as dsp

_rng = np.random.default_rng(7)


class TestMultiBandSignal:
    fs = 44100
    s = dsp.Signal(None, _rng.normal(0, 0.01, (fs * 3, 3)), fs)
    fb = dsp.filterbanks.auditory_filters_gammatone(
        frequency_range_hz=(500, 1200), sampling_rate_hz=fs
    )

    def get_mb(self) -> dsp.MultiBandSignal:
        return self.fb.filter_signal(self.s, dsp.FilterBankMode.Parallel)

    def test_create_and_general_functionalities(self):
        mbs = dsp.MultiBandSignal(
            bands=[self.s, self.s],
            same_sampling_rate=True,
            info=dict(information="test filter bank"),
        )
        assert mbs.number_of_bands == 2
        assert mbs.number_of_channels == self.s.number_of_channels
        assert mbs.sampling_rate_hz == self.s.sampling_rate_hz

        mbs = mbs.add_band(self.s)
        assert mbs.number_of_bands == 3
        assert mbs.number_of_channels == self.s.number_of_channels
        assert mbs.sampling_rate_hz == self.s.sampling_rate_hz
        mbs = mbs.remove_band(0)
        assert mbs.number_of_bands == 2
        assert mbs.number_of_channels == self.s.number_of_channels
        mbs = mbs.swap_bands([1, 0])
        mbs.show_info()
        print(mbs)
        mbs.copy()

        with pytest.raises(AssertionError):
            mbs.remove_band(4)
        with pytest.raises(AssertionError):
            mbs.swap_bands([1, 1])
        with pytest.raises(AssertionError):
            mbs.swap_bands([5, 0])
        with pytest.raises(AssertionError):
            # Inconsistent data in regards to complex values
            s2 = self.s.copy()
            s2.time_data = s2.time_data + 1j
            mbs = dsp.MultiBandSignal(
                bands=[self.s, s2],
                same_sampling_rate=True,
                info=dict(information="test filter bank"),
            )

        # Create from filter bank
        mbs = self.fb.filter_signal(self.s, dsp.FilterBankMode.Parallel)
        assert type(mbs) is dsp.MultiBandSignal

    def test_save_signal_round_trip_and_format_checking(self):
        mbs = self.get_mb()
        with tempfile.TemporaryDirectory() as d:
            mbs.save_signal(join(d, "with_ext.pkl"))
            with open(join(d, "with_ext.pkl"), "rb") as fh:
                reloaded = pickle.load(fh)
            assert reloaded.number_of_bands == mbs.number_of_bands
            assert reloaded.number_of_channels == mbs.number_of_channels

            # The extension is required and has to match
            with pytest.raises(ValueError):
                mbs.save_signal(join(d, "no_ext"))
            with pytest.raises(ValueError):
                mbs.save_signal(join(d, "wrong_ext.txt"))

    def test_collapse(self):
        td = self.s.time_data.copy()
        mbs = dsp.MultiBandSignal(
            bands=[self.s, self.s],
            same_sampling_rate=True,
            info=dict(information="test filter bank"),
        )
        mbs_ = mbs.collapse()

        assert np.all(mbs_.time_data == td + td)

    def test_pop_band_returns_the_removed_band(self):
        mbs = dsp.MultiBandSignal(bands=[self.s, self.s.apply_gain(-6.0)])

        new_mbs, removed = mbs.pop_band()
        assert new_mbs.number_of_bands == 1
        np.testing.assert_array_equal(removed.time_data, mbs.bands[1].time_data)
        np.testing.assert_array_equal(
            mbs.remove_band().bands[0].time_data, mbs.bands[0].time_data
        )

    def test_get_all_bands(self):
        mbs = dsp.MultiBandSignal(
            bands=[self.s, self.s],
            same_sampling_rate=True,
            info=dict(information="test filter bank"),
        )
        mbs_ = mbs.get_all_bands(0)
        assert type(mbs_) is dsp.Signal
        # Number of channels has to match number of bands
        assert mbs_.number_of_channels == mbs.number_of_bands

    def test_get_all_bands_multirate(self):
        s2 = self.s.resample(self.s.sampling_rate_hz // 2)
        mbs = dsp.MultiBandSignal(bands=[self.s, s2], same_sampling_rate=False)

        with pytest.raises(AssertionError):
            mbs.get_all_bands(0)

        time_data, sampling_rates_hz = mbs.get_all_bands_multirate(0)
        assert np.all(time_data[0] == self.s.time_data[:, 0])
        assert np.all(time_data[1] == s2.time_data[:, 0])
        assert sampling_rates_hz == [
            self.s.sampling_rate_hz,
            s2.sampling_rate_hz,
        ]

    def test_get_all_time_data(self):
        mbs = dsp.MultiBandSignal(
            bands=[self.s, self.s],
            same_sampling_rate=True,
            info=dict(information="test filter bank"),
        )
        td, fs = mbs.get_all_time_data()

        td_s = self.s.time_data
        td_s = np.concatenate([td_s[:, None, :], td_s[:, None, :]], axis=1)

        assert np.all(td == td_s)
        assert fs == self.s.sampling_rate_hz

        # Complex time data
        s2 = self.s.copy()
        s2.time_data = s2.time_data + 1j
        mbs = dsp.MultiBandSignal(
            bands=[s2, s2],
            same_sampling_rate=True,
            info=dict(information="test filter bank"),
        )
        td, fs = mbs.get_all_time_data()

        td_s = s2.time_data + 1j * s2.time_data_imaginary
        td_s = np.concatenate([td_s[:, None, :], td_s[:, None, :]], axis=1)

        assert np.all(td == td_s)
        assert fs == self.s.sampling_rate_hz

        # Multirate
        s2 = self.s.resample(self.s.sampling_rate_hz // 2)
        mbs = dsp.MultiBandSignal(
            bands=[self.s, s2],
            same_sampling_rate=False,
            info=dict(information="test filter bank"),
        )
        tds = mbs.get_all_time_data_multirate()
        with pytest.raises(AssertionError):
            mbs.get_all_time_data()

        assert np.all(tds[0][0] == self.s.time_data)
        assert np.all(tds[1][0] == s2.time_data)

        assert np.all(tds[0][1] == self.s.sampling_rate_hz)
        assert np.all(tds[1][1] == s2.sampling_rate_hz)

    def test_multirate(self):
        s2 = self.s.resample(self.s.sampling_rate_hz // 2)

        # Parameter same sampling rate has to be False
        with pytest.raises(AssertionError):
            mbs = dsp.MultiBandSignal(
                bands=[self.s, s2],
                same_sampling_rate=True,
                info=dict(information="test filter bank"),
            )

        mbs = dsp.MultiBandSignal(
            bands=[self.s, s2],
            same_sampling_rate=False,
            info=dict(information="test filter bank"),
        )
        assert mbs.number_of_bands == 2
        assert mbs.number_of_channels == self.s.number_of_channels
        assert np.all(
            mbs.sampling_rate_hz == [self.s.sampling_rate_hz, s2.sampling_rate_hz]
        )

        mbs = mbs.add_band(self.s)
        assert mbs.number_of_bands == 3
        assert mbs.number_of_channels == self.s.number_of_channels
        assert np.all(
            mbs.sampling_rate_hz
            == [
                self.s.sampling_rate_hz,
                s2.sampling_rate_hz,
                self.s.sampling_rate_hz,
            ]
        )

        mbs = mbs.remove_band(0)
        assert mbs.number_of_bands == 2
        assert mbs.number_of_channels == self.s.number_of_channels
        assert np.all(
            mbs.sampling_rate_hz == [s2.sampling_rate_hz, self.s.sampling_rate_hz]
        )

        mbs = mbs.swap_bands([1, 0])
        assert mbs.number_of_bands == 2
        assert len(mbs) == 2
        assert mbs.number_of_channels == self.s.number_of_channels
        assert np.all(
            mbs.sampling_rate_hz == [self.s.sampling_rate_hz, s2.sampling_rate_hz]
        )
        mbs.show_info()

    def test_iterator(self):
        mbs = dsp.MultiBandSignal(
            bands=[self.s, self.s],
            same_sampling_rate=True,
            info=dict(information="test filter bank"),
        )
        for n in mbs:
            assert type(n) is dsp.Signal

    def test_multibandsignal_properties(self):
        mb = self.get_mb()

        # Get
        _ = mb.length_seconds
        _ = mb.number_of_bands
        _ = mb.number_of_channels
        _ = mb.length_samples

        _ = mb.bands

        # Read-only properties
        with pytest.raises(AttributeError):
            mb.length_seconds = 1.0
        with pytest.raises(AttributeError):
            mb.number_of_bands = 1
        with pytest.raises(AttributeError):
            mb.number_of_channels = 1
        with pytest.raises(AttributeError):
            mb.length_samples = 1

    def test_collapse_does_not_modify_bands(self):
        """`collapse` must not accumulate into the first band's array.

        A real-valued filter bank is used on purpose: the complex branch
        allocates its own accumulator and never had the defect.

        """
        crossover = dsp.filterbanks.linkwitz_riley_crossovers([1000], [4], self.fs)
        mb = crossover.filter_signal(self.s, dsp.FilterBankMode.Parallel)
        assert not mb.bands[0].is_complex_signal

        first_band = mb.bands[0].time_data.copy()
        collapsed = mb.collapse()
        np.testing.assert_array_equal(first_band, mb.bands[0].time_data)
        np.testing.assert_allclose(
            collapsed.time_data,
            sum(band.time_data for band in mb.bands),
            atol=1e-12,
        )

        # A second call must give the same result
        np.testing.assert_allclose(
            collapsed.time_data, mb.collapse().time_data, atol=1e-12
        )

    def test_sampling_rate_count_must_match_bands(self):
        mb = self.get_mb()
        mb.same_sampling_rate = False
        with pytest.raises(AssertionError):
            mb.sampling_rate_hz = [self.fs] * (mb.number_of_bands + 1)

    def test_metadata_str_underline_matches_header(self):
        mb = self.get_mb()
        lines = mb.metadata_str.splitlines()
        assert lines[1] == "\u2013" * len(lines[0])

    def test_channel_operations_from_multichannel_base(self):
        mbs = dsp.MultiBandSignal([self.s, self.s.apply_gain(-6.0)])

        assert mbs.remove_channel().number_of_channels == self.s.number_of_channels - 1
        assert mbs.get_channels([0, 1]).number_of_channels == 2
        assert mbs.sum_channels().number_of_channels == 1

        swapped = mbs.swap_channels(np.arange(self.s.number_of_channels)[::-1])
        np.testing.assert_array_equal(
            swapped.bands[0].time_data, self.s.time_data[:, ::-1]
        )

    def test_empty_multiband_signal_has_no_channels(self):
        assert dsp.MultiBandSignal().number_of_channels == 0

    def test_resample_fade_and_trim(self):
        mbs = dsp.MultiBandSignal([self.s, self.s.apply_gain(-6.0)])

        resampled = mbs.resample(self.s.sampling_rate_hz // 2)
        assert resampled.sampling_rate_hz == self.s.sampling_rate_hz // 2
        assert resampled.number_of_bands == mbs.number_of_bands

        faded = mbs.fade(dsp.FadeType.Linear)
        np.testing.assert_allclose(faded.bands[0].time_data[0], 0.0, atol=1e-12)

        padded = mbs.pad_trim(mbs.length_samples + 200, in_the_end=True)
        trimmed, start, stop = padded.trim_with_level_threshold(-60.0)
        assert start >= 0 and stop <= padded.length_samples
        assert trimmed.number_of_bands == mbs.number_of_bands

    def test_trim_with_level_threshold_matches_signal(self):
        """Every band is cut at the same boundaries, and the boundaries are
        the ones `Signal.trim_with_level_threshold` would use."""
        td = np.zeros((4000, 1))
        td[1000:3000] = np.random.default_rng(0).normal(0, 0.1, (2000, 1))
        s = dsp.Signal(None, td, self.fs)
        mbs = dsp.MultiBandSignal([s, s.apply_gain(-6.0)])

        trimmed, start, stop = mbs.trim_with_level_threshold(-60.0)
        reference, ref_start, ref_stop = s.trim_with_level_threshold(-60.0)

        assert (start, stop) == (ref_start, ref_stop)
        np.testing.assert_array_equal(trimmed.bands[0].time_data, reference.time_data)
        assert trimmed.bands[1].length_samples == trimmed.bands[0].length_samples


class TestMultiBandProcessing:
    fs_hz = 8000
    rng = np.random.default_rng(5)
    data = (rng.normal(0.02, 0.1, (400, 2)), rng.normal(-0.01, 0.02, (400, 2)))

    def _multiband(self):
        return dsp.MultiBandSignal(
            [dsp.Signal(None, td, self.fs_hz) for td in self.data]
        )

    def test_collapse_is_the_sum_of_the_bands(self):
        np.testing.assert_allclose(
            self._multiband().collapse().time_data, self.data[0] + self.data[1]
        )

    def test_bands_are_processed_like_single_signals(self):
        """Delay, detrending and gain act on each band, not only on the first."""
        multiband = self._multiband()
        for name, arguments in (
            ("delay", (13,)),
            ("detrend", (1,)),
            ("apply_gain", (-3.0,)),
            ("pad_trim", (300,)),
        ):
            result = getattr(multiband, name)(*arguments)
            assert result.number_of_bands == 2
            for band, td in zip(result.bands, self.data, strict=True):
                single = dsp.Signal(None, td, self.fs_hz)
                expected = getattr(single, name)(*arguments)
                np.testing.assert_allclose(
                    band.time_data, expected.time_data, atol=1e-14, err_msg=name
                )
