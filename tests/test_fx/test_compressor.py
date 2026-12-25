"""
Tests for `dsp.effects.Compressor`.
"""

import os
from os.path import join

import numpy as np
import pytest

import dsptoolbox as dsp


class TestEffectsModule:
    speech = (
        dsp.Signal(
            join(os.path.dirname(__file__), "..", "..", "example_data", "speech.flac")
        )
    ).resample(
        8_000,
    )
    fs_hz = speech.sampling_rate_hz

    def testCompressor(self):
        comp = dsp.effects.Compressor(
            threshold_dbfs=-10,
            attack_time_ms=2,
            release_time_ms=30,
            ratio=5,
            relative_to_peak_level=True,
        )
        comp.set_advanced_parameters(
            knee_factor_db=5,
            pre_gain_db=1,
            post_gain_db=-2,
            mix_percent=99,
            automatic_make_up_gain=True,
            downward_compression=True,
        )
        comp.apply(self.speech)

        comp.set_parameters(attack_time_ms=1, ratio=3, threshold_dbfs=-10)
        comp.set_advanced_parameters(
            knee_factor_db=2,
            pre_gain_db=0,
            post_gain_db=0,
            mix_percent=99,
            automatic_make_up_gain=False,
            downward_compression=True,
        )
        comp.apply(self.speech)

        comp.show_compression()

    def testCompressorSteadyStateGainMatchesClosedForm(self):
        """For a constant-amplitude input above the threshold (hard knee),
        the compressor's attack/release EMA converges to a fixed gain
        given by the standard downward-compression formula:
        `gain_db = (threshold_db - level_db) * (1 - 1/ratio)`.

        """
        fs = 8_000
        level = 0.5
        threshold_dbfs = -20.0
        ratio = 4.0

        n_samples = 4_000
        x = np.full(n_samples, level)
        sig = dsp.Signal(None, x[:, None], fs)

        comp = dsp.effects.Compressor(
            threshold_dbfs=threshold_dbfs,
            attack_time_ms=1.0,
            release_time_ms=1.0,
            ratio=ratio,
            relative_to_peak_level=False,
        )
        comp.set_advanced_parameters(
            knee_factor_db=0,
            pre_gain_db=0,
            post_gain_db=0,
            mix_percent=100,
            automatic_make_up_gain=False,
            downward_compression=True,
        )
        out = comp.apply(sig)

        level_db = 20 * np.log10(level)
        compressed_db = threshold_dbfs + (level_db - threshold_dbfs) / ratio
        expected_gain_db = compressed_db - level_db
        expected_level = level * 10 ** (expected_gain_db / 20)

        # Attack/release time constants are ~1 ms (~8 samples); well past
        # 20 time constants the EMA has converged to numerical precision.
        steady_state = out.time_data[-500:, 0]
        np.testing.assert_allclose(steady_state, expected_level, rtol=1e-6)

    def testCompressorMixBlendsWithDrySignal(self):
        """`mix_percent` below 100 should blend the compressed signal with
        the untouched dry signal: `out = dry*(1-mix) + compressed*mix`.

        """
        fs = 8_000
        level = 0.5
        threshold_dbfs = -20.0
        ratio = 4.0
        mix_percent = 40.0

        n_samples = 4_000
        x = np.full(n_samples, level)
        sig = dsp.Signal(None, x[:, None], fs)

        def make_compressor(mix):
            comp = dsp.effects.Compressor(
                threshold_dbfs=threshold_dbfs,
                attack_time_ms=1.0,
                release_time_ms=1.0,
                ratio=ratio,
                relative_to_peak_level=False,
            )
            comp.set_advanced_parameters(
                knee_factor_db=0,
                pre_gain_db=0,
                post_gain_db=0,
                mix_percent=mix,
                automatic_make_up_gain=False,
                downward_compression=True,
            )
            return comp

        fully_compressed = make_compressor(100).apply(sig).time_data[-500:, 0]
        mixed = make_compressor(mix_percent).apply(sig).time_data[-500:, 0]

        expected_mixed = level * (1 - mix_percent / 100) + fully_compressed * (
            mix_percent / 100
        )
        np.testing.assert_allclose(mixed, expected_mixed, rtol=1e-6)

    def testCompressorInvalidParametersRaise(self):
        with pytest.raises(AssertionError):
            dsp.effects.Compressor(ratio=0.5)
        comp = dsp.effects.Compressor()
        with pytest.raises(AssertionError):
            comp.set_parameters(attack_time_ms=-1)
        with pytest.raises(AssertionError):
            comp.set_parameters(release_time_ms=-1)
        with pytest.raises(AssertionError):
            comp.set_parameters(ratio=0.9)
        with pytest.raises(AssertionError):
            comp.set_advanced_parameters(knee_factor_db=-1)
        with pytest.raises(AssertionError):
            comp.set_advanced_parameters(mix_percent=0)
        with pytest.raises(AssertionError):
            comp.set_advanced_parameters(mix_percent=150)


def test_hard_knee_upward_compression_matches_closed_form():
    """Upward compression raises what lies below the threshold: the distance to
    it is divided by the ratio. Above it, nothing changes."""
    fs_hz = 8000
    comp = dsp.effects.Compressor(
        threshold_dbfs=-20.0,
        attack_time_ms=1.0,
        release_time_ms=1.0,
        ratio=4.0,
        relative_to_peak_level=False,
    )
    comp.set_advanced_parameters(
        knee_factor_db=0.0, downward_compression=False, automatic_make_up_gain=False
    )
    for level_db, expected_db in ((-40.0, -25.0), (-10.0, -10.0)):
        # Constant magnitude, so that the level is constant as well
        x = 10 ** (level_db / 20) * (-1.0) ** np.arange(fs_hz)
        y = comp.apply(dsp.Signal(None, x, fs_hz)).time_data[:, 0]
        settled = np.abs(y[fs_hz // 2 :])
        np.testing.assert_allclose(20 * np.log10(settled), expected_db, atol=0.05)


def _compressor(knee_db=0.0, **parameters):
    comp = dsp.effects.Compressor(relative_to_peak_level=False, **parameters)
    comp.set_advanced_parameters(knee_factor_db=knee_db, automatic_make_up_gain=False)
    return comp


def test_soft_knee_matches_closed_form():
    """Downward: y = x + (1/R - 1) (x - T + W/2)^2 / (2 W) within the knee."""
    comp = _compressor(
        10.0, threshold_dbfs=-20, ratio=4, attack_time_ms=1, release_time_ms=1
    )
    for level_db, expected_db in (
        (-26.0, -26.0),
        (-20.0, -20.0 - 0.75 * 5**2 / 20),
        (-15.0, -18.75),
        (-8.0, -17.0),
    ):
        x = 10 ** (level_db / 20) * (-1.0) ** np.arange(8000)
        y = comp.apply(dsp.Signal(None, x, 8000)).time_data
        assert 20 * np.log10(abs(y[-1, 0])) == pytest.approx(expected_db, abs=1e-3)


@pytest.mark.parametrize("slow_ms, fast_ms", [(100.0, 1.0)])
def test_attack_reduces_and_release_raises_the_gain(slow_ms, fast_ms):
    fs_hz = 8000
    x = 0.01 * (-1.0) ** np.arange(fs_hz)
    x[2000:4000] *= 90
    five_ms = fs_hz // 200
    common = dict(threshold_dbfs=-20, ratio=10)
    signal = dsp.Signal(None, x, fs_hz)

    comp = _compressor(attack_time_ms=fast_ms, release_time_ms=slow_ms, **common)
    gain = comp.apply(signal).time_data[:, 0] / x
    settled = gain[3999]
    assert gain[2000 + five_ms] == pytest.approx(settled, rel=1e-3)
    assert gain[4000 + five_ms] < 2 * settled

    comp = _compressor(attack_time_ms=slow_ms, release_time_ms=fast_ms, **common)
    gain = comp.apply(signal).time_data[:, 0] / x
    assert gain[2000 + five_ms] > 0.8
    # After the decay of the level detector
    assert gain[4000 + 20 * five_ms] > 0.95


def test_gain_does_not_follow_the_waveform():
    """A steady sine is attenuated, but keeps its shape."""
    fs_hz = 48000
    n = np.arange(fs_hz // 2)
    x = 0.5 * np.sin(2 * np.pi * 1000 * n / fs_hz)
    comp = _compressor(
        threshold_dbfs=-20, ratio=4, attack_time_ms=5, release_time_ms=50
    )
    y = comp.apply(dsp.Signal(None, x, fs_hz)).time_data[-4800:, 0]
    spectrum = np.abs(np.fft.rfft(y))
    fundamental = spectrum[100]
    assert np.sqrt(np.sum(spectrum[200::100] ** 2)) < 0.01 * fundamental
    level_db = 20 * np.log10(np.max(np.abs(y)))
    assert level_db == pytest.approx(-20 + (20 * np.log10(0.5) + 20) / 4, abs=0.5)
