"""
Tests for `spectral_deconvolve`, `compute_transfer_function`, and
`average_irs`.
"""

import os
from os.path import join

import numpy as np
import pytest

import dsptoolbox as dsp


class TestTransferFunctionsModule:
    y_m = dsp.Signal(
        join(os.path.dirname(__file__), "..", "..", "example_data", "chirp_mono.wav")
    )
    y_st = dsp.Signal(
        join(os.path.dirname(__file__), "..", "..", "example_data", "chirp_stereo.wav")
    )
    x = dsp.Signal(
        join(os.path.dirname(__file__), "..", "..", "example_data", "chirp.wav")
    )

    def test_deconvolve(self):
        # Regularized
        dsp.transfer_functions.spectral_deconvolve(
            self.y_m,
            self.x,
            apply_regularization=True,
            start_stop_hz=None,
            threshold_db=-30,
            padding=False,
            keep_original_length=False,
        )
        dsp.transfer_functions.spectral_deconvolve(
            self.y_st,
            self.x,
            apply_regularization=True,
            start_stop_hz=None,
            threshold_db=-30,
            padding=False,
            keep_original_length=False,
        )
        dsp.transfer_functions.spectral_deconvolve(
            self.y_st,
            self.x,
            apply_regularization=True,
            start_stop_hz=[30, 15e3],
            threshold_db=None,
            padding=False,
            keep_original_length=False,
        )
        # Standard (no regularization)
        dsp.transfer_functions.spectral_deconvolve(
            self.y_m,
            self.x,
            apply_regularization=False,
            start_stop_hz=None,
            threshold_db=None,
            padding=False,
            keep_original_length=False,
        )
        dsp.transfer_functions.spectral_deconvolve(
            self.y_m,
            self.x,
            apply_regularization=False,
            start_stop_hz=None,
            threshold_db=None,
            padding=True,
            keep_original_length=False,
        )
        dsp.transfer_functions.spectral_deconvolve(
            self.y_m,
            self.x,
            apply_regularization=False,
            start_stop_hz=None,
            threshold_db=None,
            padding=True,
            keep_original_length=True,
        )

    def test_spectral_deconvolve_self_deconvolution_is_unit_impulse(self):
        """Deconvolving a signal with itself (`H = X/X`) should produce an
        exact unit impulse at sample 0 when regularization is disabled.

        """
        fs = 8_000
        n = 4_096
        rng = np.random.default_rng(0)
        x = rng.normal(0, 1, n)
        sig = dsp.Signal(None, x[:, None], fs)

        h = dsp.transfer_functions.spectral_deconvolve(
            sig,
            sig,
            apply_regularization=False,
            start_stop_hz=None,
            threshold_db=None,
            padding=False,
            keep_original_length=False,
        )
        expected = np.zeros(n)
        expected[0] = 1.0
        np.testing.assert_allclose(h.time_data[:, 0], expected, atol=1e-9)

    def test_spectral_deconvolve_recovers_delay_for_any_length(self):
        """A delayed copy must deconvolve to an impulse at the delay for
        lengths that are not fast FFT lengths, with and without padding and
        regularization. The spectra used to have the fast FFT length while
        the inverse FFT used the signal length, which smeared the IR.

        """
        fs = 8_000
        delay = 37
        rng = np.random.default_rng(1)
        for n in (1_009, 3_001, 4_096):
            x = np.zeros(n)
            x[: n // 2] = rng.normal(0, 1, n // 2)
            y = np.roll(x, delay)
            for padding in (False, True):
                for regularization, start_stop in ((False, None), (True, [50, 3_000])):
                    h = dsp.transfer_functions.spectral_deconvolve(
                        dsp.Signal(None, y, fs),
                        dsp.Signal(None, x, fs),
                        apply_regularization=regularization,
                        start_stop_hz=start_stop,
                        padding=padding,
                    ).time_data[:, 0]
                    assert int(np.argmax(np.abs(h))) == delay
                    if not regularization:
                        expected = np.zeros(h.size)
                        expected[delay] = 1.0
                        np.testing.assert_allclose(h, expected, atol=1e-8)

    def test_spectral_deconvolve_ignores_spectrum_parameters(self):
        """The result does not depend on the signals' spectrum scaling."""
        fs = 8_000
        rng = np.random.default_rng(2)
        x = rng.normal(0, 1, 1_000)
        y = np.roll(x, 10)
        reference = dsp.transfer_functions.spectral_deconvolve(
            dsp.Signal(None, y, fs), dsp.Signal(None, x, fs), apply_regularization=False
        )
        num = dsp.Signal(None, y, fs)
        num.spectrum_scaling = dsp.SpectrumScaling.AmplitudeSpectrum
        h = dsp.transfer_functions.spectral_deconvolve(
            num, dsp.Signal(None, x, fs), apply_regularization=False
        )
        np.testing.assert_allclose(h.time_data, reference.time_data, atol=1e-10)

    def test_compute_transfer_function(self):
        # Multi-channel
        dsp.transfer_functions.compute_transfer_function(
            self.y_st,
            self.x,
            window_length_samples=1024,
            mode=dsp.transfer_functions.TransferFunctionType.H1,
        )
        dsp.transfer_functions.compute_transfer_function(
            self.y_st,
            self.x,
            window_length_samples=1024,
            mode=dsp.transfer_functions.TransferFunctionType.H3,
        )
        # Single-channel with other windows
        h = dsp.transfer_functions.compute_transfer_function(
            self.y_m,
            self.x,
            window_length_samples=1024,
            mode=dsp.transfer_functions.TransferFunctionType.H2,
        )
        # Coherence should have been saved alongside the transfer function
        h.plot_coherence()

    @pytest.mark.parametrize(
        "mode",
        [
            dsp.transfer_functions.TransferFunctionType.H1,
            dsp.transfer_functions.TransferFunctionType.H2,
            dsp.transfer_functions.TransferFunctionType.H3,
        ],
    )
    def test_compute_transfer_function_known_system(self, mode):
        """Gain 0.5 and a delay of 3 samples: H = 0.5 exp(-j w 3). With the
        default (amplitude) spectrum scaling the estimators returned the
        square root of H."""
        fs = 48000
        x = np.random.default_rng(1).standard_normal(4 * fs)
        y = 0.5 * np.r_[np.zeros(3), x[:-3]]
        h = dsp.transfer_functions.compute_transfer_function(
            dsp.Signal(None, y, fs), dsp.Signal(None, x, fs), 4096, mode
        )
        f = h.frequency_vector_hz
        expected = 0.5 * np.exp(-2j * np.pi * f * 3 / fs)
        sel = (f > 50) & (f < 20000)
        np.testing.assert_allclose(h.spectral_data[sel, 0], expected[sel], atol=5e-3)
        np.testing.assert_allclose(h.coherence[sel, 0], 1.0, atol=5e-3)

    def test_compute_transfer_function_coherence_with_noise(self):
        """Uncorrelated output noise of the same power as the response:
        coherence 1/2 (it was its square root, ~0.71)."""
        fs = 48000
        rng = np.random.default_rng(2)
        x = rng.standard_normal(20 * fs)
        y = 0.5 * x + 0.5 * rng.standard_normal(x.size)
        h = dsp.transfer_functions.compute_transfer_function(
            dsp.Signal(None, y, fs),
            dsp.Signal(None, x, fs),
            1024,
            dsp.transfer_functions.TransferFunctionType.H1,
        )
        assert np.mean(h.coherence[10:-10, 0]) == pytest.approx(0.5, abs=0.02)
        assert np.mean(np.abs(h.spectral_data[10:-10, 0])) == pytest.approx(
            0.5, abs=0.02
        )

    def test_average_irs(self):
        h = dsp.transfer_functions.spectral_deconvolve(self.y_st, self.x)
        dsp.transfer_functions.average_irs(h, normalize_energy=True)
        dsp.transfer_functions.average_irs(h, normalize_energy=False)
        dsp.transfer_functions.average_irs(h, time_average=False)

    def test_average_irs_identical_channels_returns_same_ir(self):
        """Averaging N identical channels (no noise, `time_average=True`)
        must return exactly that same IR (round-trip identity).

        """
        fs = 8_000
        n = 512
        clean = np.zeros((n, 3))
        clean[50, :] = 1.0
        clean[51, :] = 0.5

        ir = dsp.ImpulseResponse(None, clean, fs)
        avg = dsp.transfer_functions.average_irs(
            ir, time_average=True, normalize_energy=False
        )
        np.testing.assert_allclose(avg.time_data[:, 0], clean[:, 0], atol=1e-12)

    def test_average_irs_noise_floor_shrinks_with_sqrt_n(self):
        """Averaging N repeated measurements of the same clean IR, each with
        an independent noise realization, should shrink the noise floor's
        standard deviation roughly like `noise_std / sqrt(N)` (plausibility;
        checked as an order-of-magnitude/ratio comparison, not exact).

        """
        fs = 8_000
        n = 512
        clean = np.zeros(n)
        clean[50] = 1.0
        clean[51] = 0.5
        noise_std = 0.01
        rng = np.random.default_rng(5)

        stds = {}
        for num_repetitions in (4, 64):
            td = np.zeros((n, num_repetitions))
            for i in range(num_repetitions):
                td[:, i] = clean + rng.normal(0, noise_std, n)
            ir = dsp.ImpulseResponse(None, td, fs)
            avg = dsp.transfer_functions.average_irs(
                ir, time_average=True, normalize_energy=False
            )
            # Region with no clean-signal content: pure averaged noise floor.
            stds[num_repetitions] = np.std(avg.time_data[200:, 0])

        expected_ratio = np.sqrt(64 / 4)  # 4x more repetitions -> sqrt(16)=4x
        measured_ratio = stds[4] / stds[64]
        np.testing.assert_allclose(measured_ratio, expected_ratio, rtol=0.3)

    def test_spectral_deconvolve_regularizes_each_channel(self):
        """The automatic regularization band must be found per channel."""
        fs = 44100
        low = dsp.generators.chirp(fs, range_hz=[100, 2000], length_seconds=0.5)
        high = dsp.generators.chirp(fs, range_hz=[3000, 15000], length_seconds=0.5)
        excitation = low.append_signals([high])

        both = dsp.transfer_functions.spectral_deconvolve(excitation, excitation)
        for channel in range(2):
            single = dsp.transfer_functions.spectral_deconvolve(
                excitation.get_channels(channel), excitation.get_channels(channel)
            )
            np.testing.assert_allclose(
                both.time_data[:, channel], single.time_data[:, 0], atol=1e-9
            )

    def test_average_irs_does_not_modify_input(self):
        rng = np.random.default_rng(0)
        ir = dsp.ImpulseResponse.from_time_data(
            np.stack([rng.normal(0, 0.1, 512), rng.normal(0, 0.5, 512)], axis=1),
            48000,
        )
        before = ir.time_data.copy()
        dsp.transfer_functions.average_irs(ir)
        np.testing.assert_array_equal(before, ir.time_data)

    def test_average_irs_energy_normalization_equalizes_channel_energy(self):
        """`normalize_energy` must apply the amplitude factor
        `sqrt(E_0 / E_i)`, not the energy ratio `E_i / E_0`.

        """
        fs = 8_000
        n = 512
        td = np.zeros((n, 3))
        td[50, :] = [1.0, 0.2, 3.0]
        ir = dsp.ImpulseResponse(None, td, fs, constrain_amplitude=False)

        energies = np.sum(td**2.0, axis=0)
        avg = dsp.transfer_functions.average_irs(
            ir, time_average=True, normalize_energy=True
        )
        np.testing.assert_allclose(np.sum(avg.time_data**2.0), energies[0], rtol=1e-9)

    def test_average_irs_energy_normalization_applies_in_both_branches(self):
        fs = 8_000
        n = 512
        rng = np.random.default_rng(3)
        td = rng.normal(0, 0.1, (n, 2)) * np.array([1.0, 4.0])
        ir = dsp.ImpulseResponse(None, td, fs, constrain_amplitude=False)

        for time_average in (True, False):
            on = dsp.transfer_functions.average_irs(
                ir, time_average=time_average, normalize_energy=True
            )
            off = dsp.transfer_functions.average_irs(
                ir, time_average=time_average, normalize_energy=False
            )
            assert not np.allclose(on.time_data, off.time_data)


@pytest.mark.parametrize(
    "noise_at_input, expected", [(False, (0.5, 1.0)), (True, (0.25, 0.5))]
)
def test_bias_of_the_transfer_function_estimators(noise_at_input, expected):
    """Gain of 0.5, with uncorrelated noise as strong as the signal it is added
    to. H1 is only right with noise at the output, H2 only with noise at the
    input: they are off by 1 + noise/signal. H3 is their geometric mean."""
    fs = 8000
    rng = np.random.default_rng(3)
    u = rng.normal(0, 0.1, 60 * fs)
    noise = rng.normal(0, 0.1, 60 * fs)
    x = u + noise if noise_at_input else u
    y = 0.5 * u if noise_at_input else 0.5 * (u + noise)
    kinds = dsp.transfer_functions.TransferFunctionType
    for mode, value in (
        (kinds.H1, expected[0]),
        (kinds.H2, expected[1]),
        (kinds.H3, np.sqrt(expected[0] * expected[1])),
    ):
        h = dsp.transfer_functions.compute_transfer_function(
            dsp.Signal(None, y, fs), dsp.Signal(None, x, fs), 256, mode
        )
        # About 3700 averages: standard deviation of 2 % per bin, 0.2 % of the mean
        assert np.mean(np.abs(h.spectral_data[2:-2, 0])) == pytest.approx(
            value, rel=0.01
        )
        assert np.max(np.abs(np.angle(h.spectral_data[2:-2, 0]))) < 0.1


def test_transfer_function_of_channel_pairs():
    """Several inputs: each output belongs to the input of the same channel. A
    single input belongs to all outputs."""
    fs = 8000
    x = np.random.default_rng(4).normal(0, 0.1, (fs, 2))
    gains = np.array([0.5, -2.0])
    h1 = dsp.transfer_functions.TransferFunctionType.H1
    for td_in, td_out in ((x, x * gains), (x[:, :1], x[:, :1] * gains)):
        h = dsp.transfer_functions.compute_transfer_function(
            dsp.Signal(None, td_out, fs), dsp.Signal(None, td_in, fs), 256, h1
        )
        # The first bins are affected by the detrending
        np.testing.assert_allclose(
            h.spectral_data[3:], np.tile(gains, (len(h) - 3, 1)), atol=1e-9
        )


def test_average_of_the_spectra_of_any_length():
    """1009 is a prime: the spectrum would be padded to a fast FFT length."""
    x = np.random.default_rng(1).normal(0, 0.1, 1009)
    average = dsp.transfer_functions.average_irs(
        dsp.ImpulseResponse(None, np.stack([x, x], axis=1), 8000), time_average=False
    )
    np.testing.assert_allclose(average.time_data[:, 0], x, atol=1e-12)
