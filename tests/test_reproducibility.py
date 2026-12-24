"""
Every stochastic entry point must accept an `rng` argument and produce
bit-identical output for the same seed.
"""

import numpy as np
import pytest

import dsptoolbox as dsp


class TestReproducibility:
    fs = 8_000

    def test_noise_is_reproducible(self):
        def make(rng):
            return dsp.generators.noise(
                length_seconds=0.5,
                sampling_rate_hz=self.fs,
                number_of_channels=2,
                fade=None,
                rng=rng,
            ).time_data

        np.testing.assert_array_equal(make(1234), make(1234))
        assert not np.array_equal(make(1234), make(4321))

    def test_noise_accepts_a_generator_and_advances_it(self):
        generator = np.random.default_rng(7)
        first = dsp.generators.noise(
            length_seconds=0.2, sampling_rate_hz=self.fs, fade=None, rng=generator
        ).time_data
        second = dsp.generators.noise(
            length_seconds=0.2, sampling_rate_hz=self.fs, fade=None, rng=generator
        ).time_data
        assert not np.array_equal(first, second)

        np.testing.assert_array_equal(
            first,
            dsp.generators.noise(
                length_seconds=0.2,
                sampling_rate_hz=self.fs,
                fade=None,
                rng=np.random.default_rng(7),
            ).time_data,
        )

    def test_uncorrelated_oscillator_is_reproducible(self):
        def make(rng):
            return dsp.generators.oscillator(
                frequency_hz=440.0,
                sampling_rate_hz=self.fs,
                length_seconds=0.2,
                number_of_channels=3,
                uncorrelated=True,
                fade=None,
                rng=rng,
            ).time_data

        np.testing.assert_array_equal(make(11), make(11))
        assert not np.array_equal(make(11), make(12))

    @pytest.mark.parametrize(
        "mode, amplitude",
        [
            (dsp.generators.WaveForm.Sawtooth, lambda k: 1 / k),
            (dsp.generators.WaveForm.Square, lambda k: (k % 2) / k),
            (dsp.generators.WaveForm.Triangle, lambda k: (k % 2) / k**2),
        ],
    )
    def test_uncorrelated_oscillator_has_a_phase_per_harmonic(self, mode, amplitude):
        """The magnitudes of the harmonics stay, their phases are independent."""

        def spectrum(uncorrelated):
            td = dsp.generators.oscillator(
                100.0,
                8000,
                1.0,
                mode,
                number_of_channels=2,
                uncorrelated=uncorrelated,
                fade=None,
                rng=1,
            ).time_data
            return np.fft.rfft(td, axis=0)[100:4000:100]

        k = np.arange(1, 40)
        sp, plain = spectrum(True), spectrum(False)
        for x in (sp, plain):
            np.testing.assert_allclose(
                np.abs(x) / np.abs(x[0]),
                np.repeat(amplitude(k)[:, None], 2, axis=1),
                atol=1e-9,
            )
        used = amplitude(k) > 0
        shift = np.angle(sp[used] / plain[used])
        assert np.all(np.std(shift, axis=0) > 0.5)
        assert np.std(shift[:, 0] - shift[:, 1]) > 0.5

    @pytest.mark.parametrize("truncate", [False, True])
    def test_dither_of_a_complex_signal(self, truncate):
        """Both parts get their own noise and the same treatment."""
        rng = np.random.default_rng(0)
        x = rng.uniform(-0.5, 0.5, (2000, 2)) + 1j * rng.uniform(-0.5, 0.5, (2000, 2))
        epsilon = 2.0**-10
        out = dsp.Signal(None, x, self.fs).dither(
            epsilon=epsilon, truncate=truncate, rng=3
        )
        real = dsp.Signal(None, x.real, self.fs).dither(
            epsilon=epsilon, truncate=truncate, rng=3
        )
        np.testing.assert_array_equal(out.time_data, real.time_data)
        noise = [out.time_data - x.real, out.time_data_imaginary - x.imag]
        for part in noise:  # variance of the triangular distribution
            assert np.std(part) == pytest.approx(epsilon / 6**0.5, rel=0.05)
        assert abs(np.corrcoef(noise[0].ravel(), noise[1].ravel())[0, 1]) < 0.06
        if truncate:
            imaginary = out.time_data_imaginary
            np.testing.assert_array_equal(imaginary, imaginary.astype(np.float16))

    def test_dither_is_reproducible(self):
        base = dsp.Signal(
            None, np.random.default_rng(0).normal(0, 0.1, (512, 2)), self.fs
        )
        for triangular in (True, False):
            first = base.dither(triangular_distribution=triangular, rng=99)
            second = base.dither(triangular_distribution=triangular, rng=99)
            other = base.dither(triangular_distribution=triangular, rng=100)
            np.testing.assert_array_equal(first.time_data, second.time_data)
            assert not np.array_equal(first.time_data, other.time_data)

    def test_lfo_random_phase_is_reproducible(self):
        def make(rng):
            return dsp.effects.LFO(
                5.0, dsp.effects.Waveform.Harmonic, random_phase=True, rng=rng
            ).get_waveform(self.fs, 400)

        np.testing.assert_array_equal(make(3), make(3))
        assert not np.array_equal(make(3), make(4))

    def test_lpc_synthesis_is_reproducible(self):
        sig = dsp.generators.noise(
            length_seconds=0.3, sampling_rate_hz=self.fs, fade=None, rng=0
        )

        def make(rng):
            return dsp.transforms.lpc(
                sig,
                order=8,
                window_length_samples=256,
                synthesize_encoded_signal=True,
                rng=rng,
            )[2].time_data

        np.testing.assert_array_equal(make(5), make(5))
        assert not np.array_equal(make(5), make(6))

    def test_synthetic_rir_noise_tail_is_reproducible(self):
        room = dsp.room_acoustics.ShoeboxRoom([3.0, 4.0, 2.5], t60_s=0.15)

        def make(rng):
            return dsp.room_acoustics.generate_synthetic_rir(
                room=room,
                source_position=[1.0, 1.0, 1.0],
                receiver_position=[2.0, 3.0, 1.5],
                sampling_rate_hz=self.fs,
                total_length_seconds=0.2,
                add_noise_reverberant_tail=True,
                max_order=6,
                rng=rng,
            ).time_data

        np.testing.assert_array_equal(make(21), make(21))
        assert not np.array_equal(make(21), make(22))
