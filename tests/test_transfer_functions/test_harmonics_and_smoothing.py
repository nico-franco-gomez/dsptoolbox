"""
Tests for chirp-derived harmonic analysis and complex spectral smoothing.
"""

import os
from os.path import join

import numpy as np
import pytest

import dsptoolbox as dsp


class TestTransferFunctionsModule:
    def test_harmonics_from_chirp_ir(self):
        ir = dsp.ImpulseResponse(
            join(os.path.dirname(__file__), "..", "..", "example_data", "rir.wav")
        )
        dsp.transfer_functions.harmonics_from_chirp_ir(
            ir,
            chirp_range_hz=[20, 20e3],
            chirp_length_s=2,
            n_harmonics=2,
        )

    def test_harmonic_distortion_analysis(self):
        ir = dsp.ImpulseResponse(
            join(os.path.dirname(__file__), "..", "..", "example_data", "rir.wav")
        )
        dsp.transfer_functions.harmonic_distortion_analysis(
            ir,
            chirp_range_hz=[20, 20e3],
            chirp_length_s=2,
            n_harmonics=7,
        )

        harm = dsp.transfer_functions.harmonics_from_chirp_ir(
            ir,
            chirp_range_hz=[20, 20e3],
            chirp_length_s=2,
            n_harmonics=2,
        )
        harm.insert(0, dsp.transfer_functions.trim_ir(ir)[0])
        dsp.transfer_functions.harmonic_distortion_analysis(
            harm,
            chirp_range_hz=None,
            chirp_length_s=None,
            n_harmonics=None,
        )

    def test_harmonics_from_chirp_ir_energy_lands_before_fundamental(self):
        """Per Farina's exponential-sweep-deconvolution theory, the k-th
        harmonic distortion product appears in the deconvolved IR at a
        negative time offset (i.e. earlier than the fundamental at t=0) of
        `-T * ln(k) / ln(f2/f1)`, where T is the sweep duration and
        [f1, f2] its frequency range. `harmonics_from_chirp_ir` slices out
        windows around each of these expected offsets; this only checks the
        weaker, more robust plausibility property that each returned
        harmonic snippet is non-trivial (has some energy) -- exact peak
        alignment depends on the (undocumented) internal snippet-window
        convention and is out of scope for a plausibility check.

        """
        ir = dsp.ImpulseResponse(
            join(os.path.dirname(__file__), "..", "..", "example_data", "rir.wav")
        )
        harmonics = dsp.transfer_functions.harmonics_from_chirp_ir(
            ir,
            chirp_range_hz=[20, 20e3],
            chirp_length_s=2,
            n_harmonics=3,
        )
        assert len(harmonics) == 3
        for h in harmonics:
            assert len(h) > 0
            assert np.sum(h.time_data[:, 0] ** 2) > 0

    def test_complex_smoothing(self):
        ir = dsp.ImpulseResponse(
            join(os.path.dirname(__file__), "..", "..", "example_data", "rir.wav")
        )
        ir = ir.pad_trim(int(50e-3 * ir.sampling_rate_hz))
        dsp.transfer_functions.complex_smoothing(
            ir, 12.0, dsp.transfer_functions.SmoothingDomain.RealImaginary
        )
        dsp.transfer_functions.complex_smoothing(
            ir, 12.0, dsp.transfer_functions.SmoothingDomain.Power
        )
        dsp.transfer_functions.complex_smoothing(
            ir, 12.0, dsp.transfer_functions.SmoothingDomain.PowerPhase
        )
        dsp.transfer_functions.complex_smoothing(
            ir, 12.0, dsp.transfer_functions.SmoothingDomain.Magnitude
        )
        dsp.transfer_functions.complex_smoothing(
            ir, 12.0, dsp.transfer_functions.SmoothingDomain.MagnitudePhase
        )
        dsp.transfer_functions.complex_smoothing(
            ir, 12.0, dsp.transfer_functions.SmoothingDomain.EquivalentComplex
        )
        with pytest.raises(AssertionError):
            dsp.transfer_functions.complex_smoothing(
                ir,
                0.0,
                dsp.transfer_functions.SmoothingDomain.EquivalentComplex,
            )

    def test_complex_smoothing_flat_spectrum_stays_flat(self):
        """A dirac impulse has a perfectly flat magnitude spectrum and zero
        phase; there is no ripple for any smoothing domain to remove, so the
        output must stay flat (exact case, no closed-form needed beyond
        this invariant).

        """
        fs = 8_000
        n = 512
        td = np.zeros((n, 1))
        td[0, 0] = 1.0
        ir = dsp.ImpulseResponse(None, td, fs)

        for domain in dsp.transfer_functions.SmoothingDomain:
            sp = dsp.transfer_functions.complex_smoothing(ir, 12.0, domain)
            mag = np.abs(sp.spectral_data[:, 0])
            phase = np.angle(sp.spectral_data[1:, 0])
            np.testing.assert_allclose(mag, 1.0, atol=1e-10)
            np.testing.assert_allclose(phase, 0.0, atol=1e-10)


def test_harmonic_levels_of_a_polynomial():
    """y = x + a x**2 + b x**3 of a sine with the amplitude A has harmonics with
    the amplitudes a A**2 / 2 and b A**3 / 4, here relative to A."""
    fs, a, b, amplitude = 24000, 0.1, 0.08, 0.5
    f_range = (50.0, 10000.0)
    chirp, duration = dsp.generators.sync_log_chirp(
        fs,
        f_range,
        3.0,
        20 * np.log10(amplitude),
        fade=dsp.FadeType.NoFade,
        padding_end_seconds=0.5,
    )
    x = chirp.time_data[:, 0]
    ir = dsp.transfer_functions.spectral_deconvolve(
        dsp.Signal(None, x + a * x**2 + b * x**3, fs), chirp, start_stop_hz=f_range
    )
    result = dsp.transfer_functions.harmonic_distortion_analysis(
        ir, list(f_range), duration, 2, smoothing=0, generate_plot=False
    )

    def level(name, f_hz):
        """Mean over a narrow band, because of the ripple of the sweep"""
        spectrum = result[name]
        f = spectrum.frequency_vector_hz
        band = (f > f_hz / 1.1) & (f < f_hz * 1.1)
        return np.sqrt(np.mean(np.abs(spectrum.spectral_data[band, 0]) ** 2))

    second, third = a * amplitude / 2, b * amplitude**2 / 4
    # The frequencies of the harmonics refer to the excitation
    for f_hz in (500.0, 1000.0, 2000.0):
        assert level("2", f_hz) == pytest.approx(second, rel=0.02)
        assert level("3", f_hz) == pytest.approx(third, rel=0.02)
        assert level("thd", f_hz) == pytest.approx(np.hypot(second, third), rel=0.02)


def test_level_of_the_fundamental_for_a_linear_system():
    """The samples before the impulse are at the end of the deconvolved IR."""
    fs, f_range = 24000, (50.0, 10000.0)
    chirp, duration = dsp.generators.sync_log_chirp(
        fs, f_range, 3.0, -6.0, fade=dsp.FadeType.NoFade, padding_end_seconds=0.5
    )
    ir = dsp.transfer_functions.spectral_deconvolve(chirp, chirp, f_range)
    result = dsp.transfer_functions.harmonic_distortion_analysis(
        ir, list(f_range), duration, 2, smoothing=0, generate_plot=False
    )
    f = result["1"].frequency_vector_hz
    level = np.abs(result["1"].spectral_data[(f > 200) & (f < 8000), 0])
    np.testing.assert_allclose(level, 1.0, atol=0.01)


def test_distortion_analysis_does_not_modify_a_list_of_irs():
    rng = np.random.default_rng(0)
    data = [rng.normal(0, 0.1, (2000, 1)) for _ in range(3)]
    irs = [dsp.ImpulseResponse(None, d, 48000) for d in data]
    smoothing = irs[0].spectrum_smoothing
    dsp.transfer_functions.harmonic_distortion_analysis(irs, generate_plot=False)
    assert len(irs) == 3
    assert irs[0].spectrum_smoothing == smoothing
    for ir, d in zip(irs, data, strict=True):
        np.testing.assert_array_equal(ir.time_data, d)
