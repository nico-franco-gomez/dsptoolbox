import os
from os.path import join

import numpy as np
import pytest
import scipy.signal as sig

import dsptoolbox as dsp
from dsptoolbox.room_acoustics import (
    AbsorptionMaterial,
    Directivity,
    DirectivityPattern,
    Orientation,
    TabulatedDirectivity,
    Wall,
)

_rng = np.random.default_rng(1)


def _cmif(irs, f_range_hz, frequency_resolution_hz=None):
    """Frequency vector and CMIF curves through `identify_modes()`."""
    result = dsp.room_acoustics.identify_modes(
        irs,
        dsp.room_acoustics.CMIF(frequency_resolution_hz=frequency_resolution_hz),
        f_range_hz=f_range_hz,
        fit_residues=False,
    )
    assert result.cmif is not None
    return result.cmif


class TestRoomAcousticsModule:
    rir = dsp.ImpulseResponse(
        join(os.path.dirname(__file__), "..", "example_data", "rir.wav")
    )

    def test_reverb_time(self):
        dsp.room_acoustics.reverb_time(
            self.rir,
            mode=dsp.room_acoustics.ReverbTime.Adaptive,
            ir_start=None,
        )
        dsp.room_acoustics.reverb_time(
            self.rir, dsp.room_acoustics.ReverbTime.T20, ir_start=None
        )
        dsp.room_acoustics.reverb_time(
            self.rir, dsp.room_acoustics.ReverbTime.T30, ir_start=None
        )
        dsp.room_acoustics.reverb_time(
            self.rir, dsp.room_acoustics.ReverbTime.T60, ir_start=None
        )

        dsp.room_acoustics.reverb_time(
            self.rir,
            dsp.room_acoustics.ReverbTime.EDT,
            ir_start=None,
            automatic_trimming=False,
        )
        dsp.room_acoustics.reverb_time(
            self.rir,
            dsp.room_acoustics.ReverbTime.T60,
            ir_start=None,
            automatic_trimming=False,
        )
        dsp.room_acoustics.reverb_time(
            self.rir,
            dsp.room_acoustics.ReverbTime.EDT,
            ir_start=None,
            automatic_trimming=False,
        )

        ind = np.argmax(np.abs(self.rir.time_data))
        dsp.room_acoustics.reverb_time(
            self.rir, dsp.room_acoustics.ReverbTime.EDT, ir_start=ind
        )
        combined = self.rir.append_signals([self.rir])
        dsp.room_acoustics.reverb_time(
            combined,
            dsp.room_acoustics.ReverbTime.EDT,
            ir_start=[ind, ind - 1],
        )

        fb = dsp.filterbanks.auditory_filters_gammatone(
            [500, 800], sampling_rate_hz=self.rir.sampling_rate_hz
        )
        mb = fb.filter_signal(self.rir, dsp.FilterBankMode.Parallel, zero_phase=True)
        dsp.room_acoustics.reverb_time(
            mb, dsp.room_acoustics.ReverbTime.T20, ir_start=None
        )
        dsp.room_acoustics.reverb_time(
            mb, dsp.room_acoustics.ReverbTime.T20, ir_start=ind
        )

        mb = fb.filter_signal(combined, dsp.FilterBankMode.Parallel, zero_phase=True)
        dsp.room_acoustics.reverb_time(
            mb, dsp.room_acoustics.ReverbTime.T20, ir_start=[ind, ind - 1]
        )

        starts = np.ones((mb.number_of_bands, mb.number_of_channels)) * ind
        dsp.room_acoustics.reverb_time(
            mb, dsp.room_acoustics.ReverbTime.T20, ir_start=starts
        )

    def test_reverb_time_matches_known_decay_constant(self):
        """A synthetic noise IR shaped by `exp(-t/tau)` has an energy decay
        curve (Schroeder backward integration of the squared IR) that also
        decays exponentially at twice the rate, `exp(-2t/tau)`; in dB this
        is a straight line with slope `-8.686/tau` dB/s (since
        `10*log10(exp(-2/tau)) = -20/(tau*ln(10))`), giving
        `T60 = 60*tau/8.686 = 6.908*tau`. Verified empirically first: T30
        (the least edge-sensitive fit range) matches to within ~0.2% and
        the correlation coefficient is ~-0.9999 for this clean synthetic
        case, well clear of the pre-existing "> -0.95" warning seen
        elsewhere in this suite with real (noisier) RIRs.

        """
        fs = 8_000
        tau = 0.3
        n_samples = int(2.0 * fs)
        t = np.arange(n_samples) / fs
        rng = np.random.default_rng(0)
        td = rng.normal(0, 1, n_samples) * np.exp(-t / tau)
        # Small noise floor to keep the decay curve well-behaved down to
        # the -65 dB range T60's fit needs, avoiding log(~0) instabilities.
        td += rng.normal(0, 1e-4, n_samples)

        ir = dsp.ImpulseResponse(None, td[:, None], fs, constrain_amplitude=False)
        rt, corr = dsp.room_acoustics.reverb_time(
            ir,
            dsp.room_acoustics.ReverbTime.T30,
            ir_start=None,
            automatic_trimming=False,
        )

        np.testing.assert_allclose(rt[0], 6.908 * tau, rtol=0.02)
        assert corr[0] < -0.999

    @pytest.mark.parametrize("noise_db", [-60.0, -45.0])
    @pytest.mark.parametrize("length_s", [0.8, 1.2, 1.5])
    def test_reverb_time_of_truncated_decay(self, length_s, noise_db):
        """The recording stops before the decay is over. The energy that is
        missing after its end must be compensated: without it, the energy
        decay curve bends down and the reverberation time is too short; with
        the energy of another point in time, it is too long.

        """
        fs = 16_000
        rt_expected = 1.5
        rng = np.random.default_rng(0)
        t = np.arange(int(length_s * fs)) / fs
        # Random signs: noise-like, but with an exactly exponential energy
        decay = rng.choice([-1.0, 1.0], len(t)) * 10.0 ** (-3.0 * t / rt_expected)
        td = np.hstack([np.zeros(fs // 10), decay])
        td += rng.normal(0, 10.0 ** (noise_db / 20.0), len(td))
        ir = dsp.ImpulseResponse(None, td[:, None], fs)

        for mode in (
            dsp.room_acoustics.ReverbTime.T20,
            dsp.room_acoustics.ReverbTime.T30,
            dsp.room_acoustics.ReverbTime.Adaptive,
        ):
            rt, _ = dsp.room_acoustics.reverb_time(ir, mode, automatic_trimming=False)
            np.testing.assert_allclose(rt[0], rt_expected, rtol=0.03)

    def test_room_modes(self):
        # A multi-channel signal, to also exercise the per-channel path
        y = dsp.Signal(
            join(
                os.path.dirname(__file__),
                "..",
                "example_data",
                "chirp_stereo.wav",
            )
        )
        x = dsp.Signal(
            join(os.path.dirname(__file__), "..", "example_data", "chirp.wav")
        )
        h = dsp.transfer_functions.spectral_deconvolve(
            y, x, padding=True, keep_original_length=True
        )
        h, _ = dsp.transfer_functions.window_ir(h, 2**10)

        cmif = dsp.room_acoustics.CMIF()
        dsp.room_acoustics.identify_modes(h, cmif, f_range_hz=(50, 150))

        h = h.get_channels(0)
        dsp.room_acoustics.identify_modes(h, cmif, f_range_hz=(50, 150))

    def test_cmif_peaks_recover_known_frequencies(self):
        """A synthetic IR built as a sum of decaying sinusoids at known
        frequencies should have its modes detected via the complex mode
        indicator function at (near) those exact frequencies, using a 1 Hz
        resolution, for this well-separated, low-noise case.

        """
        fs = 2_000
        n_samples = int(0.5 * fs)
        t = np.arange(n_samples) / fs
        freqs_true = [80.0, 120.0, 170.0]
        rng = np.random.default_rng(1)
        td = np.zeros(n_samples)
        for f in freqs_true:
            td += np.sin(2 * np.pi * f * t) * np.exp(-t / 0.1)
        td += rng.normal(0, 1e-4, n_samples)

        ir = dsp.ImpulseResponse(None, td[:, None], fs, constrain_amplitude=False)
        f, cmif = _cmif(ir, (50, 200), frequency_resolution_hz=1.0)
        peaks, _ = sig.find_peaks(cmif[:, 0], distance=5)
        np.testing.assert_allclose(f[peaks], freqs_true, atol=1.0)

        # The CMIF estimator picks the same peaks and estimates the decay rate
        result = dsp.room_acoustics.identify_modes(
            ir,
            dsp.room_acoustics.CMIF(frequency_resolution_hz=0.25),
            f_range_hz=(50, 200),
        )
        np.testing.assert_allclose(result.model.frequency_hz, freqs_true, atol=0.3)
        np.testing.assert_allclose(result.model.decay_rate_1_per_s, 10.0, rtol=0.2)
        assert result.model.residues is not None
        assert result.stabilization == []

    def test_convolve_rir_on_signal(self):
        speech = dsp.Signal(
            join(os.path.dirname(__file__), "..", "example_data", "speech.flac")
        )
        speech_2 = speech.append_signals([speech])
        result = dsp.room_acoustics.convolve_rir_on_signal(
            speech, self.rir, keep_peak_level=False, keep_length=True
        )
        assert len(result) == len(speech)

        result = dsp.room_acoustics.convolve_rir_on_signal(
            speech_2, self.rir, keep_peak_level=True, keep_length=False
        )
        np.testing.assert_allclose(
            np.max(np.abs(result.time_data), axis=0),
            np.max(np.abs(speech_2.time_data), axis=0),
        )

        # Double-channel
        conv = dsp.room_acoustics.convolve_rir_on_signal(
            speech_2,
            self.rir,
            keep_peak_level=False,
            keep_length=False,
        ).time_data
        td = speech.time_data.squeeze()
        ir = self.rir.time_data.squeeze()
        expected = sig.convolve(td, ir)
        np.testing.assert_allclose(conv[:, 0], expected, atol=1e-15)
        np.testing.assert_allclose(conv[:, 1], expected, atol=1e-15)

        # Length to trigger oaconvolve
        length_ir = len(td) // 11
        oaconv = dsp.room_acoustics.convolve_rir_on_signal(
            speech_2,
            self.rir.pad_trim(length_ir),
            keep_peak_level=False,
            keep_length=False,
        ).time_data
        expected = sig.convolve(td, ir[:length_ir])
        np.testing.assert_allclose(oaconv[:, 0], expected, atol=1e-15)
        np.testing.assert_allclose(oaconv[:, 1], expected, atol=1e-15)

    def test_find_ir_start(self):
        dsp.room_acoustics.find_ir_start(self.rir)
        # A positive dBFS threshold is invalid
        with pytest.raises(AssertionError):
            dsp.room_acoustics.find_ir_start(self.rir, 20)

    @staticmethod
    def _post_filter(sampling_rate_hz):
        return dsp.Filter.iir_filter(
            order=2,
            frequency_hz=50.0,
            type_of_pass=dsp.FilterPassType.Highpass,
            filter_design_method=dsp.IirDesignMethod.Butterworth,
            sampling_rate_hz=sampling_rate_hz,
        )

    def test_generate_synthetic_rir_post_filter(self):
        def generate(post_filter):
            return dsp.room_acoustics.generate_synthetic_rir(
                dsp.room_acoustics.ShoeboxRoom([6, 4.5, 2.8], 0.5),
                [1, 1.2, 1.2],
                [4.2, 2.9, 1.2],
                16000,
                0.3,
                post_filter=post_filter,
            )

        f = self._post_filter(16000)
        plain, filtered = generate(None), generate(f)
        assert isinstance(filtered, dsp.ImpulseResponse)
        b, a = sig.butter(2, 50, "highpass", fs=16000)
        expected = sig.lfilter(b, a, plain.time_data, axis=0)
        np.testing.assert_allclose(filtered.time_data, expected, atol=1e-9)
        twice = generate(dsp.FilterBank([f, f]))
        assert isinstance(twice, dsp.ImpulseResponse)
        expected = sig.lfilter(b, a, expected, axis=0)
        np.testing.assert_allclose(twice.time_data, expected, atol=1e-9)
        with pytest.raises(AssertionError):
            generate(self._post_filter(48000))

    def test_generate_synthetic_rir(self):
        r = dsp.room_acoustics.ShoeboxRoom([3, 4, 5], None, 0.97)
        dsp.room_acoustics.generate_synthetic_rir(
            room=r,
            source_position=[2, 2, 2],
            receiver_position=[1, 1, 1],
            total_length_seconds=0.3,
            sampling_rate_hz=44100,
            add_noise_reverberant_tail=False,
            max_order=None,
        )
        r.set_wall_absorption({w: _rng.uniform(0.94, 0.96, size=4) for w in Wall})
        # Use max order, wall absorption, reverberant tail and a filter
        # (they are all independent from each other)
        dsp.room_acoustics.generate_synthetic_rir(
            room=r,
            source_position=[2, 2, 2],
            receiver_position=[1, 1, 1],
            total_length_seconds=0.3,
            sampling_rate_hz=44100,
            post_filter=self._post_filter(44100),
            add_noise_reverberant_tail=True,
            max_order=4,
        )

    @pytest.fixture(params=["rust", "python"])
    def images_backend(self, request, monkeypatch):
        backend = dsp.room_acoustics.image_sources
        if request.param == "python":
            monkeypatch.setattr(backend, "_sum_images_rust", None)
        elif backend._sum_images_rust is None:
            pytest.skip("Rust extension is not available")

    @pytest.mark.parametrize("bands", [1, 3, 8])
    def test_sum_images_rust_backend_parity(self, bands, monkeypatch):
        backend = dsp.room_acoustics.image_sources
        if backend._sum_images_rust is None:
            pytest.skip("Rust extension is not available")
        alpha = _rng.uniform(0.1, 0.9, (6, bands))
        by_band = Directivity(
            _rng.uniform(0, 1, bands),
            [Orientation(*_rng.uniform(-90, 90, 2)) for _ in range(bands)],
        )
        angles, gains = np.arange(0, 181, 20), _rng.uniform(-1, 1, (10, bands))
        table = TabulatedDirectivity(angles, gains, by_band.orientations)
        table_one_axis = TabulatedDirectivity(angles, gains, Orientation(20, 10))
        inputs = ([6, 4.5, 2.8], alpha, [1, 1.2, 1.2], [4.2, 2.9, 1.2])
        # Short, and long enough for several threads
        for length in (1000, 15000):
            for directivities in (
                (None, None),
                (by_band, None),
                (by_band, by_band),
                (table, None),
                (table, by_band),
                (table_one_axis, table),
            ):
                settings = (*inputs, length, None, 48000, *directivities)
                actual = backend._generate_rir(*settings)
                with monkeypatch.context() as m:
                    m.setattr(backend, "_sum_images_rust", None)
                    expected = backend._generate_rir(*settings)
                assert actual.shape == (length, bands)
                np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-13)

    @pytest.mark.parametrize("dimensions", [(9, 5, 2.5), (2.4, 3, 30)])
    @pytest.mark.parametrize("directive", [None, "different", "same"])
    def test_generate_synthetic_rir_contains_all_images(
        self, dimensions, directive, images_backend
    ):
        # Against the sum over single images, with other walls and directivities
        # in each band
        fs, length = 16000, 800
        dimensions = np.array(dimensions, dtype=float)
        source, receiver = 0.2 * dimensions, 0.7 * dimensions
        alpha = _rng.uniform(0.1, 0.9, (6, 2))
        source_d = None
        if directive:
            orientations = [Orientation(25, 40), Orientation(-70, 10)]
            source_d = Directivity([0.7, 0.2], orientations)
        receiver_d = Directivity(0.4, Orientation(-130, -20)) if directive else None
        if directive == "same":  # one object for both
            receiver_d = source_d
        expected = np.zeros((length, 2))
        limit = int(np.ceil(length / fs * 343 / 2 / np.min(dimensions))) + 1
        for order in np.ndindex(*3 * [2 * limit + 1]):
            order = np.array(order) - limit
            for u in np.ndindex(2, 2, 2):
                mirrored = 1 - 2 * np.array(u)
                arrival = mirrored * source + 2 * order * dimensions - receiver
                distance = np.linalg.norm(arrival)
                sample = int(distance * fs / 343 + 0.5)
                if sample >= length:
                    continue
                gain = 1 / (4 * np.pi * distance)
                for axis in range(3):
                    lower, upper = np.sqrt(1 - alpha[2 * axis : 2 * axis + 2])
                    gain = gain * lower ** abs(order[axis] - u[axis])
                    gain = gain * upper ** abs(order[axis])
                if directive:
                    # The last segment of the path is reversed and unfolded
                    gain = gain * source_d.get_gain(-arrival * mirrored)
                    gain = gain * receiver_d.get_gain(arrival)
                expected[sample] += gain
        rir = dsp.room_acoustics.image_sources._generate_rir(
            dimensions, alpha, source, receiver, length, None, fs, source_d, receiver_d
        )
        np.testing.assert_allclose(rir, expected, atol=1e-12)

    def test_generate_synthetic_rir_wall_absorption(self):
        fs = 48000
        positions = [1, 1.2, 1.2], [4.2, 2.9, 1.2]
        room = dsp.room_acoustics.ShoeboxRoom([6, 4.5, 2.8], None, 0.3)
        generate = dsp.room_acoustics.generate_synthetic_rir
        plain = generate(room, *positions, fs, 0.5).time_data[:, 0]
        # The same absorption everywhere: with one band and with seven
        for alpha in (0.3, np.full(7, 0.3)):
            room.set_wall_absorption({w: alpha for w in Wall})
            rir = generate(room, *positions, fs, 0.5)
            np.testing.assert_allclose(rir.time_data[:, 0], plain, atol=1e-12)

        # Every band decays with its own absorption, over the whole length
        alpha = np.array([0.08, 0.3, 0.3, 0.3])
        room.set_wall_absorption({w: alpha for w in Wall})
        rir = generate(room, *positions, fs, 1.5)
        for f_hz, a in ((100, 0.08), (2000, 0.3)):
            low = dsp.room_acoustics.ShoeboxRoom([6, 4.5, 2.8], None, a)
            alone = generate(low, *positions, fs, 1.5)
            sos = sig.butter(4, [f_hz * 0.8, f_hz * 1.25], "band", fs=fs, output="sos")
            got, expected = (
                sig.sosfiltfilt(sos, x.time_data[:, 0]) for x in (rir, alone)
            )
            late = slice(int(0.3 * fs), int(1.2 * fs))
            np.testing.assert_allclose(
                np.sum(got[late] ** 2), np.sum(expected[late] ** 2), rtol=0.05
            )

        # Bands above the Nyquist frequency are ignored
        room.set_wall_absorption({w: np.full(8, 0.3) for w in Wall})
        assert np.all(np.isfinite(generate(room, *positions, 8000, 0.5).time_data))

    def test_generate_synthetic_rir_directivity(self):
        fs = 48000
        source, receiver = np.array([1, 1.2, 1.2]), np.array([4.2, 2.9, 1.6])
        room = dsp.room_acoustics.ShoeboxRoom([6, 4.5, 2.8], None, 0.3)
        direct = int(np.linalg.norm(source - receiver) * fs / 343 + 0.5)

        def generate(**directivities):
            return dsp.room_acoustics.generate_synthetic_rir(
                room, source, receiver, fs, 0.2, **directivities
            ).time_data[:, 0]

        omni = generate()
        P = DirectivityPattern
        same = generate(source_directivity=Directivity([P.Omnidirectional] * 3))
        np.testing.assert_array_equal(same, omni)

        towards = Orientation.towards(source, receiver)
        away = Orientation.towards(receiver, source)
        for name, on_axis, behind in (
            ("source_directivity", towards, away),
            ("receiver_directivity", away, towards),
        ):
            front = generate(**{name: Directivity(P.Cardioid, on_axis)})
            back = generate(**{name: Directivity(P.Cardioid, behind)})
            assert np.isclose(front[direct], omni[direct])
            assert np.isclose(back[direct], 0, atol=1e-12)
            # Both cardioids add up to the omnidirectional pattern
            np.testing.assert_allclose(front + back, omni, atol=1e-12)
            # The rest of the energy follows the directivity factor
            diffuse = slice(direct + int(0.03 * fs), None)
            ratio = np.sum(omni[diffuse] ** 2) / np.sum(front[diffuse] ** 2)
            assert 2 < ratio < 4.5

        # Omnidirectional at low frequencies, cardioid above
        by_band = Directivity([1.0, 1.0, 0.5, 0.5], away)
        rir = generate(receiver_directivity=by_band)
        cardioid = generate(receiver_directivity=Directivity(P.Cardioid, away))
        for band, expected in (([50, 200], omni), ([1000, 10000], cardioid)):
            sos = sig.butter(4, band, "band", fs=fs, output="sos")
            got, expected = (sig.sosfiltfilt(sos, x) for x in (rir, expected))
            assert np.sum((got - expected) ** 2) < 1e-2 * np.sum(expected**2)

    def test_tabulated_directivity(self, images_backend):
        angles = np.arange(0, 181)
        cosine = np.cos(np.radians(angles))
        orientation = Orientation(50, 20)
        coefficients = np.array([1.0, 0.7, 0.3])
        first_order = Directivity(coefficients, orientation)
        table = TabulatedDirectivity(
            angles, coefficients + (1 - coefficients) * cosine[:, None], orientation
        )
        assert table.number_of_bands == 3
        directions = _rng.normal(size=(20, 3))
        np.testing.assert_allclose(
            table.get_gain(directions), first_order.get_gain(directions), atol=1e-4
        )
        np.testing.assert_allclose(
            table.directivity_factor, first_order.directivity_factor, rtol=1e-3
        )

        # Beam: directivity factor 2n + 1
        n = np.array([0.5, 2, 10])
        beam = TabulatedDirectivity(angles, ((1 + cosine[:, None]) / 2) ** n)
        np.testing.assert_allclose(beam.directivity_factor, 2 * n + 1, rtol=1e-3)

        # The same room impulse response, mixed with first-order ones, too
        def generate(source, receiver):
            return dsp.room_acoustics.generate_synthetic_rir(
                dsp.room_acoustics.ShoeboxRoom([6, 4.5, 2.8], 0.5),
                [1, 1.2, 1.2],
                [4.2, 2.9, 1.2],
                16000,
                0.2,
                source_directivity=source,
                receiver_directivity=receiver,
            ).time_data

        expected = generate(first_order, first_order)
        atol = 2e-4 * np.max(np.abs(expected))
        np.testing.assert_allclose(generate(table, table), expected, atol=atol)
        np.testing.assert_allclose(generate(table, first_order), expected, atol=atol)

        # Constant outside of the angles, and one set for all frequencies
        d = TabulatedDirectivity([30, 60], [1, 0.5])
        gain = d.get_gain([[1, 0, 0], [1, 1, 0], [-1, 0, 0]])
        np.testing.assert_allclose(gain, [[1], [0.75], [0.5]])
        for wrong in (([0, 0], [1, 1]), ([0, 190], [1, 1]), ([0, 90], [1])):
            with pytest.raises(AssertionError):
                TabulatedDirectivity(*wrong)

    def test_tabulated_directivity_from_polar_measurement(self):
        # Both sides are averaged, and the level on the axis is 1
        fs = 48000
        angles = [90, 0, -90, 180, 270]
        impulse = np.zeros((fs // 10, 5))
        impulse[100] = 2 * np.array([0.5, 1, -0.7, 0.1, 0.6])
        rir = dsp.ImpulseResponse(None, impulse, fs)
        d = TabulatedDirectivity.from_polar_measurement(rir, angles)
        np.testing.assert_allclose(d.angles_deg, [0, 90, 180])
        side = np.sqrt(np.mean(np.array([0.5, 0.7, 0.6]) ** 2))
        np.testing.assert_allclose(d.gains, np.array([[1, side, 0.1]] * 8).T)

        # Low-pass at 90 degrees: only high bands are attenuated
        low = sig.butter(4, 1000, fs=fs, output="sos")
        impulse[:, 1:] = impulse[:, [1]]
        impulse[:, 0] = sig.sosfilt(low, impulse[:, 1])
        rir = dsp.ImpulseResponse(None, impulse[:, :2], fs)
        gains = TabulatedDirectivity.from_polar_measurement(rir, [90, 0]).gains[1]
        np.testing.assert_allclose(gains[:3], 1, atol=0.01)
        assert np.all(gains[4:] < 0.1)
        with pytest.raises(AssertionError):
            TabulatedDirectivity.from_polar_measurement(rir, [0, 1, 2])

    @pytest.mark.parametrize("with_filter", [False, True])
    def test_generate_synthetic_rir_bands(self, with_filter):
        def generate(fs_hz, **kwargs):
            return dsp.room_acoustics.generate_synthetic_rir(
                dsp.room_acoustics.ShoeboxRoom([6, 4.5, 2.8], 0.5),
                [1, 1.2, 1.2],
                [4.2, 2.9, 1.2],
                fs_hz,
                0.3,
                add_noise_reverberant_tail=True,
                post_filter=self._post_filter(fs_hz) if with_filter else None,
                rng=0,
                source_directivity=directivity,
                **kwargs,
            )

        # All bands are returned, also if there is no difference between them
        directivity = None
        bands = generate(16000, return_bands=True)
        assert bands.number_of_bands == 7
        total = sum(b.time_data for b in bands.bands)
        np.testing.assert_allclose(total, generate(16000).time_data, atol=1e-9)

        directivity = Directivity([1, 1, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4])
        for fs_hz, number_of_bands in ((48000, 8), (8000, 6)):
            bands = generate(fs_hz, return_bands=True)
            assert bands.number_of_bands == number_of_bands
            total = sum(b.time_data for b in bands.bands)
            expected = generate(fs_hz).time_data
            np.testing.assert_allclose(total, expected, atol=1e-9)
            # The energy is where it belongs
            f = np.fft.rfftfreq(len(total), 1 / fs_hz)
            for k, band in enumerate(bands.bands):
                energy = np.abs(np.fft.rfft(band.time_data[:, 0])) ** 2
                center = 125 * 2.0**k
                low = 0 if k == 0 else center / 2
                high = fs_hz if k == number_of_bands - 1 else center * 2
                inside = energy[(f >= low) & (f <= high)].sum()
                assert inside > 0.98 * energy.sum()

    def test_directivity(self):
        P = DirectivityPattern
        orientation = Orientation.from_vector([0, 2, 2])
        assert np.isclose(orientation.azimuth_deg, 90)
        assert np.isclose(orientation.elevation_deg, 45)
        np.testing.assert_allclose(
            orientation.vector, [0, 0.5**0.5, 0.5**0.5], atol=1e-15
        )
        np.testing.assert_allclose(
            Orientation.towards([1, 1, 1], [0, 1, 1]).vector, [-1, 0, 0], atol=1e-15
        )
        d = Directivity([P.Omnidirectional, P.Cardioid, 0.0], orientation)
        axis = orientation.vector
        np.testing.assert_allclose(
            d.get_gain([3 * axis, -axis, [1, 0, 0]]),
            [[1, 1, 1], [1, 0, -1], [1, 0.5, 0]],
            atol=1e-15,
        )
        # Against the mean over the sphere
        x = _rng.normal(size=(200_000, 3))
        np.testing.assert_allclose(
            d.directivity_factor, 1 / np.mean(d.get_gain(x) ** 2, axis=0), rtol=0.02
        )
        index = Directivity(P.Hypercardioid).directivity_index_db
        assert np.isclose(index, 10 * np.log10(4))
        # Another orientation in each band, and fewer coefficients
        d = Directivity([1.0, P.Cardioid], [orientation, orientation, Orientation()])
        assert d.number_of_bands == 3
        np.testing.assert_allclose(
            d.get_gain([axis, [1, 0, 0]]), [[1, 1, 0.5], [1, 0.5, 1]], atol=1e-15
        )
        np.testing.assert_allclose(d.directivity_factor, [1, 3, 3])
        with pytest.raises(AssertionError):
            Directivity(P.Cardioid, [])
        # Custom coefficient
        gain = Directivity(0.85, orientation).get_gain([axis, -axis])
        np.testing.assert_allclose(gain, [[1], [0.7]])
        for wrong in (1.2, [], [0.5] * 9):
            with pytest.raises(AssertionError):
                Directivity(wrong)
        with pytest.raises(AssertionError):
            Orientation(0, 100)

    def test_noise_tail_without_reflections_at_mixing_time(self):
        # Some positions have no reflection close to the start of the tail
        room = dsp.room_acoustics.ShoeboxRoom([6, 4.5, 2.8], 0.5)
        rng = np.random.default_rng(1)
        for _ in range(60):
            source, receiver = rng.uniform(0.3, [5.7, 4.2, 2.5], (2, 3))
            rir = dsp.room_acoustics.generate_synthetic_rir(
                room, source, receiver, 48000, 0.2, True, rng=0
            )
            assert np.all(np.isfinite(rir.time_data))
        # Shorter than the mixing time
        dsp.room_acoustics.generate_synthetic_rir(
            room, [1, 1, 1], [5, 4, 2], 48000, 0.01, True
        )

    def test_generate_synthetic_rir_adds_coincident_reflections(self):
        # In the middle of the room, reflections of opposite walls coincide
        dimensions = np.array([6.0, 4.0, 3.0])
        room = dsp.room_acoustics.ShoeboxRoom(dimensions, None, 0.5)
        rir = dsp.room_acoustics.generate_synthetic_rir(
            room, [1, 2, 1.5], [5, 2, 1.5], 48000, 0.02
        ).time_data[:, 0]
        distance = np.hypot(4, 4)
        single = np.sqrt(0.5) / (4 * np.pi * distance)
        assert np.isclose(rir[int(distance * 48000 / 343 + 0.5)], 2 * single)

    def test_shoebox_room(self):
        r = dsp.room_acoustics.ShoeboxRoom([3, 4, 5], t60_s=0.6)
        r.get_mixing_time()
        r.get_mixing_time(use_physical_model=True, n_reflections=1000)
        r.get_room_modes(3)
        assert r.check_if_in_room([1, 1, 1])
        assert not r.check_if_in_room([7, 7, 7])
        assert not r.check_if_in_room([-1, 1, 1])
        f = np.linspace(50, 200, 100)
        r.get_analytical_transfer_function(
            [1, 1, 1], [2, 2, 2], freqs=f, max_mode_order=5
        )
        with pytest.raises(AssertionError):
            dsp.room_acoustics.ShoeboxRoom([10, 10, 10], t60_s=0.01)

    def test_wall_absorption(self):
        # It should deliver the same value as the mean absorption when all
        # given coefficients are the same
        r = dsp.room_acoustics.ShoeboxRoom([3, 4, 5], None, 0.97)
        old_value, schroeder = r.t60_s, r.schroeders_frequency
        r.set_wall_absorption({w: 0.97 for w in Wall})
        assert np.isclose(old_value, r.t60_s)
        r.set_wall_absorption({w: 0.5 for w in Wall})
        assert np.isclose(r.t60_s, old_value * 0.97 / 0.5)
        assert np.isclose(r.schroeders_frequency, schroeder * np.sqrt(0.97 / 0.5))

        # Materials and coefficients with different numbers of bands
        glass = AbsorptionMaterial.GlassPane
        walls = {w: 0.1 for w in Wall} | {Wall.East: glass, Wall.Floor: [0.2, 0.4]}
        r = dsp.room_acoustics.ShoeboxRoom([3, 4, 5], wall_absorption=walls)
        a = r.wall_absorption
        assert a.number_of_bands == 7
        np.testing.assert_array_equal(a.center_frequencies_hz[[0, -1]], [125, 8000])
        np.testing.assert_array_equal(a.coefficients[1], glass.coefficients)
        np.testing.assert_array_equal(a.coefficients[4], [0.2] + [0.4] * 6)
        # Areas: east 4 x 5, floor 3 x 4, all others 62
        area = 20 * np.array(glass.coefficients) + 12 * a.coefficients[4] + 62 * 0.1
        np.testing.assert_allclose(a.equivalent_area_m2, area)
        np.testing.assert_allclose(a.t60_s, 0.161 * 60 / area)
        r.get_analytical_transfer_function(
            [1, 1, 1], [2, 2, 2], np.linspace(50, 200, 20), 3, generate_plot=False
        )

        for wrong in (
            {Wall.East: 0.5},
            {w: 1.1 for w in Wall},
            {w: 0.0 for w in Wall},
            {w: [0.1] * 9 for w in Wall},
        ):
            with pytest.raises(AssertionError):
                r.set_wall_absorption(wrong)
        with pytest.raises(AssertionError):
            dsp.room_acoustics.ShoeboxRoom([3, 4, 5], 0.5, wall_absorption=walls)

    def test_absorption_materials(self):
        for material in AbsorptionMaterial:
            assert len(material.coefficients) in (6, 7)
            assert all(0 < a <= 1 for a in material.coefficients)
            assert material.category and material.description
        # Equal values would make one material an alias of another
        assert len(AbsorptionMaterial) == len(AbsorptionMaterial.__members__)
        assert np.isclose(AbsorptionMaterial.CarpetThin.mean_coefficient, 0.1675)

    def test_descriptors(self):
        dsp.room_acoustics.descriptors(
            self.rir, dsp.room_acoustics.RoomAcousticsDescriptor.D50
        )
        dsp.room_acoustics.descriptors(
            self.rir, dsp.room_acoustics.RoomAcousticsDescriptor.C80
        )
        dsp.room_acoustics.descriptors(
            self.rir, dsp.room_acoustics.RoomAcousticsDescriptor.CenterTime
        )
        dsp.room_acoustics.descriptors(
            self.rir, dsp.room_acoustics.RoomAcousticsDescriptor.BassRatio
        )

        # MultiBand
        fb = dsp.filterbanks.fractional_octave_bands(
            [125, 1000], sampling_rate_hz=self.rir.sampling_rate_hz
        )[0]
        rir_filt = fb.filter_signal(
            self.rir, dsp.FilterBankMode.Parallel, zero_phase=True
        )
        dsp.room_acoustics.descriptors(
            rir_filt, dsp.room_acoustics.RoomAcousticsDescriptor.D50
        )
        dsp.room_acoustics.descriptors(
            rir_filt, dsp.room_acoustics.RoomAcousticsDescriptor.C80
        )
        dsp.room_acoustics.descriptors(
            rir_filt, dsp.room_acoustics.RoomAcousticsDescriptor.CenterTime
        )

        with pytest.raises(AssertionError):
            dsp.room_acoustics.descriptors(
                rir_filt, dsp.room_acoustics.RoomAcousticsDescriptor.BassRatio
            )

    def test_descriptors_boundary_case_energy_before_50ms(self):
        """Per the source, D50 = energy(0-50ms) / energy(0-stop) (a
        fraction, no unit) and C80 = 10*log10(energy(0-80ms) /
        energy(80ms-stop)) (in dB). An IR with (almost) all its energy
        concentrated in the first 10 ms should therefore have D50 close to
        1 (nearly all energy already within the 50ms window) and C80 very
        high (the 80ms-to-end denominator is close to the noise floor).

        """
        fs = 8_000
        n_samples = fs
        early_len = int(0.01 * fs)
        rng = np.random.default_rng(0)
        td = np.zeros(n_samples)
        td[:early_len] = rng.normal(0, 1, early_len) * np.exp(
            -np.arange(early_len) / (early_len / 5)
        )
        # Tiny noise floor everywhere else so C80's late-energy denominator
        # is small but not literally zero.
        td[early_len:] = rng.normal(0, 1e-4, n_samples - early_len)

        ir = dsp.ImpulseResponse(None, td[:, None], fs, constrain_amplitude=False)
        d50 = dsp.room_acoustics.descriptors(
            ir,
            dsp.room_acoustics.RoomAcousticsDescriptor.D50,
            automatic_trimming_rir=False,
        )
        c80 = dsp.room_acoustics.descriptors(
            ir,
            dsp.room_acoustics.RoomAcousticsDescriptor.C80,
            automatic_trimming_rir=False,
        )

        assert d50[0] > 0.999
        assert c80[0] > 30.0

    def test_cmif_single_input_is_sum_of_squared_magnitudes(self):
        rng = np.random.default_rng(3)
        td = rng.normal(0, 0.1, (1_000, 3))
        ir = dsp.ImpulseResponse(None, td, 2_000, constrain_amplitude=False)
        f, cmif = _cmif(ir, (0.0, 1_000.0))
        assert cmif.shape == (len(f), 1)
        expected = np.sum(np.abs(np.fft.rfft(td, axis=0)) ** 2, axis=1)
        np.testing.assert_allclose(cmif[:, 0], expected, rtol=1e-10)

    def test_cmif_matches_svd_of_frf_matrix(self):
        rng = np.random.default_rng(4)
        fs, n = 2_000, 512
        tds = [rng.normal(0, 0.1, (n, 3)) for _ in range(2)]
        irs = [
            dsp.ImpulseResponse(None, td, fs, constrain_amplitude=False) for td in tds
        ]
        _, cmif = _cmif(irs, (0.0, fs / 2))
        assert cmif.shape == (n // 2 + 1, 2)
        H = np.stack([np.fft.rfft(td, axis=0) for td in tds], axis=-1)
        for k in (0, 17, 200):
            s = np.linalg.svd(H[k], compute_uv=False)
            np.testing.assert_allclose(cmif[k], s**2, rtol=1e-10)
        assert np.all(cmif[:, 0] >= cmif[:, 1])

    def test_cmif_separates_repeated_mode_with_multiple_inputs(self):
        """Two modes at the same frequency with different shapes: only the
        secondary CMIF curve reveals the second one."""
        fs = 2_000
        t = np.arange(fs) / fs
        decay = np.sin(2 * np.pi * 100.0 * t) * np.exp(-t / 0.2)
        shape_1 = np.array([1.0, 0.5, -0.3])
        shape_2 = np.array([-0.2, 0.8, 0.6])
        # Input j excites mode 1 with weight a_j and mode 2 with weight b_j
        weights = [(1.0, 0.1), (0.2, 1.0)]
        irs = []
        for a, b in weights:
            td = decay[:, None] * (a * shape_1 + b * shape_2)[None, :]
            irs.append(dsp.ImpulseResponse(None, td, fs, constrain_amplitude=False))
        f, cmif = _cmif(irs, (50.0, 150.0))
        assert f[np.argmax(cmif[:, 0])] == pytest.approx(100.0, abs=1.0)
        assert f[np.argmax(cmif[:, 1])] == pytest.approx(100.0, abs=1.0)
        # Rank-1 input (single input) has no secondary curve
        _, cmif_single = _cmif(irs[0], (50.0, 150.0))
        assert cmif_single.shape[1] == 1

    def test_cmif_does_not_truncate_long_irs(self):
        fs = 2_000
        ir = dsp.ImpulseResponse(
            None, np.zeros((3 * fs, 1)) + 1e-3, fs, constrain_amplitude=False
        )
        f, _ = _cmif(ir, (1.0, 100.0), frequency_resolution_hz=1.0)
        assert f[1] - f[0] == pytest.approx(1 / 3)
        f, _ = _cmif(ir, (1.0, 100.0), frequency_resolution_hz=0.1)
        assert f[1] - f[0] == pytest.approx(0.1)

    def test_cmif_does_not_modify_input(self):
        ir = dsp.ImpulseResponse.from_time_data(
            np.random.default_rng(0).normal(0, 0.05, (48000, 1)), 48000
        )
        ir.spectrum_method = dsp.SpectrumMethod.WelchPeriodogram
        _cmif(ir, (20.0, 200.0))
        assert ir.spectrum_method == dsp.SpectrumMethod.WelchPeriodogram

    def test_convolve_rir_uses_direct_convolution_for_similar_lengths(self):
        """Both convolution paths must produce the same result."""
        fs = 24000
        rng = np.random.default_rng(0)
        rir = dsp.ImpulseResponse.from_time_data(rng.normal(0, 0.05, (2000, 1)), fs)
        similar = dsp.Signal(None, rng.normal(0, 0.05, (4000, 1)), fs)
        very_long = dsp.Signal(None, rng.normal(0, 0.05, (2000 * 20, 1)), fs)
        for s in (similar, very_long):
            out = dsp.room_acoustics.convolve_rir_on_signal(
                s, rir, keep_peak_level=False, keep_length=True
            )
            expected = sig.convolve(s.time_data, rir.time_data, mode="full")[
                : len(s), :
            ]
            np.testing.assert_allclose(out.time_data, expected, atol=1e-9)


def _modal_irs(fs=4_000, duration_s=1.5, extra_poles=(), seed=0):
    """Synthetic FRF matrix (3 outputs, 2 inputs) from known modes. Returns
    the IRs, the in-band poles and their residues."""
    rng = np.random.default_rng(seed)
    n = int(duration_s * fs)
    t = np.arange(n) / fs
    f0 = np.array([43.0, 61.5, 78.0, 97.0, 118.0, 131.0, 152.0, 177.0])
    sigma = rng.uniform(5, 12, len(f0))
    poles = -sigma + 2j * np.pi * f0
    residues = 40 * (
        rng.normal(size=(len(f0), 3, 2)) + 1j * rng.normal(size=(len(f0), 3, 2))
    )
    all_poles = np.concatenate([poles, np.asarray(extra_poles, dtype=np.complex128)])
    all_res = np.concatenate(
        [residues, 40 * np.ones((len(extra_poles), 3, 2), dtype=np.complex128)]
    )
    td = np.zeros((n, 3, 2))
    for p, r in zip(all_poles, all_res, strict=True):
        td += 2 * np.real(r[None] * np.exp(p * t)[:, None, None]) / fs
    td += 1e-5 * np.abs(td).max() * rng.standard_normal(td.shape)
    irs = [
        dsp.ImpulseResponse(None, td[..., i], fs, constrain_amplitude=False)
        for i in range(2)
    ]
    return irs, poles, residues


class TestModalAnalysis:
    f_range = (30.0, 200.0)

    @pytest.mark.parametrize(
        "estimator",
        [
            dsp.room_acoustics.MatrixPencil(),
            dsp.room_acoustics.LSCF(),
            dsp.room_acoustics.VectorFitting(),
            dsp.room_acoustics.AutoRegressive(orders=tuple(range(8, 61, 4))),
        ],
    )
    @pytest.mark.parametrize("f_range", [(30.0, 200.0), (0.0, 200.0)])
    def test_parametric_estimators_recover_modes(self, estimator, f_range):
        irs, poles, _ = _modal_irs()
        result = dsp.room_acoustics.identify_modes(irs, estimator, f_range)
        found = result.model.poles_s
        assert len(found) <= len(poles) + 1
        for p in poles:
            j = np.argmin(np.abs(found.imag - p.imag))
            assert abs(found[j].imag - p.imag) / (2 * np.pi) < 0.1
            assert abs(found[j].real - p.real) < 0.05 * abs(p.real)
        assert np.all(result.stable_orders >= 3)
        assert len(result.stabilization) == len(estimator.orders)
        assert result.cmif is None

    def test_iter_poles_yields_poles_in_band(self):
        irs, _, _ = _modal_irs()
        estimator = dsp.room_acoustics.MatrixPencil(orders=(8, 16, 24))
        orders = []
        for order, s, reflected in dsp.room_acoustics.iter_poles(
            irs, estimator, self.f_range
        ):
            orders.append(order)
            assert reflected.shape == s.shape
            f = s.imag / (2 * np.pi)
            assert np.all((f >= self.f_range[0]) & (f <= self.f_range[1]))
            assert np.all(s.real < 0)
            assert np.all(np.diff(f) >= 0)
        assert orders == [8, 16, 24]

    def test_stabilize_poles_is_the_second_step_of_identify_modes(self):
        ra = dsp.room_acoustics
        irs, _, _ = _modal_irs()
        estimator = ra.MatrixPencil()
        found = list(ra.iter_poles(irs, estimator, self.f_range))
        for criteria in (None, ra.StabilityCriteria(0.002, 0.01, 5, 0.5)):
            expected = ra.identify_modes(irs, estimator, self.f_range, criteria)
            diagram, poles, stable_orders = ra.stabilize_poles(iter(found), criteria)
            np.testing.assert_allclose(poles, expected.model.poles_s)
            np.testing.assert_array_equal(stable_orders, expected.stable_orders)
            for a, b in zip(diagram, expected.stabilization, strict=True):
                assert a.order == b.order
                np.testing.assert_array_equal(a.stable, b.stable)

    @staticmethod
    def _tracks(*modes):
        """Poles of 12 orders; `modes`: frequency in Hz and decay rate of every order."""
        orders = []
        for k in range(12):
            s = [complex(-sigma[k], 2 * np.pi * f) for f, sigma in modes]
            order = 8 + 4 * k
            orders.append((order, np.array(s), np.zeros(len(s), dtype=bool)))
        return [dsp.room_acoustics.OrderPoles(*x) for x in orders]

    def test_drifting_decay_rate_is_one_mode(self):
        steps = np.repeat([15.0, 18.5, 23.0], 4)  # stable within each part
        far = np.full(12, 10.0)
        found = self._tracks((60.0, far), (114.0, steps))
        _, poles, stable_orders = dsp.room_acoustics.stabilize_poles(found)
        np.testing.assert_allclose(poles.imag / (2 * np.pi), [60.0, 114.0])
        np.testing.assert_allclose(-poles.real, [10.0, 18.5])
        np.testing.assert_array_equal(stable_orders, [11, 9])

    def test_modes_of_similar_frequency_stay_two(self):
        a, b = np.full(12, 10.0), np.full(12, 16.0)
        found = self._tracks((114.0, a), (114.5, b))
        _, poles, _ = dsp.room_acoustics.stabilize_poles(found)
        np.testing.assert_allclose(poles.imag / (2 * np.pi), [114.0, 114.5])
        np.testing.assert_allclose(-poles.real, [10.0, 16.0])

    def test_single_ir_with_one_channel(self):
        irs, poles, _ = _modal_irs()
        result = dsp.room_acoustics.identify_modes(
            irs[0].get_channels(0), dsp.room_acoustics.MatrixPencil(), self.f_range
        )
        assert result.model.residues.shape == (len(result.model.poles_s), 1, 1)
        assert len(result.model.poles_s) >= len(poles) - 1

    def test_modal_residues_with_known_poles(self):
        irs, poles, residues = _modal_irs()
        model = dsp.room_acoustics.modal_residues(irs, poles, self.f_range)
        assert model.residues.shape == (len(poles), 3, 2)
        err = np.abs(model.residues - residues) / np.abs(residues).max()
        assert err.max() < 0.03

        fs = irs[0].sampling_rate_hz
        td = np.stack([ir.time_data for ir in irs], axis=-1)
        rec = model.to_ir(fs, td.shape[0])
        td_rec = np.stack([ir.time_data for ir in rec], axis=-1)
        assert np.linalg.norm(td_rec - td) / np.linalg.norm(td) < 0.03

        f = np.fft.rfftfreq(td.shape[0], 1 / fs)
        band = (f >= 40) & (f <= 190)
        h = np.fft.rfft(td, axis=0)[band]
        h_model = model.frequency_response(f[band])
        assert np.linalg.norm(h_model - h) / np.linalg.norm(h) < 0.01

    def test_residual_terms_absorb_out_of_band_modes(self):
        extra = [-10 + 2j * np.pi * 15.0, -10 + 2j * np.pi * 320.0]
        irs, poles, residues = _modal_irs(extra_poles=extra)
        errors = []
        for residual_terms in (False, True):
            model = dsp.room_acoustics.modal_residues(
                irs, poles, self.f_range, residual_terms=residual_terms
            )
            errors.append(np.abs(model.residues - residues).max())
        assert errors[1] < 0.5 * errors[0]
        assert model.upper_residuals.shape == (2, 3, 2)
        assert model.lower_residuals.shape == (2, 3, 2)

    def test_modal_model_properties(self):
        poles = np.array([-5 + 2j * np.pi * 50.0, -10 + 2j * np.pi * 80.0])
        model = dsp.room_acoustics.ModalModel(poles, None, None, None, (40, 90))
        np.testing.assert_allclose(model.frequency_hz, [50.0, 80.0])
        np.testing.assert_allclose(model.decay_rate_1_per_s, [5.0, 10.0])
        np.testing.assert_allclose(model.t60_s, 3 * np.log(10) / np.array([5, 10]))
        np.testing.assert_allclose(model.q_factor, np.abs(poles) / (2 * -poles.real))
        np.testing.assert_allclose(model.damping_ratio, -poles.real / np.abs(poles))

    def test_cmif_modes_without_decay_rate_get_no_residues(self):
        irs, _, _ = _modal_irs()
        result = dsp.room_acoustics.identify_modes(
            irs, dsp.room_acoustics.CMIF(), self.f_range
        )
        known = np.isfinite(result.model.poles_s)
        assert np.all(np.isfinite(result.model.residues[known]))
        assert np.all(np.isnan(result.model.residues[~known]))
        assert np.all(result.stable_orders == 0)

    def test_antiresonances_have_no_residues(self):
        irs, _, _ = _modal_irs()
        result = dsp.room_acoustics.identify_modes(
            irs, dsp.room_acoustics.CMIF(antiresonances=True), self.f_range
        )
        assert result.model.residues is None

    def test_invalid_settings(self):
        with pytest.raises(AssertionError):
            dsp.room_acoustics.MatrixPencil(orders=(20, 10))
        with pytest.raises(AssertionError):
            dsp.room_acoustics.AutoRegressive(
                method=dsp.filterbanks.ArmaMethod.MatrixPencil
            )
        with pytest.raises(AssertionError):
            dsp.room_acoustics.VectorFitting(orders=(1, 4))
        with pytest.raises(AssertionError):
            dsp.room_acoustics.VectorFitting(n_iterations=0)
        with pytest.raises(AssertionError):
            dsp.room_acoustics.VectorFitting(amplitude_range_db=0.0)
        irs, _, _ = _modal_irs()
        with pytest.raises(AssertionError):
            dsp.room_acoustics.identify_modes(
                irs, dsp.room_acoustics.LSCF(), (200.0, 100.0)
            )

    def test_spectra_give_the_same_poles_as_impulse_responses(self):
        irs, _, _ = _modal_irs()
        spectra = [
            dsp.Spectrum(
                np.fft.rfftfreq(len(ir), 1 / ir.sampling_rate_hz),
                np.fft.rfft(ir.time_data, axis=0),
            )
            for ir in irs
        ]
        estimator = dsp.room_acoustics.LSCF(orders=tuple(range(16, 41, 2)))
        from_irs = dsp.room_acoustics.identify_modes(irs, estimator, self.f_range)
        from_spectra = dsp.room_acoustics.identify_modes(
            spectra, estimator, self.f_range
        )
        np.testing.assert_allclose(
            from_spectra.model.poles_s, from_irs.model.poles_s, rtol=1e-9
        )
        np.testing.assert_allclose(
            from_spectra.model.residues, from_irs.model.residues, rtol=1e-6
        )
        cmif = dsp.room_acoustics.identify_modes(
            spectra, dsp.room_acoustics.CMIF(), self.f_range
        )
        assert cmif.cmif[1].shape[1] == 2
        with pytest.raises(AssertionError):
            dsp.room_acoustics.identify_modes(
                spectra, dsp.room_acoustics.MatrixPencil(), self.f_range
            )
        with pytest.raises(AssertionError):
            dsp.room_acoustics.identify_modes(
                spectra[0].get_channels(0).trim(30, 200),
                dsp.room_acoustics.CMIF(frequency_resolution_hz=0.5),
                self.f_range,
            )

    @pytest.mark.parametrize("phase", [0.0, np.pi / 2, 0.7])
    def test_residues_from_spectra_are_exact(self, phase):
        """FRFs of the continuous modal model, including modes outside the
        band, are fitted exactly for any residue phase."""
        f = np.linspace(20.0, 200.0, 721)
        jw = 2j * np.pi * f[:, None]
        poles = np.array(
            [-6 + 2j * np.pi * 60.0, -9 + 2j * np.pi * 110.0, -7 + 2j * np.pi * 170.0]
        )
        outside = np.array([-8 + 2j * np.pi * 4.0, -8 + 2j * np.pi * 600.0])
        rng = np.random.default_rng(5)
        residues = np.exp(1j * phase) * rng.uniform(5, 20, (3, 2))
        h = sum(
            r[None, :] / (jw - p) + np.conj(r)[None, :] / (jw - np.conj(p))
            for p, r in zip(poles, residues, strict=True)
        )
        for p in outside:
            r = np.exp(1j * phase) * 30
            h = h + r / (jw - p) + np.conj(r) / (jw - np.conj(p))
        model = dsp.room_acoustics.modal_residues(dsp.Spectrum(f, h), poles)
        assert model.f_range_hz == (20.0, 200.0)
        np.testing.assert_allclose(model.residues[..., 0], residues, rtol=0.02)
        h_model = model.frequency_response(f)[..., 0]
        assert np.linalg.norm(h_model - h) / np.linalg.norm(h) < 0.005

    def test_reflected_poles_are_reported(self):
        fs = 2_000
        t = np.arange(fs) / fs
        decaying = np.exp(-8 * t) * np.cos(2 * np.pi * 70 * t)
        growing = 0.05 * np.exp(2 * t) * np.cos(2 * np.pi * 130 * t)
        ir = dsp.ImpulseResponse(
            None, (decaying + growing)[:, None], fs, constrain_amplitude=False
        )
        estimator = dsp.room_acoustics.MatrixPencil(orders=(4, 8, 12))
        result = dsp.room_acoustics.identify_modes(ir, estimator, (30.0, 200.0))
        last = result.stabilization[-1]
        f = last.poles_s.imag / (2 * np.pi)
        assert last.reflected[np.argmin(np.abs(f - 130))]
        assert not last.reflected[np.argmin(np.abs(f - 70))]

    def test_autoregressive_with_warping(self):
        irs, poles, _ = _modal_irs()
        estimator = dsp.room_acoustics.AutoRegressive(
            orders=tuple(range(8, 61, 4)), warping_factor=-0.3
        )
        result = dsp.room_acoustics.identify_modes(
            irs[0].get_channels(0), estimator, self.f_range, fit_residues=False
        )
        found = result.model.poles_s
        for p in poles:
            j = np.argmin(np.abs(found.imag - p.imag))
            assert abs(found[j].imag - p.imag) / (2 * np.pi) < 0.2
            assert abs(found[j].real - p.real) < 0.1 * abs(p.real)

    def test_vector_fitting_resolves_close_modes_from_spectra(self):
        """Exact rational FRFs: two pairs of close modes and strong modes
        outside of the band."""
        f = np.linspace(25.0, 120.0, 951)
        s = 2j * np.pi * f[:, None]
        rng = np.random.default_rng(1)
        f0 = np.array([30.8, 52.1, 88.75, 89.6, 104.28, 105.64, 112.3])
        poles = -4.5 + 2j * np.pi * f0
        residues = rng.normal(size=(len(f0), 3)) + 1j * rng.normal(size=(len(f0), 3))
        h = sum(
            r / (s - p) + r.conj() / (s - p.conjugate())
            for p, r in zip(poles, residues, strict=True)
        )
        for p in (-6 + 2j * np.pi * 15, -6 + 2j * np.pi * 160):
            h = h + 3 / (s - p) + 3 / (s - np.conj(p))
        estimator = dsp.room_acoustics.VectorFitting(orders=tuple(range(14, 31, 2)))
        result = dsp.room_acoustics.identify_modes(
            dsp.Spectrum(f, h),
            estimator,
            (25.0, 120.0),
            dsp.room_acoustics.StabilityCriteria(frequency_tolerance=0.002),
        )
        found = result.model.poles_s
        assert len(found) == len(poles)
        np.testing.assert_allclose(found, poles, rtol=1e-6)
        error = result.model.residues[..., 0] - residues
        assert np.linalg.norm(error) < 0.03 * np.linalg.norm(residues)

    def test_vector_fitting_drops_weak_poles(self):
        irs, poles, _ = _modal_irs()
        counts = {}
        for amplitude_range_db in (None, 30.0):
            estimator = dsp.room_acoustics.VectorFitting(
                orders=(30, 40), amplitude_range_db=amplitude_range_db
            )
            counts[amplitude_range_db] = [
                len(entry.poles_s)
                for entry in dsp.room_acoustics.iter_poles(irs, estimator, self.f_range)
            ]
        assert all(n >= len(poles) for n in counts[30.0])
        assert all(a <= b for a, b in zip(counts[30.0], counts[None], strict=True))
        assert counts[30.0] != counts[None]

    def test_vector_fitting_orders_that_do_not_fit_are_empty(self):
        f = np.linspace(40.0, 50.0, 6)
        h = 1 / (2j * np.pi * f - (-5 + 2j * np.pi * 45))
        estimator = dsp.room_acoustics.VectorFitting(orders=(2, 6))
        entries = list(
            dsp.room_acoustics.iter_poles(dsp.Spectrum(f, h), estimator, (40.0, 50.0))
        )
        assert len(entries[0].poles_s) == 1
        assert len(entries[1].poles_s) == 0

    def test_parallel_filter_reproduces_the_modes(self):
        fs = 4_000
        _, poles, residues = _modal_irs(fs=fs)
        model = dsp.room_acoustics.ModalModel(poles, residues, None, None, self.f_range)
        expected = model.to_ir(fs, 3000)[0].time_data[:, 1]
        parallel = model.to_parallel_filter(fs, output=1, input=0)
        assert len(parallel.poles) == len(poles)
        np.testing.assert_allclose(
            parallel.get_ir(3000).time_data[:, 0],
            expected,
            atol=1e-9 * np.abs(expected).max(),
        )

    def test_parallel_filter_fitted_to_an_impulse_response(self):
        fs = 4_000
        _, poles, residues = _modal_irs(fs=fs)
        model = dsp.room_acoustics.ModalModel(poles, residues, None, None, self.f_range)
        td = model.to_ir(fs, 16000)[0].time_data[:, :1].copy()
        td[0] += 0.5 * np.abs(td).max()
        ir = dsp.ImpulseResponse(None, td, fs, constrain_amplitude=False)
        errors = {}
        for n_fir in (0, 1):
            parallel = model.to_parallel_filter(fs, impulse_response=ir, n_fir=n_fir)
            out = parallel.get_ir(16000).time_data[:, 0]
            errors[n_fir] = np.linalg.norm(out - td[:, 0]) / np.linalg.norm(td)
        assert errors[1] < 1e-6
        assert errors[0] > 100 * errors[1]
        model_without_residues = dsp.room_acoustics.ModalModel(
            poles, None, None, None, self.f_range
        )
        parallel = model_without_residues.to_parallel_filter(
            fs, impulse_response=ir, n_fir=1
        )
        assert len(parallel.poles) == len(poles)

    def test_vector_fitting_to_parallel_filter(self):
        irs, _, _ = _modal_irs()
        fs = irs[0].sampling_rate_hz
        result = dsp.room_acoustics.identify_modes(
            irs, dsp.room_acoustics.VectorFitting(), (30.0, 200.0)
        )
        parallel = result.model.to_parallel_filter(fs, output=2, input=1)
        target = irs[1].time_data[:, 2]
        out = parallel.get_ir(len(target)).time_data[:, 0]
        assert np.linalg.norm(out - target) < 0.05 * np.linalg.norm(target)

    def test_parallel_filter_invalid_settings(self):
        _, poles, residues = _modal_irs()
        model = dsp.room_acoustics.ModalModel(poles, residues, None, None, self.f_range)
        with pytest.raises(AssertionError):
            model.to_parallel_filter(4_000, n_fir=2)
        with pytest.raises(AssertionError):
            model.to_parallel_filter(300)


class TestPearsonHelpers:
    def test_same_as_scipy(self):
        from scipy.stats import pearsonr

        from dsptoolbox.helpers.other import _pearson_r, _pearson_r_growing

        x = np.arange(5000) / 48e3
        y = -60.0 * x + np.cumsum(_rng.normal(0, 1e-2, len(x)))
        lengths = np.array([2, 10, 777, 5000])
        expected = [pearsonr(x[:n], y[:n])[0] for n in lengths]
        np.testing.assert_allclose(
            [_pearson_r(x[:n], y[:n]) for n in lengths], expected, atol=1e-10
        )
        np.testing.assert_allclose(
            _pearson_r_growing(x, y, lengths), expected, atol=1e-10
        )

    def test_invalid_lengths(self):
        from dsptoolbox.helpers.other import _pearson_r, _pearson_r_growing

        x = np.arange(5.0)
        with pytest.raises(ValueError):
            _pearson_r(x[:1], x[:1])
        with pytest.raises(ValueError):
            _pearson_r_growing(x, x, np.array([1, 4]))
        assert np.isnan(_pearson_r(x, np.ones(5)))

    def test_fit_line_same_as_polyfit(self):
        from scipy.stats import pearsonr

        from dsptoolbox.helpers.other import _fit_line

        for start, n in ((0.0, 2), (0.0, 5000), (5.0, 5000)):
            x = start + np.arange(n) / 48e3
            y = 3.0 - 60.0 * x + _rng.normal(0, 0.5, n)
            slope, intercept, r = _fit_line(x, y)
            np.testing.assert_allclose([slope, intercept], np.polyfit(x, y, 1))
            np.testing.assert_allclose(r, pearsonr(x, y)[0])
        with pytest.raises(ValueError):
            _fit_line(x[:1], x[:1])


class TestExactExponentialDecay:
    """h**2 = 10**(-6 t/T): every parameter has a closed form. The two channels
    have different reverberation times."""

    fs_hz = 48000
    t60_s = np.array([0.5, 1.0])
    t = np.arange(2 * 48000)[:, None] / 48000
    ir = dsp.ImpulseResponse(
        None, np.vstack([np.zeros((100, 2)), 10 ** (-3 * t / t60_s)]), 48000
    )

    @pytest.mark.parametrize(
        "mode, factor",
        [
            (dsp.room_acoustics.ReverbTime.T20, 1.0),
            (dsp.room_acoustics.ReverbTime.T30, 1.0),
            (dsp.room_acoustics.ReverbTime.T60, 1.0),
            (dsp.room_acoustics.ReverbTime.Adaptive, 1.0),
            # Time for the first 10 dB
            (dsp.room_acoustics.ReverbTime.EDT, 1 / 6),
        ],
    )
    def test_reverb_time_of_each_channel(self, mode, factor):
        t60_s, correlation = dsp.room_acoustics.reverb_time(
            self.ir, mode, automatic_trimming=False
        )
        np.testing.assert_allclose(t60_s, self.t60_s * factor, rtol=2e-3)
        np.testing.assert_allclose(correlation, -1.0, atol=1e-6)

    def test_energy_descriptors(self):
        """With the energy decaying as exp(-t/tau), tau = T / (6 ln 10):
        D50 = 1 - exp(-50 ms/tau), C80 = 10 lg(exp(80 ms/tau) - 1), Ts = tau."""
        tau = self.t60_s / (6 * np.log(10))
        kinds = dsp.room_acoustics.RoomAcousticsDescriptor
        for kind, expected in (
            (kinds.D50, 1 - np.exp(-0.05 / tau)),
            (kinds.C80, 10 * np.log10(np.exp(0.08 / tau) - 1)),
            (kinds.CenterTime, tau),
        ):
            value = dsp.room_acoustics.descriptors(
                self.ir, kind, automatic_trimming_rir=False
            )
            # One sample is 0.06 % of tau
            np.testing.assert_allclose(value, expected, rtol=2e-3, atol=2e-3)


class TestRoomModeShapes:
    dimensions_m = np.array([5.0, 4.0, 3.0])
    room = dsp.room_acoustics.ShoeboxRoom(dimensions_m, t60_s=1.0)

    def test_mode_frequencies(self):
        """c/2 * sqrt((nx/lx)**2 + ...), in ascending order."""
        modes = self.room.get_room_modes(max_order=2, c=340.0)
        assert len(modes) == 3**3 - 1
        assert np.all(np.diff(modes[:, 0]) >= 0)
        table = {tuple(m[1:].astype(int)): m[0] for m in modes}
        assert table[(1, 0, 0)] == pytest.approx(34.0)
        assert table[(0, 2, 0)] == pytest.approx(85.0)
        assert table[(1, 1, 0)] == pytest.approx(np.hypot(34.0, 42.5))
        assert table[(0, 0, 1)] == pytest.approx(170.0 / 3)

    def test_transfer_function_has_a_mode_only_away_from_its_node(self):
        """The first axial mode has a pressure node in the middle of the room."""
        c = 340.0
        f = np.arange(20.0, 40.0, 0.1)
        corner = np.zeros(3)

        def response(x):
            p, _, _ = self.room.get_analytical_transfer_function(
                corner, np.array([x, 0.0, 0.0]), f, 4, generate_plot=False, c=c
            )
            return np.abs(p)

        opposite, middle = response(5.0), response(2.5)
        # The tails of the other modes shift the peak a little
        assert f[np.argmax(opposite)] == pytest.approx(34.0, abs=0.3)
        # Only the smooth tails of the higher modes are left at the node
        slope = np.diff(middle[(f > 30.0) & (f < 38.0)])
        assert np.all(slope > 0) or np.all(slope < 0)
        # Damping of all modes: 3 dB width of 2.2 / T60
        above = f[opposite > np.max(opposite) / np.sqrt(2)]
        assert above[-1] - above[0] == pytest.approx(2.2, abs=0.25)


def test_descriptors_of_bands_regard_the_trimming_parameter():
    rng = np.random.default_rng(0)
    n = np.arange(48000)
    x = rng.normal(0, 0.1, len(n)) * np.exp(-n / 3000)
    ir = dsp.ImpulseResponse(None, x + rng.normal(0, 0.005, len(n)), 48000)
    d50 = dsp.room_acoustics.RoomAcousticsDescriptor.D50
    values = []
    for trimming in (True, False):
        expected = dsp.room_acoustics.descriptors(ir, d50, trimming)
        bands = dsp.room_acoustics.descriptors(
            dsp.MultiBandSignal([ir, ir]), d50, trimming
        )
        np.testing.assert_allclose(bands, [expected, expected])
        values.append(expected[0])
    assert values[0] != pytest.approx(values[1], rel=1e-3)


@pytest.mark.parametrize("trimming", [True, False])
def test_reverb_time_of_an_ir_that_starts_at_its_peak(trimming):
    fs = 48000
    x = 10 ** (-3 * np.arange(fs) / fs / 0.5)
    rt, _ = dsp.room_acoustics.reverb_time(
        dsp.ImpulseResponse(None, x, fs),
        dsp.room_acoustics.ReverbTime.T20,
        automatic_trimming=trimming,
    )
    assert rt[0] == pytest.approx(0.5, rel=1e-2)


def test_reverb_time_uses_the_passed_start():
    """The decay is 0.2 s in the first 100 ms and 1 s afterwards."""
    fs = 8000
    t = np.arange(2 * fs) / fs
    level_db = np.where(t < 0.1, -300 * t, -30 - 60 * (t - 0.1))
    x = 10 ** (level_db / 20)
    ir = dsp.ImpulseResponse(None, x, fs)
    mode = dsp.room_acoustics.ReverbTime.T20
    start = int(0.1 * fs)
    late, _ = dsp.room_acoustics.reverb_time(ir, mode, start, automatic_trimming=False)
    assert late[0] == pytest.approx(1.0, rel=0.02)
    late, _ = dsp.room_acoustics.reverb_time(
        dsp.MultiBandSignal([ir, ir]), mode, start, automatic_trimming=False
    )
    np.testing.assert_allclose(late, 1.0, rtol=0.02)
