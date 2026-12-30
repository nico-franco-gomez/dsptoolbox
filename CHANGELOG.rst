Changelog
=========

All notable changes to `dsptoolbox
<https://github.com/nico-franco-gomez/dsptoolbox>`_ will be documented in this file.

The format is based on `Keep a
Changelog <http://keepachangelog.com/en/1.0.0/>`__ and this project
adheres to `Semantic Versioning <http://semver.org/spec/v2.0.0.html>`_.

Unreleased
----------
Bugfix
~~~~~~
- `room_acoustics.identify_modes` and `stabilize_poles`: a single mode was found two or
  three times, with nearly the same frequency, if its decay rate drifted over the model
  orders by more than the tolerance. The residues of these copies were far too large.
  Modes of similar frequency are still told apart if the model orders have a pole for
  each of them

`0.12.2 <https://pypi.org/project/dsptoolbox/0.12.2>`_ -
---------------------
Bugfix
~~~~~~
- `transfer_functions.trim_ir`: since 0.12.1, the end of a response that disappears
  in the noise soon after the impulse was found far too late, e.g., 320 ms instead of
  40 ms after it for a noisy harmonic of a sweep measurement. Windows of 10 ms are
  used for all lengths again. Ends far above the noise floor are still left out, so
  the correction for beating modes remains

`0.12.1 <https://pypi.org/project/dsptoolbox/0.12.1>`_ -
---------------------
Bugfix
~~~~~~
- `transforms.vqt`: `gamma` was halved with every octave towards low frequencies, and
  reduced further for high sampling rates, so that the result was close to a
  constant-Q transform. At 65 Hz, the bandwidth was 6.5 Hz instead of 81 Hz with the
  default of 50 Hz and 12 bins per octave
- `transforms.vqt`: the returned frequencies differed from those of the bins by up to
  one bin. The bins now start exactly at C of the first octave for any
  `bins_per_octave`; with 12 bins per octave, they are the same as before
- `transfer_functions.trim_ir`, and with it `room_acoustics.reverb_time` and
  `descriptors` with automatic trimming: narrow bands with beating modes could end at
  the first dip of the envelope, far above the noise floor. The center time was up to
  80 % too short, and C80 infinite. An end now has to be within 20 dB of the level at
  the end of the recording, and windows of 10 ms are only used for short IRs

`0.12.0 <https://pypi.org/project/dsptoolbox/0.12.0>`_ -
---------------------
Added
~~~~~
- Support for Python 3.15, with wheels for all platforms
- Rust implementations of `process_block` for all structures of ``realtime``
- `FadeType.RaisedCosine`: half of a Hann window (zero slope at both ends)
  for the fades of signals and generators
- `transforms.cepstrum(..., remove_delay=True)` removes the linear phase of
  an integer delay before the complex cepstrum and returns the delays;
  `from_complex_cepstrum(..., delay_samples=...)` applies them again (as
  MATLAB's `cceps`/`icceps`)
- `Filter.high_order_eq`: minimum-phase peaking, low-shelf and high-shelf
  equalizers of any order from Butterworth, Bessel, Chebyshev or elliptic
  prototypes. The gain at the corner of a shelf is half of its gain (in dB), and
  `q` scales the quality factor of its sharpest section
- `transfer_functions.window_frequency_dependent`: `center_samples` sets the
  position of the window; `cycles` can be a fraction, and the default of
  `end_window_value_db` is -60 instead of -50. It is computed with a few
  FFTs per octave instead of a sum for each frequency: 14 ms instead of 4 s (0.7 s
  with numba) for 0.5 s at 48 kHz. Numba is no longer used for it. The window
  lengths are not rounded to samples any more, and the value at 0 Hz is the sum
  of the IR instead of 0
- `Filter.is_stable` (all poles inside the unit circle) and
  `Filter.is_minimum_phase` (all zeros inside the unit circle). The roots are
  taken from the zpk representation, per second-order section, or from ba
- `Filter.get_inverse()` returns `1 / H(z)` in the filter's own
  representation (zpk, sos or ba) and warns when the inverse is unstable
- `generators.white_noise`, `pink_noise`, `red_noise` and `blue_noise`:
  Gaussian white noise filtered with `filterbanks.pinking_filter` (twice for
  red noise, its inverse for blue noise), set by its RMS level. The filters'
  start-up transients are discarded
- Modal analysis in ``room_acoustics``: `identify_modes` finds the modes of a
  multi-input, multi-output FRF matrix with the estimators `CMIF`,
  `MatrixPencil`, `LSCF` (PolyMAX for several inputs) or `AutoRegressive`. The
  parametric estimators use a stabilization over model orders
  (`StabilityCriteria`); `iter_poles` yields the poles of every order
- `VectorFitting` estimator for the modal analysis: relaxed (fast) vector
  fitting with common poles for all FRFs. It works on impulse responses or
  spectra, stays well conditioned for closely-spaced modes and drops weak
  poles by their peak magnitude
- `ModalModel.to_parallel_filter` gives a `realtime.ParallelFilter` with one
  section per mode: by impulse invariance from the residues, or with the
  numerators and an FIR part fitted to an impulse response for the fixed poles
- `modal_residues` in ``room_acoustics``: least-squares frequency-domain fit of
  the residues of given poles, with residual terms for out-of-band modes. The
  resulting `ModalModel` gives the modal parameters, frequency responses and
  impulse responses
- The frequency-domain modal analysis (`CMIF`, `LSCF`, `VectorFitting` and
  `modal_residues`) accepts complex `Spectrum` objects (e.g., from
  `compute_transfer_function`) besides impulse responses
- `iter_poles` yields `OrderPoles` with the mask of poles that were reflected
  inside the unit circle; `ModeIdentification.stabilization` holds
  `StabilizationOrder` entries with the same information
- `stabilize_poles` in ``room_acoustics``: the stabilization step of
  `identify_modes` for the poles from `iter_poles`, so that other criteria can be
  tried without estimating the poles again
- `AutoRegressive` estimator: optional frequency warping (`warping_factor`)
- `ArmaMethod.MatrixPencil` and `ArmaMethod.LSCF` for `filterbanks.arma`. These
  filters are always stable and are created from zeros, poles and gain
  (second-order sections) instead of polynomial coefficients
- `pencil_fraction` parameter of `filterbanks.arma`
- `filterbanks.arma` reflects unstable poles inside the unit circle for every
  method, so the filter is always stable. For the methods with polynomial
  coefficients, the gain is corrected to keep the magnitude response and the
  filter is then created from zeros, poles and gain. `SteiglitzMcBride` also
  reflects unstable poles in every iteration, so it no longer diverges
- `AbsorptionMaterial` in ``room_acoustics``: absorption coefficients of common
  materials in octave bands, a selection from the database of pyroomacoustics
- `Directivity`, `DirectivityPattern` and `Orientation` in ``room_acoustics``:
  first-order directivities (omnidirectional, cardioids, figure-of-eight or any
  custom coefficient). Pattern and orientation can be different for each octave
  band. `generate_synthetic_rir` regards them with
  `source_directivity` and `receiver_directivity`
- `TabulatedDirectivity` in ``room_acoustics``: gains over the angle for each
  octave band, from any model or from polar measurements
  (`TabulatedDirectivity.from_polar_measurement`)
- `room_acoustics.generate_synthetic_rir` returns the contribution of each
  octave band with `return_bands=True`
- `Wall`, `ShoeboxRoom.set_wall_absorption` and the parameter `wall_absorption`
  of `ShoeboxRoom`: absorption of each wall from materials or coefficients. The
  results of each band are in `ShoeboxRoom.wall_absorption` (`WallAbsorption`).
  Coefficients of 0 and 1 are possible

Bugfix
~~~~~~
- `minimum_phase`, `min_phase_ir` and `transforms.cepstrum` returned only NaN if
  the spectrum had an exact zero in one bin (e.g., a pulse without DC, or
  silence)
- `latency` of several channels against the first one (without a second signal)
  returned the delays in reverse order
- `realtime.FIRUniformPartitioned` with more than one channel: all channels
  shared one position in the buffer, so that every output was wrong
- `room_acoustics.generate_synthetic_rir`:

  - the coefficients of the detailed absorption for north and south were used for
    the walls perpendicular to x, and those for east and west for the ones
    perpendicular to y
  - with detailed absorption, every band ended with the mean reverberation time,
    so that long decays of single bands were cut off. All reflections
    within the total length are now regarded, with and without detailed absorption
  - reflections that arrive in the same sample are added. Before, some of them
    were lost
  - the noise tail also works with detailed absorption, with the reverberation
    time of each band, as well as a single band for all walls
  - the noise tail was `nan` when no reflection arrived close to its start

- `ShoeboxRoom` updates `schroeders_frequency` and `critical_distance_m` with
  the absorption of the walls, and `check_if_in_room` rejects negative
  coordinates
- ``import dsptoolbox`` no longer loads matplotlib and seaborn: they are only
  loaded with the first plot. This saves the import time, above all on a new
  computer, where matplotlib first looks for all fonts. The default plotting
  style is also applied with the first plot, and keeps settings that were
  changed before. Call `plots.use_default_style()` to have it earlier, e.g.,
  for figures that are created with matplotlib and passed as `ax`
- `transforms.cwt(..., synchrosqueezed=True)` (Python and Rust): high
  frequencies appeared too low (12 kHz at 7.6 kHz for 48 kHz), since the
  instantaneous frequency came from central differences. It now comes from the
  phase steps between samples, which are exact up to Nyquist. The level no
  longer grows with the number of frequencies: a sinusoid has the level of the
  scalogram without squeezing. Scales no longer cancel partly at high
  frequencies, and coarse frequency vectors no longer lose energy.
  `apply_synchrosqueezed_normalization` gives the density of Eq. (2.4) of the
  reference; before, its weights did not fit the normalization of the wavelets.
  It also needs only about a third of the memory
- `transforms.cepstrum` computed the complex cepstrum from the principal
  value of the phase, which is wrong whenever the phase wraps (any delay,
  most measured responses). It now uses the unwrapped phase and a two-sided
  spectrum, so that `from_complex_cepstrum` inverts it exactly
- `transfer_functions.trim_ir` failed with ``ValueError: cannot convert float
  NaN to integer`` for impulse responses shorter than about 20 ms after the
  impulse (the noise floor came from an empty tail). Such IRs are now only
  trimmed at the beginning, with a warning; the safety distance to the noise
  floor is skipped without enough noise after the end or for digital silence
- `transfer_functions.compute_transfer_function` returned the square root of
  the transfer function (gain and phase) and of the coherence for signals
  with an amplitude spectrum scaling, such as the default ``FFTBackward``:
  Welch's method took the square root of the auto- and cross-spectra. They
  are now always computed as power spectra
- `distances.log_spectral` integrated the squared level difference over
  frequency without dividing by the bandwidth, so it returned the log
  spectral distance multiplied by sqrt(bandwidth in Hz) (about 141 for the
  default 20 Hz - 20 kHz). It now returns the RMS level difference in dB.
  `distances.itakura_saito` is averaged over the band in the same way and
  uses the natural logarithm of its definition. Both include the upper band
  edge and floor bins without energy, so they no longer give `inf` or `nan`
- `Spectrum.apply_octave_smoothing` clips the smoothed magnitudes at zero, as
  `Signal` already did. Round-off of the FFT convolution made magnitude
  spectra with a large dynamic range slightly negative, which raised an
  `AssertionError` (e.g., for measurements at high sampling rates)
- `transforms.warp_filter` failed with a `TypeError` for every warping factor:
  the gain correction used the `WarpingFactor` instead of its numeric value
- `room_acoustics.reverb_time` (and the bass ratio in `descriptors`): the
  compensation for the energy after the end of the impulse response used the
  slope of the fitted decay as its intercept and vice versa, and was computed
  for the intersection with the noise instead of for the end of the integrated
  signal. Reverberation times change, above all for impulse responses that end
  before the decay is over or with a noise floor less than about 50 dB below
  the start of the decay
- `transfer_functions.trim_ir` and the automatic trimming in `room_acoustics`
  no longer depend on the level of the impulse response. With a peak clearly
  above 1, or in low frequency bands, often only the first few milliseconds
  were kept, which gave much too short reverberation times
- `transfer_functions.trim_ir` could return an end after the last sample for
  impulse responses that stop before their decay is over. With automatic
  trimming, `room_acoustics.reverb_time` then failed with an `IndexError`
- `room_acoustics.generate_synthetic_rir` failed with an `IndexError` for rooms
  with one side much longer than another (e.g., 9 x 5 x 2.5 m): the most distant
  image sources arrived after the end of the computed vector. With numba
  installed, it wrote outside of the array instead, without an error
- Welch's method (spectra, cross-spectral matrix and
  `transfer_functions.compute_transfer_function`) no longer averages a last
  frame that is filled up with zeros. It lowered the level (by 0.25 dB with 8
  frames), and its edge spread sines over all frequencies, with a coherence that
  was much too high
- `lufs_integrated` left out the last block if the signal ended with it, and
  returned `NaN` for a signal of exactly one block (400 ms)
- `SpectrumAverageMethod.Median` gave levels that were too high by about the
  number of averaged frames (7 dB with 8 frames, 17 dB with 80), and complex
  numbers for power spectra
- `realtime.ParallelFilter` creates its sections at instantiation: one per
  complex pole in the given order, followed by the real poles in pairs.
  `set_coefficients` follows this order (before, the order of `zpk2sos`) and
  no longer needs a previous call to `fit_to_ir`
- The CMIF is now computed from the SVD of the FRF matrix H(omega) at every
  frequency (outputs x inputs) instead of an auxiliary matrix built from the
  spectra. Impulse responses are no longer truncated to 1 second
- `spectral_deconvolve` computes both spectra with exactly the length of the
  inverse FFT. Before, they were zero-padded to a fast FFT length while the
  inverse FFT used the signal length, which shifted and smeared the impulse
  response for most lengths (with and without `padding`). The signals'
  spectrum parameters (e.g., scaling) no longer affect the result
- The cross-spectral matrix of `Signal.get_csm` always contains squared
  quantities (breaking for the amplitude scalings, such as the default
  ``FFTBackward``): the square root that was taken halved the phase between the
  channels and gave wrong levels and positions in all frequency-domain
  beamformers. `AmplitudeSpectrum` now gives the same matrix as
  `PowerSpectrum`. With the FFT method, the physical scalings were computed
  for about a quarter of the length, and DC and the last bin were halved for all
  scalings
- Welch's method with `AmplitudeSpectrum` or `AmplitudeSpectralDensity` took the
  square root of the scaling factor. The level was wrong by a factor that
  depends on the window length (19 for 1024 samples)
- Welch's method and the spectrogram remove the mean of each frame before the
  window is applied. Before, a constant offset leaked into the next bins
- Welch's method with an odd window length halved the last bin, which is not
  Nyquist
- The spectrogram with `padding=False` only contains complete frames (breaking).
  The last ones were filled up with zeros. Signals shorter than the window raise
  an error
- `generators.oscillator` with `uncorrelated=True` retains the waveform: the random
  phase of each channel is now a time shift. It was the same for all harmonics,
  which deformed square, triangle and sawtooth waves
- `spectrum_parameters.smoothing` is also applied with Welch's method; it was
  ignored. The smoothing of plots was ignored for power scalings
- `transforms.istft` failed or was wrong for overlaps that are no integer number
  of samples, without overlap, for odd window lengths and for
  the scalings `AmplitudeSpectrum` and `AmplitudeSpectralDensity`. Power
  scalings raise an error, since they contain no phase
- `Signal.get_spectrogram` returned an outdated result after the cache was
  deactivated
- `Spectrum.to_signal` treated the spectra of signals with an odd length as if
  they had an even one: the result was a sample shorter and distorted
- `Spectrum.get_interpolated_spectrum` failed with `Extend` for the linear
  scheme. For the complex domains, the values outside of the range had a wrong
  phase or none
- `Spectrum.trim` raised an `IndexError` for a lower limit above the range
- `transfer_functions.average_irs(..., time_average=False)` was wrong for
  lengths that are not fast for the FFT
- `tools.reconstruct_from_framed_signal` and `tools.fractional_octave_smoothing`
  modified the window (and the frames) of the caller
- `activate_zi=True` of `Filter`, `FilterBank` and `LRFilterBank` starts at rest
  (breaking). The states were initialized for a constant input of 1, so that
  the first block contained a large transient. Filtering in blocks now gives the
  same as filtering the whole signal
- The conversions between second-order sections and polynomials keep leading
  zeros of a numerator. They were lost, i.e., the filter had less delay, among
  others in `realtime.IIRFilter.from_filter` and `realtime.ParallelFilter`
- FIR resampling with `Filter.filter_and_resample_signal` and the crossovers
  compensates the same delay for all lengths, `(len(b) - 1) // 2` samples at the
  higher rate, and returns `ceil(length * ratio)` samples
- `BiquadEqType.Inverter` did not invert the signal
- `realtime.ParallelFilter.fit_to_ir` left out the first numerator coefficient
  of each section since the last changes, and placed the coefficients of the
  FIR part wrongly with `fir_offset_ms`
- `realtime.LatticeLadderFilter.from_filter` ignored `a[0]`, which made it
  unstable for `Filter.biquad`, and the gain of FIR filters. Numerator and
  denominator can have different lengths
- `filterbanks.linkwitz_riley_crossovers` of second order with `zero_phase=True`
  did not add up to a flat response (-6 dB at the crossover)
- `GammaToneFilterBank.reconstruct` returned only `NaN`
- Crossovers with `activate_zi=True` and `downsample=True` failed the first time
  and then ignored the states
- `effects.Compressor`: attack and release times were swapped, and the downward
  soft knee amplified instead of attenuating. The level is now taken from the
  level detector, which was computed without being used, so that the gain no
  longer follows the waveform. The results change
- `effects.get_frequency_from_musical_rhythm` and
  `effects.get_time_period_from_musical_rhythm` were only right for 60 bpm: a
  faster tempo gave a lower frequency. `'32th'` was taken as a triplet
- Effects and `Signal.normalize` returned `NaN` (or raised an error) for
  channels without signal. They stay silent now
- `mix_percent` of `effects.Distortion` had no effect on hard distortions, since
  each part was scaled to the full peak level after mixing
- The static mode of `effects.SpectralSubtractor` used the magnitude of the noise
  as its power, so that the result depended on the level of the signal
- `effects.LFO` with a smoothed square wave has an amplitude of 1 (before, up
  to 1.55)
- The soft clip of `effects.Distortion` saturates at high levels. It folded back,
  since the input of the cubic function was not limited
- `effects.Chorus` delays its voices instead of reading ahead. A one-dimensional
  array of delays is a single voice, and `set_parameters` can be used afterwards
- `Signal` accepts a single sample. `Signal.activity_detector` failed when the
  noise was only one sample long or empty
- `transfer_functions.min_phase_ir` and `transfer_functions.minimum_phase` failed
  or returned the square root of the magnitude with `use_real_cepstrum=False`
- `transfer_functions.group_delay` with `remove_ir_latency=True` failed for the
  analytic computation. Both computations now remove the latency relative to the
  minimum-phase equivalent
- `transfer_functions.window_centered_ir` returned wrong start positions when the
  peak was after the half of the window. Some combinations of lengths failed or
  returned only zeros
- `transfer_functions.harmonic_distortion_analysis` does not modify a passed list
  of IRs. For a whole IR, the level of the fundamental was too low by about 6 %
  (and `thd_percent` too high), since the samples before the impulse, at the end
  of a deconvolved IR, were left out
- `room_acoustics.reverb_time` ignored `ir_start`, and failed for IRs that start at
  their peak
- `room_acoustics.descriptors` ignored `automatic_trimming_rir` for a
  `MultiBandSignal`
- The imaginary part of a complex `Signal` was lost in `pad_trim`,
  `modify_signal_length`, `trim_with_level_threshold`,
  `trim_with_time_selection`, `normalize`, `fade`, `apply_gain`, `detrend`,
  `delay`, `fractional_delay` and `resample`. `normalize` and
  `trim_with_level_threshold` use the magnitude of complex signals
- `filterbanks.arma` with `ArmaMethod.Prony` needed memory for the square of the
  IR length (18 GB for 1 s at 48 kHz)
- `Signal.dither` lost the imaginary part of a complex signal. It is dithered and
  truncated like the real part, with noise of its own

Misc
~~~~
- `process_block` of all structures in ``realtime`` changes the block in place,
  returns nothing and does not allocate (breaking). For `StateVariableFilter`
  the block has four columns, with the input in the first one
- The large source files were split by topic (e.g., `transfer_functions` into
  measurement, windowing, phase, ...; the plots and the processing methods of the
  classes are in base classes). The public names of the modules are the same,
  but imports from the inner files (e.g.,
  ``dsptoolbox.transforms.transforms``) must use the module instead
- `room_acoustics.generate_synthetic_rir` is much faster: from 3.6 s to 2 ms
  for one second in a room of 76 m³ with a reverberation time of 1 s, and from
  37 s to 13 ms with seven bands of detailed absorption (without numba). The
  image sources are combined from the three directions, and those that arrive
  after the end are left out. The sum is computed in Rust with several threads,
  or in NumPy without the extension (14 ms and 0.11 s). Numba is no longer used
- `filterbanks.arma` documents the poor conditioning of polynomial coefficients
  for clustered (e.g., low-frequency) poles at high orders
- `room_acoustics.reverb_time` with `ReverbTime.Adaptive` is about twice as
  fast, the other modes, `room_acoustics.descriptors` and
  `transfer_functions.trim_ir` by 10 to 20 %: correlation coefficients are
  computed without the unused p-value and, for the adaptive range, with
  running sums. Results are the same. The correlation coefficients of
  `latency` are computed in the same way
- Straight lines are fitted from direct sums instead of with `np.polyfit`.
  This makes `room_acoustics.reverb_time` faster by a further factor of about
  1.7, `room_acoustics.descriptors` and `transfer_functions.trim_ir` by 1.2 to
  1.4. Results are the same

Removed
~~~~~~~
- `apply_bandpass` of `room_acoustics.generate_synthetic_rir` (breaking). Pass
  any filter or filter bank as `post_filter` instead
- `ShoeboxRoom.add_detailed_absorption` and the dictionary
  `ShoeboxRoom.detailed_absorption` (breaking). Use `set_wall_absorption` with
  `Wall` instead of the names of the walls, and `wall_absorption`
- Parameter `use_detailed_absorption` of `room_acoustics.generate_synthetic_rir`
  (breaking). The absorption of the walls is always used when it is defined
- `find_modes` in ``room_acoustics`` (breaking). Use `identify_modes` instead
- `complex_mode_indicator_function` in ``room_acoustics`` (breaking). Use
  `identify_modes` with the `CMIF` estimator: the result contains the CMIF
  curves (`ModeIdentification.cmif`) and the modes at the peaks of the primary
  curve

`0.11.1 <https://pypi.org/project/dsptoolbox/0.11.1>`_ -
---------------------
Added
~~~~~
- Rust implementations for realtime filters, including FIR, IIR, Kautz and parallel topologies
- Rust implementations of the warp, Laguerre and CWT with synchrosqueezing transforms

Bugfix
~~~~~~
- Corrected and extended realtime filter and transform tests
- `ParallelFilter` can now take a full SOS for IIR coefficients in set_coefficients

Misc
~~~~
- Optimized synthetic room impulse response generation and beamformer processing
- Updated dependency versions
- Extended realtime filter documentation
- Added Rust-backed implementations and expanded native extension tests
- Ensure type safety by correcting all mypy issues across the code base

`0.10.3 <https://pypi.org/project/dsptoolbox/0.10.3>`_ -
---------------------
Bugfix
~~~~~~
- Corrected a plotting argument that was being dropped

`0.10.2 <https://pypi.org/project/dsptoolbox/0.10.2>`_ -
---------------------
Misc
~~~~
- Use default plotting style again

`0.10.1 <https://pypi.org/project/dsptoolbox/0.10.1>`_ -
---------------------
Misc
~~~~~~
- allow arbitrary fft lengths for spectrogram and periodogram

`0.10 <https://pypi.org/project/dsptoolbox/0.10>`_ -
---------------------
Misc
~~~~~~
A larger revision of the library:
- important changes to public API of base classes. Operations now belong mostly to the classes
  themselves and return copies without modifying the original data.
- the realtime filters moved into their own ``dsptoolbox.realtime`` module
- every string selector became an enum
- `Filter` is now built only through factory methods
- `AudioEffect` instances are stateless
- importing the library no longer has side effects (matplotlib style, ASIO, sounddevice).
- full type annotations and a `rng` parameter on every stochastic function for reproducible results.
- mypy checks largely corrected
- significant additions to the test spectrum_with_cycles
- documentation build warnings were addressed

Bugfix
~~~~~~~~
- `_rms` computed the standard deviation instead of the RMS (affecting `rms`, `crest_factor`, `snr` and RMS
normalization)
- `MultiBandSignal.collapse` corrupted its first band
- `Filter.filter_signal(activate_zi=True)` did not carry state correctly between calls.
- Others: See the full commit history for the complete list of breaking changes and fixes.

`0.9 <https://pypi.org/project/dsptoolbox/0.9>`_ -
---------------------
Added
~~~~~
- More methods to `arma` in ``filterbanks``
- Faster computation of group delay for impulse responses and FIR filters

Bugfix
~~~~~~
- some cases of `vqt` were crashing due to an index error
- corrected the frequency vector produced when obtaining the spectogram of a signal
- robustness checks while generating some windows in backend functions

Misc
~~~~
- Improved some type annotations
- Corrected and extended docstrings

`0.8 <https://pypi.org/project/dsptoolbox/0.8>`_ -
---------------------
Added
~~~~~
- New parameter to `spectrum_via_filterbank` in ``transforms``
- `lufs_integrated` in standard module
- Possibility of using true peak value in `crest_factor`
- `fractional_octave_bands` now returns frequencies as well

Bugfix
~~~~~~
- correction of synthesis filters in `qmf` filterbank
- robustness checks while generating some windows in backend functions

Misc
~~~~
- Updated dependencies and numba support for Python 3.14
- Extended test coverage for some functions
- Added length check for convolutions with similar length signals in `convolve_rir`
- Unified plotting parameters across all whole package and remove unnecessary parameters
- Improved some type annotations with overloads
- Corrected and extended docstrings

`0.7.4 <https://pypi.org/project/dsptoolbox/0.7.4>`_ -
---------------------
Added
~~~~~
- `window_ir_tukey` in ``transfer_functions``
- some channel handling methods to `Spectrum`
- `spectrum_via_filterbank` in ``transforms``

Misc
~~~~
- corrections and additions to documentation

`0.7.3 <https://pypi.org/project/dsptoolbox/0.7.3>`_ -
---------------------
Bugfix
~~~~~
- correct minus sign in `warp_frequency` to match the rest of the toolbox

Misc
~~~~
- corrections and additions to documentation

`0.7.2 <https://pypi.org/project/dsptoolbox/0.7.2>`_ -
---------------------
Added
~~~~~
- `warp_frequency` in ``tools``
- Spectrum class now has `normalize` and `add_gain` methods
- fractional delay via thiran's allpass filter in ``filterbanks``

Bugfix
~~~~~
- `arma` now has the correct order for burg's method
- avoid delivering unnecessary files in package distribution. 0.7.1 was yanked
  because of this

Misc
~~~~
- update dependencies and add support for python 3.14 (without numba)
- corrections to documentation
- default to ASIO usage with sounddevice

`0.7 <https://pypi.org/project/dsptoolbox/0.7>`_ -
---------------------
Added
~~~~~
- `trim_with_time_selection` in ``standard``
- `FIRUniformPartitionedMultichannel` in ``filterbanks``

Misc
~~~~
- made installation with numba optional
- renamed arguments of `spectral_deconvolve` for more clarity
- simplified and corrected the cepstrum computations
- removal of deprecated functions

`0.6.2 <https://pypi.org/project/dsptoolbox/0.6.2>`_ -
---------------------
Added
~~~~~
- new implementation for FIR filters in realtime: `FIROverlapSave` and
  `FIRUniformPartitioned`
- `crest_factor` in ``standard``
- `warp` in ``Spectrum`` class for warping using analytical function
- Warped filters in ``filterbanks`` both realtime and offline processing:
  `WarpedIIR` and `WarpedFIR`
- alternative constructors for realtime filters where it is sensible

Misc
~~~~
- made minimum phase computation more efficient
- added some type annotations

`0.6.1 <https://pypi.org/project/dsptoolbox/0.6.1>`_ -
---------------------
Added
~~~~~
- `alpha` parameter for minimum phase ir
- One-padding in spectrum
- `to_signal` in spectrum
- analytic computation can be now used for the excess group delay

Bugfix
~~~~~~
- fixed smoothing with logarithmic frequency vector
- room acoustics descriptors now do not modify the input time signal
- order for numba functions has been fixed so that it does not fail
  unexpectedly

Misc
~~~~
- `convolve_rir` now allows for any length of inputs
- use circle in `zp_plot` for filters instead of manually generating it
- clip dynamic range for minimum phase magnitude

`0.6 <https://pypi.org/project/dsptoolbox/0.6>`_ -
---------------------
Misc
~~~~
- renamed some arguments in `general_plot`, `plot_spectrogram` and `plot_spl`
- `lin_phase_from_mag` and `min_phase_from_mag` now use the spectrum class as
  an input
- most enums are checked exclusively. If a value is not regarded, a ValueError
  is raised
- refactored `window_frequency_dependent`. The computation is now parallelized
  and delivers a complex spectrum with a linear frequency vector

`0.5.3 <https://pypi.org/project/dsptoolbox/0.5.3>`_ -
---------------------
Added
~~~~~
- `combine_ir_with_dirac` now can take a gain value for the impulse when
  merging with the impulse
- `complex_smoothing` to ``transfer_functions``
- `MagnitudeNormalization` was extended to normalization of all channels using
  only the first channel as a reference. This maintains the gain relations
- `AllpassFirstOrder` was added to biquads
- thd_percent was added to `harmonic_distortion_analysis`

Bugfix
~~~~~~
- return for `two_axes` plot in ``plots`` now has also the second axis
- plots for the `LRFilterBank` were fixed after some parameters were no longer
  defaults

Misc
~~~~
- caching is now activated for certain parallelized computations
- most enums are checked exclusively. If a value is not regarded, a ValueError
  is raised

`0.5.2 <https://pypi.org/project/dsptoolbox/0.5.2>`_ -
---------------------
Added
~~~~~
- added new plot in ``plots`` with two y-axis on the same plot
- ``plot_bode`` to `ImpulseResponse`
- utility function `trim_with_level_threshold`
- `FirDesigner` in ``filter_banks``
- introduced `ensure_integer_delay` parameter for FirDesigner

Bugfix
~~~~~~
- `GroupDelayDesigner` was fixed when using interpolation to increase the
  frequency resolution. The threshold for triggering the interpolation step is
  now less strict
- fixed a bug where `harmonic_distortion_analysis` did not deliver the right
  type for the spectrum of the fundamental

Misc
~~~~
- made group delay computation faster
- fixes and additions to documentation
- requirements for devs were improved
- more type annotations in ``plots``

`0.5.1 <https://pypi.org/project/dsptoolbox/0.5.1>`_ -
---------------------
Added
~~~~~
- `get_next_power_2` in ``tools``
- `copy_with_new_time_data` for `Signal` and `ImpulseResponse`
- property `is_complex_signal` in `Signal`

Bugfix
~~~~~~
- fixed assertion where transfer function of `Filter` could not compute nyquist
- amplitude_scale_factor in `Signal` can only be read as property but not set
  by user. It is acquired when setting the time data
- metadata and metadata_str properties are computed on-demand for every class
- removed unused attribute `scale_factor` in `Signal`
- modify some f-Strings so that they are also compatible with python 3.11
- passing a single frequency to `linkwitz_riley_crossover` is now supported

Misc
~~~~
- memory footprint was reduced to minimum due to avoidance of copying multiple
  times at different stages
- added python 3.13 support
- file structure of helpers was rearranged for more clarity
- requirements for different python versions were specified
- fixed type annotations

`0.5 <https://pypi.org/project/dsptoolbox/0.5>`_ - 
---------------------
Added
~~~~~
- Various properties were added to `Signal` and `Filter` class. They are mostly
  computed dynamically
- `Spectrum` class that can handle magnitude and complex, multi-channel spectra
- Multiple enums in each module were added in order to replace all string
  parameters across the code base
- `Filter` has now `plot_taps()` for FIR filters
- `merge_filters` can now merge FIR or IIR filters with each other by
  convolving and appending SOS, respectively
- `Filter` can now start FIR filters from files
- `apply_gain` can now be applied to filters and filter banks
- `delay` function was applied to apply delay integer delays to signals. This
  is considerably more efficient than using `fractional_delay`
- `fractional_octave_smoothing` can now be applied to logarithmically spaced
  data
- `spectral_difference` computes the magnitude or complex difference between
  spectra
- `trim_ir` can now be applied to multichannel signals directly

Misc
~~~~
- `Filter` was thoroughly refactored. Its constructor is now simpler.
- `Signal` does not do implicit copies of the time data anymore and was largely
  refactored
- documentation and type annotations fixes
- renamed `merge_filterbanks` and `merge_signals` to `append_filterbanks` and
  `append_signals`. Now they can also get a list with more than 2 objects
- replaced binary string parameters with booleans across code base
- most classes have builder-pattern-like behavior that return the object when
  it has been modified


`0.4.8 <https://pypi.org/project/dsptoolbox/0.4.8>`_ - 
---------------------
Added
~~~~~
- `convert_sample_representation` in ``dsptoolbox.tools``
- `sum_all_channels` method in Signal class
- `get_group_delay` method in Filter class
- iterator in Signal class now iterates over the channels
- `StateSpaceFilter` in ``filterbanks``
- synchronized swept-sine was added a new type of chirp in ``generators``
- `clear_time_window` in Signal class
- `modify_signal_length` in ``dsptoolbox.*``

Misc
~~~~
- extended functionality of `find_ir_latency` in ``transfer_functions``
- dropped support for Python 3.10
- rescaling time data can be done directly in `resample`
- `PhaseLinearizer` and `GroupDelayDesigner` now can use two different
  integration methods. They also got a new parameter that allows for more
  flexible designs
- `trim_ir` can now trim the end of an IR without modifying the start

Bugfix
~~~~~~
- plotting in `LRFilterBank` now returns the plots just like the FilterBank
  class
- multiple docs fixes and type annotations
- `merge_filterbanks` was fixed so that the output is a (deep) copy of the
  input instead of a shallow one

`0.4.7 <https://pypi.org/project/dsptoolbox/0.4.7>`_ - 
---------------------
Added
~~~~~
- new `dft` in ``transforms`` for computing DFTs with any resolution
- `lpc` in ``transforms``
- `ExponentialAverageFilter` in ``filterbanks``
- support for python 3.13

Misc
~~~~
- improved precision of parallel filter by adding a third feed-forward
  coefficient to least-squares approximation
- replaced convolve with oaconvolve in multiple places for optimal handling
  with different signal lengths
- made framed signal methods available in ``dsptoolbox.tools``
- general doc corrections and additions
- added numba as new dependency for parallelizing some functions. It will be
  installed and used automatically if the current python environment is 3.12 or
  below. Support for numba and python 3.13 is not yet available.

Bugfix
~~~~~~
- fixed problem with group delay designer
- fixed a problem with array dimensions in autoregressive coefficients estimation

`0.4.6 <https://pypi.org/project/dsptoolbox/0.4.6>`_ - 
---------------------

Bugfix
~~~~~~
- corrected `excess_group_delay` due to different padding cases when removing
  the IR latency

`0.4.5 <https://pypi.org/project/dsptoolbox/0.4.5>`_ - 
---------------------
Added
~~~~~
- `FilterChain` in ``filterbanks`` for use in real-time applications
- `arma` in ``filterbanks`` for obtaining arbitrary IIR filter approximations
  to an impulse response

Misc
~~~~
- renamed smoothe to smoothing across the library
- zeros, poles and gain are now saved in `Filter`. They are returned instead
  of recomputing from the coefficients
- general doc improvements

Bugfix
~~~~~~
- corrected a bug where the time window of an impulse response did not match
  after some time-domain operation was applied to it
- fixed a problem with normalization in ``audio_io``
- fixed a problem with `Distortion` in ``effects``

`0.4.4 <https://pypi.org/project/dsptoolbox/0.4.4>`_ - 
---------------------
Added
~~~~~
- bark and erb approximations to warping factor
- `ParallelFilter` in ``filterbanks``
- `KautzFilter` in ``filterbanks``
- Realtime capabilities for filter `LatticeLadderFilter`, `StateVariableFilter`,
  `IIR`, `FIR`, `KautzFilter`
- `warp_filter` in ``transforms``
- `resample_filter` in ``standard``

Misc
~~~~
- moved `kautz` and `kautz_filters` functionality to `KautzFilter`

Bugfix
~~~~~~
- use the peak for `combine_ir_with_dirac` instead of delay with minimum-phase

`0.4.3 <https://pypi.org/project/dsptoolbox/0.4.3>`_ - 
---------------------
Added
~~~~~
- added `laguerre` to ``transforms``
- added `kautz` and `kautz_filters` to ``transforms``

Misc
~~~~
- energy decay curve is not corrected with compensation energy or pruned from
  noise when something during the estimation goes wrong (fallback strategy)
- updated README
- moved `warp_ir` to ``transforms`` and renamed to `warp`
- general documentation additions and fixes
- finding the end of an IR now also allows for defining a distance to noise
  floor

Bugfix
~~~~~~
- fixed a bug during the computation of the energy decay curve where
  phase-inverted peaks were not taken into account for the start of the
  impulse response

`0.4.2 <https://pypi.org/project/dsptoolbox/0.4.2>`_ - 
---------------------
Added
~~~~~~~
- `apply_gain` utility function in ``standard``
- beta parameter for arbitrary noise generation
- `GroupDelayDesigner` in ``filterbanks``
- nomalization of signals now accepts rms values

Misc
~~~~~
- frequency response interpolation with more interpolation modes
- refactored `PhaseLinearizer`

Bugfix
~~~~~~
- corrected a case where scaling of spectrum while plotting was wrong


`0.4.1 <https://pypi.org/project/dsptoolbox/0.4.1>`_ - 
---------------------

Bugfix
~~~~~~
- channel handling of ImpulseResponse


`0.4.0 <https://pypi.org/project/dsptoolbox/0.4.0>`_ - 
---------------------
Added
~~~~~~
- `ImpulseResponse` as a subclass of `Signal`. It handles time windows, coherence
  and plotting of those windows. Assertions for expected `ImpulseResponse` instead
  of `Signal` were added as well
- new module ``tools`` for computations with primitive data types, added time
  smoothing, interpolation of frequency response
- `get_transfer_function` in Filter and FilterBank
- analog-matched biquads in ``filterbanks``
- `gaussian_kernel` approximation in ``filterbanks``
- gain parameter functionality for some biquads
- new biquad types (lowpass and highpass first order, inverter)
- new explicit constructors for signal and filter
- pearson correlation as part quality estimator for latency computation
- new scaling parameter in synchrosqueezing of `cwt`
- new parameter in `window_frequency_dependent`

Bugfix
~~~~~~
- bugfix in `window_frequency_dependent` when querying a single frequency bin
- corrected plotting of spl when calibrated signal is passed

Misc
~~~~~~~
- got rid of signal type attribute. Use now `ImpulseResponse`
- general doc additions and fixes, type annotations
- `fractional_octave_smoothing` performance improved
- renamed some files of code base for consistency

`0.3.9 <https://pypi.org/project/dsptoolbox/0.3.9>`_ - 
---------------------
Added
~~~~~~
- `pinking_filter` in ``filterbanks`` module

Bugfix
~~~~~~
- fixed framed signal representation such that the last frames that need zero-padding
  can be left out
- biquad filter coefficients now use double precision by default
- minor fix in `window_frequency_dependent`

Misc
~~~~~~~
- added zero-padding while computing minimum phase ir for better results
- compatibility with numpy v2.0 has been ensured

`0.3.8 <https://pypi.org/project/dsptoolbox/0.3.8>`_ - 
---------------------

Misc
~~~~~~~
- renamed paramater `remove_impulse_delay` to `remove_ir_latency`
- changed default values in `PhaseLinearizer`
- general documentation improvements

Bugfix
~~~~~~
- `find_ir_latency` now searches for the latency in comparison to the minimum
  phase ir
- `harmonic_distortion_analysis` was fixed so that it can succesfully trim
  the fundamental ir

`0.3.7 <https://pypi.org/project/dsptoolbox/0.3.7>`_ - 
---------------------

Misc
~~~~~~~
- `trim_rir` has an improved approach where users do not need to set any
  parameters. It was also migrated to the ``transfer_functions`` module

Bugfix
~~~~~~
- `harmonics_from_chirp_ir` was fixed since it only searched for positive peaks
  in the IR to determine the impulse

`0.3.6 <https://pypi.org/project/dsptoolbox/0.3.6>`_ - 
---------------------

Added
~~~~~~~
- `set_latency` and `set_blocksize` in ``audio_io``
- `dither` in ``standard``

Misc
~~~~~~
- general documentation and small performance improvements

`0.3.5 <https://pypi.org/project/dsptoolbox/0.3.5>`_ - 
---------------------

Added
~~~~~~~
- `harmonic_distortion_analysis` in ``transfer_functions``
- added possibility of scaling the spectrogram
- calibration using any dBSPL value

Bugfix
~~~~~~~
- `reverb_time` now uses indices of peaks instead of -20 dBFS threshold since
  it delivers more accurate results
- now scaling a spectrum of a signal with a window is done correctly (taking
  the window into account)

Misc
~~~~~~
- general documentation and small performance improvements

`0.3.4 <https://pypi.org/project/dsptoolbox/0.3.4>`_ - 
---------------------

Added
~~~~~~~
- added support for `MultiBandSignal` in `hilbert` in module ``transforms``
- plot momentary spl added in `Signal`
- `PhaseLinearizer` can now adapt to an input group delay
- `find_modes` in ``room_acoustics`` can now find antiresonances and use a
  prominence value in dB for finding peaks in the CMIF
- `plot_phase` in signal class can now apply smoothing to the phase and also
  remove the delay of the impulse response
- `MultiBandSignal` can now return its time data

Bugfix
~~~~~~~
- a new criterion was added to `trim_rir` to reliably find the end of aqs RIR.
  It now looks at non-overlapping windows and expects the energy to decay
  monotonically after the impulse has arrived
- `window_centered_ir` fixed for certain lengths
- `generate_synthetic_rir` has been fixed after previous refactoring changed
  some underlying functions
- `noise` in ``generators`` has been now fixed since its previous slopes were
  erroneously defined in the amplitude spectrum instead of the power spectrum

Misc
~~~~~~
- general documentation and small performance improvements
- `window_frequency_dependent` is now optimized to be faster and can apply a
  window-dependent scaling to its output
- `MultiBandSignal` checks now for complex time data and ensures it is
  consistent in every band
- if `Signal` has `time_data_imaginary`, it is now also plotted in the
  `plot_time` method
- `get_spectrum` now returns the correctly scaled spectrum also when the method
  is standard
- updated some example notebooks
- `group_delay` functions in ``transfer_functions`` can apply now smoothing
- `reverb_time` now returns correlation coefficients as well
- corrected smoothing behavior in signal class when plotting


`0.3.3 <https://pypi.org/project/dsptoolbox/0.3.3>`_ - 
---------------------

Added
~~~~~~~
- added state variable filter `StateVariableFilter` discretized with a
  topology-preserving transform

Misc
~~~~~~
- Corrected orders for `linkwitz_riley_crossover` and added 2nd order

`0.3.1 <https://pypi.org/project/dsptoolbox/0.3.1>`_ - 
---------------------

Added
~~~~~~
- added returning the indices for start and stop in `trim_rir` in ``room_acoustics``

`0.3.0 <https://pypi.org/project/dsptoolbox/0.3.0>`_ - 
---------------------

Added
~~~~~~
- added `complementary_fir_filter` in ``filterbanks`` module
- `window_ir` in ``transfer_functions`` is now adaptive to the impulse
- added automatic trimming of room impulse responses for reverberation time
  and descriptors using a smooth envelope of the energy time curve. Additionally,
  added warning if `reverb_time` with Topt does not seem to find a good
  linear fit for the energy decay curve
- partly refactored `linkwitz_riley_crossover` and allow for odd order
  crossovers
- `PhaseLinearizer` in ``filterbanks`` module is now available for designing
  FIR filters to linearize a given phase response
- added `trim_rir` in ``room_acoustics`` for trimming RIRs in a parametrized
  manner

Bugfix
~~~~~~
- corrected scaling of spectrum in the case of amplitude spectrum in `signal`
  class
- corrected computation of minimum phase using log hilbert method
- corrected a case in `window_centered_ir` where padding was needed
- fixed a bug for `MultiBandSignal` where it could not add new bands in a
  multirate configuration

Misc
~~~~~
- docs and tests
- refactored `window_ir` for more flexibility and consistency
- now `compute_transfer_function` also returns the coherence
- change `LatticeLadderFilter` to be part of ``filterbanks`` module

`0.2.16 <https://pypi.org/project/dsptoolbox/0.2.16>`_ - 
---------------------
Added
~~~~~~
- renamed `spectral_average` into `average_irs` in ``transfer_functions``
  module. Now also a time-aligned average of irs can be done

Misc
~~~~~
- Refactored some backend functions

`0.2.14 <https://pypi.org/project/dsptoolbox/0.2.14>`_ - 
---------------------
Added
~~~~~~
- Distortion analysis of IR when measured with an exponential chirp

Bugfix
~~~~~~
- Selecting a bit depth for saving wav and flac files is now possible

`0.2.13 <https://pypi.org/project/dsptoolbox/0.2.13>`_ - 
---------------------
Added
~~~~~~
- ``reverb_time`` now has option ``Topt``

Bugfix
~~~~~~
- ``fade`` in ``log`` mode has been corrected to have the correct length
- ``istft`` in `transforms` module can handle different fft lengths

Misc
~~~~~~
- ``_welch`` is now faster when the autospectrum is computed

`0.2.12 <https://pypi.org/project/dsptoolbox/0.2.12>`_ - 
---------------------
Bugfix
~~~~~~
- ``window_frequency_dependent`` now handles frequency boundaries in vector
  properly

`0.2.11 <https://pypi.org/project/dsptoolbox/0.2.11>`_ - 
---------------------
Bugfix
~~~~~~
- bugfix in ``_check_ir_start_reverb``. Now any integer type can be used for the
  start indices
- ``combine_ir_with_dirac`` now takes into account the polarity of the original
  impulse response
- ``fractional_octave_smoothing`` can now clip values below 0

`0.2.10 <https://pypi.org/project/dsptoolbox/0.2.10>`_ - 
---------------------
Bugfix
~~~~~~
- bugfix in ``find_ir_latency``

`0.2.9 <https://pypi.org/project/dsptoolbox/0.2.9>`_ - 
---------------------
Added
~~~~~~
- ``find_ir_latency`` in `transfer_functions` module

Misc
~~~~~
- corrected and updated doc

`0.2.8 <https://pypi.org/project/dsptoolbox/0.2.8>`_ - 
---------------------
Added
~~~~~~
- ``warp_ir`` in the `transfer_functions` module
- ``LatticeLadderFilter`` in classes and standard module

Bugfix
~~~~~~~
- general bugfixes
- flake8 new standards applied, black formatter

Misc
~~~~~
- corrected and updated doc
- support for python 3.12 added

`0.2.7 <https://pypi.org/project/dsptoolbox/0.2.7>`_ - 
---------------------

Added
~~~~~~
- ``envelope`` function in standard module
- ``latency`` can now also compute subsample latency and handle multiband
  signals
- ``window_centered_ir``, ``spectrum_with_cycles`` and
  ``combine_ir_with_dirac`` in `transfer_functions`
- continuous wavelet transform with complex morlet wavelet and synchrosqueezing
  ``cwt``, ``MorletWavelet`` in `transforms`
- ``chroma_stft``, ``vqt``, ``hilbert`` and ``stereo_mid_side`` transforms in
  `transforms` module

Bugfix
~~~~~~~
- general bugfixes
- only local paths within package
- solved a bug where lfilter was not working properly for filtering IIR filters
  in ba mode
- biquads now only use ba and not sos
- ``reverb_time`` now can handle different options for the start of the IR
- now linkwitz-riley crossovers can also be done for odd orders since
  zero-phase filtering still gives perfect magnitude reconstruction. A warning
  is shown

Misc
~~~~~
- ``fractional_octave_smoothing`` is now done more efficiently and uses a
  hann window instead of hamming
- ``min_phase_ir``` uses now a real cepstrum method for obtaining the minimum
  phase. API has been modified
- ``window_ir`` now returns the start sample of the IR as well
- renamed `special` module into `transforms`
- ``chirp`` function now accepts a phase offset
- from now on, python 3.10 is no longer actively supported
- corrected and updated documentation
- dependencies have been updated

`0.2.6 <https://pypi.org/project/dsptoolbox/0.2.6>`_ - 
---------------------

Added
~~~~~~
- effects module with basic implementations for standard audio effects
- extra functionalities in the audio io module

Bugfix
~~~~~~~
- general bug fixes

Misc
~~~~~
- made seaborn optional

`0.2.5 <https://pypi.org/project/dsptoolbox/0.2.5>`_ - 
---------------------

Added
~~~~~~
- mel-frequency cepstral coefficients ``mfcc`` in ``special`` module
- spectrogram of a signal can now be plotted with a selected dynamic range
- ``audio_io`` has now more port functionalities to ``sounddevice``

Bugfix
~~~~~~~
- plotting for the ``qmf`` Crossover is now possible without downsampling
- Linkwitz-Riley crossovers plotting functions have been updated and corrected
- corrected some tests

Misc
~~~~~
- docstrings corrected and extended
- computation of steering vectors in ``beamforming`` has been optimized

`0.2.4 <https://pypi.org/project/dsptoolbox/0.2.4>`_ - 
---------------------

Added
~~~~~~
- ``rms`` function
- ``constrain_amplitude`` property to signal class is now used to enable
  or disable normalizing audio data that has higher amplitudes than 1. Also
  the factor by which the data is multiplied is now saved as the attribute
  ``amplitude_scale_factor``
- ``get_analytical_transfer_function`` in the ``ShoeboxRoom`` class
- ``ShoeboxRoom`` now can take additional information about absorption through
  the method ``add_detailed_absorption``. This is automatically used by both
  ``get_analytical_transfer_function`` and ``generate_synthetic_rir``
- ``generate_synthetic_rir`` can now limit the order of reflections to take
  into account and make use of the detailed absorption information stored
  in ``ShoeboxRoom``

Bugfix
~~~~~~~
- corrected a bug that caused saving an object to crash if the path contained
  a point that was not the format of the file

Misc
~~~~~
- docstrings corrected and extended

`0.2.3 <https://pypi.org/project/dsptoolbox/0.2.3>`_ - 2023-03-05
---------------------

Added
~~~~~~
- ``detrend`` function
- ``fractional_octave_bands`` filter bank in ``filterbanks`` module
- ``ShoeboxRoom`` class in ``room_acoustics``. Some basic room acoustics
  parameters can be computed. Used also for ``generate_synthetic_rir``

Bugfix
~~~~~~~
- corrected scaling in ``BeamformerFunctional`` so that the source power is
  not underestimated
- corrected ``plot_magnitude`` in ``FilterBank`` class where the second and
  subsequent bands were plotted with an offset

Misc
~~~~~
- docstrings corrected and extended
- renamed ``sinus`` to ``harmonic`` in ``generators`` module

`0.2.2 <https://pypi.org/project/dsptoolbox/0.2.2>`_ - 2023-02-21
---------------------

Added
~~~~~~
- New beamforming formulations added in ``beamforming`` module and renamed
  some formulations for better clarity

Bugfix
~~~~~~~
- minor fixes
- minimum phase IR now done for equiripple filters, linear-phase filters and
  general IR's with different methods

Misc
~~~~~
- docstrings corrected and extended
- refactored beamformer formulations for clearer inheritance structure

`0.2.1 <https://pypi.org/project/dsptoolbox/0.2.1>`_ - 2023-02-08
---------------------

Added
~~~~~~
- ``plot_waterfall`` in special module
- beamforming algorithms added as a module called beamforming
- number of filters property in ``FilterBank``
- vectorized ``generators.noise`` for faster multi channel noise generation
- quadrature mirror filters crossovers

Bugfix
~~~~~~
- now the original signal length is used everywhere as an argument to ``numpy.fft.irfft``
  to avoid reconstruction issues for odd-length signals
- now ``Signal`` and ``Filter`` can not be created without explicitely passing a
  sampling rate
- corrected scaling when using ``_welch`` for spectrum and now clearer scalings
  can be passed
- allowed for 0 percent overlap when computing spectrum, csm or stft
- other minor fixes

Misc
~~~~~
- added automated testing using pytest (and changed requirements)
- added support for python 3.11
- extended and corrected docstrings
- change to warning instead of assertion error after not passing the COLA condition
  for stft, welch or csm
- optimized computation of cross-spectral matrix
- relocated some functions from standard to transfer functions module

`0.1.1 <https://pypi.org/project/dsptoolbox/0.1.1/>`_ - 2023-01-20
---------------------

Added
~~~~~~
- the method for finding room modes now includes the ``prune_antimodes`` 
  parameter which checks for modes that are dips in the room impulse response and leaves these out
- filter class can now plot magnitude directly with zero_phase filtering
- ``activity_detector`` added in standard module
- ``spectral_average`` in transfer_functions module
- ``generate_synthetic_rir`` in room_acoustics module

Bugfix
~~~~~~
- start of impulse responses for multibandsignals is now done for each signal separately
  since filtering could lead to different group delays in each band
- assertion that ``start_stop_hz`` is ``None`` when standard method is selected in ``transfer_functions.spectral_deconvolve()``
- _biquad_coefficients can now take strings as eq_type
- refactored part of filtering function in Linkwitz-Riley filter bank such that
  no unnecessary loops are used

Misc
~~~~~
- turned off warning if time_data_imaginary is called and happens to be None
- corrected or extended docstrings
- moved linear and minimum phase system generation from special to transfer_functions module

`0.1.0 <https://pypi.org/project/dsptoolbox/0.1.0/>`_ - 2023-01-13
---------------------

Added
~~~~~~
- GammaToneFilterBank with reconstruction capabilities
- fractional time delay in standard module
- delay_samples parameter for dirac signal
- polyphase representations in `_general_helpers.py`
- filtering and resampling has been implemented in the ``Filter`` class:
  if filter is iir normal filtering and downsampling (or the other way around
  for upsampling) is done. If filter is fir, an efficient polyphase representation is used
- ``log_mel_spectrogram`` and ``mel_filterbank`` added in special module

Bugfix
~~~~~
- time_data_imaginary gives now a copy of the time data
- energy normalization in distance measures now allows for scale-invariant comparison
- corrected sampling rate in plot generation for FilterBank

Misc
~~~~
- add image in the beginning of repository's readme


`0.0.5 <https://pypi.org/project/dsptoolbox/0.0.5/>`_ - 2023-01-11
---------------------

Added
~~~~~~
- stop_flag for ``stream_samples`` method of ``Signal`` class
- ``get_ir`` method for Linkwitz-Riley Filterbank class
- possibility to define a start for the RIR in the ``reverb_time`` method. Also
  the same start index is now used for all channels and bands
- sleep and output_stream to audio_io (wrappers around sounddevice's functions)
- ``min_phase_from_mag`` and ``lin_phase_from_mag`` in the special module.
- ``auditory_filters_gammatone`` filter bank.
- harmonic tone generator added in ``generators`` module
- grey noise in noise generator function
- ``find_ir_start`` in room_acoustics module
- ``Signal`` class can now handle complex time data by splitting real and imaginary
  parts in different properties (time_data and time_data_imaginary)
- ``swap_bands`` in ``MultiBandSignal`` class that allows reordering the bands
- ``swap_filters`` in ``FilterBank`` class that allows reordering the filters

Bug fixes
~~~~~~~~~~
- bug in _get_normalized_spectrum helper function
- bug in the order of the [filter] order vector in Linkwitz-Riley FliterBank class
- bug in ``Signal`` class where unwrapped phase could not be plotted correctly
- plots.general_plot can now use tight_layout() or not. Activating it could be
  counterproductive in cases where the legend is very large since it squishes the axes
- changed spectrum array dtype to cfloat to ensure that complex spectrum is always created

Misc
~~~~~
- changed function name ``play_stream`` to ``play_through_stream`` in audio_io module and the way it works
- extended and corrected docstrings
- ``Filter`` class can now handle complex output: a warning can be printed or not and the imaginary output is saved in the 
  ``Signal`` class' ``time_data_imaginary``. The warning is defined through ``warning_if_complex`` bool attribute
- newly improved filtering function for FIR filters that uses ``scipy.signal.convolve`` instead of ``numpy.convolve``


`0.0.4 <https://pypi.org/project/dsptoolbox/0.0.4/>`_ - 2023-01-05
---------------------

Added
~~~~~

- added resampling using ``scipy.signal.resample_poly``
- added distance measures: snr, si-sdr
- added ``normalize`` function
- added ``get_ir`` method to ``FilterBank`` class
- added function to load pickle objects
- added changelog
- added support for ``MultiBandSignal`` input in ``reverb_time`` function
- added ``get_channel`` method in ``Signal`` class for retrieving specific channels from signal as signal objects
- introduced support for 1d-arrays in plot functions and raise error if ndim>2
- added property and specialized setter for multiple sampling rates in FilterBank and MultiBandSignal
- ``get_stream_samples`` added in ``Signal`` class for streaming purposes
- added ``fade`` method for signals

Bugfix
~~~~~~

- corrected a bug regarding filter order
- corrected documentation for ``__init__`` Filter biquad, ``find_room_modes``, 
- change assert order in merge signal function
- corrected errors in test file
- corrected copying signals in `_filter.py` functions and ``MultiBandSignal.collapse`` method
- references in pyfar functions corrected
- bug fix in normalize function
- minor bug fixes
- documentation fixed

Misc
~~~~

- dropped multichannel parameter in spectral deconvolve and get transfer function
- changed to dynamic versioning to building package with hatch
- when plotting, general plot can now take flat arrays as arguments
- readme edited
- package structure updated
- general updates to docstrings
- extended merging signals while trimming or padding in the end and in the beginning
- changed module name from `measure` to `audio_io`
- refactored ``time_vector_s`` handling in ``Signal`` class
