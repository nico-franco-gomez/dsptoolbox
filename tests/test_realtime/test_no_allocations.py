"""
The rule for the audio thread (see `dsptoolbox.realtime`): blocks are changed in
place, and nothing is allocated while processing.
"""

import copy
import pathlib
import re
import tracemalloc

import numpy as np
import pytest
import scipy.signal as sig

import dsptoolbox as dsp

pytest.importorskip("dsptoolbox._rust")

FS_HZ = 48000
BLOCK = 4096
WARP = dsp.WarpingFactor.Custom.with_factor(-0.6)


def _iir() -> dsp.Filter:
    return dsp.Filter.iir_filter(4, 1000.0, dsp.FilterPassType.Lowpass, FS_HZ)


def _parallel() -> dsp.realtime.RealtimeFilter:
    poles = 0.9 * np.exp(1j * np.array([0.1, 0.5, 1.0]))
    f = dsp.realtime.ParallelFilter(poles, 3, FS_HZ)
    f.set_parameters(4, 0.0)
    f.set_coefficients(np.full((3, 3), 0.1) * [1, 1, 0], np.array([0.3, 0.2, 0.1]))
    return f


def _kautz() -> dsp.realtime.RealtimeFilter:
    poles = np.array([0.5, 0.8 * np.exp(0.3j)])
    f = dsp.realtime.KautzFilter(poles, FS_HZ)
    f.fit_coefficients_to_ir(
        dsp.ImpulseResponse.from_time_data(0.9 ** np.arange(64.0), FS_HZ)
    )
    return f


def _prepared(kind) -> dsp.realtime.RealtimeFilter:
    f = kind(np.random.default_rng(0).normal(0, 0.1, 10000))
    f.prepare(BLOCK, 2)
    return f


REALTIME = dsp.realtime
STRUCTURES = {
    "fir": lambda: REALTIME.FIRFilter(sig.firwin(31, 0.3)),
    "fir order 0": lambda: REALTIME.FIRFilter(np.array([0.5])),
    "iir": lambda: REALTIME.IIRFilter(*sig.butter(4, 0.3)),
    "averager": lambda: REALTIME.ExponentialAverageFilter(0.01, 0.1, FS_HZ),
    "warped fir": lambda: REALTIME.WarpedFIR(np.hanning(15), WARP, FS_HZ),
    "warped iir": lambda: REALTIME.WarpedIIR(
        np.hanning(9), np.array([1.0, -0.4, 0.15]), WARP, FS_HZ
    ),
    "state space": lambda: REALTIME.StateSpaceFilter.from_filter(_iir()),
    "lattice sos": lambda: REALTIME.LatticeLadderFilter.from_filter(_iir()),
    "lattice iir": lambda: REALTIME.LatticeLadderFilter(
        np.array([0.3, -0.2]), np.array([1.0, 0.5, 0.2]), FS_HZ
    ),
    "lattice fir": lambda: REALTIME.LatticeLadderFilter(
        np.array([0.3, -0.2]), None, FS_HZ
    ),
    "parallel": _parallel,
    "kautz": _kautz,
    "chain": lambda: REALTIME.FilterChain(
        [REALTIME.IIRFilter(*sig.butter(2, 0.3)), REALTIME.FIRFilter(np.ones(5))]
    ),
    "overlap-save": lambda: _prepared(REALTIME.FIRFilterOverlapSave),
    "partitioned": lambda: _prepared(REALTIME.FIRUniformPartitioned),
}
ONLY_BLOCKS = ("overlap-save", "partitioned")


def _peak_bytes(process) -> int:
    process()  # caches and the like
    tracemalloc.start()
    try:
        before = tracemalloc.get_traced_memory()[0]
        tracemalloc.reset_peak()
        process()
        return tracemalloc.get_traced_memory()[1] - before
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("name", STRUCTURES)
def test_blocks_are_changed_in_place_without_allocations(name):
    f = STRUCTURES[name]()
    if name not in ONLY_BLOCKS:
        f.set_n_channels(2)
    x = np.random.default_rng(1).normal(0, 0.1, BLOCK)
    block = x.copy()
    assert f.process_block(block, 1) is None
    assert not np.array_equal(block, x)
    # objects of the interpreter, but no arrays (a block has 32 kB)
    assert _peak_bytes(lambda: f.process_block(block, 1)) < 1500


@pytest.mark.parametrize("name", [n for n in STRUCTURES if n not in ONLY_BLOCKS])
def test_blocks_equal_samples(name):
    """Also for a channel that is not contiguous in memory."""
    f, g = STRUCTURES[name](), STRUCTURES[name]()
    f.set_n_channels(2)
    g.set_n_channels(2)
    x = np.random.default_rng(2).normal(0, 0.1, (300, 2))
    y = x.copy()
    for part in np.split(y, [7, 8, 150]):
        f.process_block(part[:, 1], 1)
    expected = [g.process_sample(v, 1) for v in x[:, 1]]
    np.testing.assert_allclose(y[:, 1], expected, atol=1e-13)
    np.testing.assert_array_equal(y[:, 0], x[:, 0])


def test_multimode_and_multichannel_blocks_without_allocations():
    f = dsp.realtime.StateVariableFilter(1000.0, 1.0, FS_HZ)
    block = np.ones((BLOCK, 4))
    assert _peak_bytes(lambda: f.process_block(block, 0)) < 1500
    g = dsp.realtime.FIRUniformPartitionedMultichannel(np.ones((9000, 2)))
    g.prepare(BLOCK)
    block = np.ones((BLOCK, 2))
    assert _peak_bytes(lambda: g.process_block(block)) < 1500


@pytest.mark.parametrize("name", ONLY_BLOCKS)
@pytest.mark.parametrize("compiled", [True, False])
def test_block_convolutions(name, compiled):
    b = np.random.default_rng(0).normal(0, 0.1, 777)
    x = np.random.default_rng(1).normal(0, 0.1, (1500, 2))
    kind = getattr(
        REALTIME,
        {"overlap-save": "FIRFilterOverlapSave"}.get(name, "FIRUniformPartitioned"),
    )
    f = kind(b)
    f.prepare(125, 2)
    if not compiled:
        f._convolver = None
    f = copy.deepcopy(f)
    y = x.copy()
    for start in range(0, len(x), 125):
        for channel in (1, 0):
            f.process_block(y[start : start + 125, channel], channel)
    np.testing.assert_allclose(y, sig.lfilter(b, [1.0], x, axis=0), atol=1e-13)


def test_multichannel_convolution_has_a_filter_for_each_channel():
    b = np.random.default_rng(0).normal(0, 0.1, (400, 2))
    x = np.random.default_rng(1).normal(0, 0.1, (1280, 2))
    expected = [sig.lfilter(b[:, n], [1.0], x[:, n]) for n in range(2)]
    for compiled in (True, False):
        f = REALTIME.FIRUniformPartitionedMultichannel(b)
        f.prepare(128)
        if not compiled:
            f._convolver = None
        y = x.copy()
        for block in np.split(y, 10):
            f.process_block(block)
        np.testing.assert_allclose(y.T, expected, atol=1e-13)


def test_no_allocations_in_the_rust_filters():
    """`tracemalloc` does not see those of Rust."""
    source = pathlib.Path(__file__).parents[2] / "src"
    if not source.exists():
        pytest.skip("only with the sources")
    pattern = r"\bvec!|\bVec::|\.collect|\.to_vec\(|\.to_owned\(|\bBox::|zeros\("
    assert not re.findall(pattern, (source / "realtime.rs").read_text())
    convolution = (source / "fft_convolution.rs").read_text()
    after_constructor = convolution[convolution.index("fn __reduce__") :]
    assert not re.findall(pattern, after_constructor)
