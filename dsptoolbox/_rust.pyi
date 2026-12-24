import numpy as np
from numpy.typing import NDArray

# Realtime filter structures
def kautz_filtering_sample(
    real_poles: NDArray[np.float64],
    real_coefficients: NDArray[np.float64],
    complex_q: NDArray[np.float64],
    complex_r: NDArray[np.float64],
    complex_coefficients: NDArray[np.float64],
    input: float,
    real_state: NDArray[np.float64],
    real_advance_state: NDArray[np.float64],
    complex_state: NDArray[np.float64],
    complex_advance_state: NDArray[np.float64],
    channel: int,
) -> float: ...
def kautz_filtering_block(
    real_poles: NDArray[np.float64],
    real_coefficients: NDArray[np.float64],
    complex_q: NDArray[np.float64],
    complex_r: NDArray[np.float64],
    complex_coefficients: NDArray[np.float64],
    block: NDArray[np.float64],
    real_state: NDArray[np.float64],
    real_advance_state: NDArray[np.float64],
    complex_state: NDArray[np.float64],
    complex_advance_state: NDArray[np.float64],
    channel: int,
) -> None: ...
def parallel_filtering_sample(
    iir_b: NDArray[np.float64],
    iir_a: NDArray[np.float64],
    fir_b: NDArray[np.float64],
    delay_b: NDArray[np.float64],
    input: float,
    iir_state: NDArray[np.float64],
    fir_state: NDArray[np.float64],
    fir_index: NDArray[np.int64],
    delay_state: NDArray[np.float64],
    delay_index: NDArray[np.int64],
    channel: int,
) -> float: ...
def parallel_filtering_block(
    iir_b: NDArray[np.float64],
    iir_a: NDArray[np.float64],
    fir_b: NDArray[np.float64],
    delay_b: NDArray[np.float64],
    block: NDArray[np.float64],
    iir_state: NDArray[np.float64],
    fir_state: NDArray[np.float64],
    fir_index: NDArray[np.int64],
    delay_state: NDArray[np.float64],
    delay_index: NDArray[np.int64],
    channel: int,
) -> None: ...
def fir_filtering_sample(
    b: NDArray[np.float64],
    input: float,
    state: NDArray[np.float64],
    current_state_ind: NDArray[np.int64],
    channel: int,
) -> float: ...
def fir_filtering_block(
    b: NDArray[np.float64],
    block: NDArray[np.float64],
    state: NDArray[np.float64],
    current_state_ind: NDArray[np.int64],
    channel: int,
) -> None: ...
def iir_filtering_sample(
    b: NDArray[np.float64],
    a: NDArray[np.float64],
    input: float,
    state: NDArray[np.float64],
    channel: int,
) -> float: ...
def iir_filtering_block(
    b: NDArray[np.float64],
    a: NDArray[np.float64],
    block: NDArray[np.float64],
    state: NDArray[np.float64],
    channel: int,
) -> None: ...
def state_space_filtering_sample(
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    c: NDArray[np.float64],
    d: float,
    input: float,
    state: NDArray[np.float64],
    next_state: NDArray[np.float64],
    channel: int,
) -> float: ...
def state_space_filtering_block(
    a: NDArray[np.float64],
    b: NDArray[np.float64],
    c: NDArray[np.float64],
    d: float,
    block: NDArray[np.float64],
    state: NDArray[np.float64],
    next_state: NDArray[np.float64],
    channel: int,
) -> None: ...
def lattice_filtering_fir(
    k: NDArray[np.float64],
    time_data: NDArray[np.float64],
    state: NDArray[np.float64],
) -> None: ...
def lattice_filtering_fir_sample(
    k: NDArray[np.float64],
    input: float,
    state: NDArray[np.float64],
    channel: int,
) -> float: ...
def lattice_filtering_fir_block(
    k: NDArray[np.float64],
    block: NDArray[np.float64],
    state: NDArray[np.float64],
    channel: int,
) -> None: ...
def lattice_filtering_iir(
    k: NDArray[np.float64],
    c: NDArray[np.float64],
    time_data: NDArray[np.float64],
    state: NDArray[np.float64],
) -> None: ...
def lattice_filtering_iir_sample(
    k: NDArray[np.float64],
    c: NDArray[np.float64],
    input: float,
    state: NDArray[np.float64],
    channel: int,
) -> float: ...
def lattice_filtering_iir_block(
    k: NDArray[np.float64],
    c: NDArray[np.float64],
    block: NDArray[np.float64],
    state: NDArray[np.float64],
    channel: int,
) -> None: ...
def lattice_filtering_sos(
    k: NDArray[np.float64],
    c: NDArray[np.float64],
    time_data: NDArray[np.float64],
    state: NDArray[np.float64],
) -> None: ...
def lattice_filtering_sos_sample(
    k: NDArray[np.float64],
    c: NDArray[np.float64],
    input: float,
    state: NDArray[np.float64],
    channel: int,
) -> float: ...
def lattice_filtering_sos_block(
    k: NDArray[np.float64],
    c: NDArray[np.float64],
    block: NDArray[np.float64],
    state: NDArray[np.float64],
    channel: int,
) -> None: ...
def warped_fir_filtering(
    b: NDArray[np.float64],
    warp: float,
    time_data: NDArray[np.float64],
    state: NDArray[np.float64],
) -> None: ...
def warped_fir_filtering_sample(
    b: NDArray[np.float64],
    warp: float,
    input: float,
    state: NDArray[np.float64],
    channel: int,
) -> float: ...
def warped_fir_filtering_block(
    b: NDArray[np.float64],
    warp: float,
    block: NDArray[np.float64],
    state: NDArray[np.float64],
    channel: int,
) -> None: ...
def warped_iir_filtering(
    b: NDArray[np.float64],
    sigmas: NDArray[np.float64],
    warp: float,
    time_data: NDArray[np.float64],
    state: NDArray[np.float64],
) -> None: ...
def warped_iir_filtering_sample(
    b: NDArray[np.float64],
    sigmas: NDArray[np.float64],
    warp: float,
    input: float,
    state: NDArray[np.float64],
    channel: int,
) -> float: ...
def warped_iir_filtering_block(
    b: NDArray[np.float64],
    sigmas: NDArray[np.float64],
    warp: float,
    block: NDArray[np.float64],
    state: NDArray[np.float64],
    channel: int,
) -> None: ...
def exponential_average_block(
    increase_coefficient: float,
    decrease_coefficient: float,
    block: NDArray[np.float64],
    state: NDArray[np.float64],
    channel: int,
) -> None: ...
def state_variable_filtering_block(
    g: float,
    resonance: float,
    scale: float,
    block: NDArray[np.float64],
    state: NDArray[np.float64],
    channel: int,
) -> None: ...

class BlockConvolver:
    def __init__(self, fft_size: int, blocksize: int) -> None: ...
    def overlap_save(
        self,
        block: NDArray[np.float64],
        history: NDArray[np.float64],
        filter: NDArray[np.complex128],
        channel: int,
    ) -> None: ...
    def partitioned(
        self,
        block: NDArray[np.float64],
        history: NDArray[np.float64],
        spectra: NDArray[np.complex128],
        filter: NDArray[np.complex128],
        position: int,
        channel: int,
    ) -> None: ...
    def partitioned_multichannel(
        self,
        block: NDArray[np.float64],
        history: NDArray[np.float64],
        spectra: NDArray[np.complex128],
        filter: NDArray[np.complex128],
        position: int,
    ) -> None: ...

# Transforms
def morlet_wavelet(
    base: NDArray[np.complex128], inds: NDArray[np.float64]
) -> NDArray[np.complex128]: ...
def laguerre(
    time_data: NDArray[np.float64], warping_factor: float
) -> NDArray[np.float64]: ...
def warp_time_series(
    time_data: NDArray[np.float64], warping_factor: float
) -> NDArray[np.float64]: ...
def squeeze_scale(
    sync: NDArray[np.complex128],
    scale: NDArray[np.complex128],
    edges: NDArray[np.float64],
    delay: float,
    weight: float,
) -> None: ...

# Room acoustics
def sum_image_sources(
    coordinates: list[NDArray[np.float64]],
    gains: list[NDArray[np.float64]],
    projections: list[list[NDArray[np.float64]]],
    coefficients: NDArray[np.float64],
    tables: NDArray[np.float64] | None,
    radius: float,
    samples_per_meter: float,
    length_samples: int,
) -> NDArray[np.float64]: ...
