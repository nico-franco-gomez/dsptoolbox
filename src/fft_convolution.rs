//! FFT convolution for realtime processing (overlap-save).
//!
//! The rule of `realtime.rs` applies: plans and buffers are created with a
//! `BlockConvolver`; convolving a block allocates nothing.

use std::sync::Arc;

use ndarray::{ArrayView1, ArrayView2, ArrayViewMut1, ArrayViewMut2};
use num_complex::Complex64;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use realfft::{ComplexToReal, RealFftPlanner, RealToComplex};

use crate::arrays::{InOut1, InOut2, InOut3, Input1, Input2, Input3};

pub fn add_functions(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<BlockConvolver>()
}

/// Plans and working memory for convolutions of blocks of one size.
#[pyclass]
struct BlockConvolver {
    fft_size: usize,
    blocksize: usize,
    forward: Arc<dyn RealToComplex<f64>>,
    inverse: Arc<dyn ComplexToReal<f64>>,
    time: Vec<f64>,
    spectrum: Vec<Complex64>,
    sum: Vec<Complex64>,
    scratch: Vec<Complex64>,
}

#[pymethods]
impl BlockConvolver {
    #[new]
    fn new(fft_size: usize, blocksize: usize) -> PyResult<Self> {
        if blocksize == 0 || fft_size < blocksize {
            return Err(PyValueError::new_err(
                "the FFT must be at least as long as a block",
            ));
        }
        let mut planner = RealFftPlanner::<f64>::new();
        let forward = planner.plan_fft_forward(fft_size);
        let inverse = planner.plan_fft_inverse(fft_size);
        let scratch = forward.get_scratch_len().max(inverse.get_scratch_len());
        let zero = Complex64::new(0.0, 0.0);
        Ok(Self {
            fft_size,
            blocksize,
            forward,
            inverse,
            time: vec![0.0; fft_size],
            spectrum: vec![zero; fft_size / 2 + 1],
            sum: vec![zero; fft_size / 2 + 1],
            scratch: vec![zero; scratch],
        })
    }

    /// Copies and pickles are made anew: there is no state between blocks.
    fn __reduce__(slf: &Bound<'_, Self>) -> (Py<PyAny>, (usize, usize)) {
        let this = slf.borrow();
        (
            slf.get_type().into_any().unbind(),
            (this.fft_size, this.blocksize),
        )
    }

    /// Convolve a block with a filter of the spectrum `filter`. `history` has
    /// the last `fft_size` input samples (oldest first) of each channel.
    fn overlap_save(
        &mut self,
        mut block: InOut1<'_, f64>,
        mut history: InOut2<'_, f64>,
        filter: Input1<'_, Complex64>,
        channel: usize,
    ) -> PyResult<()> {
        let mut block = block.as_array_mut();
        let mut history = history.as_array_mut();
        let filter = filter.as_array();
        if block.len() != self.blocksize
            || history.shape()[0] != self.fft_size
            || history.shape()[1] <= channel
            || filter.len() != self.sum.len()
        {
            return Err(invalid());
        }
        self.transform_input(&block, &mut history.column_mut(channel))?;
        for ((sum, x), h) in self.sum.iter_mut().zip(&self.spectrum).zip(filter) {
            *sum = x * h;
        }
        self.transform_output(&mut block)
    }

    /// Convolve a block with a filter in partitions of the block size.
    /// `filter` has the shape (bins, partitions), `spectra` (bins, partitions,
    /// channels) has the spectra of the last inputs, and the one of this block is
    /// written to `position`.
    #[allow(clippy::too_many_arguments)]
    fn partitioned(
        &mut self,
        mut block: InOut1<'_, f64>,
        mut history: InOut2<'_, f64>,
        mut spectra: InOut3<'_, Complex64>,
        filter: Input2<'_, Complex64>,
        position: usize,
        channel: usize,
    ) -> PyResult<()> {
        let mut block = block.as_array_mut();
        let mut history = history.as_array_mut();
        let mut spectra = spectra.as_array_mut();
        if history.shape()[1] <= channel || spectra.shape()[2] <= channel {
            return Err(invalid());
        }
        self.convolve_partitions(
            &mut block,
            &mut history.column_mut(channel),
            &mut spectra.index_axis_mut(ndarray::Axis(2), channel),
            &filter.as_array(),
            position,
        )
    }

    /// As `partitioned`, but each channel of the block (samples, channels) has a
    /// filter of its own: `filter` has the shape (bins, partitions, channels).
    fn partitioned_multichannel(
        &mut self,
        mut block: InOut2<'_, f64>,
        mut history: InOut2<'_, f64>,
        mut spectra: InOut3<'_, Complex64>,
        filter: Input3<'_, Complex64>,
        position: usize,
    ) -> PyResult<()> {
        let mut block = block.as_array_mut();
        let mut history = history.as_array_mut();
        let mut spectra = spectra.as_array_mut();
        let filter = filter.as_array();
        let n_channels = block.shape()[1];
        if history.shape()[1] != n_channels
            || spectra.shape()[2] != n_channels
            || filter.shape()[2] != n_channels
        {
            return Err(invalid());
        }
        for channel in 0..n_channels {
            self.convolve_partitions(
                &mut block.column_mut(channel),
                &mut history.column_mut(channel),
                &mut spectra.index_axis_mut(ndarray::Axis(2), channel),
                &filter.index_axis(ndarray::Axis(2), channel),
                position,
            )?;
        }
        Ok(())
    }
}

impl BlockConvolver {
    fn convolve_partitions(
        &mut self,
        block: &mut ArrayViewMut1<'_, f64>,
        history: &mut ArrayViewMut1<'_, f64>,
        spectra: &mut ArrayViewMut2<'_, Complex64>,
        filter: &ArrayView2<'_, Complex64>,
        position: usize,
    ) -> PyResult<()> {
        let partitions = filter.shape()[1];
        if block.len() != self.blocksize
            || history.len() != self.fft_size
            || filter.shape()[0] != self.sum.len()
            || spectra.shape() != filter.shape()
            || position >= partitions
        {
            return Err(invalid());
        }
        self.transform_input(block, history)?;
        for (bin, sum) in self.sum.iter_mut().enumerate() {
            let mut inputs = spectra.row_mut(bin);
            inputs[position] = self.spectrum[bin];
            let filter = filter.row(bin);
            // from this block back to the start of the buffer, then from its end
            let recent = inputs.slice(ndarray::s![..=position]);
            let older = inputs.slice(ndarray::s![position + 1..]);
            *sum = recent
                .iter()
                .rev()
                .chain(older.iter().rev())
                .zip(filter)
                .map(|(x, h)| x * h)
                .sum();
        }
        self.transform_output(block)
    }

    /// Spectrum of the history after the block was added to it.
    fn transform_input(
        &mut self,
        block: &ArrayViewMut1<'_, f64>,
        history: &mut ArrayViewMut1<'_, f64>,
    ) -> PyResult<()> {
        let kept = self.fft_size - self.blocksize;
        for index in 0..kept {
            history[index] = history[index + self.blocksize];
        }
        for (index, x) in block.iter().enumerate() {
            history[kept + index] = *x;
        }
        for (time, x) in self.time.iter_mut().zip(history.iter()) {
            *time = *x;
        }
        self.forward
            .process_with_scratch(&mut self.time, &mut self.spectrum, &mut self.scratch)
            .map_err(|_| invalid())
    }

    /// The last block of the inverse transform of `sum`.
    fn transform_output(&mut self, block: &mut ArrayViewMut1<'_, f64>) -> PyResult<()> {
        // these bins of a real signal are real
        self.sum[0].im = 0.0;
        if self.fft_size.is_multiple_of(2) {
            self.sum[self.fft_size / 2].im = 0.0;
        }
        self.inverse
            .process_with_scratch(&mut self.sum, &mut self.time, &mut self.scratch)
            .map_err(|_| invalid())?;
        let scale = 1.0 / self.fft_size as f64;
        let output = ArrayView1::from(&self.time[self.fft_size - self.blocksize..]);
        for (value, y) in block.iter_mut().zip(output) {
            *value = y * scale;
        }
        Ok(())
    }
}

fn invalid() -> PyErr {
    PyValueError::new_err("block, filter or state dimensions are invalid")
}
