use pyo3::prelude::*;

mod arrays;
mod fft_convolution;
mod realtime;
mod room_acoustics;
mod transforms;

#[pymodule]
fn _rust(module: &Bound<'_, PyModule>) -> PyResult<()> {
    fft_convolution::add_functions(module)?;
    realtime::add_functions(module)?;
    room_acoustics::add_functions(module)?;
    transforms::add_functions(module)?;
    Ok(())
}
