//! NumPy arrays as arguments of functions for the audio thread.
//!
//! `PyReadonlyArray` and `PyReadwriteArray` keep a list of all borrowed arrays,
//! which allocates for each argument of each call. These types do not. In return,
//! the callers have to make sure that an array that is written does not share
//! memory with another argument; blocks and filter states never do.

use ndarray::{ArrayView, ArrayViewMut, Dimension, Ix1, Ix2, Ix3, Ix4};
use numpy::npyffi::flags::NPY_ARRAY_WRITEABLE;
use numpy::{Element, PyArray, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::Borrowed;

/// An array that is only read.
pub struct Input<'py, T, D>(Bound<'py, PyArray<T, D>>);

/// An array that is changed in place.
pub struct InOut<'py, T, D>(Bound<'py, PyArray<T, D>>);

pub type Input1<'py, T> = Input<'py, T, Ix1>;
pub type Input2<'py, T> = Input<'py, T, Ix2>;
pub type Input3<'py, T> = Input<'py, T, Ix3>;
pub type InOut1<'py, T> = InOut<'py, T, Ix1>;
pub type InOut2<'py, T> = InOut<'py, T, Ix2>;
pub type InOut3<'py, T> = InOut<'py, T, Ix3>;
pub type InOut4<'py, T> = InOut<'py, T, Ix4>;

impl<'py, T: Element, D: Dimension> FromPyObject<'_, 'py> for Input<'py, T, D> {
    type Error = PyErr;

    fn extract(object: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        Ok(Self(object.cast::<PyArray<T, D>>()?.to_owned()))
    }
}

impl<'py, T: Element, D: Dimension> FromPyObject<'_, 'py> for InOut<'py, T, D> {
    type Error = PyErr;

    fn extract(object: Borrowed<'_, 'py, PyAny>) -> PyResult<Self> {
        let array = object.cast::<PyArray<T, D>>()?.to_owned();
        // SAFETY: the pointer belongs to the array, which is alive
        if unsafe { (*array.as_array_ptr()).flags } & NPY_ARRAY_WRITEABLE == 0 {
            return Err(PyValueError::new_err("the array is read-only"));
        }
        Ok(Self(array))
    }
}

impl<T: Element, D: Dimension> Input<'_, T, D> {
    pub fn as_array(&self) -> ArrayView<'_, T, D> {
        // SAFETY: nothing else writes to it during the call, see above
        unsafe { self.0.as_array() }
    }
}

impl<T: Element, D: Dimension> InOut<'_, T, D> {
    pub fn as_array_mut(&mut self) -> ArrayViewMut<'_, T, D> {
        // SAFETY: it is writeable and shares no memory with others, see above
        unsafe { self.0.as_array_mut() }
    }
}
