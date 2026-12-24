use std::array::from_fn;
use std::f64::consts::PI;

use ndarray::{Array2, ArrayView2, ArrayView3};
use numpy::{PyArray2, PyReadonlyArray1, PyReadonlyArray2, PyReadonlyArray3};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;

/// Octave bands that are computed together.
const MAX_BANDS: usize = 8;
/// Fixed, so that the rounding does not depend on the computer.
const THREADS: usize = 4;
/// With fewer combinations of the three axes, threads are not worth it.
const COMBINATIONS_FOR_THREADS: usize = 200_000;

pub fn add_functions(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(sum_image_sources, module)?)?;
    Ok(())
}

/// Images along one axis, for B bands and D directivities.
struct Axis<const B: usize, const D: usize> {
    coordinates: Vec<f64>,
    gains: Vec<[f64; B]>,
    projections: Vec<[[f64; B]; D]>,
}

/// Gains of a directivity over the cosine of the angle, from -1 to 1.
struct Table<const B: usize> {
    gains: Vec<[f64; B]>,
    /// The orientation is the same for all bands.
    one_orientation: bool,
}

impl<const B: usize> Table<B> {
    /// Linear interpolation: index and weight of the next value.
    #[inline(always)]
    fn position(&self, cosine: f64) -> (usize, f64) {
        let last = self.gains.len() - 1;
        let position = ((cosine + 1.0) * 0.5 * last as f64).clamp(0.0, last as f64);
        let index = (position as usize).min(last - 1);
        (index, position - index as f64)
    }

    #[inline(always)]
    fn apply(&self, cosines: &[f64; B], gain: &mut [f64; B]) {
        if self.one_orientation {
            let (index, weight) = self.position(cosines[0]);
            let (low, high) = (&self.gains[index], &self.gains[index + 1]);
            for b in 0..B {
                gain[b] *= low[b] + weight * (high[b] - low[b]);
            }
            return;
        }
        for b in 0..B {
            let (index, weight) = self.position(cosines[b]);
            let low = self.gains[index][b];
            gain[b] *= low + weight * (self.gains[index + 1][b] - low);
        }
    }
}

struct Images<const B: usize, const D: usize> {
    axes: [Axis<B, D>; 3],
    coefficients: [[f64; B]; D],
    tables: Option<[Table<B>; D]>,
    radius: f64,
    samples_per_meter: f64,
    length_samples: usize,
}

fn row<const B: usize>(values: &ArrayView2<f64>, index: usize) -> [f64; B] {
    from_fn(|band| values.get((index, band)).copied().unwrap_or(0.0))
}

// Loops over a fixed number of bands, which the compiler can vectorize
#[allow(clippy::needless_range_loop)]
impl<const B: usize, const D: usize> Images<B, D> {
    /// Sum over every `step`-th image of the first axis.
    fn sum(&self, start: usize, step: usize) -> Vec<[f64; B]> {
        let mut output = vec![[0.0; B]; self.length_samples];
        let [first, second, third] = &self.axes;
        let radius_2 = self.radius * self.radius;
        for i in (start..first.coordinates.len()).step_by(step) {
            let x_2 = first.coordinates[i].powi(2);
            for (j, y) in second.coordinates.iter().enumerate() {
                let xy_2 = x_2 + y * y;
                if xy_2 >= radius_2 {
                    continue;
                }
                let gain_xy: [f64; B] =
                    from_fn(|b| first.gains[i][b] * second.gains[j][b] / (4.0 * PI));
                let projection_xy: [[f64; B]; D] = from_fn(|d| {
                    from_fn(|b| first.projections[i][d][b] + second.projections[j][d][b])
                });
                for (k, z) in third.coordinates.iter().enumerate() {
                    let distance_2 = xy_2 + z * z;
                    if distance_2 >= radius_2 {
                        continue;
                    }
                    let distance = distance_2.sqrt();
                    let inverse = 1.0 / distance;
                    let sample = (distance * self.samples_per_meter + 0.5) as usize;
                    let Some(target) = output.get_mut(sample) else {
                        continue;
                    };
                    let mut gain: [f64; B] = from_fn(|b| gain_xy[b] * third.gains[k][b] * inverse);
                    if let Some(tables) = &self.tables {
                        for d in 0..D {
                            let cosines: [f64; B] = from_fn(|b| {
                                (projection_xy[d][b] + third.projections[k][d][b]) * inverse
                            });
                            tables[d].apply(&cosines, &mut gain);
                        }
                    } else {
                        for d in 0..D {
                            for b in 0..B {
                                gain[b] *= self.coefficients[d][b]
                                    + (projection_xy[d][b] + third.projections[k][d][b]) * inverse;
                            }
                        }
                    }
                    for b in 0..B {
                        target[b] += gain[b];
                    }
                }
            }
        }
        output
    }

    fn sum_all(&self) -> Vec<[f64; B]> {
        let combinations: usize = self.axes.iter().map(|a| a.coordinates.len()).product();
        if combinations < COMBINATIONS_FOR_THREADS {
            return self.sum(0, 1);
        }
        std::thread::scope(|scope| {
            let others: Vec<_> = (1..THREADS)
                .map(|start| scope.spawn(move || self.sum(start, THREADS)))
                .collect();
            let mut output = self.sum(0, THREADS);
            for other in others {
                let part = other.join().expect("image source thread panicked");
                for (total, values) in output.iter_mut().zip(part) {
                    for b in 0..B {
                        total[b] += values[b];
                    }
                }
            }
            output
        })
    }
}

/// Inputs of `sum_image_sources`
struct Inputs<'a> {
    coordinates: [Vec<f64>; 3],
    gains: [ArrayView2<'a, f64>; 3],
    projections: Vec<[ArrayView2<'a, f64>; 3]>,
    coefficients: ArrayView2<'a, f64>,
    tables: Option<ArrayView3<'a, f64>>,
    radius: f64,
    samples_per_meter: f64,
    length_samples: usize,
}

fn run<const B: usize, const D: usize>(py: Python<'_>, inputs: Inputs<'_>) -> Array2<f64> {
    let bands = inputs.gains[0].ncols();
    let images = Images::<B, D> {
        axes: from_fn(|axis| {
            let coordinates = inputs.coordinates[axis].clone();
            let count = coordinates.len();
            Axis {
                coordinates,
                gains: (0..count).map(|i| row(&inputs.gains[axis], i)).collect(),
                projections: (0..count)
                    .map(|i| from_fn(|d| row(&inputs.projections[d][axis], i)))
                    .collect(),
            }
        }),
        coefficients: from_fn(|d| row(&inputs.coefficients, d)),
        tables: inputs.tables.map(|tables| {
            from_fn(|d| {
                let table = tables.index_axis(ndarray::Axis(0), d);
                Table {
                    gains: (0..table.nrows()).map(|i| row(&table, i)).collect(),
                    one_orientation: inputs.projections[d].iter().all(|projection| {
                        projection
                            .rows()
                            .into_iter()
                            .all(|p| p.iter().all(|value| *value == p[0]))
                    }),
                }
            })
        }),
        radius: inputs.radius,
        samples_per_meter: inputs.samples_per_meter,
        length_samples: inputs.length_samples,
    };
    let output = py.detach(|| images.sum_all());
    Array2::from_shape_fn((output.len(), bands), |(sample, band)| output[sample][band])
}

fn three<T>(values: Vec<T>) -> PyResult<[T; 3]> {
    values
        .try_into()
        .map_err(|_| PyValueError::new_err("one array is needed for each of the three axes"))
}

/// Sum of all image sources within a radius, see `_sum_images_python`.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
fn sum_image_sources<'py>(
    py: Python<'py>,
    coordinates: Vec<PyReadonlyArray1<'py, f64>>,
    gains: Vec<PyReadonlyArray2<'py, f64>>,
    projections: Vec<Vec<PyReadonlyArray2<'py, f64>>>,
    coefficients: PyReadonlyArray2<'py, f64>,
    tables: Option<PyReadonlyArray3<'py, f64>>,
    radius: f64,
    samples_per_meter: f64,
    length_samples: usize,
) -> PyResult<Bound<'py, PyArray2<f64>>> {
    let coordinates = three(
        coordinates
            .iter()
            .map(|c| c.as_array().to_vec())
            .collect::<Vec<_>>(),
    )?;
    let gains = three(gains.iter().map(|g| g.as_array()).collect())?;
    let projections = projections
        .iter()
        .map(|p| three(p.iter().map(|axis| axis.as_array()).collect()))
        .collect::<PyResult<Vec<_>>>()?;
    let coefficients = coefficients.as_array();
    let tables = tables.as_ref().map(|t| t.as_array());

    let bands = gains[0].ncols();
    if bands == 0 || bands > MAX_BANDS {
        return Err(PyValueError::new_err(format!(
            "the number of bands must be between 1 and {MAX_BANDS}"
        )));
    }
    let directivities = projections.len();
    let consistent = (0..3).all(|axis| {
        let shape = (coordinates[axis].len(), bands);
        gains[axis].dim() == shape && projections.iter().all(|p| p[axis].dim() == shape)
    }) && coefficients.dim() == (directivities, bands)
        && tables.is_none_or(|t| {
            let (first, cosines, last) = t.dim();
            (first, last) == (directivities, bands) && cosines > 1
        });
    if !consistent {
        return Err(PyValueError::new_err("shapes of the arrays do not match"));
    }

    let inputs = Inputs {
        coordinates,
        gains,
        projections,
        coefficients,
        tables,
        radius,
        samples_per_meter,
        length_samples,
    };
    let output = match (bands, directivities) {
        (1, 0) => run::<1, 0>(py, inputs),
        (1, 1) => run::<1, 1>(py, inputs),
        (1, 2) => run::<1, 2>(py, inputs),
        (_, 0) => run::<MAX_BANDS, 0>(py, inputs),
        (_, 1) => run::<MAX_BANDS, 1>(py, inputs),
        (_, 2) => run::<MAX_BANDS, 2>(py, inputs),
        _ => {
            return Err(PyValueError::new_err(
                "there can be at most two directivities",
            ))
        }
    };
    Ok(PyArray2::from_owned_array(py, output))
}
