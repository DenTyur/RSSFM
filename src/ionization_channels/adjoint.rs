//! Rows of B are U_ion(T,t)† |n>. Only these 1D states are cached.
//! The kinetic energy has the same periodic Fourier symbol as the SSFM.
use super::{Result, Z};
use ndarray::{s, Array1, Array2};
use ndarray_linalg::{Eigh, UPLO};
use ndrustfft::{ndfft, ndifft, FftHandler};

pub(super) fn kinetic(n: usize, dx: f64, mass: f64) -> Array1<f64> {
    Array1::from_shape_fn(n, |i| {
        let p = std::f64::consts::TAU * i.min(n - i) as f64 / (dx * n as f64);
        p * p / (2. * mass)
    })
}

pub(super) fn bound_basis(v: &[f64], kinetic: &Array1<f64>) -> Result<(Vec<f64>, Array2<Z>)> {
    let n = v.len();
    // Fourier kinetic matrix is circulant. One inverse FFT gives its first column.
    let mut col = Array1::zeros(n);
    ndifft(&kinetic.mapv(Z::from), &mut col, &mut FftHandler::new(n), 0);
    let mut h = Array2::from_shape_fn((n, n), |(i, j)| col[(n + i - j) % n].re);
    for (i, &value) in v.iter().enumerate() {
        h[(i, i)] += value;
    }
    let (e, states) = h.eigh(UPLO::Lower)?;
    let count = e.iter().take_while(|&&en| en < 0.).count();
    if count == 0 || count == n {
        return Err("residual ion needs both bound and continuum grid states".into());
    }
    let basis = Array2::from_shape_fn((count, n), |(k, i)| Z::from(states[(i, k)]));
    Ok((e.slice(s![..count]).to_vec(), basis))
}

/// Save a basis per observation block during the pulse, one static basis afterwards.
/// Reverse the order of the forward factors, conjugate phases, keep CAP damping.
pub(super) fn backwards(
    mut b: Array2<Z>,
    kinetic: &Array1<f64>,
    w: &[f64],
    dt: f64,
    blocks: usize,
    steps: usize,
    potential: impl Fn(usize, usize) -> f64,
) -> Vec<Array2<Z>> {
    let n = w.len();
    let mut fft = FftHandler::new(n);
    let mut tmp = Array2::zeros(b.dim());
    let phase_k = kinetic.mapv(|k| Z::from_polar(1., k * dt));
    let phase =
        |j| Array1::from_shape_fn(n, |i| (Z::new(-w[i], potential(i, j)) * (0.5 * dt)).exp());
    let mut right = phase(blocks * steps);
    let mut bases = Vec::with_capacity(blocks + 1);
    for block in (0..blocks).rev() {
        bases.push(b.mapv(|z| z.conj()));
        for j in (block * steps..(block + 1) * steps).rev() {
            b *= &right;
            ndfft(&b, &mut tmp, &mut fft, 1);
            tmp *= &phase_k;
            ndifft(&tmp, &mut b, &mut fft, 1);
            right = phase(j);
            b *= &right;
        }
    }
    // Store bras for dot products with the absorbed slices.
    bases.push(b.mapv(|z| z.conj()));
    bases.reverse();
    bases
}
