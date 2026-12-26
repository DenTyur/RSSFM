//! Lowest stationary states of a real scalar Hamiltonian in 1D or 2D.
//! Block Davidson with a Fourier preconditioner, double reorthogonalization
//! and thick restarts. Only the small Rayleigh-Ritz matrix is dense.
use ndarray::{Array2, ArrayD, IxDyn};
use ndarray_linalg::{Eigh, UPLO};
use ndrustfft::{ndfft, ndifft, FftHandler};
use num_complex::Complex64 as Z;

type Result<T> = std::result::Result<T, String>;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Kinetic {
    Spectral,
    Dirichlet,
}

pub struct Options {
    pub count: usize,
    pub max_iterations: usize,
    pub residual_tol_ha: f64,
    pub kinetic: Kinetic,
}
pub struct State {
    pub energy_ha: f64,
    pub residual_ha: f64,
    /// Real, in standard row-major order, normalized with the volume element.
    pub psi: Vec<f64>,
}

pub fn solve_1d(v: &[f64], dx: f64, mass: f64, options: &Options) -> Result<Vec<State>> {
    solve(v, &[v.len()], &[dx], &[mass], options)
}
pub fn solve_2d(
    v: &[f64],
    n: [usize; 2],
    dx: [f64; 2],
    masses: [f64; 2],
    options: &Options,
) -> Result<Vec<State>> {
    solve(v, &n, &dx, &masses, options)
}

struct Operator<'a> {
    v: &'a [f64],
    n: &'a [usize],
    kinetic: Kinetic,
    plans: Vec<FftHandler<f64>>,
    symbol: Vec<f64>,
    boundary: Vec<bool>,
    fd: Vec<(usize, f64)>,
}

impl<'a> Operator<'a> {
    fn new(v: &'a [f64], n: &'a [usize], dx: &[f64], m: &[f64], kinetic: Kinetic) -> Self {
        let plans = n.iter().map(|&len| FftHandler::new(len)).collect();
        let mut symbol = vec![0.; v.len()];
        let mut boundary = vec![false; v.len()];
        let mut fd = Vec::new();
        for a in 0..n.len() {
            let stride = n[a + 1..].iter().product::<usize>();
            let c = 0.5 / (m[a] * dx[a] * dx[a]);
            fd.push((stride, c));
            for i in 0..v.len() {
                let j = i / stride % n[a];
                let p = std::f64::consts::TAU * j.min(n[a] - j) as f64 / n[a] as f64;
                symbol[i] += match kinetic {
                    Kinetic::Spectral => c * p * p,
                    Kinetic::Dirichlet => 2. * c * (1. - p.cos()),
                };
                boundary[i] |= kinetic == Kinetic::Dirichlet && (j == 0 || j + 1 == n[a]);
            }
        }
        Self {
            v,
            n,
            kinetic,
            plans,
            symbol,
            boundary,
            fd,
        }
    }
    // For Dirichlet states the periodic inverse is only a preconditioner.
    fn fourier(&self, x: &[f64], op: impl Fn(f64) -> f64) -> Vec<f64> {
        let mut a =
            ArrayD::from_shape_vec(IxDyn(self.n), x.iter().map(|&v| Z::from(v)).collect()).unwrap();
        let mut tmp = ArrayD::zeros(a.raw_dim());
        for (i, p) in self.plans.iter().enumerate() {
            ndfft(&a, &mut tmp, p, i);
            std::mem::swap(&mut a, &mut tmp);
        }
        for (z, &k) in a.iter_mut().zip(&self.symbol) {
            *z *= op(k);
        }
        for (i, p) in self.plans.iter().enumerate() {
            ndifft(&a, &mut tmp, p, i);
            std::mem::swap(&mut a, &mut tmp);
        }
        a.iter()
            .zip(&self.boundary)
            .map(|(z, &edge)| if edge { 0. } else { z.re })
            .collect()
    }
    fn apply(&self, x: &[f64]) -> Vec<f64> {
        let mut y = match self.kinetic {
            Kinetic::Spectral => self.fourier(x, |k| k),
            Kinetic::Dirichlet => (0..x.len())
                .map(|i| {
                    if self.boundary[i] {
                        0.
                    } else {
                        self.fd
                            .iter()
                            .map(|&(s, c)| c * (2. * x[i] - x[i - s] - x[i + s]))
                            .sum()
                    }
                })
                .collect(),
        };
        for ((z, &v), &u) in y.iter_mut().zip(self.v).zip(x) {
            *z += v * u;
        }
        y
    }
}

fn dot(x: &[f64], y: &[f64]) -> f64 {
    x.iter().zip(y).map(|(a, b)| a * b).sum()
}
fn axpy(y: &mut [f64], a: f64, x: &[f64]) {
    for (v, w) in y.iter_mut().zip(x) {
        *v += a * w;
    }
}
struct Basis {
    q: Vec<Vec<f64>>,
    hq: Vec<Vec<f64>>,
}
impl Basis {
    fn new() -> Self {
        Self {
            q: vec![],
            hq: vec![],
        }
    }
    fn add(&mut self, mut x: Vec<f64>, h: &Operator) -> bool {
        let start = dot(&x, &x).sqrt();
        for _ in 0..2 {
            for y in &self.q {
                let a = dot(&x, y);
                axpy(&mut x, -a, y);
            }
        }
        let norm = dot(&x, &x).sqrt();
        if !norm.is_finite() || norm <= start * 1e-11 {
            return false;
        }
        for y in &mut x {
            *y /= norm;
        }
        self.hq.push(h.apply(&x));
        self.q.push(x);
        true
    }
    fn ritz(&self, count: usize) -> Result<Vec<State>> {
        let b = self.q.len();
        let mut r = Array2::zeros((b, b));
        for i in 0..b {
            for j in 0..=i {
                let a = dot(&self.q[i], &self.hq[j]);
                r[[i, j]] = a;
                r[[j, i]] = a;
            }
        }
        let (values, rotation) = r.eigh(UPLO::Lower).map_err(|e| e.to_string())?;
        Ok((0..count)
            .map(|j| {
                let mut psi = vec![0.; self.q[0].len()];
                for i in 0..b {
                    axpy(&mut psi, rotation[[i, j]], &self.q[i]);
                }
                State {
                    energy_ha: values[j],
                    residual_ha: f64::INFINITY,
                    psi,
                }
            })
            .collect())
    }
}
fn solve(v: &[f64], n: &[usize], dx: &[f64], mass: &[f64], opts: &Options) -> Result<Vec<State>> {
    if n.iter().any(|&a| a < 4 || a % 2 != 0)
        || n.iter().try_fold(1usize, |x, &y| x.checked_mul(y)) != Some(v.len())
        || dx.iter().chain(mass).any(|&x| !x.is_finite() || x <= 0.)
        || v.iter().any(|v| !v.is_finite())
        || !opts.residual_tol_ha.is_finite()
        || opts.residual_tol_ha <= 0.
        || opts.max_iterations == 0
    {
        return Err("invalid grid, masses, potential or eigensolver settings".into());
    }
    let h = Operator::new(v, n, dx, mass, opts.kinetic);
    let active = h.boundary.iter().filter(|&&b| !b).count();
    if opts.count == 0 || opts.count > active {
        return Err("invalid number of states".into());
    }
    let block = (opts.count + 3).min(active);
    let limit = (6 * block).max(28).min(active);
    let floor = v.iter().copied().fold(f64::INFINITY, f64::min);
    // Reproducible starting block with components in every symmetry sector.
    let mut seed = 0x8db23a9689a4f5c1u64;
    let mut basis = Basis::new();
    for _ in 0..block {
        let init = h
            .boundary
            .iter()
            .map(|&edge| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
                if edge {
                    0.
                } else {
                    ((seed >> 11) as f64 / (1u64 << 53) as f64) - 0.5
                }
            })
            .collect::<Vec<_>>();
        if !basis.add(h.fourier(&init, |p| 1. / (1. + p)), &h) {
            return Err("singular initial block".into());
        }
    }
    for iteration in 1..=opts.max_iterations {
        let mut states = basis.ritz(block)?;
        let mut directions = vec![];
        let mut worst = 0f64;
        for (i, state) in states.iter_mut().enumerate() {
            let mut residual = h.apply(&state.psi);
            state.energy_ha = dot(&state.psi, &residual);
            axpy(&mut residual, -state.energy_ha, &state.psi);
            state.residual_ha = dot(&residual, &residual).sqrt();
            if !state.residual_ha.is_finite() {
                return Err("nonfinite eigenpair".into());
            }
            if i < opts.count {
                worst = worst.max(state.residual_ha);
            }
            if state.residual_ha > opts.residual_tol_ha {
                let shift = (state.energy_ha - floor).max(0.25);
                directions.push(h.fourier(&residual, |p| 1. / (p + shift)));
            }
        }
        if worst <= opts.residual_tol_ha {
            states.truncate(opts.count);
            let scale = dx.iter().product::<f64>().sqrt();
            for state in &mut states {
                let peak = state
                    .psi
                    .iter()
                    .max_by(|a, b| a.abs().total_cmp(&b.abs()))
                    .unwrap();
                let signed = peak.signum() / scale;
                for u in &mut state.psi {
                    *u *= signed;
                }
            }
            return Ok(states);
        }
        if iteration == opts.max_iterations {
            return Err(format!(
                "not converged after {iteration} iterations, largest residual {worst:e} Ha"
            ));
        }
        if basis.q.len() + directions.len() > limit && limit < active {
            basis = Basis::new();
            for state in states {
                basis.add(state.psi, &h);
            }
        }
        let before = basis.q.len();
        for d in directions {
            if basis.q.len() < active {
                basis.add(d, &h);
            }
        }
        if before == basis.q.len() {
            return Err(format!("subspace stalled at residual {worst:e} Ha"));
        }
    }
    unreachable!()
}

#[cfg(test)]
mod tests {
    use super::*;
    fn options(kinetic: Kinetic) -> Options {
        Options {
            count: 3,
            kinetic,
            residual_tol_ha: 1e-8,
            max_iterations: 250,
        }
    }
    #[test]
    fn oscillator_includes_odd_state() {
        let v: Vec<_> = (0..96)
            .map(|j| 0.5 * ((j as f64 - 48.) / 6.).powi(2))
            .collect();
        let levels = solve_1d(&v, 1. / 6., 1., &options(Kinetic::Spectral)).unwrap();
        for (i, s) in levels.iter().enumerate() {
            assert!((s.energy_ha - i as f64 - 0.5).abs() < 1e-8);
            for (j, p) in levels.iter().enumerate() {
                let overlap = dot(&s.psi, &p.psi) / 6.;
                assert!((overlap - if j == i { 1. } else { 0. }).abs() < 1e-10);
            }
        }
        assert!(levels[1].psi[48].abs() < 1e-7);
    }
    #[test]
    fn two_dimensional_degeneracy() {
        let n = 32;
        let v: Vec<_> = (0..n * n)
            .map(|j| {
                0.5 * ((j / n) as f64 * 0.5 - 8.).powi(2)
                    + 0.5 * ((j % n) as f64 * 0.5 - 8.).powi(2)
            })
            .collect();
        let states = solve_2d(&v, [n, n], [0.5; 2], [1.; 2], &options(Kinetic::Spectral)).unwrap();
        for (s, e) in states.iter().zip([1., 2., 2.]) {
            assert!((s.energy_ha - e).abs() < 1e-7);
        }
        assert!(dot(&states[1].psi, &states[2].psi).abs() < 1e-10);
    }
    #[test]
    fn discrete_sine_spectrum() {
        let levels = solve_1d(&[0.; 32], 0.25, 2., &options(Kinetic::Dirichlet)).unwrap();
        for (j, s) in levels.iter().enumerate() {
            let e = 8. * (1. - (std::f64::consts::PI * (j + 1) as f64 / 31.).cos());
            assert!((e - s.energy_ha).abs() < 1e-9);
            assert_eq!(s.psi[0], 0.);
            assert_eq!(s.psi[31], 0.);
        }
    }
}
