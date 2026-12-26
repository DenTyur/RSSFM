//! Full Crank–Nicolson equation on a Cartesian product of 1D ECS grids.
//! The checkerboard split is only a linear solver. No splitting of H.
//! Solve (I + z H) u = psi_old, then psi_new = 2 u - psi_old.
//! z = i dt/2 (real time), z = dt/2 (imaginary time).
use super::{dim1::ecs_grid::ECSGrid1D, ECSParams};
use crate::{dim1::space::Xspace1D, C, F};
use num_complex::Complex64 as Z;
use rayon::prelude::*;

#[derive(Clone, Copy, Debug)]
pub struct SolveStats {
    pub iterations: usize,
    /// Relative L2 residual of the midpoint system before conversion to F.
    pub residual: f64,
}

fn wide(a: C) -> Z {
    Z::new(a.re as f64, a.im as f64)
}

pub struct TensorCN<const D: usize> {
    pub axes: [ECSGrid1D; D],
    pub tolerance: f64,
    pub max_iterations: usize,
    pub masses: [F; D],
    n: [usize; D],
    strides: [usize; D],
    // Each row is split into even/odd sites. At most one pad per odd row.
    work: [Vec<Z>; 2],
    potential: Vec<C>,
}

impl<const D: usize> TensorCN<D> {
    pub fn configure(&mut self, tolerance: f64, max_iterations: usize) {
        self.tolerance = tolerance;
        self.max_iterations = max_iterations;
    }
    pub fn shape(&self) -> [usize; D] {
        self.n
    }
    pub(crate) fn build(
        x0: [F; D],
        dx: [F; D],
        n: [usize; D],
        params: [ECSParams; D],
        masses: [F; D],
    ) -> Self {
        assert!((2..=4).contains(&D));
        let axes = std::array::from_fn(|a| {
            assert!(n[a] >= 3 && dx[a].is_finite() && dx[a] > 0.);
            let grid = Xspace1D::new([x0[a]], [dx[a]], [n[a]]);
            ECSGrid1D::new(&grid, params[a])
        });
        let strides = std::array::from_fn(|a| n[a + 1..].iter().product());
        Self {
            axes,
            masses,
            n,
            strides,
            tolerance: 1e-9,
            max_iterations: 500,
            work: Default::default(),
            potential: Vec::new(),
        }
    }

    fn indices(&self, k: usize) -> [usize; D] {
        std::array::from_fn(|a| k / self.strides[a] % self.n[a])
    }

    pub(crate) fn init(&self, psi: &mut [C], f: impl Fn([F; D]) -> C + Sync) {
        assert_eq!(psi.len(), self.n.iter().product::<usize>());
        psi.par_iter_mut().enumerate().for_each(|(k, y)| {
            let j = self.indices(k);
            let x = std::array::from_fn(|a| self.axes[a].s[j[a]]);
            *y = if (0..D)
                .any(|a| j[a] == 0 || j[a] + 1 == self.n[a] || x[a].abs() > self.axes[a].params.r0)
            {
                C::default()
            } else {
                f(x)
            };
        });
    }

    pub(crate) fn norm_sq(&self, psi: &[C]) -> F {
        psi.par_iter()
            .enumerate()
            .map(|(k, y)| {
                let j = self.indices(k);
                let volume: f64 = (0..D)
                    .map(|a| {
                        let g = &self.axes[a];
                        (g.s[1] - g.s[0]) as f64 * wide(g.dxds[j[a]]).norm()
                    })
                    .product();
                wide(*y).norm_sqr() * volume
            })
            .sum::<f64>() as F
    }

    pub(crate) fn step(
        &mut self,
        psi: &mut [C],
        dt: F,
        mid: F,
        v: impl Fn([C; D], F) -> C + Sync,
        vector: [C; D],
        imaginary: bool,
    ) -> Result<SolveStats, String> {
        let n = self.n;
        let strides = self.strides;
        if psi.len() != n.iter().product::<usize>()
            || !dt.is_finite()
            || !mid.is_finite()
            || !(0.0..1.0).contains(&self.tolerance)
            || self.tolerance == 0.0
            || self.max_iterations == 0
            || self.masses.iter().any(|m| !m.is_finite() || *m <= 0.)
        {
            return Err("invalid CN grid, time, mass or solver settings".into());
        }
        let z = if imaginary {
            Z::new(0.5 * dt as f64, 0.)
        } else {
            Z::new(0., 0.5 * dt as f64)
        };
        // Three coefficients of z*(-d²/2 + i A d)/m along each axis.
        // On the ECS interface use the unequal-spacing 3-point derivative.
        let coeff: [Vec<[Z; 3]>; D] = std::array::from_fn(|a| {
            let g = &self.axes[a];
            let mut rows = vec![[Z::default(); 3]; n[a]];
            let b = Z::i() * wide(vector[a]);
            let factor = z / (self.masses[a] as f64);
            for j in 1..n[a] - 1 {
                let l = wide(g.x[j]) - wide(g.x[j - 1]);
                let r = wide(g.x[j + 1]) - wide(g.x[j]);
                let low = factor * (-1. - b * r) / (l * (l + r));
                let high = factor * (-1. + b * l) / (r * (l + r));
                rows[j] = [low, -low - high, high];
            }
            rows
        });
        let width = n[D - 1];
        let half = width.div_ceil(2);
        let rows = psi.len() / width;
        let axes = &self.axes;
        self.potential.resize(psi.len(), C::default());
        let potential = &mut self.potential;
        // Outside the interior we impose zero Dirichlet values on both sides.
        // Do not sample V there, in particular on singular boundaries.
        let norm2 = potential
            .par_iter_mut()
            .enumerate()
            .map(|(k, y)| {
                let j: [usize; D] = std::array::from_fn(|a| k / strides[a] % n[a]);
                if (0..D).any(|a| j[a] == 0 || j[a] + 1 == n[a]) {
                    return 0.;
                }
                *y = v(std::array::from_fn(|a| axes[a].x[j[a]]), mid);
                if !y.re.is_finite() || !y.im.is_finite() {
                    return f64::NAN;
                }
                wide(psi[k]).norm_sqr()
            })
            .sum::<f64>();
        if !norm2.is_finite() {
            return Err(format!("non-finite potential or wave at t={mid}"));
        }
        let potential = &*potential;
        // Decode the row once, not once per lattice point.
        let row_info = |row: usize| {
            let base = row * width;
            let mut parity = 0;
            let mut edge = false;
            let mut diagonal = Z::from(1.);
            let mut sides = [[Z::default(); 2]; D];
            for a in 0..D - 1 {
                let j = base / strides[a] % n[a];
                parity ^= j & 1;
                edge |= j == 0 || j + 1 == n[a];
                let [lo, d, hi] = coeff[a][j];
                sides[a] = [lo, hi];
                diagonal += d;
            }
            (parity, edge, diagonal, sides)
        };
        for (color, buf) in self.work.iter_mut().enumerate() {
            buf.resize(rows * half, Z::default());
            buf.par_chunks_mut(half)
                .enumerate()
                .for_each(|(row, line)| {
                    let (parity, edge, ..) = row_info(row);
                    for (j, u) in line.iter_mut().enumerate() {
                        let x = 2 * j + (parity ^ color);
                        *u = if edge || x == 0 || x + 1 >= width {
                            Z::default()
                        } else {
                            wide(psi[row * width + x])
                        };
                    }
                });
        }
        let mut residual = f64::INFINITY;
        for it in 1..=self.max_iterations {
            // The final pass evaluates the true residual without updating u.
            // After a sweep the last color satisfies its equations up to rounding.
            let mut error = 0.;
            for pass in 0..4 {
                let color = pass % 2;
                let [red, black] = &mut self.work;
                let (dst, src) = if color == 0 {
                    (red, &*black)
                } else {
                    (black, &*red)
                };
                let sum = dst
                    .par_chunks_mut(half)
                    .enumerate()
                    .map(|(row, line)| {
                        let (parity, edge, diag, sides) = row_info(row);
                        if edge {
                            return 0.;
                        }
                        let mut e = 0.;
                        for (j, u) in line.iter_mut().enumerate() {
                            let x = 2 * j + (parity ^ color);
                            if x == 0 || x + 1 >= width {
                                continue;
                            }
                            let k = row * width + x;
                            let idx = row * half + j;
                            let [lo, d, hi] = coeff[D - 1][x];
                            let diagonal = diag + d + z * wide(potential[k]);
                            let mut rhs = wide(psi[k])
                                - lo * src[row * half + (x - 1) / 2]
                                - hi * src[row * half + (x + 1) / 2];
                            for a in 0..D - 1 {
                                let step = strides[a] / width * half;
                                rhs -=
                                    sides[a][0] * src[idx - step] + sides[a][1] * src[idx + step];
                            }
                            if pass < 2 {
                                *u = rhs / diagonal;
                            } else {
                                e += (rhs - diagonal * *u).norm_sqr();
                            }
                        }
                        e
                    })
                    .sum::<f64>();
                error += sum;
            }
            residual = (error / norm2.max(f64::MIN_POSITIVE)).sqrt();
            if !residual.is_finite() {
                break;
            }
            if residual <= self.tolerance {
                let work = &self.work;
                psi.par_chunks_mut(width)
                    .enumerate()
                    .for_each(|(row, line)| {
                        let (p, edge, ..) = row_info(row);
                        for (x, y) in line.iter_mut().enumerate() {
                            if edge || x == 0 || x + 1 == width {
                                *y = C::default();
                                continue;
                            }
                            let new = work[p ^ (x & 1)][row * half + x / 2] * 2. - wide(*y);
                            *y = C::new(new.re as F, new.im as F);
                        }
                    });
                return Ok(SolveStats {
                    iterations: it,
                    residual,
                });
            }
        }
        Err(format!("CN did not converge at t={mid}, relative residual {residual:e}. Reduce dt or increase max_iterations."))
    }
}
