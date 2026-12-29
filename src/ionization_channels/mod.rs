//! First CAP loss and final ionic channels for two identical particles in 1D.
//! The residual ion evolves independently after the first absorption.
mod adjoint;
use crate::C;
use ndarray::Array2;
use num_complex::Complex64 as Z;
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

pub struct Ion {
    pub dx: f64,
    pub mass: f64,
    pub potential: Vec<f64>,
    pub absorber: Vec<f64>, // W >= 0 in -iW
    pub dt: f64,
    pub steps: usize,
    pub pulse_blocks: usize,
}

pub struct Channels {
    pub energies: Vec<f64>,
    bras: Vec<Array2<Z>>,
    edge: Vec<(usize, f64)>,
    rows: Array2<Z>,
    pub norm: Vec<f64>,
    pub flux: Vec<f64>,
    pub single: Vec<f64>,
    pub p1: Vec<f64>,
    pub p2: Vec<f64>,
    pub balance: Vec<f64>,
    pub p2_trapz: Vec<f64>,
    pub ionic: Option<Vec<f64>>,
    previous: Vec<f64>,
    block_dt: f64,
}

impl Channels {
    /// drive(i,j) is the potential energy of one charge on grid point i at time step j.
    pub fn new(ion: Ion, drive: impl Fn(usize, usize) -> f64, save_ionic: bool) -> Result<Self> {
        let n = ion.potential.len();
        if n < 2
            || ion.absorber.len() != n
            || ion.steps == 0
            || ion.steps.checked_mul(ion.pulse_blocks).is_none()
            || ![ion.dx, ion.dt, ion.mass]
                .iter()
                .all(|v| v.is_finite() && *v > 0.)
            || !ion.potential.iter().all(|v| v.is_finite())
            || !ion.absorber.iter().all(|v| v.is_finite() && *v >= 0.)
        {
            return Err("invalid ion grid, time, mass or CAP".into());
        }
        let edge: Vec<_> = ion
            .absorber
            .iter()
            .enumerate()
            .filter(|(_, w)| **w > 0.)
            .map(|(i, &w)| (i, ion.dx * (2. * w).sqrt()))
            .collect();
        if edge.is_empty() || edge.len() == n {
            return Err("need absorbing and nonabsorbing points".into());
        }
        let k = adjoint::kinetic(n, ion.dx, ion.mass);
        let (energies, basis) = adjoint::bound_basis(&ion.potential, &k)?;
        let bras = adjoint::backwards(
            basis,
            &k,
            &ion.absorber,
            ion.dt,
            ion.pulse_blocks,
            ion.steps,
            |i, j| ion.potential[i] + drive(i, j),
        );
        let rows = Array2::zeros((2 * edge.len(), n));
        let previous = vec![0.; energies.len()];
        Ok(Self {
            energies,
            bras,
            edge,
            rows,
            norm: vec![],
            flux: vec![],
            single: vec![],
            p1: vec![],
            p2: vec![],
            balance: vec![],
            p2_trapz: vec![],
            ionic: save_ionic.then(Vec::new),
            previous,
            block_dt: ion.steps as f64 * ion.dt,
        })
    }

    /// Call at t0 and after each SSFM block, independently of snapshot stride.
    pub fn add(&mut self, psi: &[C], norm: f64) -> Result<()> {
        let n = self.rows.ncols();
        let j = self.norm.len();
        if psi.len() != n * n || !norm.is_finite() || norm < 0. || (j == 0 && norm == 0.) {
            return Err("invalid two-electron sample".into());
        }
        // Both particles can be absorbed first. No additional symmetry factor.
        for (r, &(i, weight)) in self.edge.iter().enumerate() {
            for x in 0..n {
                let z = psi[i * n + x];
                let y = psi[x * n + i];
                self.rows[(2 * r, x)] = Z::new(z.re as f64, z.im as f64) * weight;
                self.rows[(2 * r + 1, x)] = Z::new(y.re as f64, y.im as f64) * weight;
            }
        }
        let f = self.rows.iter().map(|z| z.norm_sqr()).sum::<f64>();
        let bras = &self.bras[j.min(self.bras.len() - 1)];
        let amplitudes = self.rows.dot(&bras.t());
        let levels: Vec<f64> = amplitudes
            .columns()
            .into_iter()
            .map(|col| col.iter().map(|z| z.norm_sqr()).sum())
            .collect();
        let s = levels.iter().sum::<f64>();
        if !f.is_finite() || !s.is_finite() || s > f * (1. + 1e-8) + 1e-30 {
            return Err("invalid channel flux (check adjoint propagation)".into());
        }
        self.norm.push(norm);
        self.flux.push(f);
        self.single.push(s);
        let m = levels.len();
        if j == 0 {
            self.p1.push(0.);
            self.p2.push(0.);
            self.balance.push(0.);
            self.p2_trapz.push(0.);
            if let Some(a) = &mut self.ionic {
                a.resize(m, 0.);
            }
        } else {
            let prev = j - 1;
            let n0 = self.norm[0];
            let loss = (self.norm[prev] - norm) / n0;
            let total = self.flux[prev] + f;
            let bound = self.single[prev] + s;
            // Partition measured norm loss. Keep independent quadratures for diagnostics.
            let scale = if total > 1e-25 { loss / total } else { 0. };
            self.p1.push(self.p1[prev] + scale * bound);
            self.p2.push(self.p2[prev] + scale * (total - bound));
            let step = 0.5 * self.block_dt / n0;
            self.p2_trapz
                .push(self.p2_trapz[prev] + step * (total - bound));
            self.balance.push(self.balance[prev] + step * total - loss);
            if let Some(a) = &mut self.ionic {
                for k in 0..m {
                    a.push(a[prev * m + k] + scale * (levels[k] + self.previous[k]));
                }
            }
        }
        self.previous = levels;
        Ok(())
    }
}

#[cfg(test)]
mod tests;
