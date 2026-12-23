use super::{Grid, Result};
use ndarray::{ArrayD, ArrayViewD, Axis};
use ndrustfft::{ndfft, ndifft, FftHandler};
use num_complex::Complex64;
use rssfm::{C, F};

#[derive(Debug)]
pub struct Stats {
    pub energy: f64,
    pub norm_sq: f64,
    pub residual: f64,
}
impl Stats {
    pub fn ev(&self) -> f64 {
        self.energy * 27.211385
    }
}

fn complex(z: C) -> Complex64 {
    Complex64::new(z.re as f64, z.im as f64)
}

// Apply a Fourier multiplier in native FFT order, independently of
// the centered momentum grids and the phase shifts in the time stepper.
fn spectral(mut a: ArrayD<Complex64>, g: &Grid, op: impl Fn(f64) -> f64) -> ArrayD<Complex64> {
    let mut scratch = ArrayD::zeros(a.raw_dim());
    let plans: Vec<_> = g.n.iter().map(|&n| FftHandler::<f64>::new(n)).collect();
    for (i, p) in plans.iter().enumerate() {
        ndfft(&a, &mut scratch, p, i);
        std::mem::swap(&mut scratch, &mut a);
    }
    scratch.fill(Complex64::default());
    for (i, &n) in g.n.iter().enumerate() {
        let dp = std::f64::consts::TAU / (n as f64 * g.dx[i] as f64);
        for (j, mut lane) in scratch.axis_iter_mut(Axis(i)).enumerate() {
            let k = dp * j.min(n - j) as f64;
            lane.mapv_inplace(|z| z + 0.5 * k * k);
        }
    }
    a.zip_mut_with(&scratch, |z, t| *z *= op(t.re));
    for (i, p) in plans.iter().enumerate() {
        ndifft(&a, &mut scratch, p, i);
        std::mem::swap(&mut scratch, &mut a);
    }
    a
}

fn residual(
    psi: &ArrayD<Complex64>,
    v: &ArrayD<f64>,
    grid: &Grid,
) -> Result<(Stats, ArrayD<Complex64>)> {
    let mut r = spectral(psi.clone(), grid, |k| k);
    let mut energy = 0.;
    let mut n = 0.;
    for ((hp, &a), &u) in r.iter_mut().zip(psi).zip(v) {
        *hp += a * u;
        n += a.norm_sqr();
        energy += (a.conj() * *hp).re;
    }
    energy /= n;
    r.scaled_add(Complex64::new(-energy, 0.), psi);
    let residual = (r.iter().map(|z| z.norm_sqr()).sum::<f64>() / n).sqrt();
    if !(residual.is_finite() && energy.is_finite() && n > 0.) {
        return Err("zero or non-finite state".into());
    }
    Ok((
        Stats {
            energy,
            norm_sq: n * grid.volume(),
            residual,
        },
        r,
    ))
}

pub fn measure(psi: ArrayViewD<C>, v: &ArrayD<f64>, grid: &Grid) -> Result<Stats> {
    Ok(residual(&psi.mapv(complex), v, grid)?.0)
}

// Preconditioned residual iteration: psi <- psi - (T+s)^(-1)(H-E)psi.
// For s >= max(V)-E the correction does not increase the Rayleigh quotient.
// Keep a single complex phase, then measure the actual rounded output.
pub fn refine(
    sol: &mut super::Solution,
    v: &ArrayD<f64>,
    g: &Grid,
    opts: &super::Refinement,
) -> Result<()> {
    let mut psi = sol.psi.mapv(complex);
    let vmax = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    for i in 0..=opts.max_steps {
        let (stats, r) = residual(&psi, v, g)?;
        if stats.residual <= opts.residual_tol_ha {
            println!("f64 steps={i} residual={:.3e} Ha", stats.residual);
            sol.corrections = i;
            sol.psi = psi.mapv(|z| C::new(z.re as F, z.im as F));
            sol.stats = measure(sol.psi.view(), v, g)?;
            return Ok(());
        }
        if i == opts.max_steps {
            break;
        }
        let shift = (vmax - stats.energy).max(0.1);
        psi -= &spectral(r, g, |k| 1. / (k + shift));
        let norm = (psi.iter().map(|z| z.norm_sqr()).sum::<f64>() * g.volume()).sqrt();
        psi.mapv_inplace(|z| z / norm);
    }
    Err("refinement did not converge: increase max_steps or review residual_tol_ha".into())
}

pub fn compare(path: &str, psi: &ArrayD<C>, v: &ArrayD<f64>, g: &Grid) -> Result<()> {
    let file = hdf5::File::open(path)?;
    for (i, &n) in g.n.iter().enumerate() {
        let axis = file.dataset(&format!("Xspace/x{i}"))?.read_1d::<f64>()?;
        if axis.len() != n
            || axis.iter().enumerate().any(|(j, &x)| {
                let expected = g.x0[i] as f64 + j as f64 * g.dx[i] as f64;
                !x.is_finite() || (x - expected).abs() > 1e-4 * g.dx[i] as f64
            })
        {
            return Err(format!("reference grid mismatch on axis {i}").into());
        }
    }
    let re = file.dataset("WaveFunction/psi_re")?.read_dyn::<F>()?;
    let im = file.dataset("WaveFunction/psi_im")?.read_dyn::<F>()?;
    if re.shape() != psi.shape() || im.shape() != psi.shape() {
        return Err("reference shape mismatch".into());
    }
    let a = ndarray::Zip::from(&re)
        .and(&im)
        .map_collect(|&x, &y| C::new(x, y));
    let r = measure(a.view(), v, g)?;
    let ov = a
        .iter()
        .zip(psi)
        .map(|(&x, &y)| complex(x).conj() * complex(y))
        .sum::<Complex64>()
        * g.volume();
    let n = g.volume() * psi.iter().map(|&x| complex(x).norm_sqr()).sum::<f64>();
    let fidelity = (ov.norm_sqr() / (r.norm_sq * n)).min(1.);
    println!("reference (TOML Hamiltonian): norm_sq={:.10} E={:.10} Ha ({:.8} eV) residual={:.5e} Ha fidelity={:.12}",r.norm_sq,r.energy,r.ev(),r.residual,fidelity);
    Ok(())
}
