use super::*;
use ndarray::Array1;
use rssfm::{common::units::AU_TO_EV, dim1::fft_maker::FftMaker1D, traits::fft_maker::FftMaker};

pub struct Measurements {
    channels: Option<channels::Series>,
    projections: Option<projections::Series>,
    ion: Option<Ionization>,
    reference: Option<Vec<C>>,
    survival: Vec<F>,
    norms: Vec<f64>,
    spectrum: Option<Spectrum>,
}

struct Ionization {
    surfaces: Vec<F>,
    region: Region,
    data: Vec<Vec<F>>,
    save_data: bool,
    save_plot: bool,
}

enum Region {
    Right(Vec<usize>),
    // In row-major order all coordinates of the second particle vary fastest.
    Radial {
        first: Vec<F>,
        second: Option<Vec<F>>,
    },
}

fn radii_sq(space: &Space, axes: std::ops::Range<usize>) -> Vec<F> {
    let mut r = vec![0.];
    for i in axes {
        r = r
            .into_iter()
            .flat_map(|s| space.grid[i].iter().map(move |v| s + v * v))
            .collect();
    }
    r
}

impl Ionization {
    fn new(job: &Job, allocate: bool) -> Result<Option<Self>> {
        let cfg = &job.input;
        let x = &job.space;
        let (surfaces, region, save_data, save_plot) = match (&cfg.right, &cfg.radial) {
            (None, None) => return Ok(None),
            (Some(p), None) if D == 1 => {
                let values = cfg.list(&p.x_surf)?;
                let mut indices = Vec::new();
                for &v in &values {
                    let j = ((v - x.x0[0]) / x.dx[0]).round();
                    if j < 0. || j >= x.n[0] as F {
                        return Err("x_surf outside grid".into());
                    }
                    indices.push(j as usize);
                }
                (values, Region::Right(indices), p.save_data, p.save_plot)
            }
            (None, Some(r)) => {
                let values = cfg.list(&r.r_surf)?;
                if values.iter().any(|&v| v < 0.) {
                    return Err("negative r_surf".into());
                }
                let d = job.particles[0].dim;
                let first = if allocate {
                    radii_sq(x, 0..d)
                } else {
                    Vec::new()
                };
                let second = (allocate && d < D).then(|| radii_sq(x, d..D));
                (
                    values,
                    Region::Radial { first, second },
                    r.save_data,
                    r.save_plot,
                )
            }
            _ => return Err("use r_surfaces or, only for run1d, x_surfaces".into()),
        };
        if surfaces.is_empty() {
            return Err("empty surfaces".into());
        }
        if !(save_data || save_plot) {
            return Ok(None);
        }
        let data = vec![vec![]; surfaces.len()];
        Ok(Some(Self {
            surfaces,
            region,
            data,
            save_data,
            save_plot,
        }))
    }

    fn add(&mut self, psi: &[C], dv: f64) {
        for (i, &r) in self.surfaces.iter().enumerate() {
            let r2 = r * r;
            let density = |z: &C| z.norm_sqr() as f64;
            let sum: f64 = match &self.region {
                Region::Right(points) => psi[points[i]..].iter().map(density).sum(),
                Region::Radial {
                    first,
                    second: None,
                } => psi
                    .iter()
                    .zip(first)
                    .filter(|(_, a)| **a > r2)
                    .map(|(z, _)| density(z))
                    .sum(),
                Region::Radial {
                    first,
                    second: Some(second),
                } => psi
                    .chunks_exact(second.len())
                    .zip(first)
                    .filter(|(_, a)| **a > r2)
                    .map(|(row, _)| {
                        row.iter()
                            .zip(second)
                            .filter(|(_, b)| **b > r2)
                            .map(|(z, _)| density(z))
                            .sum::<f64>()
                    })
                    .sum(),
            };
            self.data[i].push((dv * sum) as F);
        }
    }

    fn save(self, out: &Path, t: &[F]) -> Result<()> {
        let key = if matches!(self.region, Region::Right(_)) {
            "x_surf"
        } else {
            "r_surf"
        };
        if self.save_data {
            let f = hdf5::File::create_excl(out.join("ioniz_prob.hdf5"))?;
            f.new_dataset_builder()
                .with_data(&self.surfaces)
                .create(key)?;
            f.new_dataset_builder().with_data(t).create("t")?;
            for (i, y) in self.data.iter().enumerate() {
                let ds = f
                    .new_dataset_builder()
                    .with_data(y)
                    .create(format!("ioniz_prob_{i}").as_str())?;
                for (k, v) in [(key, self.surfaces[i]), ("last", y[y.len() - 1])] {
                    let text = v.to_string().parse::<hdf5::types::VarLenUnicode>()?;
                    ds.new_attr::<hdf5::types::VarLenUnicode>()
                        .create(k)?
                        .write_scalar(&text)?;
                }
            }
        }
        if self.save_plot {
            output::curves(
                &out.join("ioniz_prob.png"),
                &format!("Ionization probability vs t (a.u.), {key}"),
                t,
                &self.data,
                Some(&self.surfaces),
            )?;
        }
        Ok(())
    }
}

struct Spectrum {
    offset: usize,
    point: Vec<F>,
    signal: Vec<C>,
    limits: Option<Vec<F>>,
}

// RSSFM convention: exp(-i E t) peaks at +E. Keep one bin per sample,
// including for odd nt; the Nyquist bin for even nt is on the positive side.
fn spectrum(signal: &[C], step: F) -> (Vec<F>, Vec<C>) {
    let n = signal.len();
    let mut fft = Array1::from_vec(signal.to_vec());
    FftMaker1D::new(&[n]).fft(&mut fft);
    let de = 2. * rssfm::config::PI * AU_TO_EV / (step * n as F);
    (0..n)
        .map(|i| {
            let k = i as isize - ((n - 1) / 2) as isize;
            (k as F * de, fft[(-k).rem_euclid(n as isize) as usize])
        })
        .unzip()
}

impl Spectrum {
    fn new(job: &Job) -> Result<Option<Self>> {
        let Some(tf) = &job.input.fft else {
            return Ok(None);
        };
        let x = &job.space;
        let mut point = job.input.list(&tf.point)?;
        if point.len() != D || job.time.nt < 2 {
            return Err(format!("time fft needs {D} coordinates and nt >= 2").into());
        }
        let mut offset = 0;
        for (i, v) in point.iter_mut().enumerate() {
            let j = ((*v - x.x0[i]) / x.dx[i]).round();
            if j < 0. || j >= x.n[i] as F {
                return Err("time fft point outside grid".into());
            }
            offset = offset * x.n[i] + j as usize;
            *v = x.grid[i][j as usize];
        }
        let limits = tf
            .energy_limits
            .as_ref()
            .map(|q| job.input.list(q))
            .transpose()?;
        if let Some(l) = &limits {
            if l.len() != 2 || l[0] >= l[1] {
                return Err("invalid energy_limits in eV".into());
            }
        }
        Ok((tf.save_plot || tf.save_data).then_some(Self {
            offset,
            point,
            limits,
            signal: vec![],
        }))
    }

    fn save(self, job: &Job, out: &Path, t: &[F]) -> Result<()> {
        let tf = job.input.fft.as_ref().unwrap();
        let (energy, psi) = spectrum(&self.signal, job.time.t_step());
        if tf.save_data {
            let f = hdf5::File::create_excl(out.join("time_fft.hdf5"))?;
            f.new_dataset_builder()
                .with_data(&energy)
                .create("energy")?;
            f.new_dataset_builder()
                .with_data(&self.point)
                .create("point")?;
            f.new_dataset_builder().with_data(t).create("t")?;
            for (name, data) in [("psi_fft", &psi), ("psi", &self.signal)] {
                f.new_dataset_builder()
                    .with_data(&data.iter().map(|z| z.re).collect::<Vec<_>>())
                    .create(format!("{name}_re").as_str())?;
                f.new_dataset_builder()
                    .with_data(&data.iter().map(|z| z.im).collect::<Vec<_>>())
                    .create(format!("{name}_im").as_str())?;
            }
        }
        if tf.save_plot {
            let mut x = vec![];
            let mut y = vec![];
            for (&e, z) in energy.iter().zip(&psi) {
                if self.limits.as_ref().is_none_or(|l| e >= l[0] && e <= l[1]) {
                    x.push(e);
                    y.push(z.norm_sqr().max(F::MIN_POSITIVE).log10());
                }
            }
            if x.is_empty() {
                return Err("no FFT bins inside energy_limits".into());
            }
            output::lines(
                &out.join("time_fft.png"),
                "Time FFT log10 |psi(E)|^2 vs E (eV)",
                &x,
                &[y],
            )?;
        }
        Ok(())
    }
}

impl Measurements {
    pub fn new(job: &Job, wave: Option<&Wave>) -> Result<Self> {
        let reference = job
            .input
            .survival
            .as_ref()
            .filter(|s| s.save_data || s.save_plot)
            .and_then(|_| wave.map(|w| w.psi.iter().copied().collect()));
        let mut norms = Vec::new();
        if job.input.norm_sq.is_some() || job.input.projections.is_some() || reference.is_some() {
            if let Some(w) = wave {
                let psi = w.psi.as_slice().ok_or("non-contiguous wave")?;
                norms.push(populations::norm_sq(psi, volume(&w.x)));
            }
        }
        Ok(Self {
            channels: channels::Series::new(job, wave)?,
            projections: projections::Series::new(job, wave)?,
            ion: Ionization::new(job, wave.is_some())?,
            reference,
            survival: vec![],
            norms,
            spectrum: Spectrum::new(job)?,
        })
    }

    pub fn add(&mut self, w: &Wave) -> Result<f64> {
        use num_complex::Complex64;
        let psi = w.psi.as_slice().ok_or("non-contiguous wave")?;
        let dv = volume(&w.x);
        let norm = populations::norm_sq(psi, dv);
        if let Some(series) = &mut self.channels {
            series.data.add(psi, norm)?;
        }
        if !self.norms.is_empty() {
            self.norms.push(norm);
        }
        if let Some(projections) = &mut self.projections {
            projections.add(psi);
        }
        if let Some(p) = &self.reference {
            let overlap = p
                .iter()
                .zip(psi)
                .map(|(a, b)| {
                    let z = a.conj() * b;
                    Complex64::new(z.re as f64, z.im as f64)
                })
                .sum::<Complex64>()
                * dv;
            self.survival.push(overlap.norm_sqr() as F);
        }
        if let Some(ion) = &mut self.ion {
            ion.add(psi, dv)
        }
        if let Some(spec) = &mut self.spectrum {
            spec.signal.push(psi[spec.offset]);
        }
        Ok(norm)
    }

    pub fn finish(self, job: &Job, t: &[F]) -> Result<()> {
        let out = Path::new(&job.input.output.directory);
        if let Some(series) = self.channels {
            series.save(job, t, out)?;
        }
        if job.input.norm_sq.is_some() || self.projections.is_some() {
            let (time, fs) = populations::times(job.time.t0, t);
            if let Some(cfg) = &job.input.norm_sq {
                populations::save_norm(cfg, out, &time, &fs, &self.norms)?;
            }
            if let Some(projections) = self.projections {
                projections.save(job, &time, &fs, &self.norms)?;
            }
        }
        if let Some(s) = &job.input.survival {
            if s.save_data {
                let f = hdf5::File::create_excl(out.join("survival_prob.hdf5"))?;
                f.new_dataset_builder().with_data(t).create("time")?;
                f.new_dataset_builder()
                    .with_data(&self.survival)
                    .create("probability")?;
                f.new_dataset_builder()
                    .with_data(&self.norms[1..].iter().map(|&n| n as F).collect::<Vec<_>>())
                    .create("norm")?;
                let amp = job
                    .input
                    .field
                    .as_ref()
                    .map(|p| job.input.val(&p.amplitude))
                    .transpose()?
                    .unwrap_or(0.);
                f.new_dataset::<F>()
                    .create("field_amplitude")?
                    .write_scalar(&amp)?;
            }
            if s.save_plot {
                output::lines(
                    &out.join("survival_prob.png"),
                    "Survival probability vs t (a.u.)",
                    t,
                    &[self.survival],
                )?;
            }
        }
        if let Some(ion) = self.ion {
            ion.save(out, t)?;
        }
        if let Some(spec) = self.spectrum {
            spec.save(job, out, t)?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn energy_sign_and_fft_bins() {
        for n in [7, 8, 63, 64] {
            for k in [-2, 0, 1] {
                let step = 0.25;
                let energy = std::f64::consts::TAU as F * k as F / (step * n as F);
                let samples: Vec<_> = (0..n)
                    .map(|j| C::from_polar(1., -energy * step * j as F))
                    .collect();
                let (axis, data) = spectrum(&samples, step);
                let peak = data
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.norm_sqr().total_cmp(&b.norm_sqr()))
                    .unwrap()
                    .0;
                assert_eq!(axis.len(), n);
                assert!((axis[peak] - energy * AU_TO_EV).abs() < 2e-5);
                assert!((data[peak].norm() - n as F).abs() < 1e-4);
            }
        }
    }
}
