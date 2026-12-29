use super::*;
use config::{GridCfg, NumOrExpr as Num, ParticleCfg, TimeCfg};
use serde::Deserialize;
use std::collections::{BTreeMap, HashMap};

#[derive(Deserialize, Default, PartialEq, Clone, Copy, Debug)]
#[serde(rename_all = "lowercase")]
pub enum CacheMode {
    #[default]
    Direct,
    Auto,
    Cached,
}

#[derive(Deserialize, Default, PartialEq, Clone, Copy)]
#[serde(rename_all = "snake_case")]
pub enum Method {
    #[default]
    Ssfm,
    #[serde(alias = "cn")]
    CrankNicolson,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Input {
    #[serde(default)]
    pub solver: Method,
    pub cn_tolerance: Option<f64>,
    pub cn_max_iterations: Option<usize>,
    #[serde(default)]
    pub phase_cache: CacheMode,
    #[serde(default)]
    constants: HashMap<String, f64>,
    grid: GridCfg,
    time: TimeCfg,
    particles: Vec<ParticleCfg>,
    #[serde(rename = "initial state")]
    initial: Initial,
    #[serde(rename = "atomic potential")]
    pub atomic: Atomic,
    #[serde(rename = "ionization channels")]
    pub channels: Option<channels::Settings>,
    #[serde(rename = "residual ion")]
    pub residual: Option<Atomic>,
    #[serde(rename = "absorbing potential")]
    pub absorber: Option<Absorber>,
    #[serde(rename = "external field")]
    pub field: Option<Pulse>,
    #[serde(rename = "ionization probabilities r_surfaces")]
    pub radial: Option<Radii>,
    #[serde(rename = "ionization probabilities x_surfaces")]
    pub right: Option<Planes>,
    #[serde(rename = "survival probability")]
    pub survival: Option<config::SurvivalCfg>,
    pub projections: Option<projections::Settings>,
    pub norm_sq: Option<populations::NormSettings>,
    #[serde(rename = "time fft")]
    pub fft: Option<config::TimeFftCfg>,
    pub output: Output,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Atomic {
    pub model: Option<String>,
    pub expression: Option<String>,
    #[serde(default)]
    pub parameters: BTreeMap<String, Num>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Absorber {
    pub model: String,
    pub alpha: Num,
    #[serde(default)]
    pub region: Vec<[Num; 2]>,
    pub radius_absorber: Option<Num>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pulse {
    pub pulse_shape: String,
    pub amplitude: Num,
    pub omega: Option<Num>,
    pub x_envelop: Option<Num>,
}

fn yes() -> bool {
    true
}
fn one() -> usize {
    1
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Initial {
    hdf5_file: Option<String>,
    gaussian_width: Option<Num>,
    #[serde(default = "yes")]
    extend_to_grid: bool,
    #[serde(default = "yes")]
    renormalize: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Radii {
    pub r_surf: Vec<Num>,
    #[serde(default = "yes")]
    pub save_data: bool,
    #[serde(default)]
    pub save_plot: bool,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Planes {
    pub x_surf: Vec<Num>,
    #[serde(default = "yes")]
    pub save_data: bool,
    #[serde(default)]
    pub save_plot: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Output {
    pub directory: String,
    #[serde(default)]
    pub save_time_series_grid: bool,
    #[serde(default)]
    pub save_wavefunctions_hdf5: bool,
    #[serde(default)]
    pub save_plots_png: bool,
    #[serde(default)]
    pub save_final_hdf5: bool,
    #[serde(default = "yes")]
    pub position: bool,
    #[serde(default = "yes")]
    pub momentum: bool,
    #[serde(default = "one")]
    pub stride: usize,
}

fn number(num: &Num, ctx: &HashMap<String, f64>) -> Result<F> {
    let x = num.try_eval(ctx)? as F;
    if !x.is_finite() {
        return Err("non-finite numeric parameter".into());
    }
    Ok(x)
}

impl Input {
    pub fn val(&self, x: &Num) -> Result<F> {
        number(x, &self.constants)
    }
    pub fn list(&self, x: &[Num]) -> Result<Vec<F>> {
        x.iter().map(|x| self.val(x)).collect()
    }
    pub fn parameters(&self) -> Result<BTreeMap<String, f64>> {
        self.parameters_for(&self.atomic)
    }
    pub fn parameters_for(&self, atomic: &Atomic) -> Result<BTreeMap<String, f64>> {
        atomic
            .parameters
            .iter()
            .map(|(k, v)| Ok((k.clone(), v.try_eval(&self.constants)?)))
            .collect()
    }
    pub fn job(self, raw: String) -> Result<Job> {
        let dims: Vec<_> = self.particles.iter().map(|p| p.dim).collect();
        if !matches!(
            (D, dims.as_slice()),
            (1, [1]) | (2, [2]) | (2, [1, 1]) | (3, [3]) | (4, [2, 2])
        ) {
            return Err(format!("run{D}d: incompatible particles.dim = {dims:?}").into());
        }
        let mut particles = Vec::new();
        for p in &self.particles {
            let mass = self.val(&p.mass)?;
            if mass <= 0. {
                return Err("mass must be positive".into());
            }
            particles.push(Particle {
                dim: p.dim,
                mass,
                charge: self.val(&p.charge)?,
            });
        }
        let g = &self.grid;
        if [g.x0.len(), g.dx.len(), g.n.len()].iter().any(|&v| v != D) {
            return Err(format!("grid must have {D} axes").into());
        }
        let n: [usize; D] = g.n.as_slice().try_into()?;
        let dx: [F; D] = self.list(&g.dx)?.as_slice().try_into()?;
        let x0: [F; D] = self.list(&g.x0)?.as_slice().try_into()?;
        let mut size = 1usize;
        for i in 0..D {
            let last = x0[i] + dx[i] * (n[i] as F - 1.);
            if n[i] < 2
                || n[i] % 2 != 0
                || n[i] > (1 << F::MANTISSA_DIGITS)
                || dx[i] <= 0.
                || !last.is_finite()
                || x0[i] + dx[i] <= x0[i]
                || last - dx[i] >= last
            {
                return Err(
                    format!("invalid grid axis {i}: check even n, dx and precision").into(),
                );
            }
            size = size.checked_mul(n[i]).ok_or("grid too large")?;
        }
        size.checked_mul(32).ok_or("grid too large")?;
        let cn = self.solver == Method::CrankNicolson;
        if cn && (n.iter().any(|&v| v < 3) || self.phase_cache == CacheMode::Cached) {
            return Err("CN needs interior points and does not use phase_cache=cached".into());
        }
        if (self.cn_tolerance.is_some() || self.cn_max_iterations.is_some()) && (!cn || D == 1) {
            return Err("iteration settings only apply to multidimensional CN".into());
        }
        if self.cn_tolerance.is_some_and(|eps| !(eps > 0. && eps < 1.))
            || self.cn_max_iterations == Some(0)
        {
            return Err("need 0 < cn_tolerance < 1 and cn_max_iterations > 0".into());
        }
        let time = &self.time;
        let mut ctx = self.constants.clone();
        ctx.insert("n_steps".into(), time.n_steps as f64);
        ctx.insert("nt".into(), time.nt as f64);
        let dt = number(&time.dt, &ctx)?;
        let t0 = number(&time.t0, &ctx)?;
        let count = time
            .nt
            .checked_mul(time.n_steps)
            .ok_or("time grid too large")?;
        if dt <= 0. || count == 0 || !(t0 + dt * count as F).is_finite() || t0 + dt <= t0 {
            return Err("invalid time grid: need dt, nt, n_steps > 0".into());
        }
        let out = &self.output;
        if out.directory.trim().is_empty()
            || out.stride == 0
            || ((out.save_wavefunctions_hdf5 || out.save_plots_png)
                && !(out.position || out.momentum))
        {
            return Err("invalid output directory, stride or representations".into());
        }
        let init = &self.initial;
        match (&init.hdf5_file, &init.gaussian_width) {
            (Some(p), None) if !p.is_empty() => (),
            (None, Some(w)) if self.val(w)? > 0. => (),
            _ => return Err("choose hdf5_file or a positive gaussian_width".into()),
        }
        let space = Space::new(x0, dx, n);
        for i in 0..D {
            if space.grid[i]
                .iter()
                .enumerate()
                .any(|(j, &v)| ((v - x0[i]) / dx[i]).round() as usize != j)
            {
                return Err(format!("grid precision insufficient on axis {i}").into());
            }
        }
        let time = Tspace::new(t0, dt, time.n_steps, time.nt);
        Ok(Job {
            input: self,
            raw,
            space,
            particles,
            time,
        })
    }

    pub fn initial_wave(&self, space: &Space) -> Result<ArrayD<C>> {
        let init = &self.initial;
        let mut psi = if let Some(path) = &init.hdf5_file {
            read_wave(path, space, init.extend_to_grid, true)?
        } else {
            let w = self.val(init.gaussian_width.as_ref().unwrap())?;
            ArrayD::from_shape_fn(IxDyn(&space.n), |index| {
                let r2: F = (0..D).map(|i| (space.grid[i][index[i]] / w).powi(2)).sum();
                C::new((-0.5 * r2).exp(), 0.)
            })
        };
        // The CN zero boundary must also apply to the reference used by
        // survival measurements and to the initial normalization.
        if self.solver == Method::CrankNicolson {
            for a in 0..D {
                for j in [0, space.n[a] - 1] {
                    psi.index_axis_mut(ndarray::Axis(a), j).fill(C::default());
                }
            }
        }
        let norm =
            (psi.iter().map(|z| z.norm_sqr() as f64).sum::<f64>() * volume(space)).sqrt() as F;
        if !norm.is_finite() || norm <= 0. {
            return Err("invalid or zero initial wave".into());
        }
        if init.renormalize {
            psi.mapv_inplace(|z| z / norm);
        }
        Ok(psi)
    }
}

// Aligned grids may overlap only partially (e.g. asymmetric boxes for a pulse).
pub(super) fn read_wave(
    path: &str,
    space: &Space,
    extend: bool,
    allow_crop: bool,
) -> Result<ArrayD<C>> {
    use ndarray::{Axis, Slice};
    let file = hdf5::File::open(path)?;
    let wf = file.group("WaveFunction")?;
    if wf.attr_names()?.iter().any(|a| a == "representation") {
        let rep = wf
            .attr("representation")?
            .read_scalar::<hdf5::types::VarLenUnicode>()?;
        if rep.as_str() != "Position" {
            return Err("initial wave must be in position space".into());
        }
    }
    let re = wf.dataset("psi_re")?;
    let im = wf.dataset("psi_im")?;
    let shape = re.shape();
    if shape.len() != D || shape != im.shape() {
        return Err("initial wave has incompatible shape".into());
    }
    let mut dst = ArrayD::<C>::zeros(IxDyn(&space.n));
    let mut view = dst.view_mut();
    let mut ranges = Vec::new();
    for (i, &n) in shape.iter().enumerate() {
        let axis = file.dataset(&format!("Xspace/x{i}"))?.read_1d::<f64>()?;
        if n < 2 || axis.len() != n {
            return Err("invalid initial axis".into());
        }
        let dx = space.dx[i] as f64;
        let start = space.x0[i] as f64;
        let shift = ((axis[0] - start) / dx).round();
        if !shift.is_finite()
            || shift >= space.n[i] as f64
            || shift <= -(n as f64)
            || (!allow_crop && (shift < 0. || shift + n as f64 > space.n[i] as f64))
            || (!extend && (n != space.n[i] || shift != 0.))
            || axis
                .iter()
                .enumerate()
                .any(|(j, &v)| !v.is_finite() || ((v - start) / dx - shift - j as f64).abs() > 1e-3)
        {
            return Err(format!(
                "initial grid mismatch on axis {i}: check dx, origin and extend_to_grid"
            )
            .into());
        }
        let src = (-shift).max(0.) as usize;
        let to = shift.max(0.) as usize;
        let len = (n - src).min(space.n[i] - to);
        ranges.push(hdf5::SliceOrIndex::from(src..src + len));
        view.slice_axis_inplace(Axis(i), Slice::from(to..to + len));
    }
    let slab = hdf5::Hyperslab::from(ranges);
    for (ds, imag) in [(re, false), (im, true)] {
        let a = ds.read_slice::<F, _, IxDyn>(slab.clone())?;
        ndarray::Zip::from(&mut view)
            .and(&a)
            .for_each(|z, &v| if imag { z.im = v } else { z.re = v });
    }
    Ok(dst)
}
