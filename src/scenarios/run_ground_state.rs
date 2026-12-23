//! Ground state in imaginary time. See README_new.md for the TOML schema.
#[path = "ground_state/diagnostics.rs"]
mod diagnostics;
use diagnostics::{compare, measure, Stats};
use ndarray::{ArrayD, IxDyn};
use rssfm::{
    common::{particle::Particle, tspace::Tspace},
    dim1::{space::Xspace1D, wave_function::WaveFunction1D},
    dim2::{space::Xspace2D, wave_function::WaveFunction2D},
    dim3::{space::Xspace3D, wave_function::WaveFunction3D},
    dim4::{space::Xspace4D, wave_function::WaveFunction4D},
    imaginary_time_evolution::{
        dim1::SSFM1D_ImaginaryTime, dim2::SSFM2D_ImaginaryTime, dim3::SSFM3D_ImaginaryTime,
        dim4::SSFM4D_ImaginaryTime,
    },
    traits::ssfm_imaginary_time::SSFM_ImaginaryTime,
    C, F,
};
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    grid: Grid,
    #[serde(rename = "atomic potential")]
    potential: Potential,
    #[serde(rename = "imaginary time")]
    time: Time,
    refinement: Option<Refinement>,
    output: Output,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Grid {
    x0: Vec<F>,
    dx: Vec<F>,
    n: Vec<usize>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Potential {
    expression: String,
    #[serde(default)]
    parameters: BTreeMap<String, f64>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Time {
    dt: F,
    n_steps: usize,
    max_blocks: usize,
    energy_tol_ha: f64,
    residual_tol_ha: f64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Refinement {
    max_steps: usize,
    residual_tol_ha: f64,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Output {
    hdf5_file: PathBuf,
}

impl Config {
    fn validate(&self) -> Result<()> {
        let g = &self.grid;
        let d = g.n.len();
        if !matches!(d, 1..=4) || g.dx.len() != d || g.x0.len() != d {
            return Err("x0, dx and n must have equal length (1, 2, 3 or 4)".into());
        }
        let mut count = 1usize;
        for i in 0..d {
            let n = g.n[i];
            let last = g.x0[i] + g.dx[i] * (n as F - 1.);
            if n < 2
                || n > (1usize << F::MANTISSA_DIGITS)
                || n % 2 != 0
                || g.dx[i] <= 0.
                || !last.is_finite()
                || g.x0[i] + g.dx[i] <= g.x0[i]
                || last - g.dx[i] >= last
            {
                return Err(format!(
                    "invalid grid on axis {i}: use even n >= 2 and finite, resolved dx > 0"
                )
                .into());
            }
            // Ensure every sampled coordinate maps back to its own table entry.
            let step = (last - g.x0[i]) / (n - 1) as F;
            if (0..n).any(|j| {
                let x = g.x0[i] + step * j as F;
                ((x - g.x0[i]) / g.dx[i]).round() as usize != j
            }) {
                return Err(format!("grid precision insufficient on axis {i}").into());
            }
            count = count.checked_mul(n).ok_or("grid too large")?;
        }
        count.checked_mul(32).ok_or("grid size overflow")?;
        if let Some(r) = &self.refinement {
            if r.max_steps == 0 || !r.residual_tol_ha.is_finite() || r.residual_tol_ha <= 0. {
                return Err("invalid refinement settings".into());
            }
        }
        let t = &self.time;
        if t.n_steps == 0
            || t.max_blocks < 3
            || t.n_steps.checked_mul(t.max_blocks).is_none()
            || [t.dt as f64, t.energy_tol_ha, t.residual_tol_ha]
                .iter()
                .any(|v| !v.is_finite() || *v <= 0.)
        {
            return Err("require positive dt, n_steps and tolerances, max_blocks >= 3".into());
        }
        Ok(())
    }
}

// Evaluate the arbitrary real, local potential only once. Avoid evaluating a
// string inside parallel SSFM loops and share the same samples with H psi.
impl Potential {
    fn sample(&self, grid: &Grid) -> Result<ArrayD<f64>> {
        let expr: meval::Expr = self.expression.parse()?;
        let mut ctx = meval::Context::new();
        for (name, &value) in &self.parameters {
            if !value.is_finite()
                || !name.starts_with(|c: char| c.is_ascii_alphabetic())
                || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
                || matches!(
                    name.as_str(),
                    "x0" | "x1" | "x2" | "x3" | "pi" | "e" | "expression" | "analitic_expression"
                )
            {
                return Err(format!("invalid or reserved parameter {name}").into());
            }
            ctx.var(name, value);
        }
        let mut v = ArrayD::zeros(IxDyn(&grid.n));
        for (idx, elem) in v.indexed_iter_mut() {
            for (axis, name) in ["x0", "x1", "x2", "x3"]
                .iter()
                .take(grid.n.len())
                .enumerate()
            {
                ctx.var(
                    *name,
                    grid.x0[axis] as f64 + idx[axis] as f64 * grid.dx[axis] as f64,
                );
            }
            *elem = expr.eval_with_context(&ctx)?;
            if !(*elem as F).is_finite() {
                return Err(format!("nonfinite potential at {idx:?}").into());
            }
        }
        Ok(v)
    }
}
impl Grid {
    fn volume(&self) -> f64 {
        self.dx.iter().map(|&x| x as f64).product()
    }
    fn offset<const D: usize>(&self, x: [F; D]) -> usize {
        x.iter().enumerate().fold(0, |offset, (i, &v)| {
            let j = ((v - self.x0[i]) / self.dx[i]).round() as usize;
            offset * self.n[i] + j
        })
    }
}

fn normalize(psi: &mut [C], dv: f64) -> Result<()> {
    let norm = (psi
        .iter()
        .map(|z| (z.re as f64).powi(2) + (z.im as f64).powi(2))
        .sum::<f64>()
        * dv)
        .sqrt() as F;
    if !norm.is_finite() || norm <= 0. {
        return Err("invalid norm: check grid, dt and n_steps".into());
    }
    for z in psi {
        *z /= norm;
    }
    Ok(())
}

struct Solution {
    psi: ArrayD<C>,
    stats: Stats,
    blocks: usize,
    last_block_delta_ha: f64,
    corrections: usize,
}

// RSSFM has distinct, statically typed propagators and wave functions.
// Keep the stopping rule and I/O independent of their concrete dimension.
macro_rules! solve {
    ($cfg:expr,$v:expr,$d:literal,$space:ident,$wf:ident,$init:ident,$solver:ident,$particles:expr) => {{
        let g = &$cfg.grid;
        let x = $space::new(
            g.x0.as_slice().try_into()?,
            g.dx.as_slice().try_into()?,
            g.n.as_slice().try_into()?,
        );
        let mut wave = $wf::$init(x);
        let values = $v.as_slice().unwrap();
        let potential = |x: [F; $d]| values[g.offset(x)] as F;
        let particles = $particles;
        let mut solver = $solver::new(&particles, &wave.x, potential, |_| C::new(0., 0.));
        let mut t = Tspace::new(0., $cfg.time.dt, $cfg.time.n_steps, 1);
        let (stats, blocks, last_block_delta_ha) = iterate($cfg, |advance| {
            if advance {
                solver.time_step_evol(&mut wave, &mut t);
            }
            normalize(wave.psi.as_slice_mut().unwrap(), g.volume())?;
            measure(wave.psi.view().into_dyn(), $v, g)
        })?;
        Solution {
            psi: wave.psi.into_dyn(),
            stats,
            blocks,
            last_block_delta_ha,
            corrections: 0,
        }
    }};
}

fn solve_ground(cfg: &Config, v: &ArrayD<f64>) -> Result<Solution> {
    let e = Particle {
        dim: 1,
        mass: 1.,
        charge: -1.,
    };
    Ok(match cfg.grid.n.len() {
        1 => solve!(
            cfg,
            v,
            1,
            Xspace1D,
            WaveFunction1D,
            init_oscillator_1d,
            SSFM1D_ImaginaryTime,
            [e]
        ),
        2 => solve!(
            cfg,
            v,
            2,
            Xspace2D,
            WaveFunction2D,
            init_oscillator_2d,
            SSFM2D_ImaginaryTime,
            [e; 2]
        ),
        3 => solve!(
            cfg,
            v,
            3,
            Xspace3D,
            WaveFunction3D,
            init_oscillator_3d,
            SSFM3D_ImaginaryTime,
            [Particle { dim: 3, ..e }]
        ),
        4 => solve!(
            cfg,
            v,
            4,
            Xspace4D,
            WaveFunction4D,
            init_oscillator_4d,
            SSFM4D_ImaginaryTime,
            [Particle { dim: 2, ..e }; 2]
        ),
        _ => unreachable!(),
    })
}

fn iterate(
    cfg: &Config,
    mut step: impl FnMut(bool) -> Result<Stats>,
) -> Result<(Stats, usize, f64)> {
    let t = &cfg.time;
    let mut prev = step(false)?;
    let mut stable = 0;
    for block in 1..=t.max_blocks {
        let now = step(true)?;
        let delta = (now.energy - prev.energy).abs();
        if block == 1 || block % 10 == 0 {
            println!(
                "block={block} E={:.10} Ha delta={delta:.2e} residual={:.3e} Ha",
                now.energy, now.residual
            );
        }
        if delta <= t.energy_tol_ha && now.residual <= t.residual_tol_ha {
            stable += 1
        } else {
            stable = 0
        }
        if stable >= 3 {
            return Ok((now, block, delta));
        }
        prev = now;
    }
    Err(format!("no convergence in {} blocks, E={:.10} Ha, residual={:.3e} Ha. Increase max_blocks or reduce dt. Check precision.",t.max_blocks,prev.energy,prev.residual).into())
}

fn scalar_attr<T: hdf5::H5Type>(group: &hdf5::Group, name: &str, value: T) -> Result<()> {
    group.new_attr::<T>().create(name)?.write_scalar(&value)?;
    Ok(())
}

fn save(path: &Path, cfg: &Config, raw: &str, sol: &Solution) -> Result<()> {
    use hdf5::types::VarLenUnicode;
    use std::str::FromStr;
    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent)?;
    }
    let file = hdf5::File::create_excl(path)?;
    let attr = |g: &hdf5::Group, name: &str, s: &str| -> Result<()> {
        g.new_attr::<VarLenUnicode>()
            .create(name)?
            .write_scalar(&VarLenUnicode::from_str(s)?)?;
        Ok(())
    };
    let wave = file.create_group("WaveFunction")?;
    attr(&wave, "representation", "Position")?;
    wave.new_dataset_builder()
        .with_data(&sol.psi.mapv(|z| z.re))
        .create("psi_re")?;
    wave.new_dataset_builder()
        .with_data(&sol.psi.mapv(|z| z.im))
        .create("psi_im")?;
    let x = file.create_group("Xspace")?;
    let p = file.create_group("Pspace")?;
    let g = &cfg.grid;
    let counts: Vec<u64> = g.n.iter().map(|&n| n as u64).collect();
    x.new_dataset_builder().with_data(&g.dx).create("dx")?;
    x.new_dataset_builder().with_data(&counts).create("n")?;
    for space in [&x, &p] {
        scalar_attr(space, "dim", counts.len() as u64)?;
        scalar_attr(space, "n_total", sol.psi.len() as u64)?;
        space.new_attr_builder().with_data(&counts).create("n")?;
        attr(space, "units", "a.u.")?;
    }

    // The last stored point and the excluded FFT boundary differ by one step.
    let mut x_max = Vec::new();
    let mut x_end = Vec::new();
    let mut dp = Vec::new();
    let mut p_min = Vec::new();
    let mut p_max = Vec::new();
    let mut p_end = Vec::new();
    for (i, &n) in g.n.iter().enumerate() {
        let axis: Vec<_> = (0..n).map(|j| g.x0[i] + g.dx[i] * j as F).collect();
        let momentum: Vec<_> = (0..n)
            .map(|j| (2. * j as F / n as F - 1.) * rssfm::config::PI / g.dx[i])
            .collect();
        x.new_dataset_builder()
            .with_data(&axis)
            .create(format!("x{i}").as_str())?;
        p.new_dataset_builder()
            .with_data(&momentum)
            .create(format!("p{i}").as_str())?;
        x_max.push(axis[n - 1]);
        x_end.push(g.x0[i] + n as F * g.dx[i]);
        dp.push(2. * rssfm::config::PI / (n as F * g.dx[i]));
        p_min.push(momentum[0]);
        p_max.push(momentum[n - 1]);
        p_end.push(-momentum[0]);
    }
    for (space, name, values) in [
        (&x, "dx", &g.dx),
        (&x, "x_min", &g.x0),
        (&x, "x_max", &x_max),
        (&x, "x_end_exclusive", &x_end),
        (&p, "dp", &dp),
        (&p, "p_min", &p_min),
        (&p, "p_max", &p_max),
        (&p, "p_end_exclusive", &p_end),
    ] {
        space.new_attr_builder().with_data(values).create(name)?;
    }
    let pot = file.create_group("AtomicPotential")?;
    attr(&pot, "analitic_expression", &cfg.potential.expression)?;
    for (key, val) in &cfg.potential.parameters {
        pot.new_attr::<f64>()
            .create(key.as_str())?
            .write_scalar(val)?;
    }
    let info = file.create_group("GroundState")?;
    attr(&info, "config_toml", raw)?;
    attr(
        &info,
        "method",
        if cfg.refinement.is_some() {
            "SSFM imaginary time + f64 residual correction"
        } else {
            "SSFM imaginary time"
        },
    )?;
    let t = &cfg.time;
    scalar_attr(&info, "dt", t.dt)?;
    scalar_attr(&info, "n_steps", t.n_steps as u64)?;
    scalar_attr(&info, "max_blocks", t.max_blocks as u64)?;
    scalar_attr(&info, "blocks", sol.blocks as u64)?;
    scalar_attr(&info, "total_steps", (sol.blocks * t.n_steps) as u64)?;
    scalar_attr(&info, "energy_tol_ha", t.energy_tol_ha)?;
    scalar_attr(&info, "residual_tol_ha", t.residual_tol_ha)?;
    scalar_attr(&info, "last_block_delta_ha", sol.last_block_delta_ha)?;
    scalar_attr(&info, "corrections", sol.corrections as u64)?;
    if let Some(r) = &cfg.refinement {
        scalar_attr(&info, "refinement_max_steps", r.max_steps as u64)?;
        scalar_attr(&info, "refinement_residual_tol_ha", r.residual_tol_ha)?;
    }
    // Keep the original scalar datasets for readers and mirror them for h5glance.
    for (key, value) in [
        ("energy_ha", sol.stats.energy),
        ("energy_ev", sol.stats.ev()),
        ("residual_ha", sol.stats.residual),
        ("norm_sq", sol.stats.norm_sq),
    ] {
        info.new_dataset::<f64>()
            .create(key)?
            .write_scalar(&value)?;
        scalar_attr(&info, key, value)?;
    }
    file.flush()?;
    Ok(())
}

fn main() -> Result<()> {
    use clap::{Arg, Command};
    let args = Command::new("run_ground_state")
        .about("Field-free ground state by imaginary-time SSFM on a 1D to 4D FFT grid")
        .arg(
            Arg::new("config")
                .long("config")
                .required(true)
                .value_name("FILE.toml"),
        )
        .arg(Arg::new("output").help("Override output.hdf5_file, never overwrite existing files").long("output").value_name("NEW.hdf5"))
        .arg(
            Arg::new("compare").help("Compare with a coordinate wavefunction on the same grid using the TOML potential")
                .long("compare")
                .value_name("REFERENCE.hdf5"),
        )
        .get_matches();
    let raw = fs::read_to_string(args.get_one::<String>("config").unwrap())?;
    let cfg: Config = toml::from_str(&raw)?;
    cfg.validate()?;
    let output = args
        .get_one::<String>("output")
        .map(Path::new)
        .unwrap_or(&cfg.output.hdf5_file);
    if output.try_exists()? {
        return Err(format!(
            "{} already exists. Choose a new --output.",
            output.display()
        )
        .into());
    }
    let v = cfg.potential.sample(&cfg.grid)?;
    let mut sol = solve_ground(&cfg, &v)?;
    if let Some(refine) = &cfg.refinement {
        diagnostics::refine(&mut sol, &v, &cfg.grid, refine)?;
        if sol.stats.residual > cfg.time.residual_tol_ha {
            return Err("residual after rounding exceeds imaginary time tolerance".into());
        }
    }
    println!(
        "blocks={} E={:.10} Ha ({:.8} eV) norm_sq={:.9} residual={:.4e} Ha",
        sol.blocks,
        sol.stats.energy,
        sol.stats.ev(),
        sol.stats.norm_sq,
        sol.stats.residual
    );
    if let Some(path) = args.get_one::<String>("compare") {
        compare(path, &sol.psi, &v, &cfg.grid)?;
    }
    save(output, &cfg, &raw, &sol)?;
    println!("Saved {}", output.display());
    Ok(())
}

#[cfg(test)]
#[path = "ground_state/tests.rs"]
mod tests;
