//! Stationary eigenstates in one or two configuration coordinates.
mod analytic;
use hdf5::types::VarLenUnicode;
use ndarray::{ArrayD, IxDyn};
use rssfm::{
    bound_states::{self, Kinetic, Options, State},
    F,
};
use serde::Deserialize;
use std::{
    collections::BTreeMap,
    fs,
    path::{Path, PathBuf},
    str::FromStr,
};
type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    grid: Grid,
    #[serde(rename = "atomic potential")]
    potential: Potential,
    states: Levels,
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
struct Levels {
    count: usize,
    solver: Option<String>,
    axis_masses: Option<Vec<f64>>,
    residual_tol_ha: Option<f64>,
    max_iterations: Option<usize>,
    continuum_threshold_ha: Option<f64>,
}
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Output {
    directory: PathBuf,
}
fn attr(g: &hdf5::Group, k: &str, v: &str) -> Result<()> {
    g.new_attr::<VarLenUnicode>()
        .create(k)?
        .write_scalar(&VarLenUnicode::from_str(v)?)?;
    Ok(())
}
fn save(
    path: &Path,
    c: &Config,
    raw: &str,
    index: usize,
    state: &State,
    masses: &[f64],
) -> Result<()> {
    let g = &c.grid;
    let f = hdf5::File::create_excl(path)?;
    let w = f.create_group("WaveFunction")?;
    attr(&w, "representation", "Position")?;
    let re = ndarray::ArrayViewD::from_shape(IxDyn(&g.n), &state.psi)?;
    w.new_dataset_builder().with_data(re).create("psi_re")?;
    w.new_dataset_builder()
        .with_data(&ArrayD::<f64>::zeros(IxDyn(&g.n)))
        .create("psi_im")?;
    let x = f.create_group("Xspace")?;
    let p = f.create_group("Pspace")?;
    let n: Vec<u64> = g.n.iter().map(|&v| v as u64).collect();
    x.new_dataset_builder().with_data(&n).create("n")?;
    x.new_dataset_builder().with_data(&g.dx).create("dx")?;
    for (group, key) in [(&x, "x"), (&p, "p")] {
        attr(group, "units", "a.u.")?;
        group.new_attr_builder().with_data(&n).create("n")?;
        group
            .new_attr::<u64>()
            .create("dim")?
            .write_scalar(&(n.len() as u64))?;
        let mut steps = vec![];
        let mut starts = vec![];
        let mut ends = vec![];
        for (i, &len) in g.n.iter().enumerate() {
            let dx = g.dx[i] as f64;
            let (start, step) = if key == "x" {
                (g.x0[i] as f64, dx)
            } else {
                (
                    -std::f64::consts::PI / dx,
                    std::f64::consts::TAU / (len as f64 * dx),
                )
            };
            let axis: Vec<_> = (0..len).map(|j| start + step * j as f64).collect();
            starts.push(start);
            steps.push(step);
            ends.push(axis[len - 1]);
            group
                .new_dataset_builder()
                .with_data(&axis)
                .create(format!("{key}{i}").as_str())?;
        }
        for (k, a) in [
            (format!("d{key}"), steps),
            (format!("{key}_min"), starts),
            (format!("{key}_max"), ends),
        ] {
            group.new_attr_builder().with_data(&a).create(k.as_str())?;
        }
    }
    let pot = f.create_group("AtomicPotential")?;
    attr(&pot, "analitic_expression", &c.potential.expression)?;
    for (k, v) in &c.potential.parameters {
        pot.new_attr::<f64>().create(k.as_str())?.write_scalar(v)?;
    }
    let info = f.create_group("StationaryState")?;
    if index == 0 {
        f.link_hard("StationaryState", "GroundState")?;
    }
    info.new_attr::<u64>()
        .create("index")?
        .write_scalar(&(index as u64))?;
    info.new_attr_builder()
        .with_data(masses)
        .create("axis_masses")?;
    attr(&info, "config_toml", raw)?;
    attr(&info, "method", "block Davidson, f64")?;
    attr(
        &info,
        "solver",
        c.states.solver.as_deref().unwrap_or("ssfm"),
    )?;
    if let Some(threshold) = c.states.continuum_threshold_ha {
        info.new_attr::<f64>()
            .create("continuum_threshold_ha")?
            .write_scalar(&threshold)?;
    }
    let dv = g.dx.iter().map(|&x| x as f64).product::<f64>();
    let norm = state.psi.iter().map(|x| x * x).sum::<f64>() * dv;
    for (name, value) in [
        ("energy_ha", state.energy_ha),
        ("energy_ev", state.energy_ha * 27.211385),
        ("norm_sq", norm),
        ("residual_ha", state.residual_ha),
    ] {
        info.new_attr::<f64>().create(name)?.write_scalar(&value)?;
        info.new_dataset::<f64>()
            .create(name)?
            .write_scalar(&value)?;
    }
    f.flush()?;
    Ok(())
}
fn main() -> Result<()> {
    use clap::{Arg, Command};
    let cmd = Command::new("run_bound_states")
        .arg(Arg::new("config").long("config").required(true))
        .arg(Arg::new("output").long("output"))
        .get_matches();
    let raw = fs::read_to_string(cmd.get_one::<String>("config").unwrap())?;
    let cfg: Config = toml::from_str(&raw)?;
    let out = cmd
        .get_one::<String>("output")
        .map(Path::new)
        .unwrap_or(&cfg.output.directory);
    let g = &cfg.grid;
    let s = &cfg.states;
    let d = g.n.len();
    let m = s.axis_masses.clone().unwrap_or_else(|| vec![1.; d]);
    if !(1..=2).contains(&d)
        || m.len() != d
        || g.dx.len() != d
        || g.x0.len() != d
        || (0..d).any(|a| {
            g.n[a] < 4
                || g.n[a] % 2 != 0
                || g.n[a] > (1 << F::MANTISSA_DIGITS)
                || !g.x0[a].is_finite()
                || !(g.dx[a] > 0. && g.dx[a].is_finite())
                || g.x0[a] + g.dx[a] <= g.x0[a]
                || !(g.x0[a] + g.dx[a] * g.n[a] as F).is_finite()
        })
        || s.continuum_threshold_ha.is_some_and(|x| !x.is_finite())
        || out.as_os_str().is_empty()
    {
        return Err("invalid 1D/2D grid, mass count, threshold or output".into());
    }
    let opts = Options {
        count: s.count,
        residual_tol_ha: s.residual_tol_ha.unwrap_or(1e-9),
        max_iterations: s.max_iterations.unwrap_or(300),
        kinetic: match s.solver.as_deref().unwrap_or("ssfm") {
            "ssfm" => Kinetic::Spectral,
            "crank_nicolson" | "cn" => Kinetic::Dirichlet,
            _ => return Err("unknown solver".into()),
        },
    };
    if out.exists() && fs::read_dir(out)?.next().is_some() {
        return Err("choose an empty output directory".into());
    }
    let v = analytic::sample(
        &cfg.potential.expression,
        &cfg.potential.parameters,
        &g.n,
        &g.x0,
        &g.dx,
        |x| x,
    )?
    .into_raw_vec();
    let states = if d == 1 {
        bound_states::solve_1d(&v, g.dx[0] as f64, m[0], &opts)?
    } else {
        bound_states::solve_2d(
            &v,
            [g.n[0], g.n[1]],
            [g.dx[0] as f64, g.dx[1] as f64],
            [m[0], m[1]],
            &opts,
        )?
    };
    let mut summary = String::from("index,energy_ha,energy_ev,residual_ha,file\n");
    fs::create_dir_all(out)?;
    let mut total = 0;
    for (i, state) in states.iter().enumerate() {
        if s.continuum_threshold_ha
            .is_some_and(|x| state.energy_ha >= x)
        {
            eprintln!("level {i} at or above the specified continuum threshold, stopping");
            break;
        }
        let name = format!("state_{i:03}.hdf5");
        save(&out.join(&name), &cfg, &raw, i, state, &m)?;
        summary.push_str(&format!(
            "{i},{:.14},{:.12},{:e},{name}\n",
            state.energy_ha,
            state.energy_ha * 27.211385,
            state.residual_ha
        ));
        total += 1;
    }
    if total == 0 {
        return Err("no states below threshold".into());
    }
    print!("{summary}");
    fs::write(out.join("energies.csv"), summary)?;
    Ok(())
}
