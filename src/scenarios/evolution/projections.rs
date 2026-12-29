//! Projections onto fixed coordinate-space states, including the initial time.
use super::*;
use hdf5::types::VarLenUnicode;
use ndarray::Array2;
use num_complex::Complex64 as Z;
use populations::Scale;
use serde::Deserialize;
use std::{path::Path, str::FromStr};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    files: Vec<String>,
    labels: Option<Vec<String>>,
    save_plot: Option<bool>,
    #[serde(default)]
    plot_scale: Scale,
    #[serde(default)]
    sum_bound: bool,
    #[serde(default)]
    ground_index: usize,
    #[serde(default)]
    individual_plots: bool,
    #[serde(default)]
    extend_to_grid: bool,
}

pub(super) struct Series {
    labels: Vec<String>,
    refs: Vec<Vec<C>>,
    amps: Vec<Z>,
    dv: f64,
    gram: Array2<Z>,
}

fn wide(z: C) -> Z {
    Z::new(z.re as f64, z.im as f64)
}
fn overlap(a: &[C], b: &[C], dv: f64) -> Z {
    a.iter()
        .zip(b)
        .map(|(&x, &y)| wide(x).conj() * wide(y))
        .sum::<Z>()
        * dv
}

impl Series {
    pub fn new(job: &Job, wave: Option<&Wave>) -> Result<Option<Self>> {
        let Some(cfg) = &job.input.projections else {
            return Ok(None);
        };
        let labels = cfg.labels.clone().unwrap_or_else(|| {
            cfg.files
                .iter()
                .map(|x| {
                    Path::new(x)
                        .file_stem()
                        .unwrap_or_default()
                        .to_string_lossy()
                        .to_string()
                })
                .collect()
        });
        if cfg.files.is_empty()
            || cfg.files.iter().any(|f| f.trim().is_empty())
            || labels.len() != cfg.files.len()
            || labels.iter().any(|x| x.trim().is_empty())
        {
            return Err("projections: specify nonempty files and one label per state".into());
        }
        if cfg.sum_bound && cfg.ground_index >= cfg.files.len() {
            return Err("projections.ground_index is a zero-based index into files".into());
        }
        let Some(w) = wave else { return Ok(None) };
        let dv = volume(&job.space);
        let mut refs = vec![];
        for (i, name) in cfg.files.iter().enumerate() {
            if cfg.sum_bound {
                check_state(name, i == cfg.ground_index)?;
            }
            let wave = input::read_wave(name, &job.space, cfg.extend_to_grid, false)
                .map_err(|e| format!("projection {name}: {e}"))?;
            let mut reference = wave.into_raw_vec();
            let norm = overlap(&reference, &reference, dv).re.sqrt();
            if !norm.is_finite() || norm <= 0. {
                return Err(format!("invalid projection state {name}").into());
            }
            for z in &mut reference {
                *z /= norm as F;
            }
            refs.push(reference);
        }
        let gram = Array2::from_shape_fn((refs.len(), refs.len()), |(i, j)| {
            overlap(&refs[i], &refs[j], dv)
        });
        check_gram(&gram, cfg.sum_bound)?;
        let mut data = Self {
            refs,
            labels,
            amps: vec![],
            dv,
            gram,
        };
        let psi = w.psi.as_slice().ok_or("projection needs contiguous wave")?;
        data.add(psi);
        Ok(Some(data))
    }
    pub fn add(&mut self, psi: &[C]) {
        for r in &self.refs {
            self.amps.push(overlap(r, psi, self.dv));
        }
    }
    pub fn save(self, job: &Job, time: &[f64], fs: &[f64], norms: &[f64]) -> Result<()> {
        let cfg = job.input.projections.as_ref().unwrap();
        let out = Path::new(&job.input.output.directory);
        let amps = Array2::from_shape_vec((time.len(), self.refs.len()), self.amps)?;
        let prob = amps.mapv(|z| z.norm_sqr());
        if prob.iter().any(|x| !x.is_finite()) {
            return Err("nonfinite projection".into());
        }
        let f = hdf5::File::create_excl(out.join("projections.hdf5"))?;
        f.new_dataset_builder().with_data(time).create("time")?;
        f.new_dataset_builder().with_data(fs).create("time_fs")?;
        f.new_dataset_builder().with_data(norms).create("norm_sq")?;
        for (k, v) in [("labels", &self.labels), ("files", &cfg.files)] {
            let a = v
                .iter()
                .map(|x| VarLenUnicode::from_str(x))
                .collect::<std::result::Result<Vec<_>, _>>()?;
            f.new_dataset_builder().with_data(&a).create(k)?;
        }
        f.new_dataset_builder()
            .with_data(&prob)
            .create("population")?;
        for (key, z) in [("amplitude", &amps), ("gram", &self.gram)] {
            f.new_dataset_builder()
                .with_data(&z.mapv(|x| x.re))
                .create(format!("{key}_re").as_str())?;
            f.new_dataset_builder()
                .with_data(&z.mapv(|x| x.im))
                .create(format!("{key}_im").as_str())?;
        }
        let sums = if cfg.sum_bound {
            let sums = grouped(&prob, cfg.ground_index);
            f.new_attr::<u64>()
                .create("ground_index")?
                .write_scalar(&(cfg.ground_index as u64))?;
            for (j, key) in ["P_ground", "P_excited", "P_selected"].iter().enumerate() {
                f.new_dataset_builder()
                    .with_data(&sums.column(j).to_owned())
                    .create(*key)?;
            }
            Some(sums)
        } else {
            None
        };
        f.flush()?;
        if cfg.save_plot.unwrap_or(true) {
            cfg.plot_scale.draw(
                out,
                "projections",
                "State populations",
                fs,
                prob.view(),
                &self.labels,
                &(0..self.labels.len()).collect::<Vec<_>>(),
            )?;
            if let Some(sums) = sums {
                cfg.plot_scale.draw(
                    out,
                    "projection_sums",
                    "Selected bound states",
                    fs,
                    sums.view(),
                    &["Ground".into(), "Excited sum".into(), "Selected sum".into()],
                    &[0, 1, 2],
                )?;
            }
        }
        if cfg.individual_plots {
            for j in 0..self.labels.len() {
                cfg.plot_scale.draw(
                    out,
                    &format!("projection_{j:03}"),
                    "State population",
                    fs,
                    prob.view(),
                    &self.labels,
                    &[j],
                )?;
            }
        }
        Ok(())
    }
}

// run_bound_states provides a level index and optionally the physical continuum threshold.
// For older files without this metadata the user supplies bound states in the configured order.
fn check_state(path: &str, ground: bool) -> Result<()> {
    let f = hdf5::File::open(path)?;
    if f.link_exists("StationaryState") {
        let g = f.group("StationaryState")?;
        let attrs = g.attr_names()?;
        if attrs.iter().any(|a| a == "index")
            && (g.attr("index")?.read_scalar::<u64>()? == 0) != ground
        {
            return Err(format!(
                "{path}: StationaryState/index disagrees with projections.ground_index"
            )
            .into());
        }
        if attrs.iter().any(|a| a == "continuum_threshold_ha") {
            let e = g.attr("energy_ha")?.read_scalar::<f64>()?;
            let limit = g.attr("continuum_threshold_ha")?.read_scalar::<f64>()?;
            if !e.is_finite() || !limit.is_finite() || e >= limit {
                return Err(
                    format!("{path}: expected a level below the continuum threshold").into(),
                );
            }
        }
    }
    Ok(())
}

fn check_gram(gram: &Array2<Z>, sum_bound: bool) -> Result<()> {
    for ((i, j), &z) in gram.indexed_iter() {
        let target = if i == j { 1. } else { 0. };
        let error = (z - target).norm();
        if !error.is_finite() || error > 1e-5 {
            if sum_bound {
                return Err(format!(
                    "projections.sum_bound requires orthonormal states: |G-I|[{i},{j}]={error:e}"
                )
                .into());
            }
            eprintln!("Warning: nonorthogonal projection states. Do not sum their populations.");
            break;
        }
    }
    Ok(())
}

// Sum excited populations directly to avoid subtracting two nearly equal numbers.
fn grouped(prob: &Array2<f64>, ground: usize) -> Array2<f64> {
    let mut result = Array2::zeros((prob.nrows(), 3));
    for (i, row) in prob.outer_iter().enumerate() {
        let g = row[ground];
        let e = row
            .iter()
            .enumerate()
            .filter(|(j, _)| *j != ground)
            .map(|(_, x)| *x)
            .sum::<f64>();
        result[[i, 0]] = g;
        result[[i, 1]] = e;
        result[[i, 2]] = g + e;
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sums_respect_ground_index_and_keep_weak_excitation() {
        let p = ndarray::array![[0.125, 0.5, 0.25], [0., 1., 1e-28]];
        assert_eq!(
            grouped(&p, 1),
            ndarray::array![[0.5, 0.375, 0.875], [1., 1e-28, 1.]]
        );
    }
    #[test]
    fn orthogonality_required_only_for_sums() {
        let mut gram = Array2::<Z>::eye(2);
        assert!(check_gram(&gram, true).is_ok());
        gram[[0, 1]] = Z::new(0., 0.01);
        assert!(check_gram(&gram, true).is_err());
        assert!(check_gram(&gram, false).is_ok());
    }
}
