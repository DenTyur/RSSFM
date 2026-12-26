//! Projections onto fixed coordinate-space states, including the initial time.
use super::*;
use hdf5::types::VarLenUnicode;
use ndarray::Array2;
use num_complex::Complex64 as Z;
use plotters::prelude::*;
use serde::Deserialize;
use std::{path::Path, str::FromStr};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    files: Vec<String>,
    labels: Option<Vec<String>>,
    save_plot: Option<bool>,
    #[serde(default)]
    individual_plots: bool,
    #[serde(default)]
    extend_to_grid: bool,
}

pub(super) struct Series {
    labels: Vec<String>,
    refs: Vec<Vec<C>>,
    amps: Vec<Z>,
    norms: Vec<f64>,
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
        let Some(w) = wave else { return Ok(None) };
        let dv = volume(&job.space);
        let mut refs = vec![];
        for name in &cfg.files {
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
        if gram
            .indexed_iter()
            .any(|((i, j), v)| i != j && v.norm() > 1e-5)
        {
            eprintln!("Warning: nonorthogonal projection states. Do not sum their populations.");
        }
        let mut data = Self {
            refs,
            labels,
            amps: vec![],
            norms: vec![],
            dv,
            gram,
        };
        let psi = w.psi.as_slice().ok_or("projection needs contiguous wave")?;
        data.add(psi, overlap(psi, psi, dv).re);
        Ok(Some(data))
    }
    pub fn add(&mut self, psi: &[C], norm_sq: f64) {
        self.norms.push(norm_sq);
        for r in &self.refs {
            self.amps.push(overlap(r, psi, self.dv));
        }
    }
    pub fn save(self, job: &Job, t: &[F]) -> Result<()> {
        let cfg = job.input.projections.as_ref().unwrap();
        let out = Path::new(&job.input.output.directory);
        let time: Vec<f64> = std::iter::once(job.time.t0)
            .chain(t.iter().copied())
            .map(f64::from)
            .collect();
        let fs: Vec<f64> = time.iter().map(|s| s * 0.024188843265857).collect();
        let amps = Array2::from_shape_vec((time.len(), self.refs.len()), self.amps)?;
        let prob = amps.mapv(|z| z.norm_sqr());
        if prob.iter().any(|x| !x.is_finite()) {
            return Err("nonfinite projection".into());
        }
        let f = hdf5::File::create_excl(out.join("projections.hdf5"))?;
        f.new_dataset_builder().with_data(&time).create("time")?;
        f.new_dataset_builder().with_data(&fs).create("time_fs")?;
        f.new_dataset_builder()
            .with_data(&self.norms)
            .create("norm_sq")?;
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
        f.flush()?;
        if cfg.save_plot.unwrap_or(true) {
            plot(
                &out.join("projections.png"),
                &fs,
                &prob,
                &self.labels,
                &(0..self.labels.len()).collect::<Vec<_>>(),
            )?;
        }
        if cfg.individual_plots {
            for j in 0..self.labels.len() {
                plot(
                    &out.join(format!("projection_{j:03}.png")),
                    &fs,
                    &prob,
                    &self.labels,
                    &[j],
                )?;
            }
        }
        Ok(())
    }
}

fn plot(path: &Path, x: &[f64], p: &Array2<f64>, labels: &[String], ids: &[usize]) -> Result<()> {
    let height = 720.max(160 + 30 * ids.len() as u32);
    let width = 1280.max(
        1120 + ids
            .iter()
            .map(|&i| labels[i].chars().count() as u32 * 15)
            .max()
            .unwrap_or(0),
    );
    let root = BitMapBackend::new(path, (width, height)).into_drawing_area();
    root.fill(&WHITE)?;
    let peak = ids
        .iter()
        .flat_map(|&j| p.column(j).to_vec())
        .fold(1e-18, f64::max);
    let (main, _legend) = root.split_horizontally(1030);
    let mut chart = ChartBuilder::on(&main)
        .margin(25)
        .caption("State populations", ("sans-serif", 32))
        .x_label_area_size(60)
        .y_label_area_size(125)
        .build_cartesian_2d(x[0]..x[x.len() - 1], 0.0..1.06 * peak)?;
    chart
        .configure_mesh()
        .x_desc("Time (fs)")
        .y_desc("Population")
        .label_style(("sans-serif", 19))
        .axis_desc_style(("sans-serif", 22))
        .y_label_formatter(&|x| {
            if peak < 0.001 {
                format!("{x:.2e}")
            } else {
                format!("{x:.4}")
            }
        })
        .max_light_lines(2)
        .light_line_style(RGBColor(239, 242, 245))
        .draw()?;
    for (row, &j) in ids.iter().enumerate() {
        let color = match j {
            0 => RGBColor(27, 65, 112),
            1 => RGBColor(197, 69, 32),
            2 => RGBColor(0, 128, 112),
            3 => RGBColor(124, 67, 170),
            4 => RGBColor(194, 126, 0),
            _ => {
                let (r, g, b) = Palette99::pick(j).rgb();
                RGBColor(r, g, b)
            }
        };
        chart.draw_series(LineSeries::new(
            x.iter().copied().zip(p.column(j).iter().copied()),
            color.stroke_width(3),
        ))?;
        let y = 110 + row as i32 * 30;
        root.draw(&PathElement::new(
            [(1042, y), (1072, y)],
            color.stroke_width(4),
        ))?;
        root.draw(&Text::new(
            labels[j].clone(),
            (1082, y - 11),
            ("sans-serif", 19).into_font(),
        ))?;
    }
    root.present()?;
    Ok(())
}
