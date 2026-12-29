//! Shared time axis, full-box norm and population plots for the real-time drivers.
use super::{Result, C, F};
use ndarray::ArrayView2;
use plotters::prelude::*;
use serde::Deserialize;
use std::path::Path;

#[derive(Clone, Copy, Deserialize, Default)]
#[serde(rename_all = "lowercase")]
pub enum Scale {
    #[default]
    Linear,
    Log,
    Both,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NormSettings {
    #[serde(default = "enabled")]
    pub save_data: bool,
    #[serde(default = "enabled")]
    pub save_plot: bool,
    #[serde(default = "log_scale")]
    pub plot_scale: Scale,
}

fn enabled() -> bool {
    true
}
fn log_scale() -> Scale {
    Scale::Log
}

pub fn norm_sq(psi: &[C], dv: f64) -> f64 {
    dv * psi
        .iter()
        .map(|z| (z.re as f64).powi(2) + (z.im as f64).powi(2))
        .sum::<f64>()
}

// Both diagnostics include the initial sample. Survival retains its legacy time axis.
pub fn times(t0: F, t: &[F]) -> (Vec<f64>, Vec<f64>) {
    let time: Vec<_> = std::iter::once(t0)
        .chain(t.iter().copied())
        .map(f64::from)
        .collect();
    let fs = time.iter().map(|s| s * 0.024188843265857).collect();
    (time, fs)
}

pub fn save_norm(
    cfg: &NormSettings,
    out: &Path,
    time: &[f64],
    fs: &[f64],
    n: &[f64],
) -> Result<()> {
    if cfg.save_data {
        let f = hdf5::File::create_excl(out.join("norm_sq.hdf5"))?;
        for (name, data) in [("time", time), ("time_fs", fs), ("norm_sq", n)] {
            f.new_dataset_builder().with_data(data).create(name)?;
        }
        f.flush()?;
    }
    if cfg.save_plot {
        let p = ArrayView2::from_shape((n.len(), 1), n)?;
        cfg.plot_scale.draw(
            out,
            "norm_sq",
            "Squared norm in the full box",
            fs,
            p,
            &["N(t)".into()],
            &[0],
        )?;
    }
    Ok(())
}

impl Scale {
    pub fn draw(
        self,
        out: &Path,
        stem: &str,
        title: &str,
        x: &[f64],
        p: ArrayView2<f64>,
        labels: &[String],
        ids: &[usize],
    ) -> Result<()> {
        for log in [false, true] {
            if matches!((self, log), (Self::Linear, true) | (Self::Log, false)) {
                continue;
            }
            let suffix = if log { "_log" } else { "" };
            let path = out.join(format!("{stem}{suffix}.png"));
            plot(&path, title, x, p, labels, ids, log)?;
        }
        Ok(())
    }
}

fn plot(
    path: &Path,
    title: &str,
    x: &[f64],
    p: ArrayView2<f64>,
    labels: &[String],
    ids: &[usize],
    log: bool,
) -> Result<()> {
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
    let (main, _) = root.split_horizontally(1030);
    // Plot log10(y) with tick labels in the original units. This also resolves N close to 1.
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &j in ids {
        for &v in p.column(j) {
            if log && v <= 0. {
                continue;
            }
            let y = if log { v.log10() } else { v };
            lo = lo.min(y);
            hi = hi.max(y);
        }
    }
    let empty = !lo.is_finite();
    let range = if log {
        if empty {
            -1.0..0.0
        } else {
            let pad = ((hi - lo) * 0.05).max(1e-8);
            (lo - pad)..(hi + pad)
        }
    } else {
        0.0..1.06 * hi.max(1e-18)
    };
    let span = range.end - range.start;
    let tick = |v: &f64| {
        let y = if log { 10f64.powf(*v) } else { *v };
        if log && span > 3. {
            format!("{y:.1e}")
        } else if log && span < 1e-4 {
            format!("{y:.9e}")
        } else if log || hi < 0.001 {
            format!("{y:.5e}")
        } else {
            format!("{y:.4}")
        }
    };
    let mut chart = ChartBuilder::on(&main)
        .margin(25)
        .caption(title, ("sans-serif", 32))
        .x_label_area_size(60)
        .y_label_area_size(190)
        .build_cartesian_2d(x[0]..x[x.len() - 1], range)?;
    chart
        .configure_mesh()
        .x_desc("Time (fs)")
        .y_desc(if log {
            "Probability (log scale)"
        } else {
            "Probability"
        })
        .label_style(("sans-serif", 18))
        .axis_desc_style(("sans-serif", 22))
        .y_label_formatter(&tick)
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
        // Leave gaps at exact zeros on a log axis. Never change HDF5 values.
        let mut start = 0;
        for end in 0..=x.len() {
            if end < x.len() && (!log || p[[end, j]] > 0.) {
                continue;
            }
            let point = |i: usize| {
                let v = p[[i, j]];
                (x[i], if log { v.log10() } else { v })
            };
            if end == start + 1 {
                chart.draw_series(std::iter::once(Circle::new(
                    point(start),
                    3,
                    color.filled(),
                )))?;
            } else if end > start {
                chart.draw_series(LineSeries::new(
                    (start..end).map(point),
                    color.stroke_width(3),
                ))?;
            }
            start = end + 1;
        }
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
    if empty {
        root.draw(&Text::new(
            "No positive values",
            (420, 320),
            ("sans-serif", 22).into_font(),
        ))?;
    }
    root.present()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn norm_uses_both_components_and_volume() {
        let psi = [C::new(0.5, 0.5), C::new(0., 1.)];
        assert_eq!(norm_sq(&psi, 0.25), 0.375);
    }

    #[test]
    fn initial_time_is_included_and_log_is_default_for_norm() {
        let (au, fs) = times(2., &[3., 4.]);
        assert_eq!(au, vec![2., 3., 4.]);
        assert_eq!(fs[0], 2. * 0.024188843265857);
        let cfg: NormSettings = toml::from_str("").unwrap();
        assert!(cfg.save_data && cfg.save_plot && matches!(cfg.plot_scale, Scale::Log));
    }
}
