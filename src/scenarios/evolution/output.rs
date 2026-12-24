use super::*;
use ndarray::Array1;
use plotters::prelude::*;
use std::path::Path;

pub fn wave(path: &Path, w: &Wave, time: F, momentum: bool) -> Result<()> {
    use hdf5::types::VarLenUnicode;
    use std::str::FromStr;
    let file = hdf5::File::create_excl(path)?;
    let data = file.create_group("WaveFunction")?;
    for (key, value) in [
        (
            "representation",
            if momentum { "Momentum" } else { "Position" },
        ),
        (
            "stage",
            if momentum {
                "after kinetic step, before final potential half-step"
            } else {
                "end of block"
            },
        ),
    ] {
        data.new_attr::<VarLenUnicode>()
            .create(key)?
            .write_scalar(&VarLenUnicode::from_str(value)?)?;
    }
    data.new_attr::<F>().create("time")?.write_scalar(&time)?;
    data.new_dataset_builder()
        .with_data(&w.psi.mapv(|z| z.re))
        .create("psi_re")?;
    data.new_dataset_builder()
        .with_data(&w.psi.mapv(|z| z.im))
        .create("psi_im")?;
    for (name, key, axes, steps) in [
        ("Xspace", "x", &w.x.grid, w.x.dx),
        ("Pspace", "p", &w.p.grid, w.p.dp),
    ] {
        let g = file.create_group(name)?;
        g.new_attr_builder()
            .with_data(&w.x.n.map(|n| n as u64))
            .create("n")?;
        g.new_attr_builder()
            .with_data(&steps)
            .create(format!("d{key}").as_str())?;
        g.new_attr::<u64>()
            .create("dim")?
            .write_scalar(&(D as u64))?;
        g.new_attr::<u64>()
            .create("n_total")?
            .write_scalar(&(w.psi.len() as u64))?;
        let first: Vec<_> = axes.iter().map(|a| a[0]).collect();
        let last: Vec<_> = axes.iter().map(|a| a[a.len() - 1]).collect();
        let end: Vec<_> = (0..D)
            .map(|i| {
                if key == "p" {
                    -first[i]
                } else {
                    first[i] + steps[i] * w.x.n[i] as F
                }
            })
            .collect();
        for (suffix, values) in [("min", first), ("max", last), ("end_exclusive", end)] {
            g.new_attr_builder()
                .with_data(&values)
                .create(format!("{key}_{suffix}").as_str())?;
        }
        for (j, a) in axes.iter().enumerate() {
            g.new_dataset_builder()
                .with_data(a)
                .create(format!("{key}{j}").as_str())?;
        }
    }
    file.flush()?;
    Ok(())
}

pub fn snapshot(o: &input::Output, w: &Wave, i: usize, time: F, momentum: bool) -> Result<()> {
    let tag = if momentum { "psi_p" } else { "psi_x" };
    let base = Path::new(&o.directory);
    let rel = format!("time_evol/{tag}");
    if o.save_wavefunctions_hdf5 {
        let dir = base.join(&rel);
        fs::create_dir_all(&dir)?;
        wave(&dir.join(format!("{tag}_{i}.hdf5")), w, time, momentum)?;
    }
    if o.save_plots_png {
        let dir = base.join("imgs").join(&rel);
        fs::create_dir_all(&dir)?;
        let axes = if momentum { &w.p.grid } else { &w.x.grid };
        density(
            &dir.join(format!("{tag}_{i}.png")),
            axes,
            w.psi.view().into_dyn(),
            momentum,
        )?;
    }
    Ok(())
}

pub fn lines(path: &Path, title: &str, x: &[F], ys: &[Vec<F>]) -> Result<()> {
    curves(path, title, x, ys, None)
}

pub fn curves(
    path: &Path,
    title: &str,
    x: &[F],
    ys: &[Vec<F>],
    labels: Option<&[F]>,
) -> Result<()> {
    let root = BitMapBackend::new(path, (960, 640)).into_drawing_area();
    root.fill(&WHITE)?;
    let max = ys.iter().flatten().copied().fold(0., F::max).max(1e-20);
    let min = ys.iter().flatten().copied().fold(0., F::min);
    let mut chart = ChartBuilder::on(&root)
        .margin(20)
        .caption(title, ("sans-serif", 24))
        .x_label_area_size(44)
        .y_label_area_size(86)
        .build_cartesian_2d(
            x[0]..if x.len() > 1 {
                x[x.len() - 1]
            } else {
                x[0] + 1.
            },
            min * 1.05..max * 1.05,
        )?;
    chart
        .configure_mesh()
        .y_label_formatter(&|v| format!("{v:.2e}"))
        .draw()?;
    for (i, y) in ys.iter().enumerate() {
        let pairs = x.iter().zip(y).map(|(&a, &b)| (a, b));
        let annotation = if x.len() == 1 {
            chart.draw_series(pairs.map(|p| Circle::new(p, 3, Palette99::pick(i).filled())))?
        } else {
            chart.draw_series(LineSeries::new(pairs, Palette99::pick(i).stroke_width(2)))?
        };
        if let Some(labels) = labels {
            annotation
                .label(labels[i].to_string())
                .legend(move |(x, y)| {
                    PathElement::new([(x, y), (x + 18, y)], Palette99::pick(i).stroke_width(2))
                });
        }
    }
    if labels.is_some() {
        chart
            .configure_series_labels()
            .background_style(WHITE.mix(0.82))
            .border_style(BLACK)
            .draw()?;
    }
    root.present()?;
    Ok(())
}

// In D>2 integrate over transverse coordinates. For 4D show (x1,x2).
fn density(
    path: &Path,
    axes: &[Array1<F>],
    psi: ndarray::ArrayViewD<C>,
    momentum: bool,
) -> Result<()> {
    let a = if momentum { "p" } else { "x" };
    if axes.len() == 1 {
        return lines(
            path,
            &format!("|psi({a})|^2"),
            axes[0].as_slice().unwrap(),
            &[psi.iter().map(|z| z.norm_sqr()).collect()],
        );
    }
    let (u, v) = match axes.len() {
        4 => (0, 2),
        3 => (0, 2),
        _ => (0, 1),
    };
    let (x, y) = (&axes[u], &axes[v]);
    let mut rho = ndarray::Array2::<F>::zeros((x.len(), y.len()));
    let dv: F = axes
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != u && *i != v)
        .map(|(_, a)| a[1] - a[0])
        .product();
    for (ix, z) in psi.indexed_iter() {
        rho[(ix[u], ix[v])] += z.norm_sqr() * dv;
    }
    let max = rho.iter().copied().fold(0., F::max).max(1e-30);
    let root = BitMapBackend::new(path, (800, 750)).into_drawing_area();
    root.fill(&WHITE)?;
    let dx = x[1] - x[0];
    let dy = y[1] - y[0];
    let mut chart = ChartBuilder::on(&root)
        .margin(20)
        .caption("Density (log scale, 8 decades)", ("sans-serif", 22))
        .x_label_area_size(54)
        .y_label_area_size(64)
        .build_cartesian_2d(x[0]..x[x.len() - 1] + dx, y[0]..y[y.len() - 1] + dy)?;
    chart
        .configure_mesh()
        .x_desc(format!("{a}{u}"))
        .y_desc(format!("{a}{v}"))
        .draw()?;
    chart.draw_series(rho.indexed_iter().map(|((i, j), &p)| {
        let level = 1. + (p / max).max(1e-8).log10() as f64 / 8.;
        Rectangle::new(
            [(x[i], y[j]), (x[i] + dx, y[j] + dy)],
            HSLColor(0.69 - 0.64 * level, 0.82, 0.09 + 0.52 * level).filled(),
        )
    }))?;
    root.present()?;
    Ok(())
}
