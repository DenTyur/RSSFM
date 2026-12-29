//! Optional run2d measurement. No wavefunction snapshots are needed.
use super::*;
use ndarray::{Array2, ArrayView2};
use rssfm::{
    ionization_channels::{Channels, Ion},
    potentials::absorbing_potentials::absorbing_potential_1d_asim,
    traits::field::Field,
};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    method: String,
    #[serde(default = "yes")]
    save_data: bool,
    #[serde(default)]
    save_plot: bool,
    #[serde(default)]
    plot_scale: populations::Scale,
    #[serde(default)]
    save_ionic_populations: bool,
}

fn yes() -> bool {
    true
}

pub struct Series {
    pub data: Channels,
    pulse_blocks: usize,
    bounds: [F; 2],
    alpha: F,
}

impl Series {
    pub fn new(job: &Job, wave: Option<&Wave>) -> Result<Option<Self>> {
        let input = &job.input;
        let Some(cfg) = &input.channels else {
            if input.residual.is_some() {
                return Err("residual ion requires ionization channels".into());
            }
            return Ok(None);
        };
        if D != 2
            || job.particles.len() != 2
            || input.solver != input::Method::Ssfm
            || cfg.method != "adjoint"
        {
            return Err("adjoint channels require run2d with SSFM and two 1D particles".into());
        }
        let [a, b] = job.particles.as_slice() else {
            unreachable!()
        };
        let grid = &job.space;
        if a.mass != b.mass || a.charge != b.charge || grid.grid.first() != grid.grid.get(1) {
            return Err("adjoint channels need identical particles and grids".into());
        }
        if cfg.save_ionic_populations && !cfg.save_data {
            return Err("ionic populations require save_data".into());
        }
        let residual = input
            .residual
            .as_ref()
            .ok_or("missing [\"residual ion\"]")?;
        let (Some(expr), None) = (&residual.expression, &residual.model) else {
            return Err("provide a residual ion expression in x0".into());
        };
        let potential = analytic::sample(
            expr,
            &input.parameters_for(residual)?,
            &[grid.n[0]],
            &[grid.x0[0]],
            &[grid.dx[0]],
            |v| v,
        )?
        .into_raw_vec();
        let cap = input
            .absorber
            .as_ref()
            .ok_or("adjoint channels require a CAP")?;
        if cap.model != "absorbing_potential_2d_asim" || cap.region.len() != 2 {
            return Err("use absorbing_potential_2d_asim with identical regions".into());
        }
        let bounds = [input.val(&cap.region[0][0])?, input.val(&cap.region[0][1])?];
        let alpha = input.val(&cap.alpha)?;
        if bounds[0] >= bounds[1] || alpha <= 0. || input.list(&cap.region[1])? != bounds {
            return Err("need equal CAP regions and positive alpha".into());
        }
        let x = &grid.grid[0];
        let absorber: Vec<_> = x
            .iter()
            .map(|&v| -absorbing_potential_1d_asim([v], bounds, alpha).im as f64)
            .collect();
        if !absorber.contains(&0.) || !absorber.iter().any(|&v| v > 0.) {
            return Err("CAP needs both active and free grid points".into());
        }
        let field = input
            .field
            .as_ref()
            .ok_or("adjoint channels require a unipolar pulse")?;
        if !matches!(
            field.pulse_shape.as_str(),
            "UnipolarPulse" | "UnipolarPulse1D" | "UnipolarPulse2e1d"
        ) {
            return Err("adjoint channels require a unipolar pulse".into());
        }
        let drive = job.field::<1>()?;
        let omega = input.val(field.omega.as_ref().ok_or("missing omega")?)?;
        let t = &job.time;
        let blocks = rssfm::config::PI / omega / t.t_step();
        if t.t0 != 0.
            || !blocks.is_finite()
            || blocks.round() < 1.
            || blocks.round() as usize > t.nt
            || (blocks - blocks.round()).abs() > (16. * F::EPSILON * blocks).min(0.001)
        {
            return Err("use t0=0 and end the pulse at a block boundary within the run (dt = PI/omega/pulse_blocks/n_steps)".into());
        }
        let pulse_blocks = blocks.round() as usize;
        let Some(wave) = wave else { return Ok(None) };
        if std::mem::size_of::<F>() == 4 {
            eprintln!("For small ionization yields use --features double-precision");
        }
        let ion = Ion {
            dx: grid.dx[0] as f64,
            mass: a.mass as f64,
            potential,
            absorber,
            dt: t.dt as f64,
            steps: t.n_steps,
            pulse_blocks,
        };
        let mut data = Channels::new(
            ion,
            |i, j| (a.charge * drive.scalar_potential([x[i]], j as F * t.dt)) as f64,
            cfg.save_ionic_populations,
        )?;
        let psi = wave.psi.as_slice().ok_or("non-contiguous wave")?;
        data.add(psi, populations::norm_sq(psi, volume(&wave.x)))?;
        Ok(Some(Self {
            data,
            pulse_blocks,
            bounds,
            alpha,
        }))
    }

    pub fn save(self, job: &Job, t: &[F], out: &Path) -> Result<()> {
        let cfg = job.input.channels.as_ref().unwrap();
        let (time, fs) = populations::times(job.time.t0, t);
        let d = self.data;
        let last = t.len();
        let m = d.energies.len();
        let p0 = d.norm[last] / d.norm[0];
        let tail = last - (last - self.pulse_blocks) / 4;
        println!(
            "adjoint P0={p0:.12e} P1={:.12e} P2={:.12e} P2_trapz={:.12e}",
            d.p1[last], d.p2[last], d.p2_trapz[last]
        );
        if cfg.save_data {
            let f = hdf5::File::create_excl(out.join("ionization_channels.hdf5"))?;
            let double: Vec<_> = d.flux.iter().zip(&d.single).map(|(f, s)| f - s).collect();
            for (name, values) in [
                ("time", &time),
                ("time_fs", &fs),
                ("norm_sq", &d.norm),
                ("flux_first", &d.flux),
                ("flux_single_final", &d.single),
                ("flux_double_final", &double),
                ("P1_final_cumulative", &d.p1),
                ("P2_final_cumulative", &d.p2),
                ("P2_trapz", &d.p2_trapz),
                ("balance_error", &d.balance),
                ("ionic_energies_ha", &d.energies),
            ] {
                f.new_dataset_builder().with_data(values).create(name)?;
            }
            if let Some(values) = &d.ionic {
                let populations = ArrayView2::from_shape((time.len(), m), values)?;
                f.new_dataset_builder()
                    .with_data(populations)
                    .create("ionic_final_cumulative")?;
            }
            f.new_attr::<hdf5::types::VarLenUnicode>()
                .create("method")?
                .write_scalar(&cfg.method.parse::<hdf5::types::VarLenUnicode>()?)?;
            for (key, value) in [
                ("P0_final", p0),
                ("P1_final", d.p1[last]),
                ("P2_final", d.p2[last]),
                ("P2_trapz_final", d.p2_trapz[last]),
                ("P2_last_quarter_post", d.p2[last] - d.p2[tail]),
                ("balance_error_final", d.balance[last]),
                ("pulse_duration_fs", fs[self.pulse_blocks]),
                ("dx", job.space.dx[0] as f64),
                ("dt", job.time.dt as f64),
                ("absorber_alpha", self.alpha as f64),
                ("absorber_left", self.bounds[0] as f64),
                ("absorber_right", self.bounds[1] as f64),
            ] {
                f.new_attr::<f64>().create(key)?.write_scalar(&value)?;
            }
            for (key, value) in [
                ("n_bound_states", m),
                ("n_steps", job.time.n_steps),
                ("pulse_blocks", self.pulse_blocks),
            ] {
                f.new_attr::<u64>()
                    .create(key)?
                    .write_scalar(&(value as u64))?;
            }
            f.flush()?;
        }
        if cfg.save_plot {
            let p = Array2::from_shape_fn(
                (time.len(), 2),
                |(i, j)| if j == 0 { d.p1[i] } else { d.p2[i] },
            );
            cfg.plot_scale.draw(
                out,
                "ionization_channels",
                "Final yields by time of first absorption",
                &fs,
                p.view(),
                &["P1 cumulative".into(), "P2 cumulative".into()],
                &[0, 1],
            )?;
        }
        Ok(())
    }
}
