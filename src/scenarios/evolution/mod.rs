//! Shared real-time driver. Each executable supplies concrete RSSFM types and a gauge.
use crate::{Solver, Space, Wave, D};
use ndarray::{ArrayD, IxDyn};
use rssfm::{
    common::{particle::Particle, tspace::Tspace},
    traits::ssfm::{GaugedEvolutionSSFM, SSFM},
    C, F,
};
use std::{fs, io::Write, path::Path, time::Instant};

#[path = "../analytic.rs"]
mod analytic;
mod cache;
mod channels;
mod cn;
#[allow(dead_code)]
#[path = "../config.rs"]
mod config;
mod hamiltonian;
mod input;
#[allow(dead_code)]
#[path = "../manifest.rs"]
mod manifest;
mod measurements;
mod output;
mod pair;
mod populations;
mod projections;
use input::Input;
use measurements::Measurements;

pub type Result<T> = std::result::Result<T, Box<dyn std::error::Error>>;
type AtomicFn = Box<dyn Fn([F; D]) -> F + Send + Sync>;
type AbsFn = Box<dyn Fn([F; D]) -> C + Send + Sync>;

pub struct Job {
    input: Input,
    raw: String,
    space: Space,
    pub particles: Vec<Particle>,
    time: Tspace,
}

fn volume(x: &Space) -> f64 {
    x.dx.iter().map(|&dx| dx as f64).product()
}

pub fn run(start: impl FnOnce(Job, Space, ArrayD<C>) -> Result<()>) -> Result<()> {
    use clap::{Arg, ArgAction, Command};
    let args = Command::new(env!("CARGO_BIN_NAME"))
        .about("Real-time SSFM or Crank-Nicolson in the length gauge")
        .arg(
            Arg::new("config")
                .long("config")
                .required(true)
                .value_name("FILE.toml"),
        )
        .arg(
            Arg::new("output")
                .long("output")
                .value_name("DIRECTORY")
                .help("Override output.directory"),
        )
        .arg(
            Arg::new("parse-only")
                .long("parse-only")
                .action(ArgAction::SetTrue)
                .help("Check settings without opening initial state or writing output"),
        )
        .get_matches();
    let raw = fs::read_to_string(args.get_one::<String>("config").unwrap())?;
    let mut input = toml::from_str::<Input>(&raw)?;
    if let Some(dir) = args.get_one::<String>("output") {
        input.output.directory.clone_from(dir);
    }
    let job = input.job(raw)?;
    if args.get_flag("parse-only") {
        match job.particles[0].dim {
            1 => {
                job.field::<1>()?;
            }
            2 => {
                job.field::<2>()?;
            }
            3 => {
                job.field::<3>()?;
            }
            _ => unreachable!(),
        }
        let plan = cache::Plan::select(&job)?;
        if job.input.solver == input::Method::CrankNicolson {
            println!("solver=crank_nicolson boundary=dirichlet");
        }
        let wave_bytes = job.space.n.iter().product::<usize>() * std::mem::size_of::<C>();
        println!(
            "phase_cache={} phase_table_bytes={} wave_bytes={wave_bytes}",
            plan.name(),
            plan.table_bytes(&job)
        );
        Measurements::new(&job, None)?;
        println!(
            "run{D}d: {:?}, n={:?}, nt={}, dt={}, n_steps={}",
            job.particles, job.space.n, job.time.nt, job.time.dt, job.time.n_steps
        );
        return Ok(());
    }
    let dir = Path::new(&job.input.output.directory);
    if dir.join("output.log").try_exists()? || dir.join("manifest.txt").try_exists()? {
        return Err(format!(
            "results already exist in {}. Choose --output NEW_DIRECTORY",
            dir.display()
        )
        .into());
    }
    let psi = job.input.initial_wave(&job.space)?;
    let space = job.space.clone();
    start(job, space, psi)
}

impl Job {
    pub fn evolve<G>(&self, wave: Wave, gauge: G) -> Result<()>
    where
        G: GaugedEvolutionSSFM<D, AtomicFn, AbsFn, WF = Wave>,
    {
        if self.input.solver == input::Method::CrankNicolson {
            return match self.particles[0].dim {
                1 => self.evolve_cn::<1>(wave),
                2 => self.evolve_cn::<2>(wave),
                3 => self.evolve_cn::<3>(wave),
                _ => unreachable!(),
            };
        }
        let plan = cache::Plan::select(self)?;
        let mode = plan.name();
        if matches!(plan, cache::Plan::Direct) {
            return self.propagate(
                wave,
                gauge,
                self.potential(false)?,
                self.absorbing()?,
                mode,
                0,
            );
        }
        let expected = plan.table_bytes(self);
        let cached = cache::PhaseCache::new(self, &wave, plan)?;
        let bytes = cached.bytes();
        debug_assert_eq!(expected, bytes);
        // The cached gauge already includes both potentials.
        self.propagate(
            wave,
            cached,
            Box::new(|_| 0.),
            Box::new(|_| C::default()),
            mode,
            bytes,
        )
    }

    fn propagate<G>(
        &self,
        wave: Wave,
        gauge: G,
        atomic: AtomicFn,
        absorber: AbsFn,
        mode: &str,
        bytes: usize,
    ) -> Result<()>
    where
        G: GaugedEvolutionSSFM<D, AtomicFn, AbsFn, WF = Wave>,
    {
        let mut solver = Solver::new(&self.particles, &gauge, &wave.x, atomic, absorber);
        self.integrate(wave, mode, bytes, |w, t, callback| {
            solver.time_step_evol(w, t, callback);
            Ok(())
        })
    }

    fn integrate(
        &self,
        mut wave: Wave,
        mode: &str,
        bytes: usize,
        mut step: impl FnMut(
            &mut Wave,
            &mut Tspace,
            Option<&mut dyn FnMut(&Wave, &Tspace)>,
        ) -> Result<()>,
    ) -> Result<()> {
        let mut obs = Measurements::new(self, Some(&wave))?;
        let mut t = self.time.clone();
        let o = &self.input.output;
        let out = Path::new(&o.directory);
        fs::create_dir_all(out)?;
        let mut log = fs::File::create_new(out.join("output.log"))?;
        let method = if self.input.solver == input::Method::CrankNicolson {
            "crank_nicolson"
        } else {
            "ssfm"
        };
        let summary = format!("phase_cache={mode} phase_table_bytes={bytes} solver={method}");
        println!("{summary}");
        writeln!(log, "{summary}")?;
        let started = Instant::now();
        let times: Vec<F> = (1..=t.nt).map(|k| t.t0 + k as F * t.t_step()).collect();
        if o.save_time_series_grid {
            let path = out.join("time_evol");
            fs::create_dir_all(&path)?;
            ndarray_npy::write_npy(path.join("t.npy"), &ndarray::ArrayView1::from(&times))?;
            for i in 0..D {
                ndarray_npy::write_npy(path.join(format!("x{i}.npy")), &wave.x.grid[i])?;
                ndarray_npy::write_npy(path.join(format!("p{i}.npy")), &wave.p.grid[i])?;
            }
        }
        for (i, &time) in times.iter().enumerate() {
            let begin = Instant::now();
            let snapshot = i % o.stride == 0 && (o.save_wavefunctions_hdf5 || o.save_plots_png);
            if snapshot && o.momentum {
                let mut status = Ok(());
                step(
                    &mut wave,
                    &mut t,
                    Some(&mut |w, _| {
                        status = output::snapshot(o, w, i, time, true);
                    }),
                )?;
                status?;
            } else {
                step(&mut wave, &mut t, None)?;
            }
            t.current = time;
            if snapshot && o.position {
                output::snapshot(o, &wave, i, time, false)?;
            }
            let prob = obs.add(&wave)?;
            if !prob.is_finite() {
                return Err(format!("non-finite probability at step {i}").into());
            }
            let line = format!(
                "STEP {}/{} t={time} norm={} prob_in_box={prob} elapsed={:.4}s",
                i + 1,
                t.nt,
                prob.sqrt(),
                begin.elapsed().as_secs_f32()
            );
            println!("{line}");
            writeln!(log, "{line}")?;
        }
        if o.save_final_hdf5 {
            output::wave(&out.join("final.hdf5"), &wave, t.current, false)?;
        }
        obs.finish(self, &times)?;
        writeln!(log, "total_time={:.4}s", started.elapsed().as_secs_f32())?;
        let mut file = fs::File::create_new(out.join("manifest.txt"))?;
        writeln!(file,"{}\n[reproducibility]\nbinary = {:?}\noutput_directory = {:?}\ngit_head = {:?}\ngit_status = {:?}\nwritten_at_unix = {}",
            self.raw,env!("CARGO_BIN_NAME"),o.directory,manifest::git_head().unwrap_or_default(),manifest::git_status(),
            std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH)?.as_secs())?;
        Ok(())
    }
}
