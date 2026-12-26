//! Length gauge for the run*d drivers. The original SSFM controls FFTs,
//! sampling times, end half-steps and the momentum callback.
use super::{input::CacheMode, pair::PairPotential, *};
use rayon::prelude::*;
use rssfm::{
    config::I, potentials::absorbing_potentials::absorbing_potential_1d_asim, traits::field::Field,
};
use std::cell::RefCell;

pub(super) enum Plan {
    Direct,
    Single,
    Pair(PairPotential),
}

impl Plan {
    pub fn select(job: &Job) -> Result<Self> {
        // Validate names, arities and parameters without allocating the grid.
        drop(job.potential(true)?);
        drop(job.absorbing()?);
        if job.input.phase_cache == CacheMode::Direct
            || job.input.solver == input::Method::CrankNicolson
        {
            return Ok(Self::Direct);
        }
        if job.particles.len() == 1 {
            return Ok(Self::Single);
        }
        let d = D / 2;
        let dx = job.space.dx;
        let reason = if dx[..d] != dx[d..] {
            "unequal grid spacings for corresponding coordinates"
        } else if job
            .input
            .absorber
            .as_ref()
            .is_some_and(|a| !a.model.ends_with("_asim"))
        {
            "joint radial absorber"
        } else if let Some(pair) = PairPotential::from_job(job)? {
            return Ok(Self::Pair(pair));
        } else {
            "potential not recognized as U1(r1) + U2(r2) + W(r2-r1)"
        };
        if job.input.phase_cache == CacheMode::Cached {
            return Err(format!("phase_cache=cached: {reason}").into());
        }
        Ok(Self::Direct)
    }
    // Payload sizes, excluding temporary allocations, FFT and measurements.
    pub fn table_bytes(&self, job: &Job) -> usize {
        let n = job.space.n;
        let points: usize = match self {
            Self::Direct => return 0,
            Self::Single => n.iter().product(),
            Self::Pair(_) => (0..3)
                .map(|p| pair_shape(&n, p).iter().product::<usize>())
                .sum(),
        };
        let axes = n.iter().sum::<usize>();
        let axis_tables = if pulsed(job) { 2 } else { 1 };
        (2 * points + axis_tables * axes) * std::mem::size_of::<C>()
    }

    pub fn name(&self) -> &'static str {
        match self {
            Self::Direct => "direct",
            Self::Single => "single",
            Self::Pair(_) => "pair",
        }
    }
}

struct Phases {
    half: Vec<C>,
    full: Vec<C>,
}
impl Phases {
    fn new(n: usize, dt: F, mut energy: impl FnMut(usize) -> Result<C>) -> Result<Self> {
        let mut half = Vec::with_capacity(n);
        let mut full = Vec::with_capacity(n);
        for k in 0..n {
            let v = energy(k)?;
            if !v.is_finite() {
                return Err(format!("nonfinite potential at index {k}").into());
            }
            half.push((-I * (0.5 * dt) * v).exp());
            full.push((-I * dt * v).exp());
        }
        Ok(Self { half, full })
    }
    fn get(&self, half: bool) -> &[C] {
        if half {
            &self.half
        } else {
            &self.full
        }
    }
    fn len(&self) -> usize {
        self.half.len() + self.full.len()
    }
}

struct PairFactors {
    first: Phases,
    second: Phases,
    difference: Phases,
}

fn index<const N: usize>(mut k: usize, n: &[usize; N]) -> [usize; N] {
    let mut idx = [0; N];
    for i in (0..N).rev() {
        idx[i] = k % n[i];
        k /= n[i];
    }
    idx
}

fn pair_shape(n: &[usize; D], part: usize) -> [usize; D] {
    let d = D / 2;
    let mut shape = [1; D];
    for i in 0..d {
        shape[i] = if part == 2 {
            n[i] + n[i + d] - 1
        } else {
            n[i + part * d]
        };
    }
    shape
}

fn pulsed(job: &Job) -> bool {
    job.input
        .field
        .as_ref()
        .is_some_and(|p| p.pulse_shape != "ConstantField1D")
}

impl PairFactors {
    fn new(job: &Job, potential: PairPotential, constant: Option<&AxisField>) -> Result<Self> {
        let x = &job.space;
        let d = D / 2;
        let mut ctx = analytic::context(&job.input.parameters()?)?;
        let mut cap = [None; D];
        if let Some(a) = &job.input.absorber {
            let alpha = job.input.val(&a.alpha)?;
            for (dst, b) in cap.iter_mut().zip(&a.region) {
                *dst = Some(([job.input.val(&b[0])?, job.input.val(&b[1])?], alpha));
            }
        }
        let mut table = |part: usize| {
            let shape = pair_shape(&x.n, part);
            Phases::new(shape.iter().product(), job.time.dt, |k| {
                let idx = index(k, &shape);
                let mut r = [0.; D];
                let mut external = C::default();
                for i in 0..d {
                    if part == 2 {
                        // k_i = j_i - i_i + n_first_i - 1. Origins may differ.
                        r[i] = x.x0[d + i] as f64 - x.x0[i] as f64
                            + (idx[i] as f64 - (x.n[i] - 1) as f64) * x.dx[i] as f64;
                    } else {
                        let j = i + part * d;
                        let v = x.grid[j][idx[i]];
                        r[i] = if job.input.atomic.expression.is_some() {
                            x.x0[j] as f64 + idx[i] as f64 * x.dx[j] as f64
                        } else {
                            v as f64
                        };
                        if let Some(field) = constant {
                            external += field(j, v, job.time.t0);
                        }
                        if let Some((b, alpha)) = cap[j] {
                            external += absorbing_potential_1d_asim([v], b, alpha);
                        }
                    }
                }
                Ok(potential.value(part, &r[..d], &mut ctx)? + external)
            })
        };
        Ok(Self {
            first: table(0)?,
            second: table(1)?,
            difference: table(2)?,
        })
    }
}

enum Position {
    Single(Phases),
    Pair(PairFactors),
}

type Axes = [Vec<C>; D];
type AxisField = Box<dyn Fn(usize, F, F) -> F>;

// All current Drive variants are additive in the axes and vanish at x=0.
fn axis_field<const N: usize>(job: &Job) -> Result<AxisField> {
    let drive = job.field::<N>()?;
    let charges: [F; D] = std::array::from_fn(|i| job.particles[i / N].charge);
    Ok(Box::new(move |i, x, t| {
        let mut point = [0.; N];
        point[i % N] = x;
        charges[i] * drive.scalar_potential(point, t)
    }))
}

pub(super) struct PhaseCache {
    dt: F,
    kinetic: Axes,
    position: Position,
    field: Option<AxisField>,
    scratch: RefCell<Axes>,
}

impl PhaseCache {
    pub fn new(job: &Job, wave: &Wave, plan: Plan) -> Result<Self> {
        let dt = job.time.dt;
        let x = &wave.x;
        let kinetic = std::array::from_fn(|i| {
            let m = job.particles[i / job.particles[0].dim].mass;
            wave.p.grid[i]
                .iter()
                .map(|&p| (-I * dt * (0.5 / m * p * p)).exp())
                .collect()
        });
        let mut field = if job.input.field.is_none() {
            None
        } else {
            Some(match job.particles[0].dim {
                1 => axis_field::<1>(job)?,
                2 => axis_field::<2>(job)?,
                3 => axis_field::<3>(job)?,
                _ => unreachable!(),
            })
        };
        // A DC field needs no per-step work, even in one dimension.
        let constant = if pulsed(job) { None } else { field.take() };
        let position = match plan {
            Plan::Single => {
                let v = job.potential(false)?;
                let cap = job.absorbing()?;
                Position::Single(Phases::new(wave.psi.len(), dt, |k| {
                    let idx = index(k, &x.n);
                    let point = std::array::from_fn(|i| x.grid[i][idx[i]]);
                    let dc = constant
                        .as_ref()
                        .map_or(0., |f| f(0, point[0], job.time.t0));
                    Ok(v(point) + cap(point) + dc)
                })?)
            }
            Plan::Pair(p) => Position::Pair(PairFactors::new(job, p, constant.as_ref())?),
            Plan::Direct => unreachable!(),
        };
        let scratch = RefCell::new(std::array::from_fn(|i| {
            if field.is_some() {
                vec![C::default(); x.n[i]]
            } else {
                Vec::new()
            }
        }));
        Ok(Self {
            dt,
            kinetic,
            position,
            field,
            scratch,
        })
    }

    pub fn bytes(&self) -> usize {
        let size = match &self.position {
            Position::Single(p) => p.len(),
            Position::Pair(p) => p.first.len() + p.second.len() + p.difference.len(),
        };
        (size
            + self
                .kinetic
                .iter()
                .chain(self.scratch.borrow().iter())
                .map(Vec::len)
                .sum::<usize>())
            * std::mem::size_of::<C>()
    }

    fn coordinate(&self, w: &mut Wave, t: F, half: bool) {
        let mut scratch = self.scratch.borrow_mut();
        let axes = self.field.as_ref().map(|field| {
            let h = if half { self.dt * 0.5 } else { self.dt };
            for (a, row) in scratch.iter_mut().enumerate() {
                for (z, &x) in row.iter_mut().zip(&w.x.grid[a]) {
                    *z = (-I * h * field(a, x, t)).exp();
                }
            }
            &*scratch
        });
        apply(w, axes, Some((&self.position, half)));
    }
}

// One contiguous row per work item. Compute all offsets except the last
// coordinate once per row. No 4D intermediates, including in the Rayon loop.
fn apply(w: &mut Wave, axes: Option<&Axes>, position: Option<(&Position, bool)>) {
    let n = w.x.n;
    let last = D - 1;
    let width = n[last];
    let psi = w
        .psi
        .as_slice_mut()
        .expect("run*d requires a row-major wave");
    let row = |(k, values): (usize, &mut [C])| {
        let idx = index(k * width, &n);
        let mut prefix = C::new(1., 0.);
        if let Some(a) = axes {
            for i in 0..last {
                prefix *= a[i][idx[i]];
            }
        }
        let mut factors = None;
        let mut interaction = None;
        match position {
            Some((Position::Single(p), half)) => {
                factors = Some(&p.get(half)[k * width..(k + 1) * width])
            }
            Some((Position::Pair(p), half)) => {
                let d = D / 2;
                let mut first = 0;
                let mut second = 0;
                let mut delta = 0;
                for i in 0..d {
                    first = first * n[i] + idx[i];
                    second = second * n[i + d] + idx[i + d];
                    delta = delta * (n[i] + n[i + d] - 1) + (n[i] - 1 - idx[i]) + idx[i + d];
                }
                prefix *= p.first.get(half)[first];
                factors = Some(&p.second.get(half)[second..second + width]);
                interaction = Some(&p.difference.get(half)[delta..delta + width]);
            }
            None => {}
        }
        for (j, v) in values.iter_mut().enumerate() {
            let mut f = prefix;
            if let Some(a) = axes {
                f *= a[last][j];
            }
            if let Some(p) = factors {
                f *= p[j];
            }
            if let Some(p) = interaction {
                f *= p[j];
            }
            *v *= f;
        }
    };
    if D == 1 || psi.len() < 4096 {
        psi.chunks_mut(width).enumerate().for_each(row);
    } else {
        psi.par_chunks_mut(width).enumerate().for_each(row);
    }
}

impl GaugedEvolutionSSFM<D, AtomicFn, AbsFn> for PhaseCache {
    type WF = Wave;
    fn x_evol_half(&self, _: &[Particle], w: &mut Wave, t: F, dt: F, _: &AtomicFn, _: &AbsFn) {
        debug_assert_eq!(dt, self.dt);
        self.coordinate(w, t, true);
    }
    fn x_evol(&self, _: &[Particle], w: &mut Wave, t: F, dt: F, _: &AtomicFn, _: &AbsFn) {
        debug_assert_eq!(dt, self.dt);
        self.coordinate(w, t, false);
    }
    fn p_evol(&self, _: &[Particle], w: &mut Wave, _: F, dt: F) {
        debug_assert_eq!(dt, self.dt);
        apply(w, Some(&self.kinetic), None);
    }
}
