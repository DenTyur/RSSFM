//! Real-time SSFM in 2 configuration-space dimension(s).
mod evolution;
use evolution::{Job, Result};
use rssfm::dim2::gauge::LenthGauge2D;
use rssfm::dim2::{
    space::Xspace2D as Space, ssfm::SSFM2D as Solver, wave_function::WaveFunction2D as Wave,
};

const D: usize = 2;

fn main() -> Result<()> {
    evolution::run(|job: Job, x: Space, psi| {
        let wave = Wave::new(psi.into_dimensionality()?, x);
        if job.particles.len() == 2 {
            let field = job.field::<1>()?;
            return job.evolve(wave, rssfm::dim1::gauge::LenthGauge1D::new(&field));
        }
        let field = job.field::<2>()?;
        job.evolve(wave, LenthGauge2D::new(&field))
    })
}
