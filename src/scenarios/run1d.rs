//! Real-time SSFM in 1 configuration-space dimension(s).
mod evolution;
use evolution::{Job, Result};
use rssfm::dim1::gauge::LenthGauge1D;
use rssfm::dim1::{
    space::Xspace1D as Space, ssfm::SSFM1D as Solver, wave_function::WaveFunction1D as Wave,
};

const D: usize = 1;

fn main() -> Result<()> {
    evolution::run(|job: Job, x: Space, psi| {
        let wave = Wave::new(psi.into_dimensionality()?, x);
        let field = job.field::<1>()?;
        job.evolve(wave, LenthGauge1D::new(&field))
    })
}
