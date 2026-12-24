//! Real-time SSFM in 3 configuration-space dimension(s).
mod evolution;
use evolution::{Job, Result};
use rssfm::dim3::gauge::LenthGauge3D;
use rssfm::dim3::{
    space::Xspace3D as Space, ssfm::SSFM3D as Solver, wave_function::WaveFunction3D as Wave,
};

const D: usize = 3;

fn main() -> Result<()> {
    evolution::run(|job: Job, x: Space, psi| {
        let wave = Wave::new(psi.into_dimensionality()?, &x);
        let field = job.field::<3>()?;
        job.evolve(wave, LenthGauge3D::new(&field))
    })
}
