//! Real-time SSFM or Crank–Nicolson in 3 configuration-space dimension(s).
mod evolution;
use rssfm::crank_nicolson::dim3::CrankNicolson3D as CN;
use rssfm::dim3::fft_maker::FftMaker3D as Fft;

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
