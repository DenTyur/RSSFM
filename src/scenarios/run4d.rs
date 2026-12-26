//! Real-time SSFM or Crank–Nicolson in 4 configuration-space dimension(s).
mod evolution;
use rssfm::crank_nicolson::dim4::CrankNicolson4D as CN;
use rssfm::dim4::fft_maker::FftMaker4D as Fft;

use evolution::{Job, Result};
use rssfm::dim2::gauge::LenthGauge2D;
use rssfm::dim4::{
    space::Xspace4D as Space, ssfm::SSFM4D as Solver, wave_function::WaveFunction4D as Wave,
};

const D: usize = 4;

fn main() -> Result<()> {
    evolution::run(|job: Job, x: Space, psi| {
        let wave = Wave::new(psi.into_dimensionality()?, &x);
        let field = job.field::<2>()?;
        job.evolve(wave, LenthGauge2D::new(&field))
    })
}
