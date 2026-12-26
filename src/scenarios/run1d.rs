//! Real-time SSFM or Crank–Nicolson in 1 configuration-space dimension(s).
mod evolution;
use rssfm::dim1::fft_maker::FftMaker1D as Fft;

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

// Adapt the original scalar-potential interface and direct Thomas solver.
use rssfm::{
    common::tspace::Tspace,
    crank_nicolson::{dim1::propagator::CrankNicolson1D, ECSParams},
    C, F,
};
struct CN(CrankNicolson1D);
impl CN {
    fn with_axes(x: &Space, params: [ECSParams; 1], masses: [F; 1]) -> Self {
        let mut cn = CrankNicolson1D::new(x, params[0]);
        for array in [&mut cn.alpha, &mut cn.beta, &mut cn.gamma] {
            array.mapv_inplace(|v| v / masses[0]);
        }
        Self(cn)
    }
    fn configure(&mut self, _: f64, _: usize) {}
    fn propagate(
        &mut self,
        w: &mut Wave,
        t: &mut Tspace,
        v: impl Fn([C; 1], F) -> C + Sync,
    ) -> Result<()> {
        self.0.propagate(w, t, |x, s| v([x], s));
        Ok(())
    }
}
