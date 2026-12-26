//! Same Hamiltonian and measurements as the length-gauge SSFM driver.
//! The TOML potential is defined on a real grid. ECS is opt-in via Rust.
use super::*;
use crate::{Fft, CN};
use rssfm::{
    common::representation::Representation,
    crank_nicolson::ECSParams,
    traits::{fft_maker::FftMaker, field::Field},
};

impl Job {
    pub(super) fn evolve_cn<const N: usize>(&self, wave: Wave) -> Result<()> {
        let atomic = self.potential(false)?;
        let absorber = self.absorbing()?;
        let field = self.field::<N>()?;
        let masses = std::array::from_fn(|a| self.particles[a / N].mass);
        let real = ECSParams {
            r0: F::INFINITY,
            theta: 0.,
            width: 0.,
        };
        let mut solver = CN::with_axes(&wave.x, [real; D], masses);
        solver.configure(
            self.input.cn_tolerance.unwrap_or(1e-9),
            self.input.cn_max_iterations.unwrap_or(500),
        );
        let potential = |coordinates: [C; D], time: F| {
            let x = coordinates.map(|c| c.re);
            let mut v = atomic(x);
            for (p, particle) in self.particles.iter().enumerate() {
                let r = std::array::from_fn(|a| x[p * N + a]);
                v += particle.charge * field.scalar_potential(r, time);
            }
            absorber(x) + v
        };
        let mut fft = None;
        self.integrate(wave, "direct", 0, |wf, t, callback| {
            let start = t.current;
            for k in 0..t.n_steps {
                t.current = start + k as F * t.dt;
                solver.propagate(wf, t, &potential)?;
            }
            t.current = start + t.n_steps as F * t.dt;
            if let Some(save) = callback {
                let f = fft.get_or_insert_with(|| Fft::new(&wf.x.n));
                let position = wf.psi.clone();
                f.modify_psi(wf);
                f.do_fft(wf);
                save(wf, t);
                wf.psi = position;
                wf.representation = Representation::Position;
            }
            Ok(())
        })
    }
}
