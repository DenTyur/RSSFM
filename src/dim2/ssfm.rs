use super::fft_maker::FftMaker2D;
use super::space::Xspace2D;
use super::wave_function::WaveFunction2D;
use crate::common::particle::Particle;
use crate::common::tspace::Tspace;
use crate::config::{C, F};
use crate::traits::fft_maker::FftMaker;
use crate::traits::ssfm::{GaugedEvolutionSSFM, SSFM};
use crate::traits::wave_function::WaveFunction;

/// SSFM2D -- для одной двумерной частицы
pub struct SSFM2D<'a, G, AP, AB>
where
    AP: Fn([F; 2]) -> F + Send + Sync,
    AB: Fn([F; 2]) -> C + Send + Sync,
    G: GaugedEvolutionSSFM<2, AP, AB, WF = WaveFunction2D>,
{
    particles: &'a [Particle],
    potential: AP,           // Изменено с fn на AP
    absorbing_potential: AB, // Изменено с fn на AB
    gauge: &'a G,
    fft_maker: FftMaker2D,
}

impl<'a, G, AP, AB> SSFM2D<'a, G, AP, AB>
where
    AP: Fn([F; 2]) -> F + Send + Sync,
    AB: Fn([F; 2]) -> C + Send + Sync,
    G: GaugedEvolutionSSFM<2, AP, AB, WF = WaveFunction2D>,
{
    pub fn new(
        particles: &'a [Particle],
        gauge: &'a G,
        x: &Xspace2D,
        potential: AP,           // Изменен тип параметра
        absorbing_potential: AB, // Изменен тип параметра
    ) -> Self {
        let fft_maker = FftMaker2D::new(&x.n);
        Self {
            particles,
            gauge,
            fft_maker,
            potential,
            absorbing_potential,
        }
    }
}

/// Реализация эволюции на временной шаг методом SSFM
impl<'a, G, AP, AB> SSFM for SSFM2D<'a, G, AP, AB>
where
    AP: Fn([F; 2]) -> F + Send + Sync,
    AB: Fn([F; 2]) -> C + Send + Sync,
    G: GaugedEvolutionSSFM<2, AP, AB, WF = WaveFunction2D>,
{
    type WF = WaveFunction2D;

    fn time_step_evol(
        &mut self,
        wf: &mut WaveFunction2D,
        t: &mut Tspace,
        momentum_representation_callback: Option<&mut dyn FnMut(&WaveFunction2D, &Tspace)>,
    ) {
        if t.n_steps == 0 {
            return;
        }
        let start = t.current;
        self.fft_maker.modify_psi(wf);
        self.gauge.x_evol_half(
            self.particles,
            wf,
            start,
            t.dt,
            &self.potential,
            &self.absorbing_potential,
        );

        // Strang: X(t_i, h/2), K(t_i+h/2, h), X(t_i+h, h/2).
        // Two half steps at an inner node have exactly the same time.
        for i in 0..t.n_steps {
            self.fft_maker.do_fft(wf);
            let mid = start + (i as F + 0.5) * t.dt;
            self.gauge.p_evol(self.particles, wf, mid, t.dt);
            self.fft_maker.do_ifft(wf);
            t.current = start + (i + 1) as F * t.dt;
            if i + 1 < t.n_steps {
                self.gauge.x_evol(
                    self.particles,
                    wf,
                    t.current,
                    t.dt,
                    &self.potential,
                    &self.absorbing_potential,
                );
            }
        }
        self.gauge.x_evol_half(
            self.particles,
            wf,
            t.current,
            t.dt,
            &self.potential,
            &self.absorbing_potential,
        );
        if let Some(callback) = momentum_representation_callback {
            // A snapshot must include the final X half step. Restore the exact
            // array so that requesting output cannot change the trajectory.
            let position = wf.psi.clone();
            self.fft_maker.do_fft(wf);
            callback(wf, t);
            wf.psi = position;
            wf.representation = crate::common::representation::Representation::Position;
        }
        self.fft_maker.demodify_psi(wf);
    }
}
