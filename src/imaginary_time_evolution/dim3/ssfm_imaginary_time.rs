use crate::common::particle::Particle;
use crate::common::tspace::Tspace;
use crate::config::{C, F};
use crate::dim3::{fft_maker::FftMaker3D, space::Xspace3D, wave_function::WaveFunction3D};
use crate::traits::fft_maker::FftMaker;
use crate::traits::ssfm_imaginary_time::SSFM_ImaginaryTime;
use itertools::multizip;
use ndarray::prelude::*;
use rayon::prelude::*;

#[allow(non_camel_case_types)]
pub struct SSFM3D_ImaginaryTime<'a, AP, AB> {
    particles: &'a [Particle],
    potential: AP,
    absorbing_potential: AB,
    fft_maker: FftMaker3D,
}

impl<'a, AP, AB> SSFM3D_ImaginaryTime<'a, AP, AB>
where
    AP: Fn([F; 3]) -> F + Send + Sync,
    AB: Fn([F; 3]) -> C + Send + Sync,
{
    pub fn new(
        particles: &'a [Particle],
        x: &Xspace3D,
        potential: AP,
        absorbing_potential: AB,
    ) -> Self {
        let fft_maker = FftMaker3D::new(&x.n);
        Self {
            particles,
            fft_maker,
            potential,
            absorbing_potential,
        }
    }
}

/// Реализация эволюции на временной шаг методом SSFM
impl<'a, AP, AB> SSFM_ImaginaryTime<3, AP, AB> for SSFM3D_ImaginaryTime<'a, AP, AB>
where
    AP: Fn([F; 3]) -> F + Send + Sync,
    AB: Fn([F; 3]) -> C + Send + Sync,
{
    type WF = WaveFunction3D;

    fn x_evol_half(
        &self,
        _particles: &[Particle],
        wf: &mut WaveFunction3D,
        dt: F,
        potential: &AP,
        absorbing_potential: &AB,
    ) {
        multizip((wf.psi.axis_iter_mut(Axis(0)), wf.x.grid[0].iter()))
            .par_bridge()
            .for_each(|(mut psi_2d, x0_point)| {
                multizip((psi_2d.axis_iter_mut(Axis(0)), wf.x.grid[1].iter())).for_each(
                    |(mut psi_1d, x1_point)| {
                        multizip((psi_1d.iter_mut(), wf.x.grid[2].iter())).for_each(
                            |(psi_elem, x2_point)| {
                                let potential_elem = potential([*x0_point, *x1_point, *x2_point]);
                                let absorbing_potential_elem =
                                    absorbing_potential([*x0_point, *x1_point, *x2_point]);
                                *psi_elem *=
                                    (-0.5 * dt * (potential_elem + absorbing_potential_elem)).exp();
                            },
                        );
                    },
                );
            });
    }

    fn x_evol(
        &self,
        _particles: &[Particle],
        wf: &mut WaveFunction3D,
        dt: F,
        potential: &AP,
        absorbing_potential: &AB,
    ) {
        multizip((wf.psi.axis_iter_mut(Axis(0)), wf.x.grid[0].iter()))
            .par_bridge()
            .for_each(|(mut psi_2d, x0_point)| {
                multizip((psi_2d.axis_iter_mut(Axis(0)), wf.x.grid[1].iter())).for_each(
                    |(mut psi_1d, x1_point)| {
                        multizip((psi_1d.iter_mut(), wf.x.grid[2].iter())).for_each(
                            |(psi_elem, x2_point)| {
                                let potential_elem = potential([*x0_point, *x1_point, *x2_point]);
                                let absorbing_potential_elem =
                                    absorbing_potential([*x0_point, *x1_point, *x2_point]);
                                *psi_elem *=
                                    (-dt * (potential_elem + absorbing_potential_elem)).exp();
                            },
                        );
                    },
                );
            });
    }

    fn p_evol(&self, particles: &[Particle], wf: &mut WaveFunction3D, dt: F) {
        let [m0, m1, m2] = axis_masses(particles);
        multizip((wf.psi.axis_iter_mut(Axis(0)), wf.p.grid[0].iter()))
            .par_bridge()
            .for_each(|(mut psi_2d, p0)| {
                multizip((psi_2d.axis_iter_mut(Axis(0)), wf.p.grid[1].iter())).for_each(
                    |(mut psi_1d, p1)| {
                        multizip((psi_1d.iter_mut(), wf.p.grid[2].iter())).for_each(
                            |(psi_elem, p2)| {
                                *psi_elem *= (-dt
                                    * (0.5 / m0 * p0 * p0
                                        + 0.5 / m1 * p1 * p1
                                        + 0.5 / m2 * p2 * p2))
                                    .exp();
                            },
                        );
                    },
                );
            });
    }

    fn time_step_evol(&mut self, wf: &mut WaveFunction3D, t: &mut Tspace) {
        assert!(t.n_steps > 0, "n_steps должен быть положительным");
        self.fft_maker.modify_psi(wf);
        self.x_evol_half(
            self.particles,
            wf,
            t.dt,
            &self.potential,
            &self.absorbing_potential,
        );

        for _i in 0..t.n_steps - 1 {
            self.fft_maker.do_fft(wf);
            self.p_evol(self.particles, wf, t.dt);
            self.fft_maker.do_ifft(wf);
            self.x_evol(
                self.particles,
                wf,
                t.dt,
                &self.potential,
                &self.absorbing_potential,
            );
            t.current += t.dt;
        }

        self.fft_maker.do_fft(wf);
        self.p_evol(self.particles, wf, t.dt);

        self.fft_maker.do_ifft(wf);
        self.x_evol_half(
            self.particles,
            wf,
            t.dt,
            &self.potential,
            &self.absorbing_potential,
        );
        self.fft_maker.demodify_psi(wf);
        t.current += t.dt;
    }
}

/// Координаты каждой частицы идут подряд в порядке задания particles.
pub(super) fn axis_masses(particles: &[Particle]) -> [F; 3] {
    match particles {
        [p] if p.dim == 3 => [p.mass; 3],
        [p, q] if (p.dim, q.dim) == (2, 1) => [p.mass, p.mass, q.mass],
        [p, q] if (p.dim, q.dim) == (1, 2) => [p.mass, q.mass, q.mass],
        [p, q, r] if (p.dim, q.dim, r.dim) == (1, 1, 1) => [p.mass, q.mass, r.mass],
        _ => panic!("Для 3D нужны три координаты в сумме по частицам"),
    }
}
