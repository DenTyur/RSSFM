use crate::common::particle::Particle;
use crate::common::tspace::Tspace;
use crate::common::units::AU_TO_EV;
use crate::config::{C, F};
use crate::dim3::{fft_maker::FftMaker3D, wave_function::WaveFunction3D};
use crate::imaginary_time_evolution::dim3::ssfm_imaginary_time::{
    axis_masses, SSFM3D_ImaginaryTime,
};
use crate::print_and_log;
use crate::traits::ssfm_imaginary_time::SSFM_ImaginaryTime;
use crate::traits::{fft_maker::FftMaker, wave_function::WaveFunction};
use rayon::prelude::*;

impl WaveFunction3D {
    /// Находит основное состояние методом мнимого времени и возвращает энергию в эВ.
    /// Порог `energy_tol` также задаётся в эВ. Пример запуска см. в `dim3/tests.rs`.
    pub fn evol_in_imag_time<AP, AB>(
        &mut self,
        particles: &[Particle],
        atomic_pot: AP,
        abs_pot: AB,
        t: &mut Tspace,
        energy_tol: F,
    ) -> F
    where
        AP: Fn([F; 3]) -> F + Send + Sync,
        AB: Fn([F; 3]) -> C + Send + Sync,
    {
        let mut ssfm_in_imaginary_time =
            SSFM3D_ImaginaryTime::new(particles, &self.x, &atomic_pot, abs_pot);

        // Начальную и последующие энергии сравниваем для нормированных состояний.
        self.normalization_by_1();
        let mut energy: F = compute_energy(self, &atomic_pot, particles) * AU_TO_EV;

        print_and_log!(
            "{:>8} {:>18} {:>18} {:>18} {:>12}",
            "step",
            "  energy_last eV",
            "  energy_new eV",
            "    d_energy eV",
            "  time_sec"
        );

        let total_time = std::time::Instant::now();
        for i in 0..t.nt {
            let time_step = std::time::Instant::now();

            ssfm_in_imaginary_time.time_step_evol(self, t);
            self.normalization_by_1();

            let energy_current: F = compute_energy(self, &atomic_pot, particles) * AU_TO_EV;
            let d_energy: F = (energy_current - energy).abs();

            print_and_log!(
                "{:>8} {:>18.10} {:>18.10} {:>18.10} {:>12.6}",
                format!("{}/{}", i, t.nt),
                energy,
                energy_current,
                d_energy,
                time_step.elapsed().as_secs_f32()
            );

            energy = energy_current;

            if d_energy < energy_tol {
                break;
            }
        }
        print_and_log!("Energy: {} eV", energy);
        print_and_log!("Total calculation time: {:?}", total_time.elapsed());
        energy
    }
}

// Вспомогательные функции для вычисления энергии
fn compute_energy<AP>(wf: &mut WaveFunction3D, atomic_pot: &AP, particles: &[Particle]) -> F
where
    AP: Fn([F; 3]) -> F + Send + Sync,
{
    compute_kinetic_energy(wf, particles) + compute_potential_energy(wf, atomic_pot)
}

fn compute_potential_energy<AP>(wf: &mut WaveFunction3D, atomic_pot: &AP) -> F
where
    AP: Fn([F; 3]) -> F + Send + Sync,
{
    // На объёмной сетке суммы в f32 могут давать шум больше порога остановки.
    let potential_energy = wf
        .psi
        .indexed_iter()
        .par_bridge()
        .map(|((i0, i1, i2), psi)| {
            let x0 = wf.x.grid[0][i0];
            let x1 = wf.x.grid[1][i1];
            let x2 = wf.x.grid[2][i2];
            (psi.norm_sqr() * atomic_pot([x0, x1, x2])) as f64
        })
        .sum::<f64>() as F;

    potential_energy * wf.x.dx[0] * wf.x.dx[1] * wf.x.dx[2]
}

fn compute_kinetic_energy(wf: &mut WaveFunction3D, particles: &[Particle]) -> F {
    // переходим в импульсное представление
    let mut fft_maker = FftMaker3D::new(&wf.x.n);
    fft_maker.modify_psi(wf);
    fft_maker.do_fft(wf);

    let [m0, m1, m2] = axis_masses(particles);

    let kinetic_energy = wf
        .psi
        .indexed_iter()
        .par_bridge()
        .map(|((i0, i1, i2), psi)| {
            let p0 = wf.p.grid[0][i0];
            let p1 = wf.p.grid[1][i1];
            let p2 = wf.p.grid[2][i2];
            let kinetic = p0 * p0 / (2.0 * m0) + p1 * p1 / (2.0 * m1) + p2 * p2 / (2.0 * m2);
            (psi.norm_sqr() * kinetic) as f64
        })
        .sum::<f64>() as F;

    // переходим обратно в координатное представление
    fft_maker.do_ifft(wf);
    fft_maker.demodify_psi(wf);
    kinetic_energy * wf.p.dp[0] * wf.p.dp[1] * wf.p.dp[2]
}
