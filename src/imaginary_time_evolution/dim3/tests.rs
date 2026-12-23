use rssfm::common::particle::Particle;
use rssfm::common::tspace::Tspace;
use rssfm::dim3::{space::Xspace3D, wave_function::WaveFunction3D};
use rssfm::{C, F};

fn main() {
    let mut t = Tspace::new(0., 0.02, 50, 150);
    let x = Xspace3D::new([-12.0; 3], [0.75; 3], [32; 3]);
    let mut psi = WaveFunction3D::init_oscillator_3d(x);

    let abs_pot = |_: [F; 3]| C::new(0., 0.);
    let atomic_pot = |x: [F; 3]| -1.0 / (x[0] * x[0] + x[1] * x[1] + x[2] * x[2] + 1.0).sqrt();

    let electron = Particle {
        dim: 3,
        mass: 1.0,
        charge: -1.0,
    };
    let particles = [electron];

    let energy_tol: F = 1e-5;
    psi.evol_in_imag_time(&particles, atomic_pot, abs_pot, &mut t, energy_tol);
}

#[test]
fn oscillator_energy_and_norm() {
    use rssfm::common::units::AU_TO_EV;
    use rssfm::potentials::potentials::oscillator_3d;
    use rssfm::traits::wave_function::WaveFunction;

    let x = Xspace3D::new([-5.0; 3], [0.5; 3], [20; 3]);
    let mut psi = WaveFunction3D::init_oscillator_3d(x);
    let particles = [Particle {
        dim: 3,
        mass: 1.0,
        charge: -1.0,
    }];
    let mut t = Tspace::new(0., 0.01, 4, 10);
    let energy_ev =
        psi.evol_in_imag_time(&particles, oscillator_3d, |_| C::default(), &mut t, 1e-3);
    assert!((energy_ev / AU_TO_EV - 1.5).abs() < 5e-5);
    assert!((psi.norm() - 1.).abs() < 1e-5);
    assert!(t.current > 0. && t.current < t.nt as F * t.t_step());
}

#[test]
fn plane_wave_in_constant_potential() {
    use rssfm::imaginary_time_evolution::dim3::SSFM3D_ImaginaryTime;
    use rssfm::traits::ssfm_imaginary_time::SSFM_ImaginaryTime;

    // На прямоугольной сетке каждая ось даёт свой вклад в кинетическую энергию.
    let x = Xspace3D::new([-2., -3., -4.], [0.5, 0.5, 1.0], [8, 12, 8]);
    let mut psi = WaveFunction3D::init_oscillator_3d(x);
    let k = [psi.p.dp[0], -2. * psi.p.dp[1], 3. * psi.p.dp[2]];
    for ((i, j, l), z) in psi.psi.indexed_iter_mut() {
        let phase = k[0] * psi.x.grid[0][i] + k[1] * psi.x.grid[1][j] + k[2] * psi.x.grid[2][l];
        *z = C::from_polar(1., phase);
    }
    let initial = psi.psi.clone();
    let particle = |dim, mass| Particle {
        dim,
        mass,
        charge: -1.,
    };
    for (particles, masses) in [
        (vec![particle(3, 2.)], [2., 2., 2.]),
        (vec![particle(1, 1.), particle(2, 2.)], [1., 2., 2.]),
        (vec![particle(2, 2.), particle(1, 3.)], [2., 2., 3.]),
        (
            vec![particle(1, 1.), particle(1, 2.), particle(1, 3.)],
            [1., 2., 3.],
        ),
    ] {
        let mut solver =
            SSFM3D_ImaginaryTime::new(&particles, &psi.x, |_| -0.5, |_| C::new(0., -0.1));
        let kinetic: F = (0..3).map(|a| k[a] * k[a] / (2. * masses[a])).sum();
        for n_steps in [1, 5] {
            psi.psi.assign(&initial);
            let mut t = Tspace::new(1., 0.02, n_steps, 1);
            solver.time_step_evol(&mut psi, &mut t);
            let factor = (C::new(0.5 - kinetic, 0.1) * t.t_step()).exp();
            assert!((t.current - t.t0 - t.t_step()).abs() < 1e-6);
            for (z, z0) in psi.psi.iter().zip(&initial) {
                assert!((*z - *z0 * factor).norm() < 1e-5);
            }
        }
    }
}
