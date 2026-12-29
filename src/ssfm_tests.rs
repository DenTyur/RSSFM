//! Exact plane wave in a time-dependent, spatially uniform potential.
use crate::{
    common::{particle::Particle, representation::Representation, tspace::Tspace},
    traits::{field::Field, ssfm::SSFM},
    C, F,
};
use ndarray::Array;
struct Quadratic;
impl<const N: usize> Field<N> for Quadratic {
    fn scalar_potential(&self, _: [F; N], t: F) -> F {
        -t * t
    }
    fn vector_potential(&self, t: F) -> [F; N] {
        [t * t; N]
    }
    fn a(&self, t: F) -> [F; N] {
        [t.powi(3) / 3.; N]
    }
    fn b(&self, t: F) -> F {
        N as F * t.powi(5) / 5.
    }
}

macro_rules! check {
    ($name:ident,$d:literal,$module:ident,$space:ident,$wave:ident,$ssfm:ident,$make:expr,
     $gauge:ident,$lg:ident,$vg:ident,$each:literal) => {
        #[test]
        fn $name() {
            use crate::$gauge::gauge::{$lg, $vg};
            use crate::$module::{space::$space, ssfm::$ssfm, wave_function::$wave};
            let grid = $space::new([0.; $d], [1.; $d], [8; $d]);
            let particles = [Particle {
                dim: $each,
                charge: -1.,
                mass: 1.,
            }; $d / $each];
            let k = crate::config::PI / 4.;
            let mut plane = Array::from_elem(grid.n, C::from(1.));
            for (i, mut slab) in plane.axis_iter_mut(ndarray::Axis(0)).enumerate() {
                slab.fill(C::from_polar(1., k * i as F));
            }
            let mut w = ($make)(plane.clone(), grid);
            let f = Quadratic;
            let lg = $lg::new(&f);
            let vg = $vg::new(&f);
            let mut length = $ssfm::new(&particles, &lg, &w.x, |_| 0., |_| C::default());
            let mut velocity = $ssfm::new(&particles, &vg, &w.x, |_| 0., |_| C::default());
            for (solver, scale) in [
                (
                    &mut length as &mut dyn SSFM<WF = $wave>,
                    particles.len() as F,
                ),
                (&mut velocity as &mut dyn SSFM<WF = $wave>, -k),
            ] {
                let mut t = Tspace::new(0.25, 0.0625, 8, 2);
                let mut called = false;
                w.psi.assign(&plane);
                solver.time_step_evol(
                    &mut w,
                    &mut t,
                    Some(&mut |p, time| {
                        called = true;
                        assert_eq!(time.current, 0.75);
                        assert_eq!(p.representation, Representation::Momentum);
                    }),
                );
                assert!(called);
                let first = w.psi.clone();
                assert_eq!(w.representation, Representation::Position);
                w.psi.assign(&plane);
                t.current = 0.25;
                t.n_steps = 1;
                for _ in 0..8 {
                    solver.time_step_evol(&mut w, &mut t, None);
                }
                for (u, y) in first.iter().zip(&w.psi) {
                    assert!((*u - *y).norm() < 2e-5);
                }
                let phase = 0.25 * k * k + scale * ((0.75 as F).powi(3) - (0.25 as F).powi(3)) / 3.;
                let exact = C::from_polar(1., -phase);
                let error = |y: &ndarray::Array<C, _>| {
                    (y.iter()
                        .zip(&plane)
                        .map(|(z, p)| (*z - exact * *p).norm_sqr())
                        .sum::<F>()
                        / y.len() as F)
                        .sqrt()
                };
                let a = error(&w.psi);
                w.psi.assign(&plane);
                t.current = 0.25;
                t.n_steps = 16;
                t.dt *= 0.5;
                solver.time_step_evol(&mut w, &mut t, None);
                let b = error(&w.psi);
                println!("SSFM {}D scale {scale} p={}", $d, (a / b).log2());
                assert!(a < 0.001 && (3.4..4.6).contains(&(a / b)), "{a} {b}");
            }
        }
    };
}
check!(
    single_1d,
    1,
    dim1,
    Xspace1D,
    WaveFunction1D,
    SSFM1D,
    WaveFunction1D::new,
    dim1,
    LenthGauge1D,
    VelocityGauge1D,
    1
);
check!(
    single_2d,
    2,
    dim2,
    Xspace2D,
    WaveFunction2D,
    SSFM2D,
    WaveFunction2D::new,
    dim2,
    LenthGauge2D,
    VelocityGauge2D,
    2
);
check!(
    pair_2d,
    2,
    dim2,
    Xspace2D,
    WaveFunction2D,
    SSFM2D,
    WaveFunction2D::new,
    dim1,
    LenthGauge1D,
    VelocityGauge1D,
    1
);
check!(
    single_3d,
    3,
    dim3,
    Xspace3D,
    WaveFunction3D,
    SSFM3D,
    |p, x| WaveFunction3D::new(p, &x),
    dim3,
    LenthGauge3D,
    VelocityGauge3D,
    3
);
check!(
    pair_4d,
    4,
    dim4,
    Xspace4D,
    WaveFunction4D,
    SSFM4D,
    |p, x| WaveFunction4D::new(p, &x),
    dim2,
    LenthGauge2D,
    VelocityGauge2D,
    2
);
