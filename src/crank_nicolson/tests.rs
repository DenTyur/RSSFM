use super::*;
use crate::{common::tspace::Tspace, C, F};
use ndarray::Array;
use std::f64::consts::PI;

fn real() -> ECSParams {
    ECSParams {
        r0: F::INFINITY,
        theta: 0.,
        width: 0.,
    }
}

// A sine product diagonalizes the *discrete* Dirichlet kinetic energy.
// The full Cayley multiplier differs from a product of directional factors.
macro_rules! mode_test {
    ($name:ident,$d:literal,$module:ident,$space:ident,$wave:ident,$cn:ident,$shape:expr,$make:expr) => {
        #[test]
        fn $name() {
            use super::$module::$cn;
            use crate::$module::{space::$space, wave_function::$wave};
            let n = $shape;
            let dx = [0.5; $d];
            let grid = $space::new([0.; $d], dx, n);
            let masses = std::array::from_fn(|a| 1. + 0.5 * a as F);
            let mut cn = $cn::with_axes(&grid, [real(); $d], masses);
            let mut w = ($make)(Array::zeros(n), grid);
            cn.init_wavefunction(&mut w, |x| {
                C::from(
                    (0..$d)
                        .map(|a| {
                            (PI * (a + 1) as f64 * x[a] as f64 / (0.5 * (n[a] - 1) as f64)).sin()
                                as F
                        })
                        .product::<F>(),
                )
            });
            let q = cn.compute_norm(&w);
            let start = w.psi.clone();
            let kinetic = (0..$d)
                .map(|a| {
                    (1. - (PI * (a + 1) as f64 / (n[a] - 1) as f64).cos())
                        / (0.25 * masses[a] as f64)
                })
                .sum::<f64>();
            let mut t = Tspace::new(0.25, 0.0625, 1, 2);
            let stats = cn
                .propagate(&mut w, &mut t, |_, s| C::from(2. * s))
                .unwrap();
            assert!(stats.residual <= 1e-9);
            assert_eq!(t.current, 0.3125);
            let h = (kinetic + 0.5625) as F / 32.;
            let factor = C::new(1., -h) / C::new(1., h);
            for (u, y) in w.psi.iter().zip(&start) {
                assert!((*u - factor * *y).norm() < 2e-6);
            }
            assert!((cn.compute_norm(&w) / q - 1.).abs() < 3e-6);
            w.psi.assign(&start);
            t.current = 0.25;
            cn.propagate_imaginary(&mut w, &mut t, |_, s| C::from(2. * s))
                .unwrap();
            for (u, y) in w.psi.iter().zip(&start) {
                assert!((*u - *y * ((1. - h) / (1. + h))).norm() < 2e-6);
            }
            // Order against the exact time-dependent phase of the same mode.
            let error = |steps: usize| {
                w.psi.assign(&start);
                let mut t = Tspace::new(0., 0.5 / steps as F, 1, steps + 1);
                for _ in 0..steps {
                    cn.propagate(&mut w, &mut t, |_, s| C::from(2. * s))
                        .unwrap();
                }
                let exact = C::from_polar(1., -(0.5 * kinetic + 0.25) as F);
                (w.psi
                    .iter()
                    .zip(&start)
                    .map(|(y, x)| (*y - exact * *x).norm_sqr() as f64)
                    .sum::<f64>()
                    / start.iter().map(|x| x.norm_sqr() as f64).sum::<f64>())
                .sqrt()
            };
            let mut error = error;
            let (a, b) = (error(8), error(16));
            println!("CN {}D errors {a:e}, {b:e}, p={:.4}", $d, (a / b).log2());
            assert!((3.6..4.2).contains(&(a / b)));
        }
    };
}
mode_test!(
    mode_2d,
    2,
    dim2,
    Xspace2D,
    WaveFunction2D,
    CrankNicolson2D,
    [9, 8],
    WaveFunction2D::new
);
mode_test!(
    mode_3d,
    3,
    dim3,
    Xspace3D,
    WaveFunction3D,
    CrankNicolson3D,
    [7, 8, 9],
    |p, x| WaveFunction3D::new(p, &x)
);
mode_test!(
    mode_4d,
    4,
    dim4,
    Xspace4D,
    WaveFunction4D,
    CrankNicolson4D,
    [6, 7, 8, 9],
    |p, x| WaveFunction4D::new(p, &x)
);

#[test]
fn coupled_velocity_and_failed_solve() {
    use crate::dim2::{space::Xspace2D, wave_function::WaveFunction2D};
    let x = Xspace2D::new([-2.; 2], [0.5, 0.25], [9, 17]);
    let mut cn = dim2::CrankNicolson2D::new(&x, real());
    let mut w = WaveFunction2D::new(Array::zeros(x.n), x);
    cn.init_wavefunction(&mut w, |[x, y]| C::new((x - y).sin(), (x + y).cos()));
    let old = w.psi.clone();
    let mut t = Tspace::new(0.25, 0.0625, 1, 2);
    let v = |[x, y]: [C; 2], s: F| x * y * s;
    let a = |s: F| [C::from(s), C::from(-2. * s)];
    cn.max_iterations = 1;
    assert!(cn.propagate_velocity(&mut w, &mut t, v, a).is_err());
    assert_eq!(w.psi, old);
    assert_eq!(t.current, 0.25);
    cn.max_iterations = 500;
    cn.propagate_velocity(&mut w, &mut t, v, a).unwrap();
    let u = (&old + &w.psi) * 0.5;
    let mid = 0.28125;
    for i in 1..8 {
        for j in 1..16 {
            let c = u[[i, j]];
            let mut h = c * w.x.grid[0][i] * w.x.grid[1][j] * mid;
            for (k, (l, r)) in [
                (u[[i - 1, j]], u[[i + 1, j]]),
                (u[[i, j - 1]], u[[i, j + 1]]),
            ]
            .into_iter()
            .enumerate()
            {
                let dx = w.x.dx[k];
                h += (2. * c - l - r) / (2. * dx * dx) + C::i() * a(mid)[k] * (r - l) / (2. * dx);
            }
            assert!((w.psi[[i, j]] - old[[i, j]] + C::i() * t.dt * h).norm() < 1e-6);
        }
    }
}

#[test]
fn dirichlet_and_midpoint_1d() {
    use crate::dim1::{space::Xspace1D, wave_function::WaveFunction1D};
    let x = Xspace1D::new([0.], [0.5], [3]);
    let mut cn = dim1::propagator::CrankNicolson1D::new(&x, real());
    let mut w = WaveFunction1D::new(Array::from_elem(3, C::from(1.)), x);
    let mut t = Tspace::new(0., 0.25, 1, 2);
    cn.propagate(&mut w, &mut t, |_, s| C::from(s));
    assert_eq!(w.psi[0], C::default());
    assert_eq!(w.psi[2], C::default());
    let h = 0.125 * (4. + 0.125);
    assert!((w.psi[1] - C::new(1., -h) / C::new(1., h)).norm() < 2e-6);
}
