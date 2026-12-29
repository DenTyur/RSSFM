use super::*;
use ndarray::{array, Array1};
use ndrustfft::{ndfft, ndifft, FftHandler};

#[test]
fn adjoint_matches_explicit_forward_overlap() {
    // Non-commuting kinetic and time-dependent potential, asymmetric absorption.
    let k = adjoint::kinetic(4, 0.7, 1.);
    let w = [0.1, 0., 0., 0.6];
    let dt = 0.2;
    let v = |i: usize, j: usize| (i * i + 2 * j * i) as f64 / 7.;
    let phi = array![[0.1, 0.2, 0.3, 0.4]].mapv(Z::from);
    let b = adjoint::backwards(phi.clone(), &k, &w, dt, 2, 3, v);
    let mut x = array![
        Z::new(0.7, 0.4),
        Z::new(-0.2, 0.6),
        Z::new(0.4, 0.1),
        Z::new(0., 0.2)
    ];
    let mut tmp = Array1::zeros(4);
    let mut fft = FftHandler::new(4);
    let overlap = b[0].row(0).dot(&x);
    for j in 0..6 {
        for i in 0..4 {
            x[i] *= (Z::new(-w[i], -v(i, j)) * (0.5 * dt)).exp();
        }
        ndfft(&x, &mut tmp, &mut fft, 0);
        for i in 0..4 {
            tmp[i] *= Z::from_polar(1., -dt * k[i]);
        }
        ndifft(&tmp, &mut x, &mut fft, 0);
        for i in 0..4 {
            x[i] *= (Z::new(-w[i], -v(i, j + 1)) * (0.5 * dt)).exp();
        }
        if j == 2 {
            assert!((b[1].row(0).dot(&x) - overlap).norm() < 1e-12);
        }
    }
    assert!((phi.row(0).dot(&x) - overlap).norm() < 1e-12);
}

#[test]
fn either_axis_and_corner_are_counted_once_per_absorber() {
    let ion = Ion {
        dx: 0.5,
        mass: 1.,
        potential: vec![-0.5; 4],
        absorber: vec![0., 0., 0., 1.],
        dt: 0.1,
        steps: 1,
        pulse_blocks: 0,
    };
    let mut c = Channels::new(ion, |_, _| 0., true).unwrap();
    // Exactly one negative-energy Fourier mode (constant).
    assert_eq!(c.energies.len(), 1);
    assert!((c.energies[0] + 0.5).abs() < 1e-12);
    let mut psi = vec![C::default(); 16];
    psi[3] = C::from(1.);
    psi[12] = C::from(1.);
    psi[15] = C::from(-1.);
    c.add(&psi, 1.).unwrap();
    c.add(&psi, 0.8).unwrap();
    assert!((c.flux[0] - 2.).abs() < 1e-12);
    assert!(c.single[0] < 1e-20);
    assert!((c.p2[1] - 0.2).abs() < 1e-12);
    psi.fill(C::from(1.));
    c.add(&psi, 0.6).unwrap();
    c.add(&psi, 0.4).unwrap();
    assert!((c.p1[3] - c.p1[2] - 0.2).abs() < 1e-12);
    assert!((c.p1[3] + c.p2[3] - 0.6).abs() < 1e-12);
    assert!((c.ionic.unwrap()[3] - c.p1[3]).abs() < 1e-12);
}
