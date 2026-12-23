use super::*;

const EXTERNAL: &str = include_str!("../params/ground_state/br_external.toml");

#[test]
fn invalid_settings_and_singular_potentials_are_rejected() -> Result<()> {
    let mut cfg: Config = toml::from_str(EXTERNAL)?;
    cfg.grid.n[0] = 121;
    assert!(cfg.validate().is_err());
    cfg.grid.n[0] = 120;
    cfg.time.n_steps = 0;
    assert!(cfg.validate().is_err());
    cfg.potential.expression = "1/x0".into();
    assert!(cfg.potential.sample(&cfg.grid).is_err());
    cfg.potential.expression = "bad_name*x0".into();
    assert!(cfg.potential.sample(&cfg.grid).is_err());
    Ok(())
}

#[test]
fn constant_energy_does_not_override_residual() -> Result<()> {
    let mut cfg: Config = toml::from_str(EXTERNAL)?;
    cfg.time.max_blocks = 4;
    assert!(iterate(&cfg, |_| Ok(Stats {
        energy: -1.,
        norm_sq: 1.,
        residual: 0.1
    }))
    .is_err());
    Ok(())
}

#[test]
fn plane_wave_has_expected_kinetic_energy() -> Result<()> {
    for d in 1..=4 {
        let g = Grid {
            x0: vec![0.; d],
            dx: vec![0.5; d],
            n: vec![8; d],
        };
        let psi = ArrayD::from_shape_fn(IxDyn(&g.n), |idx| {
            C::from_polar(1., std::f32::consts::TAU * (idx[d - 1] as F) / 8.)
        });
        let m = measure(psi.view(), &ArrayD::zeros(psi.raw_dim()), &g)?;
        assert!((m.energy - std::f64::consts::PI.powi(2) / 8.).abs() < 1e-8);
        assert!(m.residual < 1e-5);
    }
    Ok(())
}

#[test]
fn oscillator_in_all_dimensions() -> Result<()> {
    for d in 1..=4 {
        let mut cfg: Config = toml::from_str(EXTERNAL)?;
        cfg.grid = Grid {
            x0: vec![-5.; d],
            dx: vec![0.625; d],
            n: vec![16; d],
        };
        cfg.potential.expression = (0..d)
            .map(|i| format!("0.5*x{i}^2"))
            .collect::<Vec<_>>()
            .join("+");
        cfg.time = Time {
            dt: 0.01,
            n_steps: 2,
            max_blocks: 10,
            energy_tol_ha: 1e-6,
            residual_tol_ha: 1e-3,
        };
        cfg.validate()?;
        let v = cfg.potential.sample(&cfg.grid)?;
        let sol = solve_ground(&cfg, &v)?;
        assert!((sol.stats.energy - 0.5 * d as f64).abs() < 2e-6);
        assert!((sol.stats.norm_sq - 1.).abs() < 2e-6);
    }
    Ok(())
}

#[test]
fn bromine_energy_and_hdf5_roundtrip() -> Result<()> {
    use rssfm::traits::wave_function::WaveFunction;
    let cfg: Config = toml::from_str(EXTERNAL)?;
    let v = cfg.potential.sample(&cfg.grid)?;
    let mut sol = solve_ground(&cfg, &v)?;
    diagnostics::refine(&mut sol, &v, &cfg.grid, cfg.refinement.as_ref().unwrap())?;
    assert!((sol.stats.energy + 0.1224478987).abs() < 1e-8);
    assert!(sol.stats.residual < 1e-6);
    let path = std::env::temp_dir().join(format!("rssfm-state-{}.hdf5", std::process::id()));
    save(&path, &cfg, EXTERNAL, &sol)?;
    let restored = WaveFunction1D::init_from_hdf5(path.to_str().unwrap());
    assert_eq!(restored.psi.into_dyn(), sol.psi);
    compare(path.to_str().unwrap(), &sol.psi, &v, &cfg.grid)?;
    let mut g = cfg.grid;
    g.x0[0] += 0.5;
    assert!(compare(path.to_str().unwrap(), &sol.psi, &v, &g).is_err());
    fs::remove_file(path)?;
    Ok(())
}
