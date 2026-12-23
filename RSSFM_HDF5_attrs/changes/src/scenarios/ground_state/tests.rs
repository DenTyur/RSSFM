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
fn last_block_delta_uses_the_two_final_energies() -> Result<()> {
    let mut cfg: Config = toml::from_str(EXTERNAL)?;
    cfg.time.energy_tol_ha = 0.125;
    let mut energies = [-0.5, -0.625, -0.6875, -0.71875].into_iter();
    let (_, blocks, delta) = iterate(&cfg, |_| {
        Ok(Stats {
            energy: energies.next().unwrap(),
            norm_sq: 1.,
            residual: 0.,
        })
    })?;
    assert_eq!(blocks, 3);
    assert_eq!(delta, 0.03125);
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
fn shifted_oscillator_3d_and_hdf5_roundtrip() -> Result<()> {
    use rssfm::traits::wave_function::WaveFunction;

    // The initial Gaussian is centred at zero. Only ITM can move it to x2 = 1.
    let raw = r#"
        [grid]
        x0 = [-5.0, -5.0, -6.0]
        dx = [0.625, 0.5, 0.5]
        n = [16, 20, 24]
        ["atomic potential"]
        expression = "0.5*(x0^2+x1^2+(x2-1)^2)"
        ["imaginary time"]
        dt = 0.02
        n_steps = 25
        max_blocks = 50
        energy_tol_ha = 1e-8
        residual_tol_ha = 5e-4
        [output]
        hdf5_file = "shifted.hdf5"
    "#;
    let cfg: Config = toml::from_str(raw)?;
    cfg.validate()?;
    let v = cfg.potential.sample(&cfg.grid)?;
    let sol = solve_ground(&cfg, &v)?;
    assert!((sol.stats.energy - 1.5).abs() < 2e-6);
    let path = std::env::temp_dir().join(format!("rssfm-state-3d-{}.hdf5", std::process::id()));
    save(&path, &cfg, raw, &sol)?;
    {
        let file = hdf5::File::open(&path)?;
        let info = file.group("GroundState")?;
        assert!(!info
            .attr_names()?
            .iter()
            .any(|k| k.starts_with("refinement_")));
        let x = file.group("Xspace")?;
        assert_eq!(
            x.attr("n")?.read_raw::<u64>()?,
            x.dataset("n")?.read_raw::<u64>()?
        );
        assert_eq!(
            x.attr("dx")?.read_raw::<F>()?,
            x.dataset("dx")?.read_raw::<F>()?
        );
        for (space, axis) in [(x, "x"), (file.group("Pspace")?, "p")] {
            assert_eq!(space.attr("dim")?.read_scalar::<u64>()?, 3);
            assert_eq!(space.attr("n_total")?.read_scalar::<u64>()?, 16 * 20 * 24);
            assert_eq!(space.attr("n")?.read_raw::<u64>()?, [16, 20, 24]);
            let step = space.attr(&format!("d{axis}"))?.read_raw::<F>()?;
            let min = space.attr(&format!("{axis}_min"))?.read_raw::<F>()?;
            let max = space.attr(&format!("{axis}_max"))?.read_raw::<F>()?;
            let end = space
                .attr(&format!("{axis}_end_exclusive"))?
                .read_raw::<F>()?;
            for (i, &n) in cfg.grid.n.iter().enumerate() {
                let values = space.dataset(&format!("{axis}{i}"))?.read_raw::<F>()?;
                assert_eq!(min[i], values[0]);
                assert_eq!(max[i], values[n - 1]);
                assert!((end[i] - max[i] - step[i]).abs() < 2e-6);
                assert!((end[i] - min[i] - n as F * step[i]).abs() < 2e-6);
            }
        }
    }
    let restored = WaveFunction3D::init_from_hdf5(path.to_str().unwrap());
    fs::remove_file(path)?;
    assert_eq!(restored.x.n, [16, 20, 24]);
    let mean_x2 = restored
        .psi
        .indexed_iter()
        .map(|((_, _, k), z)| (restored.x.grid[2][k] * z.norm_sqr()) as f64)
        .sum::<f64>()
        * cfg.grid.volume();
    assert!((mean_x2 - 1.).abs() < 1e-3);
    assert_eq!(restored.psi.into_dyn(), sol.psi);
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
    {
        let info = hdf5::File::open(&path)?.group("GroundState")?;
        for name in ["energy_ha", "energy_ev", "residual_ha", "norm_sq"] {
            assert_eq!(
                info.attr(name)?.read_scalar::<f64>()?,
                info.dataset(name)?.read_scalar::<f64>()?
            );
        }
        assert_eq!(info.attr("dt")?.read_scalar::<F>()?, cfg.time.dt);
        assert_eq!(
            info.attr("total_steps")?.read_scalar::<u64>()?,
            (sol.blocks * cfg.time.n_steps) as u64
        );
        assert_eq!(
            info.attr("last_block_delta_ha")?.read_scalar::<f64>()?,
            sol.last_block_delta_ha
        );
        assert!(sol.last_block_delta_ha <= cfg.time.energy_tol_ha);
        assert_eq!(
            info.attr("refinement_residual_tol_ha")?
                .read_scalar::<f64>()?,
            cfg.refinement.as_ref().unwrap().residual_tol_ha
        );
    }
    let restored = WaveFunction1D::init_from_hdf5(path.to_str().unwrap());
    assert_eq!(restored.psi.into_dyn(), sol.psi);
    compare(path.to_str().unwrap(), &sol.psi, &v, &cfg.grid)?;
    let mut g = cfg.grid;
    g.x0[0] += 0.5;
    assert!(compare(path.to_str().unwrap(), &sol.psi, &v, &g).is_err());
    fs::remove_file(path)?;
    Ok(())
}
