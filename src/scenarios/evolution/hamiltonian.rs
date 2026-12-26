use super::*;
use rssfm::dim1::field::{ConstantField1D, UnipolarPulse1D};
use rssfm::dim2::field::UnipolarPulse1e2d;
use rssfm::dim3::field::UnipolarPulse1e3d;
use rssfm::potentials::{absorbing_potentials as abs, potentials as pot};
use rssfm::traits::field::Field;

// N is the dimension of ONE particle. The gauge applies its charge.
pub struct Drive<const N: usize>(Box<dyn Fn([F; N], F) -> F + Send + Sync>);
impl<const N: usize> Field<N> for Drive<N> {
    fn scalar_potential(&self, x: [F; N], t: F) -> F {
        (self.0)(x, t)
    }
    fn vector_potential(&self, _: F) -> [F; N] {
        [0.; N]
    }
    fn a(&self, _: F) -> [F; N] {
        [0.; N]
    }
    fn b(&self, _: F) -> F {
        0.
    }
}

impl Job {
    pub fn field<const N: usize>(&self) -> Result<Drive<N>> {
        let cfg = &self.input;
        let Some(f) = &cfg.field else {
            return Ok(Drive(Box::new(|_, _| 0.)));
        };
        let amp = cfg.val(&f.amplitude)?;
        match f.pulse_shape.as_str() {
            "ConstantField1D" if N == 1 => {
                let field = ConstantField1D::new(amp);
                return Ok(Drive(Box::new(move |x, t| {
                    field.scalar_potential([x[0]], t)
                })));
            }
            "UnipolarPulse" => (),
            "UnipolarPulse1D" if N == 1 => (),
            "UnipolarPulse2e1d" if D == 2 && N == 1 => (),
            "UnipolarPulse1e2d" if N == 2 => (),
            "UnipolarPulse1e3d" if N == 3 => (),
            _ => {
                return Err(format!(
                    "incompatible pulse_shape {} for {N}D particles",
                    f.pulse_shape
                )
                .into())
            }
        }
        let omega = cfg.val(f.omega.as_ref().ok_or("missing omega")?)?;
        let width = cfg.val(f.x_envelop.as_ref().ok_or("missing x_envelop")?)?;
        if omega <= 0. || width <= 0. {
            return Err("omega and x_envelop must be positive".into());
        }
        macro_rules! pulse {
            ($kind:ident) => {{
                let field = $kind::new(amp, omega, width);
                Drive(Box::new(move |x: [F; N], t| {
                    field.scalar_potential(x.as_slice().try_into().unwrap(), t)
                }))
            }};
        }
        Ok(match N {
            1 => pulse!(UnipolarPulse1D),
            2 => pulse!(UnipolarPulse1e2d),
            3 => pulse!(UnipolarPulse1e3d),
            _ => unreachable!(),
        })
    }

    pub fn potential(&self, check_only: bool) -> Result<AtomicFn> {
        let a = &self.input.atomic;
        let params = self.input.parameters()?;
        if let (Some(expr), None) = (&a.expression, &a.model) {
            let space = &self.space;
            let (n, x0, dx) = (space.n, space.x0, space.dx);
            // A full table would be another N^4 allocation. Preserve the sampler's
            // f64 coordinates even when the RSSFM grid itself is f32.
            if D == 4 && !check_only {
                analytic::sample(expr, &params, &[1; D], &x0, &dx, |v| v as F)?;
                let expression = expr.parse::<meval::Expr>()?;
                return Ok(Box::new(move |x| {
                    thread_local! {
                        static BUILTINS: meval::Context<'static> = meval::Context::new();
                    }
                    let coords: [(&str, f64); 4] = std::array::from_fn(|i| {
                        let name = ["x0", "x1", "x2", "x3"][i];
                        let j = ((x[i] - x0[i]) / dx[i]).round();
                        (name, x0[i] as f64 + j as f64 * dx[i] as f64)
                    });
                    BUILTINS.with(|ctx| {
                        expression
                            .eval_with_context((&coords, (&params, ctx)))
                            .unwrap_or(f64::NAN) as F
                    })
                }));
            }
            let shape = if check_only { [1; D] } else { n };
            let v = analytic::sample(expr, &params, &shape, &x0, &dx, |v| v as F)?.into_raw_vec();
            return Ok(Box::new(move |x| {
                let mut k = 0;
                for i in 0..D {
                    k = k * n[i] + ((x[i] - x0[i]) / dx[i]).round() as usize;
                }
                v[k]
            }));
        }
        let (Some(model), None) = (&a.model, &a.expression) else {
            return Err("choose exactly one of model or expression".into());
        };
        let p = |key: &str| -> Result<F> {
            let v = *params
                .get(key)
                .ok_or_else(|| format!("missing parameter {key}"))? as F;
            if !v.is_finite() {
                return Err(format!("invalid parameter {key}").into());
            }
            Ok(v)
        };
        macro_rules! model {
            ($fun:ident $(,$arg:ident)*)=>{{
                $(let $arg=p(stringify!($arg))?;)*
                Box::new(move|x:[F;D]|pot::$fun(x.as_slice().try_into().unwrap() $(,$arg)*))
            }};
        }
        Ok(match (D, self.particles.len(), model.as_str()) {
            (1, 1, "soft_coulomb_1d") => model!(soft_coulomb_1d, z, a),
            (1, 1, "br_1e1d_inner") => model!(br_1e1d_inner),
            (1, 1, "br_1e1d_external") => model!(br_1e1d_external),
            (2, 1, "soft_coulomb_2d") => model!(soft_coulomb_2d, z, a),
            (2, 1, "oscillator_2d") => model!(oscillator_2d),
            (2, 1, "br_1e2d_inner") => model!(br_1e2d_inner),
            (2, 1, "br_1e2d_external") => model!(br_1e2d_external),
            (2, 2, "soft_coulomb_2e1d_interact") => model!(soft_coulomb_2e1d_interact, z, a, b),
            (2, 2, "br_2e1d") => model!(br_2e1d),
            (2, 2, "br_2e1d_com") => model!(br_2e1d_com),
            (3, 1, "oscillator_3d") => model!(oscillator_3d),
            (3, 1, "He_3d") => model!(He_3d),
            (4, 2, "soft_coulomb_2e2d_interact") => model!(soft_coulomb_2e2d_interact, z, a, b),
            (4, 2, "br_2e2d") => model!(br_2e2d),
            (4, 2, "br_2e2d_com") => model!(br_2e2d_com),
            _ => return Err(format!("unknown or incompatible atomic model {model}").into()),
        })
    }

    pub fn absorbing(&self) -> Result<AbsFn> {
        let Some(a) = &self.input.absorber else {
            return Ok(Box::new(|_| C::default()));
        };
        let alpha = self.input.val(&a.alpha)?;
        if alpha < 0. {
            return Err("negative absorber alpha".into());
        }
        if a.model == format!("absorbing_potential_{D}d_asim") {
            if a.region.len() != D {
                return Err("expected one absorber interval per axis".into());
            }
            let mut bounds = [[0.; 2]; D];
            for (dst, pair) in bounds.iter_mut().zip(&a.region) {
                *dst = [self.input.val(&pair[0])?, self.input.val(&pair[1])?];
                if dst[0] >= dst[1] {
                    return Err("empty absorber interval".into());
                }
            }
            return Ok(Box::new(move |x| {
                x.iter()
                    .zip(bounds)
                    .map(|(&v, b)| abs::absorbing_potential_1d_asim([v], b, alpha))
                    .sum()
            }));
        }
        if a.model != format!("absorbing_potential_{D}d") {
            return Err("unknown or incompatible absorbing potential".into());
        }
        let r = self.input.val(
            a.radius_absorber
                .as_ref()
                .ok_or("missing radius_absorber")?,
        )?;
        if r <= 0. {
            return Err("radius_absorber must be positive".into());
        }
        Ok(Box::new(move |x| {
            let radius = x.iter().map(|u| u * u).sum::<F>().sqrt();
            abs::absorbing_potential_1d([radius], r, alpha)
        }))
    }
}
