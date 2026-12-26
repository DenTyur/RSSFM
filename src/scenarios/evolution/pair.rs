//! Conservative recognition of U1(r1) + U2(r2) + W(r2-r1).
//! Only the expression tree is used. Numerical agreement at a few sample
//! points cannot establish separability.
use super::*;
use meval::{
    tokenizer::{Operation, Token},
    Expr,
};
use rssfm::potentials::potentials as pot;

pub(super) enum PairPotential {
    Coulomb { z: F, a: F, b: F },
    Expressions([Vec<Expr>; 3]),
}

impl PairPotential {
    // The full expression/model has already been validated by Job::potential.
    pub fn from_job(job: &Job) -> Result<Option<Self>> {
        let dim = job.particles[0].dim;
        let cfg = &job.input.atomic;
        if let Some(expr) = &cfg.expression {
            return Ok(split(expr, dim).map(Self::Expressions));
        }
        let params = job.input.parameters()?;
        let (z, a, b) = match cfg.model.as_deref() {
            Some("soft_coulomb_2e1d_interact" | "soft_coulomb_2e2d_interact") => {
                (params["z"] as F, params["a"] as F, params["b"] as F)
            }
            Some("br_2e1d") => {
                let [a, b] = pot::BR_2E1D_SMOOTHING;
                (-1., a, b)
            }
            Some("br_2e2d") => {
                let [a, b] = pot::BR_2E2D_SMOOTHING;
                (-1., a, b)
            }
            _ => return Ok(None),
        };
        Ok(Some(Self::Coulomb { z, a, b }))
    }

    // For W put the first particle at the origin and the second at the
    // requested difference. The sign of an odd interaction is preserved.
    pub fn value(&self, part: usize, r: &[f64], ctx: &mut meval::Context) -> Result<F> {
        let value = match self {
            Self::Coulomb { z, a, b } => {
                let (charge, width) = if part == 2 { (1., *b) } else { (*z, *a) };
                if r.len() == 1 {
                    pot::soft_coulomb_1d([r[0] as F], charge, width)
                } else {
                    pot::soft_coulomb_2d([r[0] as F, r[1] as F], charge, width)
                }
            }
            Self::Expressions(terms) => {
                for (i, key) in ["x0", "x1", "x2", "x3"]
                    .iter()
                    .take(2 * r.len())
                    .enumerate()
                {
                    ctx.var(
                        *key,
                        if i / r.len() == part.min(1) {
                            r[i % r.len()]
                        } else {
                            0.
                        },
                    );
                }
                let mut v = 0.;
                for expr in &terms[part] {
                    v += expr.eval_with_context(&*ctx)?;
                }
                v as F
            }
        };
        if !value.is_finite() {
            return Err(format!("nonfinite pair term {part} at {r:?}").into());
        }
        Ok(value)
    }
}

// Split only at binary + and - at depth zero. Reject ambiguous input.
// meval supplies the RPN tokens used to check each term below.
fn split(source: &str, dim: usize) -> Option<[Vec<Expr>; 3]> {
    let mut groups: [Vec<Expr>; 3] = Default::default();
    let mut depth = 0;
    let mut start = 0;
    for (pos, c) in source.char_indices() {
        match c {
            '(' => depth += 1,
            ')' => depth -= 1,
            '+' | '-' if depth == 0 => {
                let prefix = source[start..pos].trim();
                if prefix.is_empty() || prefix.ends_with(['+', '-', '*', '/', '^', '%']) {
                    continue;
                }
                if prefix.ends_with(['e', 'E'])
                    && source[pos + 1..].starts_with(|c: char| c.is_ascii_digit())
                {
                    // Could be a constant named e or an exponent. Do not
                    // transform a valid expression into a different one.
                    return None;
                }
                push_term(&mut groups, prefix, dim)?;
                start = pos;
            }
            _ => {}
        }
    }
    push_term(&mut groups, &source[start..], dim)?;
    Some(groups)
}

fn push_term(groups: &mut [Vec<Expr>; 3], source: &str, dim: usize) -> Option<()> {
    let expr: Expr = source.parse().ok()?;
    let axis = |token: &Token| match token {
        Token::Var(name) => ["x0", "x1", "x2", "x3"].iter().position(|&s| s == name),
        _ => None,
    };
    let mut group = None;
    let mut i = 0;
    while i < expr.len() {
        let Some(a) = axis(&expr[i]) else {
            i += 1;
            continue;
        };
        let mut next = a / dim;
        if i + 2 < expr.len()
            && expr[i + 2] == Token::Binary(Operation::Minus)
            && axis(&expr[i + 1]).is_some_and(|b| a.abs_diff(b) == dim)
        {
            next = 2;
            i += 2;
        }
        if group.replace(next).is_some_and(|old| old != next) {
            return None;
        }
        i += 1;
    }
    groups[group.unwrap_or(0)].push(expr);
    Some(())
}
