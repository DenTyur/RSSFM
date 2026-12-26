//! Shared sampler for the imaginary- and real-time scenarios.
use super::Result;
use ndarray::{ArrayD, IxDyn};
use rssfm::F;
use std::collections::BTreeMap;

pub fn sample<T: Default + Clone>(
    expression: &str,
    parameters: &BTreeMap<String, f64>,
    n: &[usize],
    x0: &[F],
    dx: &[F],
    convert: impl Fn(f64) -> T,
) -> Result<ArrayD<T>> {
    let expr: meval::Expr = expression.parse()?;
    let mut ctx = context(parameters)?;
    let mut v = ArrayD::default(IxDyn(n));
    for (idx, elem) in v.indexed_iter_mut() {
        for (axis, name) in ["x0", "x1", "x2", "x3"].iter().take(n.len()).enumerate() {
            ctx.var(*name, x0[axis] as f64 + idx[axis] as f64 * dx[axis] as f64);
        }
        let value = expr.eval_with_context(&ctx)?;
        if !(value as F).is_finite() {
            return Err(format!("nonfinite potential at {idx:?}").into());
        }
        *elem = convert(value);
    }
    Ok(v)
}

pub fn context(parameters: &BTreeMap<String, f64>) -> Result<meval::Context<'static>> {
    let mut ctx = meval::Context::new();
    for (name, &value) in parameters {
        if !value.is_finite()
            || !name.starts_with(|c: char| c.is_ascii_alphabetic())
            || !name.chars().all(|c| c.is_ascii_alphanumeric() || c == '_')
            || matches!(
                name.as_str(),
                "x0" | "x1" | "x2" | "x3" | "pi" | "e" | "expression" | "analitic_expression"
            )
        {
            return Err(format!("invalid or reserved parameter {name}").into());
        }
        ctx.var(name, value);
    }
    Ok(ctx)
}
