pub mod ecs_grid;
pub mod propagator;

pub use ecs_grid::{ECSGrid1D, ECSParams};
pub use propagator::CrankNicolson1D;
