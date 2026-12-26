pub mod dim1;
mod tensor;
pub use dim1::ecs_grid::ECSParams;
pub use tensor::{SolveStats, TensorCN};
#[cfg(test)]
mod tests;
mod api;
pub use api::{dim2, dim3, dim4};
