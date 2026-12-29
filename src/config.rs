use num_complex::Complex;

// тип данных: f64 или f32
#[cfg(not(feature = "double-precision"))]
pub type F = f32;
#[cfg(feature = "double-precision")]
pub type F = f64;

// комплексный тип данных, согласованный с Float
pub type C = Complex<F>;

// константы
pub const PI: F = std::f64::consts::PI as F;
pub const I: C = Complex::I;
