//! Identical typed entry points for the 2D–4D tensor grids.
macro_rules! tensor_api {
    ($dim:ident, $d:literal, $solver:ident, $space:ident, $wave:ident) => {
        pub mod $dim {
            pub mod ecs_grid {
                pub use crate::crank_nicolson::dim1::ecs_grid::{ECSGrid1D, ECSParams};
            }
            pub mod propagator {
                use crate::{
                    common::{representation::Representation, tspace::Tspace},
                    crank_nicolson::{ECSParams, SolveStats, TensorCN},
                    $dim::{space::$space, wave_function::$wave},
                    C, F,
                };

                pub type $solver = TensorCN<$d>;
                impl TensorCN<$d> {
                    /// Unit masses, same ECS parameters on every axis.
                    pub fn new(x: &$space, params: ECSParams) -> Self {
                        Self::with_axes(x, [params; $d], [1.; $d])
                    }
                    /// One mass per coordinate, e.g. [m1,m1,m2,m2] for 2e2d.
                    pub fn with_axes(x: &$space, params: [ECSParams; $d], masses: [F; $d]) -> Self {
                        Self::build(x.x0, x.dx, x.n, params, masses)
                    }
                    pub fn init_wavefunction(
                        &self,
                        wf: &mut $wave,
                        f: impl Fn([F; $d]) -> C + Sync,
                    ) {
                        assert_eq!(wf.psi.shape(), &self.shape());
                        self.init(wf.psi.as_slice_mut().expect("standard layout"), f);
                        wf.representation = Representation::Position;
                    }
                    /// Squared norm with the ECS arc length measure, as in 1D.
                    pub fn compute_norm(&self, wf: &$wave) -> F {
                        assert_eq!(wf.psi.shape(), &self.shape());
                        self.norm_sq(wf.psi.as_slice().expect("standard layout"))
                    }
                    fn advance(
                        &mut self,
                        wf: &mut $wave,
                        t: &mut Tspace,
                        potential: impl Fn([C; $d], F) -> C + Sync,
                        a: [C; $d],
                        imaginary: bool,
                    ) -> Result<SolveStats, String> {
                        if wf.psi.shape() != &self.shape()
                            || wf.representation != Representation::Position
                            || (0..$d).any(|i| wf.x.grid[i] != self.axes[i].s)
                        {
                            return Err("CN expects its own position grid".into());
                        }
                        let data = wf.psi.as_slice_mut().ok_or("CN requires standard layout")?;
                        let stats =
                            self.step(data, t.dt, t.current + 0.5 * t.dt, potential, a, imaginary)?;
                        t.current += t.dt;
                        Ok(stats)
                    }
                    /// One full implicit step. A failed solve leaves the state and time unchanged.
                    pub fn propagate(
                        &mut self,
                        wf: &mut $wave,
                        t: &mut Tspace,
                        potential: impl Fn([C; $d], F) -> C + Sync,
                    ) -> Result<SolveStats, String> {
                        self.advance(wf, t, potential, [C::default(); $d], false)
                    }
                    /// H = sum (p²/2 - A p)/m + V. Supply A = -q A_field per axis.
                    pub fn propagate_velocity(
                        &mut self,
                        wf: &mut $wave,
                        t: &mut Tspace,
                        potential: impl Fn([C; $d], F) -> C + Sync,
                        vector: impl Fn(F) -> [C; $d],
                    ) -> Result<SolveStats, String> {
                        let a = vector(t.current + 0.5 * t.dt);
                        self.advance(wf, t, potential, a, false)
                    }
                    /// One imaginary-time step without renormalisation.
                    pub fn propagate_imaginary(
                        &mut self,
                        wf: &mut $wave,
                        t: &mut Tspace,
                        potential: impl Fn([C; $d], F) -> C + Sync,
                    ) -> Result<SolveStats, String> {
                        self.advance(wf, t, potential, [C::default(); $d], true)
                    }
                }
            }
            pub use propagator::$solver;
        }
    };
}
tensor_api!(dim2, 2, CrankNicolson2D, Xspace2D, WaveFunction2D);
tensor_api!(dim3, 3, CrankNicolson3D, Xspace3D, WaveFunction3D);
tensor_api!(dim4, 4, CrankNicolson4D, Xspace4D, WaveFunction4D);
