use crate::common::particle::Particle;
use crate::common::tspace::Tspace;
use crate::config::{C, F};

/// Трейт для операторов эволюции для SSFM в разных калибровках для одной частицы
pub trait GaugedEvolutionSSFM<const D: usize, AP, AB>
where
    AP: Fn([F; D]) -> F + Send + Sync, // функция для атомного потенциала
    AB: Fn([F; D]) -> C + Send + Sync,
{
    type WF;

    /// Действите оператором эволюции в координатном пространстве
    /// на половину временного шага
    fn x_evol_half(
        &self,
        particles: &[Particle],
        psi: &mut Self::WF,
        tcurrent: F,
        dt: F,
        potential: &AP,
        absorbing_potential: &AB,
    );

    /// Действите оператором эволюции в координатном пространстве
    /// на полный временной шаг
    fn x_evol(
        &self,
        particles: &[Particle],
        psi: &mut Self::WF,
        tcurrent: F,
        dt: F,
        potential: &AP,
        absorbing_potential: &AB,
    );

    /// Действите оператором эволюции в импульсном пространстве
    fn p_evol(&self, particles: &[Particle], psi: &mut Self::WF, tcurrent: F, dt: F);
}

/// Трейт для операторов эволюции для SSFM в разных калибровках для двух частиц
pub trait GaugedEvolutionSSFMtwoParticles<const D: usize, AP, AB>
where
    AP: Fn([F; D]) -> F + Send + Sync, // функция для атомного потенциала
    AB: Fn([F; D]) -> C + Send + Sync,
{
    // D -- полная размерность
    type WF;

    /// Действите оператором эволюции в координатном пространстве
    /// на половину временного шага
    fn x_evol_half_2particles(
        &self,
        particles: &[Particle; 2],
        psi: &mut Self::WF,
        tcurrent: F,
        dt: F,
        potential: &AP,
        absorbing_potential: &AB,
    );

    /// Действите оператором эволюции в координатном пространстве
    /// на полный временной шаг
    fn x_evol_2particles(
        &self,
        particles: &[Particle; 2],
        psi: &mut Self::WF,
        tcurrent: F,
        dt: F,
        potential: &AP,
        absorbing_potential: &AB,
    );

    /// Действите оператором эволюции в импульсном пространстве
    fn p_evol_2particles(&self, particles: &[Particle; 2], psi: &mut Self::WF, tcurrent: F, dt: F);
}

/// Трейт для SSFM
pub trait SSFM {
    type WF;

    /// Advances n_steps elementary steps. For a nonempty block, an optional
    /// callback sees the momentum state at the final time, including the last
    /// potential half-step. Requesting output does not alter the returned state.
    fn time_step_evol(
        &mut self,
        psi: &mut Self::WF,
        t: &mut Tspace,
        momentum_representation_callback: Option<&mut dyn FnMut(&Self::WF, &Tspace)>,
    );
}
