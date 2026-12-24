//! Core traits for ALNS.

use rand::Rng;

use crate::stop::Deadline;

/// A destroy operator removes elements from a solution.
///
/// Destroy operators partially disassemble a solution to create room
/// for improvement during the repair phase. The `degree` parameter
/// controls how much of the solution is destroyed (0.0 = none, 1.0 = all).
///
/// # References
///
/// Ropke & Pisinger (2006), Section 2
pub trait DestroyOperator<S>: Send + Sync {
    /// Returns a human-readable name for this operator.
    fn name(&self) -> &str;

    /// Destroys part of the solution.
    ///
    /// # Arguments
    /// * `solution` - The current solution to partially destroy
    /// * `degree` - Fraction of the solution to destroy, in [0, 1]
    /// * `rng` - Random number generator
    ///
    /// Returns the partially destroyed solution.
    fn destroy<R: Rng>(&self, solution: &S, degree: f64, rng: &mut R) -> S;

    /// Destroys part of the solution, giving up when `deadline` passes.
    ///
    /// The runner calls this, not [`destroy`](Self::destroy), so that a time limit holds
    /// even when one destroy takes longer than the whole budget -- the runner checks the
    /// deadline only between iterations. Returns `None` when the deadline passed before the
    /// destroy finished (the partial result is discarded and the run stops).
    ///
    /// The default ignores the deadline, which is right for an operator whose cost does
    /// not grow with the instance; override it (and let `destroy` call it with a deadline
    /// that never passes, `Deadline::start(None)`) when the cost does.
    fn destroy_within<R: Rng>(
        &self,
        solution: &S,
        degree: f64,
        rng: &mut R,
        deadline: &Deadline,
    ) -> Option<S> {
        let _ = deadline;
        Some(self.destroy(solution, degree, rng))
    }
}

/// A repair operator reconstructs a (partially destroyed) solution.
///
/// Repair operators fill in the gaps left by destroy operators,
/// ideally producing an improved solution.
///
/// # References
///
/// Ropke & Pisinger (2006), Section 2
pub trait RepairOperator<S>: Send + Sync {
    /// Returns a human-readable name for this operator.
    fn name(&self) -> &str;

    /// Repairs a partially destroyed solution.
    ///
    /// # Arguments
    /// * `solution` - The partially destroyed solution
    /// * `rng` - Random number generator
    ///
    /// Returns a complete (repaired) solution.
    fn repair<R: Rng>(&self, solution: &S, rng: &mut R) -> S;

    /// Repairs a partially destroyed solution, giving up when `deadline` passes.
    ///
    /// The runner calls this, not [`repair`](Self::repair), for the reason given at
    /// [`DestroyOperator::destroy_within`]: a repair that inserts one element at a time
    /// over a large instance can run far past the budget. Returns `None` when the deadline
    /// passed before the solution was complete.
    ///
    /// The default ignores the deadline; override it when the cost grows with the instance.
    fn repair_within<R: Rng>(&self, solution: &S, rng: &mut R, deadline: &Deadline) -> Option<S> {
        let _ = deadline;
        Some(self.repair(solution, rng))
    }
}

/// Defines an ALNS optimization problem.
///
/// The user implements initial solution generation and cost evaluation.
/// Destroy and repair operators are provided separately.
///
/// # Examples
///
/// ```ignore
/// struct TspProblem { distances: Vec<Vec<f64>> }
///
/// impl AlnsProblem for TspProblem {
///     type Solution = Vec<usize>;
///
///     fn initial_solution<R: Rng>(&self, rng: &mut R) -> Vec<usize> {
///         let mut tour: Vec<usize> = (0..self.distances.len()).collect();
///         u_numflow::random::shuffle(&mut tour, rng);
///         tour
///     }
///
///     fn cost(&self, tour: &Vec<usize>) -> f64 {
///         tour.windows(2).map(|w| self.distances[w[0]][w[1]]).sum()
///     }
/// }
/// ```
///
/// # References
///
/// Ropke & Pisinger (2006)
pub trait AlnsProblem: Send + Sync {
    /// The solution representation type.
    type Solution: Clone + Send;

    /// Creates a random initial solution.
    fn initial_solution<R: Rng>(&self, rng: &mut R) -> Self::Solution;

    /// Computes the cost of a solution. Lower is better.
    fn cost(&self, solution: &Self::Solution) -> f64;

    /// Improves a repaired solution before the runner prices it and decides whether to accept it
    /// -- a local search over what the iteration changed, which `previous` (the solution the
    /// iteration started from) tells.
    ///
    /// The runner calls this once an iteration. It does not call it for the candidates a
    /// calibrated temperature is measured from: the temperature is a multiple of what destroying
    /// and repairing costs, whether or not the problem has a local search. Stop and return the
    /// solution as it stands when `deadline` passes.
    ///
    /// The default returns `candidate` as it is.
    fn improve(
        &self,
        candidate: Self::Solution,
        previous: &Self::Solution,
        deadline: &Deadline,
    ) -> Self::Solution {
        let _ = (previous, deadline);
        candidate
    }
}
