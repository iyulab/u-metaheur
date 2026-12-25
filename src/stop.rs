//! Why a run stopped.
//!
//! A best-so-far solution cut short by the time limit and one the search
//! finished look alike; only the run knows which it is. Every runner in this
//! crate reports one [`StopReason`], set where it stops.

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

/// Why a run stopped: the run's own account of the solution it returns.
///
/// The names follow the termination statuses of mathematical-programming
/// solvers (Gurobi `OPTIMAL` · `ITERATION_LIMIT` · `TIME_LIMIT` ·
/// `USER_OBJ_LIMIT` · `INTERRUPTED`) and MATLAB `ga`'s stall generations.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[cfg_attr(feature = "serde", serde(rename_all = "snake_case"))]
pub enum StopReason {
    /// The method ran to its own end: a schedule that cooled to its final
    /// temperature, a construction that tried every element.
    Completed,
    /// An exact method proved the solution optimal.
    Optimal,
    /// The solution met the target the caller set, so the search stopped
    /// there.
    TargetReached,
    /// The search spent its generation or iteration budget.
    IterationLimit,
    /// The search went its stall budget without improving its best
    /// solution, and stopped there.
    NoImprovement,
    /// The time limit ran out; the solution is the best found by then.
    TimeLimit,
    /// The caller cancelled the run; the solution is the best found by then.
    Cancelled,
}

impl StopReason {
    /// Every reason, in declaration order.
    pub const ALL: [Self; 7] = [
        Self::Completed,
        Self::Optimal,
        Self::TargetReached,
        Self::IterationLimit,
        Self::NoImprovement,
        Self::TimeLimit,
        Self::Cancelled,
    ];

    /// The wire name (`"time_limit"`, `"no_improvement"`, ...).
    pub fn name(self) -> &'static str {
        match self {
            Self::Completed => "completed",
            Self::Optimal => "optimal",
            Self::TargetReached => "target_reached",
            Self::IterationLimit => "iteration_limit",
            Self::NoImprovement => "no_improvement",
            Self::TimeLimit => "time_limit",
            Self::Cancelled => "cancelled",
        }
    }

    /// Whether the run ended on something other than its own course: the
    /// caller cancelled it or its time limit ran out.
    pub fn cut_short(self) -> bool {
        matches!(self, Self::TimeLimit | Self::Cancelled)
    }
}

/// A wall-clock budget counted from the start of a run: `time_limit_ms` of
/// the runner's config, `None` for no limit.
///
/// The runners hand it to the problem's own costly steps that run before
/// their loop -- [`GaProblem::initial_individuals`](crate::ga::GaProblem::initial_individuals)
/// -- so the time limit covers the whole run, not only the generations.
///
/// Read through `web_time`, which is `std::time` natively and
/// `performance.now()` in WebAssembly -- `std::time::Instant` panics there, so
/// a limit read through it could only be honoured natively.
///
/// ```
/// use u_metaheur::stop::Deadline;
///
/// assert!(!Deadline::start(None).passed());
/// assert!(!Deadline::start(Some(60_000)).passed());
/// ///
/// assert_eq!(Deadline::start(None).remaining_ms(), None);
/// assert!(Deadline::start(Some(60_000)).remaining_ms().unwrap() > 59_000);
/// assert_eq!(Deadline::start(Some(0)).remaining_ms(), Some(0));
///
/// assert_eq!(Deadline::start(None).elapsed_fraction(), None);
/// assert!(Deadline::start(Some(60_000)).elapsed_fraction().unwrap() < 0.01);
/// assert_eq!(Deadline::start(Some(0)).elapsed_fraction(), Some(1.0));
/// ```
#[derive(Debug, Clone, Copy)]
pub struct Deadline {
    start: web_time::Instant,
    limit_ms: Option<u64>,
}

impl Deadline {
    /// The budget `limit_ms`, starting now; `None` never passes.
    pub fn start(limit_ms: Option<u64>) -> Self {
        Self {
            start: web_time::Instant::now(),
            limit_ms,
        }
    }

    /// Whether the budget is spent.
    pub fn passed(&self) -> bool {
        self.limit_ms
            .is_some_and(|ms| self.start.elapsed().as_millis() >= u128::from(ms))
    }

    /// What is left of the budget in milliseconds, `None` when there is no limit (0 once it is
    /// spent): the limit to give a stage that runs the rest of the budget on its own clock.
    pub fn remaining_ms(&self) -> Option<u64> {
        self.limit_ms.map(|ms| {
            let spent = u64::try_from(self.start.elapsed().as_millis()).unwrap_or(u64::MAX);
            ms.saturating_sub(spent)
        })
    }

    /// The share of the budget that is spent, in `[0, 1]` (1 once it is spent), `None` when there
    /// is no limit: the position on a schedule that has to end exactly when the time does.
    pub fn elapsed_fraction(&self) -> Option<f64> {
        self.limit_ms.map(|ms| {
            if ms == 0 {
                return 1.0;
            }
            (self.start.elapsed().as_secs_f64() * 1000.0 / ms as f64).min(1.0)
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_are_distinct_snake_case() {
        let names: std::collections::HashSet<&str> =
            StopReason::ALL.iter().map(|r| r.name()).collect();
        assert_eq!(names.len(), StopReason::ALL.len());
        for name in names {
            assert!(name.chars().all(|c| c.is_ascii_lowercase() || c == '_'));
        }
    }
}
