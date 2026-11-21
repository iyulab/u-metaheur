//! ALNS configuration.

use crate::{ConfigError, TemperatureScale};
use std::ops::Bound::{Excluded, Included, Unbounded};

/// Configuration for the ALNS algorithm.
///
/// # Scoring
///
/// At each iteration the selected destroy/repair operator pair receives a score:
/// - `score_new_best` (sigma_1): found a new global best solution
/// - `score_improved` (sigma_2): improved the current solution
/// - `score_accepted` (sigma_3): accepted a worse solution (via SA criterion)
///
/// These scores are accumulated over a *segment* of `segment_length` iterations,
/// then used to update operator weights via exponential smoothing with
/// `reaction_factor` (rho).
///
/// # Acceptance Criterion
///
/// Uses Simulated Annealing: worse solutions are accepted with probability
/// `exp(-delta / temperature)`. Temperature starts at `initial_temperature`
/// and decays geometrically by `cooling_rate` each iteration.
///
/// By default the temperatures are multiples of the objective's own scale
/// ([`TemperatureScale::Calibrated`]): before the run, `samples` destroy/repair
/// candidates are drawn from the initial solution and `sigma` is the median amount
/// by which they are worse. `initial_temperature = 1` then accepts a typical
/// worsening with probability `1/e` whatever the unit of the cost, so the same
/// configuration serves a fitness of 0.3 and one of 3000. (Ropke & Pisinger
/// instead fix the start as `0.05 * initial cost / ln 2`; that needs a positive
/// cost, which a measured scale does not.) An absolute start, set with
/// [`with_temperature`](Self::with_temperature), is in the unit of the fitness: a
/// candidate worse by `delta` is accepted with probability
/// `exp(-delta / temperature)`, and a start far above the fitness differences
/// between neighbouring solutions accepts nearly every candidate -- a random walk
/// that only remembers the best.
///
/// `cooling_rate` is per iteration and independent of `max_iterations`: the
/// temperature reaches `min_temperature` after `ln(min / initial) / ln(rate)`
/// iterations, so pair them (`rate = (min / initial)^(1 / max_iterations)` ends
/// the schedule with the budget); a rate that leaves the run near its start for
/// the whole budget is a random walk to the last iteration. With a
/// [`time_limit_ms`](Self::time_limit_ms) the temperature is also held to the schedule
/// `initial * (min / initial)^(spent / limit)`, the lower of the two at every iteration: a run
/// that the clock stops cools to `min_temperature` by the deadline whatever its rate and
/// `max_iterations` (a run limited by time alone needs no estimate of how many iterations fit).
/// Without a limit the iteration rate alone decides, and a seeded run is reproducible.
///
/// # References
///
/// Ropke & Pisinger (2006), Section 3
///
/// # Examples
///
/// ```
/// use u_metaheur::alns::AlnsConfig;
///
/// let config = AlnsConfig::default()
///     .with_max_iterations(5000)
///     .with_segment_length(100)
///     .with_scores(33.0, 9.0, 3.0)
///     .with_seed(42);
/// ```
#[derive(Debug, Clone)]
pub struct AlnsConfig {
    /// Maximum number of iterations.
    pub max_iterations: usize,

    /// Segment length for weight updates.
    ///
    /// Operator weights are updated every `segment_length` iterations
    /// based on accumulated scores.
    pub segment_length: usize,

    /// Score for finding a new global best (sigma_1).
    pub score_new_best: f64,

    /// Score for improving the current solution (sigma_2).
    pub score_improved: f64,

    /// Score for accepting a worse solution (sigma_3).
    pub score_accepted: f64,

    /// Reaction factor (rho) for weight updates, in (0, 1].
    ///
    /// Controls how quickly weights adapt: higher = faster adaptation.
    /// Ropke & Pisinger suggest 0.1.
    pub reaction_factor: f64,

    /// Minimum operator weight (prevents operators from becoming unused).
    pub min_weight: f64,

    /// Minimum destroy degree (fraction of solution to destroy).
    pub min_destroy_degree: f64,

    /// Maximum destroy degree.
    pub max_destroy_degree: f64,

    /// What the temperatures are measured in (default: calibrated to the
    /// objective). [`with_temperature`](Self::with_temperature) sets an absolute
    /// temperature; [`with_relative_temperature`](Self::with_relative_temperature)
    /// a calibrated one.
    pub temperature_scale: TemperatureScale,

    /// Initial temperature for SA acceptance, in units of `temperature_scale`.
    pub initial_temperature: f64,

    /// Cooling rate for SA acceptance (geometric), in (0, 1).
    pub cooling_rate: f64,

    /// Minimum temperature (stops cooling below this), in the same unit.
    pub min_temperature: f64,

    /// Random seed for reproducibility.
    pub seed: Option<u64>,
    /// Wall-clock budget in milliseconds: the run stops once it is spent and
    /// returns the best solution found by then (`StopReason::TimeLimit`).
    /// `None` (the default) for no limit. With a limit the temperature also follows the clock:
    /// it is never warmer than a geometric schedule that reaches `min_temperature` exactly when
    /// the budget ends, so a run bounded by time cools as one bounded by iterations does.
    pub time_limit_ms: Option<u64>,
}

impl Default for AlnsConfig {
    fn default() -> Self {
        Self {
            max_iterations: 10000,
            segment_length: 100,
            score_new_best: 33.0,
            score_improved: 9.0,
            score_accepted: 3.0,
            reaction_factor: 0.1,
            min_weight: 0.01,
            min_destroy_degree: 0.1,
            max_destroy_degree: 0.4,
            temperature_scale: TemperatureScale::default(),
            initial_temperature: 1.0,
            cooling_rate: 0.9995,
            min_temperature: 1e-3,
            seed: None,
            time_limit_ms: None,
        }
    }
}

impl AlnsConfig {
    pub fn with_max_iterations(mut self, n: usize) -> Self {
        self.max_iterations = n;
        self
    }

    pub fn with_segment_length(mut self, n: usize) -> Self {
        self.segment_length = n.max(1);
        self
    }

    pub fn with_scores(mut self, new_best: f64, improved: f64, accepted: f64) -> Self {
        self.score_new_best = new_best;
        self.score_improved = improved;
        self.score_accepted = accepted;
        self
    }

    pub fn with_reaction_factor(mut self, rho: f64) -> Self {
        self.reaction_factor = rho;
        self
    }

    /// Sets the destroy degree range; [`validate`](Self::validate) requires
    /// `0 <= min <= max <= 1`.
    pub fn with_destroy_degree(mut self, min: f64, max: f64) -> Self {
        self.min_destroy_degree = min;
        self.max_destroy_degree = max;
        self
    }

    /// Sets the temperatures **in the unit of the fitness**
    /// ([`TemperatureScale::Absolute`]).
    pub fn with_temperature(mut self, initial: f64, cooling_rate: f64, min: f64) -> Self {
        self.temperature_scale = TemperatureScale::Absolute;
        self.initial_temperature = initial;
        self.cooling_rate = cooling_rate;
        self.min_temperature = min;
        self
    }

    /// Sets the temperatures as multiples of the fitness scale measured over
    /// `samples` candidates drawn from the initial solution
    /// ([`TemperatureScale::Calibrated`]).
    pub fn with_relative_temperature(
        mut self,
        initial: f64,
        cooling_rate: f64,
        min: f64,
        samples: usize,
    ) -> Self {
        self.temperature_scale = TemperatureScale::Calibrated { samples };
        self.initial_temperature = initial;
        self.cooling_rate = cooling_rate;
        self.min_temperature = min;
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Sets the wall-clock budget in milliseconds.
    pub fn with_time_limit_ms(mut self, ms: u64) -> Self {
        self.time_limit_ms = Some(ms);
        self
    }

    /// Validates the configuration.
    pub fn validate(&self) -> Result<(), ConfigError> {
        self.temperature_scale.validate()?;
        if self.time_limit_ms == Some(0) {
            return Err(ConfigError::out_of_range(
                "time_limit_ms",
                1.0..,
                0.0,
                "positive (or unset)",
            ));
        }
        if self.max_iterations == 0 {
            return Err(ConfigError::out_of_range(
                "max_iterations",
                1.0..,
                0.0,
                "at least 1",
            ));
        }
        if !(self.reaction_factor > 0.0 && self.reaction_factor <= 1.0) {
            return Err(ConfigError::out_of_range(
                "reaction_factor",
                (Excluded(0.0), Included(1.0)),
                self.reaction_factor,
                "in (0, 1]",
            ));
        }
        if !(self.cooling_rate > 0.0 && self.cooling_rate < 1.0) {
            return Err(ConfigError::out_of_range(
                "cooling_rate",
                (Excluded(0.0), Excluded(1.0)),
                self.cooling_rate,
                "in (0, 1)",
            ));
        }
        if !(self.initial_temperature > 0.0 && self.initial_temperature.is_finite()) {
            return Err(ConfigError::out_of_range(
                "initial_temperature",
                (Excluded(0.0), Unbounded),
                self.initial_temperature,
                "positive and finite",
            ));
        }
        if !(self.min_temperature > 0.0 && self.min_temperature.is_finite()) {
            return Err(ConfigError::out_of_range(
                "min_temperature",
                (Excluded(0.0), Unbounded),
                self.min_temperature,
                "positive and finite",
            ));
        }
        let (min, max) = (self.min_destroy_degree, self.max_destroy_degree);
        for (name, value) in [("min_destroy_degree", min), ("max_destroy_degree", max)] {
            if !(0.0..=1.0).contains(&value) {
                return Err(ConfigError::out_of_range(
                    name,
                    0.0..=1.0,
                    value,
                    "in [0, 1]",
                ));
            }
        }
        if min > max {
            return Err(ConfigError::out_of_range(
                "min_destroy_degree",
                0.0..=max,
                min,
                "in [0, max_destroy_degree]",
            ));
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_default_config() {
        let config = AlnsConfig::default();
        assert_eq!(config.max_iterations, 10000);
        assert_eq!(config.segment_length, 100);
        assert!((config.score_new_best - 33.0).abs() < 1e-10);
        assert!((config.reaction_factor - 0.1).abs() < 1e-10);
    }

    #[test]
    fn test_validate_ok() {
        assert!(AlnsConfig::default().validate().is_ok());
    }

    #[test]
    fn test_validate_bad_iterations() {
        let config = AlnsConfig {
            max_iterations: 0,
            ..Default::default()
        };
        assert!(config.validate().is_err());
    }

    #[test]
    fn test_validate_bad_reaction_factor() {
        let config = AlnsConfig::default().with_reaction_factor(0.0);
        assert!(config.validate().is_err());

        let config = AlnsConfig::default().with_reaction_factor(1.5);
        assert!(config.validate().is_err());
    }

    #[test]
    fn test_validate_bad_cooling_rate() {
        let config = AlnsConfig::default().with_temperature(100.0, 0.0, 0.01);
        assert!(config.validate().is_err());

        let config = AlnsConfig::default().with_temperature(100.0, 1.0, 0.01);
        assert!(config.validate().is_err());
    }

    #[test]
    fn test_builder_chain() {
        let config = AlnsConfig::default()
            .with_max_iterations(500)
            .with_segment_length(50)
            .with_scores(10.0, 5.0, 1.0)
            .with_reaction_factor(0.2)
            .with_destroy_degree(0.2, 0.5)
            .with_temperature(50.0, 0.999, 0.001)
            .with_seed(42);

        assert_eq!(config.max_iterations, 500);
        assert_eq!(config.segment_length, 50);
        assert!((config.score_new_best - 10.0).abs() < 1e-10);
        assert!((config.min_destroy_degree - 0.2).abs() < 1e-10);
        assert!((config.max_destroy_degree - 0.5).abs() < 1e-10);
        assert_eq!(config.seed, Some(42));
    }

    #[test]
    fn a_destroy_degree_range_out_of_order_or_bounds_is_refused() {
        for (min, max) in [(0.5, 0.2), (-0.1, 0.5), (0.1, 1.5), (f64::NAN, 0.5)] {
            let config = AlnsConfig::default().with_destroy_degree(min, max);
            assert!(config.validate().is_err(), "{min} {max}");
        }
        assert!(AlnsConfig::default()
            .with_destroy_degree(0.1, 0.4)
            .validate()
            .is_ok());
        // Above the maximum: the range is `[0, max_destroy_degree]`.
        assert_eq!(
            AlnsConfig::default()
                .with_destroy_degree(0.5, 0.2)
                .validate(),
            Err(ConfigError::OutOfRange {
                parameter: "min_destroy_degree",
                min: Some(0.0),
                max: Some(0.2),
                exclusive_min: None,
                exclusive_max: None,
                got: 0.5,
                range: "in [0, max_destroy_degree]",
            })
        );
    }
}
