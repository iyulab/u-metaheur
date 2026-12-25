//! BRKGA configuration.

use crate::ConfigError;
use std::ops::Bound::{Excluded, Included};

/// Configuration for the BRKGA algorithm.
///
/// # Parameters
///
/// The three population fractions must satisfy:
/// `elite_fraction + mutant_fraction < 1.0`
///
/// The remaining fraction `1.0 - elite_fraction - mutant_fraction`
/// is filled by crossover offspring.
///
/// # Examples
///
/// ```
/// use u_metaheur::brkga::BrkgaConfig;
///
/// let config = BrkgaConfig::new(50) // 50 random keys
///     .with_population_size(200)
///     .with_elite_fraction(0.20)
///     .with_mutant_fraction(0.15)
///     .with_elite_inheritance_prob(0.70);
/// ```
#[derive(Debug, Clone)]
pub struct BrkgaConfig {
    /// Number of random keys per chromosome.
    pub chromosome_length: usize,

    /// Total population size.
    pub population_size: usize,

    /// Fraction of population preserved as elite (0.10–0.25 typical).
    pub elite_fraction: f64,

    /// Fraction of population replaced by random mutants (0.10–0.30 typical).
    pub mutant_fraction: f64,

    /// Probability that offspring inherits the elite parent's allele
    /// during biased uniform crossover (0.55–0.80 typical).
    ///
    /// Must be > 0.5 for the bias toward elite to be meaningful.
    pub elite_inheritance_prob: f64,

    /// Maximum number of generations.
    pub max_generations: usize,

    /// Generations with no improvement before stopping (0 to disable).
    pub stagnation_limit: usize,

    /// Whether to decode chromosomes in parallel using rayon.
    /// Read only with the crate's `parallel` feature; without it the run is
    /// sequential whatever this says.
    pub parallel: bool,

    /// Random seed for reproducibility.
    pub seed: Option<u64>,
    /// Wall-clock budget in milliseconds: the run stops once it is spent and
    /// returns the best solution found by then (`StopReason::TimeLimit`).
    /// `None` (the default) for no limit.
    pub time_limit_ms: Option<u64>,
}

impl BrkgaConfig {
    /// Creates a new configuration with the given chromosome length.
    pub fn new(chromosome_length: usize) -> Self {
        Self {
            chromosome_length,
            population_size: 100,
            elite_fraction: 0.20,
            mutant_fraction: 0.15,
            elite_inheritance_prob: 0.70,
            max_generations: 500,
            stagnation_limit: 50,
            parallel: true,
            seed: None,
            time_limit_ms: None,
        }
    }

    pub fn with_population_size(mut self, n: usize) -> Self {
        self.population_size = n;
        self
    }

    pub fn with_elite_fraction(mut self, f: f64) -> Self {
        self.elite_fraction = f;
        self
    }

    pub fn with_mutant_fraction(mut self, f: f64) -> Self {
        self.mutant_fraction = f;
        self
    }

    pub fn with_elite_inheritance_prob(mut self, p: f64) -> Self {
        self.elite_inheritance_prob = p;
        self
    }

    pub fn with_max_generations(mut self, n: usize) -> Self {
        self.max_generations = n;
        self
    }

    pub fn with_stagnation_limit(mut self, n: usize) -> Self {
        self.stagnation_limit = n;
        self
    }

    pub fn with_parallel(mut self, parallel: bool) -> Self {
        self.parallel = parallel;
        self
    }

    pub fn with_seed(mut self, seed: u64) -> Self {
        self.seed = Some(seed);
        self
    }

    /// Sets the wall-clock budget in milliseconds. The deadline is checked between individuals and
    /// generations, so one `decode` that outlasts the budget is not interrupted -- the least a run
    /// takes is one decode.
    pub fn with_time_limit_ms(mut self, ms: u64) -> Self {
        self.time_limit_ms = Some(ms);
        self
    }

    /// Validates the configuration.
    pub fn validate(&self) -> Result<(), ConfigError> {
        if self.time_limit_ms == Some(0) {
            return Err(ConfigError::out_of_range(
                "time_limit_ms",
                1.0..,
                0.0,
                "positive (or unset)",
            ));
        }
        if self.chromosome_length == 0 {
            return Err(ConfigError::out_of_range(
                "chromosome_length",
                1.0..,
                0.0,
                "at least 1",
            ));
        }
        if self.population_size < 3 {
            return Err(ConfigError::out_of_range(
                "population_size",
                3.0..,
                self.population_size as f64,
                "at least 3",
            ));
        }
        // Elites and mutants together leave room for offspring: the elites
        // take less than the whole population, the mutants less than the rest.
        if !(0.0..1.0).contains(&self.elite_fraction) {
            return Err(ConfigError::out_of_range(
                "elite_fraction",
                (Included(0.0), Excluded(1.0)),
                self.elite_fraction,
                "in [0, 1)",
            ));
        }
        let room = 1.0 - self.elite_fraction;
        if !(0.0..room).contains(&self.mutant_fraction) {
            return Err(ConfigError::out_of_range(
                "mutant_fraction",
                (Included(0.0), Excluded(room)),
                self.mutant_fraction,
                "in [0, 1 - elite_fraction)",
            ));
        }
        let elite_count = (self.population_size as f64 * self.elite_fraction) as usize;
        if elite_count == 0 {
            return Err(ConfigError::invalid(
                "elite_fraction",
                format!(
                    "too small for a population of {}: no elite individuals",
                    self.population_size
                ),
            ));
        }
        if !(self.elite_inheritance_prob > 0.5 && self.elite_inheritance_prob <= 1.0) {
            return Err(ConfigError::out_of_range(
                "elite_inheritance_prob",
                (Excluded(0.5), Included(1.0)),
                self.elite_inheritance_prob,
                "in (0.5, 1]",
            ));
        }
        if self.max_generations == 0 {
            return Err(ConfigError::out_of_range(
                "max_generations",
                1.0..,
                0.0,
                "at least 1",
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
        let config = BrkgaConfig::new(20);
        assert_eq!(config.chromosome_length, 20);
        assert_eq!(config.population_size, 100);
        assert!((config.elite_fraction - 0.20).abs() < 1e-10);
        assert!((config.mutant_fraction - 0.15).abs() < 1e-10);
        assert!((config.elite_inheritance_prob - 0.70).abs() < 1e-10);
    }

    #[test]
    fn test_validate_ok() {
        assert!(BrkgaConfig::new(10).validate().is_ok());
    }

    /// The mutants take less than what the elites leave: a range for
    /// `mutant_fraction` whose open upper end is `1 - elite_fraction`.
    #[test]
    fn test_validate_fractions_sum() {
        let config = BrkgaConfig::new(10)
            .with_elite_fraction(0.5)
            .with_mutant_fraction(0.75);
        assert_eq!(
            config.validate(),
            Err(ConfigError::OutOfRange {
                parameter: "mutant_fraction",
                min: Some(0.0),
                max: None,
                exclusive_min: None,
                exclusive_max: Some(0.5),
                got: 0.75,
                range: "in [0, 1 - elite_fraction)",
            })
        );
        // The elites alone may not fill the population either.
        let config = BrkgaConfig::new(10)
            .with_elite_fraction(1.0)
            .with_mutant_fraction(0.0);
        assert_eq!(
            config.validate(),
            Err(ConfigError::OutOfRange {
                parameter: "elite_fraction",
                min: Some(0.0),
                max: None,
                exclusive_min: None,
                exclusive_max: Some(1.0),
                got: 1.0,
                range: "in [0, 1)",
            })
        );
    }

    #[test]
    fn test_validate_zero_chromosome() {
        let config = BrkgaConfig::new(0);
        assert!(config.validate().is_err());
    }

    #[test]
    fn an_inheritance_probability_outside_its_range_is_refused_with_its_value() {
        for p in [0.3, 0.5, 1.2, f64::NAN] {
            let err = BrkgaConfig::new(10)
                .with_elite_inheritance_prob(p)
                .validate()
                .expect_err("outside (0.5, 1]");
            assert_eq!(err.parameter(), "elite_inheritance_prob");
            assert!(err.to_string().contains(&format!("got {p}")), "{err}");
            // (0.5, 1]: the lower end is open, the upper closed.
            assert!(
                matches!(
                    err,
                    ConfigError::OutOfRange {
                        min: None,
                        exclusive_min: Some(0.5),
                        max: Some(1.0),
                        exclusive_max: None,
                        ..
                    }
                ),
                "{err:?}"
            );
        }
        assert!(BrkgaConfig::new(10)
            .with_elite_inheritance_prob(1.0)
            .validate()
            .is_ok());
    }
}
