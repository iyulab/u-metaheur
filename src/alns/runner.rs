//! ALNS execution loop.

use super::config::AlnsConfig;
use super::types::{AlnsProblem, DestroyOperator, RepairOperator};
use crate::temperature::cost_scale;
use crate::{ConfigError, StopReason, TemperatureScale};
use rand::{Rng, RngExt};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use u_numflow::random::create_rng;

/// Result of an ALNS optimization run.
#[derive(Debug, Clone)]
pub struct AlnsResult<S: Clone> {
    /// The best solution found.
    pub best: S,

    /// Cost of the best solution.
    pub best_cost: f64,

    /// Total number of iterations.
    pub iterations: usize,

    /// Number of improvements found.
    pub improvements: usize,

    /// Final temperature.
    pub final_temperature: f64,

    /// The cost scale the configured temperatures were multiplied by: the
    /// measured `sigma` of a calibrated run, `1` for an absolute one. The
    /// temperatures in this result are already in the unit of the cost.
    pub temperature_unit: f64,

    /// Why the run stopped: its iteration budget or a cancel.
    pub stop_reason: StopReason,

    /// Final destroy operator weights.
    pub destroy_weights: Vec<f64>,

    /// Final repair operator weights.
    pub repair_weights: Vec<f64>,

    /// Best cost sampled at regular intervals.
    pub cost_history: Vec<f64>,
}

/// Tracks per-operator statistics for adaptive weight updates.
#[derive(Debug, Clone)]
struct OperatorStats {
    weight: f64,
    segment_score: f64,
    segment_uses: usize,
}

impl OperatorStats {
    fn new() -> Self {
        Self {
            weight: 1.0,
            segment_score: 0.0,
            segment_uses: 0,
        }
    }

    fn record(&mut self, score: f64) {
        self.segment_score += score;
        self.segment_uses += 1;
    }

    /// Update weight using exponential smoothing at end of segment.
    ///
    /// w_new = w * (1 - rho) + rho * (pi_j / theta_j)
    ///
    /// where pi_j = accumulated score, theta_j = times used in segment.
    ///
    /// Reference: Ropke & Pisinger (2006), Equation (1)
    fn update_weight(&mut self, reaction_factor: f64, min_weight: f64) {
        if self.segment_uses > 0 {
            let avg_score = self.segment_score / self.segment_uses as f64;
            self.weight = self.weight * (1.0 - reaction_factor) + avg_score * reaction_factor;
            self.weight = self.weight.max(min_weight);
        }
        self.segment_score = 0.0;
        self.segment_uses = 0;
    }
}

/// Select an operator index using roulette wheel selection on weights.
fn roulette_select<R: Rng>(weights: &[OperatorStats], rng: &mut R) -> usize {
    let total: f64 = weights.iter().map(|s| s.weight).sum();
    if total <= 0.0 || weights.is_empty() {
        return 0;
    }

    let mut roll = rng.random_range(0.0..total);
    for (i, stat) in weights.iter().enumerate() {
        roll -= stat.weight;
        if roll <= 0.0 {
            return i;
        }
    }
    weights.len() - 1
}

/// Executes the ALNS algorithm.
pub struct AlnsRunner;

impl AlnsRunner {
    /// Runs ALNS optimization.
    ///
    /// # Arguments
    /// * `problem` - The problem definition (initial solution + cost)
    /// * `destroy_ops` - Slice of destroy operators
    /// * `repair_ops` - Slice of repair operators
    /// * `config` - Algorithm configuration
    ///
    /// # Errors
    /// Returns an error if the configuration is invalid or operator slices are empty.
    pub fn run<P, D, R>(
        problem: &P,
        destroy_ops: &[D],
        repair_ops: &[R],
        config: &AlnsConfig,
    ) -> Result<AlnsResult<P::Solution>, ConfigError>
    where
        P: AlnsProblem,
        D: DestroyOperator<P::Solution>,
        R: RepairOperator<P::Solution>,
    {
        Self::run_with_cancel(problem, destroy_ops, repair_ops, config, None)
    }

    /// Runs ALNS with an optional cancellation token.
    ///
    /// # Errors
    /// Returns an error if the configuration is invalid or operator slices are empty.
    pub fn run_with_cancel<P, D, RP>(
        problem: &P,
        destroy_ops: &[D],
        repair_ops: &[RP],
        config: &AlnsConfig,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<AlnsResult<P::Solution>, ConfigError>
    where
        P: AlnsProblem,
        D: DestroyOperator<P::Solution>,
        RP: RepairOperator<P::Solution>,
    {
        config.validate()?;
        if destroy_ops.is_empty() {
            return Err(ConfigError::invalid(
                "destroy_ops",
                "at least one destroy operator required",
            ));
        }
        if repair_ops.is_empty() {
            return Err(ConfigError::invalid(
                "repair_ops",
                "at least one repair operator required",
            ));
        }

        // The budget covers the whole run: the initial solution and any
        // calibration count against it, as the loop does.
        let deadline = crate::stop::Deadline::start(config.time_limit_ms);

        let mut rng = match config.seed {
            Some(seed) => create_rng(seed),
            None => create_rng(rand::random()),
        };

        // Initialize
        let mut current = problem.initial_solution(&mut rng);
        let mut current_cost = problem.cost(&current);
        let mut best = current.clone();
        let mut best_cost = current_cost;

        let mut destroy_stats: Vec<OperatorStats> =
            destroy_ops.iter().map(|_| OperatorStats::new()).collect();
        let mut repair_stats: Vec<OperatorStats> =
            repair_ops.iter().map(|_| OperatorStats::new()).collect();

        // Temperatures are configured in units of `scale` (1 when absolute):
        // candidates drawn from the initial solution, not applied, measure it.
        let scale = match config.temperature_scale {
            TemperatureScale::Absolute => 1.0,
            TemperatureScale::Calibrated { samples } => cost_scale(
                (0..samples)
                    .take_while(|_| !deadline.passed())
                    .map_while(|_| {
                        let d_idx = roulette_select(&destroy_stats, &mut rng);
                        let r_idx = roulette_select(&repair_stats, &mut rng);
                        let degree =
                            rng.random_range(config.min_destroy_degree..=config.max_destroy_degree);
                        let destroyed = destroy_ops[d_idx]
                            .destroy_within(&current, degree, &mut rng, &deadline)?;
                        let candidate =
                            repair_ops[r_idx].repair_within(&destroyed, &mut rng, &deadline)?;
                        Some(problem.cost(&candidate) - current_cost)
                    }),
            ),
        };
        let min_temperature = config.min_temperature * scale;
        let initial_temperature = config.initial_temperature * scale;
        let mut temperature = initial_temperature;
        let mut improvements = 0usize;
        let mut stop_reason = StopReason::IterationLimit;
        let mut iterations = config.max_iterations;

        // Cost history
        let history_interval = config.segment_length.max(1);
        let mut cost_history = Vec::new();
        cost_history.push(best_cost);

        for iteration in 0..config.max_iterations {
            if let Some(ref flag) = cancel {
                if flag.load(Ordering::Relaxed) {
                    stop_reason = StopReason::Cancelled;
                    iterations = iteration;
                    break;
                }
            }
            if deadline.passed() {
                stop_reason = StopReason::TimeLimit;
                iterations = iteration;
                break;
            }

            // Select operators via roulette wheel
            let d_idx = roulette_select(&destroy_stats, &mut rng);
            let r_idx = roulette_select(&repair_stats, &mut rng);

            // Determine destroy degree: `[min, max]`, the range the settings
            // check accepts -- equal ends are a fixed degree.
            let degree = rng.random_range(config.min_destroy_degree..=config.max_destroy_degree);

            // Destroy then repair
            // One destroy or repair can outlast the whole budget on a large instance, so the
            // operators watch the deadline themselves; a half-built candidate is dropped.
            let Some(destroyed) =
                destroy_ops[d_idx].destroy_within(&current, degree, &mut rng, &deadline)
            else {
                stop_reason = StopReason::TimeLimit;
                iterations = iteration;
                break;
            };
            let Some(candidate) = repair_ops[r_idx].repair_within(&destroyed, &mut rng, &deadline)
            else {
                stop_reason = StopReason::TimeLimit;
                iterations = iteration;
                break;
            };
            let candidate = problem.improve(candidate, &current, &deadline);
            let candidate_cost = problem.cost(&candidate);

            // Determine score and acceptance
            let (accepted, score) = if candidate_cost < best_cost {
                // New global best (sigma_1)
                best = candidate.clone();
                best_cost = candidate_cost;
                improvements += 1;
                (true, config.score_new_best)
            } else if candidate_cost < current_cost {
                // Better than current (sigma_2)
                (true, config.score_improved)
            } else {
                // SA acceptance criterion
                let delta = candidate_cost - current_cost;
                let accept_prob = if temperature > 0.0 {
                    (-delta / temperature).exp()
                } else {
                    0.0
                };
                if rng.random_range(0.0..1.0) < accept_prob {
                    (true, config.score_accepted)
                } else {
                    (false, 0.0)
                }
            };

            if accepted {
                current = candidate;
                current_cost = candidate_cost;
            }

            // Record operator usage
            destroy_stats[d_idx].record(score);
            repair_stats[r_idx].record(score);

            // Cool down: by the iteration rate, and no warmer than the clock allows when the run
            // has a time limit -- the temperature then reaches its floor when the time ends, as it
            // does when the iterations end, whichever limit comes first.
            temperature *= config.cooling_rate;
            if let Some(spent) = deadline.elapsed_fraction() {
                temperature = temperature.min(clock_temperature(
                    initial_temperature,
                    min_temperature,
                    spent,
                ));
            }
            temperature = temperature.max(min_temperature);

            // End-of-segment weight update
            if (iteration + 1) % config.segment_length == 0 {
                for stat in &mut destroy_stats {
                    stat.update_weight(config.reaction_factor, config.min_weight);
                }
                for stat in &mut repair_stats {
                    stat.update_weight(config.reaction_factor, config.min_weight);
                }
            }

            // Record history
            if (iteration + 1).is_multiple_of(history_interval) {
                cost_history.push(best_cost);
            }
        }

        // Final history entry
        if cost_history
            .last()
            .is_none_or(|&last| (last - best_cost).abs() > 1e-15)
        {
            cost_history.push(best_cost);
        }

        Ok(AlnsResult {
            best,
            best_cost,
            iterations,
            improvements,
            final_temperature: temperature,
            temperature_unit: scale,
            stop_reason,
            destroy_weights: destroy_stats.iter().map(|s| s.weight).collect(),
            repair_weights: repair_stats.iter().map(|s| s.weight).collect(),
            cost_history,
        })
    }
}

/// The temperature on a geometric schedule from `initial` to `floor` that is `spent` of the way
/// through its time (`spent` in `[0, 1]`).
fn clock_temperature(initial: f64, floor: f64, spent: f64) -> f64 {
    initial * (floor / initial).powf(spent)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::alns::AlnsConfig;

    // ---- Set Cover Minimization ----
    // Solution: Vec<bool> (which elements to include)
    // Cost: negative count of true bits (minimize = maximize count)

    struct SubsetProblem {
        n: usize,
    }

    impl AlnsProblem for SubsetProblem {
        type Solution = Vec<bool>;

        fn initial_solution<R: Rng>(&self, rng: &mut R) -> Vec<bool> {
            (0..self.n).map(|_| rng.random_bool(0.5)).collect()
        }

        fn cost(&self, solution: &Vec<bool>) -> f64 {
            let count = solution.iter().filter(|&&b| b).count();
            -(count as f64)
        }
    }

    // Destroy: randomly flip some true bits to false
    struct RandomDestroy;

    impl DestroyOperator<Vec<bool>> for RandomDestroy {
        fn name(&self) -> &str {
            "random"
        }

        fn destroy<R: Rng>(&self, solution: &Vec<bool>, degree: f64, rng: &mut R) -> Vec<bool> {
            let mut result = solution.clone();
            for bit in &mut result {
                if *bit && rng.random_range(0.0..1.0) < degree {
                    *bit = false;
                }
            }
            result
        }
    }

    // Destroy: flip the "worst" (biased toward more removals) bits
    struct WorstDestroy;

    impl DestroyOperator<Vec<bool>> for WorstDestroy {
        fn name(&self) -> &str {
            "worst"
        }

        fn destroy<R: Rng>(&self, solution: &Vec<bool>, degree: f64, rng: &mut R) -> Vec<bool> {
            let mut result = solution.clone();
            let n_remove = (result.len() as f64 * degree).ceil() as usize;
            let mut removed = 0;
            for bit in &mut result {
                if *bit && removed < n_remove && rng.random_range(0.0..1.0) < 0.7 {
                    *bit = false;
                    removed += 1;
                }
            }
            result
        }
    }

    // Repair: randomly flip some false bits to true
    struct GreedyRepair;

    impl RepairOperator<Vec<bool>> for GreedyRepair {
        fn name(&self) -> &str {
            "greedy"
        }

        fn repair<R: Rng>(&self, solution: &Vec<bool>, rng: &mut R) -> Vec<bool> {
            let mut result = solution.clone();
            for bit in &mut result {
                if !*bit && rng.random_range(0.0..1.0) < 0.6 {
                    *bit = true;
                }
            }
            result
        }
    }

    // Repair: flip all false to true
    struct FullRepair;

    impl RepairOperator<Vec<bool>> for FullRepair {
        fn name(&self) -> &str {
            "full"
        }

        fn repair<R: Rng>(&self, solution: &Vec<bool>, _rng: &mut R) -> Vec<bool> {
            let mut result = solution.clone();
            result.fill(true);
            result
        }
    }

    // Enum dispatch for multiple destroy operators
    enum TestDestroy {
        Random(RandomDestroy),
        Worst(WorstDestroy),
    }

    impl DestroyOperator<Vec<bool>> for TestDestroy {
        fn name(&self) -> &str {
            match self {
                TestDestroy::Random(d) => d.name(),
                TestDestroy::Worst(d) => d.name(),
            }
        }

        fn destroy<R: Rng>(&self, solution: &Vec<bool>, degree: f64, rng: &mut R) -> Vec<bool> {
            match self {
                TestDestroy::Random(d) => d.destroy(solution, degree, rng),
                TestDestroy::Worst(d) => d.destroy(solution, degree, rng),
            }
        }
    }

    // Enum dispatch for multiple repair operators
    enum TestRepair {
        Greedy(GreedyRepair),
        Full(FullRepair),
    }

    impl RepairOperator<Vec<bool>> for TestRepair {
        fn name(&self) -> &str {
            match self {
                TestRepair::Greedy(r) => r.name(),
                TestRepair::Full(r) => r.name(),
            }
        }

        fn repair<R: Rng>(&self, solution: &Vec<bool>, rng: &mut R) -> Vec<bool> {
            match self {
                TestRepair::Greedy(r) => r.repair(solution, rng),
                TestRepair::Full(r) => r.repair(solution, rng),
            }
        }
    }

    #[test]
    fn test_alns_basic() {
        let problem = SubsetProblem { n: 20 };
        let destroy_ops = [
            TestDestroy::Random(RandomDestroy),
            TestDestroy::Worst(WorstDestroy),
        ];
        let repair_ops = [
            TestRepair::Greedy(GreedyRepair),
            TestRepair::Full(FullRepair),
        ];

        let config = AlnsConfig::default().with_max_iterations(500).with_seed(42);

        let result = AlnsRunner::run(&problem, &destroy_ops, &repair_ops, &config).unwrap();

        // With FullRepair available, should find all-true (cost = -20)
        assert!(
            result.best_cost <= -15.0,
            "expected cost <= -15, got {}",
            result.best_cost
        );
        assert_eq!(result.iterations, 500);
    }

    /// The same problem with every cost multiplied by `factor`.
    struct Scaled {
        inner: SubsetProblem,
        factor: f64,
    }

    impl AlnsProblem for Scaled {
        type Solution = Vec<bool>;

        fn initial_solution<R: Rng>(&self, rng: &mut R) -> Vec<bool> {
            self.inner.initial_solution(rng)
        }

        fn cost(&self, solution: &Vec<bool>) -> f64 {
            self.inner.cost(solution) * self.factor
        }
    }

    /// A calibrated temperature is relative to the objective: the same
    /// configuration on the same problem with every cost multiplied by a power
    /// of two (exact in floating point) follows the same trajectory.
    #[test]
    fn a_calibrated_run_does_not_depend_on_the_unit_of_the_cost() {
        let destroy_ops = [
            TestDestroy::Random(RandomDestroy),
            TestDestroy::Worst(WorstDestroy),
        ];
        let repair_ops = [TestRepair::Greedy(GreedyRepair)];
        let config = AlnsConfig::default().with_max_iterations(400).with_seed(11);
        let run = |factor: f64| {
            let problem = Scaled {
                inner: SubsetProblem { n: 24 },
                factor,
            };
            AlnsRunner::run(&problem, &destroy_ops, &repair_ops, &config).unwrap()
        };
        let (small, large) = (run(1.0), run(1024.0));
        assert_eq!(small.best, large.best);
        assert_eq!(small.improvements, large.improvements);
        assert_eq!(small.best_cost * 1024.0, large.best_cost);
        assert_eq!(small.temperature_unit * 1024.0, large.temperature_unit);
    }

    /// An absolute temperature is used as configured.
    #[test]
    fn an_absolute_temperature_is_in_the_unit_of_the_cost() {
        let problem = SubsetProblem { n: 12 };
        let destroy_ops = [TestDestroy::Random(RandomDestroy)];
        let repair_ops = [TestRepair::Greedy(GreedyRepair)];
        let config = AlnsConfig::default()
            .with_max_iterations(50)
            .with_temperature(7.0, 0.99, 0.5)
            .with_seed(3);
        let result = AlnsRunner::run(&problem, &destroy_ops, &repair_ops, &config).unwrap();
        assert_eq!(result.temperature_unit, 1.0);
        assert!(result.final_temperature <= 7.0 && result.final_temperature >= 0.5);
    }

    /// Equal ends are a fixed degree, which the settings check accepts: the
    /// run must draw that degree, not refuse to sample an empty range.
    #[test]
    fn a_fixed_destroy_degree_runs() {
        let problem = SubsetProblem { n: 10 };
        let destroy_ops = [TestDestroy::Random(RandomDestroy)];
        let repair_ops = [TestRepair::Greedy(GreedyRepair)];
        let config = AlnsConfig::default()
            .with_max_iterations(20)
            .with_destroy_degree(0.3, 0.3)
            .with_seed(7);
        assert!(config.validate().is_ok());
        let result = AlnsRunner::run(&problem, &destroy_ops, &repair_ops, &config)
            .expect("a fixed degree is a valid setting");
        assert_eq!(result.iterations, 20);
    }

    #[test]
    fn test_alns_weight_adaptation() {
        let problem = SubsetProblem { n: 20 };
        let destroy_ops = [
            TestDestroy::Random(RandomDestroy),
            TestDestroy::Worst(WorstDestroy),
        ];
        let repair_ops = [
            TestRepair::Greedy(GreedyRepair),
            TestRepair::Full(FullRepair),
        ];

        let config = AlnsConfig::default()
            .with_max_iterations(500)
            .with_segment_length(50)
            .with_reaction_factor(0.5)
            .with_seed(42);

        let result = AlnsRunner::run(&problem, &destroy_ops, &repair_ops, &config).unwrap();

        assert_eq!(result.destroy_weights.len(), 2);
        assert_eq!(result.repair_weights.len(), 2);

        for &w in &result.destroy_weights {
            assert!(w >= config.min_weight, "weight {w} below min");
        }
        for &w in &result.repair_weights {
            assert!(w >= config.min_weight, "weight {w} below min");
        }
    }

    #[test]
    fn test_alns_time_limit() {
        let problem = SubsetProblem { n: 20 };
        let destroy_ops = [RandomDestroy];
        let repair_ops = [GreedyRepair];
        let config = AlnsConfig::default()
            .with_max_iterations(usize::MAX)
            .with_time_limit_ms(20)
            .with_seed(42);
        let result = AlnsRunner::run(&problem, &destroy_ops, &repair_ops, &config).unwrap();
        assert_eq!(result.stop_reason, StopReason::TimeLimit);
        assert!(AlnsConfig::default()
            .with_time_limit_ms(0)
            .validate()
            .is_err());
    }

    /// `GreedyRepair` taking 10 ms a call.
    struct SlowRepair;

    impl RepairOperator<Vec<bool>> for SlowRepair {
        fn name(&self) -> &str {
            "slow"
        }

        fn repair<R: Rng>(&self, solution: &Vec<bool>, rng: &mut R) -> Vec<bool> {
            std::thread::sleep(std::time::Duration::from_millis(10));
            GreedyRepair.repair(solution, rng)
        }
    }

    /// The limit covers the temperature calibration too: its 50 default
    /// samples at 10 ms are 0.5 s before the first iteration.
    #[test]
    fn test_alns_time_limit_reaches_the_calibration() {
        let config = AlnsConfig::default()
            .with_max_iterations(usize::MAX)
            .with_time_limit_ms(50)
            .with_seed(42);
        let start = std::time::Instant::now();
        let result = AlnsRunner::run(
            &SubsetProblem { n: 20 },
            &[RandomDestroy],
            &[SlowRepair],
            &config,
        )
        .unwrap();
        let elapsed = start.elapsed();
        assert_eq!(result.stop_reason, StopReason::TimeLimit);
        assert!(elapsed.as_millis() < 300, "{elapsed:?}");
    }

    /// A repair that takes a whole second unless its deadline stops it: it works in 5 ms
    /// steps and checks the deadline between them, as an operator over a large instance does.
    struct EndlessRepair;

    impl RepairOperator<Vec<bool>> for EndlessRepair {
        fn name(&self) -> &str {
            "endless"
        }

        fn repair<R: Rng>(&self, solution: &Vec<bool>, rng: &mut R) -> Vec<bool> {
            self.repair_within(solution, rng, &crate::stop::Deadline::start(None))
                .expect("no deadline")
        }

        fn repair_within<R: Rng>(
            &self,
            solution: &Vec<bool>,
            _rng: &mut R,
            deadline: &crate::stop::Deadline,
        ) -> Option<Vec<bool>> {
            for _ in 0..200 {
                if deadline.passed() {
                    return None;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            Some(solution.clone())
        }
    }

    /// The limit holds when one repair outlasts the whole budget, in the loop and in the
    /// temperature calibration alike: the run stops inside that repair and keeps the best it has.
    #[test]
    fn test_alns_time_limit_reaches_into_a_repair() {
        for calibrated in [true, false] {
            let mut config = AlnsConfig::default()
                .with_max_iterations(usize::MAX)
                .with_time_limit_ms(50)
                .with_seed(42);
            if !calibrated {
                config = config.with_temperature(1.0, 0.99, 0.01);
            }
            let start = std::time::Instant::now();
            let result = AlnsRunner::run(
                &SubsetProblem { n: 20 },
                &[RandomDestroy],
                &[EndlessRepair],
                &config,
            )
            .unwrap();
            let elapsed = start.elapsed();
            assert_eq!(result.stop_reason, StopReason::TimeLimit, "{calibrated}");
            // Without the deadline in the repair this is the second a repair takes.
            assert!(elapsed.as_millis() < 400, "{calibrated}: {elapsed:?}");
            assert!(result.best_cost.is_finite());
        }
    }

    #[test]
    fn test_alns_cancellation() {
        let problem = SubsetProblem { n: 20 };
        let destroy_ops = [RandomDestroy];
        let repair_ops = [GreedyRepair];

        let config = AlnsConfig::default()
            .with_max_iterations(1_000_000)
            .with_seed(42);

        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_clone = cancel.clone();
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(10));
            cancel_clone.store(true, Ordering::Relaxed);
        });

        let result =
            AlnsRunner::run_with_cancel(&problem, &destroy_ops, &repair_ops, &config, Some(cancel))
                .unwrap();
        assert_eq!(result.stop_reason, StopReason::Cancelled);
    }

    #[test]
    fn test_alns_cost_history_non_increasing() {
        let problem = SubsetProblem { n: 10 };
        let destroy_ops = [RandomDestroy];
        let repair_ops = [GreedyRepair];

        let config = AlnsConfig::default()
            .with_max_iterations(500)
            .with_segment_length(50)
            .with_seed(42);

        let result = AlnsRunner::run(&problem, &destroy_ops, &repair_ops, &config).unwrap();

        for window in result.cost_history.windows(2) {
            assert!(
                window[1] <= window[0] + 1e-10,
                "best cost history should be non-increasing: {} > {}",
                window[1],
                window[0]
            );
        }
    }

    #[test]
    fn test_alns_improvements_counted() {
        let problem = SubsetProblem { n: 10 };
        let destroy_ops = [RandomDestroy];
        let repair_ops = [FullRepair];

        let config = AlnsConfig::default().with_max_iterations(200).with_seed(42);

        let result = AlnsRunner::run(&problem, &destroy_ops, &repair_ops, &config).unwrap();

        assert!(result.improvements > 0, "expected at least one improvement");
    }

    // ---- Continuous minimization: f(x) = sum(x_i^2) ----

    struct ContinuousProblem {
        n: usize,
    }

    impl AlnsProblem for ContinuousProblem {
        type Solution = Vec<f64>;

        fn initial_solution<R: Rng>(&self, rng: &mut R) -> Vec<f64> {
            (0..self.n).map(|_| rng.random_range(-10.0..10.0)).collect()
        }

        fn cost(&self, x: &Vec<f64>) -> f64 {
            x.iter().map(|v| v * v).sum()
        }
    }

    struct PerturbDestroy;

    impl DestroyOperator<Vec<f64>> for PerturbDestroy {
        fn name(&self) -> &str {
            "perturb"
        }

        fn destroy<R: Rng>(&self, solution: &Vec<f64>, degree: f64, rng: &mut R) -> Vec<f64> {
            solution
                .iter()
                .map(|&v| {
                    if rng.random_range(0.0..1.0) < degree {
                        v + rng.random_range(-3.0..3.0)
                    } else {
                        v
                    }
                })
                .collect()
        }
    }

    struct IdentityRepair;

    impl RepairOperator<Vec<f64>> for IdentityRepair {
        fn name(&self) -> &str {
            "identity"
        }

        fn repair<R: Rng>(&self, solution: &Vec<f64>, _rng: &mut R) -> Vec<f64> {
            solution.clone()
        }
    }

    #[test]
    fn test_alns_continuous() {
        let problem = ContinuousProblem { n: 5 };
        let destroy_ops = [PerturbDestroy];
        let repair_ops = [IdentityRepair];

        let config = AlnsConfig::default()
            .with_max_iterations(5000)
            .with_temperature(100.0, 0.999, 0.001)
            .with_destroy_degree(0.3, 0.8)
            .with_seed(42);

        let result = AlnsRunner::run(&problem, &destroy_ops, &repair_ops, &config).unwrap();

        assert!(
            result.best_cost < 10.0,
            "expected cost < 10, got {}",
            result.best_cost
        );
    }

    /// With a time limit and a rate that leaves the iteration schedule near its start for
    /// the whole run (the budget is time, the iteration cap is out of reach), the temperature
    /// still ends at its floor when the time does -- not a random walk to the deadline.
    #[test]
    fn test_alns_time_limit_cools_the_temperature_to_its_floor() {
        let problem = SubsetProblem { n: 20 };
        let destroy_ops = [RandomDestroy];
        let repair_ops = [GreedyRepair];
        let config = AlnsConfig::default()
            .with_max_iterations(usize::MAX)
            .with_temperature(1.0, 0.999_999_999, 0.001)
            .with_time_limit_ms(100)
            .with_seed(42);
        let result = AlnsRunner::run(&problem, &destroy_ops, &repair_ops, &config).unwrap();
        assert_eq!(result.stop_reason, StopReason::TimeLimit);
        // Two thirds of the way through the time would already leave 0.01.
        assert!(
            result.final_temperature < 0.01,
            "{}",
            result.final_temperature
        );
        assert!(result.final_temperature >= 0.001);
    }

    /// Without a time limit the schedule is the iteration rate alone.
    #[test]
    fn test_alns_without_a_time_limit_cools_by_the_iteration_rate_alone() {
        let problem = SubsetProblem { n: 20 };
        let destroy_ops = [RandomDestroy];
        let repair_ops = [GreedyRepair];
        let config = AlnsConfig::default()
            .with_max_iterations(100)
            .with_temperature(1.0, 0.99, 0.001)
            .with_seed(42);
        let result = AlnsRunner::run(&problem, &destroy_ops, &repair_ops, &config).unwrap();
        assert_eq!(result.stop_reason, StopReason::IterationLimit);
        assert!((result.final_temperature - 0.99f64.powi(100)).abs() < 1e-9);
    }

    /// A limit the run does not come near leaves a seeded run as it is without the limit.
    #[test]
    fn test_alns_a_loose_time_limit_leaves_a_seeded_run_unchanged() {
        let problem = SubsetProblem { n: 20 };
        let destroy_ops = [RandomDestroy];
        let repair_ops = [GreedyRepair];
        let base = AlnsConfig::default()
            .with_max_iterations(200)
            .with_temperature(1.0, 0.99, 0.001)
            .with_seed(7);
        let free = AlnsRunner::run(&problem, &destroy_ops, &repair_ops, &base).unwrap();
        let limited = AlnsRunner::run(
            &problem,
            &destroy_ops,
            &repair_ops,
            &base.clone().with_time_limit_ms(600_000),
        )
        .unwrap();
        assert_eq!(limited.stop_reason, StopReason::IterationLimit);
        assert_eq!(limited.best_cost, free.best_cost);
        assert_eq!(limited.final_temperature, free.final_temperature);
        assert_eq!(limited.cost_history, free.cost_history);
    }

    /// [`SubsetProblem`] with a local search that fills the subset and counts its calls.
    struct Filled {
        inner: SubsetProblem,
        calls: std::sync::atomic::AtomicUsize,
    }

    impl AlnsProblem for Filled {
        type Solution = Vec<bool>;

        fn initial_solution<R: Rng>(&self, rng: &mut R) -> Vec<bool> {
            self.inner.initial_solution(rng)
        }

        fn cost(&self, solution: &Vec<bool>) -> f64 {
            self.inner.cost(solution)
        }

        fn improve(
            &self,
            mut candidate: Vec<bool>,
            previous: &Vec<bool>,
            _deadline: &crate::Deadline,
        ) -> Vec<bool> {
            assert_eq!(candidate.len(), previous.len());
            self.calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            candidate.fill(true);
            candidate
        }
    }

    /// The local search runs once an iteration, on the candidate that is priced, and not on the
    /// candidates the temperature is measured from.
    #[test]
    fn a_local_search_improves_every_candidate_and_no_calibration() {
        let problem = Filled {
            inner: SubsetProblem { n: 20 },
            calls: std::sync::atomic::AtomicUsize::new(0),
        };
        let config = AlnsConfig::default().with_max_iterations(7).with_seed(3);
        let with = AlnsRunner::run(&problem, &[RandomDestroy], &[GreedyRepair], &config).unwrap();
        let without =
            AlnsRunner::run(&problem.inner, &[RandomDestroy], &[GreedyRepair], &config).unwrap();
        assert_eq!(problem.calls.into_inner(), 7);
        assert_eq!(with.best_cost, -20.0);
        assert_eq!(with.temperature_unit, without.temperature_unit);
    }

    /// The clock schedule starts at the initial temperature and ends at the floor.
    #[test]
    fn test_clock_temperature_runs_from_the_initial_to_the_floor() {
        assert_eq!(clock_temperature(2.0, 0.02, 0.0), 2.0);
        assert!((clock_temperature(2.0, 0.02, 1.0) - 0.02).abs() < 1e-12);
        assert!((clock_temperature(2.0, 0.02, 0.5) - 0.2).abs() < 1e-12);
    }
}
