//! GA evolutionary loop execution.
//!
//! [`GaRunner`] orchestrates the complete evolutionary process:
//! initialization → evaluation → selection → crossover → mutation → repeat.

use super::config::GaConfig;
use super::types::{Fitness, GaProblem, Individual};
use crate::{ConfigError, StopReason};
use rand::RngExt;
#[cfg(feature = "parallel")]
use rayon::prelude::*;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use u_numflow::random::create_rng;

/// Per-generation population statistics.
///
/// Captures fitness distribution metrics for a single generation.
#[derive(Debug, Clone, Default)]
pub struct GenerationStats {
    /// Generation number (0-based).
    pub generation: usize,
    /// Best (lowest) fitness in the population.
    pub best_fitness: f64,
    /// Worst (highest) fitness in the population.
    pub worst_fitness: f64,
    /// Mean fitness of the population.
    pub mean_fitness: f64,
    /// Standard deviation of fitness values.
    pub std_dev: f64,
}

/// Result of a GA optimization run.
///
/// Contains the best solution found, along with statistics about the
/// evolutionary process.
#[derive(Debug, Clone)]
pub struct GaResult<I: Individual> {
    /// The best individual found during the entire run.
    pub best: I,

    /// Best fitness value (same as `best.fitness()`).
    pub best_fitness: I::Fitness,

    /// Total number of generations executed.
    pub generations: usize,

    /// Why the run stopped: its generation budget, a stall
    /// (`stagnation_limit`), its time limit or a cancel.
    pub stop_reason: StopReason,

    /// Best fitness at the end of each generation.
    pub fitness_history: Vec<f64>,

    /// Per-generation population statistics (best, worst, mean, std_dev).
    ///
    /// Empty unless the run completes at least one generation.
    pub generation_stats: Vec<GenerationStats>,
}

/// Executes the GA evolutionary loop.
///
/// # Usage
///
/// ```ignore
/// let problem = MyProblem::new();
/// let config = GaConfig::default().with_seed(42);
/// let result = GaRunner::run(&problem, &config)?;
/// println!("Best fitness: {:?}", result.best_fitness);
/// ```
pub struct GaRunner;

impl GaRunner {
    /// Runs the GA optimization.
    ///
    /// # Errors
    /// Returns an error if the configuration is invalid.
    pub fn run<P: GaProblem>(
        problem: &P,
        config: &GaConfig,
    ) -> Result<GaResult<P::Individual>, ConfigError> {
        Self::run_with_cancel(problem, config, None)
    }

    /// Runs the GA with an optional cancellation token.
    ///
    /// If `cancel` is `Some` and the flag is set to `true`, the GA will
    /// stop at the end of the current generation and return the best
    /// solution found so far.
    ///
    /// # Errors
    /// Returns an error if the configuration is invalid.
    pub fn run_with_cancel<P: GaProblem>(
        problem: &P,
        config: &GaConfig,
        cancel: Option<Arc<AtomicBool>>,
    ) -> Result<GaResult<P::Individual>, ConfigError> {
        config.validate()?;
        // The budget covers the whole run: building and scoring the first
        // population is most of a short run on a large problem.
        let deadline = crate::stop::Deadline::start(config.time_limit_ms);

        let mut rng = match config.seed {
            Some(seed) => create_rng(seed),
            None => create_rng(rand::random()),
        };

        // 1. Initialize population: the problem's seeds first, random
        // individuals for the rest.
        let mut population: Vec<P::Individual> = problem.initial_individuals(&deadline);
        population.truncate(config.population_size);
        while population.len() < config.population_size {
            population.push(problem.create_individual(&mut rng));
        }

        // 2. Evaluate initial population. A budget that runs out part way
        // keeps the individuals scored so far (always at least one).
        let scored = evaluate_population(problem, &mut population, config.parallel, &deadline);
        population.truncate(scored);

        // 3. Track best
        let mut best = find_best(&population).clone();
        let mut fitness_history = Vec::new();
        fitness_history.push(best.fitness().to_f64());

        let mut stagnation_counter = 0usize;
        let mut stop_reason = StopReason::IterationLimit;
        let mut generation_stats = Vec::new();

        // Record initial population stats
        generation_stats.push(compute_generation_stats(&population, 0));

        // 4. Evolutionary loop
        for gen in 0..config.max_generations {
            // Check cancellation
            if let Some(ref flag) = cancel {
                if flag.load(Ordering::Relaxed) {
                    stop_reason = StopReason::Cancelled;
                    break;
                }
            }

            if deadline.passed() {
                stop_reason = StopReason::TimeLimit;
                break;
            }

            // Sort population by fitness (ascending = best first)
            population.sort_by(|a, b| {
                a.fitness()
                    .partial_cmp(&b.fitness())
                    .unwrap_or(std::cmp::Ordering::Equal)
            });

            // Elite preservation
            let elite_count = (config.population_size as f64 * config.elite_ratio) as usize;
            let mut next_gen: Vec<P::Individual> = population[..elite_count].to_vec();

            // Generate offspring
            while next_gen.len() < config.population_size {
                // Breeding is where an expensive `mutate` (a local search, say)
                // spends the generation: stop at the budget with whatever
                // offspring there are, so long as the generation has anyone.
                if deadline.passed() && !next_gen.is_empty() {
                    break;
                }
                // Selection
                let p1_idx = config.selection.select(&population, &mut rng);
                let p2_idx = config.selection.select(&population, &mut rng);

                // Crossover
                let children = if rng.random_range(0.0..1.0) < config.crossover_rate {
                    problem.crossover_within(
                        &population[p1_idx],
                        &population[p2_idx],
                        &mut rng,
                        &deadline,
                    )
                } else {
                    vec![population[p1_idx].clone()]
                };

                for mut child in children {
                    if next_gen.len() >= config.population_size {
                        break;
                    }

                    // Mutation
                    if rng.random_range(0.0..1.0) < config.mutation_rate {
                        problem.mutate_within(&mut child, &mut rng, &deadline);
                    }

                    next_gen.push(child);
                }
            }

            // Evaluate new individuals (skip elites, they're already evaluated)
            let scored = evaluate_population(
                problem,
                &mut next_gen[elite_count..],
                config.parallel,
                &deadline,
            );
            next_gen.truncate(elite_count + scored);
            if config.distinct_fitness {
                keep_distinct(problem, &mut next_gen, elite_count, &mut rng, &deadline);
            }

            population = next_gen;

            // Update best
            let gen_best = find_best(&population);
            if gen_best.fitness() < best.fitness() {
                // Check if improvement is significant enough
                let old_f = best.fitness().to_f64();
                let new_f = gen_best.fitness().to_f64();
                let improvement = if old_f.abs() > 1e-15 {
                    (old_f - new_f).abs() / old_f.abs()
                } else {
                    // Old fitness is near zero; any change is significant
                    (old_f - new_f).abs()
                };

                best = gen_best.clone();

                if improvement >= config.convergence_threshold {
                    stagnation_counter = 0;
                } else {
                    stagnation_counter += 1;
                }
            } else {
                stagnation_counter += 1;
            }

            fitness_history.push(best.fitness().to_f64());
            generation_stats.push(compute_generation_stats(&population, gen + 1));

            // Callback
            problem.on_generation(gen + 1, best.fitness());

            // Stagnation check
            if config.stagnation_limit > 0 && stagnation_counter >= config.stagnation_limit {
                return Ok(GaResult {
                    best_fitness: best.fitness(),
                    best,
                    generations: gen + 1,
                    stop_reason: StopReason::NoImprovement,
                    fitness_history,
                    generation_stats,
                });
            }
        }

        Ok(GaResult {
            best_fitness: best.fitness(),
            best,
            generations: if stop_reason.cut_short() {
                fitness_history.len().saturating_sub(1)
            } else {
                config.max_generations
            },
            stop_reason,
            fitness_history,
            generation_stats,
        })
    }
}

/// Evaluate the individuals in the population, in batches, until the budget
/// runs out. Returns how many (a prefix, at least the first batch) were scored;
/// the caller drops the rest.
/// How many times an offspring that scores the same as another is mutated
/// before it is kept as it is. More tries bought nothing measurable on
/// CVRPLIB's X set (mean gap 1.66 % with three, 1.68 % with one) and cost a
/// mutation each.
const DISTINCT_TRIES: usize = 1;

/// Mutates and scores again each offspring of `generation` (from `from` on)
/// whose fitness equals that of an individual before it, until it differs or
/// [`DISTINCT_TRIES`] mutations have been made (Prins 2004's spacing rule).
fn keep_distinct<P: GaProblem, R: rand::Rng>(
    problem: &P,
    generation: &mut [P::Individual],
    from: usize,
    rng: &mut R,
    deadline: &crate::stop::Deadline,
) {
    let mut seen: Vec<f64> = generation[..from]
        .iter()
        .map(|ind| ind.fitness().to_f64())
        .collect();
    for ind in generation[from..].iter_mut() {
        for _ in 0..DISTINCT_TRIES {
            let f = ind.fitness().to_f64();
            if deadline.passed() || !seen.contains(&f) {
                break;
            }
            problem.mutate(ind, rng);
            let f = problem.evaluate(ind);
            ind.set_fitness(f);
        }
        seen.push(ind.fitness().to_f64());
    }
}

fn evaluate_population<P: GaProblem>(
    problem: &P,
    population: &mut [P::Individual],
    parallel: bool,
    deadline: &crate::stop::Deadline,
) -> usize {
    #[cfg(feature = "parallel")]
    let batch = if parallel {
        (rayon::current_num_threads() * 2).max(1)
    } else {
        1
    };
    #[cfg(not(feature = "parallel"))]
    let batch = {
        let _ = parallel;
        1
    };
    let mut scored = 0;
    for chunk in population.chunks_mut(batch) {
        #[cfg(feature = "parallel")]
        if parallel {
            chunk.par_iter_mut().for_each(|ind| {
                let f = problem.evaluate(ind);
                ind.set_fitness(f);
            });
        } else {
            for ind in chunk.iter_mut() {
                let f = problem.evaluate(ind);
                ind.set_fitness(f);
            }
        }
        #[cfg(not(feature = "parallel"))]
        for ind in chunk.iter_mut() {
            let f = problem.evaluate(ind);
            ind.set_fitness(f);
        }
        scored += chunk.len();
        if deadline.passed() {
            break;
        }
    }
    scored
}

/// Find the individual with the best (lowest) fitness.
fn find_best<I: Individual>(population: &[I]) -> &I {
    population
        .iter()
        .min_by(|a, b| {
            a.fitness()
                .partial_cmp(&b.fitness())
                .unwrap_or(std::cmp::Ordering::Equal)
        })
        .expect("population must not be empty")
}

/// Computes population statistics for one generation.
fn compute_generation_stats<I: Individual>(population: &[I], generation: usize) -> GenerationStats {
    let fitnesses: Vec<f64> = population
        .iter()
        .map(|ind| ind.fitness().to_f64())
        .collect();
    let n = fitnesses.len() as f64;

    let best = fitnesses.iter().copied().fold(f64::INFINITY, f64::min);
    let worst = fitnesses.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let mean = fitnesses.iter().sum::<f64>() / n;
    let variance = fitnesses.iter().map(|&f| (f - mean).powi(2)).sum::<f64>() / n;
    let std_dev = variance.sqrt();

    GenerationStats {
        generation,
        best_fitness: best,
        worst_fitness: worst,
        mean_fitness: mean,
        std_dev,
    }
}

// ============================================================================
// Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ga::{GaConfig, Selection};
    use rand::Rng;

    // ---- OneMax problem: maximize sum of bits (minimize negative sum) ----

    #[derive(Clone, Debug)]
    struct BitString {
        bits: Vec<bool>,
        fitness: f64,
    }

    impl Individual for BitString {
        type Fitness = f64;
        fn fitness(&self) -> f64 {
            self.fitness
        }
        fn set_fitness(&mut self, f: f64) {
            self.fitness = f;
        }
    }

    struct OneMaxProblem {
        n: usize,
    }

    impl GaProblem for OneMaxProblem {
        type Individual = BitString;

        fn create_individual<R: Rng>(&self, rng: &mut R) -> BitString {
            let bits: Vec<bool> = (0..self.n).map(|_| rng.random_bool(0.5)).collect();
            BitString {
                bits,
                fitness: f64::INFINITY,
            }
        }

        fn evaluate(&self, ind: &BitString) -> f64 {
            // Minimize negative count of true bits
            -(ind.bits.iter().filter(|&&b| b).count() as f64)
        }

        fn crossover<R: Rng>(&self, p1: &BitString, p2: &BitString, rng: &mut R) -> Vec<BitString> {
            // Single-point crossover
            let point = rng.random_range(0..self.n);
            let mut c1_bits = Vec::with_capacity(self.n);
            let mut c2_bits = Vec::with_capacity(self.n);
            for i in 0..self.n {
                if i < point {
                    c1_bits.push(p1.bits[i]);
                    c2_bits.push(p2.bits[i]);
                } else {
                    c1_bits.push(p2.bits[i]);
                    c2_bits.push(p1.bits[i]);
                }
            }
            vec![
                BitString {
                    bits: c1_bits,
                    fitness: f64::INFINITY,
                },
                BitString {
                    bits: c2_bits,
                    fitness: f64::INFINITY,
                },
            ]
        }

        fn mutate<R: Rng>(&self, ind: &mut BitString, rng: &mut R) {
            // Flip one random bit
            let idx = rng.random_range(0..self.n);
            ind.bits[idx] = !ind.bits[idx];
        }
    }

    #[test]
    fn an_offspring_that_scores_like_another_is_mutated() {
        // An elite and four clones of it: the first clone is mutated (one
        // bit flips, so its score moves), and every offspring keeps the score
        // of the bits it has.
        let problem = OneMaxProblem { n: 10 };
        let clone = BitString {
            bits: (0..10).map(|i| i < 5).collect(),
            fitness: -5.0,
        };
        let mut generation = vec![clone.clone(); 5];
        let mut rng = <rand::rngs::StdRng as rand::SeedableRng>::seed_from_u64(7);
        keep_distinct(
            &problem,
            &mut generation,
            1,
            &mut rng,
            &crate::stop::Deadline::start(None),
        );
        assert_eq!(generation[0].fitness, -5.0);
        assert_ne!(generation[1].fitness, -5.0);
        for ind in &generation {
            assert_eq!(ind.fitness, problem.evaluate(ind));
        }
        assert!(generation[1..].iter().any(|ind| ind.bits != clone.bits));
    }

    /// OneMax that seeds its population with the all-true optimum.
    struct SeededOneMax(OneMaxProblem, usize);

    impl GaProblem for SeededOneMax {
        type Individual = BitString;
        fn create_individual<R: Rng>(&self, rng: &mut R) -> BitString {
            self.0.create_individual(rng)
        }
        fn initial_individuals(&self, _: &crate::stop::Deadline) -> Vec<BitString> {
            (0..self.1)
                .map(|_| BitString {
                    bits: vec![true; self.0.n],
                    fitness: f64::INFINITY,
                })
                .collect()
        }
        fn evaluate(&self, ind: &BitString) -> f64 {
            self.0.evaluate(ind)
        }
    }

    #[test]
    fn test_initial_individuals_seed_the_population() {
        let config = GaConfig::default()
            .with_population_size(10)
            .with_max_generations(1)
            .with_seed(7)
            .with_parallel(false);
        // The seed is the optimum, so the initial population already holds it.
        let result = GaRunner::run(&SeededOneMax(OneMaxProblem { n: 64 }, 1), &config)
            .expect("valid config");
        assert_eq!(result.fitness_history[0], -64.0);
        // More seeds than the population: the runner keeps population_size.
        let result = GaRunner::run(&SeededOneMax(OneMaxProblem { n: 64 }, 25), &config)
            .expect("valid config");
        assert_eq!(result.fitness_history[0], -64.0);
    }

    #[test]
    fn test_onemax_convergence() {
        let problem = OneMaxProblem { n: 20 };
        let config = GaConfig::default()
            .with_population_size(50)
            .with_max_generations(200)
            .with_mutation_rate(0.3)
            .with_seed(42)
            .with_parallel(false);

        let result = GaRunner::run(&problem, &config).unwrap();

        // Should find near-optimal solution (all true = fitness -20)
        assert!(
            result.best_fitness <= -15.0,
            "expected fitness <= -15.0 for 20-bit OneMax, got {}",
            result.best_fitness
        );
    }

    #[test]
    fn test_stagnation_termination() {
        let problem = OneMaxProblem { n: 5 };
        let config = GaConfig::default()
            .with_population_size(20)
            .with_max_generations(1000)
            .with_stagnation_limit(10)
            .with_seed(42)
            .with_parallel(false);

        let result = GaRunner::run(&problem, &config).unwrap();

        // Should stop early due to convergence
        assert!(
            result.stop_reason == StopReason::NoImprovement || result.generations < 1000,
            "expected stagnation or early stop"
        );
    }

    #[test]
    fn test_cancellation() {
        let problem = OneMaxProblem { n: 20 };
        let config = GaConfig::default()
            .with_population_size(50)
            .with_max_generations(10000)
            .with_stagnation_limit(0) // disable stagnation
            .with_seed(42)
            .with_parallel(false);

        let cancel = Arc::new(AtomicBool::new(false));

        // Cancel after a few generations
        let cancel_clone = cancel.clone();
        std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(10));
            cancel_clone.store(true, Ordering::Relaxed);
        });

        let result = GaRunner::run_with_cancel(&problem, &config, Some(cancel)).unwrap();

        assert_eq!(result.stop_reason, StopReason::Cancelled);
        assert!(result.generations < 10000, "should have stopped early");
    }

    #[test]
    fn test_elite_preservation() {
        let problem = OneMaxProblem { n: 10 };
        let config = GaConfig::default()
            .with_population_size(20)
            .with_max_generations(50)
            .with_elite_ratio(0.2)
            .with_seed(42)
            .with_parallel(false);

        let result = GaRunner::run(&problem, &config).unwrap();

        // Fitness should never get worse across generations
        for window in result.fitness_history.windows(2) {
            assert!(
                window[1] <= window[0],
                "fitness should be monotonically non-increasing with elitism: {} > {}",
                window[1],
                window[0]
            );
        }
    }

    #[test]
    fn test_fitness_history() {
        let problem = OneMaxProblem { n: 10 };
        let config = GaConfig::default()
            .with_population_size(20)
            .with_max_generations(30)
            .with_stagnation_limit(0)
            .with_seed(42)
            .with_parallel(false);

        let result = GaRunner::run(&problem, &config).unwrap();

        // History should have max_generations + 1 entries (initial + each gen)
        assert_eq!(result.fitness_history.len(), 31);
    }

    #[test]
    fn test_all_selection_strategies() {
        let problem = OneMaxProblem { n: 10 };

        for selection in [
            Selection::Tournament(3),
            Selection::Roulette,
            Selection::Rank,
        ] {
            let config = GaConfig::default()
                .with_population_size(30)
                .with_max_generations(50)
                .with_selection(selection)
                .with_seed(42)
                .with_parallel(false);

            let result = GaRunner::run(&problem, &config).unwrap();

            assert!(
                result.best_fitness < 0.0,
                "selection {:?} should find some true bits, got fitness {}",
                selection,
                result.best_fitness
            );
        }
    }

    #[test]
    fn test_parallel_gives_same_quality() {
        let problem = OneMaxProblem { n: 20 };

        // Note: parallel results may differ from sequential due to
        // evaluation order, but quality should be similar.
        let config = GaConfig::default()
            .with_population_size(50)
            .with_max_generations(100)
            .with_seed(42)
            .with_parallel(true);

        let result = GaRunner::run(&problem, &config).unwrap();

        assert!(
            result.best_fitness <= -10.0,
            "parallel should find reasonable solution, got {}",
            result.best_fitness
        );
    }

    // ---- Continuous optimization: sphere function ----

    #[derive(Clone, Debug)]
    struct RealVector {
        genes: Vec<f64>,
        fitness: f64,
    }

    impl Individual for RealVector {
        type Fitness = f64;
        fn fitness(&self) -> f64 {
            self.fitness
        }
        fn set_fitness(&mut self, f: f64) {
            self.fitness = f;
        }
    }

    struct SphereProblem {
        dim: usize,
    }

    impl GaProblem for SphereProblem {
        type Individual = RealVector;

        fn create_individual<R: Rng>(&self, rng: &mut R) -> RealVector {
            let genes: Vec<f64> = (0..self.dim).map(|_| rng.random_range(-5.0..5.0)).collect();
            RealVector {
                genes,
                fitness: f64::INFINITY,
            }
        }

        fn evaluate(&self, ind: &RealVector) -> f64 {
            // f(x) = sum(x_i^2), minimum at origin
            ind.genes.iter().map(|x| x * x).sum()
        }

        fn crossover<R: Rng>(
            &self,
            p1: &RealVector,
            p2: &RealVector,
            rng: &mut R,
        ) -> Vec<RealVector> {
            // BLX-alpha crossover
            let alpha = 0.5;
            let genes: Vec<f64> = p1
                .genes
                .iter()
                .zip(p2.genes.iter())
                .map(|(&a, &b)| {
                    let lo = a.min(b);
                    let hi = a.max(b);
                    let range = hi - lo;
                    if range < 1e-15 {
                        lo // genes are identical, no crossover needed
                    } else {
                        rng.random_range((lo - alpha * range)..(hi + alpha * range))
                    }
                })
                .collect();
            vec![RealVector {
                genes,
                fitness: f64::INFINITY,
            }]
        }

        fn mutate<R: Rng>(&self, ind: &mut RealVector, rng: &mut R) {
            // Gaussian mutation on one gene
            let idx = rng.random_range(0..self.dim);
            let perturbation: f64 = rng.random_range(-0.5..0.5);
            ind.genes[idx] += perturbation;
        }
    }

    #[test]
    fn test_sphere_optimization() {
        let problem = SphereProblem { dim: 5 };
        let config = GaConfig::default()
            .with_population_size(100)
            .with_max_generations(300)
            .with_mutation_rate(0.3)
            .with_seed(42)
            .with_parallel(false);

        let result = GaRunner::run(&problem, &config).unwrap();

        // Should get close to 0 (the global minimum)
        assert!(
            result.best_fitness < 1.0,
            "expected fitness < 1.0 for 5D sphere, got {}",
            result.best_fitness
        );
    }

    // ---- Default crossover/mutate (no-op) ----

    struct NoOpProblem;

    impl GaProblem for NoOpProblem {
        type Individual = RealVector;

        fn create_individual<R: Rng>(&self, rng: &mut R) -> RealVector {
            let genes = vec![rng.random_range(-10.0..10.0)];
            RealVector {
                genes,
                fitness: f64::INFINITY,
            }
        }

        fn evaluate(&self, ind: &RealVector) -> f64 {
            ind.genes[0].abs()
        }
        // Uses default crossover (clone) and mutate (no-op)
    }

    #[test]
    fn test_default_operators() {
        let problem = NoOpProblem;
        let config = GaConfig::default()
            .with_population_size(20)
            .with_max_generations(10)
            .with_seed(42)
            .with_parallel(false);

        let result = GaRunner::run(&problem, &config).unwrap();

        // Should complete without error
        assert!(result.generations > 0);
        assert!(!result.fitness_history.is_empty());
    }

    #[test]
    fn test_timeout_stops_early() {
        let problem = OneMaxProblem { n: 20 };
        let config = GaConfig::default()
            .with_population_size(50)
            .with_max_generations(100_000) // Very high to ensure timeout triggers first
            .with_stagnation_limit(0) // Disable stagnation
            .with_time_limit_ms(50) // 50ms time limit
            .with_seed(42)
            .with_parallel(false);

        let result = GaRunner::run(&problem, &config).unwrap();

        assert_eq!(result.stop_reason, StopReason::TimeLimit);
        assert!(
            result.generations < 100_000,
            "should have stopped well before max_generations, got {}",
            result.generations
        );
    }

    /// OneMax whose evaluation and mutation can be slow, like a large routing
    /// instance's split and local search.
    struct SlowOneMax {
        inner: OneMaxProblem,
        evaluate_ms: u64,
        mutate_ms: u64,
    }

    impl GaProblem for SlowOneMax {
        type Individual = BitString;

        fn create_individual<R: Rng>(&self, rng: &mut R) -> BitString {
            self.inner.create_individual(rng)
        }

        fn evaluate(&self, ind: &BitString) -> f64 {
            std::thread::sleep(std::time::Duration::from_millis(self.evaluate_ms));
            self.inner.evaluate(ind)
        }

        fn crossover<R: Rng>(&self, p1: &BitString, p2: &BitString, rng: &mut R) -> Vec<BitString> {
            self.inner.crossover(p1, p2, rng)
        }

        fn mutate<R: Rng>(&self, ind: &mut BitString, rng: &mut R) {
            std::thread::sleep(std::time::Duration::from_millis(self.mutate_ms));
            self.inner.mutate(ind, rng)
        }
    }

    /// The budget covers scoring a population, not only the gaps between
    /// generations: 200 individuals at 10 ms are 2 s of work per generation,
    /// and a 100 ms budget used to run the first one out whole.
    #[test]
    fn test_time_limit_cuts_a_population_short() {
        let problem = SlowOneMax {
            inner: OneMaxProblem { n: 20 },
            evaluate_ms: 10,
            mutate_ms: 0,
        };
        let config = GaConfig::default()
            .with_population_size(200)
            .with_max_generations(100)
            .with_stagnation_limit(0)
            .with_time_limit_ms(100)
            .with_seed(42)
            .with_parallel(false);

        let start = std::time::Instant::now();
        let result = GaRunner::run(&problem, &config).unwrap();
        let elapsed = start.elapsed();

        assert_eq!(result.stop_reason, StopReason::TimeLimit);
        assert!(elapsed.as_millis() < 500, "{elapsed:?}");
    }

    /// ... and breeding: an expensive `mutate` (a local search) run on every
    /// child of a 200-strong generation is 2 s of work the budget must cut.
    #[test]
    fn test_time_limit_cuts_breeding_short() {
        let problem = SlowOneMax {
            inner: OneMaxProblem { n: 20 },
            evaluate_ms: 0,
            mutate_ms: 10,
        };
        let config = GaConfig::default()
            .with_population_size(200)
            .with_max_generations(100)
            .with_mutation_rate(1.0)
            .with_stagnation_limit(0)
            .with_time_limit_ms(100)
            .with_seed(42)
            .with_parallel(false);

        let start = std::time::Instant::now();
        let result = GaRunner::run(&problem, &config).unwrap();
        let elapsed = start.elapsed();

        assert_eq!(result.stop_reason, StopReason::TimeLimit);
        assert!(elapsed.as_millis() < 500, "{elapsed:?}");
    }

    /// OneMax whose seeds cost 10 ms each and that seeds until the deadline.
    struct SlowSeeding(OneMaxProblem);

    impl GaProblem for SlowSeeding {
        type Individual = BitString;
        fn create_individual<R: Rng>(&self, rng: &mut R) -> BitString {
            self.0.create_individual(rng)
        }
        fn initial_individuals(&self, deadline: &crate::stop::Deadline) -> Vec<BitString> {
            let mut seeds = Vec::new();
            while seeds.len() < 200 && !deadline.passed() {
                std::thread::sleep(std::time::Duration::from_millis(10));
                seeds.push(BitString {
                    bits: vec![true; self.0.n],
                    fitness: f64::INFINITY,
                });
            }
            seeds
        }
        fn evaluate(&self, ind: &BitString) -> f64 {
            self.0.evaluate(ind)
        }
    }

    /// ... and the problem's seeding: 200 seeds at 10 ms are 2 s of work
    /// before the first generation, which the deadline handed to
    /// `initial_individuals` cuts.
    #[test]
    fn test_time_limit_reaches_the_seeding() {
        let config = GaConfig::default()
            .with_population_size(200)
            .with_max_generations(100)
            .with_stagnation_limit(0)
            .with_time_limit_ms(100)
            .with_seed(42)
            .with_parallel(false);

        let start = std::time::Instant::now();
        let result = GaRunner::run(&SlowSeeding(OneMaxProblem { n: 20 }), &config).unwrap();
        let elapsed = start.elapsed();

        assert_eq!(result.stop_reason, StopReason::TimeLimit);
        assert_eq!(result.fitness_history[0], -20.0, "the seeds made are kept");
        assert!(elapsed.as_millis() < 500, "{elapsed:?}");
    }

    /// OneMax whose mutation is a local search that takes a whole second unless its
    /// deadline stops it (5 ms steps, the deadline checked between them).
    struct SlowMutation(OneMaxProblem);

    impl GaProblem for SlowMutation {
        type Individual = BitString;
        fn create_individual<R: Rng>(&self, rng: &mut R) -> BitString {
            self.0.create_individual(rng)
        }
        fn evaluate(&self, ind: &BitString) -> f64 {
            self.0.evaluate(ind)
        }
        fn mutate<R: Rng>(&self, individual: &mut BitString, rng: &mut R) {
            self.mutate_within(individual, rng, &crate::stop::Deadline::start(None));
        }
        fn mutate_within<R: Rng>(
            &self,
            _individual: &mut BitString,
            _rng: &mut R,
            deadline: &crate::stop::Deadline,
        ) {
            for _ in 0..200 {
                if deadline.passed() {
                    return;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
        }
    }

    /// ... and the problem's mutation: one mutation outlasts the whole budget, which the
    /// deadline handed to `mutate_within` cuts.
    #[test]
    fn test_time_limit_reaches_the_mutation() {
        let config = GaConfig::default()
            .with_population_size(10)
            .with_max_generations(100)
            .with_mutation_rate(1.0)
            .with_stagnation_limit(0)
            .with_time_limit_ms(50)
            .with_seed(42)
            .with_parallel(false);

        let start = std::time::Instant::now();
        let result = GaRunner::run(&SlowMutation(OneMaxProblem { n: 20 }), &config).unwrap();
        let elapsed = start.elapsed();

        assert_eq!(result.stop_reason, StopReason::TimeLimit);
        assert!(elapsed.as_millis() < 400, "{elapsed:?}");
    }

    /// OneMax whose crossover improves its child for a whole second unless its
    /// deadline stops it, as [`SlowMutation`]'s mutation does.
    struct SlowCrossover(OneMaxProblem);

    impl GaProblem for SlowCrossover {
        type Individual = BitString;
        fn create_individual<R: Rng>(&self, rng: &mut R) -> BitString {
            self.0.create_individual(rng)
        }
        fn evaluate(&self, ind: &BitString) -> f64 {
            self.0.evaluate(ind)
        }
        fn crossover_within<R: Rng>(
            &self,
            parent1: &BitString,
            _parent2: &BitString,
            _rng: &mut R,
            deadline: &crate::stop::Deadline,
        ) -> Vec<BitString> {
            for _ in 0..200 {
                if deadline.passed() {
                    break;
                }
                std::thread::sleep(std::time::Duration::from_millis(5));
            }
            vec![parent1.clone()]
        }
    }

    /// ... and the problem's crossover, where a memetic algorithm improves its
    /// children.
    #[test]
    fn test_time_limit_reaches_the_crossover() {
        let config = GaConfig::default()
            .with_population_size(10)
            .with_max_generations(100)
            .with_crossover_rate(1.0)
            .with_stagnation_limit(0)
            .with_time_limit_ms(50)
            .with_seed(42)
            .with_parallel(false);

        let start = std::time::Instant::now();
        let result = GaRunner::run(&SlowCrossover(OneMaxProblem { n: 20 }), &config).unwrap();
        let elapsed = start.elapsed();

        assert_eq!(result.stop_reason, StopReason::TimeLimit);
        assert!(elapsed.as_millis() < 400, "{elapsed:?}");
    }

    #[test]
    fn test_no_timeout_when_not_set() {
        let problem = OneMaxProblem { n: 5 };
        let config = GaConfig::default()
            .with_population_size(10)
            .with_max_generations(10)
            .with_stagnation_limit(0)
            .with_seed(42)
            .with_parallel(false);
        // time_limit_ms is None by default

        let result = GaRunner::run(&problem, &config).unwrap();

        assert_ne!(result.stop_reason, StopReason::TimeLimit);
        assert_eq!(result.generations, 10);
    }

    #[test]
    fn test_convergence_threshold_ignores_tiny_improvements() {
        // With a high convergence threshold, tiny improvements don't reset
        // the stagnation counter, leading to earlier termination.
        let problem = OneMaxProblem { n: 20 };
        let config = GaConfig::default()
            .with_population_size(50)
            .with_max_generations(1000)
            .with_stagnation_limit(10)
            .with_convergence_threshold(0.5) // Very high — only 50%+ improvements count
            .with_seed(42)
            .with_parallel(false);

        let result = GaRunner::run(&problem, &config).unwrap();

        // Should stagnate quickly because 50% improvement per generation is unlikely
        assert!(
            result.stop_reason == StopReason::NoImprovement || result.generations < 1000,
            "expected early stagnation with high threshold, got {} generations",
            result.generations
        );
    }

    #[test]
    fn test_convergence_threshold_zero_counts_any_improvement() {
        // With threshold=0.0 (default), any improvement resets stagnation
        let problem = OneMaxProblem { n: 5 };
        let config = GaConfig::default()
            .with_population_size(20)
            .with_max_generations(200)
            .with_stagnation_limit(10)
            .with_convergence_threshold(0.0) // Default: any improvement counts
            .with_seed(42)
            .with_parallel(false);

        let result = GaRunner::run(&problem, &config).unwrap();

        // Should find optimal (all true) or stagnate after finding near-optimal
        assert!(result.best_fitness <= -3.0);
    }

    #[test]
    fn test_timed_out_result_has_valid_best() {
        let problem = OneMaxProblem { n: 20 };
        let config = GaConfig::default()
            .with_population_size(50)
            .with_max_generations(100_000)
            .with_stagnation_limit(0)
            .with_time_limit_ms(100)
            .with_seed(42)
            .with_parallel(false);

        let result = GaRunner::run(&problem, &config).unwrap();

        assert_eq!(result.stop_reason, StopReason::TimeLimit);
        // Best fitness should be valid (not infinity)
        assert!(
            result.best_fitness < 0.0,
            "should have found at least some true bits, got {}",
            result.best_fitness
        );
        assert!(!result.fitness_history.is_empty());
    }

    // ---- GenerationStats tests ----

    #[test]
    fn test_generation_stats_collected() {
        let problem = OneMaxProblem { n: 10 };
        let config = GaConfig::default()
            .with_population_size(20)
            .with_max_generations(30)
            .with_stagnation_limit(0)
            .with_seed(42)
            .with_parallel(false);

        let result = GaRunner::run(&problem, &config).unwrap();

        // Initial + 30 generations = 31 stats entries
        assert_eq!(result.generation_stats.len(), 31);
        assert_eq!(result.generation_stats[0].generation, 0);
        assert_eq!(result.generation_stats[30].generation, 30);
    }

    #[test]
    fn test_generation_stats_invariants() {
        let problem = OneMaxProblem { n: 10 };
        let config = GaConfig::default()
            .with_population_size(20)
            .with_max_generations(10)
            .with_stagnation_limit(0)
            .with_seed(42)
            .with_parallel(false);

        let result = GaRunner::run(&problem, &config).unwrap();

        for stats in &result.generation_stats {
            // best <= mean <= worst
            assert!(
                stats.best_fitness <= stats.mean_fitness,
                "gen {}: best {} > mean {}",
                stats.generation,
                stats.best_fitness,
                stats.mean_fitness
            );
            assert!(
                stats.mean_fitness <= stats.worst_fitness,
                "gen {}: mean {} > worst {}",
                stats.generation,
                stats.mean_fitness,
                stats.worst_fitness
            );
            // std_dev >= 0
            assert!(
                stats.std_dev >= 0.0,
                "gen {}: std_dev {} < 0",
                stats.generation,
                stats.std_dev
            );
        }
    }

    #[test]
    fn test_generation_stats_with_stagnation() {
        let problem = OneMaxProblem { n: 5 };
        let config = GaConfig::default()
            .with_population_size(20)
            .with_max_generations(1000)
            .with_stagnation_limit(10)
            .with_seed(42)
            .with_parallel(false);

        let result = GaRunner::run(&problem, &config).unwrap();

        // Stats count should match fitness_history
        assert_eq!(result.generation_stats.len(), result.fitness_history.len());
    }
}
