# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).
Maintained from 0.2.1 onward; earlier entries list release dates only (see git history).

## [Unreleased]

### Changed

- WebAssembly `run_ga` improves each child tour by a 2-opt descent among near nodes. On six TSPLIB instances of 51 to 442
  cities the default run ends 0 to 0.6 % above the optimum on average; it was 12 to 25 %. A run with a seed gives
  another tour than before.

### Documentation

- The README lists the tabu search (`tabu`), the variable neighbourhood search (`vns`) and the `parallel` feature, and
  shows how far `run_ga` and `run_sa` stay from the optimum on six TSPLIB instances, next to a plain 2-opt search.
- `GaConfig::parallel` and `BrkgaConfig::parallel` say that they are read only with the `parallel` feature.

## [0.21.0] - 2026-12-24

### Added

- `GaProblem::crossover_within`: `crossover` with the run's `Deadline`, for a crossover that improves its children by a
  local search -- one child can outlast the whole time limit on a large instance. The runner calls it; the default
  calls `crossover`, so nothing changes for a problem that does not override it.
- `AlnsProblem::improve`: a local search on the candidate of an iteration, before it is priced and accepted or not, with
  the solution the iteration started from and the run's `Deadline`. The candidates a calibrated temperature is measured
  from do not go through it. The default returns the candidate, so nothing changes for a problem that does not override
  it.

### Changed

- WebAssembly refusals name one place one way, whatever the reason: a NaN or infinity in `nodes` is refused at
  `nodes[1]`, as a value of the wrong type there already was, instead of `config.nodes[1]`.

## [0.20.0] - 2026-12-17

### Added

- `Deadline::elapsed_fraction`: the share of the budget that is spent, in `[0, 1]` (`None` without a limit), for a
  schedule that has to end exactly when the time does.
- `Deadline::remaining_ms`: what is left of the budget (0 once spent, `None` without a limit), for a stage that
  runs the rest of a limit on a clock of its own.
- `DestroyOperator::destroy_within`, `RepairOperator::repair_within` and `GaProblem::mutate_within`: the
  same operation with the run's `Deadline`, for an operator whose single call can outlast the whole time limit on a
  large instance. `destroy_within` and `repair_within` return `None` when the deadline passed before they finished
  (the half-built candidate is dropped); `mutate_within` leaves the individual as far as it got. The defaults ignore
  the deadline and call the original method, so an existing operator compiles and behaves as before.

### Changed

- Behaviour change: an `AlnsRunner` run with a `time_limit_ms` cools along the clock as well as by iterations: the
  temperature is the lower of the iteration schedule and a geometric schedule that reaches `min_temperature` when the
  budget ends. Before, a time-limited run with a slow `cooling_rate` or an out-of-reach `max_iterations` stayed near its
  initial temperature to the deadline (a random walk that only remembers the best) and returned a clearly worse solution
  than the same run given an iteration budget that fits. A seeded run without a time limit is unchanged, and so is one
  whose limit is far from reached.
- Requires u-numflow 0.17.

### Fixed

- `time_limit_ms` did not bound an `AlnsRunner` or `GaRunner` run whose single destroy, repair or mutation is long:
  the deadline was looked at between iterations (and between offspring), so a repair that takes seconds ran to the
  end however short the limit. Both runners now call the `_within` methods, in the loop and in the temperature
  calibration of `AlnsRunner`, so the run stops inside the operator and keeps the best solution it has.

## [0.19.1] - 2026-11-09

### Fixed

Costs and fitnesses in small units were treated as if nothing differed:

- `VnsRunner` accepted a candidate only when it beat the best by an absolute 1e-12, so a cost
  in the order of 1e-12 (or below) never improved: the run ended at its start. The margin is
  now 1e-12 of the best cost.
- `Selection::Roulette` kept every weight above an absolute 1e-10; when the fitnesses differ by
  less than that (a fitness in small units) the wheel was uniform. The floor is now 1e-10 of
  the spread of the fitnesses.
- `dispatching::RuleEngine` called two scores tied when they differed by less than an absolute
  `epsilon` (default 1e-9); it is now relative, as in `u-schedule`'s engine: `epsilon` times the
  larger score in magnitude.

## [0.19.0] - 2026-10-29

Depends on u-numflow 0.16.

### Changed

- Behaviour change: `BranchAndBoundSolver` searches in rounds of limited discrepancy (Harvey &
  Ginsberg 1995) — a round may leave the first branch of a node only 0, 1, 2, 4, … times on the
  way down, and the last round, which no budget cuts, is the full search, so what runs to the end
  is still proved optimal. A search stopped by its time limit now tries schedules that differ from
  its first one near the root instead of only near the leaves: within 1 s the mean gap to the best
  known makespan falls from 22.6 % to 18.3 % on Brandimarte's ten flexible job shops and from
  10.0 % to 9.7 % on 20 JSPLIB job shops; within 10 s, on `ft06`, `ft10` and `la01`–`la20`, the
  same 17 are proved optimal and the gap of the others falls (`ft10` 1031 → 970). A proof can
  take up to about twice as long (`la17` 0.5 → 0.9 s).

## [0.18.0] - 2026-10-29

Depends on u-numflow 0.16.

### Changed

- **Breaking**: `ga::GaProblem::initial_individuals` takes the run's `Deadline`
  (`initial_individuals(&self, deadline: &Deadline)`). The runner's `time_limit_ms` covered the
  first population's scoring and the generations but not the problem's seeding, so a problem
  whose seeds cost time (a local search on each) ran past its limit by as long as the seeding
  took. A seeding that takes time stops when `deadline.passed()` and returns the seeds made so
  far; one that does not ignores the argument. `stop::Deadline` (also `u_metaheur::Deadline`)
  is public: `Deadline::start(limit_ms)` and `passed()`.

### Fixed

- `time_limit_ms` of the ALNS, BRKGA, SA, tabu and VNS runners covers the whole run, as the
  GA's did: their clock started after the initial solution (and the ALNS / SA temperature
  calibration, the BRKGA first population's decoding), so a costly start ran past the limit by
  as long as it took -- 50 calibration samples of a 10 ms repair are 0.5 s, 200 decodings of
  10 ms are 2 s. The calibration stops sampling at the limit, and BRKGA decodes the first
  population and each generation's offspring until the limit (at least the first; an undecoded
  chromosome ranks last).

## [0.17.0] - 2026-10-28

Depends on u-numflow 0.15.

### Added

- `ga::GaConfig::distinct_fitness` (`with_distinct_fitness`): each generation keeps its
  offspring's fitness values apart from one another and from the elites' (Prins 2004's spacing
  rule) -- an offspring that scores the same as one already in the generation is mutated and
  scored again, once. Clones then cannot fill the population, which otherwise
  converges onto copies of its best and ends at the stagnation limit. Off by default. **Breaking**
  for code that builds `GaConfig` as a struct literal without `..GaConfig::default()`: the new
  field must be given.

## [0.16.0] - 2026-10-28

Depends on u-numflow 0.15.

### Added

- `cp::BranchAndBoundSolver` solves the flexible job shop: an operation may be
  performed as exactly one of its alternatives (`Constraint::Alternative` over
  optional fixed-duration intervals, each on its own resource and for its own
  duration). The search branches on (operation, alternative) pairs in Giffler
  & Thompson's conflict set, plus one branch that closes the first pair's
  alternative to its operation, so it still reaches every active schedule and
  proves its result optimal when it runs to the end. The solution marks the
  chosen alternative present and the others absent; an alternative whose
  length the operation's duration range excludes is never chosen. Optional
  intervals outside an alternative, and precedences on alternatives, remain
  outside the solver's class (`Unknown`).
- `cp::SimpleCpSolver` places an interval with alternatives as the alternative
  that would end first -- that one present with the interval's start and end,
  the others absent. Before, it placed every alternative as present and the
  model's check reported the solution `Unknown`.

### Changed

- `cp::BranchAndBoundSolver` propagates at every node: precedences narrow each
  interval's window to what a schedule shorter than the best found must keep,
  and edge finding on each resource (Vilím's Θ-Λ-tree, O(k log k)) orders an
  interval after a set it cannot precede and before a set it cannot follow.
  A node whose window empties is pruned, and an interval that must start later
  than it could start now is not branched on. Among intervals that can start
  at the same time, the one with the longest chain of successors is branched
  on first, so the first schedule found is a better one. Fisher & Thompson's
  ft06 is proved in 140 nodes instead of 663; within 10 s, Lawrence's la08 and
  la17 are now proved optimal and the mean gap to the best known makespans
  over 20 JSPLIB instances drops from 3.9 % to 1.2 %. Results that were proved
  optimal are unchanged; schedules cut off by the time limit can differ.

## [0.15.0] - 2026-10-28

Depends on u-numflow 0.15.

### Added

- `cp::BranchAndBoundSolver`: an exact `CpSolver` for disjunctive scheduling
  models -- fixed-duration intervals, `NoOverlap` groups as unary resources,
  `Precedence` with a nonnegative delay, start/end bounds as deadlines, makespan
  objective. Depth-first branch and bound over active schedules (Giffler &
  Thompson) with head/tail and Jackson preemptive one-machine lower bounds; `Optimal` and
  `Infeasible` only when the search ran to the end, `Feasible` / `Timeout`
  when the time limit cut it off. A model outside that class is reported
  `Unknown`, not searched. Proves Fisher & Thompson's ft06 optimum (55) in
  under a thousand nodes. `with_incumbent(solution)` starts the search from a
  known schedule (a heuristic's, or an earlier run's): its makespan bounds
  the search from the first node, and it is the answer unless a shorter one
  is found -- proved optimal when the search runs to the end.

- `VERSION`: the crate's own version (`CARGO_PKG_VERSION`) as a constant at the
  crate root, so a consumer can report what it was built against without
  reading a lock file -- which names the wrong version once the crate is linked
  from another package.

## [0.14.1] - 2026-10-20

Depends on u-numflow 0.14.

### Changed

- WebAssembly `run_sa`: with no `initial_temp` the start is calibrated to the tour
  lengths (a twentieth of the typical worsening of a 2-opt move from the
  nearest-neighbour tour, measured before the run) instead of an absolute 1000. An
  absolute start is a random walk when the coordinates are small and a plain descent
  when they are large, so the same cities returned tours up to 9 % longer depending
  on the unit of the coordinates. `initial_temp` is now optional (`number | null` in
  the `.d.ts`); a value still sets an absolute temperature, as before.
- `run_ga` and `run_sa` run through `solve_ga` / `solve_sa`, which return the wire
  error type, so the tests drive the same path as the exports.

## [0.14.0] - 2026-10-18

Depends on u-numflow 0.14.

### Added

- `TemperatureScale` (`SaConfig::temperature_scale`, `AlnsConfig::temperature_scale`):
  what a configured temperature is measured in. `Calibrated { samples }` makes the
  start and the floor multiples of the objective's own scale -- the median amount by
  which a neighbouring solution (a destroy/repair candidate, for ALNS) is worse than
  the initial one, sampled before the run -- so `initial_temperature = 1` accepts a
  typical worsening with probability 1/e whatever the unit of the cost.
  `with_relative_temperature` sets it; `Absolute` is the previous behaviour.
- `SaResult::temperature_unit` and `AlnsResult::temperature_unit`: the factor the
  configured temperatures were multiplied by (the measured scale, or 1).

### Changed

- **Breaking**: the default temperature scale is `Calibrated`, with
  `initial_temperature` 1 and `min_temperature` 1e-3 (SA and ALNS; they were 100 and
  1e-6 / 0.01 in the unit of the cost). A default of 100 is a random walk whenever the
  cost differences between neighbours are fractions of a unit, and one far below them
  never leaves the first basin; a number in the unit of the cost cannot be right for
  more than one objective. `with_initial_temperature` and `with_temperature` still set
  an absolute temperature and are unchanged. A configuration that left the
  temperature at its default now follows the objective -- set the absolute values to
  keep the old behaviour.
- The ALNS and SA configuration docs state the unit of the temperature and how the
  scale is chosen.

## [0.13.0] - 2026-10-17

Depends on u-numflow 0.14.

### Fixed

- `GaConfig::time_limit_ms` covers the whole run. The clock used to start after
  the first population was scored, and scoring a population never looked at it,
  so on a problem whose evaluation is expensive a short limit ran whole
  generations over (a 1.5 s limit ended near 2.7 s on a 300-customer routing
  instance). The clock now starts with the run, and both scoring a population
  and breeding one stop at the budget -- an expensive `mutate` (a local search)
  runs on every child -- keeping the individuals produced so far (always at
  least one).

### Changed

- The WebAssembly `run_ga` and `run_sa` run this crate's `GaRunner` and
  `SaRunner` on the travelling-salesman tour; they ran loops of their own,
  seeded from the clock, so no run could be reproduced and the runners'
  settings did not reach JavaScript. Both take `seed` and `time_limit_ms` and
  report `stop_reason`. `run_ga` keeps its operators (order crossover, swap
  mutation, tournament of three, a tenth of elites, a nearest-neighbour tour in
  the first population) and runs the `generations` it is given.

## [0.12.1] - 2026-10-16

### Changed

- Depends on u-numflow 0.14 (no change to this crate's API).

## [0.12.0] - 2026-10-16

Depends on u-numflow 0.13.

### Added

- `GaProblem::initial_individuals` — individuals the initial population
  starts from (seeds from constructive heuristics), before the random ones.
  The runner takes at most `population_size` of them; the default is none, so
  existing problems are unchanged.
- **Breaking:** a wall-clock budget for every metaheuristic —
  `time_limit_ms: Option<u64>` (and `with_time_limit_ms`) on `SaConfig`,
  `AlnsConfig`, `BrkgaConfig`, `TabuConfig` and `VnsConfig`, as `GaConfig`
  had. A run that spends it stops with `StopReason::TimeLimit` and the best
  solution found by then; `Some(0)` is refused by `validate`. Breaking only for
  code that builds these configs as struct literals.

### Fixed

- `GaConfig::time_limit_ms` is honoured in WebAssembly: the limit was read
  through `std::time::Instant`, which WebAssembly lacks, so it was compiled
  out there and a run went to its generation budget. Every runner now reads
  the clock through `web-time` (`performance.now()` in WebAssembly), and so
  does `SimpleCpSolver`'s `solve_time_ms`, whose `Instant::now()` panicked in
  WebAssembly.
- A run with a large generation or iteration budget — the natural setting
  when a time limit is what ends it — no longer reserves its history for the
  whole budget up front: GA, BRKGA, Tabu and VNS allocated
  `max_generations` / `max_iterations` entries before starting, so
  `usize::MAX` panicked (capacity overflow) and ten million reserved 80 MB.

- A result the package fails to hand back to JavaScript is refused as
  `internal`, not as `malformed_input` with `parameter: "result"` — the fault
  is the package's, not the caller's input. `internal` joins the refusal codes
  (`codes()`, the README table).

## [0.11.0] - 2026-10-16

### Added

- `codes()`: every refusal `code` the package throws, with the fields that
  can come with it -- `{ refusals: [{ code, fields }], violations: [] }`, the
  shape every engine package shares -- built from the table the refusals are
  built from, so a caller that translates codes can check its list against the
  package's.

### Fixed

- The README lists the `index` a `malformed_input` carries inside an array; a
  test keeps the table and `codes()` equal.

## [0.10.0] - 2026-10-15

### Added

- `StopReason` — why a run stopped, one closed vocabulary: `Completed`,
  `Optimal`, `TargetReached`, `IterationLimit`, `NoImprovement`, `TimeLimit`,
  `Cancelled` (`name()` gives the snake_case wire name; serde with the `serde`
  feature). Every runner reports it as `stop_reason`, set where it stops.

### Changed

- **Breaking:** the termination flags are replaced by `stop_reason` —
  `GaResult::{stagnated, cancelled, timed_out}`, `BrkgaResult::{stagnated,
  cancelled}`, `SaResult::cancelled` and `AlnsResult::cancelled`;
  `TabuResult` and `VnsResult` gain it. The flags could not say why a run with
  none of them set had stopped (its budget, or SA cooling to its minimum), and
  Tabu and VNS said nothing at all.

### Fixed

- `AlnsResult::iterations` of a cancelled run was estimated from the cost
  history's sampling interval; it is now the iterations that ran.

## [0.9.0] - 2026-10-14

### Added

- `CpModel::check(&solution) -> Vec<CpViolation>`: every way a CP solution
  breaks its model — a start, end or duration outside its domain, an end past
  the horizon, `end ≠ start + duration`, a missing mandatory interval, and each
  constraint (overlap, precedence gap, over-capacity, start/end not together,
  alternative count). An absent optional interval is exempt, as in CP generally.

### Changed

- `SimpleCpSolver` checks its own placement against the model and reports
  `Unknown` instead of `Feasible` when it breaks anything — it placed from each
  start's lower bound by precedence and no-overlap only, and called the result
  feasible even past the horizon, outside a start's domain, or over a
  cumulative capacity. The intervals are still returned. Its documentation now
  says it reads no `SolverConfig` setting.

## [0.8.1] - 2026-10-13

Depends on u-numflow 0.12.

## [0.8.0] - 2026-10-13

Depends on u-numflow 0.11.

### Changed

- **Breaking:** `ConfigError::OutOfRange` reports an open (excluded) bound apart
  from a closed one: new fields `exclusive_min` and `exclusive_max`, while `min`
  and `max` now hold closed bounds only. A side carries at most one of its two —
  `initial_temperature` (> 0) is refused with `exclusive_min: Some(0.0)`,
  `min: None`; `reaction_factor` in (0, 1] with `exclusive_min: Some(0.0)`,
  `max: Some(1.0)`; `cooling.alpha` in (0, 1) with both `exclusive_*`. These
  bounds used to be reported as `min` / `max`, as if included. `Display` is
  unchanged.
- **Breaking:** WebAssembly: a `parameter_out_of_range` refusal carries an open
  bound as `exclusive_min` / `exclusive_max` instead of `min` / `max`.
  `initial_temp ≤ 0` is refused as `{ min: null, max: null, exclusive_min: 0 }`,
  `cooling_rate` outside (0, 1) as `{ min: null, max: null, exclusive_min: 0,
  exclusive_max: 1 }`. `min` and `max` are still always present; the
  `exclusive_*` fields appear only on an open end, so a refusal with closed
  bounds only (`mutation_rate` in [0, 1]) keeps its shape.
- **Breaking:** WebAssembly: `population_size`, `generations` and `iterations`
  are read as whole numbers rather than unsigned integers, so a negative count is
  refused by the range check like a too-small one — `population_size: -1` is
  `parameter_out_of_range` `{ parameter: "population_size", min: 2, max: null,
  got: -1 }`, as `1` is — instead of `malformed_input` ("invalid value: integer
  `-1`, expected usize"). A count with a fractional part (`2.5`) stays
  `malformed_input`, naming the field and saying it must be a whole number.
- **Breaking:** a setting whose accepted range ends at another setting is
  `ConfigError::OutOfRange` with that end as a bound, previously
  `ConfigError::Invalid` with the bound only in the text:
  `SaConfig::min_temperature` lies in (0, `initial_temperature`) (one range for a
  floor too high or not positive), `AlnsConfig::min_destroy_degree` in
  [0, `max_destroy_degree`], and `BrkgaConfig::mutant_fraction` in
  [0, 1 − `elite_fraction`) — the elites and mutants together leave room for
  offspring.
- **Breaking:** `GaConfig::elite_ratio` and `BrkgaConfig::elite_fraction` accept
  [0, 1): a ratio of 1, which makes every individual an elite in any population,
  is `ConfigError::OutOfRange` with `exclusive_max: Some(1.0)`, previously
  `ConfigError::Invalid`. An elite ratio that leaves no elite in the population
  given stays `Invalid` — it depends on the population size, not on a range.

### Fixed

- `AlnsRunner` panicked when `min_destroy_degree` equalled `max_destroy_degree`,
  a setting `AlnsConfig::validate` accepts: the degree was drawn from the half-open
  range `min..max`, which is empty. It is drawn from `[min, max]`, so equal ends
  are a fixed degree.

## [0.7.0] - 2026-10-07

Depends on u-numflow 0.10.

### Changed

- **Breaking:** `GaConfig`, `BrkgaConfig`, `SaConfig` and `AlnsConfig` `validate()`,
  and `GaRunner`, `BrkgaRunner`, `SaRunner` and `AlnsRunner` `run`, return
  `ConfigError` instead of `String`: `OutOfRange { parameter, min, max, got, range }`
  for a value outside what the setting accepts, `Invalid { parameter, reason }` for a
  setting wrong only beside the others (an elite ratio that leaves no elite) or a
  missing operator. `parameter()` names the field; `Display` reads as before
  (`population_size must be at least 2, got 1`).

## [0.6.3] - 2026-10-07

### Fixed

- WebAssembly: a value of the wrong type inside an argument -- a `null` or a
  string where a number belongs (`nodes[1]`), or a missing field -- is refused as
  `malformed_input` with `parameter` naming the field and `index` its position in
  its array. It named only the argument ("invalid type: null, expected f64"),
  so a caller could not say which row was wrong.

## [0.6.2] - 2026-10-07

Depends on u-numflow 0.9. No other change.

## [0.6.1] - 2026-10-04

### Changed

- Depends on u-numflow 0.8.


## [0.6.0] - 2026-10-03

### Changed

- **Breaking:** `SaRunner::run` and `SaRunner::run_with_cancel` return
  `Result<SaResult, String>`, like the GA, BRKGA and ALNS runners. An invalid
  `SaConfig` used to panic inside the library.

### Fixed

- **Breaking:** the configuration builders keep the value they are given and
  `validate()` refuses one out of range, with the value in the message. They
  used to clamp it silently: `with_mutation_rate(5.0)` ran at 1.0,
  `with_elite_inheritance_prob(0.3)` became 0.5 and was then refused as
  "must be > 0.5", `with_destroy_degree(0.5, 0.2)` raised the maximum so the
  "min <= max" check could never fire, and a NaN passed or panicked inside
  `clamp`. Covers `GaConfig` (elite ratio, crossover and mutation rate,
  convergence threshold), `BrkgaConfig` (elite and mutant fraction, elite
  inheritance probability) and `AlnsConfig` (destroy degree).
- `validate()` refuses NaN everywhere it checks a range; comparisons such as
  `x <= 0.0` let a NaN through.
- WASM `run_ga` refuses a `mutation_rate` outside [0, 1]
  (`parameter_out_of_range`); 5 used to behave as 1.

## [0.5.1] - 2026-10-03

### Fixed

- WASM: a NaN or ±Infinity anywhere in an argument is refused with
  `value_not_finite`, with `parameter` the path to it and `index` its position
  in that array. JSON has no such numbers, so it used to reach the wire schema
  as `null` and be refused as `malformed_input` ("invalid type: null, expected
  f64") — the wrong reason, and the library's own non-finite checks behind the
  binding could not be reached.

## [0.5.0] - 2026-09-30

### Changed

- Depends on u-numflow 0.7.

- **Breaking:** `run_ga` and `run_sa` throw an `Error` carrying a stable `code`
  (`insufficient_data`, `parameter_out_of_range`, `malformed_input`) and the
  values behind it (`parameter`, `min`, `max`, `got`) instead of a bare string.
  `err.message` reads as before, now with the value that was refused, but
  `String(err)` starts with `Error: `.

- The README says a browser without a bundler is not supported (the package
  loads its `.wasm` through an ES module import, which browsers refuse), instead
  of listing only the environments that work.

## [0.4.3] - 2026-09-30

### Added

- README: a quick-start example. The npm section described how the package
  resolves but never showed a call.

### Changed

- The publishing workflow runs the README's JavaScript examples against the
  built package before it publishes, so an example that throws is caught
  before a reader copies it.

### Fixed

- The README's "Key Traits" block showed trait definitions that do not match
  the crate (`Chromosome`, a BRKGA decoder returning a solution). It is now a
  table of the real traits and a runnable BRKGA and SA example. The Quick
  Start pointed at the git repository instead of the published crate.
  The README's Rust examples are now compiled and run with the doc-tests,
  so an example that stops matching the API fails CI.

## [0.4.2] - 2026-09-29

### Fixed

- **`run_sa` reported a tour length below zero, and chose its best tour by
  it.** The annealer tracks the tour length from each 2-opt move's delta, and
  the delta formula is wrong for one move: reversing the whole tour. On a
  cycle that changes nothing, but the two edges the formula reads are then the
  same edge, so it priced the move at minus twice that edge. Every run drifted:
  four nodes and 200 iterations gave `best_distance` = -72.8 (and 20 runs in
  20 were negative), and the tour returned as best was the one with the most
  drift, not the shortest. The move is now skipped, as reversing a single
  node already was; `best_distance` is the length of `best_tour`.

### Changed

- **Every exported WASM function declares its parameter types.** Inputs were
  typed `any`; `run_ga` and `run_sa` now take `GaConfig` and `SaConfig`, with
  the defaulted settings optional, so a misspelt setting does not compile.
  The runtime path is unchanged.
- The publishing workflow now also fails if an exported function takes a
  parameter typed `any` (`check-typed-dts.sh`).

## [0.4.1] - 2026-09-20

### Added

- **Every exported WASM function declares its return type.** They were typed
  `(...) => any`, with the output's field *names* in the doc comment and the
  element types only in the README -- so a consumer's wrong assumption about a
  result's shape compiled and shipped. `as` is the only thing that can be
  written against `any`, and it is exactly the construct that silences this.

  The declarations are derived from the structs the binding already
  serialises, so there is no second copy to drift: `tsify` emits the interface
  and `unchecked_return_type` names it in the signature. The runtime path is
  unchanged -- same serializer, same bytes. An optional field is declared
  `T | undefined`, which is what the binding sends.

  A publish-path check (`scripts/check-typed-dts.sh`) fails the release if any
  exported function returns `any`, or if a declaration names a type the file
  does not declare. It runs before publishing rather than beside it in CI,
  because the two run on the same push.

  Inputs remain `any`; they are validated at the boundary.

### Changed

- `u-numflow` pin moves to 0.6 (tail-precise normal functions). No change in
  this crate's own code or output; not a release on its own.

## [0.4.0] - 2026-09-07

### Changed (breaking)

- **`rand` is now 0.10** (previously 0.9). `rand::Rng` appears in this crate's
  public signatures — the genetic operators (`order_crossover`, `pmx_crossover`,
  `swap_mutation`, `insert_mutation`, `invert_mutation`) and the selection
  strategies are generic over `R: Rng` — so the two versions are not
  interchangeable at the boundary. Callers must move to `rand` 0.10 as well.
  The generated sequences for a given seed are unchanged, so seeded runs
  reproduce the previous release's results.
- **The minimum supported Rust version is now declared as 1.87** and is verified
  by building on that exact toolchain; 1.86 and below fail. The requirement comes
  from this crate's own use of `unsigned_is_multiple_of`, stabilised in 1.87 —
  not from its dependencies, which would suggest a lower figure. The crate
  previously declared no `rust-version` at all.
- **`u-numflow` is now required at 0.4** (previously 0.3), following that crate's
  own `rand` 0.10 break.

### Changed

- **`getrandom` is now 0.4** on WebAssembly targets, reaching the browser entropy
  source through its `wasm_js` crate feature alone. The
  `RUSTFLAGS --cfg getrandom_backend="wasm_js"` that 0.3 required is no longer
  needed.

## [0.3.2] - 2026-07-05

### Fixed

- npm: expose the `./package.json` subpath in the `exports` map so tools
  that `require('<pkg>/package.json')` (license scanners, version
  reporters) keep working alongside the conditional exports introduced in
  the previous release (`ERR_PACKAGE_PATH_NOT_EXPORTED`).

## [0.3.1] - 2026-07-05

### Fixed

- **npm packaging — Node-compatible entry.** The npm package previously
  shipped only the wasm-bindgen *bundler*-target output, whose static
  `.wasm` import fails on Node's CJS path (`tsx`/`ts-node` in non-ESM
  packages) with an opaque `SyntaxError: Invalid or unexpected token`.
  The package now additionally ships the *nodejs*-target CJS glue under
  `node/` and routes Node consumers to it via a conditional `exports`
  map (`node` → CJS with filesystem wasm loading, `default` → bundler
  ESM). `require()`, native ESM `import`, and CJS TS runners all work
  without loader hooks. A pre-publish smoke test (CJS `require` + ESM
  `import`) now guards this path in CI. Rust API unchanged.

### Changed

- `u-numflow` dependency `^0.2` → `^0.3` (compatible; 0.3.0 publishes the
  previously-unreleased `wasm` feature and input-validation hardening —
  no API used by this crate changed).


## [0.3.0] - 2026-06-12

### Changed — BREAKING (WASM)

- WASM config objects (`run_ga`, `run_sa`) now **reject unknown keys** with an
  explicit `unknown field` error instead of silently ignoring them
  (`serde(deny_unknown_fields)`). Typos and unsupported options previously
  failed silently; remove any extra keys from config objects when upgrading.

## [0.2.1] - 2026-06-10

### Changed

- WASM: dropped legacy `*_json` parameter-name suffixes — exported functions
  take native JS objects/arrays, and JSON-string arguments are now rejected
  early with a descriptive error.

## Earlier releases

- 0.2.0 — 2026-03-08
- 0.1.0 — 2026-02-09
