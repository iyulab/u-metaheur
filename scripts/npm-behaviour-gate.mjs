// Binding behaviour gate: errors and absent values as a JS caller sees them.
//
// An import-only smoke test proves the package loads, not that any binding
// answers with the documented shape. The host-target tests never build a JS
// `Error` and serialize with serde_json, so what is only observable against
// the built package is whether a refusal arrives as an `Error` carrying
// `code` and its fields, and an absent value as `null` rather than
// `undefined` or `NaN`.
//
//   PKG_NAME=<package-name> node scripts/npm-behaviour-gate.mjs
//
// Run it from a directory where the package is installed -- the publish
// workflow's smoke directory, or any directory with a local build under
// node_modules. The package is resolved from the working directory, not from
// this file. The publish workflow runs it after the README examples and before
// `npm publish`; keeping the assertions in a file rather than in the workflow
// means the same checks can run against a local build before the push that
// publishes, so an assertion the engine no longer satisfies is found there.

import { createRequire } from 'node:module'
import { join } from 'node:path'
import { pathToFileURL } from 'node:url'

const pkg = process.env.PKG_NAME
if (!pkg) {
  console.error('usage: PKG_NAME=<package-name> node npm-behaviour-gate.mjs')
  process.exit(2)
}
const requireFromCwd = createRequire(join(process.cwd(), 'noop.js'))
const m = await import(pathToFileURL(requireFromCwd.resolve(pkg)).href)
let checks = 0
const ok = (c, msg) => { checks++; if (!c) throw new Error(msg) }
const refusal = (f) => { try { f() } catch (e) { return e } return null }


const isRefusal = (e, code) => e instanceof Error && e.code === code && typeof e.message === 'string' && e.message.length > 0
// The corners of a unit square: the shortest closed tour is its perimeter.
const nodes = [[0, 0], [1, 0], [1, 1], [0, 1]]
const isTour = (t) => Array.isArray(t) && t.length === nodes.length && [...t].sort().join() === '0,1,2,3'

// Results arrive as plain objects with the documented keys.
const ga = m.run_ga({ nodes, population_size: 30, generations: 50, seed: 7 })
ok(ga.best_distance === 4 && isTour(ga.best_tour) && ga.stop_reason === 'iteration_limit',
  `run_ga on a unit square: ${JSON.stringify(ga)}`)
ok(m.run_ga({ nodes, population_size: 30, generations: 50, seed: 7 }).best_tour.join() === ga.best_tour.join(),
  'run_ga: the same seed gives the same tour')
const sa = m.run_sa({ nodes, iterations: 2000, seed: 7 })
ok(sa.best_distance === 4 && isTour(sa.best_tour) && sa.stop_reason === 'iteration_limit' && sa.iterations_run === 2000,
  `run_sa on a unit square: ${JSON.stringify(sa)}`)
ok(m.run_sa({ nodes, iterations: 2000, seed: 7 }).best_tour.join() === sa.best_tour.join(),
  'run_sa: the same seed gives the same tour')
// A refusal is an Error carrying `code` and the fields behind it.
for (const run of [m.run_ga, m.run_sa]) {
  let e = refusal(() => run({ nodes: [[0, 0]] }))
  ok(isRefusal(e, 'insufficient_data') && e.parameter === 'nodes' && e.min === 2 && e.got === 1,
    `${run.name}: one node: ${JSON.stringify(e)} ${e}`)
  e = refusal(() => run({ nodes, seed: -1 }))
  ok(isRefusal(e, 'parameter_out_of_range') && e.parameter === 'seed' && e.min === 0 && e.got === -1,
    `${run.name}: seed -1: ${JSON.stringify(e)} ${e}`)
  e = refusal(() => run({ nodes, time_limit_ms: 0 }))
  ok(isRefusal(e, 'parameter_out_of_range') && e.parameter === 'time_limit_ms' && e.min === 1 && e.max === null && e.got === 0,
    `${run.name}: time_limit_ms 0: ${JSON.stringify(e)} ${e}`)
  e = refusal(() => run({ nodes: [[0, 0], [NaN, 0], [1, 1]] }))
  ok(isRefusal(e, 'value_not_finite') && e.parameter === 'config.nodes[1]' && e.index === 0,
    `${run.name}: NaN coordinate: ${JSON.stringify(e)} ${e}`)
  e = refusal(() => run({ nodes: [[0, 0], [1, Infinity], [1, 1]] }))
  ok(isRefusal(e, 'value_not_finite'), `${run.name}: infinite coordinate: ${JSON.stringify(e)} ${e}`)
  e = refusal(() => run({ nodes, no_such_option: 1 }))
  ok(isRefusal(e, 'malformed_input'), `${run.name}: unknown key: ${JSON.stringify(e)} ${e}`)
  e = refusal(() => run({ nodes: [[0, 0], [1, null], [1, 1]] }))
  ok(isRefusal(e, 'malformed_input') && typeof e.parameter === 'string' && e.parameter.includes('nodes'),
    `${run.name}: null coordinate is not read as 0: ${JSON.stringify(e)} ${e}`)
  e = refusal(() => run(JSON.stringify({ nodes })))
  ok(isRefusal(e, 'malformed_input'), `${run.name}: a JSON string: ${JSON.stringify(e)} ${e}`)
  e = refusal(() => run())
  ok(isRefusal(e, 'malformed_input'), `${run.name}: no argument: ${JSON.stringify(e)} ${e}`)
}

// A negative count and a too-small count are the same refusal.
for (const got of [-1, 1]) {
  const e = refusal(() => m.run_ga({ nodes, population_size: got }))
  ok(isRefusal(e, 'parameter_out_of_range') && e.parameter === 'population_size' && e.min === 2 && e.max === null && e.got === got,
    `population_size ${got}: ${JSON.stringify(e)} ${e}`)
}
let e = refusal(() => m.run_ga({ nodes, population_size: 2.5 }))
ok(isRefusal(e, 'malformed_input') && e.parameter === 'population_size', `population_size 2.5: ${JSON.stringify(e)} ${e}`)
e = refusal(() => m.run_ga({ nodes, generations: 0 }))
ok(isRefusal(e, 'parameter_out_of_range') && e.parameter === 'generations' && e.min === 1 && e.got === 0,
  `generations 0: ${JSON.stringify(e)} ${e}`)
e = refusal(() => m.run_sa({ nodes, iterations: 0 }))
ok(isRefusal(e, 'parameter_out_of_range') && e.parameter === 'iterations' && e.min === 1 && e.got === 0,
  `iterations 0: ${JSON.stringify(e)} ${e}`)

// An open bound is carried as an exclusive bound, with the closed one null.
e = refusal(() => m.run_sa({ nodes, cooling_rate: 1 }))
ok(isRefusal(e, 'parameter_out_of_range') && e.parameter === 'cooling_rate' && e.min === null && e.max === null &&
  e.exclusive_min === 0 && e.exclusive_max === 1 && e.got === 1, `cooling_rate 1: ${JSON.stringify(e)} ${e}`)
e = refusal(() => m.run_sa({ nodes, initial_temp: 0 }))
ok(isRefusal(e, 'parameter_out_of_range') && e.parameter === 'initial_temp' && e.min === null && e.exclusive_min === 0 &&
  !('exclusive_max' in e) && e.got === 0, `initial_temp 0: ${JSON.stringify(e)} ${e}`)

// The catalogue lists every code a refusal above carried.
const catalogue = m.codes()
const listed = new Set(catalogue.refusals.map((r) => r.code))
for (const code of ['insufficient_data', 'parameter_out_of_range', 'value_not_finite', 'malformed_input', 'internal']) {
  ok(listed.has(code), `codes() lists ${code}: ${JSON.stringify(catalogue)}`)
}
ok(catalogue.refusals.every((r) => Array.isArray(r.fields)) && Array.isArray(catalogue.violations) && catalogue.violations.length === 0,
  `codes() shape: ${JSON.stringify(catalogue)}`)

console.log(`behaviour gate: ok (${checks} checks)`)
