# Changelog

Provider-specific changes are recorded here. Core changes are recorded in the
repository-root changelog and use an independent release lifecycle.

## [Unreleased]

- Warn with `UnknownSettingWarning` when `config` contains a name that is not an
  engine setting or `config.operators` a name that is not a stage, and when a solver setting is written beside `config` instead of
  inside it. Both were accepted without effect, so `rtoll: 1e-9` ran at the default
  tolerance. A later release will reject them; correct or remove such settings now
  (#396).

## [0.11.0] - 2026-12-31

Require the matching `op-engine==0.11.0` core, published separately before
the provider.


- Compiled JAX adaptive discovery integrates the same duration as its recorded
  clock advance, rounding down within the proposed size and refusing steps below
  the forward clock spacing. Known non-finite attempts retain their named error.

- **Changed adaptive steps:** compiled JAX explicit discovery keeps one step size
  across output times and estimates the first step when `dt_init` is unset, like
  the core solver. Block discovery does the same. A step that stays non-finite
  raises the core `NonFiniteStepError` (#355, #358).
- Support adaptive runs with eager Torch states, which previously failed when the
  provider passed a Torch dtype to the core (#368).
- Accept `fixed_loop` and `fixed_scan_checkpoint` for implicit and IMEX methods, so
  JAX solves compile one step instead of every step. Omitting `fixed_loop` keeps the
  unrolled loop (#365).

- Compile typed `advection` and `transport` operators along non-uniform
  continuous axes for explicit, IMEX, adaptive and replayed execution. These
  axes were previously rejected. All typed spatial
  operators, including diffusion, now judge uniformity relative to the coordinate
  magnitude and spacing, not by a fixed `1e-12`. Diffusion results change on very
  finely spaced non-uniform axes, which were previously treated as uniform.
  Uniform axes with large coordinate offsets, previously judged non-uniform because
  of rounding, are now treated as uniform; diffusion on them changes only at
  roundoff level. Results on other uniform axes are unchanged.
  Transported states are densities; the README describes the end-cell widths.
- Exclude the descriptive core `AdaptiveStepSchedule.rejected_attempts` counts
  from the prepared-execution cache key, so schedules that differ only in
  recorded rejections share one prepared replay. Adaptive schedules discovered
  through the core solver (for example NumPy `run_adaptive`) carry the counts;
  compiled JAX explicit adaptive discovery still records `None` (#356).

## [0.10.2] - 2026-12-12

Require the matching `op-engine==0.10.2` core, published separately before
the provider. Provider runtime source remains
unchanged from 0.10.1; new core qualification and documentation retain their
explicit CPU and manufactured-model scope.

- Qualify existing per-individual time-table intervention windows against analytic
  and one-individual controls, including prepared JAX execution; document shared
  boundary-union costs without introducing a new forcing API.

## [0.10.1] - 2026-12-09

- Require the matching `op-engine==0.10.1` core. Publish separately after
  the core, retaining the existing provider integration contract.

## [0.10.0] - 2026-12-08

Prepared provider release with `op-engine==0.10.0`.

### Fixed

- Keep prepared table test inputs at their declared dtype when JAX x64 is enabled;
  collect published-FlepiMoP integration tests independently of the newer simulator
  array-broker contract.

- Use core namespace discovery for native PyTree arrays and create provider
  evaluation-time columns on the state-history device, including native Torch
  and CuPy histories (#307).

### Changed

- Align the published provider's exact core dependency with `op-engine==0.10.0`.

### Added

- Qualify the provider hybrid tau-leaping partition: random-stream reproducibility
  with the same seed, population-sum conservation with the `fractional_clip`
  policy and fractional initial states, and strict-rejection behavior for
  fractional source state departures exceeding source capacity.

- Expose accepted-firing counts for fixed and adaptive tau-leaping in pure and
  hybrid execution through the existing optional recorder sidecar.

- Honor producer and configured forcing boundaries in hybrid fixed-tau runs
  with explicit residual methods, preserving output cadence and leap budgets.

- Add an explicit jump-first hybrid Lie-splitting order while preserving the
  existing drift-first default, stochastic sampler indices and SSA recording.

- Expose the opt-in `fractional_clip` fixed-tau policy in hybrid mode when the
  installed core supports it; preserve strict rejection and fail explicitly
  when the selected policy is unavailable.

- Support optional accepted-firing counts for hybrid direct SSA across output
  intervals, without changing the trajectory or random stream.

- Consume compiler state-map records in ordinary flat eager explicit fixed,
  adaptive and replayed execution, with explicit post-event output semantics.
  Require adaptive map identity and reject unsupported prepared, structured,
  stochastic/hybrid and scan/compact paths before executing an ordinary RHS.

- Add opt-in independent adaptive schedules for compiler-proven JAX blocks,
  with per-block context and replay diagnostics, equal-length batching without
  padded ODE steps, a batch-size limit and serial replay. Preserve shared-mesh
  defaults and qualify frozen-mesh parameter/initial-state gradients, proof
  refusal and bounded CPU discovery/compile/replay/memory measurements.

### Fixed

- Allow ordinary provider imports and runs with the previously published
  `op-engine==0.9.1`; explicitly reject state-map execution when that core lacks
  the newer state-map API.

- Honor explicit provider fixed-loop controls on ordinary and prepared flat,
  PyTree and block solves, retaining omitted-setting defaults. Separate general
  scan rematerialization from existing DOPRI5 step/chunk checkpoint policies,
  reject conflicting or unsupported selections, and preserve the unbounded
  provider step limit through configuration JSON round-trips.

## [0.8.0] - 2026-10-19

- Last synchronized release of `flepimop2-op_engine` and `op-engine`. See the
  repository-root changelog and the exact `v0.8.0` tag for that release.
