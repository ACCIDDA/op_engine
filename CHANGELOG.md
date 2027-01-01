# Changelog

Notable user-facing changes are recorded here. Versions follow semantic
versioning while the project remains pre-1.0.

## [Unreleased]

- Add `first_crossing`, which finds when stored series first cross a level, from above or
  below. The time has first and second derivatives in JAX and PyTorch. With the
  right-hand side as slopes its error is of order four in the output interval. The solution
  is not changed: resets and switches at a crossing are still unsupported (#291).
- `compiled_diffrax_term` accepts models with time-varying parameter tables, which are
  passed in `args` with their time axis. The new `compiled_forcing_times` gives the kinks
  of linear tables and the jumps of held tables for Diffrax's `ClipStepSizeController`.
  Operators, history and impulses are still refused (#400).

- Retain only requested output rows in opt-in bounded CPU Torch compiled fixed
  explicit scans, using functional row updates and int32/int64 metadata. Required
  Inductor controls compare full histories bitwise and first gradients against independent discrete
  references and the stacked path in both precisions. Existing scan-local bounds count metadata;
  graph size and autograd intermediates can still grow with internal steps (#373).

- Skip the unused full step in fixed and replayed `implicit-euler`, `imex-euler` and
  `imex-trbdf2` steps. Eager runs make one third fewer right-hand-side calls, Jacobian
  evaluations and linear solves; compiled JAX runs already dropped that step, and now
  trace less. States come from the two half steps and are unchanged, as are live
  adaptive runs, replay signatures and recorded schedules. A fixed step no longer fails
  when only the unused full-step matrix is singular (#364).

- Cross-check eager adaptive benchmark work against independently profiled solver/RHS calls, retain per-interval discovery counts in hierarchical reports, and document existing phase/work fields across the compiler, solver and statistical harnesses. Producing-mesh work remains separate from replay/AD costs; completed historical GPU receipts are distinguished from new qualification (#389).

- Preserve rejected attempts and logical RHS-stage counts from compiled JAX provider discovery, including startup probes, retries, forcing segments, step doubling and FSAL reuse. Device counters reject potentially overflowing budgets before allocation; historical core schedule constructors receive only supported metadata fields. These are numerical work counts, not trace calls or kernel counts (#361).

- Record optional per-output-interval `AdaptiveStepSchedule.rhs_evaluations` for eager adaptive discovery, counting actual solver-issued RHS calls including startup probes and rejected attempts. Counts are descriptive and excluded from replay identity and provider execution caches. Opaque SDIRK nonlinear solvers leave RHS counts unavailable; IMEX counts only its explicit RHS callback (#361).
- Accept two-dimensional SciPy CSR/CSC sparse arrays at eager CPU operator and assembled-Jacobian boundaries. Required NumPy controls cover solves, original residuals, transpose, index widths, reductions and registered action pairings. Existing stage-builder and Kronecker outputs remain CSR matrices; sparse vectors are refused as operators (#387).

- Use a consistently weighted Armijo merit function for opt-in scaled Newton--Krylov convergence, freezing component scales at each current iterate. Candidate-based convergence and raw residual diagnostics are unchanged. Scaled-mode replay signatures distinguish the new globalization rule; rediscover older scaled schedules. Default residual-mode signatures and acceptance are unchanged (#371).
- Add a required test-only strict Array API qualification slice for fixed Euler, Heun, RK4 and DOPRI5 kernels: float32/float64 under standard revisions 2024.12 and 2025.12, with optional extensions disabled. Other drivers, methods, transformations and devices retain their separate qualification scopes (#385).
- Refresh the current released-core qualifier to engine 0.11.0/system 0.13.0, retaining the historical engine 0.10.0/system 0.11.0 recipe and independent numerical controls. This does not qualify the released framework broker/provider tuple (#386).

- Qualify the Diffrax adapter against released op_system 0.13.0 and update its
  install instructions (#348).

## [0.11.0] - 2026-12-31

This minor release adds transport on non-uniform grids, adaptive step control
across output times, compiled implicit scans and solver diagnostics. Live adaptive
meshes and results can change within the requested tolerances; recorded schedules
replay unchanged. Grid-uniformity and float32 `dx` changes are described below.


- Refuse adaptive steps below the forward clock spacing, keeping recorded durations consistent with clock advances and preserving non-finite retry diagnostics (#355).

- Assemble SDIRK2 nonlinear diagnostics once per run instead of after every
  attempted step, removing a cost that grew quadratically with the step count.
  Record contents are unchanged, including after a failed run (#363).
- Add trailing `NonlinearIntegrationDiagnostics.scaled_residual_norm`, the
  per-stage weighted norm under scaled Newton convergence and `None` otherwise.
  Consumers that rebuild the record field by field must forward it (#370).
- **Changed adaptive steps:** live adaptive runs keep one step size across output
  times instead of restarting in every output interval, so extra output times no
  longer cause repeated rejections. `AdaptiveConfig.dt_init` now sets the first
  step of the run only. When it is `None`, the first step comes from the new
  `initial_step_size` estimate instead of the first output interval, except for
  IMEX methods. Accepted steps and results change within tolerance; recorded
  schedules replay unchanged (#355).
- Round each adaptive step to the resolution of the time coordinate, so recorded
  steps add up to their output interval. Long runs at large time offsets no longer
  fail with "Adaptive schedule steps must sum to each output interval" (#355).
- Raise `NonFiniteStepError`, a `RuntimeError` naming the time, step size and
  state components, when an adaptive step is still non-finite at a step limit. A
  non-finite starting state, or explicit first derivative, fails at once.
  Tolerance failures keep their messages (#358).
- Remove the internal `AdaptiveAdvanceParams` argument bundle (#355).
- Keep only requested output rows in scanned adaptive replay, as fixed-step scans
  already do, so state-sized forward memory no longer grows with the recorded
  step count. Values are bitwise unchanged (#372).
- Accept dense base operators from any supported namespace, and traced step sizes,
  in `make_stage_operator_factory`. IMEX methods can now run under `jax.jit` and
  scanned replay with JAX operators. SciPy sparse operators still need a concrete step
  size (#366).
- Skip the unused embedded error estimate in fixed trapezoidal and BDF2 steps and in
  trapezoidal replay, saving one right-hand side, Jacobian and linear solve per
  step. States are unchanged. Implicit Euler and TR-BDF2 are not affected, because
  their accepted state uses the estimate's half steps (#364).
- Support `forcing_breakpoints` in fixed scans through the compiled Torch loop
  adapter, which previously failed to trace them (#374).
- Add a guide to fitting an unknown start time, with a tested convention for outputs
  before the origin and gradients through fixed steps, recorded steps and Diffrax
  (#347).
- Support implicit, Rosenbrock, SDIRK2 and IMEX methods in `RunConfig(fixed_loop=...)`.
  With JAX, one step is traced instead of every step, so compile time no longer
  grows with the number of output times. The default remains `"unroll"`. A scanned
  SDIRK2 run raises `NonlinearIntegrationConvergenceError` after its last step
  rather than at the first failed one (#365).

- Accept strictly increasing cell centers in `build_advection_matrix` through
  `dx=None, grid=...`, as `build_diffusion_matrix` already does. Upwind flux
  differences are divided by each cell's inferred width, so the width-weighted
  total is conserved. Uniform `dx` operators are unchanged, except that a NumPy
  float64 scalar `dx` no longer promotes a float32 result; periodic non-uniform
  grids are rejected. Periodic boundaries in both builders now judge uniformity
  relative to the coordinate magnitude and spacing, not by a fixed `1e-12`.
  Periodic diffusion therefore raises `ValueError` on very finely spaced
  non-uniform grids that it previously treated as uniform, and accepts uniform
  grids with large coordinate offsets that it previously rejected because of
  rounding.
- Add an opt-in native validity record for functional fixed explicit steps,
  including internal Runge--Kutta stage states/RHS and accepted endpoints.
  The existing step result and disabled-path arithmetic are unchanged (#349).
- Add opt-in strict RHS-component lower bounds at every evaluated fixed explicit
  stage. Report domain failures separately from nonfinite derivatives and retain
  numerical state/FSAL outputs. Code written against the earlier development
  form of `FixedStageDiagnostics` must forward its new trailing field (#353).
- Record rejected step attempts per output interval in live core adaptive
  schedules as the optional trailing `AdaptiveStepSchedule.rejected_attempts`
  field, with derived `attempted_steps`. Accepted steps, numerics and dtypes are
  unchanged; replay ignores the field, and schedule equality, hashing and the
  provider's prepared-execution cache key exclude it. Provider discovery that
  calls the core solver (for example NumPy `run_adaptive`) records the counts;
  only the provider's compiled JAX explicit adaptive discovery currently leaves
  them `None`, so availability depends on the backend. Manual and previously
  pickled schedules load with `None` (#356).
- Add opt-in, keyword-only scale-aware Newton convergence,
  `NewtonConfig(convergence="scaled")`, which accepts
  `rms(r_i / (atol + rtol * |x_i|)) <= 1`. It avoids reporting roundoff-limited
  stages of badly scaled states as nonconvergent. Add keyword-only
  `NewtonConfig(early_exit=True)`, which returns the first converged update; at
  least one update is always applied, and the dense solver rejects damping with
  it, so stiff SDIRK gradients stay implicit.
  Eager NumPy/Torch/CuPy stop and report the work actually performed; JAX and
  Torch with a registered compiled loop adapter keep the full trip and mask
  later updates with a finite identity solve. `NewtonKrylovSolver` inherits the
  scaled test. Diagnostics gain `scaled_residual_norm`, which the convergence
  error reports. Defaults, positional construction and SDIRK results are
  unchanged. SDIRK Newton provenance names only non-default controls, so
  default-configured schedules recorded earlier still replay. Qualification
  runs the new dense Newton tests on NumPy, JAX and CPU Torch (#357).
- Keep only requested output rows in `CoreSolver` JAX fixed-step scans.
  `LoopAdapter` gains an optional functional `update(buffer, index, value)`; with
  it the scan carries a save-grid buffer instead of stacking every internal step,
  so state-sized forward memory no longer grows with the step count. Values are
  bitwise unchanged and derivatives agree to floating-point roundoff. Adapters
  without `update`, including the Torch compiled adapter, keep the stacked path
  (#362).
- Correct type annotations for NumPy's current stubs without runtime changes (#350).

## [0.10.2] - 2026-12-12

This patch adds qualification and documentation without changing core/provider
runtime source or numerical defaults relative to 0.10.1.

- Complete the public core/provider API audit with checked owned methods,
  record-field contracts, optional dependency boundaries and actual-source guide
  execution. Reset independent stochastic examples explicitly and provide a
  complete ROS2 setup without changing numerical defaults or runtime kernels.

- Qualify existing per-individual time-table intervention windows against analytic
  and one-individual controls, including prepared JAX execution; document shared
  boundary-union costs without introducing a new forcing API.

- Clarify the agent/contact-network core scope and separately qualified
  provider-level interoperation, without advertising a network simulator API.

- Document every observation-record field in the generated reference, including
  native buffer ownership and absent error estimates; execute the guide with
  explicit metadata and measure records.

- Add a standalone heterogeneous CPU replay lifecycle benchmark and on-site
  worked vignette preserving own meshes, stage costs, original indices, raw
  adverse results and refresh controls; add a worked-vignette entry point.

- Refresh core/provider README status, badges and workflow links; organize user
  documentation around tasks and distinguish released from development source.

- Connect the equilibrium state/sensitivity counterexample to a reproducible
  five-case plot and clarify released versus historical qualification versions.

- Extend native compiled Diffrax CPU qualification to released system 0.12.0,
  adaptive forward derivatives and per-trajectory batch outcomes. Retain an
  equilibrium counterexample separating state and sensitivity accuracy, with a
  caller-augmented sensitivity control.

### Manufactured heterogeneous adaptive qualification

- Compare shared-clock, chunked and individual NumPy adaptive trajectories with
  analytic and independent-solver controls, complete group attempts, actual RHS
  work and separate setup/execution costs. Retain unresolved shared failures.

## [0.10.1] - 2026-12-09

- Expand the model-class matrix with explicit JIT/AD, adaptivity/replay,
  candidate inference-target categories, evidence links and deferred scope (#289).

### Added

- Qualify the published engine 0.10.0/system 0.11.0 pair with an isolated analytic
  transfer/inference control, independent SciPy reference, fixed-step and tolerance
  refinement, frozen-mesh first derivatives and incompatible-replay refusal.
- Document model-class execution/derivative boundaries and distinguish published
  provider dependencies from newer framework integration contracts.

### Fixed

- Restore provider trusted-publisher compatibility by selecting independent core
  or provider pipelines in `release.yaml`; provider releases skip core uploads
  and reject core documentation deployment.

## [0.10.0] - 2026-12-03

### Added

- Qualify a leading-replicate native fixed-step recipe with independent scalar
  and analytic references. Add a bounded fresh-worker NumPy/JAX/CPU Torch and
  optional CuPy wall-time baseline using the existing shared RK4/DOPRI5 methods,
  separating setup, compilation, execution, copying and observation reduction
  (#260, partial CPU recipe for #294). Include a separate CPU profile of the
  existing live adaptive host controller, retaining schedules, attempt/rejection
  counts and labelled overlapping Python residence times (#308).

- Qualify the hybrid tau-leaping partition's conservation invariant,
  random-stream reproducibility, and non-negativity policies for fractional
  source states. Explicit tests confirm that firings at their Poisson
  expectation reproduce the deterministic population bookkeeping, that the
  `fractional_clip` policy preserves the total population count, and that
  the strict default rejects fractional-source departures that exceed the
  available source population.

- Record accepted fixed and adaptive tau-leaping firings by selected channel
  and output interval, including critical and exact-fallback events, without
  counting rejected proposals or consuming random draws.

- Add an explicit fixed-tau `fractional_clip` compatibility policy for
  independent one-unit source channels, preserving strict rejection by default.
  Clipping fractional departures changes their distribution and requires
  application-specific qualification.

- Add native-array state maps at fixed times for eager explicit fixed/adaptive
  integration and frozen replay. Split at each event, reset cached stages,
  store post-map outputs, validate map results, and require semantic model
  identity for adaptive replay. Qualify NumPy/JAX/CPU Torch values and bounded
  static-mesh derivatives; reject unsupported solver/scan/sensitivity paths.
  This is a bounded explicit-method increment of #286.

## [0.9.1] - 2026-10-23

### Documentation

- Clarify that the `op_engine` core and `flepimop2-op_engine` provider are
  released independently, while each published provider release pins its
  exactly matching core version. Provider publication may therefore lag core
  publication. At core 0.9.1, both the published provider 0.8.0 and development
  provider 0.9.0.dev0 lag the core; the development provider still pins
  `op-engine==0.9.0`.

## [0.9.0] - 2026-10-23

### Added

- Add eager dense NumPy CPU local equilibrium diagnostics with explicit
  residual, boundary and spectral tolerances; analytic, compiler-symbolic or
  recorded central-difference Jacobians; fixed/invariant tangent reduction;
  full and reduced spectra; and separate failure, boundary, neutral,
  nonhyperbolic, growth and decay evidence. Preserve the existing native
  steady-state API and make no nonlinear, global, JIT or accelerator claim.

- Add an optional eager NumPy Newton–Krylov solver using full residual JVPs,
  checked GMRES inner solves and bounded Armijo backtracking. Bind inverse
  preparation to each current stage/linearization, preserve failed candidates
  as nonconvergence, and retain array-only per-stage inner-solve evidence through
  fixed/adaptive/replay integration. Preserve dense defaults and distinguish the
  eager solver from separately qualified native finite-iteration derivatives.
  Own retained residuals and GMRES work outputs so reused buffers, read-only
  views and identity actions cannot corrupt accepted states or Krylov bases.

- Accept full-state RHS JVPs through fixed, adaptive and replayed SDIRK stages,
  validating derivative directions/results without creating a dense identity
  on the JVP-only path. Preserve dense configuration and qualify scoped CPU
  values and finite-iteration derivatives with a custom test solver.
  Converged-root differentiation remains separate work.

- Add explicit eager NumPy banded direct and matrix-free SciPy GMRES adapters,
  with copied band storage, Euclidean transpose application, left inverse
  preconditioning and a per-column inner-iteration budget. Require original
  residual checks, qualify the oldest NumPy 2-compatible SciPy series, and retain
  independent accuracy/memory measurements including unsuccessful initial runs.

- Add checked native linear actions and explicit Euclidean transpose capability,
  plus an uncached eager solve callback in the existing sparse adapter registry.
  Verify original residuals per RHS column before implicit-stage adoption;
  expose inverse-preconditioner/context inputs and checked registration/removal.
  Preserve assembled solves; keep concrete banded/Krylov adapters and native
  implicit-solve differentiation as separate qualification work.

- Bind current compiler flat/PyTree RHS artifacts to optional native Diffrax
  terms with explicit named parameter, dtype and shape checks. Qualify current
  and minimum CPU dependencies, scoped derivatives and hierarchical consumers;
  reject unsupported operator/history/forcing contributions and retain caller
  control of numerical methods, output storage and failures.

- Apply single NumPy stochastic events through one selected batch cell in a
  fresh state copy, avoiding dense firing/delta temporaries. Retain portable
  namespace behavior and exact stochastic replay; record paired solver,
  allocation and optional native feasibility measurements separately.

- Add an explicitly registered, bounded CPU Torch fullgraph Inductor loop adapter
  for fixed explicit methods, optional Tensor/None carry and measured output
  trees. Qualify values/first gradients, input/output bounds and strict failure
  behavior separately from eager Torch and JAX scan. Skip empty bootstrap tails
  in fixed and replay consumers; keep eager defaults and unsupported checkpoint
  behavior.

- Integrate bounded smooth forward parameter sensitivities with existing fixed
  explicit kernels, required initial-state derivatives, ordered measurement
  derivatives and final-only output by default. Qualify native CPU transforms,
  independent analytic/refinement references and the optional compiler boundary.

### Changed

- Separate final, alpha, beta and release-candidate classification from the
  project's alpha maturity; publish mutable development docs only at `dev` and
  build immutable full-version release docs from the exact Git tag.

- Make the release workflow publish only the independently usable `op_engine`
  core. Reserve FlepiMoP2-provider publication for a separate future workflow
  coordinated with that project's maintainers.

### Fixed

- Preserve native state autograd graphs during adoption and dtype conversion,
  including Torch 2.6, and allocate stored history on the initial state's device.
  Require minimum-version Torch state/gradient checks in CI.

### Documentation

- Record cross-package execution/backend decisions, reconciled solver/acceleration
  scope and a representative baseline protocol reusing existing measurement harnesses.

- Replace issue and pull-request breadcrumbs in guides and API docstrings with
  current behavior, named interfaces and explicit limitations.

- Correct install commands to use the published distribution name, add the
  package root to the generated API reference, document the confidential
  security-reporting route, and align citation/archive guidance with the
  core-only release lifecycle and current archive-integration status.


## [0.8.0] - 2026-10-19

### Added

- Opt-in `RunConfig.state_checks`, `CoreSolver.last_state_diagnostics` and
  `diagnose_trajectory` record per-subgroup/field-cell minima, negative and
  nonfinite output counts, and optional cumulative-counter decrements.
  Preserve trajectories and existing solver return values, support discarded
  history and compiled output reductions, and label output-grid coverage
  separately from internal-step positivity (#248).

- Opt-in `RunConfig.fixed_loop` and `fixed_checkpoint` run a static explicit
  mesh through a namespace-native scan, including JAX JIT, gradients and vmap.
  Preserve fixed-method updates, maximum steps and declared forcing jumps;
  retain eager defaults and non-adapter `auto` fallback. Add a checked example,
  graph-size regression and optional fixed-solve compile/memory measurements
  to the existing replay benchmark (#247).

### Documentation

- Align package summaries with deterministic and stochastic model support, and
  state the alpha development stage separately from public release availability.

- Simplify introductions and method descriptions, removing promotional phrasing
  and replacing broad guarantees with specific interfaces and tested scope.

- Make PDE/structured-field, nonlocal/integral, deterministic and stochastic
  scope explicit in introductions, provider guidance and example selection.
  Replace narrow package/module descriptions and map model classes to methods
  and their discretization/qualification boundaries.

- Illustrate independent SSA observations, analytic transfer means and firing
  ledgers with a generated table and vector figure. Verify the source, full
  numerical inputs and exports in docs CI without a core plotting dependency.
- Audit current capabilities against public APIs; correct scope and limitations,
  add executable workflow examples and public API doctests, and document their
  CI and optional-dependency checks. No runtime API or dependency changes.


## [0.7.0] - 2026-10-19

### Added

- `BatchedDirectSSASolver` advances independent NumPy replicates with local
  clocks, local stoichiometry, indexed native random streams, shared/local
  forcing schedules, output-invariant pending events and optional accepted
  firing records. `from_compiled_replicates` consumes op_system 0.8.0's
  per-reaction independence/resolved-time contract, rejects uncovered/coupled or
  continuously varying dynamics, and resolves `previous` tables at each clock.
  The provider exposes `replicate-direct-ssa`/`replicate_axis` and count sidecars;
  the op-system integration extra now requires compiler/provider 0.8.0 (#241).

- `DirectSSASolver.run(recorder=FiringRecorder(...))` optionally records selected
  accepted reaction firings per output interval and cumulative counts. Host-side
  int64 records preserve channel/batch coordinates, forcing-boundary precedence,
  seeded trajectories, and the existing return/allocation behavior when disabled
  (#240).

### Fixed

- Calling a NumPy-prepared executor eagerly with JAX arrays still raises, but the
  error now states that JAX arrays are accepted only inside a JAX transformation
  and says to call inside `jax.jit` or prepare with JAX arrays; the rule is
  documented in the provider README and backend guide (#237).

- Prepared JAX solves no longer trace one slice per state cell when the initial
  state is read from shaped parameters. The traced program, and with it compile
  time, was proportional to the state size (a 51-location, 4,590-state system
  took about 8 s to compile, and `jax.vmap` over draws that vary the initial
  state took minutes to hours); consecutive cells now become one slice or
  gather, so the program is independent of the number of independent blocks.
  Results are bit-identical (#236).

- Flat prepared adaptive Euler/RK4 replay preserves discovery's accepted
  two-half-step state update and its parameter derivatives. Fixed prepared
  plans retain their full-step kernels (#233).

- Explicit deterministic runs split at declared forcing jumps and use native
  one-sided RHS times, restoring RK4/Dormand–Prince convergence for `previous`
  tables. First-stage reuse is disabled with declarations; frozen meshes check
  forcing provenance and reject crossing steps. The provider now consumes the
  producer/config union through ordinary, structured and prepared execution.
  Implicit/IMEX and hybrid declarations fail explicitly instead of being
  silently ignored in deterministic execution (#231).

### Added

- `reduce_observations` consumes native time/state samples once, retaining
  bounded-size initial/final values, endpoint counter changes and sampled
  trapezoid integrals. It preserves scientific metadata and native gradients,
  snapshots reused producer buffers and records the exact supplied window.
  Required CPU qualification covers NumPy storage/refinement and JAX/Torch AD;
  quadrature, reverse-mode memory and restart/checkpoint limits are explicit
  (#225, streaming increment).

- Native named observations at stored output times export separate scientific
  shapes, coordinates, units, applied measures and evaluation diagnostics.
  `observe_solution` accepts existing trajectories; `observe_model` requires
  completed stored history. The structural op_system adapter applies no extra
  weights and adds no compiler runtime dependency. Required CPU contracts check
  two-mesh physical totals/node samples and fixed-grid state/rate/gain derivatives.
  Method-specific dense output and off-grid sampling remain follow-up
  increments of #225.

- Stochastic `run` methods accept an explicit NumPy `Generator` or `SeedSequence`
  via `rng`, using call-local convenience samplers. Generators advance in place;
  seed sequences initialize fresh replayable runs. Existing explicit sampler
  injection and integer-seed constructors remain supported; conflicting sources
  and non-NumPy convenience states fail explicitly. Documentation covers indexed
  replicate/unit/stage streams, state reset and reproducibility boundaries (#220).

- Opt-in serial hierarchical measurements emit correctness-gated JSON with
  dimensions, accepted steps, cold tracing/compilation, warm execution, memory
  and provenance. Matched-mesh comparisons use public native/external loops
  and supported Diffrax AD; adaptive Tsit5/Kvaerno5 and concrete SciPy/NumPy
  references are identified separately. Tiny CI comparisons reject failures;
  timeout records remain censored without fabricated speedups (#204).

- Contributor and citation guidance documents clean core/provider setup, focused
  submissions, required CPU qualification and optional measurements/hardware,
  shared releases and support. CFF syntax and release attribution/version/grant
  alignment are validated locally, in CI and before releases (#207).

- Required NumPy/JAX/CPU Torch solver jobs reject missing or skipped selected
  qualification. A structured trait-coupled model verifies every deterministic
  fixed method against independent matrix-exponential solutions in both
  precisions, with representative adaptive/replay and native AD contracts.
  The capability matrix separates method, loop, sparse, and hardware evidence
  and documents matching `just qualify` commands (#206).

- Live adaptive schedules carry lightweight method/layout/kernel provenance and
  descriptive discovery controls, namespace, precision and caller regime labels.
  Replay rejects known structural mismatches while retaining portable dynamic
  parameter/state reuse and compatible manual meshes. A structured analytic
  example demonstrates accuracy-driven refresh outside differentiation (#205).

- A public synthetic hierarchical nonlinear ODE fixture defines shared/local
  rates and local initial conditions, independent/coupled and nonstiff/stiff
  regimes, deterministic observations and a hierarchical objective. Independent
  cell equations and SciPy trajectories qualify NumPy/JAX frozen replay, external
  public-step scans, forward/reverse gradients, Hessians and a regularized
  Hessian log-determinant gradient. Small correctness evidence is mandatory;
  larger comparison measurements remain a separate follow-up (#204).

### Fixed

- Adaptive `imex-heun-tr` uses complete split-step doubling to estimate explicit
  and implicit local error, including pure implicit decay. It retains the
  accepted full step, scales its cubic estimate by `4/3`, and records estimator
  coverage in discovery provenance. Adaptive trajectories can change and pay
  for six stage solves per attempt; fixed stepping and replay keep their
  original two-stage formula and cost. Legacy meshes remain replayable but need
  independent accuracy validation or rediscovery (#227).

- Namespace-aware advection and diffusion builders honor a floating reference
  dtype, avoiding float32 promotion on NumPy and JAX with x64 enabled. Integer
  references retain floating coefficient construction; stencil and native
  coefficient derivatives are checked across CPU namespaces (#212).

- `ModelCore.set_initial_state` resolves its configured NumPy-compatible dtype
  in the initial state's array namespace, so native PyTorch tensors work with
  `CoreSolver.run`. CPU Torch CI covers fixed and adaptive explicit runs,
  float32/float64, and optional history (#208).
- `steady_state` rejects non-finite steps and excessive residual growth,
  retaining the previous state and halving the pseudo-time step. Accepted
  transient growth holds the step instead of repeatedly shrinking it.
  Optional `nonnegative=True` or a boolean mask rejects negative candidates,
  including the final Newton correction, without clipping conserved totals.
  Seeded fast take-off is covered in eager and JAX jit/vmap solves (#209).

## [0.6.0] - 2026-10-09

### Added

- Frozen adaptive replay accepts `RunConfig(replay_loop="auto",
  replay_checkpoint=True)` for namespace-dispatched iteration; use
  `replay_loop="scan"` to require an adapter. The lazy JAX
  loop adapter uses one `lax.scan` with optional rematerialization, including
  dense implicit/IMEX methods and ROS2. The default remains `"unroll"`, and
  other packaged backends retain their eager paths under `"auto"`. Tests
  qualify higher-order AD on long accepted meshes and pin graph size across
  step counts (#198; completes #200).
- Documented the existing public `CoreSolver.fixed_explicit_step` boundary
  for external JAX loops, including FSAL reuse and frozen adaptive meshes.
  Qualification tests cover Hessians for all four explicit methods,
  checkpointed reverse-over-reverse at 160 steps, and a gradient of a
  Hessian log-determinant (#199).

## [0.5.0] - 2026-10-06

### Added

- `op_engine.from_compiled_rhs(compiled, params)` and
  `op_engine.compile_reaction_network(reactions, template_shapes=...,
  axis_sizes=..., params=...)` build the flat stochastic reaction network from
  op_system reaction artifacts in the core package, with no flepimop2
  dependency. `from_compiled_rhs` refuses a RHS with reaction gaps unless
  `allow_gaps=True` or a `reaction_names` partition is given. The new guide
  covers the `mean_drift` consistency check against the deterministic RHS
  (#191).
- `op_engine.steady_state(rhs, y0, ...)` finds equilibria by pseudo-transient
  continuation, without a long burn-in. `fixed` holds absorbing states
  (cumulative counters) at their starting values; `invariants` enforces
  conserved totals exactly through a bordered step, so `dt` can grow without
  the total drifting; and convergence requires a small Newton correction as
  well as a small residual, which catches slowly decaying modes.
  `conserved_quantities`, `linear_invariants` (including rate-balanced totals
  such as births `mu * N`), and `sink_states` find what to pass.
  Diagnostics stay arrays, and `loop=jax.lax.fori_loop` runs the solve under
  `jax.jit` and `jax.vmap`. See the new steady-states guide (#192).
- `AdaptiveTauLeapingSolver` accepts `dependency_incidence` and
  `propensity_orders` for reactions that are not mass action, such as
  frequency-dependent infection. Each species a reaction reads gets a
  Cao-Gillespie-Petzold scaling of at least the reaction's elasticity order,
  so its propensity's relative change stays within the leap tolerance; orders
  above three are allowed. `CompiledReactionNetwork` builds both arrays from
  the `dependencies`, `propensity_order`, and `dependencies_complete` fields
  op_system 0.7.0 publishes for `reactants: auto`, counts such reactions as
  complete, and the provider passes them to the solver, so adaptive
  tau-leaping runs frequency-dependent op_system models (#193).

### Changed

- The flepimop2 provider's `compile_reaction_network(system, params, ...)` is
  now a thin adapter over the core function, with unchanged behavior and
  error messages. `CompiledReactionNetwork` moved to `op_engine.reactions`
  (still re-exported by the provider) (#191).
- The provider requires op_system 0.7.0. With it, a reaction whose rate reads
  no state is complete without declarations, so constant-rate flows no longer
  block adaptive tau-leaping, and the incomplete-reactants message suggests
  `reactants: auto` / `catalysts: auto` (#191).

## [0.4.0] - 2026-10-02

### Added

- Prepared Flepimop2 execution plans now support explicit PyTree and JAX block
  layouts for fixed steps and frozen adaptive replay, including structured typed
  operators, while preserving dynamic-value cache contracts (#168).
- Direct SSA accepts explicit forcing breakpoints for exact piecewise-constant
  rates, including dormant zero-rate intervals, while retaining pending events
  across observation times. The provider exposes this for pure direct SSA (#171).
- Fixed and adaptive tau-leaping stop at declared forcing changes, so each
  leap segment uses its own starting rate; forcing boundaries take precedence
  over tied critical or exact-fallback events (#174).
- Pure stochastic runs consume the producer's declared `forcing_breakpoints`
  (op_system `time_interpolation: previous`), combined with explicit engine
  boundaries. Hybrid mode reports producer forcing as unsupported (#175).
- `stochastic_method: thinning-ssa` gives exact bounded thinning for smoothly
  time-varying rates. Supply a total-rate bound as `thinning_rate_bound` or a
  `RateBoundFunction` through `run(..., rate_bound=...)`; `ThinningSSASolver`
  is available in the core package (#173, #176, #177).
- Stochastic execution consumes axis-wide `coord_shift` reactions from
  op_system: each source bin of an `offsets` axis becomes a channel that moves
  one unit by the published step, and off-axis destinations only deplete the
  donor. Direct SSA reproduces Poisson bin occupancy and Erlang exit times for
  pure aging chains (#180).
- Pure stochastic validation and execution reject models with dynamics that
  have no reaction artifact: transitions listed in the producer's
  `reaction_gaps` coverage records, and typed operators. Each uncovered
  transition is named by origin, selectors, and reason. Hybrid mode and
  producers without coverage records are unchanged (#182).
- Stochastic execution supports reactions between templates with different
  axes, including axis-less states: scalar S→I→R models, axis-less donors
  depositing into a pinned cell, and templated sources collapsing into an
  axis-less state. Targets are indexed with op_system's `to_full_axes`,
  falling back to `full_axes` for older producers (#184).
- Stochastic execution runs routing and target-only fan-out reactions: each
  source cell and routed target coordinate (op_system's `routed_axes`) is one
  channel, so routing generators move discrete units between bins (#186).
- Adaptive tau-leaping validation reports incomplete reactant metadata before
  running, and both validation and run name each incomplete reaction and the
  remedy: `reactants` on ordinary op_system transitions, or `catalysts` on
  `chain:` and `coord_shift` entries (#188).

### Changed

- The provider's optional `op_system` integration requires
  `flepimop2-op-system>=0.6.0` and `op-system>=0.6.0`.
- Pure stochastic runs that previously dropped uncovered transitions or typed
  operators silently now fail validation; use `mode: hybrid` or give each
  transition a reaction artifact (#182).

### Fixed

- `PreparedExecution` can be passed directly to JAX transformations, including
  mixed NumPy/JAX samples whose effective namespaces and dtypes are canonicalized
  by JAX during tracing (#168).
- Pinned source-only renewal births are accepted: donor-axis coverage is
  validated only for reactions with a donor (#178, #179).

## [0.3.0] - 2026-09-27

### Added

- A trait-structured chemostat PDE example combines a curvature-adapted
  non-uniform finite-volume grid, no-flux implicit diffusion, nonlinear
  resource coupling, structured trait moments, an RK45 reference, and a
  documented three-panel diagnostic (#47).
- The Flepimop provider compiles typed `jump_integral` descriptors into
  conservative Array-API operators for implicit/IMEX and structured explicit
  execution. It preserves dynamic rates and kernel matrices under JAX,
  applies declared direction and continuous target quadrature, and reuses
  selector/multi-axis lifting with real op_system integration coverage (#94).
- A finite-element boundary design note and tested 1D P1 diffusion proof of
  concept show how externally assembled mass/stiffness systems use the existing
  stage-operator contract, without adding mesh or element abstractions to core
  (#107).
- Curvature-weighted 1D spatial-grid generators accept vectorized profile
  callables or sampled data, with optional curvature smoothing and a feasible
  minimum-spacing constraint. They return explicit NumPy geometry for use by
  any runtime array backend (#46).
- Dense Array-API and sparse SciPy diffusion builders now accept monotone
  non-uniform cell-center grids with conservative no-flux boundaries. The
  flepimop2 provider uses the same geometry for flat, PyTree, and block
  explicit or IMEX execution while retaining JAX differentiation (#45).
- Explicit adaptive JAX discovery now keeps attempted-step acceptance and
  controller state in a bounded device loop, including conservative shared-mesh
  discovery for block layouts. Compact frozen-mesh replay reports array-valued
  local-error freshness diagnostics and can reject materially stale schedules
  at an outer orchestration boundary without compromising JIT or gradients;
  the solver matrix now benchmarks discovery in each row's actual backend
  (#148).
- Fixed flat-state JAX DOPRI5 now computes only its high-order solution, keeps
  FSAL reuse, and carries a requested-output buffer instead of materializing
  every hidden internal state. Optional `fixed_checkpoint: step` and `chunk`
  policies control reverse-mode rematerialization; RK4 retains its smaller
  compile-sensitive scan. The solver matrix records the resulting forward and
  gradient IR, compile, memory, runtime, and accuracy changes (#147).
- The flepimop2 provider can prepare and cache stable flat explicit execution
  plans for fixed stepping and frozen adaptive replay. Prepared callables keep
  array values dynamic for NumPy or caller-owned JAX transforms while reusing
  system binding, packing contracts, step grids, and execution structure;
  explicit cache invalidation and matched staging benchmarks are included (#146).
- A machine-readable solver benchmark now separates provider construction,
  adaptive discovery, JAX trace/lower/compile, first and warm execution, and
  value-and-gradient phases while reporting analytic accuracy, work counts,
  memory, revision, and environment metadata. SciPy and optional Diffrax
  references use explicit solver, controller, and adjoint settings (#145).
- Numerical namespace discovery now uses `array-api-compat`, including native
  PyTorch tensors that do not implement `__array_namespace__`. A public
  `array_namespace` helper and optional Torch contract test preserve JAX
  JIT/grad behavior while extending eager fixed-step autograd support (#144).
- Explicit fixed-step runs can bound their internal integration step with
  `fixed_max_step` independently of requested output times, including compact
  differentiable JAX provider trajectories (#130).
- The flepimop2 provider exposes SDIRK2 with explicit full-RHS Jacobian and
  nonlinear-solver options, plus adaptive initial-step and safety limits. A
  method-surface parity test now requires explicit provider decisions for new
  core methods, and frozen schedules tolerate representational rounding when
  replayed on a lower-precision backend (#131).
- Compact JAX fixed-step provider trajectories use a single `jax.lax.scan`
  while the core retains backend-neutral functional step kernels (#123).
- The flepimop2 provider exposes eager adaptive-schedule discovery and
  validated frozen-mesh replay for conditional JAX JIT and differentiation
  workflows (#127).

### Fixed

- Sparse implicit-solver cache entries retain and verify their exact operator
  objects, preventing stale factorizations when Python recycles an object ID
  for a different same-shape matrix (#164).
- IMEX Heun--trapezoidal now assembles its endpoint predictor and corrector as
  additive solves, so nonlinear and non-commuting explicit/implicit splits
  retain second-order convergence across NumPy and Array-API execution (#162).
- The public `Array` protocol now matches `array-api-compat` namespace
  discovery and accepts native tensors such as `torch.Tensor` without requiring
  a direct `__array_namespace__` method (#155).
- `flepimop2-op-engine` now types public trajectories with Flepimop2's
  backend-neutral `Array` protocol and returns the native NumPy or JAX result
  without a NumPy-only cast (#154).
- Explicit flepimop2 provider methods now add typed op_system axis-kernel,
  advection, and diffusion drift at every Runge--Kutta stage. Flat, PyTree,
  and block layouts share the same namespace-preserving operator path instead
  of silently omitting operators outside IMEX execution (#140).
- Typed advection and transport descriptors now honor op_system's explicit
  `increasing`/`decreasing` direction contract in both IMEX and explicit
  provider paths while preserving JAX differentiation through dynamic
  coefficients (#142).

## [0.2.0] - 2026-09-26

### Added

- Array-API-native state, explicit Runge--Kutta, dense implicit, and IMEX
  paths preserve the namespace selected by the initial state. Portable
  fixed-step methods support JAX tracing and differentiation without adding a
  backend-specific solver to the core method surface (#75, #76, #85, #87,
  #89, #90).
- Reusable explicit Runge--Kutta tableaus through Dormand--Prince 5(4),
  adaptive step control with differentiable accepted-schedule replay, and
  validated public run configuration (#95, #100, #108).
- A portable nonlinear-solver contract plus corrected ROS2, reusable
  multistep BDF2, SDIRK2 diagnostics, and higher-order paired IMEX
  Runge--Kutta integration (#113, #114, #115, #117, #118, #119).
- Backend-neutral fixed tau-leaping, exact direct SSA, and bounded adaptive
  tau-leaping with injected random samplers (#102, #120, #121).
- Portable advection and typed diffusion/advection operator compilation for
  flepimop2, including dynamic Array-API parameters (#81, #91, #92, #93).
- The flepimop2 provider consumes typed op_system reaction artifacts and can
  execute deterministic, stochastic, or hybrid reaction networks without
  parsing raw model configuration (#122).

### Changed

- Provider development and integration coverage now targets the op_system
  0.4 typed operator/reaction contract.
- `flepimop2-op-engine` declares its actual `flepimop2>=0.3.0` compatibility
  floor. Clean-wheel release validation installs the lowest published direct
  dependencies instead of installing flepimop2 from its development branch.
- The documented flepimop2 installation uses the separately distributed
  `flepimop2-op-engine` package. Its `op-system` extra installs the matching
  system provider integration.

### Fixed

- Explicit Euler once again performs one Euler update per requested output
  interval (#79).
- Solver-method documentation now matches the implemented biogeochemical
  splitting order and backend boundaries (#98).

## [0.1.1] - 2026-04-27

- Initial PyPI release of `op-engine` and `flepimop2-op-engine`.
