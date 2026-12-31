# Model-class qualification and released-stack adoption

Use this matrix with the detailed [backend qualification](backend-qualification.md)
and [capability guide](capabilities.md). A namespace-preserving callback alone does
not qualify every solver, transformation or model class. The target descriptions
below describe numerical outputs, not likelihoods or statistical guarantees.

The matrix records qualified boundaries, rather than treating an array namespace
as blanket support. **Selected** means only the methods, dtypes and transforms
in the linked evidence. Required hardware evidence is CPU; no row qualifies GPU
execution. A live adaptive discovery path and differentiation of a frozen mesh
are separate operations.

| Model class | Methods / namespace boundary | JIT / differentiation | Adaptivity / replay | Candidate inference target / evidence |
| --- | --- | --- | --- | --- |
| Smooth ODE | Explicit, IMEX, linearly implicit, SDIRK and multistep families; selected NumPy/JAX/CPU Torch contracts | Selected JAX fixed/frozen compiled loops and discrete AD; selected eager Torch AD; live Python controller is not JIT | Live discovery and frozen replay method-specific; BDF2 fixed uniform grid only | `deterministic_approximation`; [method/dtype/transform matrix](backend-qualification.md#method-and-execution-matrix), [solver constraints](solver-methods.md) |
| Spatial/operator-split | Structured states, native dense operators and splitting; SciPy sparse acceleration is a separate NumPy contract | Selected JAX/Torch state/coefficient derivatives; static geometry and method choices; host factories need not accept traced step sizes | Selected adaptive/frozen structured fixtures; no generic adaptive spatial mesh | `deterministic_approximation` with space, boundary and time controls; [structured matrix-exponential reference](https://github.com/ACCIDDA/op_engine/blob/758c294bde2081f89f47212b062719144376ab4a/tests/op_engine/test_backend_qualification.py), [operator boundaries](backend-qualification.md#ad-loops-sparse-acceleration-and-hardware) |
| Nonlocal/integral | Finite kernel/quadrature operators and compiler reductions; preserve declared axes/weights | Callback/operator-specific, no class-wide JIT or derivative claim | Time integration follows the chosen deterministic method; no delay driver inferred | `deterministic_approximation` with quadrature controls; [model/solver guide](solver-methods.md), [backend/operator limits](backend-qualification.md) |
| Known-time impulses | All four explicit methods; NumPy/JAX/CPU Torch values in both precisions | Selected static unrolled JAX JIT/AD and eager Torch AD; no moving-time derivatives or scan claim | Eager fixed/live adaptive/frozen replay; post-map stored outputs and stage reset | `deterministic_approximation` with static event policy; [state-map scope](solver-methods.md#state-maps-at-known-times), [independent tests](https://github.com/ACCIDDA/op_engine/blob/758c294bde2081f89f47212b062719144376ab4a/tests/op_engine/test_impulses.py) |
| Jump-process stochastic | Direct/thinning SSA, fixed/adaptive tau; sampler-specific native support, independent-clock banks eager NumPy | No class-wide JIT or pathwise derivative qualification; replaying draws is not a derivative | SSA event simulation or approximate adaptive leaps; stream replay needs method/config/draw-address identity | No likelihood supplied; a qualified frozen-bank calculation may support `frozen_random_approximation`; [sampler/method semantics](solver-methods.md), [stream contracts](random-streams.md) |
| Hybrid deterministic/CTMC | Provider partition/schedule; ordinary hybrid methods retain documented jump/residual choices; forcing support specifically fixed-tau plus fixed explicit residual | No class-wide JIT/AD claim | Explicit splitting/scheduling approximation; forcing support limited to the documented path | No likelihood supplied; deterministic and stochastic approximation identities both needed; [provider scope](https://github.com/ACCIDDA/op_engine/blob/758c294bde2081f89f47212b062719144376ab4a/flepimop2-op_engine/README.md) |
| Constant-lag delay | Planned [engine #284](https://github.com/ACCIDDA/op_engine/issues/284), [system #183](https://github.com/ACCIDDA/op_system/issues/183)/[#351](https://github.com/ACCIDDA/op_system/issues/351) | No qualified delay JIT/AD | No qualified native delay integration/replay contract | None established; compiler history metadata is insufficient |
| Discrete maps / chain-binomial | Planned [engine #285](https://github.com/ACCIDDA/op_engine/issues/285), [system #352](https://github.com/ACCIDDA/op_system/issues/352) | Not qualified as a core model class | No declared core map execution/replay contract | None established; flow hazards are not map probabilities |
| Diffusion noise / SDE | Planned [engine #288](https://github.com/ACCIDDA/op_engine/issues/288), [system #354](https://github.com/ACCIDDA/op_system/issues/354) | No qualified Brownian-path or gradient contract | No general SDE adaptivity/path replay contract | None established; distinct from deterministic PDE diffusion |
| Algebraic constraints / state-triggered resets | Deferred [#290](https://github.com/ACCIDDA/op_engine/issues/290)/[#291](https://github.com/ACCIDDA/op_engine/issues/291) | No general DAE/root-found event transformation contract | No qualified constraint-aware or root-triggered execution/replay | None established; constraints metadata is not a solver |

The target names follow op_infer's
[likelihood target record](https://github.com/ACCIDDA/op_infer/blob/b1dedb5edd1a2d8fe193fcb333f25a8a8d6d9a2e/src/op_infer/posterior.py).
They are **candidate categories for a separately qualified observation/likelihood
wrapper**, not engine return types or exactness certificates. A deterministic
numerical trajectory is not automatically an analytic likelihood. An exact SSA
path is not an evaluated marginal likelihood. Frozen streams alone do not
construct an unbiased likelihood estimator or a qualified transition preserving
the augmented target and its auxiliary state for `augmented_pseudo_marginal`.
Qualified correlated auxiliary proposals are possible; rejected proposals must
retain the current auxiliary state and likelihood estimate. No matrix row establishes
that target. Parameter-dependent approximations and derivative targets must be
recorded and qualified by the consumer.

The [model-class roadmap](https://github.com/ACCIDDA/op_engine/issues/283) and
[adaptive discovery work](https://github.com/ACCIDDA/op_engine/issues/308) retain
separate acceptance criteria. The bounded CPU profiles do not establish the
reported daily-forced GPU workload, a compiled controller, or production
calibration performance. This documentation increment changes no solver,
default, runtime dependency, supported model class or qualification result.

## Published package combinations

The current isolated core qualifier selects engine 0.11.0 and system 0.13.0.
Matching providers pin their respective cores exactly, but framework broker
compatibility remains a separate qualification. The table below intentionally
retains the earlier historical fixture and framework floor. Its receipts keep
their original versions. New features on `main` are development source until
included in a later release.

### Historical fixture and framework floor

| Distribution | Historical fixture version | Dependency boundary |
| --- | --- | --- |
| `op-engine` | 0.10.0 | Independent numerical core; no simulator required |
| `op-system` | 0.11.0 | Independent compiler; no simulator required |
| `flepimop2-op-engine` | 0.10.0 | Exact `op-engine==0.10.0` |
| `flepimop2-op-system` | 0.11.0 | Exact `op-system==0.11.0` |
| `flepimop2` | 0.3.0 published floor | Older supported baseline; does not establish newer array-broker or native Torch parameter contracts |

The providers are optional adapters. Install the cores directly when no simulator
configuration or registration is needed. Matching source versions do not establish
published integration compatibility. See the [provider README](https://github.com/ACCIDDA/op_engine/blob/main/flepimop2-op_engine/README.md)
for the newer pinned framework revision and native-array restrictions. In
particular, the published framework floor's `ParameterValue` limitation remains
until a compatible framework version is published and qualified. NumPy baseline
success cannot establish Torch compatibility.

## Isolated numerical acceptance fixture

Run from the source checkout with uv:

```shell
uv run --script scripts/qualify_released_stack.py > released-stack.json
uv run --script scripts/qualify_current_released_stack.py > current-released-stack.json
```

The first recipe retains engine 0.10.0/system 0.11.0. The second uses the same
independent controls with engine 0.11.0/system 0.13.0. The earlier
engine 0.10.1/system 0.12.0 receipts retain their original source/version scope. Provider/framework
qualification is separate.

The PEP 723 dependencies install the exact published core versions into a separate
script environment. The checkout is not installed as the runtime engine or
compiler. CI runs the same command independently of source/provider tests and
retains its JSON receipt. The initial environment is Python 3.12, CPU, float64;
other Python/backend/version combinations need separate evidence.

The synthetic model transfers mass from `a` to `b` at rate `k*a`. Its independent
solution is `a(t)=exp(-k*t)`, `b(t)=1-exp(-k*t)`. The fixture checks three rates,
RK4 step refinement, adaptive tolerance refinement, a tight SciPy DOP853 reference,
named converted/total observations, frozen-schedule replay and a nonzero-residual
quadratic observation objective. Its first derivative has an independent analytic
reference. Incompatible model identity must reject replay before advancing state.

The derivative is of a discrete solve on a frozen schedule. It does not
differentiate adaptive discovery, establish Hessians, posterior calibration,
scientific application validity or arbitrary parameter-regime coverage. Tighter
tolerances may accept the same steps; refinement therefore permits equal errors
at an already adequate schedule. Application adoption still requires its own
reference solutions, gradients, observables, failure regimes and cost evidence.

## Existing observations and balance artifacts

Stored-grid named observations and sampled-window `reduce_observations` already
exist; they do not provide method-specific dense output or arbitrary off-grid
boundaries. Use independent observation/quadrature refinement before requesting a
new interpolation family. General streaming reverse-mode constant-memory behavior
is not established. See [observations](observations.md).

System's `reaction_balances` already derives bounded scalar unit-transfer laws,
including source terms and explicit coverage gaps. It does not establish weighted
spatial balances, operator fluxes or conservation after external resets. See the
[compiler balance guide](https://accidda.github.io/op_system/latest/guides/reaction-balances/).
Extend these contracts only for a concrete unsupported consumer, rather than
reimplementing their existing functionality.

## Agent-based and contact-network scope

The standalone core advances array-valued states through declared numerical
operators, RHS callbacks and reaction channels. It does not provide individual
agent identities, contact-network updates, event queues for agent interactions,
or a general agent-based simulation driver. Vectorized individual/cohort axes
and independent reaction replicates remain array-model interfaces; they do not
establish those agent/network capabilities.

A framework may coordinate a separate agent/network simulator at the provider
boundary, with an explicitly qualified coupling, state exchange and time policy.
That is a consumer-owned integration, not a supported core network API. Revisit
this boundary only for a demonstrated shared consumer requirement that cannot
be met by provider-level interoperation. See the [model-class roadmap #283](https://github.com/ACCIDDA/op_engine/issues/283).
