# Model-class qualification and released-stack adoption

Use this matrix with the detailed [backend qualification](backend-qualification.md)
and [capability guide](capabilities.md). A namespace-preserving callback alone does
not qualify every solver, transformation or model class. The target descriptions
below describe numerical outputs, not likelihoods or statistical guarantees.

| Class | Available execution | Native arrays and transformations | Numerical target and remaining limits |
| --- | --- | --- | --- |
| Smooth ODE | Explicit, IMEX, linearly implicit, SDIRK and multistep families | NumPy/JAX/CPU Torch qualification is method-specific; selected explicit fixed/frozen paths support compiled loops and AD | Discretized deterministic trajectory. A live adaptive controller and a differentiated frozen mesh have different contracts. |
| Spatial/operator models | Structured states, operator actions and splitting | Operator/backend-specific qualification; see the PDE examples | Spatial discretization, boundaries and time error remain separate. No generic adaptive mesh claim. |
| Nonlocal/integral structure | Kernel and quadrature operators; compiler reductions | Preserve declared axes, weights and namespace | A finite quadrature approximation. Compiler history expressions do not establish a native delay driver. |
| Known-time impulses | Explicit eager fixed/adaptive and frozen replay | NumPy/JAX/CPU Torch values; bounded JAX/Torch derivatives for static times | Post-map stored outputs; cached stages reset. Scan/sensitivity and unsupported method paths reject. No derivatives of event times. |
| CTMC and approximate leaps | Direct/thinning SSA, independent-clock banks, fixed/adaptive tau | Native support is sampler-specific; independent banks are eager NumPy | Random paths with method-specific exactness or approximation assumptions. Replay is not pathwise parameter differentiability. |
| Hybrid deterministic/CTMC | Provider partition and scheduling contract | See provider tests and hybrid guide | Explicit splitting/scheduling approximation; not a general PDMP reset-map solver. |
| Constant-lag delay | Planned: engine #284, system #183/#351 | No qualified native delay integration/JIT/AD path | Existing compiler convolution/history metadata is insufficient to claim execution. |
| Discrete maps/chain-binomial | Planned: engine #285, system #352 | Not a declared core model-class contract | Do not silently interpret flow equations as maps or hazards as probabilities. |
| Diffusion noise/SDE | Planned: engine #288, system #354 | No general Brownian-path execution/gradient contract | Separate from PDE diffusion operators. |
| Algebraic constraints, state-triggered resets | Deferred: #290/#291 | No general DAE or root-found event contract | Constraints metadata does not make a solver constraint-aware. |

The [roadmap](https://github.com/ACCIDDA/op_engine/issues/283) tracks the remaining
classes. For inference, record the selected numerical target, approximation and
derivative scope explicitly; the table does not substitute for the consuming
inference package's numerical-contract validation.

## Published package combinations

| Distribution | Published version | Dependency boundary |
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
```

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
