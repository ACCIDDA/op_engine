## Version and annotation contracts

`op_engine.__version__` is the installed core distribution version, not a claim
that this development tree has been published. Provider versions and exact core
pins belong to the separately released distribution.

Shared aliases describe arguments and return layouts; they are not constructors
or additional numerical algorithms. The generated module references show their
actual declared annotations. The concrete workflows use them as follows:

| Annotation family | Concrete interpretation and executed consumer |
| --- | --- |
| RHSFunction, JacobianFunction, FullRhsJacobianFunction, FullRhsJvpFunction | Deterministic RHS and derivative callbacks; solver-method and nonlinear examples, plus native qualification, supply the actual state/time layout. |
| CoreOperators2/CoreOperators3/CoreOperators, StageOperatorFactory | Implicit/IMEX operator tuples and stage factories; their predictor and operator order follows the core solver contract. The solver-method diffusion example executes a real factory. |
| DenseOperator/SparseOperator/Operator, ScipyOperator | NumPy/SciPy operator annotations; portable ActionOperator application and eager checked linear solves retain separate scopes. |
| LinearSolver, NonlinearResidual/NonlinearJacobian/JacobianVectorProduct, InversePreconditionerFactory | Concrete checked linear and nonlinear callback boundaries, shown in linear/SciPy/nonlinear workflows. An annotation does not certify a callback's linearity or derivative correctness. |
| PropensityFunction | Native single-path stochastic rate callback; direct SSA and tau examples supply nonnegative channel rates in the declared count-state layout. |
| FloatBank, BatchPropensity, BankStreams | NumPy independent-bank arrays, native bank propensity callbacks, and addressed random-stream declarations. The replicate SSA example exercises these contracts. |
| BaseOperatorBuilder, matrix_ops.StageOperatorFactory, StageName | Time/state/stage-dependent operator assembly; distinguish this factory annotation from core_solver.StageOperatorFactory by its fully qualified module path. |
| SteadyStateRhs/SteadyStateJacobian/SteadyStateLoop | Equilibrium callback and loop annotations; the actual affine, SIRS and JAX examples supply their concrete implementations. |

The complete reference snippet inspects existing annotations without assigning
to their attributes or changing shared typing objects:

```python
from collections.abc import Callable
from typing import get_origin
from op_engine import __version__, LinearSolver
from op_engine.batched_ssa import FloatBank, BankStreams

assert isinstance(__version__, str) and __version__
assert get_origin(LinearSolver) is Callable
assert isinstance(FloatBank, str)  # deferred NumPy bank annotation
assert get_origin(BankStreams) is not None
```
