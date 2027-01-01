# Threshold-crossing times

Use `first_crossing` for questions such as "when does prevalence first exceed 5%?" or
"when does the viral load fall below the detection limit?". It works on the stored output
of any solver and returns the time with its derivatives. It does not change the solution:
resetting the state or switching the equations at a crossing is not supported.

Give the time derivatives of the series as `slopes`. They are the right-hand side at the
stored states, or the chain rule for a function of the state.

```python
import jax
import jax.numpy as jnp
import numpy as np

from op_engine import CoreSolver, ModelCore, first_crossing
from op_engine.core_solver import RunConfig

jax.config.update("jax_enable_x64", True)

times = np.linspace(0.0, 120.0, 121)  # days
config = RunConfig(method="rk4", fixed_loop="scan")


def epidemic(parameters):
    """Solve an SIR model and give the infected share with its slope."""
    transmission, recovery, seed = parameters

    def rhs(_time, state):
        infection = transmission * state[0] * state[1]
        return jnp.stack([-infection, infection - recovery * state[1]])

    core = ModelCore(n_states=2, n_subgroups=1, time_grid=times)
    core.set_initial_state(jnp.stack([1.0 - seed, seed])[:, None])
    CoreSolver(core).run(rhs, config=config)
    states = core.state_array
    slopes = jax.vmap(rhs)(times, states)
    return states[:, 1, 0], slopes[:, 1, 0]


def exceeds(parameters):
    infected, slopes = epidemic(parameters)
    return first_crossing(times, infected, 0.05, slopes=slopes)


def falls_below(parameters):
    infected, slopes = epidemic(parameters)
    return first_crossing(times, infected, 0.05, slopes=slopes, direction="down")


parameters = jnp.array([0.3, 0.1, 1e-3])
start, end = exceeds(parameters), falls_below(parameters)
sensitivity = jax.grad(lambda p: falls_below(p).time - exceeds(p).time)(parameters)
```

Infected people exceed 5% from day 20.1 to day 69.0. `sensitivity` is the derivative of
this duration with respect to each parameter.

## Accuracy

Between two stored times, the series is replaced by a cubic polynomial through the stored
values and slopes. The table gives the order of the error in the output interval. The
error of the solver adds to it.

| | Time | First derivatives | Second derivatives |
| --- | --- | --- | --- |
| With `slopes` | 4 | 3 | 2 |
| Without (straight lines) | 2 | 1 | Wrong |

Halve the output interval to check the result. This also shows crossings that are missed
because the series crosses twice between neighboring times.

## Series without a crossing

`crossed` is false and `time` is NaN when the level is not crossed within the stored
times. A likelihood can then use the last stored time as a bound:

```python
bounded = jnp.where(start.crossed, start.time, times[-1])
```

The search ends at the first value or slope that is not finite, and a later crossing is
not found. Check the status of the solver first, so that a failed solve is not taken for
a series that stays on one side.

## Derivatives

The derivative of a crossing time is the derivative of the series divided by its slope,
with a minus sign. It is therefore large where the series crosses slowly, and it does not
exist where the level is only touched. `slope` in the result shows this.

The crossing time jumps when a parameter change makes an earlier crossing appear or this
one disappear, for example when the peak falls below the level. The derivative does not
show the jump, so a gradient-based fit can fail there.

Solvers that stop at a crossing or reset the state are outside this function. For known
times, use [`StateImpulse`](cohort-interventions.md).
