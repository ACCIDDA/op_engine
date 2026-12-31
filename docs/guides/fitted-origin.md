# Fitting an unknown start time

Use this recipe when observations have calendar times but the model starts at an
unknown time, such as an infection time. It gives values and gradients with
respect to that start time, the *origin*, on the JAX paths.

## Convention

Let the initial state apply at the origin `tau`. An output requested at time `t`
is computed after the elapsed time `s = max(t - tau, 0)`.

| Output time | Returned state | `after_origin` | Derivative with respect to `tau` |
| --- | --- | --- | --- |
| `t > tau` | Solution after `t - tau` | true | Full derivative, including the effect of moving the steps |
| `t == tau` | Initial state | true | Zero by choice; the one-sided derivatives differ |
| `t < tau` | Initial state | false | Zero |

- **A state before the origin is a placeholder, not a prediction.** The model
  does not describe times before `tau`. Use `after_origin` to choose the
  observation model there, for example a known baseline below a detection limit.
- **The likelihood has a kink where `tau` crosses an observation time.** The state
  is continuous in `tau`, but its derivative jumps. If the observation model
  before the origin does not match the initial state, the value jumps too.
- **The right-hand side receives calendar time, `tau + s`.** The gradient then also
  includes the effect of `tau` on any time-dependent rate, such as the virus
  production below. A model without such rates ignores this argument.

## Fixed steps

Each interval between outputs takes the same number of steps, given as fractions
of the interval. The step count is static, so one compiled function serves any
origin, and `jax.vmap` works across units with different times.

```python
import jax
import jax.numpy as jnp
import numpy as np

from op_engine import CoreSolver, ModelCore

jax.config.update("jax_enable_x64", True)

# Target cells, infected cells and virus, with times in days. Virus production
# declines with calendar time.
stepper = CoreSolver(ModelCore(3, 1, np.asarray([0.0, 1.0])))
initial = jnp.asarray([[1.0], [0.0], [1e-3]])


def rhs(time, state):
    target, infected, virus = state
    infection = 8.0 * target * virus
    production = 20.0 * jnp.exp(-0.1 * time) * infected
    return jnp.stack([-infection, infection - infected, production - 20.0 * virus])


def solve_from_origin(origin, times, fractions, method="rk4"):
    """Return states with shape (outputs, 3, 1) and the after-origin flags."""
    elapsed = jnp.where(times > origin, times - origin, 0.0)
    widths = jnp.diff(elapsed, prepend=0.0)

    def step(carry, size):
        time, state = carry
        state, _ = stepper.fixed_explicit_step(
            rhs, method=method, t=time, dt=size, y=state
        )
        return (time + size, state), None

    def interval(carry, sizes):
        carry, _ = jax.lax.scan(step, carry, sizes)
        return carry, carry[1]

    start = (jnp.asarray(origin, dtype=times.dtype), initial)
    _, states = jax.lax.scan(interval, start, widths[:, None] * fractions)
    return states, times >= origin


times = jnp.asarray([1.0, 3.0, 4.0, 6.0])
fractions = jnp.full((len(times), 100), 1 / 100)
states, after_origin = jax.jit(solve_from_origin)(1.5, times, fractions)
origin_gradient = jax.jacfwd(lambda tau: solve_from_origin(tau, times, fractions)[0])(
    1.5
)
```

The first output lies before the origin, so it repeats the initial state, its flag
is false and its gradient is zero. Choose the step count by refining it until both
the states and the gradients stop changing at the accuracy you need. Check this at
the earliest plausible origin, where the first interval is longest.

## A recorded adaptive mesh

`replay_adaptive_schedule` replays fixed step sizes, so its times cannot depend on
a fitted origin. Convert the recorded steps to fractions of each interval instead,
and let them move with the origin. Zero-length padding steps leave the state
unchanged.

```python
from op_engine.core_solver import AdaptiveConfig, RunConfig

representative = 0.5  # earlier than every output
grid = np.concatenate([[0.0], np.asarray(times) - representative])
recorder = CoreSolver(ModelCore(3, 1, grid))
recorder.core.set_initial_state(np.asarray(initial))
recorder.run(
    lambda elapsed, state: np.asarray(rhs(representative + elapsed, state)),
    config=RunConfig(
        method="dopri5",
        adaptive=True,
        adaptive_cfg=AdaptiveConfig(rtol=1e-8, atol=1e-11),
    ),
)
steps = recorder.last_adaptive_schedule.step_sizes
longest = max(len(sizes) for sizes in steps)
recorded = jnp.asarray(
    [np.pad(np.divide(sizes, sum(sizes)), (0, longest - len(sizes))) for sizes in steps]
)
replayed, _ = solve_from_origin(0.6, times, recorded, method="dopri5")
```

The recorded fractions control the error only near the representative origin.
Record them again if the fit moves far from it.

## Diffrax

Pass the origin as `t0` and clamp the save times to it. Diffrax then differentiates
its own solution with respect to both. The same convention and flags apply.

```python
import diffrax


def diffrax_from_origin(origin, times):
    solution = diffrax.diffeqsolve(
        diffrax.ODETerm(lambda time, state, _args: rhs(time, state)),
        diffrax.Tsit5(),
        t0=origin,
        t1=jnp.where(times[-1] > origin, times[-1], origin),
        dt0=None,
        y0=initial,
        saveat=diffrax.SaveAt(ts=jnp.where(times > origin, times, origin)),
        stepsize_controller=diffrax.PIDController(rtol=1e-9, atol=1e-12),
        max_steps=4096,
    )
    return solution.ys, times >= origin


diffrax_states, _ = diffrax_from_origin(1.5, times)
diffrax_gradient = jax.jacrev(lambda tau: diffrax_from_origin(tau, times)[0])(1.5)
```

The default Diffrax adjoint supports reverse mode, hence `jacrev`; pass
`adjoint=diffrax.ForwardMode()` for forward mode.

Diffrax interpolates between its accepted steps at the save times. The step sizes
themselves are chosen by the controller and are not part of the derivative.
