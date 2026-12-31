# Welcome to `OP Engine`

Numerical methods for spatial and trait-structured PDEs,
nonlocal integrals and mixing, compartmental models, ODEs and stochastic
reaction networks. PDE and nonlocal fields use numerical grids and operators.
The separate provider integrates with [`flepimop2`](https://github.com/ACCIDDA/flepimop2).

Read the [worked vignettes](guides/worked-vignettes.md) for on-site models,
figures, interpreted results and reproducible numerical controls.

## Choose a route

| Goal | Start here |
| --- | --- |
| Run a first trajectory | [Getting started](guides/getting-started.md) |
| Select a supported method/backend | [Solver matrix](guides/solver-methods.md) and [model-class map](guides/model-class-qualification.md) |
| Check inference derivatives | [State and sensitivity accuracy](guides/state-and-sensitivity.md) and [replay scope](guides/replay-provenance.md) |
| Use compiled adaptive execution | [Optional Diffrax boundary](guides/diffrax.md) |
| Compare numerical costs | [Backend measurements](guides/backends.md) and [hierarchical measurements](guides/hierarchical-measurements.md) |

Core/provider release metadata select 0.11.0, adding non-uniform
upwind transport and opt-in solver controls and diagnostics. Check each distribution history for
publication availability; source metadata alone is not proof of publication.

Choose `latest` for the published release, an immutable numeric version for a
specific release, or `dev` for public `main`. New development guides can describe
interfaces and checks added after 0.11.0. Navigation separates deterministic
execution, accuracy/derivatives, spatial/stochastic models, qualification and
measurement, contributor material and API reference.

Start with [Getting Started](guides/getting-started.md), then use
[Choosing and configuring a solver](guides/solver-methods.md) to select a
deterministic or stochastic method and its accuracy contract. The
[biogeochemical network tutorial](guides/biogeochemical-network.md) shows
stage-dependent operator splitting in a complete example.
The [trait-structured chemostat tutorial](guides/chemostat-pde.md) combines a
non-uniform finite-volume grid, implicit diffusion, nonlinear resource
coupling, and structured trait observables.

`op_engine` numerical methods use the array namespace supplied by model state.
The [backend guide](guides/backends.md) explains portability, JAX
differentiability, sparse acceleration, and the external-provider boundary for
specialized adaptive solvers.

The [contributor guide](development/contributing.md) documents setup, required
checks and support. [Citation and archiving](development/citation-and-archiving.md)
explains attribution, the independent core and provider release lifecycles, and
the software-paper archive plan.

See [capabilities and executable examples](guides/capabilities.md) for current interfaces,
optional dependencies, limitations and the checks that run in CI.
