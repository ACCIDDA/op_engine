# Worked vignettes

These on-site walkthroughs connect a numerical question to a small model,
retained outputs, independent checks and the limits of the conclusion.
Each full page includes reproduction commands and interpreted results.

| Question | Worked page | What to inspect |
| --- | --- | --- |
| Are accurate states enough for inference derivatives? | [State and sensitivity accuracy](state-and-sensitivity.md) | Equilibrium negative control and sensitivity refinement |
| How should heterogeneous replay be grouped? | [CPU replay lifecycle](replay-lifecycle.md) | Own-mesh grouping, total stage costs and changed-parameter refusal |
| What do stochastic output records mean? | [Replicate SSA](replicate-ssa.md) | Sample paths, analytic means and accepted firing counts |
| How does an external adaptive solver fit the core? | [Compiled Diffrax](diffrax.md) | Native statuses, sensitivity controls and construction/reuse costs |

Start with the derivative control when inference is the goal. Agreement of
forward and reverse AD on one frozen numerical map does not establish the
accuracy of its continuous sensitivities. Start with the lifecycle comparison
when measuring throughput: a short warm execution time alone omits discovery
and compilation.

The [capability map](capabilities.md) identifies additional model classes,
backend qualifications and executable recipes. These manufactured controls
do not qualify every model in a class or certify an applied analysis.
