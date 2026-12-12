## Record field contracts

Native buffers retain their namespace, dtype and computation graphs unless the API explicitly states a host copy. Frozen records do not make array buffers read-only. Treat retained numerical buffers as immutable. Optional diagnostic fields mean work/path evidence is absent or was not reached; they are not zero errors or successful results. Invalid inputs can raise without returning a record. Failed numerical outcomes remain explicit in the applicable status/diagnostics. These fields describe one computation, not independent statistical uncertainty.

### ReactionArtifact <a id="fields-op_engine-reactions-reactionartifact"></a>

| Field | Meaning and contract |
| --- | --- |
| `name` | Compiler-declared parent reaction name retained in channel provenance. |
| `from_base` | Optional source state-template name; None represents an external input. |
| `from_axes` | Ordered source-template axes. |
| `full_axes` | Ordered expanded reaction axes used to evaluate the propensity. |
| `to_base` | Required destination state-template name; this adapter does not infer an absent-destination external loss. |
| `to_axes` | Ordered destination-template axes. |
| `sum_axes` | Axes reduced when accumulating expanded propensity contributions. |
| `pinned` | Declared reaction-axis/index selections in the compiler artifact. |
| `from_pinned` | Declared source-axis/index selections. |
| `reactants` | Ordered molecular reactant declarations; not inferred from a rate formula. |
| `reactants_complete` | Whether the compiler declares complete molecular state dependence for this reaction. |
| `propensity_fn` | Caller/compiler native propensity callback; it must represent stochastic count propensities in the declared layout. |

### ReactionReactantArtifact <a id="fields-op_engine-reactions-reactionreactantartifact"></a>

| Field | Meaning and contract |
| --- | --- |
| `state_base` | Reactant state-template name. |
| `state_axes` | Ordered axes of that state template. |
| `full_axes` | Ordered reaction axes used for broadcasting the reactant. |
| `pinned` | Explicit axis/index restrictions for this reactant. |
| `order` | Declared molecular reaction order for this reactant; used for count-state stochastic semantics. |

### CompiledRhsLike <a id="fields-op_engine-reactions-compiledrhslike"></a>

| Field | Meaning and contract |
| --- | --- |
| `reactions` | Ordered typed reaction artifacts selected from the compiler output. |
| `template_shapes` | Optional state-template shape mapping used to expand and flatten state cells. |
| `meta` | Compiler metadata describing state layout and scientific identities; not arbitrary inferred biology. |
| `reaction_gaps` | Compiler-declared unsupported/incomplete reaction extraction findings, preserved rather than silently filled. |

### CompiledReactionNetwork <a id="fields-op_engine-reactions-compiledreactionnetwork"></a>

| Field | Meaning and contract |
| --- | --- |
| `stoichiometry` | Host integer state-change matrix (n_state,n_channels), in flattened state/channel order. |
| `reactant_stoichiometry` | Host molecular reactant count matrix in the same state/channel layout. |
| `channel_reactions` | Parent reaction name per expanded source-cell channel. |
| `channel_names` | Diagnostic channel labels including integer coordinates; not replacement model identities. |
| `reactants_complete` | True when every selected reaction has complete declared state dependence, through reactants or dependencies/order. |
| `incomplete_reactions` | Names of selected reactions lacking complete declared state dependence. |
| `dependency_incidence` | Optional (n_state,n_channels) zero/one incidence for dependency-described propensity reads; None when no channel uses this representation. |
| `propensity_orders` | Optional (n_channels,) elasticity bounds for dependency-described channels, with zero entries for reactant-described channels. |
