## Record field contracts

Native buffers retain their namespace, dtype and computation graphs unless the API explicitly states a host copy. Frozen records do not make array buffers read-only. Treat retained numerical buffers as immutable. Optional diagnostic fields mean work/path evidence is absent or was not reached; they are not zero errors or successful results. Invalid inputs can raise without returning a record. Failed numerical outcomes remain explicit in the applicable status/diagnostics. These fields describe one computation, not independent statistical uncertainty.

### SymbolicDerivativeArtifact <a id="fields-op_engine-equilibrium_stability-symbolicderivativeartifact"></a>

| Field | Meaning and contract |
| --- | --- |
| `state_names` | Ordered physical state coordinates expected by the derivative producer. |
| `model` | Structural model identity object exposing the producer digest; no runtime compiler dependency is required. |

### LocalStabilityConfig <a id="fields-op_engine-equilibrium_stability-localstabilityconfig"></a>

| Field | Meaning and contract |
| --- | --- |
| `residual_tolerance` | Positive scalar or length-N residual scale in RHS units; active residual scaled RMS must be at most one. |
| `spectral_absolute_tolerance` | Finite nonnegative absolute eigenvalue-real-part tolerance, in inverse time units. |
| `spectral_relative_tolerance` | Finite nonnegative relative spectral tolerance, combined with the Jacobian/eigenvalue scale. |
| `boundary_tolerance` | Nonnegative scalar or length-N distance scale for declared nonnegative coordinates, in state units. |
| `finite_difference_step` | Optional positive scalar or length-N finite-difference increment in state units; None selects the implementation's scale-aware steps. |

### LocalStabilityResult <a id="fields-op_engine-equilibrium_stability-localstabilityresult"></a>

| Field | Meaning and contract |
| --- | --- |
| `status` | Validation/analysis status; inspect before interpreting an optional classification. |
| `classification` | Optional local tangent-space spectrum classification; None when the analysis cannot establish it. |
| `message` | Human-readable retained status explanation. |
| `state` | Owned host NumPy copy of the length-N candidate equilibrium state; not a posterior sample. |
| `time` | Linearization time in the caller's time unit. |
| `coordinates` | Ordered N coordinate labels matching state and full Jacobian rows/columns. |
| `coordinate_system` | Caller-declared coordinate-system label; no automatic coordinate conversion. |
| `time_unit` | Optional caller-declared time-unit label; eigenvalues have inverse-time units. |
| `jacobian_source` | Declared finite-difference, callback or symbolic derivative source. |
| `jacobian_reference` | Optional caller reference identifying the Jacobian producer. |
| `model_digest` | Optional structural model digest from a symbolic derivative artifact. |
| `solver_converged` | Optional originating solver convergence declaration; absence is not inferred success. |
| `residual_tolerance` | Expanded length-N positive host residual scales in RHS units. |
| `boundary_tolerance` | Expanded length-N nonnegative host boundary scales in state units. |
| `fixed_mask` | Length-N Boolean mask of fixed coordinates excluded from active perturbations. |
| `nonnegative_mask` | Length-N Boolean declaration of one-sided nonnegative coordinates. |
| `domain` | Derived INTERIOR, BOUNDARY, INFEASIBLE or UNSPECIFIED domain status under the declared nonnegative-coordinate and boundary tolerances. |
| `raw_residual` | Optional length-N evaluated RHS, retained before active-coordinate selection. |
| `active_residual` | Optional host RHS restricted to A non-fixed coordinates, shape (A,). |
| `residual_scaled_rms` | Optional RMS of active RHS divided by its declared tolerance; values above one fail the equilibrium gate. |
| `boundary_coordinates` | Names of declared nonnegative coordinates lying at the supplied boundary tolerance. |
| `finite_difference_steps` | Optional length-N actual host differentiation increments; None for non-finite-difference sources or work not reached. |
| `jacobian` | Optional full (N,N) host Jacobian in declared physical coordinates. |
| `full_eigenvalues` | Optional complex full-Jacobian spectrum, including constrained/fixed modes. |
| `active_jacobian` | Optional host Jacobian restricted to A non-fixed coordinates, shape (A,A). |
| `active_eigenvalues` | Optional complex spectrum of the active Jacobian, before conservation tangent reduction. |
| `invariant_rows` | Row-normalized host float64 covectors, shape (k,N); absent declarations become an empty (0,N) array when evaluated. Jointly dependent fixed/invariant constraints are refused. |
| `invariant_rank` | Independent normalized invariant-row count after successful combined constraint analysis; remains its default zero if that stage was not reached. |
| `constraint_rank` | Rank of the combined fixed-coordinate and invariant constraints. |
| `constraint_svd_tolerance` | Optional numerical singular-value threshold used for constraint rank. |
| `tangent_basis` | Optional orthonormal host basis (N,K) for the K admissible tangent directions under fixed and invariant constraints. |
| `tangent_jacobian` | Optional host Jacobian projected into the tangent basis, shape (K,K). |
| `tangent_eigenvalues` | Optional complex spectrum used for tangent-space stability classification. |
| `conservation_error` | Optional measured invariant/Jacobian compatibility discrepancy; compare with its retained tolerance. |
| `conservation_tolerance` | Optional numerical threshold for invariant/Jacobian compatibility. |
| `invariant_flow_error` | Optional discrepancy in invariant flow at the candidate; compare with its retained tolerance. |
| `invariant_flow_tolerance` | Optional numerical threshold for invariant flow compatibility. |
| `expected_conservation_neutral_modes` | Expected neutral-mode count associated with independent declared conservation rows. |
| `observed_active_neutral_modes` | Optional count with complex eigenvalue magnitude below the active absolute/relative spectral threshold; this differs from tangent real-part classification. |
| `effective_spectral_tolerance` | Optional combined absolute/relative real-part threshold in inverse time units. |
| `spectral_abscissa` | Optional maximum real part of the tangent spectrum, in inverse time units. |
| `leading_eigenvalue` | Optional leading tangent eigenvalue, populated only for strictly unstable or asymptotically stable analyses. |
| `leading_timescale` | Optional positive reciprocal leading real-part magnitude, populated for strict growth/decay; None for neutral, nonhyperbolic, boundary or failed analysis. |
| `timescale_kind` | Optional GROWTH or DECAY designation accompanying a strictly classified leading timescale. |
