# flepimop2-op_engine: Operator-Partitioned Engine Provider for flepimop2
# Copyright (C) 2026  Joshua Macdonald, Carl Pearson, Timothy Willard
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <https://www.gnu.org/licenses/>.

"""Tests for op_engine.flepimop2.config."""

from __future__ import annotations

import warnings
from typing import get_args

import numpy as np
import pytest

pydantic = pytest.importorskip("pydantic")
from op_engine.core_solver import (  # noqa: E402
    MethodName,
    NonlinearMethodConfig,
    OperatorSpecs,
    RunConfig,
)
from pydantic import ValidationError  # noqa: E402

from flepimop2.engine.op_engine import (  # noqa: E402
    AdaptiveReplayMode,
    ExecutionMode,
    OpEngineEngineConfig,
    OpEngineFlepimop2Engine,
    ReplayCheckpoint,
    SolverMethod,
    StateLayout,
    StochasticMethod,
    UnknownSettingWarning,
    _stochastic_forcing_config,  # noqa: PLC2701
)


def _has_any_operator_specs(specs: OperatorSpecs) -> bool:
    return any(getattr(specs, name) is not None for name in ("default", "tr", "bdf2"))


def test_engine_config_defaults_to_run_config() -> None:
    """Engine config defaults produce expected RunConfig."""
    cfg = OpEngineEngineConfig()
    run = cfg.to_run_config()

    assert isinstance(run, RunConfig)
    assert run.method == "heun"
    assert run.adaptive is False
    assert run.fixed_max_step is None
    assert run.strict is True

    # Adaptive config defaults
    assert run.adaptive_cfg.rtol == pytest.approx(1e-6)
    assert float(run.adaptive_cfg.atol) == pytest.approx(1e-9)
    assert run.adaptive_cfg.dt_init is None
    assert run.adaptive_cfg.max_reject == 25
    assert run.adaptive_cfg.max_steps == 1_000_000

    # dt controller defaults
    assert run.dt_controller.dt_min == pytest.approx(0.0)
    assert run.dt_controller.dt_max == pytest.approx(float("inf"))
    assert run.dt_controller.safety == pytest.approx(0.9)
    assert run.dt_controller.fac_min == pytest.approx(0.2)
    assert run.dt_controller.fac_max == pytest.approx(5.0)

    # Operators exist and are empty by default
    assert isinstance(run.operators, OperatorSpecs)
    assert not _has_any_operator_specs(run.operators)

    # Gamma defaults
    assert run.gamma is None


def test_engine_config_round_trips_selected_fields() -> None:
    """Engine config round-trips selected fields correctly."""
    cfg = OpEngineEngineConfig(
        method=SolverMethod.EULER,
        adaptive=True,
        strict=False,
        rtol=1e-4,
        atol=1e-7,
        dt_init=0.05,
        max_reject=12,
        max_steps=345,
        dt_min=1e-6,
        dt_max=0.25,
        safety=0.95,
        fac_min=0.5,
        fac_max=2.0,
    )
    run = cfg.to_run_config()

    assert run.method == "euler"
    assert run.adaptive is True
    assert run.strict is False

    assert run.adaptive_cfg.rtol == pytest.approx(1e-4)
    assert float(run.adaptive_cfg.atol) == pytest.approx(1e-7)
    assert run.adaptive_cfg.dt_init == pytest.approx(0.05)
    assert run.adaptive_cfg.max_reject == 12
    assert run.adaptive_cfg.max_steps == 345

    assert run.dt_controller.dt_min == pytest.approx(1e-6)
    assert run.dt_controller.dt_max == pytest.approx(0.25)
    assert run.dt_controller.safety == pytest.approx(0.95)
    assert run.dt_controller.fac_min == pytest.approx(0.5)
    assert run.dt_controller.fac_max == pytest.approx(2.0)


def test_engine_config_round_trips_fixed_max_step() -> None:
    """The provider forwards its fixed integration-step policy to core."""
    run = OpEngineEngineConfig(fixed_max_step=0.125).to_run_config()

    assert run.fixed_max_step == pytest.approx(0.125)


def test_hybrid_tau_negative_policy_round_trips() -> None:
    """The opt-in policy is explicit and survives config serialization."""
    config = OpEngineEngineConfig(
        mode="hybrid",
        stochastic_reactions=("infect",),
        tau_negative_policy="fractional_clip",
    )
    assert (
        OpEngineEngineConfig.model_validate_json(
            config.model_dump_json()
        ).tau_negative_policy
        == "fractional_clip"
    )
    assert OpEngineEngineConfig().tau_negative_policy == "raise"


def test_hybrid_split_order_round_trips_and_defaults() -> None:
    """The split order is explicit and the existing drift-first default remains."""
    config = OpEngineEngineConfig(
        mode="hybrid", stochastic_reactions=("infect",), hybrid_split_order="jump-first"
    )
    assert (
        OpEngineEngineConfig.model_validate_json(
            config.model_dump_json()
        ).hybrid_split_order
        == "jump-first"
    )
    assert OpEngineEngineConfig().hybrid_split_order == "drift-first"


@pytest.mark.parametrize(
    "options",
    [
        {"hybrid_split_order": "jump-first"},
        {"mode": "stochastic", "hybrid_split_order": "jump-first"},
        {
            "mode": "hybrid",
            "stochastic_reactions": ("infect",),
            "hybrid_split_order": "unknown",
        },
    ],
)
def test_hybrid_split_order_rejects_invalid_combinations(
    options: dict[str, object],
) -> None:
    """A split order outside its supported mode cannot be silently ignored."""
    with pytest.raises(ValidationError):
        OpEngineEngineConfig(**options)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "options",
    [
        {"tau_negative_policy": "fractional_clip"},
        {"mode": "stochastic", "tau_negative_policy": "fractional_clip"},
        {
            "mode": "hybrid",
            "stochastic_reactions": ("infect",),
            "stochastic_method": "direct-ssa",
            "tau_negative_policy": "fractional_clip",
        },
        {
            "mode": "hybrid",
            "stochastic_reactions": ("infect",),
            "tau_negative_policy": "unknown",
        },
    ],
)
def test_hybrid_tau_negative_policy_rejects_invalid_combinations(
    options: dict[str, object],
) -> None:
    """An unsupported or misspelled policy is never silently ignored."""
    with pytest.raises(ValidationError):
        OpEngineEngineConfig(**options)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "kwargs",
    [
        {"fixed_max_step": 0.0},
        {"fixed_max_step": float("inf")},
        {"fixed_max_step": 0.1, "adaptive": True},
        {"fixed_max_step": 0.1, "method": SolverMethod.IMPLICIT_EULER},
        {"fixed_max_step": 0.1, "mode": ExecutionMode.STOCHASTIC},
    ],
)
def test_engine_config_rejects_invalid_fixed_step_policy(
    kwargs: dict[str, object],
) -> None:
    """Invalid or ignored fixed-step settings fail during provider parsing."""
    with pytest.raises(ValidationError):
        OpEngineEngineConfig(**kwargs)  # type: ignore[arg-type]


def test_engine_config_warns_about_unknown_fields() -> None:
    """Unknown settings are accepted for now, with one warning each."""
    with pytest.warns(UnknownSettingWarning) as caught:
        cfg = OpEngineEngineConfig(  # type: ignore[call-arg]
            method=SolverMethod.HEUN,
            adaptive=False,
            zzz_unrelated=123,
            rtoll=1e-9,
        )
    assert [str(w.message) for w in caught] == [
        "op_engine has no setting 'zzz_unrelated', so it has no effect",
        "op_engine has no setting 'rtoll', so it has no effect; did you mean 'rtol'?",
    ]
    assert all(w.filename == __file__ for w in caught)
    assert cfg.rtol == OpEngineEngineConfig().rtol
    run = cfg.to_run_config()
    assert run.method == "heun"
    assert run.adaptive is False


def test_engine_config_rejects_unknown_method() -> None:
    """Engine config validates method name."""
    with pytest.raises(ValidationError):
        OpEngineEngineConfig(method="bogus")  # type: ignore[arg-type]


def test_provider_method_enum_matches_canonical_core_surface() -> None:
    """A new canonical core method requires an explicit provider decision."""
    assert {method.value for method in SolverMethod} == set(get_args(MethodName))


@pytest.mark.parametrize("method", list(SolverMethod))
def test_every_provider_method_converts_to_matching_core_method(
    method: SolverMethod,
) -> None:
    """Every advertised provider method has a tested RunConfig conversion."""
    nonlinear = None
    if method is SolverMethod.SDIRK2:
        nonlinear = NonlinearMethodConfig(
            rhs_jacobian=lambda _time, state: np.eye(state.size),
        )

    run = OpEngineEngineConfig(method=method).to_run_config(nonlinear=nonlinear)

    assert run.method == method.value


@pytest.mark.parametrize("method", [SolverMethod.RK4, SolverMethod.DOPRI5])
def test_engine_config_exposes_high_order_explicit_methods(
    method: SolverMethod,
) -> None:
    """The provider exposes core's high-order explicit methods."""
    assert OpEngineEngineConfig(method=method).to_run_config().method == method.value


def test_engine_config_gamma_bounds_validation() -> None:
    """Engine config validates gamma bounds for imex-trbdf2 method."""
    # IMEX requires operators at parse-time.
    cfg = OpEngineEngineConfig(
        method=SolverMethod.IMEX_TRBDF2,
        gamma=0.6,
        operators={"default": "sentinel"},
    )
    run = cfg.to_run_config()
    assert run.method == "imex-trbdf2"
    assert run.gamma == pytest.approx(0.6)

    # invalid: gamma must be in (0, 1)
    with pytest.raises(ValidationError):
        OpEngineEngineConfig(
            method=SolverMethod.IMEX_TRBDF2,
            gamma=0.0,
            operators={"default": "sentinel"},
        )

    with pytest.raises(ValidationError):
        OpEngineEngineConfig(
            method=SolverMethod.IMEX_TRBDF2,
            gamma=1.0,
            operators={"default": "sentinel"},
        )

    with pytest.raises(ValidationError):
        OpEngineEngineConfig(
            method=SolverMethod.IMEX_TRBDF2,
            gamma=-0.1,
            operators={"default": "sentinel"},
        )

    with pytest.raises(ValidationError):
        OpEngineEngineConfig(
            method=SolverMethod.IMEX_TRBDF2,
            gamma=1.1,
            operators={"default": "sentinel"},
        )


def test_engine_config_imex_allows_deferred_operators() -> None:
    """IMEX methods may omit operators to defer to system options at runtime."""
    cfg = OpEngineEngineConfig(method=SolverMethod.IMEX_EULER)
    run = cfg.to_run_config()
    assert run.method == "imex-euler"
    assert isinstance(run.operators, OperatorSpecs)
    assert not _has_any_operator_specs(run.operators)


def test_engine_config_exposes_higher_order_imex_ark3() -> None:
    """The provider passes the paired ARK method through to core config."""
    run = OpEngineEngineConfig(method=SolverMethod.IMEX_ARK3).to_run_config()

    assert run.method == "imex-ark3"


def test_engine_config_imex_rejects_explicitly_empty_operator_block() -> None:
    """Providing an empty operator block should raise validation errors."""
    with pytest.raises(ValidationError):
        OpEngineEngineConfig(method=SolverMethod.IMEX_HEUN_TR, operators={})


def test_engine_config_imex_with_operators_still_valid() -> None:
    """Providing IMEX operators explicitly should still validate."""
    cfg = OpEngineEngineConfig(
        method=SolverMethod.IMEX_EULER,
        operators={"default": "sentinel"},
    )
    run = cfg.to_run_config()
    assert run.method == "imex-euler"

    assert isinstance(run.operators, OperatorSpecs)
    assert _has_any_operator_specs(run.operators)


def test_engine_config_defaults_to_deterministic_execution() -> None:
    """Existing configurations retain deterministic Heun behavior."""
    config = OpEngineEngineConfig()

    assert config.mode is ExecutionMode.DETERMINISTIC
    assert config.state_layout is StateLayout.FLAT
    assert config.adaptive_replay is AdaptiveReplayMode.AUTO
    assert config.replay_checkpoint is ReplayCheckpoint.NONE
    assert config.fixed_checkpoint is ReplayCheckpoint.NONE
    assert config.replay_error_factor == pytest.approx(1.25)
    assert config.checkpoint_chunk_size == 32
    assert config.stochastic_method is StochasticMethod.TAU_LEAPING


def test_engine_config_accepts_structured_explicit_layouts() -> None:
    """Structured layouts are explicit opt-ins on the supported method surface."""
    pytree = OpEngineEngineConfig(state_layout=StateLayout.PYTREE, adaptive=True)
    block = OpEngineEngineConfig(
        state_layout=StateLayout.BLOCK,
        block_axis="loc",
        method=SolverMethod.RK4,
    )

    assert pytree.state_layout is StateLayout.PYTREE
    assert block.block_axis == "loc"


@pytest.mark.parametrize(
    "kwargs",
    [
        {
            "state_layout": StateLayout.PYTREE,
            "method": SolverMethod.IMPLICIT_EULER,
        },
        {
            "state_layout": StateLayout.BLOCK,
            "mode": ExecutionMode.STOCHASTIC,
        },
        {"state_layout": StateLayout.FLAT, "block_axis": "loc"},
    ],
)
def test_engine_config_rejects_unsupported_structured_layouts(
    kwargs: dict[str, object],
) -> None:
    """Unsupported structured combinations fail instead of flattening silently."""
    with pytest.raises(ValidationError):
        OpEngineEngineConfig(**kwargs)  # type: ignore[arg-type]


def test_engine_config_accepts_compact_checkpointed_replay() -> None:
    """Explicit adaptive methods expose an opt-in rematerialized scan."""
    config = OpEngineEngineConfig(
        method=SolverMethod.DOPRI5,
        adaptive=True,
        adaptive_replay=AdaptiveReplayMode.COMPACT,
        replay_checkpoint=ReplayCheckpoint.STEP,
        schedule_tag="model-v2",
    )

    assert config.adaptive_replay is AdaptiveReplayMode.COMPACT
    assert config.replay_checkpoint is ReplayCheckpoint.STEP
    assert config.schedule_tag == "model-v2"


@pytest.mark.parametrize(
    "policy",
    [ReplayCheckpoint.STEP, ReplayCheckpoint.CHUNK],
)
def test_engine_config_accepts_fixed_dopri_checkpointing(
    policy: ReplayCheckpoint,
) -> None:
    """Flat fixed DOPRI5 exposes step and chunk rematerialization."""
    config = OpEngineEngineConfig(
        method=SolverMethod.DOPRI5,
        fixed_checkpoint=policy,
        checkpoint_chunk_size=7,
    )

    assert config.fixed_checkpoint is policy
    assert config.checkpoint_chunk_size == 7


@pytest.mark.parametrize(
    "kwargs",
    [
        {"adaptive_replay": AdaptiveReplayMode.COMPACT},
        {
            "adaptive": True,
            "method": SolverMethod.SDIRK2,
            "adaptive_replay": AdaptiveReplayMode.COMPACT,
        },
        {"adaptive": True, "replay_checkpoint": ReplayCheckpoint.STEP},
        {"method": SolverMethod.RK4, "fixed_checkpoint": ReplayCheckpoint.STEP},
        {
            "method": SolverMethod.DOPRI5,
            "adaptive": True,
            "fixed_checkpoint": ReplayCheckpoint.CHUNK,
        },
        {"method": SolverMethod.DOPRI5, "checkpoint_chunk_size": 0},
        {"schedule_tag": "  "},
        {"replay_error_factor": 0.99},
        {"replay_error_factor": float("inf")},
    ],
)
def test_engine_config_rejects_invalid_replay_policies(
    kwargs: dict[str, object],
) -> None:
    """Checkpointing and forced compact replay fail outside their surface."""
    with pytest.raises(ValidationError):
        OpEngineEngineConfig(**kwargs)  # type: ignore[arg-type]


def test_engine_config_accepts_pure_direct_ssa() -> None:
    """Pure stochastic execution can select exact direct SSA."""
    config = OpEngineEngineConfig(
        mode=ExecutionMode.STOCHASTIC,
        stochastic_method=StochasticMethod.DIRECT_SSA,
        random_seed=42,
    )

    assert config.ssa_max_events == 1_000_000


@pytest.mark.parametrize("bound", [None, 0.0, 2.0])
def test_engine_config_round_trips_thinning_controls(bound: float | None) -> None:
    """JSON configuration supports constants and run-time callback bounds."""
    config = OpEngineEngineConfig(
        mode=ExecutionMode.STOCHASTIC,
        stochastic_method=StochasticMethod.THINNING_SSA,
        thinning_rate_bound=bound,
        thinning_max_candidates=123,
    )
    assert (
        OpEngineEngineConfig.model_validate_json(
            config.model_dump_json(exclude_unset=True)
        )
        == config
    )


@pytest.mark.parametrize("bound", [-1, np.inf, np.nan, True, "2", [2]])
def test_engine_config_rejects_invalid_thinning_bounds(bound: object) -> None:
    """Bounds are finite non-negative real scalars without string/bool coercion."""
    with pytest.raises(ValidationError, match="thinning_rate_bound"):
        OpEngineEngineConfig.model_validate({
            "mode": "stochastic",
            "stochastic_method": "thinning-ssa",
            "thinning_rate_bound": bound,
        })


@pytest.mark.parametrize("limit", [0, -1, 1.5, True, "2"])
def test_engine_config_rejects_invalid_thinning_candidate_limits(limit: object) -> None:
    """The candidate limit must be a positive integer without coercion."""
    with pytest.raises(ValidationError, match="thinning_max_candidates"):
        OpEngineEngineConfig.model_validate({
            "mode": "stochastic",
            "stochastic_method": "thinning-ssa",
            "thinning_max_candidates": limit,
        })


@pytest.mark.parametrize("mode", [ExecutionMode.DETERMINISTIC, ExecutionMode.HYBRID])
def test_thinning_requires_pure_stochastic_mode(mode: ExecutionMode) -> None:
    """An exact thinning claim cannot silently become a hybrid split path."""
    with pytest.raises(ValidationError, match="thinning-ssa requires"):
        OpEngineEngineConfig(
            mode=mode,
            stochastic_method=StochasticMethod.THINNING_SSA,
            stochastic_reactions=("transfer",) if mode is ExecutionMode.HYBRID else (),
        )


@pytest.mark.parametrize(
    "controls", [{"thinning_rate_bound": 2}, {"thinning_max_candidates": 3}]
)
def test_thinning_controls_require_the_thinning_method(
    controls: dict[str, object],
) -> None:
    """Existing methods must not silently ignore configured thinning controls."""
    with pytest.raises(ValidationError, match="Thinning controls require"):
        OpEngineEngineConfig.model_validate({"mode": "stochastic"} | controls)


@pytest.mark.parametrize("method", list(StochasticMethod))
def test_engine_config_round_trips_forcing_breakpoints(
    method: StochasticMethod,
) -> None:
    """JSON/YAML-style lists become immutable schedules without coercion."""
    points = [0.5, 1.0]
    config = OpEngineEngineConfig.model_validate({
        "mode": "stochastic",
        "stochastic_method": method,
        "replicate_axis": "rep"
        if method is StochasticMethod.REPLICATE_DIRECT_SSA
        else None,
        "forcing_breakpoints": points,
    })
    points[0] = 99.0

    assert config.forcing_breakpoints == (0.5, 1.0)
    serialized = config.model_dump_json(exclude_unset=True)
    assert OpEngineEngineConfig.model_validate_json(serialized) == config


@pytest.mark.parametrize(
    "points", [None, 0.5, [[0.5]], [True], ["0.5"], [np.nan], [np.inf], [1, 1], [1, 0]]
)
def test_engine_config_rejects_invalid_forcing_breakpoints(points: object) -> None:
    """Provider configuration uses the same schedule validation as the core."""
    with pytest.raises(ValidationError, match="forcing_breakpoints"):
        OpEngineEngineConfig.model_validate({
            "mode": "stochastic",
            "stochastic_method": "direct-ssa",
            "forcing_breakpoints": points,
        })


@pytest.mark.parametrize(
    "kwargs",
    [
        {"mode": "deterministic", "method": "imex-euler"},
        {"mode": "deterministic", "method": "bdf2"},
        {
            "mode": "hybrid",
            "method": "imex-euler",
            "stochastic_method": "tau-leaping",
            "stochastic_reactions": ["infect"],
        },
        {
            "mode": "hybrid",
            "adaptive": True,
            "stochastic_method": "tau-leaping",
            "stochastic_reactions": ["infect"],
        },
        {
            "mode": "hybrid",
            "stochastic_method": "adaptive-tau-leaping",
            "stochastic_reactions": ["infect"],
        },
        {
            "mode": "hybrid",
            "stochastic_method": "direct-ssa",
            "stochastic_reactions": ["infect"],
        },
    ],
)
def test_forcing_breakpoints_reject_unsupported_execution_paths(
    kwargs: dict[str, object],
) -> None:
    """Unsupported methods must not silently ignore a forcing schedule."""
    with pytest.raises(ValidationError, match="forcing_breakpoints require"):
        OpEngineEngineConfig.model_validate(kwargs | {"forcing_breakpoints": [0.5]})


def test_engine_config_exposes_every_stochastic_core_method() -> None:
    """The provider makes an explicit decision for each stochastic solver."""
    assert set(StochasticMethod) == {
        StochasticMethod.ADAPTIVE_TAU_LEAPING,
        StochasticMethod.DIRECT_SSA,
        StochasticMethod.REPLICATE_DIRECT_SSA,
        StochasticMethod.TAU_LEAPING,
        StochasticMethod.THINNING_SSA,
    }


def test_engine_config_round_trips_adaptive_tau_controls() -> None:
    """Adaptive tau production guards survive provider validation."""
    config = OpEngineEngineConfig(
        mode=ExecutionMode.STOCHASTIC,
        stochastic_method=StochasticMethod.ADAPTIVE_TAU_LEAPING,
        stochastic_max_steps=321,
        tau_leap_tolerance=0.05,
        tau_critical_threshold=7,
        tau_exact_fallback_multiplier=4.0,
        tau_max_retries=6,
    )

    assert config.stochastic_max_steps == 321
    assert config.tau_leap_tolerance == pytest.approx(0.05)
    assert config.tau_critical_threshold == 7
    assert config.tau_exact_fallback_multiplier == pytest.approx(4.0)
    assert config.tau_max_retries == 6


@pytest.mark.parametrize(
    "kwargs",
    [
        {"tau_leap_tolerance": 0.0},
        {"tau_leap_tolerance": 1.0},
        {"tau_critical_threshold": -1},
        {"tau_exact_fallback_multiplier": -1.0},
        {"tau_max_retries": -1},
    ],
)
def test_engine_config_rejects_invalid_adaptive_tau_controls(
    kwargs: dict[str, object],
) -> None:
    """Invalid adaptive stochastic safety controls fail at config load."""
    with pytest.raises(ValidationError):
        OpEngineEngineConfig(**kwargs)  # type: ignore[arg-type]


def test_adaptive_tau_rejects_fixed_tau_step_cap() -> None:
    """A fixed-step-only cap cannot silently change adaptive semantics."""
    with pytest.raises(ValidationError, match="fixed tau-leaping only"):
        OpEngineEngineConfig(
            mode=ExecutionMode.STOCHASTIC,
            stochastic_method=StochasticMethod.ADAPTIVE_TAU_LEAPING,
            tau_max_step=0.1,
        )


def test_hybrid_mode_requires_a_unique_jump_partition() -> None:
    """Hybrid execution cannot silently select no channels or duplicates."""
    with pytest.raises(ValidationError, match="requires at least one"):
        OpEngineEngineConfig(mode=ExecutionMode.HYBRID)
    with pytest.raises(ValidationError, match="must not contain duplicates"):
        OpEngineEngineConfig(
            mode=ExecutionMode.HYBRID,
            stochastic_reactions=("infect", "infect"),
        )


def test_stochastic_reaction_selection_is_hybrid_only() -> None:
    """A pure stochastic run always consumes the complete typed network."""
    with pytest.raises(ValidationError, match="hybrid mode only"):
        OpEngineEngineConfig(
            mode=ExecutionMode.STOCHASTIC,
            stochastic_reactions=("infect",),
        )


@pytest.mark.parametrize("method", list(SolverMethod))
def test_hybrid_mode_rejects_methods_requiring_the_full_jacobian(
    method: SolverMethod,
) -> None:
    """The full deterministic Jacobian is invalid after jump-drift subtraction."""
    if not method.is_implicit and not method.is_nonlinear:
        OpEngineEngineConfig(
            mode=ExecutionMode.HYBRID,
            method=method,
            stochastic_reactions=("infect",),
        )
        return
    with pytest.raises(ValidationError, match="cannot reuse the full-system Jacobian"):
        OpEngineEngineConfig(
            mode=ExecutionMode.HYBRID,
            method=method,
            stochastic_reactions=("infect",),
        )


@pytest.mark.parametrize("loop", ["auto", "scan", "unroll"])
def test_fixed_loop_config_roundtrip_and_core_forwarding(loop: str) -> None:
    """Declared provider controls survive serialization and reach the core."""
    settings = {
        "method": "rk4",
        "fixed_loop": loop,
        "fixed_scan_checkpoint": loop == "scan",
    }
    config = OpEngineEngineConfig.model_validate(settings)
    restored = OpEngineEngineConfig.model_validate_json(config.model_dump_json())
    assert restored == config
    run = restored.to_run_config()
    assert run.fixed_loop == loop
    assert run.fixed_checkpoint is (loop == "scan")
    assert restored.fixed_checkpoint is ReplayCheckpoint.NONE
    assert "fixed_loop" not in (restored.model_extra or {})


def test_fixed_loop_defaults_preserve_legacy_checkpoint_types() -> None:
    """An omitted selection and the DOPRI5 enum remain distinct core contracts."""
    config = OpEngineEngineConfig()
    assert OpEngineEngineConfig.model_validate_json(config.model_dump_json()) == config
    assert config.fixed_loop is None
    assert config.fixed_scan_checkpoint is False
    assert config.to_run_config().fixed_loop == "unroll"
    for policy in ReplayCheckpoint:
        checkpointed = OpEngineEngineConfig(method="dopri5", fixed_checkpoint=policy)
        assert checkpointed.fixed_checkpoint is policy
        assert checkpointed.to_run_config().fixed_checkpoint is False


@pytest.mark.parametrize(
    "settings",
    [
        {"fixed_loop": "typo"},
        {"fixed_loop": "scan", "adaptive": True},
        {"fixed_loop": "unroll", "adaptive": True},
        {"fixed_loop": "auto", "method": "implicit-euler", "adaptive": True},
        {"fixed_loop": "scan", "mode": "stochastic"},
        {"fixed_loop": "scan", "mode": "hybrid", "stochastic_reactions": ["jump"]},
        {"fixed_scan_checkpoint": True},
        {"fixed_loop": "auto", "fixed_scan_checkpoint": True},
        {"fixed_loop": "unroll", "fixed_scan_checkpoint": True},
        {"fixed_loop": "scan", "fixed_scan_checkpoint": "true"},
        {"fixed_loop": "scan", "fixed_scan_checkpoint": 1},
        {"method": "dopri5", "fixed_loop": "unroll", "fixed_checkpoint": "step"},
        {"method": "dopri5", "fixed_loop": "unroll", "fixed_checkpoint": "chunk"},
        {
            "method": "dopri5",
            "fixed_loop": "scan",
            "fixed_scan_checkpoint": True,
            "fixed_checkpoint": "step",
        },
    ],
)
def test_fixed_loop_rejects_unsupported_or_conflicting_controls(
    settings: dict[str, object],
) -> None:
    """Unused, mistyped or competing execution policies fail at configuration."""
    with pytest.raises(ValidationError):
        OpEngineEngineConfig.model_validate(settings)


def test_valid_settings_and_json_round_trip_do_not_warn() -> None:
    """Every field is a known setting, including after serialization."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", UnknownSettingWarning)
        config = OpEngineEngineConfig(method="rk4", fixed_max_step=0.25)
        OpEngineEngineConfig.model_validate_json(config.model_dump_json())
        OpEngineEngineConfig.model_validate(config.model_dump())


def test_misspelled_operator_stage_is_reported() -> None:
    """An operator under an unread stage name would silently be dropped."""
    with pytest.warns(UnknownSettingWarning, match=r"operators\.defualt.*'default'"):
        OpEngineEngineConfig(operators={"defualt": "sentinel"})


def test_engine_warns_about_settings_outside_config() -> None:
    """A solver setting beside ``config`` is reported; other extras are not."""
    with pytest.warns(UnknownSettingWarning) as caught:
        engine = OpEngineFlepimop2Engine.model_validate({
            "module": "flepimop2.engine.op_engine",
            "state_change": "flow",
            "method": "rk4",
            "project_note": "kept by the framework",
        })
    assert [str(w.message) for w in caught] == [
        "op_engine setting 'method' has no effect here; move it under 'config'"
    ]
    assert engine.config.method is SolverMethod.HEUN


@pytest.mark.parametrize("name", ["max_step", "max_dt"])
def test_step_size_names_suggest_step_size_settings(name: str) -> None:
    """The step-count limit `max_steps` is not what these names mean."""
    with pytest.warns(
        UnknownSettingWarning, match=r"mean 'dt_max' or 'fixed_max_step'\?"
    ):
        OpEngineEngineConfig(**{name: 0.1})


def test_forcing_union_does_not_repeat_the_warning() -> None:
    """Merging system forcing times revalidates only known settings."""

    class _System:
        @staticmethod
        def option(name: str, default: object) -> object:
            return (1.0, 2.0) if name == "forcing_breakpoints" else default

    with pytest.warns(UnknownSettingWarning):
        config = OpEngineEngineConfig(rtoll=1e-9, operators={"defualt": "x"})  # type: ignore[call-arg]
    with warnings.catch_warnings():
        warnings.simplefilter("error", UnknownSettingWarning)
        merged = _stochastic_forcing_config(_System(), config)  # type: ignore[arg-type]
    assert merged.forcing_breakpoints == (1.0, 2.0)
