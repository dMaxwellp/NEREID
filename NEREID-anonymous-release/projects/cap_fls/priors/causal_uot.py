"""Offline component-level causal unbalanced optimal transport."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping
import warnings

import numpy as np


@dataclass(frozen=True, slots=True)
class CausalUOTConfig:
    """Numerical and cost parameters for the frozen UOT solver."""

    reg: float = 0.06
    tau_source: float = 1.0
    tau_sink: float = 0.5
    area_exponent: float = 0.5
    min_node_mass: float = 1e-8
    min_delta_r: float = 1e-6
    max_delta_r: float | None = None
    max_abs_delta_theta: float | None = None
    theta_scale: float = 0.1
    radial_scale: float | None = None
    radial_target: float = 0.0
    lambda_theta: float = 1.0
    lambda_radial: float = 0.25
    lambda_evidence: float = 1.0
    confidence_weight: float = 0.5
    cost_quantile: float = 0.95
    illegal_cost_min: float = 20.0
    illegal_cost_margin: float = 5.0
    num_iter_max: int = 1000
    stop_threshold: float = 1e-7
    stabilization_threshold: float = 1e100
    illegal_mass_tolerance: float = 1e-6
    kkt_tolerance: float = 1e-4
    required_pot_version: str = "0.9.7"
    solver_method: str = "sinkhorn"

    def __post_init__(self) -> None:
        if self.reg <= 0.0:
            raise ValueError("reg must be positive")
        if not self.tau_source >= self.tau_sink > 0.0:
            raise ValueError("tau_source must be at least tau_sink, and both must be positive")
        if not 0.0 <= self.area_exponent <= 1.0:
            raise ValueError("area_exponent must lie in [0,1]")
        if self.min_node_mass <= 0.0 or self.min_delta_r < 0.0:
            raise ValueError("mass and radial thresholds must be nonnegative")
        if not 0.0 <= self.confidence_weight <= 1.0:
            raise ValueError("confidence_weight must lie in [0,1]")
        if not 0.0 < self.cost_quantile <= 1.0:
            raise ValueError("cost_quantile must lie in (0,1]")
        if self.theta_scale <= 0.0:
            raise ValueError("theta_scale must be positive")
        if self.radial_scale is not None and self.radial_scale <= 0.0:
            raise ValueError("radial_scale must be positive when specified")
        if self.max_delta_r is not None and self.max_delta_r <= self.min_delta_r:
            raise ValueError("max_delta_r must exceed min_delta_r")
        if self.max_abs_delta_theta is not None and self.max_abs_delta_theta <= 0.0:
            raise ValueError("max_abs_delta_theta must be positive when specified")
        if self.num_iter_max <= 0 or self.stop_threshold <= 0.0:
            raise ValueError("iteration and stopping parameters must be positive")
        if self.stabilization_threshold <= 0.0:
            raise ValueError("stabilization_threshold must be positive")
        if self.illegal_mass_tolerance < 0.0 or self.kkt_tolerance <= 0.0:
            raise ValueError("solver tolerances are invalid")
        if self.required_pot_version != "0.9.7":
            raise ValueError("the supported POT version is 0.9.7")
        if self.solver_method != "sinkhorn":
            raise ValueError("solver_method must be 'sinkhorn'")


@dataclass(frozen=True, slots=True)
class CUPTResult:
    """Causal UOT coupling and the arrays needed by the compact writer."""

    valid: bool
    status: str
    transport_plan: np.ndarray
    cost_matrix: np.ndarray
    legal_mask: np.ndarray
    source_mass: np.ndarray
    sink_mass: np.ndarray
    diagnostics: Mapping[str, Any]

    @property
    def plan(self) -> np.ndarray:
        return self.transport_plan

    def validate(self) -> None:
        plan = np.asarray(self.transport_plan)
        cost = np.asarray(self.cost_matrix)
        legal = np.asarray(self.legal_mask)
        source = np.asarray(self.source_mass)
        sink = np.asarray(self.sink_mass)
        expected = (source.size, sink.size)
        if plan.shape != expected or cost.shape != expected or legal.shape != expected:
            raise ValueError("CUPT matrix shapes do not match the marginal lengths")
        if legal.dtype != np.bool_:
            raise TypeError("legal_mask must have bool dtype")
        for name, value in (("plan", plan), ("cost", cost), ("source_mass", source), ("sink_mass", sink)):
            if not np.isfinite(value).all():
                raise ValueError(f"{name} contains a non-finite value")
        if np.any(plan < 0.0) or np.any(source < 0.0) or np.any(sink < 0.0):
            raise ValueError("transport and marginal masses must be nonnegative")
        if plan.size and np.any(plan[~legal] != 0.0):
            raise ValueError("transport_plan contains mass on an illegal edge")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return {
            "valid": self.valid,
            "status": self.status,
            "transport_plan": self.transport_plan,
            "cost_matrix": self.cost_matrix,
            "legal_mask": self.legal_mask,
            "source_mass": self.source_mass,
            "sink_mass": self.sink_mass,
            "diagnostics": dict(self.diagnostics),
        }


@dataclass(frozen=True, slots=True)
class _PreparedPrior:
    valid: bool
    invalid_reason: str
    source_masks: np.ndarray
    sink_masks: np.ndarray
    source_score: np.ndarray
    sink_score: np.ndarray
    candidate_edges: np.ndarray
    pair_score: np.ndarray
    offset: np.ndarray
    confidence: np.ndarray
    fan_mask: np.ndarray


def _as_numpy(value: Any, dtype: Any) -> np.ndarray:
    if hasattr(value, "detach") and callable(value.detach):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=dtype)


def _finite(name: str, value: np.ndarray) -> None:
    if not np.isfinite(value).all():
        raise ValueError(f"{name} contains a non-finite value")


def _prepare_prior(prior: Any) -> _PreparedPrior:
    validator = getattr(prior, "validate", None)
    if callable(validator):
        validator()

    fan = _as_numpy(getattr(prior, "fan_mask"), bool)
    if fan.ndim != 2:
        raise ValueError("fan_mask must have shape [H,W]")
    height, width = fan.shape

    sources = _as_numpy(getattr(prior, "source_masks"), bool)
    sinks = _as_numpy(getattr(prior, "sink_masks"), bool)
    if sources.shape == (0,):
        sources = np.zeros((0, height, width), dtype=bool)
    if sinks.shape == (0,):
        sinks = np.zeros((0, height, width), dtype=bool)
    if sources.ndim != 3 or sources.shape[1:] != fan.shape:
        raise ValueError("source_masks must have shape [Ns,H,W]")
    if sinks.ndim != 3 or sinks.shape[1:] != fan.shape:
        raise ValueError("sink_masks must have shape [Nt,H,W]")
    sources = np.ascontiguousarray(sources & fan[None])
    sinks = np.ascontiguousarray(sinks & fan[None])

    source_score = _as_numpy(getattr(prior, "source_score"), np.float64).reshape(-1)
    sink_score = _as_numpy(getattr(prior, "sink_score"), np.float64).reshape(-1)
    if source_score.shape != (sources.shape[0],) or sink_score.shape != (sinks.shape[0],):
        raise ValueError("component score lengths do not match component masks")
    _finite("source_score", source_score)
    _finite("sink_score", sink_score)
    if np.any(source_score < 0.0) or np.any(sink_score < 0.0):
        raise ValueError("component scores must be nonnegative")

    edges = _as_numpy(getattr(prior, "candidate_edges"), np.int64)
    if edges.size == 0:
        edges = np.zeros((0, 2), dtype=np.int64)
    if edges.ndim != 2 or edges.shape[1:] != (2,):
        raise ValueError("candidate_edges must have shape [E,2]")
    if edges.size and (
        np.any(edges[:, 0] < 0)
        or np.any(edges[:, 0] >= sources.shape[0])
        or np.any(edges[:, 1] < 0)
        or np.any(edges[:, 1] >= sinks.shape[0])
    ):
        raise ValueError("candidate_edges contains an out-of-range index")

    pair_score = _as_numpy(getattr(prior, "pair_score"), np.float64).reshape(-1)
    confidence = _as_numpy(getattr(prior, "confidence"), np.float64).reshape(-1)
    offset = _as_numpy(getattr(prior, "offset"), np.float64)
    if offset.size == 0:
        offset = np.zeros((0, 2), dtype=np.float64)
    edge_count = edges.shape[0]
    if pair_score.shape != (edge_count,) or confidence.shape != (edge_count,):
        raise ValueError("edge score lengths do not match candidate_edges")
    if offset.shape != (edge_count, 2):
        raise ValueError("offset must have shape [E,2]")
    _finite("pair_score", pair_score)
    _finite("confidence", confidence)
    _finite("offset", offset)
    if np.any(pair_score < 0.0) or np.any((confidence < 0.0) | (confidence > 1.0)):
        raise ValueError("edge scores are outside their supported ranges")

    return _PreparedPrior(
        valid=bool(getattr(prior, "valid", True)),
        invalid_reason=str(getattr(prior, "invalid_reason", "") or ""),
        source_masks=sources,
        sink_masks=sinks,
        source_score=source_score,
        sink_score=sink_score,
        candidate_edges=np.ascontiguousarray(edges),
        pair_score=pair_score,
        offset=offset,
        confidence=confidence,
        fan_mask=np.ascontiguousarray(fan),
    )


def _score_to_unit_interval(values: np.ndarray) -> np.ndarray:
    if values.size == 0:
        return np.zeros(0, dtype=np.float64)
    if np.all((values >= 0.0) & (values <= 1.0)):
        return np.clip(values, 0.0, 1.0)
    low, high = np.quantile(values, [0.05, 0.95])
    if high <= low + 1e-12:
        return np.full(values.shape, 0.5, dtype=np.float64)
    return np.clip((values - low) / (high - low), 0.0, 1.0)


def _mask_areas(masks: np.ndarray) -> np.ndarray:
    if masks.shape[0] == 0:
        return np.zeros(0, dtype=np.float64)
    return masks.reshape(masks.shape[0], -1).sum(axis=1).astype(np.float64)


def _component_masses(
    prior: _PreparedPrior, config: CausalUOTConfig
) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
    source_raw = prior.source_score * np.power(_mask_areas(prior.source_masks), config.area_exponent)
    sink_raw = prior.sink_score * np.power(_mask_areas(prior.sink_masks), config.area_exponent)
    source_raw[source_raw < config.min_node_mass] = 0.0
    sink_raw[sink_raw < config.min_node_mass] = 0.0
    source_total = float(source_raw.sum())
    sink_total = float(sink_raw.sum())
    scale = max(source_total, sink_total, np.finfo(np.float64).eps)
    source_mass = source_raw / scale
    sink_mass = sink_raw / scale
    return source_mass, sink_mass, {
        "source_raw_total": source_total,
        "sink_raw_total": sink_total,
        "common_mass_scale": scale,
        "source_scaled_total": float(source_mass.sum()),
        "sink_scaled_total": float(sink_mass.sum()),
    }


def _build_costs(
    prior: _PreparedPrior, config: CausalUOTConfig
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    source_count = prior.source_masks.shape[0]
    sink_count = prior.sink_masks.shape[0]
    legal = np.zeros((source_count, sink_count), dtype=bool)
    dense_raw = np.full((source_count, sink_count), np.inf, dtype=np.float64)
    edge_count = prior.candidate_edges.shape[0]
    if edge_count == 0 or source_count == 0 or sink_count == 0:
        illegal_cost = float(config.illegal_cost_min)
        return np.full((source_count, sink_count), illegal_cost), legal, {
            "candidate_edge_count": int(edge_count),
            "legal_edge_count": 0,
            "illegal_cost": illegal_cost,
        }

    pair_unit = _score_to_unit_interval(prior.pair_score)
    evidence = (
        (1.0 - config.confidence_weight) * pair_unit
        + config.confidence_weight * np.clip(prior.confidence, 0.0, 1.0)
    )
    delta_theta = prior.offset[:, 0]
    delta_r = prior.offset[:, 1]
    source_area = _mask_areas(prior.source_masks)
    sink_area = _mask_areas(prior.sink_masks)
    geometric = delta_r > config.min_delta_r
    if config.max_delta_r is not None:
        geometric &= delta_r <= config.max_delta_r
    if config.max_abs_delta_theta is not None:
        geometric &= np.abs(delta_theta) <= config.max_abs_delta_theta
    geometric &= source_area[prior.candidate_edges[:, 0]] > 0.0
    geometric &= sink_area[prior.candidate_edges[:, 1]] > 0.0

    positive_r = delta_r[geometric]
    if config.radial_scale is not None:
        radial_scale = float(config.radial_scale)
    elif positive_r.size:
        radial_scale = max(float(np.quantile(positive_r, config.cost_quantile)), 1e-6)
    else:
        radial_scale = 1.0
    edge_cost = (
        config.lambda_theta * np.square(delta_theta / config.theta_scale)
        + config.lambda_radial * np.square((delta_r - config.radial_target) / radial_scale)
        + config.lambda_evidence * (1.0 - evidence)
    )

    duplicate_count = 0
    for edge_index, (source_index, sink_index) in enumerate(prior.candidate_edges):
        if not geometric[edge_index]:
            continue
        i, j = int(source_index), int(sink_index)
        candidate = float(edge_cost[edge_index])
        if legal[i, j]:
            duplicate_count += 1
        if not legal[i, j] or candidate < dense_raw[i, j]:
            legal[i, j] = True
            dense_raw[i, j] = candidate

    if np.any(legal):
        raw_legal = dense_raw[legal]
        scale = max(float(np.quantile(raw_legal, config.cost_quantile)), 1e-6)
        scaled = raw_legal / scale
        illegal_cost = max(float(np.max(scaled)) + config.illegal_cost_margin, config.illegal_cost_min)
        cost = np.full((source_count, sink_count), illegal_cost, dtype=np.float64)
        cost[legal] = scaled
    else:
        scale = 1.0
        illegal_cost = float(config.illegal_cost_min)
        cost = np.full((source_count, sink_count), illegal_cost, dtype=np.float64)
    return cost, legal, {
        "candidate_edge_count": int(edge_count),
        "causal_edge_count": int(np.count_nonzero(geometric)),
        "legal_edge_count": int(np.count_nonzero(legal)),
        "duplicate_edge_count": int(duplicate_count),
        "radial_cost_scale": radial_scale,
        "cost_quantile_scale": scale,
        "illegal_cost": illegal_cost,
    }


def _require_pot(required_version: str):
    try:
        import ot
    except ImportError as exc:
        raise RuntimeError("POT 0.9.7 is required for causal UOT") from exc
    actual = str(getattr(ot, "__version__", "unknown"))
    if actual != required_version:
        raise RuntimeError(f"causal UOT requires POT {required_version}, found {actual}")
    return ot


def _active_connected_support(
    source_mass: np.ndarray,
    sink_mass: np.ndarray,
    legal: np.ndarray,
    minimum_mass: float,
) -> tuple[np.ndarray, np.ndarray]:
    source_active = source_mass >= minimum_mass
    sink_active = sink_mass >= minimum_mass
    while np.any(source_active) and np.any(sink_active):
        active_edges = legal & source_active[:, None] & sink_active[None]
        next_source = source_active & np.any(active_edges, axis=1)
        next_sink = sink_active & np.any(active_edges, axis=0)
        if np.array_equal(next_source, source_active) and np.array_equal(next_sink, sink_active):
            break
        source_active, sink_active = next_source, next_sink
    return np.flatnonzero(source_active), np.flatnonzero(sink_active)


def _generalized_kl(value: np.ndarray, reference: np.ndarray) -> float:
    if np.any(reference <= 0.0):
        raise FloatingPointError("generalized KL reference must be positive")
    positive = value > 0.0
    terms = reference - value
    terms = terms.astype(np.float64, copy=True)
    terms[positive] += value[positive] * np.log(value[positive] / reference[positive])
    return float(terms.sum())


def _solver_log_summary(log: Any) -> dict[str, Any]:
    if not isinstance(log, Mapping):
        return {"type": type(log).__name__}
    result: dict[str, Any] = {}
    for key, value in log.items():
        if key in {"logu", "logv", "u", "v"}:
            continue
        if isinstance(value, (list, tuple, np.ndarray)):
            array = np.asarray(value)
            if array.size:
                last = array.reshape(-1)[-1]
                result[f"{key}_last"] = last.item() if isinstance(last, np.generic) else last
                result[f"{key}_count"] = int(array.size)
        elif isinstance(value, np.generic):
            result[str(key)] = value.item()
        elif value is None or isinstance(value, (str, int, float, bool)):
            result[str(key)] = value
    return result


def _solve_transport(
    source_mass: np.ndarray,
    sink_mass: np.ndarray,
    cost: np.ndarray,
    legal: np.ndarray,
    config: CausalUOTConfig,
) -> tuple[np.ndarray, dict[str, Any]]:
    plan = np.zeros(cost.shape, dtype=np.float64)
    initial_sources = int(np.count_nonzero(source_mass >= config.min_node_mass))
    initial_sinks = int(np.count_nonzero(sink_mass >= config.min_node_mass))
    active_sources, active_sinks = _active_connected_support(
        source_mass, sink_mass, legal, config.min_node_mass
    )
    if active_sources.size == 0 or active_sinks.size == 0:
        return plan, {
            "solver_called": False,
            "solver_reason": "empty_or_isolated_active_marginal",
            "initially_active_source_count": initial_sources,
            "initially_active_sink_count": initial_sinks,
        }

    sub_legal = legal[np.ix_(active_sources, active_sinks)]
    if not np.any(sub_legal):
        return plan, {"solver_called": False, "solver_reason": "no_legal_edges"}

    ot = _require_pot(config.required_pot_version)
    sub_cost = cost[np.ix_(active_sources, active_sinks)].astype(np.float64, copy=False)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        sub_plan, solver_log = ot.unbalanced.sinkhorn_unbalanced(
            source_mass[active_sources].astype(np.float64, copy=False),
            sink_mass[active_sinks].astype(np.float64, copy=False),
            sub_cost,
            reg=float(config.reg),
            reg_m=(float(config.tau_source), float(config.tau_sink)),
            method=config.solver_method,
            reg_type="kl",
            numItermax=int(config.num_iter_max),
            stopThr=float(config.stop_threshold),
            tau=float(config.stabilization_threshold),
            log=True,
        )
    solver_warnings = [str(item.message) for item in caught]
    if solver_warnings:
        raise RuntimeError("POT emitted a numerical warning: " + " | ".join(solver_warnings))

    sub_plan = np.asarray(sub_plan, dtype=np.float64)
    if sub_plan.shape != sub_cost.shape or not np.isfinite(sub_plan).all():
        raise FloatingPointError("POT returned an invalid transport plan")
    if np.min(sub_plan, initial=0.0) < -1e-12:
        raise FloatingPointError("POT returned negative transport mass")
    sub_plan = np.maximum(sub_plan, 0.0)

    error_history = np.asarray(solver_log.get("err", []), dtype=np.float64).reshape(-1)
    error_limit = max(float(config.stop_threshold) * 10.0, 1e-6)
    if (
        error_history.size == 0
        or not np.isfinite(error_history).all()
        or float(error_history[-1]) > error_limit
    ):
        last = float(error_history[-1]) if error_history.size else None
        raise RuntimeError(f"POT convergence trace is invalid: last_err={last}, limit={error_limit}")

    active_source_mass = source_mass[active_sources]
    active_sink_mass = sink_mass[active_sinks]
    row_mass = sub_plan.sum(axis=1)
    column_mass = sub_plan.sum(axis=0)
    legal_plan = sub_plan[sub_legal]
    if np.any(row_mass <= 0.0) or np.any(column_mass <= 0.0) or np.any(legal_plan <= 0.0):
        raise FloatingPointError("POT underflowed an active component or legal edge")

    reference = np.outer(active_source_mass, active_sink_mass)
    row_term = np.repeat(
        np.log(row_mass / active_source_mass), sub_plan.shape[1]
    ).reshape(sub_plan.shape)
    column_term = np.tile(
        np.log(column_mass / active_sink_mass), (sub_plan.shape[0], 1)
    )
    kkt = (
        sub_cost[sub_legal]
        + config.reg * np.log(legal_plan / reference[sub_legal])
        + config.tau_source * row_term[sub_legal]
        + config.tau_sink * column_term[sub_legal]
    )
    max_residual = float(np.max(np.abs(kkt), initial=0.0))
    if not np.isfinite(max_residual) or max_residual > config.kkt_tolerance:
        raise RuntimeError(
            f"POT solution failed the KKT check: {max_residual:.3e} > {config.kkt_tolerance:.3e}"
        )

    total_before_projection = float(sub_plan.sum())
    illegal_mass = float(sub_plan[~sub_legal].sum())
    illegal_ratio = illegal_mass / max(total_before_projection, np.finfo(np.float64).eps)
    if illegal_ratio >= config.illegal_mass_tolerance:
        raise RuntimeError(
            f"illegal transport ratio {illegal_ratio:.3e} exceeds {config.illegal_mass_tolerance:.3e}"
        )
    sub_plan[~sub_legal] = 0.0
    plan[np.ix_(active_sources, active_sinks)] = sub_plan

    linear_cost = float(np.sum(sub_plan * sub_cost))
    objective = (
        linear_cost
        + config.reg * _generalized_kl(sub_plan, reference)
        + config.tau_source * _generalized_kl(sub_plan.sum(axis=1), active_source_mass)
        + config.tau_sink * _generalized_kl(sub_plan.sum(axis=0), active_sink_mass)
    )
    return plan, {
        "solver_called": True,
        "solver_method": config.solver_method,
        "pot_version": str(ot.__version__),
        "active_source_count": int(active_sources.size),
        "active_sink_count": int(active_sinks.size),
        "pre_projection_transport_mass": total_before_projection,
        "illegal_mass_ratio_before_projection": illegal_ratio,
        "convergence_error_last": float(error_history[-1]),
        "max_legal_kkt_residual": max_residual,
        "linear_cost": linear_cost,
        "generalized_kl_objective": float(objective),
        "solver_log": _solver_log_summary(solver_log),
    }


def _status(
    prior: _PreparedPrior,
    legal: np.ndarray,
    source_mass: np.ndarray,
    sink_mass: np.ndarray,
) -> str:
    if not prior.valid:
        return "invalid_prior"
    if not np.any(source_mass > 0.0) and not np.any(sink_mass > 0.0):
        return "empty_both"
    if not np.any(source_mass > 0.0):
        return "empty_source"
    if not np.any(sink_mass > 0.0):
        return "empty_sink"
    if not np.any(legal):
        return "no_legal_edges"
    return "ok"


def solve_causal_uot(
    prior: Any, config: CausalUOTConfig | None = None
) -> CUPTResult:
    """Solve the frozen causal UOT objective for one component prior."""

    resolved = CausalUOTConfig() if config is None else config
    prepared = _prepare_prior(prior)
    source_mass, sink_mass, mass_info = _component_masses(prepared, resolved)
    cost, legal, cost_info = _build_costs(prepared, resolved)
    if prepared.valid:
        plan, solver_info = _solve_transport(source_mass, sink_mass, cost, legal, resolved)
    else:
        plan = np.zeros(cost.shape, dtype=np.float64)
        solver_info = {
            "solver_called": False,
            "solver_reason": "invalid_prior",
            "invalid_reason": prepared.invalid_reason,
        }
    result = CUPTResult(
        valid=prepared.valid,
        status=_status(prepared, legal, source_mass, sink_mass),
        transport_plan=np.ascontiguousarray(plan, dtype=np.float64),
        cost_matrix=np.ascontiguousarray(cost, dtype=np.float64),
        legal_mask=np.ascontiguousarray(legal, dtype=bool),
        source_mass=np.ascontiguousarray(source_mass, dtype=np.float64),
        sink_mass=np.ascontiguousarray(sink_mass, dtype=np.float64),
        diagnostics={**mass_info, **cost_info, **solver_info},
    )
    result.validate()
    return result


__all__ = ["CausalUOTConfig", "CUPTResult", "solve_causal_uot"]
