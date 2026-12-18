"""R2 extensions: security-weighted equilibrium, robust/dual-constraint screening,
continuous-cap bisection refinement, and closed-form proposition verifiers.
"""

from __future__ import annotations

import math
from pathlib import Path
import sys
from time import perf_counter
from typing import Mapping, Sequence

ARTIFACT_DIR = Path(__file__).resolve().parents[2] / "artifact"
if str(ARTIFACT_DIR) not in sys.path:
    sys.path.insert(0, str(ARTIFACT_DIR))

from security_braess.metrics import paradox_penalty
from security_braess.model import Resource
from security_braess.multicommodity import (
    MCEquilibriumResult,
    MultiServiceModel,
    Request,
    _make_result,
    solve_multicommodity_equilibrium,
)
from security_braess.topology_sfc import (
    _gateway_caps,
    expected_attack_loss,
    gateway_share,
    worst_ddos_loss,
)

COARSE_GRID: tuple[float, ...] = (1.0, 0.75, 0.5, 0.35, 0.25, 0.15, 0.10, 0.0)


def with_request_demands(
    model: MultiServiceModel,
    demands: Sequence[float],
    *,
    min_demand: float = 1e-4,
) -> MultiServiceModel:
    """Return a copy of ``model`` with updated request demands and fixed capacities."""

    if len(demands) != len(model.requests):
        raise ValueError(
            f"expected {len(model.requests)} demands, got {len(demands)}"
        )
    updated = tuple(
        Request(
            name=req.name,
            demand=max(min_demand, float(val)),
            source=req.source,
            destination=req.destination,
        )
        for req, val in zip(model.requests, demands)
    )
    return MultiServiceModel(
        name=model.name,
        resources=model.resources,
        requests=updated,
        paths=model.paths,
        metadata=model.metadata,
    )


def scale_model_demands(
    model: MultiServiceModel,
    multipliers: float | Sequence[float],
    *,
    min_demand: float = 1e-4,
) -> MultiServiceModel:
    """Scale request demands while keeping deployed resource capacities fixed."""

    if isinstance(multipliers, (int, float)):
        scaled = [req.demand * float(multipliers) for req in model.requests]
    else:
        if len(multipliers) != len(model.requests):
            raise ValueError("multiplier length must match request count")
        scaled = [
            req.demand * float(mult)
            for req, mult in zip(model.requests, multipliers)
        ]
    return with_request_demands(model, scaled, min_demand=min_demand)


def solve_security_weighted_equilibrium(
    model: MultiServiceModel,
    path_caps: Mapping[str, float] | None = None,
    *,
    delta_s: float = 0.0,
    tolerance: float = 1e-5,
    max_iter: int = 20_000,
) -> dict[str, object]:
    """Solve Wardrop equilibrium under generalized cost ``c_p - lambda_s * sigma_p``.

    Gateway chains hold a security preference advantage ``delta_s >= 0`` over
    distributed chains. Shifting each ``distributed_ids_*`` resource's base
    delay by ``+delta_s`` keeps every resource delay nonnegative and preserves
    all pairwise path-cost differences. Flows are evaluated on the original
    physical ``model``.
    """

    if delta_s < 0:
        raise ValueError("delta_s must be non-negative")
    if delta_s == 0.0:
        phys = solve_multicommodity_equilibrium(
            model, path_caps=path_caps, tolerance=tolerance, max_iter=max_iter
        )
        aux_gap = phys.gap / max(1.0, phys.total_cost)
        aux_conv = phys.converged
    else:
        shifted_resources: dict[str, Resource] = {}
        for name, res in model.resources.items():
            if name.startswith("distributed_ids_"):
                shifted_resources[name] = Resource(
                    name=res.name,
                    base_delay=res.base_delay + delta_s,
                    slope=res.slope,
                    capacity=res.capacity,
                    risk=res.risk,
                    exposure=res.exposure,
                    kind=res.kind,
                )
            else:
                shifted_resources[name] = res
        aux_model = MultiServiceModel(
            name=f"{model.name}_sec_aux",
            resources=shifted_resources,
            requests=model.requests,
            paths=model.paths,
            metadata=model.metadata,
        )
        aux_res = solve_multicommodity_equilibrium(
            aux_model, path_caps=path_caps, tolerance=tolerance, max_iter=max_iter
        )
        aux_gap = aux_res.gap / max(1.0, aux_res.total_cost)
        aux_conv = aux_res.converged
        phys = _make_result(
            model,
            aux_res.flows,
            iterations=aux_res.iterations,
            converged=aux_res.converged,
            gap=aux_res.gap,
        )
    gw_share = gateway_share(model, phys)
    _, _, ddos = worst_ddos_loss(model, phys)
    return {
        "result": phys,
        "average_cost": phys.average_cost,
        "generalized_cost": phys.average_cost - delta_s * gw_share,
        "gateway_share": gw_share,
        "attack_loss": expected_attack_loss(model, phys),
        "ddos_loss": ddos,
        "relative_gap": aux_gap,
        "converged": aux_conv,
    }


def net_security_utility(
    gateway_share_val: float,
    attack_loss_val: float,
    baseline_attack_loss: float,
    *,
    delta_sigma: float = 1.0,
    weight_a: float = 0.25,
) -> dict[str, float]:
    """Compute gateway inspection coverage utility and net security utility."""

    cov = gateway_share_val * delta_sigma
    conc_pen = weight_a * (attack_loss_val - baseline_attack_loss)
    return {
        "coverage_utility": cov,
        "concentration_penalty": conc_pen,
        "net_security_utility": cov - conc_pen,
    }


def screen_robust_dual_constraint(
    baseline_models: Sequence[MultiServiceModel],
    expanded_models: Sequence[MultiServiceModel],
    *,
    tau: float = 0.02,
    max_attack_loss: float | None = None,
    delta_s: float = 0.0,
    grid: Sequence[float] = COARSE_GRID,
    refine_tol: float | None = None,
    tolerance: float = 1e-5,
    max_iter: int = 20_000,
    baseline_cache: Sequence[MCEquilibriumResult] | None = None,
) -> dict[str, object]:
    """Screen gateway caps across scenario set S under service and attack bounds.

    Evaluates each candidate cap ``kappa`` in descending order over ``grid`` and
    optionally refines the feasibility bracket ``[kappa_lo, kappa_hi]`` by
    bisection down to ``refine_tol``.
    """

    if len(baseline_models) != len(expanded_models) or not baseline_models:
        raise ValueError("baseline_models and expanded_models must share positive length")
    ordered_grid = tuple(sorted((float(g) for g in grid), reverse=True))
    start_t = perf_counter()
    solves = 0
    max_rel_gap = 0.0

    if baseline_cache is not None:
        baselines = list(baseline_cache)
        if len(baselines) != len(expanded_models):
            raise ValueError(
                f"baseline_cache length ({len(baselines)}) != expanded_models ({len(expanded_models)})"
            )
    else:
        baselines = []
        for bm in baseline_models:
            b = solve_multicommodity_equilibrium(bm, tolerance=tolerance, max_iter=max_iter)
            solves += 1
            max_rel_gap = max(max_rel_gap, b.gap / max(1.0, b.total_cost))
            baselines.append(b)

    def eval_cap(kappa: float) -> dict[str, object]:
        nonlocal solves, max_rel_gap
        penalties: list[float] = []
        losses: list[float] = []
        shares: list[float] = []
        costs: list[float] = []
        for b_res, em in zip(baselines, expanded_models):
            caps = _gateway_caps(em, kappa)
            out = solve_security_weighted_equilibrium(
                em, caps, delta_s=delta_s, tolerance=tolerance, max_iter=max_iter
            )
            solves += 1
            max_rel_gap = max(max_rel_gap, float(out["relative_gap"]))
            res: MCEquilibriumResult = out["result"]  # type: ignore[assignment]
            pen = paradox_penalty(b_res, res)
            loss = float(out["attack_loss"])
            penalties.append(pen)
            losses.append(loss)
            shares.append(float(out["gateway_share"]))
            costs.append(float(out["average_cost"]))
            if (
                not b_res.converged
                or not res.converged
                or pen > tau + 1e-9
                or (max_attack_loss is not None and loss > max_attack_loss + 1e-9)
            ):
                return {
                    "cap": kappa,
                    "feasible": False,
                    "worst_penalty": max(penalties),
                    "worst_attack_loss": max(losses),
                    "mean_gateway_share": sum(shares) / len(shares),
                    "mean_cost": sum(costs) / len(costs),
                }
        worst_pen = max(penalties)
        worst_loss = max(losses)
        return {
            "cap": kappa,
            "feasible": True,
            "worst_penalty": worst_pen,
            "worst_attack_loss": worst_loss,
            "mean_gateway_share": sum(shares) / len(shares),
            "mean_cost": sum(costs) / len(costs),
        }

    selected_eval: dict[str, object] | None = None
    infeasible_above: dict[str, object] | None = None
    grid_evals: list[dict[str, object]] = []

    for kappa in ordered_grid:
        ev = eval_cap(kappa)
        grid_evals.append(ev)
        if bool(ev["feasible"]):
            selected_eval = ev
            break
        infeasible_above = ev

    fallback = False
    if selected_eval is None:
        fallback = True
        selected_eval = grid_evals[-1]

    if (
        not fallback
        and refine_tol is not None
        and refine_tol > 0
        and infeasible_above is not None
    ):
        lo_ev = selected_eval
        hi = float(infeasible_above["cap"])
        lo = float(lo_ev["cap"])
        while hi - lo > refine_tol:
            mid = 0.5 * (lo + hi)
            mid_ev = eval_cap(mid)
            if bool(mid_ev["feasible"]):
                lo = mid
                lo_ev = mid_ev
            else:
                hi = mid
        selected_eval = lo_ev

    elapsed_ms = 1000.0 * (perf_counter() - start_t)
    return {
        "selected_cap": float(selected_eval["cap"]),
        "feasible": bool(selected_eval["feasible"]),
        "fallback": fallback,
        "worst_penalty": float(selected_eval["worst_penalty"]),
        "worst_attack_loss": float(selected_eval["worst_attack_loss"]),
        "mean_gateway_share": float(selected_eval["mean_gateway_share"]),
        "mean_cost": float(selected_eval["mean_cost"]),
        "solves": solves,
        "runtime_ms": elapsed_ms,
        "max_relative_gap": max_rel_gap,
    }


def closed_form_security_braess(
    c: float,
    alpha: float,
    eps: float,
    *,
    delta_s: float = 0.0,
    kappa: float = 1.0,
    tau: float = 0.02,
) -> dict[str, float]:
    """Closed-form solution for Proposition IV.5 (symmetric chains, demand D=1)."""

    c0 = c + 0.5 * alpha
    raw_s = 2.0 * (c - eps + delta_s) / alpha - 1.0
    s_eq = min(1.0, max(0.0, raw_s))
    realized = min(kappa, s_eq)
    j_kappa = c0 + realized * (eps - c + alpha) + 0.5 * alpha * realized * realized
    pen_kappa = (j_kappa - c0) / c0
    kappa_so = min(s_eq, max(0.0, (c - alpha - eps) / alpha))
    b_coef = eps - c + alpha
    disc = b_coef * b_coef + 2.0 * alpha * tau * c0
    kappa_plus = (-b_coef + math.sqrt(disc)) / alpha
    kappa_max = 1.0 if s_eq <= kappa_plus + 1e-12 else max(0.0, kappa_plus)
    return {
        "C0": c0,
        "s_eq": s_eq,
        "realized_share": realized,
        "J_kappa": j_kappa,
        "penalty_kappa": pen_kappa,
        "kappa_so": kappa_so,
        "kappa_plus": kappa_plus,
        "kappa_max": kappa_max,
    }


def closed_form_demand_kink(
    c: float,
    alpha: float,
    eps: float,
    *,
    kappa: float,
    delta: float,
    delta_s: float = 0.0,
) -> dict[str, float]:
    """Closed-form solution for Proposition IV.6 (fixed capacities, demand multiplier delta)."""

    c_adv = c - eps + delta_s
    delta_deter = max(0.0, 2.0 * c_adv / alpha)
    delta_bind = max(0.0, 2.0 * c_adv / (alpha * (1.0 + kappa)))
    j0 = c + 0.5 * alpha * delta
    raw_s = 2.0 * c_adv / (alpha * delta) - 1.0
    s_eq = min(1.0, max(0.0, raw_s))
    s_real = min(kappa, s_eq)
    j_k = j0 + s_real * (eps - c + alpha * delta) + 0.5 * alpha * delta * s_real * s_real
    return {
        "delta_bind": delta_bind,
        "delta_deter": delta_deter,
        "s_eq": s_eq,
        "s_real": s_real,
        "J0": j0,
        "J_kappa": j_k,
        "penalty": (j_k - j0) / j0,
    }
