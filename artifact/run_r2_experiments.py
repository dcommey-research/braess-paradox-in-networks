"""Run all R2 analytical, dynamic-traffic, and robustness experiments."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from pathlib import Path
from random import Random
import sys
from time import perf_counter
import numpy as np
from scipy.optimize import minimize

R2_ART = Path(__file__).resolve().parent
REPO_ART = R2_ART
EMULATION_PRED = (
    R2_ART.parent / "emulation/results/braessian-prediction/prediction.json"
)
OUT = R2_ART / "r2_results"
OUT.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(R2_ART))
sys.path.insert(0, str(REPO_ART))

from r2_extensions import (
    COARSE_GRID,
    net_security_utility,
    scale_model_demands,
    screen_robust_dual_constraint,
    solve_security_weighted_equilibrium,
    with_request_demands,
)
from security_braess.metrics import paradox_penalty
from security_braess.multicommodity import solve_multicommodity_equilibrium
from security_braess.topology import all_topologies, nsfnet
from security_braess.topology_sfc import (
    _gateway_caps,
    build_topology_sfc_model,
    expected_attack_loss,
    gateway_share,
    worst_ddos_loss,
)

TOPO_LABELS = {
    "fat_tree_k4": "Fat-tree",
    "nsfnet": "NSFNET",
    "geant": "GEANT",
    "edge_fog": "Edge/fog",
}


def write_csv(name: str, rows: list[dict[str, object]]) -> None:
    path = OUT / name
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def assert_gap(res, label: str, max_rel: float = 1.01e-5) -> float:
    rel = res.gap / max(1.0, res.total_cost)
    if not res.converged or rel > max_rel:
        raise RuntimeError(f"FW convergence check failed for {label}: conv={res.converged}, rel_gap={rel}")
    return rel


def run_2a_security_preference() -> list[dict[str, object]]:
    """2A: Security-preference-driven Braess expansion (lambda_s > 0)."""
    topo = nsfnet()
    rows: list[dict[str, object]] = []
    for bg in (0.04, 0.24, 0.50, 0.65):
        bm = build_topology_sfc_model(topo, include_gateway=False, gateway_delay=bg)
        em = build_topology_sfc_model(topo, include_gateway=True, gateway_delay=bg)
        b_res = solve_multicommodity_equilibrium(bm, tolerance=1e-5, max_iter=20000)
        assert_gap(b_res, f"2A_base_{bg}")
        b_loss = expected_attack_loss(bm, b_res)
        for ds in (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6):
            naive = solve_security_weighted_equilibrium(
                em, delta_s=ds, tolerance=1e-5, max_iter=20000
            )
            if not naive["converged"] or float(naive["relative_gap"]) > 1.01e-5:
                raise RuntimeError(f"2A naive failed bg={bg}, ds={ds}")
            phys_pen = (float(naive["average_cost"]) - b_res.average_cost) / b_res.average_cost
            gen_pen = (float(naive["generalized_cost"]) - b_res.average_cost) / b_res.average_cost
            scr = screen_robust_dual_constraint(
                [bm], [em], tau=0.02, delta_s=ds, baseline_cache=[b_res]
            )
            rows.append({
                "topology": "nsfnet",
                "gateway_delay": bg,
                "delta_s": ds,
                "baseline_cost": b_res.average_cost,
                "baseline_attack_loss": b_loss,
                "naive_gateway_share": float(naive["gateway_share"]),
                "naive_physical_cost": float(naive["average_cost"]),
                "naive_generalized_cost": float(naive["generalized_cost"]),
                "naive_physical_penalty": phys_pen,
                "naive_generalized_penalty": gen_pen,
                "naive_attack_loss": float(naive["attack_loss"]),
                "naive_ddos_loss": float(naive["ddos_loss"]),
                "screened_cap": scr["selected_cap"],
                "screened_penalty": scr["worst_penalty"],
                "screened_gateway_share": scr["mean_gateway_share"],
                "screened_attack_loss": scr["worst_attack_loss"],
                "max_rel_gap": max(float(naive["relative_gap"]), float(scr["max_relative_gap"])),
            })
    write_csv("security_preference_sweep.csv", rows)
    return rows


def run_2b_interior_and_pareto() -> dict[str, object]:
    """2B: Interior-regime latency gain, MC audit, dual-constraint Pareto, and risk invariance."""
    # 1) Monte Carlo interior-improvement check across all 715 Braessian instances
    mc_csv = REPO_ART / "original_results/monte_carlo_instances.csv"
    with mc_csv.open() as f:
        mc_rows = list(csv.DictReader(f))
    converged = [
        r for r in mc_rows
        if all(r[k] == "True" for k in ("baseline_converged", "naive_converged", "aware_converged"))
    ]
    braess = [r for r in converged if r["paradox"] == "True"]
    aware_neg = [r for r in braess if float(r["aware_penalty"]) < -1e-6]

    # Reconstruct exact MC RNG sequence so per-request demand vectors match seed 20260711
    rng = Random(20260711)
    topos = all_topologies()
    mc_demands_by_id: dict[int, tuple[float, ...]] = {}
    for idx in range(1000):
        topo = topos[idx % len(topos)]
        req_cnt = rng.randint(4, min(30, max(8, len(topo.nodes))))
        dems = tuple(rng.uniform(0.45, 1.8) for _ in range(req_cnt))
        # consume the exact 11 remaining RNG calls in robustness.py
        for _ in range(6):
            rng.uniform(0, 1)
        rng.randrange(max(1, len(topo.central_nodes())))
        rng.randrange(max(1, len(topo.central_nodes())))
        for _ in range(4):
            rng.uniform(0, 1)
        mc_demands_by_id[idx] = dems

    topo_map = {t.name: t for t in topos}
    interior_improvers = 0
    best_improv_pcts: list[float] = []
    for r in braess:
        iid = int(r["instance"])
        dems = mc_demands_by_id[iid]
        assert abs(sum(dems) - float(r["total_demand"])) < 1e-6
        topo = topo_map[r["topology"]]
        params = dict(
            request_count=int(r["requests"]),
            demands=dems,
            gateway_delay=float(r["gateway_delay"]),
            gateway_slope=float(r["gateway_slope"]),
            gateway_capacity_factor=float(r["gateway_capacity_factor"]),
            shared_slope_factor=float(r["shared_slope_factor"]),
            gateway_risk=float(r["gateway_risk"]),
            gateway_exposure=float(r["gateway_exposure"]),
            gateway_site_index=int(r["gateway_site_index"]),
            vnf_site_offset=int(r["vnf_site_offset"]),
            distributed_delay=float(r["distributed_delay"]),
            link_delay_factor=float(r["link_delay_factor"]),
            link_slope_factor=float(r["link_slope_factor"]),
            link_capacity_factor=float(r["link_capacity_factor"]),
        )
        bm = build_topology_sfc_model(topo, include_gateway=False, **params)
        em = build_topology_sfc_model(topo, include_gateway=True, **params)
        b_res = solve_multicommodity_equilibrium(bm, tolerance=2e-5)
        best_p = 0.0
        for g in (0.10, 0.15, 0.25, 0.35, 0.50, 0.75):
            c_res = solve_multicommodity_equilibrium(em, _gateway_caps(em, g), tolerance=2e-5)
            best_p = min(best_p, paradox_penalty(b_res, c_res))
        if best_p < -1e-6:
            interior_improvers += 1
            best_improv_pcts.append(-100.0 * best_p)

    mc_audit = {
        "converged": len(converged),
        "braessian": len(braess),
        "aware_cap_strictly_below_baseline": len(aware_neg),
        "any_grid_cap_strictly_below_baseline": interior_improvers,
        "any_grid_cap_strictly_below_baseline_pct": 100.0 * interior_improvers / len(braess),
        "mean_best_latency_reduction_pct": sum(best_improv_pcts) / len(best_improv_pcts) if best_improv_pcts else 0.0,
        "max_best_latency_reduction_pct": max(best_improv_pcts) if best_improv_pcts else 0.0,
    }
    (OUT / "mc_interior_audit.json").write_text(json.dumps(mc_audit, indent=2) + "\n")

    # 2) Interior-regime topology comparison (distributed_delay = 1.25 -> eps=0.04 < c-alpha=0.25)
    interior_rows: list[dict[str, object]] = []
    for topo in topos:
        bm = build_topology_sfc_model(topo, include_gateway=False, distributed_delay=1.25)
        em = build_topology_sfc_model(topo, include_gateway=True, distributed_delay=1.25)
        b_res = solve_multicommodity_equilibrium(bm, tolerance=1e-5, max_iter=20000)
        n_res = solve_multicommodity_equilibrium(em, tolerance=1e-5, max_iter=20000)
        assert_gap(b_res, f"int_b_{topo.name}")
        assert_gap(n_res, f"int_n_{topo.name}")
        best_cap, best_pen = 0.0, 0.0
        for g in COARSE_GRID:
            c_res = solve_multicommodity_equilibrium(em, _gateway_caps(em, g), tolerance=1e-5, max_iter=20000)
            p = paradox_penalty(b_res, c_res)
            if p < best_pen:
                best_pen, best_cap = p, g
        scr = screen_robust_dual_constraint([bm], [em], tau=0.02, baseline_cache=[b_res])
        interior_rows.append({
            "topology": topo.name,
            "baseline_cost": b_res.average_cost,
            "naive_penalty": paradox_penalty(b_res, n_res),
            "best_cap": best_cap,
            "best_penalty": best_pen,
            "screened_cap": scr["selected_cap"],
            "screened_penalty": scr["worst_penalty"],
            "screened_share": scr["mean_gateway_share"],
        })
    write_csv("interior_regime_topologies.csv", interior_rows)

    # 3) Dual-constraint Pareto curve & net security utility on all 4 default topologies
    pareto_rows: list[dict[str, object]] = []
    dual_rows: list[dict[str, object]] = []
    for topo in topos:
        bm = build_topology_sfc_model(topo, include_gateway=False)
        em = build_topology_sfc_model(topo, include_gateway=True)
        b_res = solve_multicommodity_equilibrium(bm, tolerance=1e-5, max_iter=20000)
        b_loss = expected_attack_loss(bm, b_res)
        n_res = solve_multicommodity_equilibrium(em, tolerance=1e-5, max_iter=20000)
        n_loss = expected_attack_loss(em, n_res)
        for g in reversed(COARSE_GRID):
            res = solve_multicommodity_equilibrium(em, _gateway_caps(em, g), tolerance=1e-5, max_iter=20000)
            assert_gap(res, f"pareto_{topo.name}_{g}")
            sh = gateway_share(em, res)
            al = expected_attack_loss(em, res)
            _, _, ddos = worst_ddos_loss(em, res)
            u_mid = net_security_utility(sh, al, b_loss, delta_sigma=1.0, weight_a=0.5)
            u_strict = net_security_utility(sh, al, b_loss, delta_sigma=1.0, weight_a=1.0)
            pareto_rows.append({
                "topology": topo.name,
                "cap": g,
                "gateway_share": sh,
                "average_cost": res.average_cost,
                "penalty": paradox_penalty(b_res, res),
                "attack_loss": al,
                "attack_loss_reduction_vs_naive": (n_loss - al) / n_loss if n_loss > 0 else 0.0,
                "ddos_loss": ddos,
                "u_sec_w05": u_mid["net_security_utility"],
                "u_sec_w10": u_strict["net_security_utility"],
            })
        for amax in (None, 1.0, 0.50, 0.35, 0.20):
            scr = screen_robust_dual_constraint(
                [bm], [em], tau=0.02, max_attack_loss=amax, baseline_cache=[b_res]
            )
            dual_rows.append({
                "topology": topo.name,
                "max_attack_loss_bound": "none" if amax is None else amax,
                "selected_cap": scr["selected_cap"],
                "penalty": scr["worst_penalty"],
                "attack_loss": scr["worst_attack_loss"],
                "gateway_share": scr["mean_gateway_share"],
            })
    write_csv("dual_constraint_pareto.csv", pareto_rows)
    write_csv("dual_constraint_selections.csv", dual_rows)

    # 4) Risk/exposure scale invariance on NSFNET (R1.1)
    topo_n = nsfnet()
    risk_rows: list[dict[str, object]] = []
    for scale in (0.25, 0.5, 1.0, 2.0, 4.0):
        bm = build_topology_sfc_model(topo_n, include_gateway=False, gateway_risk=0.42 * scale, gateway_exposure=2.4)
        em = build_topology_sfc_model(topo_n, include_gateway=True, gateway_risk=0.42 * scale, gateway_exposure=2.4)
        b_res = solve_multicommodity_equilibrium(bm, tolerance=1e-5, max_iter=20000)
        scr = screen_robust_dual_constraint([bm], [em], tau=0.02, baseline_cache=[b_res])
        cap50 = solve_multicommodity_equilibrium(em, _gateway_caps(em, 0.50), tolerance=1e-5, max_iter=20000)
        naive = solve_multicommodity_equilibrium(em, tolerance=1e-5, max_iter=20000)
        a_b = expected_attack_loss(bm, b_res)
        a_scr = float(scr["worst_attack_loss"])
        a_50 = expected_attack_loss(em, cap50)
        a_n = expected_attack_loss(em, naive)
        assert a_b <= a_scr <= a_50 <= a_n
        risk_rows.append({
            "risk_scale": scale,
            "A_baseline": a_b,
            "A_screened": a_scr,
            "A_cap50": a_50,
            "A_naive": a_n,
            "order_preserved": a_b <= a_scr <= a_50 <= a_n,
        })
    write_csv("risk_scale_invariance.csv", risk_rows)

    return {"mc_audit": mc_audit, "interior_topologies": interior_rows}


def run_2c_bisection() -> list[dict[str, object]]:
    """2C: Coarse grid vs coarse+bisection (tol=1e-3) vs fine 0.01 grid."""
    rows: list[dict[str, object]] = []
    fine_grid = tuple(n / 100.0 for n in range(101))
    for topo in all_topologies():
        bm = build_topology_sfc_model(topo, include_gateway=False)
        em = build_topology_sfc_model(topo, include_gateway=True)
        b_res = solve_multicommodity_equilibrium(bm, tolerance=1e-5, max_iter=20000)
        assert_gap(b_res, f"2C_base_{topo.name}")
        for tau in (0.01, 0.02, 0.05):
            c_res = screen_robust_dual_constraint(
                [bm], [em], tau=tau, grid=COARSE_GRID, refine_tol=None, baseline_cache=[b_res]
            )
            b_ref = screen_robust_dual_constraint(
                [bm], [em], tau=tau, grid=COARSE_GRID, refine_tol=1e-3, baseline_cache=[b_res]
            )
            f_res = screen_robust_dual_constraint(
                [bm], [em], tau=tau, grid=fine_grid, refine_tol=None, baseline_cache=[b_res]
            )
            for label, d in (("coarse", c_res), ("bisect_1e-3", b_ref), ("fine_0.01", f_res)):
                rows.append({
                    "topology": topo.name,
                    "tau": tau,
                    "method": label,
                    "selected_cap": d["selected_cap"],
                    "gateway_share": d["mean_gateway_share"],
                    "penalty": d["worst_penalty"],
                    "slack": tau - float(d["worst_penalty"]),
                    "solves": d["solves"],
                    "runtime_ms": d["runtime_ms"],
                    "max_rel_gap": d["max_relative_gap"],
                })
    write_csv("bisection_comparison.csv", rows)
    return rows


def _solve_emulation_equilibrium(pred: dict[str, object], total: float, cap: float) -> dict[str, float]:
    fit = pred["fit"]  # type: ignore[index]
    s, k, mu = float(fit["s_ms"]), float(fit["k_ms"]), float(fit["mu_per_s"])
    oh = [float(v) for v in pred["overhead_ms"]]  # type: ignore[index]
    eligible = 3 if cap > 0 else 2
    probe = 20.0 / eligible

    def w(x: float) -> float:
        return s + k * (x / mu) / (1.0 - x / mu)

    def wint(x: float) -> float:
        return s * x + k * (-x - mu * math.log(1.0 - x / mu))

    def loads(x: Sequence[float]) -> tuple[float, float]:
        add_p = probe * (1 + (eligible == 3))
        return float(x[0] + x[2] + add_p), float(x[1] + x[2] + add_p)

    def pot(x: Sequence[float]) -> float:
        a, b = loads(x)
        if a >= mu - 1e-6 or b >= mu - 1e-6:
            return 1e12
        return sum(h * v for h, v in zip(oh, x)) + wint(a) + wint(b)

    upper = cap * total
    best = None
    starts = (
        [total / 2, total / 2, 0.0],
        [total * 0.45, total * 0.45, upper * 0.9],
        [(total - upper) / 2, (total - upper) / 2, upper],
    )
    for st in starts:
        r = minimize(
            pot,
            st,
            method="SLSQP",
            bounds=[(0.0, total), (0.0, total), (0.0, upper)],
            constraints=[{"type": "eq", "fun": lambda x: float(x[0] + x[1] + x[2] - total)}],
            options={"ftol": 1e-12, "maxiter": 500},
        )
        if r.success and (best is None or r.fun < best.fun):
            best = r
    assert best is not None
    x = np.clip(best.x, 0.0, None)
    a, b = loads(x)
    costs = [oh[0] + w(a), oh[1] + w(b), oh[2] + w(a) + w(b)]
    mean_c = float(sum(ci * vi for ci, vi in zip(costs, x)) / total)
    return {"mean_cost_ms": mean_c, "gateway_share": float(x[2] / total)}


def run_2d_surges() -> dict[str, object]:
    """2D parts 1-3: Emulation robust screening and 4-topology uniform/heterogeneous surges."""
    # 1) Calibrated packet-emulation robust surge-envelope screening
    pred = json.loads(EMULATION_PRED.read_text())
    rate = float(pred["rate"])
    emu_rows: list[dict[str, object]] = []
    for lo_d, hi_d, label in (
        (1.00, 1.00, "[1.00, 1.00]"),
        (1.00, 1.05, "[1.00, 1.05]"),
        (1.00, 1.10, "[1.00, 1.10]"),
        (1.00, 1.15, "[1.00, 1.15]"),
        (1.00, 1.20, "[1.00, 1.20]"),
        (1.00, 1.25, "[1.00, 1.25]"),
        (0.85, 1.15, "[0.85, 1.15]"),
        (0.85, 1.25, "[0.85, 1.25]"),
    ):
        grid_d = [lo_d] if hi_d == lo_d else list(np.linspace(lo_d, hi_d, 31))
        if 1.0 not in grid_d and lo_d <= 1.0 <= hi_d:
            grid_d.append(1.0)
        if 1.15 not in grid_d and lo_d <= 1.15 <= hi_d:
            grid_d.append(1.15)
        grid_d = sorted(set(round(float(x), 6) for x in grid_d))
        base0 = {d: _solve_emulation_equilibrium(pred, rate * d, 0.0)["mean_cost_ms"] for d in grid_d}
        sel_cap = 0.0
        sel_worst = 0.0
        for cap in COARSE_GRID:
            pens = [
                _solve_emulation_equilibrium(pred, rate * d, cap)["mean_cost_ms"] / base0[d] - 1.0
                for d in grid_d
            ]
            if max(pens) <= 0.02 + 1e-9:
                sel_cap = cap
                sel_worst = max(pens)
                break
        b_step0 = _solve_emulation_equilibrium(pred, rate * 1.15, 0.0)["mean_cost_ms"]
        p_base = _solve_emulation_equilibrium(pred, rate * 1.0, sel_cap)["mean_cost_ms"] / _solve_emulation_equilibrium(pred, rate * 1.0, 0.0)["mean_cost_ms"] - 1.0
        p_step = _solve_emulation_equilibrium(pred, rate * 1.15, sel_cap)["mean_cost_ms"] / b_step0 - 1.0
        emu_rows.append({
            "envelope": label,
            "delta_min": lo_d,
            "delta_max": hi_d,
            "selected_cap": sel_cap,
            "penalty_at_1.00": p_base,
            "penalty_at_1.15": p_step,
            "worst_penalty": sel_worst,
        })
    write_csv("emulation_robust_screening.csv", emu_rows)

    # 2) Uniform demand surges on 4 topologies (capacities fixed at nominal!)
    surge_rows: list[dict[str, object]] = []
    for topo in all_topologies():
        bm0 = build_topology_sfc_model(topo, include_gateway=False)
        em0 = build_topology_sfc_model(topo, include_gateway=True)
        for delta in (0.85, 1.0, 1.15, 1.25, 1.35, 1.50, 1.55, 1.60, 1.65, 1.75, 2.00):
            bm = scale_model_demands(bm0, delta)
            em = scale_model_demands(em0, delta)
            b_res = solve_multicommodity_equilibrium(bm, tolerance=1e-5, max_iter=20000)
            assert_gap(b_res, f"surge_b_{topo.name}_{delta}")
            scr = screen_robust_dual_constraint([bm], [em], tau=0.02, baseline_cache=[b_res])
            row: dict[str, object] = {
                "topology": topo.name,
                "delta": delta,
                "point_screened_cap": scr["selected_cap"],
            }
            for cap in (0.10, 0.15, 0.25, 0.50, 1.00):
                res = solve_multicommodity_equilibrium(
                    em, _gateway_caps(em, cap), tolerance=1e-5, max_iter=20000
                )
                assert_gap(res, f"surge_{topo.name}_{delta}_{cap}")
                row[f"pen_cap_{cap:.2f}"] = paradox_penalty(b_res, res)
                row[f"share_cap_{cap:.2f}"] = gateway_share(em, res)
            surge_rows.append(row)
    write_csv("topology_surges.csv", surge_rows)

    # 3) Heterogeneous demand perturbations across 4 topologies (20 vectors per topology, [0.85, 1.30])
    het_rng = Random(20270107)
    het_rows: list[dict[str, object]] = []
    for topo in all_topologies():
        bm0 = build_topology_sfc_model(topo, include_gateway=False)
        em0 = build_topology_sfc_model(topo, include_gateway=True)
        nreq = len(bm0.requests)
        # Robust uniform envelope [0.85, 1.30]
        unif_deltas = (0.85, 1.00, 1.15, 1.30)
        rob_unif = screen_robust_dual_constraint(
            [scale_model_demands(bm0, d) for d in unif_deltas],
            [scale_model_demands(em0, d) for d in unif_deltas],
            tau=0.02,
        )
        rob_cap = float(rob_unif["selected_cap"])
        nom_viol, rob_viol, dyn_viol = 0, 0, 0
        nom_max_p, rob_max_p, dyn_max_p = -1.0, -1.0, -1.0
        dyn_shares: list[float] = []
        for _ in range(20):
            mults = [het_rng.uniform(0.85, 1.30) for _ in range(nreq)]
            bm = scale_model_demands(bm0, mults)
            em = scale_model_demands(em0, mults)
            b_res = solve_multicommodity_equilibrium(bm, tolerance=1e-5, max_iter=20000)
            r_nom = solve_multicommodity_equilibrium(em, _gateway_caps(em, 0.25), tolerance=1e-5, max_iter=20000)
            r_rob = solve_multicommodity_equilibrium(em, _gateway_caps(em, rob_cap), tolerance=1e-5, max_iter=20000)
            scr_d = screen_robust_dual_constraint([bm], [em], tau=0.02, baseline_cache=[b_res])
            p_nom = paradox_penalty(b_res, r_nom)
            p_rob = paradox_penalty(b_res, r_rob)
            p_dyn = float(scr_d["worst_penalty"])
            nom_viol += int(p_nom > 0.02 + 1e-9)
            rob_viol += int(p_rob > 0.02 + 1e-9)
            dyn_viol += int(p_dyn > 0.02 + 1e-9)
            nom_max_p = max(nom_max_p, p_nom)
            rob_max_p = max(rob_max_p, p_rob)
            dyn_max_p = max(dyn_max_p, p_dyn)
            dyn_shares.append(float(scr_d["mean_gateway_share"]))
        het_rows.append({
            "topology": topo.name,
            "nominal_cap": 0.25,
            "nominal_viol_rate": nom_viol / 20.0,
            "nominal_max_penalty": nom_max_p,
            "robust_unif_cap": rob_cap,
            "robust_viol_rate": rob_viol / 20.0,
            "robust_max_penalty": rob_max_p,
            "dynamic_viol_rate": dyn_viol / 20.0,
            "dynamic_max_penalty": dyn_max_p,
            "dynamic_mean_share": sum(dyn_shares) / len(dyn_shares),
        })
    write_csv("topology_heterogeneous_surges.csv", het_rows)
    return {"emulation_robust": emu_rows, "heterogeneous_surges": het_rows}


def run_abilene_dynamic() -> dict[str, object]:
    """2D part 4: Full-week 168-hour Abilene dynamic trace evaluation."""
    trace_path = REPO_ART / "experiments/data/abilene_X01.gz"
    with gzip.open(trace_path, "rt", encoding="ascii") as f:
        raw = np.loadtxt(f)
    real_od = raw[:, 0::5].reshape(-1, 12, 12)
    for i in range(12):
        real_od[:, i, i] = 0.0
    src_demands = real_od.sum(axis=2)  # (2016, 12)
    scale = float(src_demands.mean(axis=0).mean())
    norm_demands = src_demands / scale
    mean_vec = tuple(float(x) for x in norm_demands.mean(axis=0))

    topo_n = nsfnet()
    abi_params = dict(
        request_count=12,
        demands=mean_vec,
        gateway_slope=0.2,
        gateway_capacity_factor=1.25,
        shared_slope_factor=0.9,
        gateway_delay=0.08,
        distributed_delay=1.02,
    )
    bm_abi = build_topology_sfc_model(topo_n, include_gateway=False, **abi_params)
    em_abi = build_topology_sfc_model(topo_n, include_gateway=True, **abi_params)

    # Static nominal cap
    scr_nom = screen_robust_dual_constraint([bm_abi], [em_abi], tau=0.02)
    nom_cap = float(scr_nom["selected_cap"])

    # Static robust envelope (delta in [0.70, 1.15] and [0.70, 1.35]), ordered highest demand first
    d115 = (1.15, 1.00, 0.85, 0.70)
    scr_r115 = screen_robust_dual_constraint(
        [scale_model_demands(bm_abi, d) for d in d115],
        [scale_model_demands(em_abi, d) for d in d115],
        tau=0.02,
    )
    rob115_cap = float(scr_r115["selected_cap"])

    d135 = (1.35, 1.25, 1.15, 1.00, 0.85, 0.70)
    scr_r135 = screen_robust_dual_constraint(
        [scale_model_demands(bm_abi, d) for d in d135],
        [scale_model_demands(em_abi, d) for d in d135],
        tau=0.02,
    )
    rob135_cap = float(scr_r135["selected_cap"])

    slots = norm_demands[::12]  # 168 hourly snapshots across the 7-day week
    abi_rows: list[dict[str, object]] = []

    dyn_state = {
        "d5": {"cap": nom_cap, "last_vec": np.array(mean_vec), "rescreens": 0, "times": []},
        "d10": {"cap": nom_cap, "last_vec": np.array(mean_vec), "rescreens": 0, "times": []},
    }
    max_abi_gap = max(float(scr_nom["max_relative_gap"]), float(scr_r115["max_relative_gap"]), float(scr_r135["max_relative_gap"]))

    for hour_idx, vec_arr in enumerate(slots):
        vec = [max(1e-4, float(v)) for v in vec_arr]
        bm = with_request_demands(bm_abi, vec)
        em = with_request_demands(em_abi, vec)
        b_res = solve_multicommodity_equilibrium(bm, tolerance=1e-5, max_iter=20000)
        max_abi_gap = max(max_abi_gap, assert_gap(b_res, f"abi_b_{hour_idx}"))

        cap_cache: dict[float, object] = {0.0: b_res}

        def eval_hour_cap(cap: float, tag: str):
            nonlocal max_abi_gap
            if cap not in cap_cache:
                caps = None if cap >= 1.0 - 1e-12 else _gateway_caps(em, cap)
                res = solve_multicommodity_equilibrium(em, caps, tolerance=1e-5, max_iter=20000)
                max_abi_gap = max(max_abi_gap, assert_gap(res, f"abi_{tag}_{hour_idx}"))
                cap_cache[cap] = res
            return cap_cache[cap]

        r_naive = eval_hour_cap(1.0, "n")
        r_nom = eval_hour_cap(nom_cap, "nom")
        r_r115 = eval_hour_cap(rob115_cap, "r115")
        r_r135 = eval_hour_cap(rob135_cap, "r135")

        v_np = np.array(vec)
        for key, agg_thr, req_thr, buf in (
            ("d5", 0.05, 0.15, 1.05),
            ("d10", 0.10, 0.25, 1.10),
        ):
            st = dyn_state[key]
            last = st["last_vec"]
            agg_chg = abs(float(v_np.sum()) - float(last.sum())) / float(last.sum())
            req_chg = float(np.max(np.abs(v_np - last) / last))
            if agg_chg >= agg_thr or req_chg >= req_thr:
                buf_vec = [x * buf for x in vec]
                bm_buf = with_request_demands(bm_abi, buf_vec)
                em_buf = with_request_demands(em_abi, buf_vec)
                b_buf = solve_multicommodity_equilibrium(bm_buf, tolerance=1e-5, max_iter=20000)
                max_abi_gap = max(max_abi_gap, assert_gap(b_buf, f"abi_bbuf_{key}_{hour_idx}"))
                scr_d = screen_robust_dual_constraint(
                    [bm_buf, bm],
                    [em_buf, em],
                    tau=0.02,
                    baseline_cache=[b_buf, b_res],
                )
                st["cap"] = float(scr_d["selected_cap"])
                st["last_vec"] = v_np.copy()
                st["rescreens"] += 1
                st["times"].append(float(scr_d["runtime_ms"]))
                max_abi_gap = max(max_abi_gap, float(scr_d["max_relative_gap"]))

        r_d5 = eval_hour_cap(float(dyn_state["d5"]["cap"]), "d5")
        r_d10 = eval_hour_cap(float(dyn_state["d10"]["cap"]), "d10")

        abi_rows.append({
            "hour": hour_idx,
            "total_demand": float(sum(vec)),
            "demand_ratio_vs_mean": float(sum(vec) / sum(mean_vec)),
            "naive_pen": paradox_penalty(b_res, r_naive),
            "naive_share": gateway_share(em, r_naive),
            "nom_pen": paradox_penalty(b_res, r_nom),
            "nom_share": gateway_share(em, r_nom),
            "rob115_pen": paradox_penalty(b_res, r_r115),
            "rob115_share": gateway_share(em, r_r115),
            "rob135_pen": paradox_penalty(b_res, r_r135),
            "rob135_share": gateway_share(em, r_r135),
            "dyn5_cap": dyn_state["d5"]["cap"],
            "dyn5_pen": paradox_penalty(b_res, r_d5),
            "dyn5_share": gateway_share(em, r_d5),
            "dyn10_cap": dyn_state["d10"]["cap"],
            "dyn10_pen": paradox_penalty(b_res, r_d10),
            "dyn10_share": gateway_share(em, r_d10),
        })
        if (hour_idx + 1) % 24 == 0:
            print(f"  Abilene hour {hour_idx + 1}/168 complete", flush=True)
    write_csv("abilene_dynamic_168h.csv", abi_rows)

    def summarize_policy(pkey: str, skey: str) -> dict[str, object]:
        pens = [float(r[pkey]) for r in abi_rows]
        shs = [float(r[skey]) for r in abi_rows]
        viol = sum(1 for p in pens if p > 0.02 + 1e-9)
        return {
            "violations": viol,
            "violation_pct": 100.0 * viol / len(abi_rows),
            "mean_penalty_pct": 100.0 * float(np.mean(pens)),
            "p95_penalty_pct": 100.0 * float(np.quantile(pens, 0.95)),
            "max_penalty_pct": 100.0 * max(pens),
            "mean_share": float(np.mean(shs)),
        }

    abi_summary = {
        "hours": len(abi_rows),
        "nominal_cap": nom_cap,
        "nominal_penalty": float(scr_nom["worst_penalty"]),
        "robust_115_cap": rob115_cap,
        "robust_135_cap": rob135_cap,
        "max_rel_gap": max_abi_gap,
        "policies": {
            "naive": summarize_policy("naive_pen", "naive_share"),
            "static_nominal": summarize_policy("nom_pen", "nom_share"),
            "robust_115": summarize_policy("rob115_pen", "rob115_share"),
            "robust_135": summarize_policy("rob135_pen", "rob135_share"),
            "dynamic_5pct": {
                **summarize_policy("dyn5_pen", "dyn5_share"),
                "rescreens": dyn_state["d5"]["rescreens"],
                "mean_rescreen_ms": float(np.mean(dyn_state["d5"]["times"])) if dyn_state["d5"]["times"] else 0.0,
            },
            "dynamic_10pct": {
                **summarize_policy("dyn10_pen", "dyn10_share"),
                "rescreens": dyn_state["d10"]["rescreens"],
                "mean_rescreen_ms": float(np.mean(dyn_state["d10"]["times"])) if dyn_state["d10"]["times"] else 0.0,
            },
        },
    }
    (OUT / "abilene_dynamic_summary.json").write_text(json.dumps(abi_summary, indent=2) + "\n")
    return abi_summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--only",
        choices=("all", "2a", "2b", "2c", "2d_surges", "abilene"),
        default="all",
    )
    args = parser.parse_args()
    t0 = perf_counter()

    if args.only in ("all", "2a"):
        print("=== Running 2A: Security-preference sweep ===")
        r2a = run_2a_security_preference()
        print(f"  2A done ({len(r2a)} rows)")

    if args.only in ("all", "2b"):
        print("=== Running 2B: Interior regime, MC audit, Dual Pareto, Risk invariance ===")
        r2b = run_2b_interior_and_pareto()
        print("  MC interior audit:", json.dumps(r2b["mc_audit"]))

    if args.only in ("all", "2c"):
        print("=== Running 2C: Coarse vs Bisection vs Fine grid ===")
        r2c = run_2c_bisection()
        print(f"  2C done ({len(r2c)} rows)")

    if args.only in ("all", "2d_surges"):
        print("=== Running 2D parts 1-3: Emulation robust & Topology surges ===")
        run_2d_surges()
        print("  2D surges done")

    if args.only in ("all", "abilene"):
        print("=== Running 2D part 4: 168h Abilene dynamic trace ===")
        abi = run_abilene_dynamic()
        print("  Abilene summary:", json.dumps(abi, indent=2))

    print(f"R2 EXPERIMENTS COMPLETE in {perf_counter() - t0:.1f}s")


if __name__ == "__main__":
    main()
