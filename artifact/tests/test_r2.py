"""Unit tests for R2 analytical propositions and screening extensions."""

from __future__ import annotations

import sys
from pathlib import Path
import unittest

R2_ART = Path(__file__).resolve().parents[1]
REPO_ART = R2_ART
sys.path.insert(0, str(R2_ART))
sys.path.insert(0, str(REPO_ART))

from mc_high_precision import ExactModel
from r2_extensions import (
    closed_form_demand_kink,
    closed_form_security_braess,
    net_security_utility,
    scale_model_demands,
    screen_robust_dual_constraint,
    solve_security_weighted_equilibrium,
)
from security_braess.metrics import paradox_penalty
from security_braess.model import Resource
from security_braess.multicommodity import (
    MCPath,
    MultiServiceModel,
    Request,
    solve_multicommodity_equilibrium,
)
from security_braess.topology import nsfnet
from security_braess.topology_sfc import _gateway_caps, build_topology_sfc_model


def _two_chain_model(
    c: float, alpha: float, eps: float, *, demand: float = 1.0, include_gw: bool = True
) -> MultiServiceModel:
    resources = {
        "shared_in": Resource("shared_in", base_delay=0.0, slope=alpha, capacity=1.0),
        "shared_out": Resource("shared_out", base_delay=0.0, slope=alpha, capacity=1.0),
        "distributed_ids_1": Resource("distributed_ids_1", base_delay=c, slope=0.0, capacity=2.0),
        "distributed_ids_2": Resource("distributed_ids_2", base_delay=c, slope=0.0, capacity=2.0),
        "gw": Resource("gw", base_delay=eps, slope=0.0, capacity=2.0),
    }
    paths = [
        MCPath("p1", "req", ("shared_in", "distributed_ids_1"), tag="baseline"),
        MCPath("p2", "req", ("distributed_ids_2", "shared_out"), tag="baseline"),
    ]
    if include_gw:
        paths.append(
            MCPath("pgw", "req", ("shared_in", "gw", "shared_out"), tag="defensive_expansion")
        )
    return MultiServiceModel(
        name="two_chain",
        resources=resources,
        requests=(Request("req", demand=demand, source="s", destination="d"),),
        paths=tuple(paths),
    )


class TestR2Extensions(unittest.TestCase):
    def test_proposition_security_braess_and_capped_cost_profile(self) -> None:
        # Test interior latency-improving regime (eps < c - alpha), boundary, and security-driven (eps > c - alpha)
        cases = [
            (1.35, 1.0, 0.04, 0.0, 0.25),
            (1.35, 1.0, 0.04, 0.0, 1.0),
            (1.04, 1.0, 0.04, 0.2, 0.5),
            (1.04, 1.0, 0.50, 0.6, 0.4),
            (1.04, 1.0, 0.50, 0.6, 1.0),
        ]
        for c, alpha, eps, delta_s, kappa in cases:
            bm = _two_chain_model(c, alpha, eps, include_gw=False)
            em = _two_chain_model(c, alpha, eps, include_gw=True)
            b_res = solve_multicommodity_equilibrium(bm, tolerance=1e-7)
            e_out = solve_security_weighted_equilibrium(
                em, _gateway_caps(em, kappa), delta_s=delta_s, tolerance=1e-7
            )
            cf = closed_form_security_braess(c, alpha, eps, delta_s=delta_s, kappa=kappa)
            self.assertAlmostEqual(b_res.average_cost, cf["C0"], places=4)
            self.assertAlmostEqual(float(e_out["gateway_share"]), cf["realized_share"], places=3)
            self.assertAlmostEqual(float(e_out["average_cost"]), cf["J_kappa"], places=4)

        # Verify interior regime strictly beats baseline at kappa_so while naive (kappa=1) is strictly Braessian
        cf_int = closed_form_security_braess(1.35, 1.0, 0.04, delta_s=0.0, kappa=1.0)
        self.assertGreater(cf_int["penalty_kappa"], 0.0)
        cf_so = closed_form_security_braess(1.35, 1.0, 0.04, delta_s=0.0, kappa=cf_int["kappa_so"])
        self.assertLess(cf_so["penalty_kappa"], 0.0)

    def test_proposition_demand_kink_and_monotonicity(self) -> None:
        c, alpha, eps, kappa, delta_s = 1.04, 1.0, 0.04, 0.5, 0.3
        cf0 = closed_form_demand_kink(c, alpha, eps, kappa=kappa, delta=1.0, delta_s=delta_s)
        d_bind = cf0["delta_bind"]
        d_deter = cf0["delta_deter"]
        deltas = [0.5, 1.0, d_bind * 0.99, d_bind, d_bind * 1.01, (d_bind + d_deter) / 2, d_deter, d_deter + 0.3]
        pens = []
        for d in deltas:
            bm = _two_chain_model(c, alpha, eps, demand=d, include_gw=False)
            em = _two_chain_model(c, alpha, eps, demand=d, include_gw=True)
            b_res = solve_multicommodity_equilibrium(bm, tolerance=1e-5, max_iter=20000)
            e_out = solve_security_weighted_equilibrium(
                em, _gateway_caps(em, kappa), delta_s=delta_s, tolerance=1e-6, max_iter=30000
            )
            cf = closed_form_demand_kink(c, alpha, eps, kappa=kappa, delta=d, delta_s=delta_s)
            tol_j = 5e-3 if abs(d - d_bind) < 0.03 or d >= d_deter - 0.01 else 1e-4
            self.assertAlmostEqual(float(e_out["average_cost"]), cf["J_kappa"], delta=tol_j)
            self.assertAlmostEqual(paradox_penalty(b_res, e_out["result"]), cf["penalty"], delta=tol_j)
            pens.append(cf["penalty"])

        # Strictly increasing up to d_bind, peaking at d_bind, decreasing to 0 at d_deter
        self.assertLess(pens[0], pens[1])
        self.assertLess(pens[1], pens[2])
        self.assertLess(pens[2], pens[3])
        self.assertGreater(pens[3], pens[4])
        self.assertGreater(pens[4], pens[5])
        self.assertAlmostEqual(pens[6], 0.0, places=6)
        self.assertAlmostEqual(pens[7], 0.0, places=6)

    def test_dual_constraint_and_bisection_refinement(self) -> None:
        topo = nsfnet()
        bm = build_topology_sfc_model(topo, include_gateway=False)
        em = build_topology_sfc_model(topo, include_gateway=True)

        # Dual constraint tight attack bound tightens cap below 0.25
        unconstrained_a = screen_robust_dual_constraint([bm], [em], tau=0.02, max_attack_loss=None)
        tight_a = screen_robust_dual_constraint([bm], [em], tau=0.02, max_attack_loss=0.18)
        self.assertAlmostEqual(unconstrained_a["selected_cap"], 0.25, places=6)
        self.assertLess(tight_a["selected_cap"], unconstrained_a["selected_cap"])
        self.assertLessEqual(tight_a["worst_attack_loss"], 0.18 + 1e-6)

        # Bisection matches fine 0.01 grid within tolerance with far fewer solves
        bisect = screen_robust_dual_constraint([bm], [em], tau=0.02, refine_tol=1e-3)
        self.assertGreaterEqual(bisect["selected_cap"], 0.26)
        self.assertLess(bisect["selected_cap"], 0.27)
        self.assertLessEqual(bisect["worst_penalty"], 0.02 + 1e-6)
        self.assertLess(bisect["solves"], 20)

        # Robust envelope across surges tightens cap
        bms = [scale_model_demands(bm, d) for d in (1.0, 1.15, 1.25)]
        ems = [scale_model_demands(em, d) for d in (1.0, 1.15, 1.25)]
        robust = screen_robust_dual_constraint(bms, ems, tau=0.02)
        self.assertLess(robust["selected_cap"], 0.25)
        self.assertLessEqual(robust["worst_penalty"], 0.02 + 1e-6)

    def test_exact_solver_matches_closed_form_and_frank_wolfe(self) -> None:
        c, alpha, eps = 1.5, 1.0, 0.959
        exact = ExactModel(_two_chain_model(c, alpha, eps))
        s_eq = 2 * (c - eps) / alpha - 1
        for kappa in (1.0, 0.05):
            share = min(kappa, s_eq)
            expected = c + alpha / 2 + share * (eps - c + alpha) + alpha * share**2 / 2
            cost, got, gap = exact.solve(kappa)
            self.assertAlmostEqual(got, share, places=6)
            self.assertAlmostEqual(cost, expected, places=6)
            self.assertLessEqual(gap, 1e-9)
        model = build_topology_sfc_model(nsfnet(), include_gateway=True)
        fw = solve_multicommodity_equilibrium(model, _gateway_caps(model, 0.25), tolerance=1e-6)
        self.assertAlmostEqual(ExactModel(model).solve(0.25)[0], fw.average_cost, places=3)

    def test_net_security_utility(self) -> None:
        u = net_security_utility(0.25, 0.252, 0.090, delta_sigma=1.0, weight_a=0.5)
        self.assertAlmostEqual(u["coverage_utility"], 0.25)
        self.assertAlmostEqual(u["net_security_utility"], 0.25 - 0.5 * (0.252 - 0.090))


if __name__ == "__main__":
    unittest.main()
