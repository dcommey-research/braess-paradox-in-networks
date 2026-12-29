"""High-precision re-solve of the 1,000-instance Monte Carlo study.

Frank--Wolfe stops at a relative gap, so near-zero penalties can carry solver
noise. This script re-solves every instance and cap with exact pairwise flow
exchange to a relative Wardrop gap of 1e-9, classifies an instance as Braessian
when the unrestricted penalty exceeds 0.1%, and repeats the cap-grid screen.
"""

from __future__ import annotations

import csv
import json
import pathlib
import sys
from collections import Counter
from multiprocessing import Pool
from random import Random
from statistics import mean, median

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
for _root in (HERE, HERE.parents[1] / "artifact"):
    if (_root / "security_braess").is_dir():
        REPO_ART = _root
        break
sys.path.insert(0, str(REPO_ART))

from security_braess.robustness import _wilson  # noqa: E402
from security_braess.topology import all_topologies  # noqa: E402
from security_braess.topology_sfc import _gateway_caps, build_topology_sfc_model  # noqa: E402

GRID = (1.0, 0.75, 0.5, 0.35, 0.25, 0.15, 0.1, 0.0)
TAU = 0.02
MATERIAL = 1e-3
GAP = 1e-9
FLOATS = (
    "gateway_delay", "gateway_slope", "gateway_capacity_factor", "shared_slope_factor",
    "gateway_risk", "gateway_exposure", "distributed_delay", "link_delay_factor",
    "link_slope_factor", "link_capacity_factor",
)


class ExactModel:
    """Affine routing game in matrix form, with traversal multiplicities."""

    def __init__(self, model):
        names = list(model.resources)
        pos = {n: i for i, n in enumerate(names)}
        self.model = model
        inc = np.zeros((len(names), len(model.paths)))
        for j, path in enumerate(model.paths):
            for res in path.resources:
                inc[pos[res], j] += 1.0
        base = np.array([model.resources[n].base_delay for n in names])
        slope = np.array([model.resources[n].slope / model.resources[n].capacity for n in names])
        self.free = inc.T @ base
        self.q = inc.T @ (slope[:, None] * inc)
        self.groups = [
            [j for j, p in enumerate(model.paths) if p.request == r.name] for r in model.requests
        ]
        self.demand = [r.demand for r in model.requests]
        self.total = model.total_demand
        self.gw = [j for j, p in enumerate(model.paths) if p.tag == "defensive_expansion"]

    def solve(self, kappa=1.0, tol=GAP, max_sweeps=200_000):
        """Return (mean delay, gateway share, relative gap) at the capped equilibrium."""
        q, n = self.q, len(self.free)
        ub = np.full(n, np.inf)
        if self.gw and kappa < 1.0:
            caps = _gateway_caps(self.model, kappa)
            for j in self.gw:
                ub[j] = caps[self.model.paths[j].name]
        f = np.zeros(n)
        for g, d in zip(self.groups, self.demand):
            free = [j for j in g if j not in self.gw]
            f[free] = d / len(free)
        cost = self.free + q @ f
        pairs = [(a, b, q[a, a] + q[b, b] - 2 * q[a, b])
                 for g in self.groups for i, a in enumerate(g) for b in g[i + 1:]]
        rel = np.inf
        for sweep in range(max_sweeps):
            for a, b, curv in pairs:
                diff = cost[a] - cost[b]
                src, dst = (a, b) if diff > 0 else (b, a)
                room = min(f[src], ub[dst] - f[dst])
                if room <= 0.0 or diff == 0.0:
                    continue
                step = room if curv <= 1e-15 else min(room, abs(diff) / curv)
                f[src] -= step
                f[dst] += step
                cost += step * (q[:, dst] - q[:, src])
            if sweep % 10 == 9:
                cost = self.free + q @ f
                rel = self.gap(f, cost, ub) / max(1.0, float(f @ cost))
                if rel <= tol:
                    break
        return float(f @ cost) / self.total, float(f[self.gw].sum()) / self.total, rel

    def gap(self, f, cost, ub):
        best = 0.0
        for g, d in zip(self.groups, self.demand):
            left = d
            for j in sorted(g, key=lambda k: cost[k]):
                x = min(left, ub[j])
                best += x * cost[j]
                left -= x
        return max(0.0, float(f @ cost) - best)


def demand_vectors():
    """Replay the original random stream to recover per-request demands."""
    rng, topologies, out = Random(20260711), all_topologies(), {}
    for idx in range(1000):
        topo = topologies[idx % len(topologies)]
        count = rng.randint(4, min(30, max(8, len(topo.nodes))))
        out[idx] = tuple(rng.uniform(0.45, 1.8) for _ in range(count))
        for _ in range(6):
            rng.uniform(0, 1)
        for _ in range(2):
            rng.randrange(max(1, len(topo.central_nodes())))
        for _ in range(4):
            rng.uniform(0, 1)
    return out


def solve_instance(args):
    row, demands = args
    topo = next(t for t in all_topologies() if t.name == row["topology"])
    assert abs(sum(demands) - float(row["total_demand"])) < 1e-6
    params = {k: float(row[k]) for k in FLOATS}
    params.update(
        request_count=int(row["requests"]), demands=demands,
        gateway_site_index=int(row["gateway_site_index"]), vnf_site_offset=int(row["vnf_site_offset"]),
    )
    j0, _, gap0 = ExactModel(build_topology_sfc_model(topo, include_gateway=False, **params)).solve()
    exact = ExactModel(build_topology_sfc_model(topo, include_gateway=True, **params))
    out = {"instance": int(row["instance"]), "topology": row["topology"], "baseline_cost": j0}
    worst = gap0
    for k in GRID:
        cost, share, gap = (j0, 0.0, gap0) if k == 0 else exact.solve(k)
        worst = max(worst, gap)
        out[f"penalty_{k:g}"] = (cost - j0) / j0
        out[f"share_{k:g}"] = share
    cap = next(k for k in GRID if out[f"penalty_{k:g}"] <= TAU)
    out.update(
        selected_cap=cap, selected_penalty=out[f"penalty_{cap:g}"], selected_share=out[f"share_{cap:g}"],
        braessian=out["penalty_1"] > MATERIAL, max_rel_gap=worst,
    )
    return out


def summarize(rows, original):
    """Aggregate the cohort. Timings and solve counts come from the Frank--Wolfe screen."""
    cohort = rows
    br = [r for r in cohort if r["braessian"]]
    by_id = {int(r["instance"]): r for r in original}
    best = [min(r[f"penalty_{k:g}"] for k in GRID if 0 < k < 1) for r in br]
    gains = [-100 * p for p in best if p < -MATERIAL]
    n, m = len(cohort), len(br)
    positive = [r for r in br if r["selected_cap"] > 0]
    return {
        "instances": n, "braessian": m, "threshold": MATERIAL,
        "prevalence_pct": 100 * m / n, "prevalence_ci95_pct": [100 * x for x in _wilson(m, n)],
        "positive_cap": len(positive), "positive_cap_pct": 100 * len(positive) / m,
        "positive_cap_zero_flow": sum(r["selected_share"] <= 1e-9 for r in positive),
        "zero_cap": m - len(positive), "zero_cap_pct": 100 * (m - len(positive)) / m,
        "cap_counts": {f"{k:g}": Counter(r["selected_cap"] for r in br)[k] for k in reversed(GRID)},
        "mean_cap": mean(r["selected_cap"] for r in br), "median_cap": median(r["selected_cap"] for r in br),
        "mean_share": mean(r["selected_share"] for r in br), "median_share": median(r["selected_share"] for r in br),
        "mean_reduction_pp": 100 * mean(r["penalty_1"] - r["selected_penalty"] for r in br),
        "selected_cap_below_baseline": sum(r["selected_penalty"] < -MATERIAL for r in br),
        "any_partial_cap_below_baseline": len(gains),
        "any_partial_cap_below_baseline_pct": 100 * len(gains) / m,
        "mean_best_reduction_pct": mean(gains), "max_best_reduction_pct": max(gains),
        "penalties_within_0.05_to_0.2_pct": sum(5e-4 < r["penalty_1"] < 2e-3 for r in cohort),
        "cap_matches_frank_wolfe": sum(
            abs(r["selected_cap"] - float(by_id[r["instance"]]["cap_fraction"])) < 1e-9 for r in br),
        "mean_runtime_ms_all": mean(float(by_id[r["instance"]]["screen_runtime_ms"]) for r in cohort),
        "mean_runtime_ms_braessian": mean(float(by_id[r["instance"]]["screen_runtime_ms"]) for r in br),
        "mean_solves_all": mean(int(by_id[r["instance"]]["screen_equilibrium_solves"]) for r in cohort),
        "mean_solves_braessian": mean(int(by_id[r["instance"]]["screen_equilibrium_solves"]) for r in br),
        "braessian_by_threshold": {f"{t:g}": sum(r["penalty_1"] > t for r in cohort) for t in (1e-6, 1e-4, 1e-3, 5e-3)},
        "max_rel_gap": max(r["max_rel_gap"] for r in rows),
    }


def main():
    out_dir = HERE / ("r2_results" if (HERE / "r2_results").is_dir() else "results")
    with (REPO_ART / "original_results/monte_carlo_instances.csv").open() as f:
        original = list(csv.DictReader(f))
    demands = demand_vectors()
    ids = range(int(sys.argv[1])) if len(sys.argv) > 1 else range(1000)
    with Pool(8) as pool:
        rows = pool.map(solve_instance, [(original[i], demands[i]) for i in ids], chunksize=2)
    if len(rows) < 1000:
        print(rows[0], max(r["max_rel_gap"] for r in rows))
        return
    with (out_dir / "mc_high_precision.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = summarize(rows, original)
    (out_dir / "mc_high_precision_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
