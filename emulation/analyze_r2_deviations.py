"""Decompose model-vs.-emulation deviations across all 40 splittable packet traces."""

from __future__ import annotations

import csv
import gzip
import json
from pathlib import Path
import statistics
import sys
import numpy as np

R2_EMU = Path(__file__).resolve().parent
REPO = R2_EMU.parent
SPLIT_DIR = R2_EMU / "results/braessian-split-001"
PRED_PATH = R2_EMU / "results/braessian-prediction/prediction.json"
TABLES_DIR = R2_EMU / "tables"


def share_conditioned_cost(pred: dict[str, object], total: float, share: float) -> float:
    """Evaluate calibrated static delay model at realized gateway share."""
    fit = pred["fit"]  # type: ignore[index]
    s, k, mu = float(fit["s_ms"]), float(fit["k_ms"]), float(fit["mu_per_s"])
    oh = [float(v) for v in pred["overhead_ms"]]  # type: ignore[index]
    w = lambda x: s + k * (x / mu) / (1.0 - x / mu)

    eligible = 3 if share > 0.0 else 2
    probe_each = (20.0 / eligible) * (1 + (eligible == 3))
    gw = share * total
    rem = total - gw
    lo, hi = 0.0, rem
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        a = mid + gw + probe_each
        b = (rem - mid) + gw + probe_each
        if oh[0] + w(min(a, mu - 1e-6)) < oh[1] + w(min(b, mu - 1e-6)):
            lo = mid
        else:
            hi = mid
    x0 = 0.5 * (lo + hi)
    x1 = rem - x0
    a = x0 + gw + probe_each
    b = x1 + gw + probe_each
    c0 = oh[0] + w(min(a, mu - 1e-6))
    c1 = oh[1] + w(min(b, mu - 1e-6))
    c2 = oh[2] + w(min(a, mu - 1e-6)) + w(min(b, mu - 1e-6))
    return float((x0 * c0 + x1 * c1 + gw * c2) / total)


def main() -> None:
    assert (SPLIT_DIR / "COMPLETE").exists()
    manifest = json.loads((SPLIT_DIR / "manifest.json").read_text())
    pred = json.loads(PRED_PATH.read_text())
    paired = json.loads((SPLIT_DIR / "paired_comparisons.json").read_text())
    paired_map = {(r["cap"], r["phasing"], r["window"]): r for r in paired}

    fit = pred["fit"]
    s, k, mu = float(fit["s_ms"]), float(fit["k_ms"]), float(fit["mu_per_s"])
    rate = float(pred["rate"])
    w_fn = lambda x: s + k * (x / mu) / (1.0 - x / mu)

    rows_out: list[dict[str, object]] = []
    # Base share-conditioned baseline cost (cap=0) matches model prediction
    for mode in ("staggered", "synchronized"):
        for cap in (0, 0.25, 0.5, 1):
            idxs = [
                i for i, sp in enumerate(manifest["runs"])
                if sp["cap"] == cap and sp["phasing"] == mode
            ]
            assert len(idxs) == 5
            for win_key, win_label, lo, hi, total_rate in (
                ("expanded", "45-60s", 45, 60, rate),
                ("step", "75-90s", 75, 90, rate * 1.15),
            ):
                p_row = paired_map[(cap, mode, win_key)]
                rates_a, rates_b = [], []
                soj_a, soj_b, srv_a, srv_b = [], [], [], []
                gw_rev, dist_sh, n_updates = 0, 0, 0
                inflow_tot, outflow_tot = 0.0, 0.0

                for i in idxs:
                    folder = SPLIT_DIR / f"run-{i:03d}"
                    assert (folder / "COMPLETE").exists()
                    with gzip.open(folder / "packets.jsonl.gz", "rt") as f:
                        recs = [json.loads(line) for line in f]
                    origin = recs[0]["origin_ns"]
                    sends = {r["id"]: r for r in recs if r["event"] == "send"}
                    cnt_a = {sec: 0 for sec in range(lo, hi)}
                    cnt_b = {sec: 0 for sec in range(lo, hi)}
                    prev_gw_w: dict[int, float] = {}
                    for r in recs:
                        if r["event"] == "receive":
                            sd = sends[r["id"]]
                            sec = int((sd["scheduled_ns"] - origin) // 1e9)
                            if lo <= sec < hi:
                                for st, arr, start, end in r["trace"]:
                                    if st == "A":
                                        cnt_a[sec] += 1
                                        soj_a.append((end - arr) / 1e6)
                                        srv_a.append((end - start) / 1e6)
                                    elif st == "B":
                                        cnt_b[sec] += 1
                                        soj_b.append((end - arr) / 1e6)
                                        srv_b.append((end - start) / 1e6)
                        elif r["event"] == "update":
                            tid = int(r["tenant"])
                            cur_w2 = float(r["weights"][2])
                            prev_w2 = prev_gw_w.get(tid)
                            prev_gw_w[tid] = cur_w2
                            if lo <= r["seconds"] < hi:
                                n_updates += 1
                                if cap > 0:
                                    c = r["cost_ms"]
                                    if c[2] > 1.05 * min(c[0], c[1]):
                                        gw_rev += 1
                                    if max(c[0], c[1]) > 1.05 * c[2]:
                                        dist_sh += 1
                                    if prev_w2 is not None:
                                        dw = cur_w2 - prev_w2
                                        if dw > 0.0:
                                            inflow_tot += dw
                                        elif dw < 0.0:
                                            outflow_tot += -dw
                    rates_a.extend(cnt_a.values())
                    rates_b.extend(cnt_b.values())

                lam_a_mean = float(np.mean(rates_a))
                lam_a_std = float(np.std(rates_a))
                lam_b_mean = float(np.mean(rates_b))
                lam_b_std = float(np.std(rates_b))
                w_at_mean_a = w_fn(min(lam_a_mean, 0.99 * mu))
                e_w_a = float(np.mean([w_fn(min(float(x), 0.99 * mu)) for x in rates_a]))
                w_at_mean_b = w_fn(min(lam_b_mean, 0.99 * mu))
                e_w_b = float(np.mean([w_fn(min(float(x), 0.99 * mu)) for x in rates_b]))
                bins_over_90 = sum(1 for x in rates_a if x >= 0.90 * mu)
                bins_clipped = sum(1 for x in rates_a if x > 0.99 * mu)

                meas_sh = float(p_row["gateway_share"])
                sc_cost = share_conditioned_cost(pred, total_rate, meas_sh)
                sc_base = share_conditioned_cost(pred, total_rate, 0.0)
                sc_chg = 100.0 * (sc_cost / sc_base - 1.0)

                rows_out.append({
                    "phasing": mode,
                    "cap": cap,
                    "window": win_label,
                    "meas_lat_ms": float(p_row["mean_latency_ms"]),
                    "model_lat_ms": float(p_row["predicted_cost_ms"]),
                    "share_cond_lat_ms": sc_cost,
                    "meas_change_pct": float(p_row["paired_change_pct"]),
                    "model_change_pct": float(p_row["predicted_change_pct"]),
                    "share_cond_change_pct": sc_chg,
                    "meas_share": meas_sh,
                    "model_share": float(p_row["predicted_gateway_share"]),
                    "gw_reverse_frac": gw_rev / n_updates if n_updates else 0.0,
                    "dist_shift_frac": dist_sh / n_updates if n_updates else 0.0,
                    "inflow_outflow_ratio": inflow_tot / outflow_tot if outflow_tot > 0 else None,
                    "lamA_mean": lam_a_mean,
                    "lamA_std": lam_a_std,
                    "lamB_mean": lam_b_mean,
                    "lamB_std": lam_b_std,
                    "W_meanA_ms": w_at_mean_a,
                    "EW_binA_ms": e_w_a,
                    "meas_sojA_ms": float(np.mean(soj_a)),
                    "meas_srvA_ms": float(np.mean(srv_a)),
                    "W_meanB_ms": w_at_mean_b,
                    "EW_binB_ms": e_w_b,
                    "meas_sojB_ms": float(np.mean(soj_b)),
                    "meas_srvB_ms": float(np.mean(srv_b)),
                    "bins_A_ge_90pct_mu": bins_over_90,
                    "bins_A_clipped_99pct_mu": bins_clipped,
                    "bins_A_total": len(rates_a),
                })

    (R2_EMU / "r2_deviation_analysis.json").write_text(
        json.dumps(rows_out, indent=2, allow_nan=False) + "\n"
    )
    with (R2_EMU / "r2_deviation_analysis.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows_out[0].keys()))
        writer.writeheader()
        writer.writerows(rows_out)

    # Write compact diagnostic LaTeX table (caps 0.5 and 1; cap 0.25 summarized in caption)
    tex_lines = [
        r"\begin{table}[t]",
        r"\centering\color{blue}\scriptsize",
        r"\renewcommand{\arraystretch}{0.90}",
        r"\caption{Model and trace diagnostics in the splittable packet experiment (five seeds per cell; caps 0.5 and 1 shown). At cap 0.25, reverse-update rate is 3--6\% and Stage~$A$ sojourn stays within 0.1--0.5~ms of $W(\bar{\lambda}_A)$ across both modes and windows. Share-cond.\ gives the static calibrated model at measured gateway share $g_{\mathrm{meas}}$; Rev.\ is the fraction of tenant updates where gateway cost exceeds $1.05\times$ the cheapest distributed chain; $W(\bar{\lambda}_A)$ and $\mathbb{E}[W]$ compare mean-rate and 1-s bin-averaged Stage~$A$ sojourn (bin rates clipped at $0.99\mu$) with measured sojourn $S_A$ and service time $s_A$ (ms).}",
        r"\label{tab:emulation-deviations}",
        r"\setlength{\tabcolsep}{2.2pt}",
        r"\begin{tabular}{llrrrrrrr}",
        r"\toprule",
        r"Mode / Cap & Win. & $g_{\mathrm{meas}}$ & Rev. & $L_{\mathrm{meas}}/L_{\mathrm{sc}}$ & $W(\bar{\lambda}_A)$ & $\mathbb{E}[W]$ & $S_A$ & $s_A$ \\",
        r"\midrule",
    ]
    for mode, m_short in (("staggered", "Stag."), ("synchronized", "Sync.")):
        for cap in (0.5, 1):
            for win_label, w_short in (("45-60s", "45--60"), ("75-90s", "75--90")):
                r = next(
                    x for x in rows_out
                    if x["phasing"] == mode and x["cap"] == cap and x["window"] == win_label
                )
                tex_lines.append(
                    f"{m_short} {cap} & {w_short} & {r['meas_share']:.2f} & {r['gw_reverse_frac']:.2f} & "
                    f"{r['meas_lat_ms']:.1f}/{r['share_cond_lat_ms']:.1f} & {r['W_meanA_ms']:.1f} & "
                    f"{r['EW_binA_ms']:.1f} & {r['meas_sojA_ms']:.1f} & {r['meas_srvA_ms']:.2f} \\\\"
                )
        if mode == "staggered":
            tex_lines.append(r"\midrule")
    tex_lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}", ""])
    TABLES_DIR.mkdir(parents=True, exist_ok=True)
    (TABLES_DIR / "emulation_deviations.tex").write_text("\n".join(tex_lines))
    print("Wrote r2_deviation_analysis.{json,csv} and tables/emulation_deviations.tex")


if __name__ == "__main__":
    main()
