"""
Zero-API 频率对齐纯理论连续 RE 基准（对齐 DeepSeek v2-clean 稳态月频 5.41%）
============================================================================
复用 solve_ge_4d + simulate_ge_4d_young_path，在连续自由报价下校准菜单成本 psi_rev，
将纯理论 RE 稳态月频精准对齐至 5.41%，拆解 DeepSeek v2-clean (IRF36=+8.944, HL=7.12m)
相对 RE ($2,117: freq=8.95%, IRF36=+1.410, HL=2.35m) 的低频机械效应 vs 行为定价/预期放大效应。
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
import numpy as np

CODE_DIR = pathlib.Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from behavioral_ge_solver import _compute_half_life, model_c_rho099_params
from eval_re_discrete_menu_curve import _compute_kurtosis_and_boundary
from ge_4d_persistent_solver import simulate_ge_4d_young_path, solve_ge_4d

OUT_PATH = (
    CODE_DIR.parent
    / "99_探索性实验与归档"
    / "03_诊断消融_思考深度与历史记忆"
    / "natfree_explore"
    / "re_freq_matched_541_benchmark.json"
)


def _eval_re_at_psi(psi_rev: float, n_rp_hist: int = 321) -> dict:
    t0 = time.perf_counter()
    p = model_c_rho099_params(psi_rev=psi_rev, action_mode="continuous")
    sol = solve_ge_4d(p, verbose=False)

    rng = np.random.default_rng(202601)
    T_steady, burn = 600, 120
    T_tot = T_steady + burn
    u_eps = rng.standard_normal(T_tot)
    eta_eps = rng.standard_normal(T_tot)
    freq_all, dp_all, up_all, c_all = [], [], [], []
    for sign in (1.0, -1.0):
        dS = np.empty(T_tot, dtype=np.float64)
        zt = p.mu
        for t in range(T_tot):
            zt = (1.0 - p.rho_z) * p.mu + p.rho_z * zt + sign * p.sigma_u * u_eps[t]
            dS[t] = zt + sign * p.sigma_eta * eta_eps[t]
        sim = simulate_ge_4d_young_path(sol, dS, n_burn=120, n_rp_hist=n_rp_hist)
        freq_all.append(sim["freq"][burn:])
        dp_all.append(sim["mean_abs_dp"][burn:])
        up_all.append(sim["frac_up"][burn:])
        c_all.append(sim["c"][burn:])

    freq_pct = float(np.mean(np.concatenate(freq_all))) * 100.0
    abs_dp_pct = float(np.mean(np.concatenate(dp_all))) * 100.0
    frac_up_pct = float(np.mean(np.concatenate(up_all))) * 100.0
    var_c_x1e4 = float(np.var(np.concatenate(c_all), ddof=1)) * 1e4
    kurt, _, _ = _compute_kurtosis_and_boundary(sol)

    H = 72
    ds_base = np.full(H, p.mu, dtype=np.float64)
    ds_mon = ds_base.copy()
    ds_mon[0] += 0.01
    yb = simulate_ge_4d_young_path(sol, ds_base, n_burn=180, n_rp_hist=n_rp_hist)
    ym = simulate_ge_4d_young_path(sol, ds_mon, n_burn=180, n_rp_hist=n_rp_hist)
    irf_c = 100.0 * (ym["c"] - yb["c"])

    pt_h0 = {}
    for s_lbl, tau_v in (("+5%", 0.05), ("-5%", -0.05), ("+10%", 0.10), ("-10%", -0.10)):
        ys = simulate_ge_4d_young_path(
            sol, ds_base, common_cost_path=np.full(H, tau_v, dtype=np.float64),
            n_burn=180, n_rp_hist=n_rp_hist,
        )
        pt_h0[s_lbl] = float((ys["log_P"][0] - yb["log_P"][0]) / tau_v) * 100.0

    rec = {
        "psi_rev": round(psi_rev, 6),
        "implied_menu_cost_usd": round(psi_rev * 100_000.0, 1),
        "freq_monthly_pct": round(freq_pct, 3),
        "mean_abs_dp_pct": round(abs_dp_pct, 3),
        "frac_up_pct": round(frac_up_pct, 2),
        "kurtosis_all2016": round(kurt, 3),
        "var_c_x1e4": round(var_c_x1e4, 4),
        "irf_h0_pct": round(float(irf_c[0]), 4),
        "irf_12m": round(float(np.sum(irf_c[:12])), 4),
        "irf_36m": round(float(np.sum(irf_c[:36])), 4),
        "irf_60m": round(float(np.sum(irf_c[:60])), 4),
        "irf_hl_months": round(float(_compute_half_life(irf_c)), 3),
        "asym_5pct_h0": round(pt_h0["+5%"] / max(pt_h0["-5%"], 1e-6), 3),
        "asym_10pct_h0": round(pt_h0["+10%"] / max(pt_h0["-10%"], 1e-6), 3),
        "pt_h0_pct": {k: round(v, 2) for k, v in pt_h0.items()},
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    print(
        f"  psi={psi_rev:.4f} (${psi_rev*1e5:,.0f}) -> freq={freq_pct:.2f}%, |dp|={abs_dp_pct:.2f}%, "
        f"Kurt={kurt:.2f}, V(C)={var_c_x1e4:.3f} | IRF h0={irf_c[0]:.3f}%, 12m={rec['irf_12m']:.3f}, "
        f"36m={rec['irf_36m']:.3f}, HL={rec['irf_hl_months']:.2f}m | ±5%={rec['asym_5pct_h0']}x, ±10%={rec['asym_10pct_h0']}x ({rec['elapsed_s']}s)",
        flush=True,
    )
    return rec


def main() -> None:
    target_freq = 5.41
    print(f"=== [Zero-API] Calibrating Continuous RE to freq={target_freq:.2f}% ===", flush=True)
    # Try psi=0.065 first, then bisect cleanly
    lo, hi = 0.040, 0.140
    trials = []
    r0 = _eval_re_at_psi(0.068)
    trials.append(r0)
    if r0["freq_monthly_pct"] > target_freq:
        lo = 0.068
    else:
        hi = 0.068
    for _ in range(3):
        if abs(trials[-1]["freq_monthly_pct"] - target_freq) <= 0.12:
            break
        psi_try = 0.5 * (lo + hi)
        r = _eval_re_at_psi(psi_try)
        trials.append(r)
        if r["freq_monthly_pct"] > target_freq:
            lo = psi_try
        else:
            hi = psi_try

    best = min(trials, key=lambda x: abs(x["freq_monthly_pct"] - target_freq))
    out = {"target_freq_pct": target_freq, "best_match": best, "trials": trials}
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[DONE] Best RE freq-matched: {best} -> {OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
