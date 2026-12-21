"""
MenuLLM — 零 API 纯理论 RE 离散分类档位无损逼近曲线 (eval_re_discrete_menu_curve.py)
=================================================================================
目标：
  把「分类选择应该定几个档位、为什么不能太少也不能太多」从主观拍脑袋变成
  可量化、可复现的纯理论数值准则（Lossless Discretization Bound）。

在完全锁定的 Model C (rho099, s_m=0.70, psi_rev=0.021168 / $2,117) 环境下，
对比连续调价解（continuous）与 6 组镜像对称离散菜单：
  - K=5  (超粗):       [-15, -5, 0, +5, +15]
  - K=7  (封顶15%):    [-15, -10, -5, 0, +5, +10, +15]
  - K=9  (5%商业整数): [-20, -15, -10, -5, 0, +5, +10, +15, +20]
  - K=11 (自然步长):   [-20, -15, -10, -5, -2, 0, +2, +5, +10, +15, +20]
  - K=11 (原版加密):   [-20, -15, -10, -6, -3, 0, +3, +6, +10, +15, +20]
  - K=15 (超密):       [-20, -16, -12, -9, -6, -4, -2, 0, +2, +4, +6, +9, +12, +16, +20]

逐组精准计算：
  1. 稳态月调价频率、平均单次调幅 |dp|、涨价占比、调幅峰度 (Alvarez et al. 2016)、Var(C)*1e4；
  2. 非零调价触及菜单外边界比例 (boundary_hit_pct)；
  3. +1% 永久名义总需求冲击的累计 36m 产出乘数 IRF_36m 与半衰期 HL；
  4. 永久 ±5% / ±10% 共同成本首月传导非对称比；
  5. 相对连续 RE 解的各项绝对与相对误差，判定最小无损档位数 K*。

结果归档至：
  99_探索性实验与归档/03_诊断消融_思考深度与历史记忆/re_discrete_menu_curve_summary.json
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import time
from dataclasses import replace
from typing import Any, Dict, List, Tuple

import numpy as np

CODE_DIR = pathlib.Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from behavioral_ge_solver import _compute_half_life, model_c_rho099_params
from ge_4d_persistent_solver import (
    make_re_policy_fn,
    simulate_ge_4d_young_path,
    solve_ge_4d,
)

ARCH_DIAG_DIR = (
    CODE_DIR.parent
    / "99_探索性实验与归档"
    / "03_诊断消融_思考深度与历史记忆"
)
OUT_PATH = ARCH_DIAG_DIR / "re_discrete_menu_curve_summary.json"

MENU_SPECS: List[Tuple[str, str, Tuple[float, ...]]] = [
    ("continuous", "continuous", ()),
    ("K5_coarse", "discrete_11", (-0.15, -0.05, 0.0, 0.05, 0.15)),
    ("K7_cap15", "discrete_11", (-0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15)),
    ("K9_step5", "discrete_11", (-0.20, -0.15, -0.10, -0.05, 0.0, 0.05, 0.10, 0.15, 0.20)),
    ("K11_natural", "discrete_11", (-0.20, -0.15, -0.10, -0.05, -0.02, 0.0, 0.02, 0.05, 0.10, 0.15, 0.20)),
    ("K11_orig", "discrete_11", (-0.20, -0.15, -0.10, -0.06, -0.03, 0.0, 0.03, 0.06, 0.10, 0.15, 0.20)),
    ("K15_dense", "discrete_11", (-0.20, -0.16, -0.12, -0.09, -0.06, -0.04, -0.02, 0.0, 0.02, 0.04, 0.06, 0.09, 0.12, 0.16, 0.20)),
]


def _compute_kurtosis_and_boundary(sol) -> Tuple[float, float, float]:
    """在稳态分布 M_a 上用精确 RE 策略计算非零调幅的 Alvarez et al. (2016) 峰度与边界触及占比。"""
    p = sol.params
    policy_fn = make_re_policy_fn(sol)
    M_coarse = sol.Q_dist.sum(axis=(0, 1))
    M_coarse = M_coarse / M_coarse.sum()
    M_a = sol.Proba.T @ M_coarse

    a_grid, rp_grid = sol.a_grid, sol.rp_grid
    n_a, n_rp = M_a.shape
    a_all = np.repeat(a_grid, n_rp)
    rp_all = np.tile(rp_grid, n_a)
    w_all = M_a.ravel()
    mask = w_all > 1e-14
    w = w_all[mask] / w_all[mask].sum()
    rp_pre = rp_all[mask] - p.mu
    rp_new, adj = policy_fn(p.mu, sol.ss.log_C_ss, a_all[mask], rp_pre)

    adj_w = w * (adj == 1)
    tot_f = float(adj_w.sum())
    if tot_f <= 1e-12:
        return float("nan"), 0.0, 0.0
    dp = rp_new - rp_pre
    m2 = float(np.sum(adj_w * (dp ** 2))) / tot_f
    m4 = float(np.sum(adj_w * (dp ** 4))) / tot_f
    kurt = m4 / max(m2 * m2, 1e-18)
    abs_dp = np.abs(dp)
    if p.action_mode == "continuous":
        gt_20 = float(np.sum(adj_w * (abs_dp > 0.20))) / tot_f * 100.0
        bnd_hit = gt_20
    else:
        max_edge = max(abs(x) for x in p.discrete_menu)
        bnd_hit = float(np.sum(adj_w * (abs_dp >= max_edge - 1e-6))) / tot_f * 100.0
        gt_20 = float(np.sum(adj_w * (abs_dp > 0.20))) / tot_f * 100.0
    return kurt, bnd_hit, gt_20


def eval_one_menu(label: str, action_mode: str, menu_vals: Tuple[float, ...], n_rp_hist: int = 481) -> Dict[str, Any]:
    t0 = time.perf_counter()
    p = model_c_rho099_params(action_mode=action_mode)
    if action_mode != "continuous":
        p = replace(p, discrete_menu=menu_vals)
    sol = solve_ge_4d(p, verbose=False)

    # 1. Antithetic stochastic steady-state moments (T=600, burn=120)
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
    kurt, bnd_hit_pct, _ = _compute_kurtosis_and_boundary(sol)

    # 2. +1% permanent monetary shock IRF (H=72)
    H = 72
    ds_base = np.full(H, p.mu, dtype=np.float64)
    ds_mon = ds_base.copy()
    ds_mon[0] += 0.01
    yb = simulate_ge_4d_young_path(sol, ds_base, n_burn=180, n_rp_hist=n_rp_hist)
    ym = simulate_ge_4d_young_path(sol, ds_mon, n_burn=180, n_rp_hist=n_rp_hist)
    irf_c = 100.0 * (ym["c"] - yb["c"])
    irf_36m = float(np.sum(irf_c[:36]))
    irf_hl = float(_compute_half_life(irf_c))

    # 3. Permanent +-5% and +-10% common cost pass-through asymmetry at h=0
    pt_h0: Dict[str, float] = {}
    for s_lbl, tau_v in (("+5%", 0.05), ("-5%", -0.05), ("+10%", 0.10), ("-10%", -0.10)):
        ys = simulate_ge_4d_young_path(
            sol, ds_base, common_cost_path=np.full(H, tau_v, dtype=np.float64),
            n_burn=180, n_rp_hist=n_rp_hist,
        )
        pt_h0[s_lbl] = float((ys["log_P"][0] - yb["log_P"][0]) / tau_v) * 100.0

    asym_5 = pt_h0["+5%"] / max(pt_h0["-5%"], 1e-6)
    asym_10 = pt_h0["+10%"] / max(pt_h0["-10%"], 1e-6)
    elapsed = time.perf_counter() - t0
    rec = {
        "label": label,
        "k_options": 0 if action_mode == "continuous" else len(menu_vals),
        "menu_pct": [] if action_mode == "continuous" else [int(round(x * 100)) for x in menu_vals],
        "freq_monthly_pct": round(freq_pct, 3),
        "mean_abs_dp_pct": round(abs_dp_pct, 3),
        "frac_up_pct": round(frac_up_pct, 2),
        "kurtosis_all2016": round(kurt, 3),
        "boundary_hit_pct": round(bnd_hit_pct, 2),
        "var_c_x1e4": round(var_c_x1e4, 4),
        "irf_36m": round(irf_36m, 4),
        "irf_hl_months": round(irf_hl, 3),
        "asym_5pct_h0": round(asym_5, 3),
        "asym_10pct_h0": round(asym_10, 3),
        "pt_h0_pct": {k: round(v, 2) for k, v in pt_h0.items()},
        "ks_iters": int(sol.ks_iters),
        "elapsed_s": round(elapsed, 1),
    }
    print(
        f"  [{label:11s}] K={rec['k_options']:2d} | freq={freq_pct:.2f}%, |dp|={abs_dp_pct:.2f}%, "
        f"Kurt={kurt:.2f}, bnd={bnd_hit_pct:.1f}%, V(C)={var_c_x1e4:.3f} | "
        f"IRF36={irf_36m:.3f}, HL={irf_hl:.2f}m | ±5%={asym_5:.2f}x, ±10%={asym_10:.2f}x ({elapsed:.1f}s)",
        flush=True,
    )
    return rec


def main() -> None:
    t0 = time.perf_counter()
    print("=== [Zero-API] 纯理论 Model C RE 离散分类档位无损逼近曲线 (K=5..15 vs Continuous) ===", flush=True)
    rows: List[Dict[str, Any]] = []
    for label, mode, mvals in MENU_SPECS:
        rows.append(eval_one_menu(label, mode, mvals))

    base = rows[0]
    for r in rows[1:]:
        r["err_vs_continuous"] = {
            "dfreq_pp": round(r["freq_monthly_pct"] - base["freq_monthly_pct"], 3),
            "dabs_dp_pp": round(r["mean_abs_dp_pct"] - base["mean_abs_dp_pct"], 3),
            "dkurt_rel_pct": round(100.0 * (r["kurtosis_all2016"] - base["kurtosis_all2016"]) / base["kurtosis_all2016"], 2),
            "dvar_c_rel_pct": round(100.0 * (r["var_c_x1e4"] - base["var_c_x1e4"]) / base["var_c_x1e4"], 2),
            "dirf36_rel_pct": round(100.0 * (r["irf_36m"] - base["irf_36m"]) / base["irf_36m"], 2),
            "dasym5_rel_pct": round(100.0 * (r["asym_5pct_h0"] - base["asym_5pct_h0"]) / base["asym_5pct_h0"], 2),
            "dasym10_rel_pct": round(100.0 * (r["asym_10pct_h0"] - base["asym_10pct_h0"]) / base["asym_10pct_h0"], 2),
            "passes_lossless_gate": bool(
                abs(r["freq_monthly_pct"] - base["freq_monthly_pct"]) <= 0.25
                and abs(r["mean_abs_dp_pct"] - base["mean_abs_dp_pct"]) <= 0.25
                and abs(100.0 * (r["irf_36m"] - base["irf_36m"]) / base["irf_36m"]) <= 5.0
                and r["boundary_hit_pct"] <= 3.0
            ),
        }

    out = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "psi_rev": 0.021168,
            "menu_cost_usd": 2117.0,
            "lossless_gate_definition": "|dfreq|<=0.25pp, |d|dp||<=0.25pp, |dIRF36|<=5%, boundary_hit<=3%",
        },
        "rows": rows,
    }
    ARCH_DIAG_DIR.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nSaved -> {OUT_PATH} (total {out['meta']['elapsed_s']}s)", flush=True)


if __name__ == "__main__":
    main()
