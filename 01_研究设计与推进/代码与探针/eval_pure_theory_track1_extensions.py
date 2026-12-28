"""
MenuLLM — 四套纯理论 GE-v4 赛道一新增扩展指标补算（Zero-API，直接加载 ge_v4_policies.npz）
============================================================================================
不重新求解贝尔曼方程或 Krusell-Smith 不动点，直接从封版 ge_v4_policies.npz 重建
RE / CD / DE / DE+CD 四套标准一般均衡基准，补算两项新增赛道一对照指标：
  1. 货币冲击「扩张 vs 紧缩」不对称与「小冲击 vs 大冲击」非线性衰减曲线
     shock_pct in [-5.0, -2.0, -1.0, -0.6, +0.5, +0.6, +1.0, +2.0, +5.0]
  2. 高通胀环境（10%/年 持久高通胀准稳态）vs 低通胀稳态（3.36%/年）的
     月调价频率跃升、菲利普斯曲线首月物价传导斜率与 36m 货币乘数缩水幅度。

同时自动核验 +0.6% 脉冲与 ge_v4_master_summary.json 中封版 CIR36 零误差对齐。
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

CODE_DIR = pathlib.Path(__file__).resolve().parent
OUT_DIR = CODE_DIR.parent / "实验输出"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from behavioral_ge_solver import (
    BehavioralGE4DSolution,
    _compute_half_life,
    model_c_rho099_params,
    simulate_behavioral_young_path,
)
from ge_4d_persistent_solver import (
    GE4DSolution,
    _interp2_surf,
    _solve_period_clearing,
    _smooth_young_eval_continuous,
    _smooth_young_push_continuous,
    _tauchen_1d,
    build_policy_tensors,
    compute_steady_state,
    forecast_12m_inflation_ge,
    solve_public_kalman,
)

CANONICAL_VARIANTS: Tuple[str, ...] = (
    "re_rho099",
    "cog_mq085",
    "diag_theta05",
    "diag_cog_05_085",
)

SHOCK_SIZES_PCT: Tuple[float, ...] = (-5.0, -2.0, -1.0, -0.6, 0.5, 0.6, 1.0, 2.0, 5.0)


def load_ge_v4_variant(
    variant: str,
    master: Dict[str, Any],
    npz: Any,
) -> BehavioralGE4DSolution:
    """从 ge_v4_master_summary.json 与 ge_v4_policies.npz 无损重建封版 BehavioralGE4DSolution。"""
    vinfo = master["variants"][variant]
    pre = f"beh_{variant}"
    psi_rev = float(vinfo["calibration"]["psi_rev"])
    theta_diag = float(vinfo["theta_diag"])
    m_cog = float(vinfo["m_cog_monthly"])
    diag_j_lag = int(vinfo.get("diag_j_lag", 1))

    p = model_c_rho099_params(psi_rev=psi_rev)
    ss = compute_steady_state(p)
    kal = solve_public_kalman(p)

    z_grid = np.asarray(npz[f"{pre}_z_grid"], dtype=np.float64)
    rad_grid = np.asarray(npz[f"{pre}_rad_grid"], dtype=np.float64)
    a_grid = np.asarray(npz[f"{pre}_a_grid"], dtype=np.float64)
    rp_grid = np.asarray(npz[f"{pre}_rp_grid"], dtype=np.float64)
    G_surf = np.asarray(npz[f"{pre}_G_surf"], dtype=np.float64)
    F_rp = np.asarray(npz[f"{pre}_F_rp"], dtype=np.float64)
    d_pol = np.asarray(npz[f"{pre}_d_pol"], dtype=np.int8)
    EV = np.asarray(npz[f"{pre}_EV"], dtype=np.float64)
    F12_pi_surf = np.asarray(npz[f"{pre}_F12_pi_surf"], dtype=np.float64)
    M_erg_hist = np.asarray(npz[f"{pre}_M_erg_hist"], dtype=np.float64)

    Proba = _tauchen_1d(p.rho_a, p.sigma_nu, a_grid)
    pi_a = np.full(a_grid.shape[0], 1.0 / a_grid.shape[0], dtype=np.float64)
    for _ in range(500):
        pi_a = pi_a @ Proba
    Q_init = np.zeros((1, 1, a_grid.shape[0], rp_grid.shape[0]), dtype=np.float64)
    Q_init[0, 0, :, int(np.argmin(np.abs(rp_grid)))] = pi_a

    c_ss_det = float(vinfo["steady_continuous"].get("c_ss_det", ss.log_C_ss))
    sol = GE4DSolution(
        params=p,
        ss=ss,
        kalman=kal,
        z_grid=z_grid,
        rad_grid=rad_grid,
        a_grid=a_grid,
        rp_grid=rp_grid,
        Proba=Proba,
        G_surf=G_surf,
        G_err=np.zeros_like(G_surf),
        V=np.zeros_like(EV),
        F_rp=F_rp,
        d_pol=d_pol,
        Q_dist=Q_init,
        ks_iters=int(vinfo["steady_continuous"]["ks_iters"]),
        max_g_err=float(vinfo["steady_continuous"]["max_g_err"]),
        weighted_g_err=float(vinfo["steady_continuous"]["weighted_g_err"]),
        bellman_residual=float(vinfo["steady_continuous"]["bellman_residual"]),
        solve_seconds=float(vinfo["steady_continuous"]["solve_seconds"]),
        EV=EV,
        c_ss_det=c_ss_det,
        F12_pi_surf=F12_pi_surf,
        f12_m_cog=m_cog,
        M_erg_hist=M_erg_hist,
    )
    bsol = BehavioralGE4DSolution(
        variant=variant,
        theta_diag=theta_diag,
        m_cog=m_cog,
        sol=sol,
        freq_Q=float(vinfo["steady_continuous"]["freq_Q"]),
        mean_abs_dp_Q=float(vinfo["steady_continuous"]["mean_abs_dp_Q"]),
        var_c_Q_x1e4=float(vinfo["steady_continuous"]["var_c_Q_x1e4"]),
        diag_j_lag=diag_j_lag,
    )
    return bsol


def _summarize_impulse(
    yt: Dict[str, np.ndarray],
    yb: Dict[str, np.ndarray],
    shock_log: float,
) -> Dict[str, Any]:
    """按单位 1% 冲击归一化：正向与负向冲击均报告每 1% 冲击的产出响应（正值代表同方向真实效应）。"""
    # 归一化到同方向每 1% 冲击：shock=+0.01 时 dc>0 => +100% 为完全刚性；
    # shock=-0.01 时 dc<0 => dc/shock > 0，同样 +100% 为完全刚性，直接可比扩张 vs 紧缩。
    irf_c_norm = 100.0 * (yt["c"] - yb["c"]) / shock_log
    irf_p_norm = 100.0 * (yt["log_P"] - yb["log_P"]) / shock_log
    irf_pi_h0_norm = 100.0 * (yt["pi"][0] - yb["pi"][0]) / shock_log
    return {
        "shock_pct": round(shock_log * 100.0, 4),
        "h0_output_share_pct": float(irf_c_norm[0]),
        "h0_price_pass_through_pct": float(irf_pi_h0_norm),
        "h0_freq_pct": float(yt["freq"][0] * 100.0),
        "base_freq_pct": float(yb["freq"][0] * 100.0),
        "cum_output_mult_12m": float(np.sum(irf_c_norm[:12]) / 100.0),
        "cum_output_mult_36m": float(np.sum(irf_c_norm[:36]) / 100.0),
        "cum_output_mult_60m": float(np.sum(irf_c_norm[:60]) / 100.0),
        "cum_output_mult_180m": float(np.sum(irf_c_norm[:180]) / 100.0),
        "cum_pos_mult_180m": float(np.sum(irf_c_norm[irf_c_norm > 0.0]) / 100.0),
        "cum_neg_mult_180m": float(np.sum(irf_c_norm[irf_c_norm < 0.0]) / 100.0),
        "half_life_months": float(_compute_half_life(irf_c_norm[:72])),
        "irf_c_norm_24m": [round(float(x), 4) for x in irf_c_norm[:24]],
        "irf_p_norm_24m": [round(float(x), 4) for x in irf_p_norm[:24]],
    }


def _simulate_regime_impulse(
    bsol: BehavioralGE4DSolution,
    regime_ann_pct: float,
    shock_log: float,
    n_pre_regime: int = 180,
    H: int = 180,
    n_rp_hist: int = 641,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    """先在 regime_ann_pct 持久增速下运行 n_pre_regime 个月进入高/低通胀环境，再施加一次 shock_log 冲击。"""
    ds_regime = (regime_ann_pct / 100.0) / 12.0
    ds_base = np.full(n_pre_regime + H, ds_regime, dtype=np.float64)
    ds_hit = ds_base.copy()
    ds_hit[n_pre_regime] += shock_log

    yb_full = simulate_behavioral_young_path(bsol, ds_base, n_burn=240, n_rp_hist=n_rp_hist)
    yt_full = simulate_behavioral_young_path(bsol, ds_hit, n_burn=240, n_rp_hist=n_rp_hist)

    sl = slice(n_pre_regime, n_pre_regime + H)
    yb = {k: v[sl] for k, v in yb_full.items() if isinstance(v, np.ndarray)}
    yt = {k: v[sl] for k, v in yt_full.items() if isinstance(v, np.ndarray)}
    # Re-anchor log_P at pre-shock month
    p0_b = float(yb_full["log_P"][n_pre_regime - 1])
    p0_t = float(yt_full["log_P"][n_pre_regime - 1])
    yb["log_P"] = yb["log_P"] - p0_b
    yt["log_P"] = yt["log_P"] - p0_t

    regime_info = {
        "regime_ann_pct": regime_ann_pct,
        "pre_months": n_pre_regime,
        "pre_shock_z_hat_ann_pct": float(yb_full["z_hat"][n_pre_regime - 1] * 1200.0),
        "pre_shock_z_act_ann_pct": float(yb_full["z_act"][n_pre_regime - 1] * 1200.0),
        "pre_shock_f12_pi_pct": float(yb_full["f12_pi"][n_pre_regime - 1] * 100.0),
        "pre_shock_pi_ann_pct": float(yb_full["pi"][n_pre_regime - 1] * 1200.0),
        "pre_shock_freq_pct": float(yb_full["freq"][n_pre_regime - 1] * 100.0),
        "pre_shock_mean_abs_dp_pct": float(yb_full["mean_abs_dp"][n_pre_regime - 1] * 100.0),
        "z_grid_hi_ann_pct": float(bsol.sol.z_grid[-1] * 1200.0),
    }
    return regime_info, _summarize_impulse(yt, yb, shock_log)


def main() -> None:
    t0 = time.perf_counter()
    master = json.loads((OUT_DIR / "ge_v4_master_summary.json").read_text(encoding="utf-8"))
    npz = np.load(OUT_DIR / "ge_v4_policies.npz")

    out: Dict[str, Any] = {
        "meta": {
            "source": "ge_v4_policies.npz + ge_v4_master_summary.json (zero VFI/KS re-solve)",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "shock_sizes_pct": list(SHOCK_SIZES_PCT),
            "high_inflation_regime_ann_pct": 10.0,
            "n_rp_hist": 641,
            "H": 180,
        },
        "variants": {},
    }

    H = 180
    for variant in CANONICAL_VARIANTS:
        tv = time.perf_counter()
        bsol = load_ge_v4_variant(variant, master, npz)
        p = bsol.sol.params
        ds_base = np.full(H, p.mu, dtype=np.float64)
        yb = simulate_behavioral_young_path(bsol, ds_base, n_burn=240, n_rp_hist=641)

        # 1. Monetary shocks: expansion vs contraction & small vs large nonlinearity
        shocks_res: Dict[str, Any] = {}
        for s_pct in SHOCK_SIZES_PCT:
            s_log = s_pct / 100.0
            ds_hit = ds_base.copy()
            ds_hit[0] += s_log
            yt = simulate_behavioral_young_path(bsol, ds_hit, n_burn=240, n_rp_hist=641)
            key = f"{s_pct:+.1f}pct"
            shocks_res[key] = _summarize_impulse(yt, yb, s_log)

        # Cross-verify +0.6% against sealed ge_v4_master_summary.json
        sealed_cir36 = float(master["variants"][variant]["monetary_irf"]["cum_output_mult_36m"])
        rebuilt_cir36 = float(shocks_res["+0.6pct"]["cum_output_mult_36m"])
        verify_diff = abs(rebuilt_cir36 - sealed_cir36)
        assert verify_diff < 1e-3, (
            f"Verification mismatch for {variant}: rebuilt={rebuilt_cir36:.6f} vs sealed={sealed_cir36:.6f}"
        )

        # Summary ratios
        asym_summary = {}
        for mag in (0.6, 1.0, 2.0, 5.0):
            kp, km = f"+{mag:.1f}pct", f"-{mag:.1f}pct"
            cir_p = shocks_res[kp]["cum_output_mult_36m"]
            cir_m = shocks_res[km]["cum_output_mult_36m"]
            h0p = shocks_res[kp]["h0_price_pass_through_pct"]
            h0m = shocks_res[km]["h0_price_pass_through_pct"]
            asym_summary[f"pm_{mag:.1f}pct"] = {
                "pos_cir36": round(cir_p, 4),
                "neg_cir36": round(cir_m, 4),
                "neg_over_pos_cir36": round(cir_m / max(cir_p, 1e-9), 4),
                "pos_h0_pi_pct": round(h0p, 2),
                "neg_h0_pi_pct": round(h0m, 2),
                "pos_over_neg_h0_pi": round(h0p / max(h0m, 1e-9), 4),
            }

        nonlin_summary = {
            "cir36_by_pos_size": {
                k: round(shocks_res[k]["cum_output_mult_36m"], 4)
                for k in ("+0.5pct", "+0.6pct", "+1.0pct", "+2.0pct", "+5.0pct")
            },
            "h0_pi_by_pos_size_pct": {
                k: round(shocks_res[k]["h0_price_pass_through_pct"], 2)
                for k in ("+0.5pct", "+0.6pct", "+1.0pct", "+2.0pct", "+5.0pct")
            },
            "large5_over_small05_cir36": round(
                shocks_res["+5.0pct"]["cum_output_mult_36m"]
                / max(shocks_res["+0.5pct"]["cum_output_mult_36m"], 1e-9),
                4,
            ),
            "large2_over_small05_cir36": round(
                shocks_res["+2.0pct"]["cum_output_mult_36m"]
                / max(shocks_res["+0.5pct"]["cum_output_mult_36m"], 1e-9),
                4,
            ),
        }

        # 2. High-inflation (10%/yr) Phillips-curve steepening vs low-inflation (3.36%/yr)
        hi_info_06, hi_imp_06 = _simulate_regime_impulse(bsol, 10.0, 0.006, n_pre_regime=180, H=H, n_rp_hist=641)
        _, hi_imp_10 = _simulate_regime_impulse(bsol, 10.0, 0.010, n_pre_regime=180, H=H, n_rp_hist=641)
        lo_freq = float(yb["freq"][0] * 100.0)
        hi_freq = float(hi_info_06["pre_shock_freq_pct"])
        phillips_steepening = {
            "low_inflation_336_freq_pct": round(lo_freq, 3),
            "high_inflation_1000_info": hi_info_06,
            "freq_surge_ratio_10pct_over_336": round(hi_freq / max(lo_freq, 1e-9), 4),
            "shock_06pct_low_vs_high": {
                "low_h0_pi_pct": round(shocks_res["+0.6pct"]["h0_price_pass_through_pct"], 2),
                "high_h0_pi_pct": round(hi_imp_06["h0_price_pass_through_pct"], 2),
                "h0_pi_steepening_ratio": round(
                    hi_imp_06["h0_price_pass_through_pct"]
                    / max(shocks_res["+0.6pct"]["h0_price_pass_through_pct"], 1e-9),
                    4,
                ),
                "low_cir36": round(shocks_res["+0.6pct"]["cum_output_mult_36m"], 4),
                "high_cir36": round(hi_imp_06["cum_output_mult_36m"], 4),
                "cir36_high_over_low": round(
                    hi_imp_06["cum_output_mult_36m"]
                    / max(shocks_res["+0.6pct"]["cum_output_mult_36m"], 1e-9),
                    4,
                ),
            },
            "shock_10pct_low_vs_high": {
                "low_h0_pi_pct": round(shocks_res["+1.0pct"]["h0_price_pass_through_pct"], 2),
                "high_h0_pi_pct": round(hi_imp_10["h0_price_pass_through_pct"], 2),
                "h0_pi_steepening_ratio": round(
                    hi_imp_10["h0_price_pass_through_pct"]
                    / max(shocks_res["+1.0pct"]["h0_price_pass_through_pct"], 1e-9),
                    4,
                ),
                "low_cir36": round(shocks_res["+1.0pct"]["cum_output_mult_36m"], 4),
                "high_cir36": round(hi_imp_10["cum_output_mult_36m"], 4),
                "cir36_high_over_low": round(
                    hi_imp_10["cum_output_mult_36m"]
                    / max(shocks_res["+1.0pct"]["cum_output_mult_36m"], 1e-9),
                    4,
                ),
            },
            "high_regime_impulses": {
                "+0.6pct": hi_imp_06,
                "+1.0pct": hi_imp_10,
            },
        }

        out["variants"][variant] = {
            "verify_plus06_cir36_diff": round(verify_diff, 6),
            "monetary_shocks": shocks_res,
            "expansion_vs_contraction": asym_summary,
            "small_vs_large_nonlinearity": nonlin_summary,
            "high_inflation_phillips_steepening": phillips_steepening,
            "elapsed_seconds": round(time.perf_counter() - tv, 2),
        }
        print(
            f"[{variant}] verify_diff={verify_diff:.6f} | "
            f"CIR36(-1%/+1%)={asym_summary['pm_1.0pct']['neg_cir36']:.3f}/{asym_summary['pm_1.0pct']['pos_cir36']:.3f} "
            f"(neg/pos={asym_summary['pm_1.0pct']['neg_over_pos_cir36']:.3f}x) | "
            f"CIR36(+0.5/+2/+5%)={nonlin_summary['cir36_by_pos_size']['+0.5pct']:.3f}/"
            f"{nonlin_summary['cir36_by_pos_size']['+2.0pct']:.3f}/"
            f"{nonlin_summary['cir36_by_pos_size']['+5.0pct']:.3f} | "
            f"10% inf freq={lo_freq:.2f}%->{hi_freq:.2f}% ({phillips_steepening['freq_surge_ratio_10pct_over_336']:.2f}x), "
            f"h0_pi(+1%)={shocks_res['+1.0pct']['h0_price_pass_through_pct']:.1f}%->{hi_imp_10['h0_price_pass_through_pct']:.1f}% "
            f"({time.perf_counter() - tv:.1f}s)",
            flush=True,
        )

    out["meta"]["total_seconds"] = round(time.perf_counter() - t0, 2)
    out_path = OUT_DIR / "pure_theory_track1_extensions_v4.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {out_path} in {out['meta']['total_seconds']:.2f}s", flush=True)


if __name__ == "__main__":
    main()
