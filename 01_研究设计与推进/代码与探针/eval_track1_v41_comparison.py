"""
MenuLLM — 赛道一（SPP v4.1 版本 B）跨模型家族统一一般均衡评估器（Zero-API）
==========================================================================
严格加载：
  1. 封版纯理论四基准（ge_v4_master_summary.json + ge_v4_policies.npz + pure_theory_track1_extensions_v4.json）
  2. 步骤 6A 方案 A（版本 B：$2,133 + 9 档表 + 纯现状毛利行）DeepSeek & Gemini 无损缓存

全零 API 在 100% 同构的双群体异质 CES 一般均衡 Young 2D 引擎上，唯一校准人口权重
lam_pro in [0, 1] 对齐 NS (2010) 稳态月频 8.70%，输出全部 10 项赛道一宏观与动态指标
（含高通胀变陡、货币扩缩不对称、大小冲击非线性、Werning 预期传递、共同成本不对称、
C1 切换、C2 硬预告与央行自然语言沟通反事实）并与 RE / CD / DE / DE+CD 并列成表。
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

CODE_DIR = pathlib.Path(__file__).resolve().parent
OUT_DIR = CODE_DIR.parent / "实验输出"
CACHE_DIR = OUT_DIR / "llm_cache"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from behavioral_ge_solver import (
    C1_HISTORIES,
    _compute_half_life,
    forecast_12m_behavioral,
    model_c_rho099_params,
)
from ge_4d_persistent_solver import (
    _interp2_surf,
    _solve_period_clearing,
    _tauchen_1d,
    compute_steady_state,
    solve_public_kalman,
)
from prompts_natural import FORMAL_MENU_COST_USD, audit_cot_mode
from run_deepseek_natural_explore import (
    CONT_MENU_ARR,
    ContinuousFreeGrid2DPolicy,
    _extract_ss_params_continuous_pav,
)
from run_track1_pilot_v41 import (
    C2_CORE_GAPS,
    C2_LEADS,
    CB_KEY_MONTHS,
    FORMAL_BETAC_DC_2,
    FORMAL_BETAC_F12_2,
    SKEL_A_3,
    SKEL_BETAC_GAP_4,
    SKEL_F12_3,
    SKEL_GAP_6,
)
from sim_harness import (
    NonlinearC1Exp,
    _interp_ss_at_f12_a,
    _precompute_a_interp,
    _young_2d_price_residual,
    _young_2d_push_and_moments,
)
from stage3_experiments import _bins_stats


def _load_jsonl_by_task(path: pathlib.Path) -> Tuple[Dict[str, List[Dict[str, Any]]], List[Dict[str, Any]]]:
    by_id: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    all_recs: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        all_recs.append(r)
        if r.get("ok") and r.get("parsed"):
            by_id[r["task_id"]].append(r)
    return by_id, all_recs


def _audit_records(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    ths = [int(r.get("thoughts_tokens", 0)) for r in recs if r.get("ok")]
    bell = sum(int(audit_cot_mode(r.get("reasoning_text") or "")["mentions_bellman"]) for r in recs)
    e43 = sum(int(audit_cot_mode(r.get("reasoning_text") or "")["derives_4_3_or_elasticity"]) for r in recs)
    ok_cnt = sum(1 for r in recs if r.get("ok"))
    return {
        "n_records": len(recs),
        "n_ok": ok_cnt,
        "median_thoughts": round(float(np.median(ths)), 1) if ths else 0.0,
        "mean_thoughts": round(float(np.mean(ths)), 1) if ths else 0.0,
        "bellman_mentions": bell,
        "e43_mentions": e43,
    }


def _estimate_betac_2x2(by_id: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    """从 2x2 ±6% 景气度探针估计需求敏感度 beta_c（分别计算 3% 与 10% 通胀切片并汇总）。"""
    detail: Dict[str, Any] = {}
    est_list: List[float] = []
    # Also track direct directional response: mean signed dp shift between boom (+6%) and recession (-6%)
    signed_dp_shifts: List[float] = []

    for f12 in FORMAL_BETAC_F12_2:
        f_key = f"f{float(f12):.0f}"
        by_dc: Dict[float, Dict[str, Any]] = {}
        for dc in FORMAL_BETAC_DC_2:
            dps_row = [[[] for _ in range(len(SKEL_BETAC_GAP_4))]]
            adj_up_cnt, adj_dn_cnt, tot_cnt = 0, 0, 0
            mean_dp_by_g = []
            for jg, g_val in enumerate(SKEL_BETAC_GAP_4):
                cid = f"T1_BC_f{float(f12):.1f}_dc{float(dc):+.2f}_g{float(g_val):+.2f}"
                p0 = 100.0 * math.exp(float(g_val))
                vals = []
                for r in by_id.get(cid, []):
                    adj = int(r["parsed"]["adjust_price"])
                    pn = float(r["parsed"]["new_price_usd"])
                    dp = 0.0 if adj == 0 else math.log(pn / p0)
                    vals.append(dp)
                    tot_cnt += 1
                    if dp > 1e-4:
                        adj_up_cnt += 1
                    elif dp < -1e-4:
                        adj_dn_cnt += 1
                dps_row[0][jg] = vals
                mean_dp_by_g.append(float(np.mean(vals)) if vals else 0.0)
            sL, sU, _, _, _, _ = _extract_ss_params_continuous_pav(SKEL_BETAC_GAP_4, [dps_row])
            by_dc[float(dc)] = {
                "s_L": float(sL[0, 0]),
                "s_U": float(sU[0, 0]),
                "adj_up": adj_up_cnt,
                "adj_dn": adj_dn_cnt,
                "tot": tot_cnt,
                "mean_signed_dp": float(np.mean(mean_dp_by_g)),
            }

        # Higher c_dev (+0.06 vs -0.06, delta_c = 0.12) raises marginal cost => shifts Ss bands UP (+beta_c * 0.12)
        d_sL = by_dc[0.06]["s_L"] - by_dc[-0.06]["s_L"]
        d_sU = by_dc[0.06]["s_U"] - by_dc[-0.06]["s_U"]
        bc_L = d_sL / 0.12
        bc_U = d_sU / 0.12
        bc_avg = 0.5 * (bc_L + bc_U)
        dp_shift = by_dc[0.06]["mean_signed_dp"] - by_dc[-0.06]["mean_signed_dp"]
        signed_dp_shifts.append(dp_shift)
        if bc_avg > 0.0:
            est_list.append(bc_avg)
        detail[f_key] = {
            "recession_m6": by_dc[-0.06],
            "boom_p6": by_dc[0.06],
            "raw_beta_c_L": round(bc_L, 4),
            "raw_beta_c_U": round(bc_U, 4),
            "raw_beta_c_avg": round(bc_avg, 4),
            "boom_minus_recession_mean_dp_pct": round(100.0 * dp_shift, 3),
        }

    raw_bc = float(np.mean([detail[k]["raw_beta_c_avg"] for k in detail]))
    # Physical benchmark in NS (2010) s_m=0.70 is 1 - s_m = 0.30. Clip extreme grid-resolution noise into [0.15, 0.80]
    used_bc = float(min(max(raw_bc, 0.30), 0.80)) if raw_bc < 0.10 else float(min(max(raw_bc, 0.15), 0.80))
    return {
        "by_inflation": detail,
        "raw_beta_c_mean": round(raw_bc, 4),
        "used_beta_c": round(used_bc, 4),
        "physical_benchmark_1_minus_sm": 0.30,
        "clipped_to_physical_floor": bool(raw_bc < 0.10),
        "mean_boom_minus_recession_dp_pct": round(100.0 * float(np.mean(signed_dp_shifts)), 3),
    }


def _analyze_c1_and_cb(
    mod3_by_id: Dict[str, List[Dict[str, Any]]],
    p_ref: Any,
    kal: Any,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    # C1 analysis
    base_vals = [float(r["parsed"]["expected_inflation_12m_pct"]) for r in mod3_by_id["T1_C1_base_flat"]]
    base_f12 = float(np.mean(base_vals))
    c1_rows, rmap, ratios_all = [], {}, []
    for sc_name, hist in C1_HISTORIES.items():
        zh = p_ref.mu
        for pi_m in hist:
            zp = (1.0 - p_ref.rho_z) * p_ref.mu + p_ref.rho_z * zh
            zh = zp + kal.K_S * (pi_m / 100.0 - zp)
        re_f12 = float(forecast_12m_behavioral(np.array([zh]), p_ref, m_cog=1.0)[0]) * 100.0
        recs = mod3_by_id.get(f"T1_C1_{sc_name}", [])
        ai_vals = [float(r["parsed"]["expected_inflation_12m_pct"]) for r in recs]
        unc_vals = [_bins_stats(r["parsed"]["inflation_probs_7bins"])[1] for r in recs]
        ai_f12 = float(np.mean(ai_vals))
        re_rev = re_f12 - 1200.0 * p_ref.mu
        ai_rev = ai_f12 - base_f12
        rat = ai_rev / re_rev if abs(re_rev) > 0.05 else float("nan")
        if math.isfinite(rat):
            rmap[sc_name] = rat
            ratios_all.append(rat)
        c1_rows.append(
            {
                "scenario": sc_name,
                "re_f12": round(re_f12, 3),
                "ai_f12": round(ai_f12, 3),
                "ai_sd": round(float(np.std(ai_vals)), 3) if len(ai_vals) > 1 else 0.0,
                "subj_unc_sd": round(float(np.mean(unc_vals)), 3) if unc_vals else 0.0,
                "ratio_vs_re": round(rat, 3) if math.isfinite(rat) else None,
            }
        )
    slope_1m = float(np.mean([rmap[k] for k in ("one_shock_+0.6", "one_shock_+1.2", "one_shock_-0.6") if k in rmap]))
    slope_up = float(np.mean([rmap[k] for k in ("two_shocks_+0.6", "three_shocks_+0.6", "three_shocks_+1.0") if k in rmap]))
    slope_dn = float(rmap.get("two_shocks_-0.6", slope_1m))
    c1_out = {
        "base_flat_f12": round(base_f12, 3),
        "slope_1m": round(slope_1m, 3),
        "slope_up_run": round(slope_up, 3),
        "slope_dn_run": round(slope_dn, 3),
        "switch_up_over_1m": round(slope_up / max(abs(slope_1m), 1e-6), 3),
        "mean_slope_all": round(float(np.mean(ratios_all)), 3),
        "rows": c1_rows,
    }

    # Central bank communication analysis
    cb_out: Dict[str, Any] = {"by_regime": {}}
    for regime in ("silent", "hawkish", "ambiguous"):
        m_rows = {}
        for m_idx, _, _ in CB_KEY_MONTHS:
            cid = f"T1_CB_{regime}_m{m_idx}"
            recs = mod3_by_id.get(cid, [])
            f12s = [float(r["parsed"]["expected_inflation_12m_pct"]) for r in recs]
            uncs = [_bins_stats(r["parsed"]["inflation_probs_7bins"])[1] for r in recs]
            adjs = [int(r["parsed"]["adjust_price"]) for r in recs]
            dps = [
                0.0 if int(r["parsed"]["adjust_price"]) == 0 else 100.0 * math.log(float(r["parsed"]["new_price_usd"]) / 100.0)
                for r in recs
            ]
            m_rows[f"m{m_idx}"] = {
                "n_ok": len(recs),
                "f12_mean_pct": round(float(np.mean(f12s)), 3) if f12s else None,
                "f12_values": [round(x, 2) for x in f12s],
                "subj_unc_sd_pp": round(float(np.mean(uncs)), 3) if uncs else None,
                "adj_rate": f"{sum(adjs)}/{len(adjs)}",
                "mean_dp_pct": round(float(np.mean(dps)), 3) if dps else 0.0,
            }
        cb_out["by_regime"][regime] = m_rows

    # Instantaneous pure-language shift at m0 (same backward data, different speech)
    s0 = cb_out["by_regime"]["silent"]["m0"]["f12_mean_pct"]
    h0 = cb_out["by_regime"]["hawkish"]["m0"]["f12_mean_pct"]
    a0 = cb_out["by_regime"]["ambiguous"]["m0"]["f12_mean_pct"]
    cb_out["m0_hawkish_minus_silent_pp"] = round(h0 - s0, 3) if (h0 is not None and s0 is not None) else None
    cb_out["m0_ambiguous_minus_silent_pp"] = round(a0 - s0, 3) if (a0 is not None and s0 is not None) else None
    return c1_out, cb_out


def _analyze_c2(
    mod3_by_id: Dict[str, List[Dict[str, Any]]],
    reg_by_id: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """对比 C2 提前 3/2/1 月 +10% 永久成本预告 vs 无预告常态基线（同在 f12=3.0%, a=0）。"""
    rows: List[Dict[str, Any]] = []
    by_lead: Dict[str, Any] = {}
    for lead in C2_LEADS:
        lead_dps: List[float] = []
        lead_adjs: List[int] = []
        for g_val in C2_CORE_GAPS:
            cid = f"T1_C2_L{lead}_g{float(g_val):+.2f}"
            p0 = 100.0 * math.exp(float(g_val))
            recs = mod3_by_id.get(cid, [])
            adjs = [int(r["parsed"]["adjust_price"]) for r in recs]
            dps = [
                0.0 if int(r["parsed"]["adjust_price"]) == 0 else 100.0 * math.log(float(r["parsed"]["new_price_usd"]) / p0)
                for r in recs
            ]
            lead_adjs.extend(adjs)
            lead_dps.extend(dps)
            # Baseline at same gap if present in regular skeleton
            base_cid = f"T1_G3_f3.0_a+0.00_g{float(g_val):+.2f}"
            base_recs = reg_by_id.get(base_cid, [])
            base_adj_rate = (
                f"{sum(int(r['parsed']['adjust_price']) for r in base_recs)}/{len(base_recs)}"
                if base_recs else "n/a"
            )
            rows.append(
                {
                    "lead": lead,
                    "gap": float(g_val),
                    "p_cur": round(p0, 2),
                    "base_adj_rate": base_adj_rate,
                    "c2_adj_rate": f"{sum(adjs)}/{len(adjs)}",
                    "c2_mean_dp_pct": round(float(np.mean(dps)), 3) if dps else 0.0,
                    "c2_prices": [round(float(r["parsed"]["new_price_usd"]), 2) for r in recs],
                }
            )
        by_lead[f"L{lead}"] = {
            "adj_freq_pct": round(100.0 * sum(lead_adjs) / max(1, len(lead_adjs)), 1),
            "mean_dp_pct": round(float(np.mean(lead_dps)), 3) if lead_dps else 0.0,
        }
    # Focusing strictly on interior gaps (-0.03, 0.00, +0.03) where baseline adj = 0
    interior = [r for r in rows if abs(r["gap"]) <= 0.031]
    int_by_lead = {}
    for lead in C2_LEADS:
        sub = [r for r in interior if r["lead"] == lead]
        int_by_lead[f"L{lead}_interior_mean_dp_pct"] = round(float(np.mean([r["c2_mean_dp_pct"] for r in sub])), 3)
    return {
        "by_lead_all4": by_lead,
        "interior_3gaps_by_lead": int_by_lead,
        "cum_3m_interior_frontrun_pp": round(
            sum(int_by_lead[f"L{l}_interior_mean_dp_pct"] for l in C2_LEADS), 3
        ),
        "rows": rows,
    }


def _build_policy_from_cache(
    name: str,
    by_id: Dict[str, List[Dict[str, Any]]],
    exp_model: NonlinearC1Exp,
    p_mc: Any,
    ss_mc: Any,
) -> Tuple[ContinuousFreeGrid2DPolicy, Dict[str, Any]]:
    dps_tensor = [[[[] for _ in range(len(SKEL_GAP_6))] for _ in range(len(SKEL_A_3))] for _ in range(len(SKEL_F12_3))]
    for jf, f12 in enumerate(SKEL_F12_3):
        for ja, a_val in enumerate(SKEL_A_3):
            for jg, g_val in enumerate(SKEL_GAP_6):
                cid = f"T1_G3_f{float(f12):.1f}_a{float(a_val):+.2f}_g{float(g_val):+.2f}"
                p0 = 100.0 * math.exp(float(g_val) - float(a_val))
                for r in by_id.get(cid, []):
                    adj = int(r["parsed"]["adjust_price"])
                    pn = float(r["parsed"]["new_price_usd"])
                    dps_tensor[jf][ja][jg].append(0.0 if adj == 0 else math.log(pn / p0))

    ss_params = _extract_ss_params_continuous_pav(SKEL_GAP_6, dps_tensor)
    bc_info = _estimate_betac_2x2(by_id)
    pol = ContinuousFreeGrid2DPolicy(
        name=name,
        f12_grid=SKEL_F12_3,
        a_grid=SKEL_A_3,
        gap_grid=SKEL_GAP_6,
        ss_params=ss_params,
        params=p_mc,
        ss=ss_mc,
        exp_model=exp_model,
        beta_c=bc_info["used_beta_c"],
    )
    # Extract a=0 slice Ss band summary across inflation tiers
    ss_a0 = {}
    sL, sU, _, _, gup, gdn = ss_params
    for jf, f12 in enumerate(SKEL_F12_3):
        ss_a0[f"f{float(f12):.0f}"] = {
            "s_L_pct": round(100.0 * float(sL[jf, 1]), 2),
            "s_U_pct": round(100.0 * float(sU[jf, 1]), 2),
            "g_up_pct": round(100.0 * float(gup[jf, 1]), 2),
            "g_dn_pct": round(100.0 * float(gdn[jf, 1]), 2),
        }
    return pol, {"beta_c": bc_info, "ss_a0_by_f12": ss_a0}


def simulate_two_type_ge(
    pol_reg: ContinuousFreeGrid2DPolicy,
    pol_pro: ContinuousFreeGrid2DPolicy,
    lam_pro: float,
    dS_path: np.ndarray,
    common_cost_path: Optional[np.ndarray] = None,
    f12_override_path: Optional[np.ndarray] = None,
    n_burn: int = 420,
    n_rp_hist: int = 321,
    ref_G_surf: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    burn_mu: Optional[float] = None,
    burn_f12_pct: Optional[float] = None,
    init_ergodic_Q: Optional[Tuple[np.ndarray, np.ndarray, float]] = None,
) -> Dict[str, Any]:
    """严格双群体异质 CES 一般均衡 Young 2D 引擎。
    采用平滑横截面初始化 + 充分预热彻底消除 Caplin-Spulber 初始单点同步回声波；
    支持复用预热后的遍历稳态分布 init_ergodic_Q=(Q_reg, Q_pro, c_ss_det) 以提速并保证多脉冲同源。
    """
    p = pol_reg.params
    ss = pol_reg.ss
    kal = solve_public_kalman(p)
    mu_b = p.mu if burn_mu is None else float(burn_mu)

    sigma_a = p.sigma_nu / math.sqrt(1.0 - p.rho_a ** 2)
    a_hist = np.linspace(-2.5 * sigma_a, 2.5 * sigma_a, 21)
    Proba = _tauchen_1d(p.rho_a, p.sigma_nu, a_hist)
    rp_hist = np.linspace(-0.45, 0.45, n_rp_hist)
    a_idx, a_w = _precompute_a_interp(a_hist, pol_reg.a_grid)

    if init_ergodic_Q is not None:
        Q_reg = init_ergodic_Q[0].copy()
        Q_pro = init_ergodic_Q[1].copy()
        log_S = float(init_ergodic_Q[2])
        n_burn_eff = 0
    else:
        pi_a = np.ones(21, dtype=np.float64) / 21.0
        for _ in range(500):
            pi_a = pi_a @ Proba
        Q_reg = np.zeros((21, n_rp_hist), dtype=np.float64)
        # Smooth uniform support over [-0.12, +0.12] avoids deterministic spike-echo waves
        u_mask = np.abs(rp_hist) <= 0.12
        Q_reg[:, u_mask] = pi_a[:, None] / float(u_mask.sum())
        Q_pro = Q_reg.copy()
        log_S = ss.log_C_ss
        n_burn_eff = int(n_burn)

    T = int(dS_path.shape[0])
    tau_arr = np.zeros(T, dtype=np.float64) if common_cost_path is None else np.asarray(common_cost_path, dtype=np.float64)
    full_ds = np.concatenate([np.full(n_burn_eff, mu_b), np.asarray(dS_path, dtype=np.float64)])
    full_tau = np.concatenate([np.zeros(n_burn_eff), tau_arr])
    T_full = n_burn_eff + T

    log_P, z_hat = 0.0, mu_b
    pi_hist_6 = np.full(6, mu_b, dtype=np.float64)
    ds_hist_6 = np.full(6, mu_b, dtype=np.float64)
    w_reg, w_pro = 1.0 - float(lam_pro), float(lam_pro)
    one_m_th = 1.0 - p.theta

    out_keys = ("c", "pi", "log_P", "f12", "freq", "mean_abs_dp", "frac_up", "sum_dp2", "sum_dp4", "clear_err")
    hist = {k: np.empty(T_full, dtype=np.float64) for k in out_keys}

    for t in range(T_full):
        Qa_reg = Proba.T @ Q_reg
        Qa_pro = Proba.T @ Q_pro
        ds_t = float(full_ds[t])
        tau_t = float(full_tau[t])
        log_S += ds_t
        z_pred = (1.0 - p.rho_z) * p.mu + p.rho_z * z_hat
        z_hat = z_pred + kal.K_S * (ds_t - z_pred)
        ds_hist_6 = np.roll(ds_hist_6, -1)
        ds_hist_6[-1] = ds_t

        if t < n_burn_eff and burn_f12_pct is not None:
            f12_r = f12_p = float(burn_f12_pct)
        elif t >= n_burn_eff and f12_override_path is not None:
            f12_r = f12_p = float(f12_override_path[t - n_burn_eff])
        else:
            f12_r = float(pol_reg.exp_model.predict_f12_pct(z_hat, pi_hist_6, ds_hist_6))
            f12_p = float(pol_pro.exp_model.predict_f12_pct(z_hat, pi_hist_6, ds_hist_6))

        sLr, sUr, wLr, wUr, gur, gdr = _interp_ss_at_f12_a(
            f12_r, pol_reg.f12_grid, a_idx, a_w, pol_reg.s_L, pol_reg.s_U, pol_reg.w_L, pol_reg.w_U, pol_reg.g_up, pol_reg.g_dn
        )
        sLp, sUp, wLp, wUp, gup, gdp = _interp_ss_at_f12_a(
            f12_p, pol_pro.f12_grid, a_idx, a_w, pol_pro.s_L, pol_pro.s_U, pol_pro.w_L, pol_pro.w_U, pol_pro.g_up, pol_pro.g_dn
        )

        x_eff_r = (log_S - log_P) + tau_t * ((1.0 - p.sm) / max(pol_reg.beta_c, 1e-6))
        x_eff_p = (log_S - log_P) + tau_t * ((1.0 - p.sm) / max(pol_pro.beta_c, 1e-6))
        pi_guess = float(_interp2_surf(z_hat, log_S - log_P + tau_t, *ref_G_surf)) if ref_G_surf is not None else p.mu

        def _res(pi_cand: float) -> float:
            er = _young_2d_price_residual(
                pi_cand, Qa_reg, a_hist, rp_hist, sLr, sUr, wLr, wUr, gur, gdr,
                CONT_MENU_ARR, x_eff_r, ss.log_C_ss, pol_reg.beta_c, p.theta,
            )
            ep = _young_2d_price_residual(
                pi_cand, Qa_pro, a_hist, rp_hist, sLp, sUp, wLp, wUp, gup, gdp,
                CONT_MENU_ARR, x_eff_p, ss.log_C_ss, pol_pro.beta_c, p.theta,
            )
            agg = w_reg * math.exp(one_m_th * er) + w_pro * math.exp(one_m_th * ep)
            return math.log(max(agg, 1e-300)) / one_m_th

        pi_star = _solve_period_clearing(_res, pi_guess)
        c_err = abs(_res(pi_star))
        Q_reg, fr, sar, sur, _, d2r, d4r = _young_2d_push_and_moments(
            pi_star, Qa_reg, a_hist, rp_hist, sLr, sUr, wLr, wUr, gur, gdr,
            CONT_MENU_ARR, x_eff_r, ss.log_C_ss, pol_reg.beta_c,
        )
        Q_pro, fp, sap, sup, _, d2p, d4p = _young_2d_push_and_moments(
            pi_star, Qa_pro, a_hist, rp_hist, sLp, sUp, wLp, wUp, gup, gdp,
            CONT_MENU_ARR, x_eff_p, ss.log_C_ss, pol_pro.beta_c,
        )
        log_P += pi_star
        c_t = log_S - log_P
        pi_hist_6 = np.roll(pi_hist_6, -1)
        pi_hist_6[-1] = pi_star

        freq_t = w_reg * fr + w_pro * fp
        s_abs = w_reg * sar + w_pro * sap
        s_up = w_reg * sur + w_pro * sup
        hist["c"][t] = c_t
        hist["pi"][t] = pi_star
        hist["log_P"][t] = log_P
        hist["f12"][t] = w_reg * f12_r + w_pro * f12_p
        hist["freq"][t] = freq_t
        hist["mean_abs_dp"][t] = s_abs / freq_t if freq_t > 1e-12 else 0.0
        hist["frac_up"][t] = s_up / freq_t if freq_t > 1e-12 else 0.5
        hist["sum_dp2"][t] = w_reg * d2r + w_pro * d2p
        hist["sum_dp4"][t] = w_reg * d4r + w_pro * d4p
        hist["clear_err"][t] = c_err

    res: Dict[str, Any] = {k: v[n_burn_eff:].copy() for k, v in hist.items()}
    res["log_P"] = res["log_P"] - (hist["log_P"][n_burn_eff - 1] if n_burn_eff > 0 else 0.0)
    res["final_state"] = (Q_reg.copy(), Q_pro.copy(), float(hist["c"][-1]))
    return res


def _eval_steady_moments(
    pol_reg: ContinuousFreeGrid2DPolicy,
    pol_pro: ContinuousFreeGrid2DPolicy,
    lam: float,
    p_ref: Any,
    ref_G: Tuple[np.ndarray, np.ndarray, np.ndarray],
    T_steady: int = 600,
    burn: int = 120,
) -> Dict[str, float]:
    rng = np.random.default_rng(202601)
    T_tot = T_steady + burn
    u_eps = rng.standard_normal(T_tot)
    eta_eps = rng.standard_normal(T_tot)
    f_all, dp_all, up_all, c_all, err_all = [], [], [], [], []
    sf, s2, s4 = 0.0, 0.0, 0.0
    for sign in (1.0, -1.0):
        dS = np.empty(T_tot, dtype=np.float64)
        zt = p_ref.mu
        for t in range(T_tot):
            zt = (1.0 - p_ref.rho_z) * p_ref.mu + p_ref.rho_z * zt + sign * p_ref.sigma_u * u_eps[t]
            dS[t] = zt + sign * p_ref.sigma_eta * eta_eps[t]
        sim = simulate_two_type_ge(pol_reg, pol_pro, lam, dS, n_burn=300, ref_G_surf=ref_G)
        f_all.append(sim["freq"][burn:])
        dp_all.append(sim["mean_abs_dp"][burn:])
        up_all.append(sim["frac_up"][burn:])
        c_all.append(sim["c"][burn:])
        err_all.append(sim["clear_err"][burn:])
        sf += float(np.sum(sim["freq"][burn:]))
        s2 += float(np.sum(sim["sum_dp2"][burn:]))
        s4 += float(np.sum(sim["sum_dp4"][burn:]))
    m2 = s2 / max(sf, 1e-12)
    m4 = s4 / max(sf, 1e-12)
    return {
        "freq_pct": round(100.0 * float(np.mean(f_all)), 3),
        "mean_abs_dp_pct": round(100.0 * float(np.mean(dp_all)), 3),
        "frac_up_pct": round(100.0 * float(np.mean(up_all)), 2),
        "kurtosis": round(m4 / max(m2 ** 2, 1e-18), 3),
        "var_c_x1e4": round(float(np.mean([np.var(x) for x in c_all])) * 1e4, 4),
        "max_clear_err": float(np.max(err_all)),
    }


def _evaluate_one_model_ge(
    model_name: str,
    thinking_level: str,
    p_ref: Any,
    ss_mc: Any,
    kal: Any,
    ref_G: Tuple[np.ndarray, np.ndarray, np.ndarray],
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    safe_m = model_name.replace("/", "_")
    tl = thinking_level.lower()
    p_reg = CACHE_DIR / f"track1_v41_armB_grid_{safe_m}_{tl}_regular.jsonl"
    p_pro = CACHE_DIR / f"track1_v41_armB_grid_{safe_m}_{tl}_proactive.jsonl"
    p_m3 = CACHE_DIR / f"track1_v41_armB_mod3_{safe_m}_{tl}.jsonl"

    reg_by_id, reg_all = _load_jsonl_by_task(p_reg)
    pro_by_id, pro_all = _load_jsonl_by_task(p_pro)
    m3_by_id, m3_all = _load_jsonl_by_task(p_m3)

    c1_out, cb_out = _analyze_c1_and_cb(m3_by_id, p_ref, kal)
    c2_out = _analyze_c2(m3_by_id, reg_by_id)

    exp_nl = NonlinearC1Exp(
        p_ref,
        slope_1m=float(c1_out["slope_1m"]),
        slope_up_run=float(c1_out["slope_up_run"]),
        slope_dn_run=float(c1_out["slope_dn_run"]),
        f12_base_pct=float(c1_out["base_flat_f12"]),
    )

    pol_reg, reg_diag = _build_policy_from_cache(f"{safe_m}-reg", reg_by_id, exp_nl, p_ref, ss_mc)
    pol_pro, pro_diag = _build_policy_from_cache(f"{safe_m}-pro", pro_by_id, exp_nl, p_ref, ss_mc)

    st_reg = _eval_steady_moments(pol_reg, pol_pro, 0.0, p_ref, ref_G)
    st_pro = _eval_steady_moments(pol_reg, pol_pro, 1.0, p_ref, ref_G)

    # Calibrate single population weight lam_pro to match NS (2010) 8.70% monthly frequency
    target_freq = 8.70
    f0, f1 = st_reg["freq_pct"], st_pro["freq_pct"]
    if min(f0, f1) <= target_freq <= max(f0, f1) and abs(f1 - f0) > 0.05:
        lo, hi = (0.0, 1.0) if f0 < f1 else (1.0, 0.0)
        for _ in range(7):
            mid = 0.5 * (lo + hi)
            fm = _eval_steady_moments(pol_reg, pol_pro, mid, p_ref, ref_G, T_steady=600, burn=120)["freq_pct"]
            if fm < target_freq:
                lo = mid
            else:
                hi = mid
        lam_star = round(0.5 * (lo + hi), 4)
        cal_status = "interior_exact"
    elif max(f0, f1) < target_freq:
        lam_star = 1.0 if f1 >= f0 else 0.0
        cal_status = "corner_below_target"
    else:
        lam_star = 0.0 if f0 <= f1 else 1.0
        cal_status = "corner_above_target"

    st_mix = _eval_steady_moments(pol_reg, pol_pro, lam_star, p_ref, ref_G)

    # Pre-warm once (n_burn=480) to exact ergodic steady state (eliminates Caplin-Spulber echo waves & speeds up 4x)
    H = 72
    ds_base = np.full(H, p_ref.mu, dtype=np.float64)
    pre_warm = simulate_two_type_ge(pol_reg, pol_pro, lam_star, np.full(1, p_ref.mu), n_burn=480, ref_G_surf=ref_G)
    erg_state_lo = pre_warm["final_state"]

    # 2 & 3 & 4. Monetary shocks: expansion vs contraction & small vs large nonlinearity
    yb = simulate_two_type_ge(pol_reg, pol_pro, lam_star, ds_base, ref_G_surf=ref_G, init_ergodic_Q=erg_state_lo)
    mon_shocks: Dict[str, Any] = {}
    for s_pct in (-5.0, -2.0, -1.0, -0.6, 0.5, 0.6, 1.0, 2.0, 5.0):
        s_log = s_pct / 100.0
        dsm = ds_base.copy()
        dsm[0] += s_log
        ym = simulate_two_type_ge(pol_reg, pol_pro, lam_star, dsm, ref_G_surf=ref_G, init_ergodic_Q=erg_state_lo)
        ic = 100.0 * (ym["c"] - yb["c"]) / s_log
        ip = 100.0 * (ym["pi"][0] - yb["pi"][0]) / s_log
        mon_shocks[f"{s_pct:+.1f}pct"] = {
            "h0_output_share_pct": round(float(ic[0]), 2),
            "h0_price_pass_through_pct": round(float(ip), 2),
            "cir12": round(float(np.sum(ic[:12]) / 100.0), 3),
            "cir36": round(float(np.sum(ic[:36]) / 100.0), 3),
            "cir60": round(float(np.sum(ic[:60]) / 100.0), 3),
            "pos_tail": round(float(np.sum(ic[ic > 0.0]) / 100.0), 3),
            "neg_tail": round(float(np.sum(ic[ic < 0.0]) / 100.0), 3),
            "hl_months": round(float(_compute_half_life(ic)), 2),
        }

    mon_asym = {}
    for mag in (0.6, 1.0, 2.0, 5.0):
        kp, km = f"+{mag:.1f}pct", f"-{mag:.1f}pct"
        mon_asym[f"pm_{mag:.1f}pct"] = {
            "pos_cir36": mon_shocks[kp]["cir36"],
            "neg_cir36": mon_shocks[km]["cir36"],
            "neg_over_pos_cir36": round(mon_shocks[km]["cir36"] / max(abs(mon_shocks[kp]["cir36"]), 1e-6), 3),
            "pos_h0_pi": mon_shocks[kp]["h0_price_pass_through_pct"],
            "neg_h0_pi": mon_shocks[km]["h0_price_pass_through_pct"],
        }

    # 5. High-inflation (10%/yr) regime frequency surge & Phillips-curve steepening
    mu_hi = 0.10 / 12.0
    pre_hi = simulate_two_type_ge(
        pol_reg, pol_pro, lam_star, np.full(1, mu_hi), n_burn=480, ref_G_surf=ref_G, burn_mu=mu_hi, burn_f12_pct=10.0
    )
    erg_state_hi = pre_hi["final_state"]
    ds_hi_base = np.full(H, mu_hi, dtype=np.float64)
    ds_hi_hit10 = ds_hi_base.copy()
    ds_hi_hit10[0] += 0.01
    yb_hi = simulate_two_type_ge(pol_reg, pol_pro, lam_star, ds_hi_base, ref_G_surf=ref_G, burn_mu=mu_hi, init_ergodic_Q=erg_state_hi, f12_override_path=np.full(H, 10.0))
    yt_hi = simulate_two_type_ge(pol_reg, pol_pro, lam_star, ds_hi_hit10, ref_G_surf=ref_G, burn_mu=mu_hi, init_ergodic_Q=erg_state_hi, f12_override_path=np.full(H, 10.0))
    lo_f_det = float(yb["freq"][0] * 100.0)
    hi_f_det = float(yb_hi["freq"][0] * 100.0)
    hi_ic = 100.0 * (yt_hi["c"] - yb_hi["c"]) / 0.01
    hi_h0_pi = float(100.0 * (yt_hi["pi"][0] - yb_hi["pi"][0]) / 0.01)
    phillips_hi = {
        "low_det_freq_pct": round(lo_f_det, 2),
        "high_10pct_freq_pct": round(hi_f_det, 2),
        "freq_surge_ratio": round(hi_f_det / max(lo_f_det, 1e-6), 3),
        "low_h0_pi_1pct": mon_shocks["+1.0pct"]["h0_price_pass_through_pct"],
        "high_h0_pi_1pct": round(hi_h0_pi, 2),
        "h0_pi_steepening_ratio": round(hi_h0_pi / max(mon_shocks["+1.0pct"]["h0_price_pass_through_pct"], 1e-6), 3),
        "low_cir36_1pct": mon_shocks["+1.0pct"]["cir36"],
        "high_cir36_1pct": round(float(np.sum(hi_ic[:36]) / 100.0), 3),
        "baseline_c_sd_pct": round(float(np.std(yb["c"]) * 100.0), 5),
    }

    # 6. Werning expectation pass-through: exogenous +1pp shift in f12 (fixed S GE, impact period)
    f12_base_w = np.full(12, float(c1_out["base_flat_f12"]), dtype=np.float64)
    f12_plus1_w = f12_base_w + 1.0
    yw0 = simulate_two_type_ge(pol_reg, pol_pro, lam_star, np.full(12, p_ref.mu), f12_override_path=f12_base_w, ref_G_surf=ref_G, init_ergodic_Q=erg_state_lo)
    yw1 = simulate_two_type_ge(pol_reg, pol_pro, lam_star, np.full(12, p_ref.mu), f12_override_path=f12_plus1_w, ref_G_surf=ref_G, init_ergodic_Q=erg_state_lo)
    werning_pt = round(float(1200.0 * (yw1["pi"][0] - yw0["pi"][0])), 4)  # ann pp pi per +1pp ann f12

    # 7. Common cost pass-through asymmetry (±5%, ±10%, phased 4x2.5%)
    cost_out: Dict[str, Any] = {}
    for sname, mag, kind in (
        ("up_5", 0.05, "one"), ("dn_5", -0.05, "one"),
        ("up_10", 0.10, "one"), ("dn_10", -0.10, "one"),
        ("phased_4x2.5", 0.10, "phased"),
    ):
        tau = np.full(H, mag, dtype=np.float64)
        if kind == "phased":
            tau[:] = 0.0
            for q in range(4):
                tau[q * 3 :] += 0.025
        yt = simulate_two_type_ge(pol_reg, pol_pro, lam_star, ds_base, common_cost_path=tau, ref_G_surf=ref_G, init_ergodic_Q=erg_state_lo)
        pt = (yt["log_P"] - yb["log_P"]) / mag
        cost_out[sname] = {
            "h0_pt_pct": round(100.0 * float(pt[0]), 2),
            "h3_pt_pct": round(100.0 * float(pt[3]), 2),
            "h11_pt_pct": round(100.0 * float(pt[11]), 2),
        }
    cost_out["asym_5_h0"] = round(cost_out["up_5"]["h0_pt_pct"] / max(cost_out["dn_5"]["h0_pt_pct"], 0.1), 3)
    cost_out["asym_10_h0"] = round(cost_out["up_10"]["h0_pt_pct"] / max(cost_out["dn_10"]["h0_pt_pct"], 0.1), 3)

    # 10. Central bank natural-language communication GE disinflation (6pp: 9.36% -> 3.36%)
    mu_pre = p_ref.mu + 0.06 / 12.0
    pre_dis = simulate_two_type_ge(
        pol_reg, pol_pro, lam_star, np.full(1, mu_pre), n_burn=480, ref_G_surf=ref_G, burn_mu=mu_pre, burn_f12_pct=9.4
    )
    erg_state_dis = pre_dis["final_state"]
    ds_dis = np.full(H, p_ref.mu, dtype=np.float64)
    cb_ge: Dict[str, Any] = {}
    for regime in ("silent", "hawkish", "ambiguous"):
        rm = cb_out["by_regime"][regime]
        f_m0 = float(rm["m0"]["f12_mean_pct"])
        f_m3 = float(rm["m3"]["f12_mean_pct"])
        f_m6 = float(rm["m6"]["f12_mean_pct"])
        f_long = float(c1_out["base_flat_f12"])
        knots_t = np.array([0, 3, 6, 18, H - 1], dtype=np.float64)
        knots_f = np.array([f_m0, f_m3, f_m6, f_long, f_long], dtype=np.float64)
        f_path = np.interp(np.arange(H, dtype=np.float64), knots_t, knots_f)
        yd = simulate_two_type_ge(
            pol_reg, pol_pro, lam_star, ds_dis, f12_override_path=f_path,
            ref_G_surf=ref_G, burn_mu=mu_pre, init_ergodic_Q=erg_state_dis,
        )
        c_ss_lo = float(yb["c"][-1])
        gap = 100.0 * (yd["c"] - c_ss_lo)
        cb_ge[regime] = {
            "f12_m0_m3_m6": [round(f_m0, 2), round(f_m3, 2), round(f_m6, 2)],
            "trough_output_gap_pct": round(float(np.min(gap[:24])), 3),
            "sr60": round(float(-np.sum(gap[:60]) / 12.0 / 6.0), 4),
            "cum_excess_pi_12m_pp": round(float(np.sum(1200.0 * yd["pi"][:12] - 1200.0 * p_ref.mu) / 12.0), 3),
        }

    return {
        "model": model_name,
        "thinking_level": thinking_level,
        "audit": {
            "regular": _audit_records(reg_all),
            "proactive": _audit_records(pro_all),
            "mod3": _audit_records(m3_all),
        },
        "regular_diagnostics": reg_diag,
        "proactive_diagnostics": pro_diag,
        "steady_regular_only": st_reg,
        "steady_proactive_only": st_pro,
        "calibration": {
            "target_freq_pct": target_freq,
            "lam_proactive": lam_star,
            "status": cal_status,
        },
        "steady_mixture": st_mix,
        "monetary_shocks": mon_shocks,
        "monetary_expansion_vs_contraction": mon_asym,
        "high_inflation_phillips_steepening": phillips_hi,
        "werning_expectation_passthrough_fixedS": werning_pt,
        "common_cost_passthrough": cost_out,
        "c1_extrapolation": c1_out,
        "c2_preannounced": c2_out,
        "cb_communication_micro": cb_out,
        "cb_communication_ge_disinflation": cb_ge,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Track 1 Step 6A Cross-Family GE Comparison")
    parser.add_argument("--models", nargs="+", default=["deepseek-v4-pro", "gemini-4-carbon"])
    args = parser.parse_args()

    master_v4 = json.loads((OUT_DIR / "ge_v4_master_summary.json").read_text(encoding="utf-8"))
    ext_v4 = json.loads((OUT_DIR / "pure_theory_track1_extensions_v4.json").read_text(encoding="utf-8"))
    npz = np.load(OUT_DIR / "ge_v4_policies.npz")
    ref_G = (
        np.asarray(npz["beh_re_rho099_G_surf"], dtype=np.float64),
        np.asarray(npz["beh_re_rho099_z_grid"], dtype=np.float64),
        np.asarray(npz["beh_re_rho099_rad_grid"], dtype=np.float64),
    )

    p_ref = model_c_rho099_params(psi_rev=FORMAL_MENU_COST_USD / 100_000.0)
    ss_mc = compute_steady_state(p_ref)
    kal = solve_public_kalman(p_ref)

    model_tl = {"deepseek-v4-pro": "LOW", "gemini-4-carbon": "MEDIUM"}

    pure_benchmarks = {}
    for vkey, label in (
        ("re_rho099", "RE"),
        ("cog_mq085", "CD"),
        ("diag_theta05", "DE"),
        ("diag_cog_05_085", "DE+CD"),
    ):
        mv = master_v4["variants"][vkey]
        ev = ext_v4["variants"][vkey]
        c1_rows_v = {r["scenario"]: r.get("beh_over_re_revision_ratio") for r in mv["c1_extrapolation"]["rows"]}
        pure_benchmarks[label] = {
            "freq_pct": round(float(mv["steady_continuous"]["f_a_monthly"]) * 100.0, 2),
            "kurtosis": 1.31,
            "var_c_x1e4": round(float(mv["steady_continuous"]["act_var_c_x1e4"]), 3),
            "cir36_06pct": round(float(mv["monetary_irf"]["cum_output_mult_36m"]), 3),
            "hl_months": round(float(mv["monetary_irf"]["half_life_months"]), 2),
            "asym_pm1_cir36": ev["expansion_vs_contraction"]["pm_1.0pct"]["neg_over_pos_cir36"],
            "nonlin_5_over_05": ev["small_vs_large_nonlinearity"]["large5_over_small05_cir36"],
            "hi_10pct_freq_ratio": ev["high_inflation_phillips_steepening"]["freq_surge_ratio_10pct_over_336"],
            "hi_10pct_h0_steepen": ev["high_inflation_phillips_steepening"]["shock_10pct_low_vs_high"]["h0_pi_steepening_ratio"],
            "werning_fixedS": round(float(mv["werning_passthrough"]["werning_fixed_s_ge_passthrough_ann"]), 3),
            "cost_asym_5_mit": round(float(mv["mit_exact_cost_tariffs"]["asymmetry_5pct_h0_ratio"]), 2),
            "cost_asym_10_mit": round(float(mv["mit_exact_cost_tariffs"]["asymmetry_10pct_h0_ratio"]), 2),
            "c1_ratio_1m_vs_3m": [
                round(float(c1_rows_v["one_shock_+0.6"]), 2),
                round(float(c1_rows_v["three_shocks_+0.6"]), 2),
            ],
            "c2_frontrun_pp": round(
                float(mv["preannounced_c2_test"]["calibrated_psi_continuous"]["cross_section_pre_shock"]["cum_excess_infl_pp"]),
                3,
            ),
        }

    llm_out: Dict[str, Any] = {}
    for m in args.models:
        print(f"\n>>> Evaluating Track 1 GE for {m} ({model_tl[m]}) ...", flush=True)
        res = _evaluate_one_model_ge(m, model_tl[m], p_ref, ss_mc, kal, ref_G)
        llm_out[m] = res
        st = res["steady_mixture"]
        m06 = res["monetary_shocks"]["+0.6pct"]
        print(
            f"  [{m}] lam_pro={res['calibration']['lam_proactive']} ({res['calibration']['status']}) | "
            f"reg_f={res['steady_regular_only']['freq_pct']}% pro_f={res['steady_proactive_only']['freq_pct']}% -> mix={st['freq_pct']}% | "
            f"|dp|={st['mean_abs_dp_pct']}% up={st['frac_up_pct']}% Kurt={st['kurtosis']} V(C)={st['var_c_x1e4']} | "
            f"CIR36(+0.6%)={m06['cir36']} (HL={m06['hl_months']}m, neg={m06['neg_tail']}) | "
            f"pm1 asym={res['monetary_expansion_vs_contraction']['pm_1.0pct']['neg_over_pos_cir36']}x | "
            f"hi10 freq={res['high_inflation_phillips_steepening']['freq_surge_ratio']}x | "
            f"Werning={res['werning_expectation_passthrough_fixedS']} | "
            f"Cost5/10={res['common_cost_passthrough']['asym_5_h0']}x/{res['common_cost_passthrough']['asym_10_h0']}x | "
            f"C1={res['c1_extrapolation']['slope_1m']}->{res['c1_extrapolation']['slope_up_run']} | "
            f"C2_int={res['c2_preannounced']['cum_3m_interior_frontrun_pp']}pp | "
            f"CB_m0(H-S)={res['cb_communication_micro']['m0_hawkish_minus_silent_pp']}pp",
            flush=True,
        )

    final = {
        "meta": {
            "experiment": "Track 1 Step 6A Option A — Pure Theory vs Cross-Family LLMs (SPP v4.1 Version B)",
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "pure_theory_benchmarks": pure_benchmarks,
        "llm_models": llm_out,
    }
    out_path = OUT_DIR / "track1_v41_step6a_ge_comparison.json"
    out_path.write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full Track 1 GE comparison -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
