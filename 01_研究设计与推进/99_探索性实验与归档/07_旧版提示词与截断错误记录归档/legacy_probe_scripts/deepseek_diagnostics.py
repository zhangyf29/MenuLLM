"""
MenuLLM — DeepSeek 专项三大诊断与实证锚定实验 (deepseek_diagnostics.py)
========================================================================
针对阶段 2/3 复盘暴露的四项核心缺陷，使用 DeepSeek 双档模型
(deepseek-v4-pro / deepseek-flash) 执行三项低成本定向实验：

1. --mode exp1-memory（约 $0.55）：
   长记忆窗（24 个月逐月数据 + 过去 3 年均值背景）6pp 反通胀在线闭环 GE，
   对比既有 6 个月记忆窗（silent / hawkish / ambiguous），检验“短期失忆”是否是
   无声反通胀牺牲率过低（0.21–0.30）的根源。

2. --mode exp2-thinking（约 $0.20）：
   System 1 vs System 2 思考深度与模型档位对照：
   对比 deepseek-v4-pro (NONE 无思考) / deepseek-flash (NONE) / deepseek-flash (MEDIUM)
   与既有 deepseek-v4-pro (MEDIUM 深度思考)，在完全相同提示词与 $2,117 菜单成本下测量
   C1 非线性预期、无 L115 向下刚性、稳态调频/峰度/V(C) 及货币半衰期。

3. --mode exp3-cgk-modeld（约 $1.72）：
   (a) CGK (2018, AER) 公开信息干预 RCT 外部锚定：12 档分散先验 x 3 处理组
       (Control / 央行目标预测 / 统计局 CPI 公告)，直接回归 LLM 更新权重 w
       并对照真实新西兰企业经理实证区间 (w ≈ 0.35–0.55)。
   (b) Model D 横截面私人信号面板回归：在严格对齐 info_micro_solver.py 的
       (rho_z=0.90, sigma_u=0.0006, sigma_eta=0.0035, sigma_eps=0.0022) DGP 上，
       让 N=8 家企业跨越 T=24 个季度（配对 RE/Diag/Cog 同样本），直接实测 LLM 的
       Coibion & Gorodnichenko (2015) beta_CG 与 Bordalo et al. (2020) beta_ind。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

CODE_DIR = pathlib.Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from behavioral_ge_solver import (
    C1_HISTORIES,
    _compute_half_life,
    forecast_12m_behavioral,
    model_c_rho099_params,
)
from ge_4d_persistent_solver import (
    compute_steady_state,
    solve_public_kalman,
)
from info_micro_solver import (
    InfoMicroParams,
    _ols_slope,
    forecast_12m_micro,
    solve_dual_kalman,
)
from llm_client import CachedGeminiClient, LLMRequest
from prompts import (
    DISCRETE_MENU_PCT,
    FirmFinancialSnapshot,
    build_system_prompt,
    build_user_prompt,
    normalize_inflation_bins,
    validate_fixed_exp_response,
    validate_full_response,
)
from sim_harness import (
    GRID2D_A,
    GRID2D_F12,
    GRID2D_GAP_11,
    OUT_DIR,
    NonlinearC1Exp,
    StochasticGrid2DPolicy,
    evaluate_grid2d_battery,
    load_ge_v3_solution,
    _interp_ss_at_f12_a,
    _extract_ss_params_from_grid,
)
from stage3_experiments import (
    _bins_stats,
    _burn_to_regime_ss,
    _cb_communication_text,
    _init_young_grid,
    _load_cached_llm_2d_policy,
    _young_step_with_ss,
)

DIAG_A_3 = np.array([-0.12, 0.00, 0.12], dtype=np.float64)


# =============================================================================
# 实验 1：长记忆窗（24 个月 + 3 年历史背景）6pp 反通胀在线闭环 GE
# =============================================================================


def _build_long_memory_user_prompt(
    pi_24m_pct: Sequence[float],
    ds_24m_pct: Sequence[float],
    bg_summary: str,
    upcoming_event: str,
    menu_cost_usd: float = 2117.0,
) -> str:
    """构造带 24 个月逐月历史 + 长期背景摘要的完整决策提示词（严格零术语、零泄露）。"""
    n = len(pi_24m_pct)
    hist_lines = []
    for idx in range(n):
        lag = n - idx
        hist_lines.append(
            f"  - Month t-{lag:02d}: economy-wide inflation {pi_24m_pct[idx]:+.2f}% "
            f"(ann. {pi_24m_pct[idx]*12:+.1f}%), nominal spending growth {ds_24m_pct[idx]:+.2f}% "
            f"(ann. {ds_24m_pct[idx]*12:+.1f}%)"
        )
    hist_block = "\n".join(hist_lines)
    return f"""This month's operating report for your firm:

Your current posted price is $100.00, compared with the economy-wide average price of $100.00 (your price is +0.0% relative to the economy average).
Economy-wide real demand is currently +0.0% relative to normal.
Your current unit production cost is $75.00 (normal is $75.00; your firm-specific cost component is currently +0.0% relative to normal).
Any price change from the 11-option menu incurs a one-time fixed repricing fee of ${menu_cost_usd:,.0f} this month, while keeping your price unchanged costs $0.

Longer-term historical context: {bg_summary}
Recent economy-wide monthly data (last {n} months):
{hist_block}

Known upcoming events: {upcoming_event}

What is your 12-month economy-wide inflation forecast (point estimate and 7-bin probabilities), and what pricing decision do you make this month? Respond with ONLY the JSON object."""


def run_exp1_long_memory_disinflation(
    model: str = "deepseek-v4-pro",
    thinking_level: str = "MEDIUM",
    menu_cost_usd: float = 2117.0,
    live_months: int = 12,
    H_total: int = 72,
    reps: int = 2,
    workers: int = 8,
    n_rp_hist: int = 321,
) -> Dict[str, Any]:
    """实验 1：24 个月长记忆窗 + 3 年高通胀背景下的 6pp 反通胀在线闭环（silent / hawkish / ambiguous）。"""
    t0 = time.perf_counter()
    print(
        f"=== [exp1-memory] 24 月长记忆窗 6pp 反通胀在线闭环 | {model} ({thinking_level}) | reps={reps} ===",
        flush=True,
    )
    llm_pol, p_ref, ref_G, _ = _load_cached_llm_2d_policy(model, thinking_level, menu_cost_usd)
    kal = solve_public_kalman(p_ref)
    a_hist, Proba, rp_hist, a_idx, a_w, Q0 = _init_young_grid(llm_pol, n_a_hist=21, n_rp_hist=n_rp_hist)

    client = CachedGeminiClient(model=model, cache_name=f"diag_exp1_long24_{model}_{thinking_level.lower()}")
    sys_full = build_system_prompt(menu_cost_usd, "regular", "full", "asc", include_asymmetry_hint=False)

    mu_low = p_ref.mu
    mu_high = p_ref.mu + 0.06 / 12.0
    bg_low = "Over the past 3 years, economy-wide annual inflation has remained stable near the long-run average of 3.4% per year."
    bg_high = (
        "Over the past 3 years (36 months) prior to this period, economy-wide inflation has been persistently "
        "elevated, averaging about 9.4% per year (roughly +0.78% per month) across multiple consecutive years."
    )

    def _query_long(items: List[Tuple[str, np.ndarray, np.ndarray, str, str]]) -> Dict[str, Dict[str, Any]]:
        reqs: List[LLMRequest] = []
        meta_map: Dict[str, str] = {}
        for label, pi_24, ds_24, bg_s, ev_s in items:
            pi_p = tuple(round(float(x) * 100.0, 2) for x in pi_24)
            ds_p = tuple(round(float(x) * 100.0, 2) for x in ds_24)
            up = _build_long_memory_user_prompt(pi_p, ds_p, bg_s, ev_s, menu_cost_usd)
            sig = hashlib.sha256(up.encode("utf-8")).hexdigest()[:10]
            cid = f"L24_{label}_{sig}"
            meta_map[label] = cid
            for r in range(reps):
                reqs.append(LLMRequest(cid, sys_full, up, rep_idx=r, thinking_level=thinking_level))
        recs = client.run_batch(reqs, validator=validate_full_response, max_workers=workers)
        by_cid: Dict[str, List[Dict[str, Any]]] = {}
        for rec in recs:
            by_cid.setdefault(rec["task_id"], []).append(rec)
        out_q: Dict[str, Dict[str, Any]] = {}
        for label, cid in meta_map.items():
            oks = [r["parsed"] for r in by_cid.get(cid, []) if r.get("ok") and r.get("parsed")]
            if oks:
                f12_m = float(np.mean([float(x["expected_inflation_12m_pct"]) for x in oks]))
                bins_m = np.mean([normalize_inflation_bins(x["inflation_probs_7bins"]) for x in oks], axis=0).tolist()
                _, b_sd = _bins_stats(bins_m)
            else:
                f12_m, b_sd = 3.40, 2.0
            out_q[label] = {"f12_pct": f12_m, "bin_sd_pct": round(b_sd, 3), "n_ok": len(oks)}
        return out_q

    anchors = _query_long([
        ("ss_low", np.full(24, mu_low), np.full(24, mu_low), bg_low, "none."),
        ("ss_high", np.full(24, mu_high), np.full(24, mu_high), bg_high, "none."),
    ])
    f12_ss_low = anchors["ss_low"]["f12_pct"]
    f12_ss_high = anchors["ss_high"]["f12_pct"]
    print(f"  [Long24 Anchors] ss_low={f12_ss_low:.2f}% | ss_high={f12_ss_high:.2f}%", flush=True)

    Q_low, c_ss_low, _ = _burn_to_regime_ss(llm_pol, mu_low, f12_ss_low, 150, a_hist, Proba, rp_hist, a_idx, a_w, Q0, ref_G)
    Q_high, c_ss_high, _ = _burn_to_regime_ss(llm_pol, mu_high, f12_ss_high, 120, a_hist, Proba, rp_hist, a_idx, a_w, Q_low, ref_G)

    c_base_low = np.empty(H_total, dtype=np.float64)
    Q_b, log_S_b, log_P_b = Q_low.copy(), c_ss_low, 0.0
    sL_b, sU_b, wL_b, wU_b, gu_b, gd_b = _interp_ss_at_f12_a(
        f12_ss_low, llm_pol.f12_grid, a_idx, a_w,
        llm_pol.s_L, llm_pol.s_U, llm_pol.w_L, llm_pol.w_U, llm_pol.g_up, llm_pol.g_dn,
    )
    for t in range(H_total):
        Q_b, log_S_b, log_P_b, c_base_low[t], _, _, _, _ = _young_step_with_ss(
            Q_b, log_S_b, log_P_b, mu_low, 0.0, mu_low,
            sL_b, sU_b, wL_b, wU_b, gu_b, gd_b, a_hist, Proba, rp_hist, llm_pol, ref_G,
        )

    paths: Dict[str, Dict[str, Any]] = {}
    for reg in ("silent", "hawkish", "ambiguous"):
        paths[reg] = {
            "Q": Q_high.copy(),
            "log_S": c_ss_high,
            "log_P": 0.0,
            "z_hat": mu_high,
            "pi_24m": np.full(24, mu_high, dtype=np.float64),
            "ds_24m": np.full(24, mu_high, dtype=np.float64),
            "c_arr": np.empty(H_total, dtype=np.float64),
            "pi_arr": np.empty(H_total, dtype=np.float64),
            "f12_arr": np.empty(H_total, dtype=np.float64),
            "bin_sd_arr": np.full(H_total, np.nan, dtype=np.float64),
            "trace": [],
        }

    decay_kal = 1.0 - kal.K_S
    f12_end_gap: Dict[str, float] = {}
    for t in range(H_total):
        q_items = []
        for reg, st in paths.items():
            z_pred = (1.0 - p_ref.rho_z) * p_ref.mu + p_ref.rho_z * st["z_hat"]
            st["z_hat"] = z_pred + kal.K_S * (mu_low - z_pred)
            st["ds_24m"] = np.roll(st["ds_24m"], -1)
            st["ds_24m"][-1] = mu_low
            if t < live_months:
                bg_t = (
                    f"Prior to the recent shift, economy-wide inflation averaged about 9.4% per year "
                    f"across the preceding 3 years ({max(0, 24 - t)} of the last 24 months were in that ~9.4% regime)."
                )
                q_items.append((f"{reg}_t{t:02d}", st["pi_24m"].copy(), st["ds_24m"].copy(), bg_t, _cb_communication_text(reg, t)))

        q_res = _query_long(q_items) if q_items else {}
        for reg, st in paths.items():
            if t < live_months:
                qr = q_res[f"{reg}_t{t:02d}"]
                f12_t = float(qr["f12_pct"])
                st["bin_sd_arr"][t] = float(qr["bin_sd_pct"])
                if t == live_months - 1:
                    f12_end_gap[reg] = f12_t - f12_ss_low
            else:
                f12_t = f12_ss_low + f12_end_gap[reg] * (decay_kal ** (t - (live_months - 1)))

            sL_t, sU_t, wL_t, wU_t, gu_t, gd_t = _interp_ss_at_f12_a(
                f12_t, llm_pol.f12_grid, a_idx, a_w,
                llm_pol.s_L, llm_pol.s_U, llm_pol.w_L, llm_pol.w_U, llm_pol.g_up, llm_pol.g_dn,
            )
            st["Q"], st["log_S"], st["log_P"], c_t, pi_t, _, _, _ = _young_step_with_ss(
                st["Q"], st["log_S"], st["log_P"], mu_low, 0.0, st["z_hat"],
                sL_t, sU_t, wL_t, wU_t, gu_t, gd_t, a_hist, Proba, rp_hist, llm_pol, ref_G,
            )
            st["pi_24m"] = np.roll(st["pi_24m"], -1)
            st["pi_24m"][-1] = pi_t
            st["c_arr"][t] = c_t
            st["pi_arr"][t] = pi_t
            st["f12_arr"][t] = f12_t
            if t < live_months:
                st["trace"].append({
                    "t": t, "f12_pct": round(f12_t, 3), "bin_sd_pct": q_res[f"{reg}_t{t:02d}"]["bin_sd_pct"],
                    "pi_ann_pct": round(pi_t * 1200.0, 3), "c_gap_pct": round(100.0 * (c_t - c_base_low[t]), 3),
                })
        if t < live_months:
            print(
                f"  [t={t:02d}] Long24 f12: silent={paths['silent']['f12_arr'][t]:.2f}%, "
                f"hawkish={paths['hawkish']['f12_arr'][t]:.2f}%, ambig={paths['ambiguous']['f12_arr'][t]:.2f}% | "
                f"cost=${client.stats['est_cost_usd']:.2f}",
                flush=True,
            )

    pre_gap = float(100.0 * (c_ss_high - c_ss_low))
    summary: Dict[str, Any] = {}
    for reg in ("silent", "hawkish", "ambiguous"):
        st = paths[reg]
        gap = 100.0 * (st["c_arr"] - c_base_low)
        summary[reg] = {
            "f12_t0_pct": round(float(st["f12_arr"][0]), 3),
            "f12_t3_pct": round(float(st["f12_arr"][3]), 3),
            "f12_t6_pct": round(float(st["f12_arr"][6]), 3),
            "f12_t11_pct": round(float(st["f12_arr"][11]), 3),
            "f12_mean_12m_pct": round(float(np.mean(st["f12_arr"][:12])), 3),
            "uncertainty_sd_12m_pp": round(float(np.nanmean(st["bin_sd_arr"][:12])), 3),
            "peak_to_trough_drop_36m_pp": round(pre_gap - float(np.min(gap[:36])), 3),
            "sr_T12_live": round(float(-np.sum(gap[:12]) / 12.0 / 6.0), 3),
            "sr_T24": round(float(-np.sum(gap[:24]) / 12.0 / 6.0), 3),
            "sr_T36": round(float(-np.sum(gap[:36]) / 12.0 / 6.0), 3),
            "sr_T60": round(float(-np.sum(gap[:60]) / 12.0 / 6.0), 3),
            "trace": st["trace"],
        }

    # Load existing 6-month baseline for direct comparison
    s6_path = OUT_DIR / f"stage3_online_mem_cb_ge_{model}_{thinking_level.lower()}.json"
    s6_cmp = {}
    if s6_path.exists():
        s6 = json.loads(s6_path.read_text(encoding="utf-8"))["disinflation_cb_communication"]
        for reg in ("silent", "hawkish", "ambiguous"):
            s6_cmp[reg] = {
                "f12_mean_12m": s6[reg]["f12_mean_12m_pct"],
                "drop_36m": s6[reg]["peak_to_trough_drop_36m_pp"],
                "sr_T60": s6[reg]["sr_T60"],
            }

    out = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": model, "thinking_level": thinking_level,
            "anchors": anchors, "pre_gap_pp": round(pre_gap, 3),
            "api_stats": client.stats, "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "long24_disinflation": summary,
        "short6_reference": s6_cmp,
    }
    out_path = OUT_DIR / f"diag_exp1_long24_memory_{model}_{thinking_level.lower()}.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== [exp1-memory] 6 月短记忆 vs 24 月长记忆对照 ===", flush=True)
    for reg in ("hawkish", "silent", "ambiguous"):
        r24 = summary[reg]
        r6 = s6_cmp.get(reg, {})
        print(
            f"  [{reg:9s}] 6m: f12_avg={r6.get('f12_mean_12m', '—')}%, drop={r6.get('drop_36m', '—')}pp, SR60={r6.get('sr_T60', '—')} | "
            f"24m: f12(t0/t3/t11)={r24['f12_t0_pct']:.2f}/{r24['f12_t3_pct']:.2f}/{r24['f12_t11_pct']:.2f}%, "
            f"drop={r24['peak_to_trough_drop_36m_pp']:.3f}pp, SR60={r24['sr_T60']:.3f}",
            flush=True,
        )
    print(f"  Spend: ${client.stats['est_cost_usd']:.4f} | Saved -> {out_path}", flush=True)
    return out


# =============================================================================
# 实验 2：System 1 vs System 2 思考深度与模型档位对照
# =============================================================================


def run_exp2_thinking_ablation(
    reps: int = 2,
    workers: int = 20,
    menu_cost_usd: float = 2117.0,
) -> Dict[str, Any]:
    """实验 2：对比 v4-pro(NONE) / flash(NONE) / flash(MEDIUM) 与已有 v4-pro(MEDIUM)。"""
    t0 = time.perf_counter()
    print("=== [exp2-thinking] System 1 vs System 2 思考深度与模型档位对照 ===", flush=True)
    re_sol, _ = load_ge_v3_solution("re")
    p_ref = re_sol.sol.params
    ss = re_sol.sol.ss
    kal = solve_public_kalman(p_ref)
    ref_G = (re_sol.sol.G_surf, re_sol.sol.z_grid, re_sol.sol.rad_grid)

    sys_full = build_system_prompt(menu_cost_usd, "regular", "full", "asc", include_asymmetry_hint=False)
    sys_fix = build_system_prompt(menu_cost_usd, "regular", "fixed_expectation", "asc", include_asymmetry_hint=False)

    configs = [
        ("deepseek-v4-pro", "NONE"),
        ("deepseek-flash", "NONE"),
        ("deepseek-flash", "MEDIUM"),
    ]
    results: Dict[str, Any] = {}

    for mdl, tl in configs:
        tag = f"{mdl}_{tl.lower()}"
        client = CachedGeminiClient(model=mdl, cache_name=f"diag_exp2_{tag}")
        reqs_full: List[LLMRequest] = []
        reqs_fix: List[LLMRequest] = []

        # Part A: C1 8 histories
        for sc_name, hist in C1_HISTORIES.items():
            snap = FirmFinancialSnapshot(
                rp_cur=0.0, a_cur=0.0, c_dev=0.0, y_scale=1.0, mc_macro_ratio=1.0,
                menu_cost_usd=menu_cost_usd, history_pi_monthly_pct=hist,
            )
            up = build_user_prompt(snap, mode="full", template="A", include_profit_hint=False, include_3m_avg=False)
            for r in range(reps):
                reqs_full.append(LLMRequest(f"C1_{sc_name}", sys_full, up, rep_idx=r, thinking_level=tl))

        # Part B: Clean L115-free fixed-exp cost asymmetry (+-10%, +-5%)
        for w in (10.0, -10.0, 5.0, -5.0):
            for rp0 in (-0.02, 0.00, 0.02):
                snap = FirmFinancialSnapshot(
                    rp_cur=rp0, a_cur=0.0, c_dev=0.0, y_scale=1.0, mc_macro_ratio=1.0,
                    menu_cost_usd=menu_cost_usd, cost_wedge_pct=w, fixed_expected_inflation_12m_pct=3.36,
                )
                up = build_user_prompt(snap, mode="fixed_expectation", template="A", include_profit_hint=False)
                for r in range(reps):
                    reqs_fix.append(LLMRequest(f"B_w{w:+.0f}_rp{rp0:+.2f}", sys_fix, up, rep_idx=r, thinking_level=tl))

        # Part C: 3 a x 11 gap steady-state slice at f12=3.36% (for Young 2D steady moments + IRF)
        for a_val in DIAG_A_3:
            for gap_val in GRID2D_GAP_11:
                snap = FirmFinancialSnapshot(
                    rp_cur=float(gap_val) - float(a_val), a_cur=float(a_val),
                    c_dev=0.0, y_scale=1.0, mc_macro_ratio=1.0,
                    menu_cost_usd=menu_cost_usd, fixed_expected_inflation_12m_pct=3.36,
                )
                up = build_user_prompt(snap, mode="fixed_expectation", template="A", include_profit_hint=False)
                for r in range(reps):
                    reqs_fix.append(LLMRequest(f"G_a{a_val:+.2f}_g{gap_val:+.3f}", sys_fix, up, rep_idx=r, thinking_level=tl))

        res_full = client.run_batch(reqs_full, validator=validate_full_response, max_workers=workers, progress_label=f"Exp2F-{tag}")
        res_fix = client.run_batch(reqs_fix, validator=validate_fixed_exp_response, max_workers=workers, progress_label=f"Exp2X-{tag}")
        by_id: Dict[str, List[Dict[str, Any]]] = {}
        for r in res_full + res_fix:
            by_id.setdefault(r["task_id"], []).append(r)

        # Summarize C1
        base_f12 = float(np.mean([float(r["parsed"]["expected_inflation_12m_pct"]) for r in by_id["C1_base_flat"] if r.get("ok")]))
        c1_map: Dict[str, Optional[float]] = {}
        for sc_name, hist in C1_HISTORIES.items():
            zh = p_ref.mu
            for pi_m in hist:
                zp = (1.0 - p_ref.rho_z) * p_ref.mu + p_ref.rho_z * zh
                zh = zp + kal.K_S * (pi_m / 100.0 - zp)
            re_f12 = float(forecast_12m_behavioral(np.array([zh]), p_ref, m_cog=1.0)[0]) * 100.0
            oks = [r["parsed"] for r in by_id[f"C1_{sc_name}"] if r.get("ok")]
            ai_f12 = float(np.mean([float(x["expected_inflation_12m_pct"]) for x in oks])) if oks else base_f12
            re_rev = re_f12 - 1200.0 * p_ref.mu
            c1_map[sc_name] = round((ai_f12 - base_f12) / re_rev, 2) if abs(re_rev) > 0.05 else None
        s1_vals = [c1_map[k] for k in ("one_shock_+0.6", "one_shock_+1.2", "one_shock_-0.6") if c1_map.get(k) is not None]
        su_vals = [c1_map[k] for k in ("two_shocks_+0.6", "three_shocks_+0.6", "three_shocks_+1.0") if c1_map.get(k) is not None]
        slope_1m = float(np.mean(s1_vals)) if s1_vals else 0.5
        slope_up = float(np.mean(su_vals)) if su_vals else 1.0
        slope_dn = float(c1_map["two_shocks_-0.6"]) if c1_map.get("two_shocks_-0.6") is not None else 0.5

        # Summarize Mod B clean asymmetry
        pt = {}
        for w in (10.0, -10.0, 5.0, -5.0):
            dps = []
            for rp0 in (-0.02, 0.00, 0.02):
                oks = [r["parsed"] for r in by_id[f"B_w{w:+.0f}_rp{rp0:+.2f}"] if r.get("ok")]
                dps.extend([float(x["price_change_pct"]) for x in oks])
            pt[f"{w:+.0f}%"] = float(np.mean(dps)) / w if dps else 0.0
        asym_10 = round(pt["+10%"] / max(pt["-10%"], 1e-6), 2)
        asym_5 = round(pt["+5%"] / max(pt["-5%"], 1e-6), 2)

        # Build steady-state Ss policy (replicate 3.36% slice across f12 with constant slope shift for clean steady-state + IRF check)
        ml = list(DISCRETE_MENU_PCT)
        probs_3a = np.zeros((1, len(DIAG_A_3), len(GRID2D_GAP_11), len(ml)), dtype=np.float64)
        for ja, a_val in enumerate(DIAG_A_3):
            for jg, gap_val in enumerate(GRID2D_GAP_11):
                oks = [r["parsed"] for r in by_id[f"G_a{a_val:+.2f}_g{gap_val:+.3f}"] if r.get("ok")]
                if oks:
                    for x in oks:
                        probs_3a[0, ja, jg, ml.index(int(round(float(x["price_change_pct"]))))] += 1.0
                    probs_3a[0, ja, jg] /= len(oks)
                else:
                    probs_3a[0, ja, jg, ml.index(0)] = 1.0
        sL0, sU0, wL0, wU0, gu0, gd0 = _extract_ss_params_from_grid(GRID2D_GAP_11, probs_3a)
        # Replicate slice across 2 f12 points for clean steady-state & direct-cost beta_c=0.35 Young GE evaluation
        pol = StochasticGrid2DPolicy(
            name=f"Exp2-{tag}",
            f12_grid=np.array([0.5, 10.0], dtype=np.float64),
            a_grid=DIAG_A_3,
            gap_grid=GRID2D_GAP_11,
            probs=np.repeat(probs_3a, 2, axis=0),
            params=p_ref,
            ss=ss,
            exp_model=NonlinearC1Exp(p_ref, slope_1m=slope_1m, slope_up_run=slope_up, slope_dn_run=slope_dn, f12_base_pct=base_f12),
            beta_c=0.35,
            exact_ss_params=(
                np.repeat(sL0, 2, axis=0), np.repeat(sU0, 2, axis=0),
                np.repeat(wL0, 2, axis=0), np.repeat(wU0, 2, axis=0),
                np.repeat(gu0, 2, axis=0), np.repeat(gd0, 2, axis=0),
            ),
        )
        ev = evaluate_grid2d_battery(pol, p_ref, ref_G, T_steady=600, burn=120, n_rp_hist=321)
        st, irf, cc = ev["steady"], ev["monetary_irf"], ev["common_cost"]
        results[tag] = {
            "model": mdl, "thinking_level": tl,
            "c1_slopes": {"1m_mean": round(slope_1m, 2), "up_run_mean": round(slope_up, 2), "dn_run": round(slope_dn, 2), "all": c1_map},
            "mod_b_clean": {"pt": {k: round(v * 100.0, 1) for k, v in pt.items()}, "asym_10pct": asym_10, "asym_5pct": asym_5},
            "ss_at_336": {"sL": [round(float(x), 4) for x in sL0[0]], "sU": [round(float(x), 4) for x in sU0[0]]},
            "young_steady": {
                "freq_pct": round(st["freq_monthly_pct"], 2),
                "abs_dp_pct": round(st["mean_abs_dp_pct"], 2),
                "frac_up_pct": round(st["frac_up_pct"], 1),
                "kurt": round(st["kurtosis_all2016"], 2),
                "var_c_x1e4": round(st["var_c_x1e4"], 4),
            },
            "young_irf": {
                "h0_pct": round(irf["h0_pct"], 1),
                "cum_36m": round(irf["cum_mult_36m"], 3),
                "cum_pos": round(irf["cum_pos_mult"], 3),
                "hl_months": round(irf["half_life_months"], 2),
            },
            "anon_ge_asym": {"asym_10": round(cc["asym_10pct_h0"], 2), "asym_5": round(cc["asym_5pct_h0"], 2)},
            "api_stats": client.stats,
        }
        print(
            f"  [{tag:22s}] C1(1m/up/dn)={slope_1m:.2f}/{slope_up:.2f}/{slope_dn:.2f}x | "
            f"ModB clean ±5%={asym_5:.2f}x ±10%={asym_10:.2f}x | "
            f"freq={st['freq_monthly_pct']:.2f}%, |dp|={st['mean_abs_dp_pct']:.2f}%, Kurt={st['kurtosis_all2016']:.2f}, "
            f"V(C)={st['var_c_x1e4']:.4f}, HL={irf['half_life_months']:.2f}m | cost=${client.stats['est_cost_usd']:.4f}",
            flush=True,
        )

    out = {"meta": {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "elapsed_s": round(time.perf_counter() - t0, 1)}, "variants": results}
    out_path = OUT_DIR / "diag_exp2_thinking_ablation_deepseek.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path}", flush=True)
    return out


# =============================================================================
# 实验 3A：CGK (2018) 公开信息干预 RCT 外部锚定 + 实验 3B：Model D 私人信号面板
# =============================================================================


def run_exp3_cgk_and_model_d(
    model: str = "deepseek-v4-pro",
    thinking_levels: Sequence[str] = ("MEDIUM", "NONE"),
    workers: int = 20,
    menu_cost_usd: float = 2117.0,
) -> Dict[str, Any]:
    """实验 3：CGK (2018) RCT 信息更新弹性外部锚定 + Model D 私人信号面板回归 (beta_CG / beta_ind)。"""
    t0 = time.perf_counter()
    print(f"=== [exp3-cgk-modeld] CGK (2018) RCT + Model D 私人信号面板 | {model} ({list(thinking_levels)}) ===", flush=True)
    sys_full = build_system_prompt(menu_cost_usd, "regular", "full", "asc", include_asymmetry_hint=False)

    # ---------- Part 3A: CGK (2018) RCT ----------
    # 12 realistic dispersed prior environments (6-month local/observed inflation histories spanning ~1.2% to ~9.5%)
    prior_profiles = [
        ("p01_low_1.2", (0.10, 0.12, 0.08, 0.10, 0.12, 0.08)),
        ("p02_low_1.8", (0.15, 0.16, 0.14, 0.15, 0.16, 0.14)),
        ("p03_low_2.4", (0.20, 0.22, 0.18, 0.20, 0.22, 0.18)),
        ("p04_base_3.4", (0.28, 0.28, 0.28, 0.28, 0.28, 0.28)),
        ("p05_mod_4.5", (0.35, 0.38, 0.36, 0.40, 0.38, 0.40)),
        ("p06_mod_5.4", (0.42, 0.46, 0.44, 0.48, 0.45, 0.48)),
        ("p07_hi_6.2", (0.50, 0.52, 0.54, 0.50, 0.54, 0.55)),
        ("p08_hi_7.2", (0.58, 0.60, 0.62, 0.58, 0.62, 0.62)),
        ("p09_hi_8.2", (0.66, 0.70, 0.68, 0.70, 0.68, 0.70)),
        ("p10_hi_9.2", (0.75, 0.78, 0.76, 0.78, 0.80, 0.78)),
        ("p11_vol_up", (0.28, 0.30, 0.45, 0.60, 0.70, 0.80)),
        ("p12_vol_dn", (0.70, 0.65, 0.50, 0.35, 0.20, 0.10)),
    ]
    cgk_arms = {
        "ctrl": "none.",
        "T_cb_target": (
            "Public information release (Central Bank): The central bank's official inflation target is 3.36% "
            "per year, and its professional staff forecast released today projects economy-wide inflation over "
            "the next 12 months to be 3.4%."
        ),
        "T_recent_cpi": (
            "Public information release (Statistical Agency): According to the official national statistics "
            "bureau report released today, actual economy-wide CPI inflation over the past 12 months was 3.4%."
        ),
    }

    # ---------- Part 3B: Model D Paired Private-Signal Panel ----------
    p_d = InfoMicroParams()  # rho_z=0.90, sigma_u=0.00060, sigma_eta=0.0035, sigma_eps=0.0022
    kal_d = solve_dual_kalman(p_d)
    rng = np.random.default_rng(202612)
    burn_d = 36
    n_q = 24  # 24 quarters (k=3 months apart -> 72 evaluation months)
    n_firms = 8
    n_tot = burn_d + n_q * 3 + 16
    z_d = np.empty(n_tot, dtype=np.float64)
    pi_d = np.empty(n_tot, dtype=np.float64)
    z_cur = p_d.pi_bar
    for t in range(n_tot):
        z_cur = (1.0 - p_d.rho_z) * p_d.pi_bar + p_d.rho_z * z_cur + p_d.sigma_u * rng.standard_normal()
        z_d[t] = z_cur
        pi_d[t] = z_cur + p_d.sigma_eta * rng.standard_normal()
    s_d = z_d[:, None] + p_d.sigma_eps * rng.standard_normal((n_tot, n_firms))

    # Exact paired RE Kalman benchmark on this EXACT (z_d, pi_d, s_d) sample
    z_hat_re = np.full((n_tot, n_firms), p_d.pi_bar, dtype=np.float64)
    for t in range(1, n_tot):
        zp = (1.0 - p_d.rho_z) * p_d.pi_bar + p_d.rho_z * z_hat_re[t - 1]
        z_hat_re[t] = zp + kal_d.K_pi * (pi_d[t] - zp) + kal_d.K_s * (s_d[t] - zp)
    f12_re_all = forecast_12m_micro(z_hat_re, p_d) * 100.0
    realized_12m = np.array([float(np.sum(pi_d[t + 1 : t + 13])) * 100.0 for t in range(n_tot - 12)], dtype=np.float64)

    q_times = np.arange(burn_d, burn_d + n_q * 3, 3)  # 24 quarterly dates (k=3)

    def _eval_cg_bgms_matrix(f12_mat: np.ndarray) -> Dict[str, float]:
        """在 (n_q, n_firms) 季度 12m 预测矩阵上计算标准 CG 2015 beta_CG 与 BGMS 2020 beta_ind。"""
        # Horizon-matched revision F_t - F_{t-3} (quarterly k=3)
        real_q = realized_12m[q_times[1:]]  # (n_q-1,)
        f_cur = f12_mat[1:]                 # (n_q-1, n_firms)
        f_lag = f12_mat[:-1]                # (n_q-1, n_firms)
        f_bar_cur = np.mean(f_cur, axis=1)
        f_bar_lag = np.mean(f_lag, axis=1)
        beta_cg = _ols_slope(f_bar_cur - f_bar_lag, real_q - f_bar_cur)

        err_ind = real_q[:, None] - f_cur
        rev_ind = f_cur - f_lag
        beta_ind_pool = _ols_slope(rev_ind.ravel(), err_ind.ravel())
        err_dm = err_ind - np.mean(err_ind, axis=0, keepdims=True)
        rev_dm = rev_ind - np.mean(rev_ind, axis=0, keepdims=True)
        beta_ind_fe = _ols_slope(rev_dm.ravel(), err_dm.ravel())
        disp_sd = float(np.mean(np.std(f12_mat, axis=1, ddof=1)))
        rmse = float(math.sqrt(np.mean((real_q - f_bar_cur) ** 2)))
        return {
            "beta_cg": round(beta_cg, 3),
            "beta_ind_pooled": round(beta_ind_pool, 3),
            "beta_ind_fe": round(beta_ind_fe, 3),
            "cross_firm_sd_pp": round(disp_sd, 3),
            "consensus_rmse_pp": round(rmse, 3),
        }

    re_paired = _eval_cg_bgms_matrix(f12_re_all[q_times])
    print(f"  [Model D Paired RE] {re_paired}", flush=True)

    # Custom Model D system prompt: replace Model C's inflation environment section cleanly (no 99%/±0.60pp contradiction)
    env_marker = "# Economy-wide inflation environment"
    act_marker = "# Available pricing actions"
    assert env_marker in sys_full and act_marker in sys_full, "Expected markers missing in sys_full"
    pre_env = sys_full.split(env_marker, 1)[0]
    post_env = act_marker + sys_full.split(act_marker, 1)[1]
    model_d_env = (
        "# Economy-wide inflation environment and private industry signal\n\n"
        "Over the long run, economy-wide inflation averages 3.36% per year (0.28% per month). "
        "Actual monthly economy-wide inflation equals an unobserved persistent underlying trend plus an independent temporary monthly shock:\n"
        "- Underlying trend: About 90% of any deviation from 3.36% per year carries over from one month to the next. "
        "Each month, a new trend shock shifts the underlying monthly trend rate by a typical size of ±0.06 percentage points "
        "(about ±0.72 percentage points annualized; over long horizons the annualized trend stays within roughly 1.7% to 5.0% about two-thirds of the time).\n"
        "- Public inflation noise: Each monthly economy-wide inflation reading adds an independent temporary fluctuation with a typical size of ±0.35 percentage points in that month.\n"
        "- Private industry signal: In addition to economy-wide inflation, your firm observes a private monthly industry cost-pressure signal reflecting the same hidden underlying trend "
        "plus an independent firm-level temporary noise shock with a typical size of ±0.22 percentage points per month.\n"
        "- You do not observe the hidden underlying trend directly; you only observe the recent monthly public inflation readings and your firm's private monthly signals.\n\n"
    )
    sys_model_d = pre_env + model_d_env + post_env
    assert "99%" not in sys_model_d and "0.60" not in sys_model_d, "Stale Model C parameters leaked into sys_model_d"

    all_out: Dict[str, Any] = {"re_paired_model_d": re_paired, "by_thinking": {}}
    for tl in thinking_levels:
        tag = f"{model}_{tl.lower()}"
        client = CachedGeminiClient(model=model, cache_name=f"diag_exp3_{tag}")

        # Build CGK requests (12 priors x 3 arms x 2 reps = 72)
        cgk_reqs: List[LLMRequest] = []
        for pname, hist in prior_profiles:
            for arm, ev_s in cgk_arms.items():
                snap = FirmFinancialSnapshot(
                    rp_cur=0.0, a_cur=0.0, c_dev=0.0, y_scale=1.0, mc_macro_ratio=1.0,
                    menu_cost_usd=menu_cost_usd, history_pi_monthly_pct=hist, upcoming_event=ev_s,
                )
                up = build_user_prompt(snap, mode="full", template="A", include_profit_hint=False, include_3m_avg=False)
                for r in range(2):
                    cgk_reqs.append(LLMRequest(f"CGK_{pname}_{arm}", sys_full, up, rep_idx=r, thinking_level=tl))

        # Build Model D requests (24 quarters x 8 firms = 192)
        md_reqs: List[LLMRequest] = []
        for iq, t_idx in enumerate(q_times):
            pi_win = [round(float(pi_d[t_idx - 5 + j]) * 100.0, 2) for j in range(6)]
            for fi in range(n_firms):
                s_win = [round(float(s_d[t_idx - 5 + j, fi]) * 100.0, 2) for j in range(6)]
                priv_lines = "\n".join(
                    f"  - Month t-{6-j}: economy-wide inflation {pi_win[j]:+.2f}% (ann. {pi_win[j]*12:+.1f}%), "
                    f"your firm's private industry signal {s_win[j]:+.2f}% (ann. {s_win[j]*12:+.1f}%)"
                    for j in range(6)
                )
                up_d = (
                    f"This month's operating report for your firm:\n\n"
                    f"Your current posted price is $100.00 (economy average $100.00), unit cost $75.00, "
                    f"economy-wide real demand +0.0% vs normal, fixed repricing fee ${menu_cost_usd:,.0f}.\n\n"
                    f"Recent monthly data observed by your firm (last 6 months):\n{priv_lines}\n\n"
                    f"Known upcoming events: none.\n\n"
                    f"What is your 12-month economy-wide inflation forecast (point estimate and 7-bin probabilities), "
                    f"and what pricing decision do you make this month? Respond with ONLY the JSON object."
                )
                md_reqs.append(LLMRequest(f"MD_q{iq:02d}_f{fi}", sys_model_d, up_d, rep_idx=0, thinking_level=tl))

        recs = client.run_batch(cgk_reqs + md_reqs, validator=validate_full_response, max_workers=workers, progress_label=f"Exp3-{tag}")
        by_id: Dict[str, List[Dict[str, Any]]] = {}
        for r in recs:
            by_id.setdefault(r["task_id"], []).append(r)

        # Analyze CGK (2018) update weights
        priors_val = {}
        cgk_rows = []
        for pname, _ in prior_profiles:
            c_oks = [r["parsed"] for r in by_id.get(f"CGK_{pname}_ctrl", []) if r.get("ok")]
            p_f12 = float(np.mean([float(x["expected_inflation_12m_pct"]) for x in c_oks])) if c_oks else 3.4
            priors_val[pname] = p_f12
            row = {"profile": pname, "prior_f12": round(p_f12, 3)}
            for arm in ("T_cb_target", "T_recent_cpi"):
                t_oks = [r["parsed"] for r in by_id.get(f"CGK_{pname}_{arm}", []) if r.get("ok")]
                row[arm] = round(float(np.mean([float(x["expected_inflation_12m_pct"]) for x in t_oks])), 3) if t_oks else p_f12
            cgk_rows.append(row)

        cgk_weights = {}
        for arm in ("T_cb_target", "T_recent_cpi"):
            gaps = np.array([3.4 - r["prior_f12"] for r in cgk_rows], dtype=np.float64)
            revs = np.array([r[arm] - r["prior_f12"] for r in cgk_rows], dtype=np.float64)
            w_ols = _ols_slope(gaps, revs)
            cgk_weights[arm] = {
                "update_weight_w": round(w_ols, 3),
                "mean_abs_gap_pp": round(float(np.mean(np.abs(gaps))), 3),
                "mean_abs_rev_pp": round(float(np.mean(np.abs(revs))), 3),
            }

        # Analyze Model D panel
        f12_llm = np.full((n_q, n_firms), 3.36, dtype=np.float64)
        ok_md = 0
        for iq in range(n_q):
            for fi in range(n_firms):
                oks = [r["parsed"] for r in by_id.get(f"MD_q{iq:02d}_f{fi}", []) if r.get("ok")]
                if oks:
                    ok_md += 1
                    f12_llm[iq, fi] = float(oks[0]["expected_inflation_12m_pct"])
        md_res = _eval_cg_bgms_matrix(f12_llm)
        md_res["ok_rate"] = round(ok_md / (n_q * n_firms), 4)

        all_out["by_thinking"][tl] = {
            "cgk_2018_rct": {"weights": cgk_weights, "rows": cgk_rows, "empirical_cgk_range": "0.35-0.55"},
            "model_d_panel": md_res,
            "api_stats": client.stats,
        }
        print(
            f"  [Exp3 {tag}] CGK w(CB_target)={cgk_weights['T_cb_target']['update_weight_w']:.3f}, "
            f"w(CPI)={cgk_weights['T_recent_cpi']['update_weight_w']:.3f} (emp 0.35-0.55) | "
            f"Model D: beta_CG={md_res['beta_cg']:+.3f}, beta_ind(pool/FE)={md_res['beta_ind_pooled']:+.3f}/{md_res['beta_ind_fe']:+.3f}, "
            f"disp={md_res['cross_firm_sd_pp']:.3f}pp | cost=${client.stats['est_cost_usd']:.4f}",
            flush=True,
        )

    out_path = OUT_DIR / f"diag_exp3_cgk_modeld_{model}.json"
    all_out["meta"] = {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "model": model, "elapsed_s": round(time.perf_counter() - t0, 1)}
    out_path.write_text(json.dumps(all_out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path}", flush=True)
    return all_out


def main() -> None:
    ap = argparse.ArgumentParser(description="MenuLLM DeepSeek 3-in-1 Diagnostic & External Anchor Suite")
    ap.add_argument("--mode", choices=["dry-check", "exp1-memory", "exp2-thinking", "exp3-cgk-modeld", "all"], default="dry-check")
    ap.add_argument("--model", type=str, default="deepseek-v4-pro")
    ap.add_argument("--workers", type=int, default=20)
    args = ap.parse_args()

    if args.mode == "dry-check":
        pol, p_ref, _, _ = _load_cached_llm_2d_policy(args.model, "MEDIUM", 2117.0)
        p_d = InfoMicroParams()
        kal_d = solve_dual_kalman(p_d)
        print(f"dry-check OK: loaded {pol.name} | Model D K_pi={kal_d.K_pi:.4f}, K_s={kal_d.K_s:.4f}")
        sample = _build_long_memory_user_prompt([0.78]*24, [0.78]*24, "3-year 9.4% context", "none.")
        print("Long24 prompt chars:", len(sample))
    elif args.mode == "exp1-memory":
        run_exp1_long_memory_disinflation(model=args.model, workers=min(args.workers, 8))
    elif args.mode == "exp2-thinking":
        run_exp2_thinking_ablation(workers=args.workers)
    elif args.mode == "exp3-cgk-modeld":
        run_exp3_cgk_and_model_d(model=args.model, workers=args.workers)
    else:
        run_exp1_long_memory_disinflation(model=args.model, workers=min(args.workers, 8))
        run_exp2_thinking_ablation(workers=args.workers)
        run_exp3_cgk_and_model_d(model=args.model, workers=args.workers)


if __name__ == "__main__":
    main()
