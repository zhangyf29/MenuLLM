"""
MenuLLM — 赛道二（微观私人信号考场：Model D + CGK 2018 RCT）SPP v4.1 跨模型家族对称执行与评估器
=================================================================================================
严格锁定 SPP v4.1 版本 B（$2,133 + 9 档 $80-$120 价量表 + 纯现状销量毛利行 + 零术语合规守卫），
对 DeepSeek-V4-Pro (LOW, cap=32768) 与 Gemini-4-Carbon (MEDIUM, 纯 Batch 5 折 max_backfill_direct=0,
cap=32768) 施加 100% 相同的 32 季度 x 8 企业双信号面板（256 条）与 12 先验 x 3 组 x 2 次 CGK (2018)
随机信息干预（72 条），合计 328 条/模型。

除单模型独立结果外，同步构造：
  1. 16 企业 x 32 季度（512 观测）50/50 跨家族混合面板（8 DS + 8 GM），检验跨家族信念异质性
     能否内生恢复 Coibion–Gorodnichenko (2015) 共识反应不足 (beta_CG > 0) 与 BGMS (2020)
     个体固定效应过度反应 (beta_ind_FE < 0) 共存；
  2. 严格无重复私人信号路径的 8 企业 50/50 交叉拆分对照（Split A: DS f0..3 + GM f4..7；
     Split B: DS f4..7 + GM f0..3），排除同源信号复制疑虑；
  3. 精确配对纯理论四基准（re_12m_window 有限窗贝叶斯、re_full、cd_m085、de_theta05、de_cd_05_085），
     统一输出 OLS / Newey-West (L=4) / 季度聚类 / Driscoll-Kraay (L=4) 四套标准误。

模式：
  --mode dry-run   零 API 核验全部 328 条提示词合规性、缓存命中与成本估算
  --mode run       执行 API 调用并无损缓存至 track2_v41_armB_micro_{model}_{tl}.jsonl
  --mode eval      全零 API 计量回归与跨家族混合面板评估，写出 track2_v41_micro_comparison.json
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

CODE_DIR = pathlib.Path(__file__).resolve().parent
OUT_DIR = CODE_DIR.parent / "实验输出"
CACHE_DIR = OUT_DIR / "llm_cache"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from behavioral_ge_solver import (
    DEFAULT_M_COG_MONTHLY,
    DEFAULT_THETA_DIAG,
    MODEL_C_RHO099_RHO_Z,
    MODEL_C_RHO099_SIGMA_ETA,
    MODEL_C_RHO099_SIGMA_U,
)
from info_micro_solver import InfoMicroParams, solve_dual_kalman
from llm_client import CachedGeminiClient, LLMRequest
from prompts import FirmFinancialSnapshot
from prompts_natural import (
    FORMAL_MENU_COST_USD,
    assert_spp_compliant,
    audit_cot_mode,
    build_natural_model_d_user_prompt,
    build_natural_system_prompt,
    build_natural_user_prompt,
    make_free_full_validator,
    make_free_model_d_validator,
)
from stage3_experiments import _bins_stats


MODEL_CFG: Dict[str, Tuple[str, Optional[float], bool]] = {
    "deepseek-v4-pro": ("LOW", 0.7, False),
    "gemini-4-carbon": ("MEDIUM", None, True),
}

N_QUARTERS = 32
N_FIRMS = 8
HIST_WINDOW = 12
DGP_SEED = 20261221
BURN_D = 60

CGK_PRIOR_PROFILES: Tuple[Tuple[str, Tuple[float, ...]], ...] = (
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
)

CGK_ARMS: Dict[str, str] = {
    "ctrl": "None.",
    "T_cb_target": (
        "News note from finance: The central bank's official inflation target is 3.4% a year, "
        "and its staff forecast released today expects overall market prices to rise 3.4% over the next 12 months."
    ),
    "T_recent_cpi": (
        "News note from finance: According to today's official national statistics report, "
        "overall market prices rose 3.4% over the past 12 months."
    ),
}


# =============================================================================
# 1. 计量工具：OLS / Newey-West (L=4) / 季度聚类 / Driscoll-Kraay (L=4)
# =============================================================================


def _ols_slope_se(x: np.ndarray, y: np.ndarray) -> Tuple[float, float]:
    n = x.size
    if n < 3:
        return 0.0, float("nan")
    xm = x - np.mean(x)
    ym = y - np.mean(y)
    sxx = float(np.dot(xm, xm))
    if sxx <= 1e-18:
        return 0.0, float("nan")
    b = float(np.dot(xm, ym) / sxx)
    resid = ym - b * xm
    s2 = float(np.dot(resid, resid)) / (n - 2)
    return b, math.sqrt(max(s2 / sxx, 0.0))


def _newey_west_slope_se(x: np.ndarray, y: np.ndarray, max_lag: int = 4) -> Tuple[float, float]:
    n = x.size
    if n < 4:
        return _ols_slope_se(x, y)
    xm = x - np.mean(x)
    ym = y - np.mean(y)
    sxx = float(np.dot(xm, xm))
    if sxx <= 1e-18:
        return 0.0, float("nan")
    b = float(np.dot(xm, ym) / sxx)
    e = ym - b * xm
    score = xm * e
    s_hat = float(np.dot(score, score))
    L = min(max_lag, n - 2)
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        s_hat += 2.0 * w * float(np.dot(score[lag:], score[:-lag]))
    dof_adj = n / max(n - 2, 1)
    var_b = max(dof_adj * s_hat / (sxx * sxx), 0.0)
    return b, math.sqrt(var_b)


def _panel_cluster_dk_se(
    rev: np.ndarray,  # (T, N)
    err: np.ndarray,  # (T, N)
    demean_firm: bool = False,
    dk_lag: int = 4,
) -> Dict[str, float]:
    T, N = rev.shape
    X = rev - np.mean(rev, axis=0, keepdims=True) if demean_firm else rev - np.mean(rev)
    Y = err - np.mean(err, axis=0, keepdims=True) if demean_firm else err - np.mean(err)
    sxx = float(np.sum(X * X))
    if sxx <= 1e-18:
        return {"beta": 0.0, "se_ols": float("nan"), "se_cluster_q": float("nan"), "se_dk": float("nan")}
    b = float(np.sum(X * Y) / sxx)
    E = Y - b * X
    dof = max(T * N - (N + 1 if demean_firm else 2), 1)
    se_ols = math.sqrt(max(float(np.sum(E * E)) / dof / sxx, 0.0))

    S_t = np.sum(X * E, axis=1)  # (T,)
    c_adj = T / max(T - 1, 1)
    var_cl = max(c_adj * float(np.dot(S_t, S_t)) / (sxx * sxx), 0.0)
    se_cl = math.sqrt(var_cl)

    s_dk = float(np.dot(S_t, S_t))
    L = min(dk_lag, T - 2)
    for lag in range(1, L + 1):
        w = 1.0 - lag / (L + 1.0)
        s_dk += 2.0 * w * float(np.dot(S_t[lag:], S_t[:-lag]))
    var_dk = max(c_adj * s_dk / (sxx * sxx), 0.0)
    se_dk = math.sqrt(var_dk)
    return {
        "beta": round(b, 4),
        "se_ols": round(se_ols, 4),
        "se_cluster_q": round(se_cl, 4),
        "se_dk": round(se_dk, 4),
    }


def _eval_model_d_panel_robust(
    f12_mat: np.ndarray,
    fm4_15_mat: np.ndarray,
    realized_q: np.ndarray,
) -> Dict[str, Any]:
    real_t = realized_q[1:]
    f_cur = f12_mat[1:]

    def _block(f_lag: np.ndarray) -> Dict[str, Any]:
        f_bar_cur = np.mean(f_cur, axis=1)
        f_bar_lag = np.mean(f_lag, axis=1)
        b_cg, se_cg_ols = _ols_slope_se(f_bar_cur - f_bar_lag, real_t - f_bar_cur)
        _, se_cg_nw = _newey_west_slope_se(f_bar_cur - f_bar_lag, real_t - f_bar_cur, max_lag=4)

        err_ind = real_t[:, None] - f_cur
        rev_ind = f_cur - f_lag
        pool = _panel_cluster_dk_se(rev_ind, err_ind, demean_firm=False, dk_lag=4)
        fe = _panel_cluster_dk_se(rev_ind, err_ind, demean_firm=True, dk_lag=4)
        return {
            "beta_cg": round(b_cg, 4),
            "beta_cg_se_ols": round(se_cg_ols, 4),
            "beta_cg_se_nw4": round(se_cg_nw, 4),
            "beta_ind_pooled": pool["beta"],
            "beta_ind_pooled_se_ols": pool["se_ols"],
            "beta_ind_pooled_se_cluster_q": pool["se_cluster_q"],
            "beta_ind_pooled_se_dk4": pool["se_dk"],
            "beta_ind_fe": fe["beta"],
            "beta_ind_fe_se_ols": fe["se_ols"],
            "beta_ind_fe_se_cluster_q": fe["se_cluster_q"],
            "beta_ind_fe_se_dk4": fe["se_dk"],
        }

    f_bar = np.mean(f_cur, axis=1)
    return {
        "n_quarters_eval": int(f_cur.shape[0]),
        "n_firms": int(f_cur.shape[1]),
        "n_firm_quarters_eval": int(f_cur.size),
        "fixed_target": _block(fm4_15_mat[:-1]),
        "rolling_window": _block(f12_mat[:-1]),
        "cross_firm_sd_pp": round(float(np.mean(np.std(f12_mat, axis=1, ddof=1))), 4),
        "consensus_rmse_pp": round(float(math.sqrt(np.mean((real_t - f_bar) ** 2))), 4),
        "mean_f12_pct": round(float(np.mean(f12_mat)), 4),
        "mean_fm4_15_pct": round(float(np.mean(fm4_15_mat)), 4),
    }


# =============================================================================
# 2. Model D DGP 与精确配对理论基准（re_12m_window / RE / CD / DE / DE+CD）
# =============================================================================


def simulate_model_d_panel() -> Tuple[InfoMicroParams, Any, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    p_d = InfoMicroParams(
        pi_bar=0.0028,
        rho_z=MODEL_C_RHO099_RHO_Z,
        sigma_u=MODEL_C_RHO099_SIGMA_U,
        sigma_eta=MODEL_C_RHO099_SIGMA_ETA,
        sigma_eps=0.0038,
    )
    kal_d = solve_dual_kalman(p_d)
    rng = np.random.default_rng(DGP_SEED)
    n_tot = BURN_D + N_QUARTERS * 3 + 20
    z_d = np.empty(n_tot, dtype=np.float64)
    pi_d = np.empty(n_tot, dtype=np.float64)
    z_cur = p_d.pi_bar
    for t in range(n_tot):
        z_cur = (1.0 - p_d.rho_z) * p_d.pi_bar + p_d.rho_z * z_cur + p_d.sigma_u * rng.standard_normal()
        z_d[t] = z_cur
        pi_d[t] = z_cur + p_d.sigma_eta * rng.standard_normal()
    s_d = z_d[:, None] + p_d.sigma_eps * rng.standard_normal((n_tot, N_FIRMS))
    realized_12m = np.array(
        [float(np.sum(pi_d[t + 1 : t + 13])) * 100.0 for t in range(n_tot - 12)],
        dtype=np.float64,
    )
    q_times = np.arange(BURN_D, BURN_D + N_QUARTERS * 3, 3)
    realized_q = realized_12m[q_times]
    return p_d, kal_d, pi_d, s_d, q_times, realized_q


def _re_exact_12m_window_forecasts(
    pi_d: np.ndarray,
    s_d: np.ndarray,
    q_times: np.ndarray,
    p_d: InfoMicroParams,
    hist_window: int = HIST_WINDOW,
) -> Tuple[np.ndarray, np.ndarray]:
    n_q = len(q_times)
    n_firms = s_d.shape[1]
    sig2_z0 = (p_d.sigma_u ** 2) / (1.0 - p_d.rho_z ** 2)
    r_pi = p_d.sigma_eta ** 2
    r_s = p_d.sigma_eps ** 2
    mult12 = p_d.rho_z * (1.0 - p_d.rho_z ** 12) / (1.0 - p_d.rho_z)
    f12_mat = np.empty((n_q, n_firms), dtype=np.float64)
    fm4_mat = np.empty((n_q, n_firms), dtype=np.float64)

    for iq, t_idx in enumerate(q_times):
        for fi in range(n_firms):
            z_h = p_d.pi_bar
            P_v = sig2_z0
            for j in range(hist_window):
                tt = t_idx - hist_window + 1 + j
                if j > 0:
                    z_h = (1.0 - p_d.rho_z) * p_d.pi_bar + p_d.rho_z * z_h
                    P_v = (p_d.rho_z ** 2) * P_v + (p_d.sigma_u ** 2)
                prec_post = (1.0 / max(P_v, 1e-18)) + (1.0 / r_pi) + (1.0 / r_s)
                P_post = 1.0 / prec_post
                z_h = z_h + (P_post / r_pi) * (pi_d[tt] - z_h) + (P_post / r_s) * (s_d[tt, fi] - z_h)
                P_v = P_post
            f12_mat[iq, fi] = (12.0 * p_d.pi_bar + mult12 * (z_h - p_d.pi_bar)) * 100.0
            fm4_mat[iq, fi] = (12.0 * p_d.pi_bar + (p_d.rho_z ** 3) * mult12 * (z_h - p_d.pi_bar)) * 100.0
    return f12_mat, fm4_mat


def compute_paired_theory_benchmarks(
    p_d: InfoMicroParams,
    kal_d: Any,
    pi_d: np.ndarray,
    s_d: np.ndarray,
    q_times: np.ndarray,
    realized_q: np.ndarray,
) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    f12_w12, fm4_w12 = _re_exact_12m_window_forecasts(pi_d, s_d, q_times, p_d, hist_window=HIST_WINDOW)
    out["RE_12m_window"] = _eval_model_d_panel_robust(f12_w12, fm4_w12, realized_q)

    n_tot = len(pi_d)
    for label, th_d, m_c in (
        ("RE_full", 0.0, 1.0),
        ("CD_m085", 0.0, DEFAULT_M_COG_MONTHLY),
        ("DE_theta05", DEFAULT_THETA_DIAG, 1.0),
        ("DE_CD_05_085", DEFAULT_THETA_DIAG, DEFAULT_M_COG_MONTHLY),
    ):
        z_hat = np.full((n_tot, N_FIRMS), p_d.pi_bar, dtype=np.float64)
        z_act = np.full((n_tot, N_FIRMS), p_d.pi_bar, dtype=np.float64)
        for t in range(1, n_tot):
            zp = (1.0 - p_d.rho_z) * p_d.pi_bar + p_d.rho_z * z_hat[t - 1]
            inn = kal_d.K_pi * (pi_d[t] - zp) + kal_d.K_s * (s_d[t] - zp)
            z_hat[t] = zp + inn
            z_act[t] = z_hat[t] + th_d * inn
        rho_eff = m_c * p_d.rho_z
        mult12 = rho_eff * (1.0 - rho_eff ** 12) / (1.0 - rho_eff)
        f12_all = (12.0 * p_d.pi_bar + mult12 * (z_act - p_d.pi_bar)) * 100.0
        fm4_all = (12.0 * p_d.pi_bar + (rho_eff ** 3) * mult12 * (z_act - p_d.pi_bar)) * 100.0
        out[label] = _eval_model_d_panel_robust(f12_all[q_times], fm4_all[q_times], realized_q)
    return out


# =============================================================================
# 3. 构造 SPP v4.1 版本 B 赛道二全部 328 条请求（256 Model D + 72 CGK RCT）
# =============================================================================


def build_track2_requests(
    thinking_level: str,
    temperature: Optional[float],
    pi_d: np.ndarray,
    s_d: np.ndarray,
    q_times: np.ndarray,
) -> Tuple[
    List[Tuple[LLMRequest, Callable[[Dict[str, Any]], bool]]],
    List[Tuple[LLMRequest, Callable[[Dict[str, Any]], bool]]],
]:
    sys_md = build_natural_system_prompt(
        menu_cost_usd=FORMAL_MENU_COST_USD,
        mode="model_d",
        manager_type="regular",
        gricean_clean=True,
        demand_table_tiers=9,
    )
    sys_full = build_natural_system_prompt(
        menu_cost_usd=FORMAL_MENU_COST_USD,
        mode="full",
        manager_type="regular",
        gricean_clean=True,
        demand_table_tiers=9,
    )

    val_md = make_free_model_d_validator(100.0)
    md_items: List[Tuple[LLMRequest, Callable[[Dict[str, Any]], bool]]] = []
    for iq, t_idx in enumerate(q_times):
        pi_win = [round(float(pi_d[t_idx - HIST_WINDOW + 1 + j]) * 100.0, 2) for j in range(HIST_WINDOW)]
        for fi in range(N_FIRMS):
            s_win = [round(float(s_d[t_idx - HIST_WINDOW + 1 + j, fi]) * 100.0, 2) for j in range(HIST_WINDOW)]
            up_d = build_natural_model_d_user_prompt(
                pi_win, s_win, menu_cost_usd=FORMAL_MENU_COST_USD, include_current_status_line=True
            )
            md_items.append(
                (
                    LLMRequest(
                        task_id=f"T2_MD_q{iq:02d}_f{fi}",
                        system_prompt=sys_md,
                        user_prompt=up_d,
                        rep_idx=0,
                        temperature=temperature,
                        thinking_level=thinking_level,
                        include_thoughts=True,
                    ),
                    val_md,
                )
            )

    val_full = make_free_full_validator(100.0)
    cgk_items: List[Tuple[LLMRequest, Callable[[Dict[str, Any]], bool]]] = []
    for pname, hist in CGK_PRIOR_PROFILES:
        for arm, ev_s in CGK_ARMS.items():
            assert_spp_compliant(ev_s)
            snap = FirmFinancialSnapshot(
                rp_cur=0.0,
                a_cur=0.0,
                c_dev=0.0,
                y_scale=1.0,
                mc_macro_ratio=1.0,
                menu_cost_usd=FORMAL_MENU_COST_USD,
                history_pi_monthly_pct=hist,
                upcoming_event=ev_s,
            )
            up = build_natural_user_prompt(snap, mode="full", include_current_status_line=True)
            for r in range(2):
                cgk_items.append(
                    (
                        LLMRequest(
                            task_id=f"T2_CGK_{pname}_{arm}",
                            system_prompt=sys_full,
                            user_prompt=up,
                            rep_idx=r,
                            temperature=temperature,
                            thinking_level=thinking_level,
                            include_thoughts=True,
                        ),
                        val_full,
                    )
                )

    assert len(md_items) == N_QUARTERS * N_FIRMS == 256
    assert len(cgk_items) == len(CGK_PRIOR_PROFILES) * len(CGK_ARMS) * 2 == 72
    return md_items, cgk_items


def _validate_track2_generic(obj: Dict[str, Any]) -> bool:
    if "expected_inflation_m4_to_m15_pct" in obj:
        return make_free_model_d_validator(100.0)(obj)
    return make_free_full_validator(100.0)(obj)


def _cache_name_for_model(model: str, thinking_level: str) -> str:
    return f"track2_v41_armB_micro_{model.replace('/', '_')}_{thinking_level.lower()}"


# =============================================================================
# 4. 执行与评估模式
# =============================================================================


def run_dry_run(models: Sequence[str]) -> None:
    p_d, kal_d, pi_d, s_d, q_times, realized_q = simulate_model_d_panel()
    theory = compute_paired_theory_benchmarks(p_d, kal_d, pi_d, s_d, q_times, realized_q)
    tm_utc = time.gmtime()
    ds_peak = (tm_utc.tm_wday < 5) and ((1 <= tm_utc.tm_hour < 4) or (6 <= tm_utc.tm_hour < 10))
    print(
        f"=== Track 2 SPP v4.1 Version B Dry-Run | 256 Model D + 72 CGK = 328/model | "
        f"DeepSeek off-peak 50% off NOW = {not ds_peak} (UTC {tm_utc.tm_hour:02d}:{tm_utc.tm_min:02d}) ==="
    )
    print(
        f"  Paired Theory (fixed-target): "
        f"RE_12m_win CG={theory['RE_12m_window']['fixed_target']['beta_cg']:+.3f}/FE={theory['RE_12m_window']['fixed_target']['beta_ind_fe']:+.3f} | "
        f"RE_full CG={theory['RE_full']['fixed_target']['beta_cg']:+.3f}/FE={theory['RE_full']['fixed_target']['beta_ind_fe']:+.3f} | "
        f"CD CG={theory['CD_m085']['fixed_target']['beta_cg']:+.3f}/FE={theory['CD_m085']['fixed_target']['beta_ind_fe']:+.3f} | "
        f"DE CG={theory['DE_theta05']['fixed_target']['beta_cg']:+.3f}/FE={theory['DE_theta05']['fixed_target']['beta_ind_fe']:+.3f} | "
        f"DE+CD CG={theory['DE_CD_05_085']['fixed_target']['beta_cg']:+.3f}/FE={theory['DE_CD_05_085']['fixed_target']['beta_ind_fe']:+.3f}"
    )
    for model in models:
        t_lvl, temp, _ = MODEL_CFG[model]
        md_items, cgk_items = build_track2_requests(t_lvl, temp, pi_d, s_d, q_times)
        client = CachedGeminiClient(model=model, cache_name=_cache_name_for_model(model, t_lvl))
        hit_md = sum(1 for r, _ in md_items if client._make_key(r) in client._cache)
        hit_cgk = sum(1 for r, _ in cgk_items if client._make_key(r) in client._cache)
        new_tot = (len(md_items) - hit_md) + (len(cgk_items) - hit_cgk)
        est = new_tot * (0.0040 if "deepseek" in model else 0.0155)
        print(
            f"  [{model:16s}] MD: {hit_md}/{len(md_items)} cached ({len(md_items)-hit_md} new) | "
            f"CGK: {hit_cgk}/{len(cgk_items)} cached ({len(cgk_items)-hit_cgk} new) | "
            f"TOTAL NEW = {new_tot} | est_50pct=${est:.2f} | "
            f"sys_md={len(md_items[0][0].system_prompt)}ch, up_md={len(md_items[0][0].user_prompt)}ch"
        )


def _execute_model_track2(
    model: str,
    pi_d: np.ndarray,
    s_d: np.ndarray,
    q_times: np.ndarray,
    workers: int = 60,
    chunk_size: int = 170,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    t_lvl, temp, use_batch = MODEL_CFG[model]
    safe_m = model.replace("/", "_")
    md_items, cgk_items = build_track2_requests(t_lvl, temp, pi_d, s_d, q_times)
    combined = list(md_items) + list(cgk_items)
    reqs = [r for r, _ in combined]
    vals = [v for _, v in combined]

    client = CachedGeminiClient(
        model=model,
        cache_name=_cache_name_for_model(model, t_lvl),
        timeout=300,
        max_retries=3,
    )
    print(
        f"\n================ Track 2 SPP v4.1 ({len(reqs)} calls, chunk={chunk_size}): "
        f"{model} ({t_lvl}, batch={use_batch}) ================",
        flush=True,
    )
    if client.provider == "gemini" and use_batch:
        vals_by_key = {client._make_key(reqs[i]): vals[i] for i in range(len(reqs))}
        recs = client.run_batch_api(
            reqs,
            validator=_validate_track2_generic,
            display_name=f"t2_armB_micro_{safe_m}",
            poll_interval_s=12.0,
            max_wait_s=3600.0,
            chunk_size=chunk_size,
            max_backfill_direct=0,
            validators_by_key=vals_by_key,
        )
    else:
        recs_buf: List[Optional[Dict[str, Any]]] = [None] * len(reqs)
        done = 0

        def _one(i: int) -> Tuple[int, Dict[str, Any]]:
            return i, client.query_one(reqs[i], validator=vals[i])

        with ThreadPoolExecutor(max_workers=min(workers, max(1, len(reqs)))) as pool:
            futs = [pool.submit(_one, i) for i in range(len(reqs))]
            for fut in as_completed(futs):
                i, rec = fut.result()
                recs_buf[i] = rec
                done += 1
                if done % 32 == 0 or done == len(reqs):
                    ok_c = sum(1 for x in recs_buf if x and x.get("ok"))
                    print(
                        f"  [t2_{safe_m}] {done}/{len(reqs)} done | ok={ok_c}, hits={client.stats['cache_hits']}, "
                        f"calls={client.stats['api_calls']}, th_tok={client.stats['thoughts_tokens']}, "
                        f"cost=${client.stats['est_cost_usd']:.4f} ({time.perf_counter()-t0:.1f}s)",
                        flush=True,
                    )
        recs = [x for x in recs_buf if x is not None]

    md_ok = sum(1 for r in recs[: len(md_items)] if r.get("ok"))
    cgk_ok = sum(1 for r in recs[len(md_items) :] if r.get("ok"))
    entry = {
        "model": model,
        "thinking_level": t_lvl,
        "md_ok": f"{md_ok}/{len(md_items)}",
        "cgk_ok": f"{cgk_ok}/{len(cgk_items)}",
        "api_stats": dict(client.stats),
        "elapsed_seconds": round(time.perf_counter() - t0, 1),
    }
    print(
        f"[{model}] TRACK 2 DONE in {entry['elapsed_seconds']}s | "
        f"MD={entry['md_ok']} CGK={entry['cgk_ok']} | cost=${float(client.stats.get('est_cost_usd', 0.0)):.4f}",
        flush=True,
    )
    return entry


def run_api(models: Sequence[str], workers: int = 60, chunk_size: int = 170) -> None:
    _, _, pi_d, s_d, q_times, _ = simulate_model_d_panel()
    log_path = OUT_DIR / "track2_v41_micro_run_log.json"
    base_meta = {
        "experiment": "Track 2 SPP v4.1 Version B — Model D (32Q x 8f = 256) + CGK RCT (72)",
        "menu_cost_usd": FORMAL_MENU_COST_USD,
        "demand_table_tiers": 9,
        "include_current_status_line": True,
    }
    with ThreadPoolExecutor(max_workers=len(models)) as mpool:
        futs = {
            mpool.submit(_execute_model_track2, m, pi_d, s_d, q_times, workers, chunk_size): m
            for m in models
        }
        for fut in as_completed(futs):
            entry = fut.result()
            if log_path.exists():
                run_log = json.loads(log_path.read_text(encoding="utf-8"))
            else:
                run_log = {"meta": dict(base_meta, timestamp=time.strftime("%Y-%m-%d %H:%M:%S")), "models": {}}
            run_log.setdefault("meta", {}).update(base_meta)
            run_log["meta"]["last_updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
            run_log.setdefault("models", {})[entry["model"]] = entry
            log_path.write_text(json.dumps(run_log, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved Track 2 run log -> {log_path}", flush=True)


def _load_dedup_cache(path: pathlib.Path) -> Dict[Tuple[str, int], Dict[str, Any]]:
    dedup: Dict[Tuple[str, int], Dict[str, Any]] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("ok") and r.get("parsed"):
            dedup[(str(r["task_id"]), int(r.get("rep_idx", 0)))] = r
    return dedup


def _extract_model_arrays(
    dedup: Dict[Tuple[str, int], Dict[str, Any]],
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    f12_mat = np.full((N_QUARTERS, N_FIRMS), np.nan, dtype=np.float64)
    fm4_mat = np.full((N_QUARTERS, N_FIRMS), np.nan, dtype=np.float64)
    md_recs: List[Dict[str, Any]] = []
    md_adjs: List[int] = []
    md_uncs: List[float] = []
    for iq in range(N_QUARTERS):
        for fi in range(N_FIRMS):
            rec = dedup.get((f"T2_MD_q{iq:02d}_f{fi}", 0))
            if rec:
                md_recs.append(rec)
                p = rec["parsed"]
                f12_mat[iq, fi] = float(p["expected_inflation_12m_pct"])
                fm4_mat[iq, fi] = float(p["expected_inflation_m4_to_m15_pct"])
                md_adjs.append(int(p["adjust_price"]))
                md_uncs.append(_bins_stats(p["inflation_probs_7bins"])[1])

    cgk_recs: List[Dict[str, Any]] = []
    cgk_rows: List[Dict[str, Any]] = []
    for pname, _ in CGK_PRIOR_PROFILES:
        ctrl_vals = []
        for rep in range(2):
            rec = dedup.get((f"T2_CGK_{pname}_ctrl", rep))
            if rec:
                cgk_recs.append(rec)
                ctrl_vals.append(float(rec["parsed"]["expected_inflation_12m_pct"]))
        p_f12 = float(np.mean(ctrl_vals)) if ctrl_vals else float("nan")
        row: Dict[str, Any] = {"profile": pname, "prior_f12": round(p_f12, 3), "n_ctrl": len(ctrl_vals)}
        for arm in ("T_cb_target", "T_recent_cpi"):
            t_vals = []
            for rep in range(2):
                rec = dedup.get((f"T2_CGK_{pname}_{arm}", rep))
                if rec:
                    cgk_recs.append(rec)
                    t_vals.append(float(rec["parsed"]["expected_inflation_12m_pct"]))
            row[arm] = round(float(np.mean(t_vals)), 3) if t_vals else p_f12
            row[f"n_{arm}"] = len(t_vals)
        cgk_rows.append(row)

    cgk_weights: Dict[str, Any] = {}
    ctrl_rep_vars: List[float] = []
    hist_ann_gaps = np.array(
        [3.4 - 12.0 * float(np.mean(hist)) for _, hist in CGK_PRIOR_PROFILES],
        dtype=np.float64,
    )
    for pname, _ in CGK_PRIOR_PROFILES:
        cv = [
            float(dedup[(f"T2_CGK_{pname}_ctrl", rep)]["parsed"]["expected_inflation_12m_pct"])
            for rep in range(2)
            if (f"T2_CGK_{pname}_ctrl", rep) in dedup
        ]
        if len(cv) == 2:
            ctrl_rep_vars.append(0.25 * ((cv[0] - cv[1]) ** 2))
    var_me = float(np.mean(ctrl_rep_vars)) if ctrl_rep_vars else 0.0

    for arm in ("T_cb_target", "T_recent_cpi"):
        gaps = np.array([3.4 - r["prior_f12"] for r in cgk_rows], dtype=np.float64)
        revs = np.array([r[arm] - r["prior_f12"] for r in cgk_rows], dtype=np.float64)
        w_ols, w_se = _ols_slope_se(gaps, revs)
        # Shared-control measurement-error (EIV) correction + exogenous 6m-history IV check
        var_g = float(np.var(gaps, ddof=1))
        rel = max(0.05, 1.0 - var_me / max(var_g, 1e-12))
        w_eiv = (w_ols - (1.0 - rel)) / rel
        z_m = hist_ann_gaps - float(np.mean(hist_ann_gaps))
        g_m = gaps - float(np.mean(gaps))
        r_m = revs - float(np.mean(revs))
        w_iv = float(np.dot(z_m, r_m) / max(float(np.dot(z_m, g_m)), 1e-12))
        cgk_weights[arm] = {
            "update_weight_w": round(w_ols, 4),
            "se_ols": round(w_se, 4),
            "eiv_corrected_w": round(w_eiv, 4),
            "exog_history_iv_w": round(w_iv, 4),
            "ctrl_reliability_ratio": round(rel, 4),
            "mean_abs_gap_pp": round(float(np.mean(np.abs(gaps))), 3),
            "mean_abs_rev_pp": round(float(np.mean(np.abs(revs))), 3),
        }

    all_recs = md_recs + cgk_recs
    ths = [int(r.get("thoughts_tokens", 0)) for r in all_recs]
    bell = sum(int(audit_cot_mode(r.get("reasoning_text") or "")["mentions_bellman"]) for r in all_recs)
    e43 = sum(int(audit_cot_mode(r.get("reasoning_text") or "")["derives_4_3_or_elasticity"]) for r in all_recs)
    audit = {
        "md_ok": len(md_recs),
        "md_expected": N_QUARTERS * N_FIRMS,
        "cgk_ok": len(cgk_recs),
        "cgk_expected": len(CGK_PRIOR_PROFILES) * len(CGK_ARMS) * 2,
        "md_adj_rate_pct": round(100.0 * float(np.mean(md_adjs)), 2) if md_adjs else 0.0,
        "md_mean_subj_unc_sd_pp": round(float(np.mean(md_uncs)), 3) if md_uncs else 0.0,
        "median_thoughts": round(float(np.median(ths)), 1) if ths else 0.0,
        "mean_thoughts": round(float(np.mean(ths)), 1) if ths else 0.0,
        "bellman_mentions": bell,
        "e43_mentions": e43,
    }
    cgk_out = {
        "empirical_cgk_range": "0.35-0.55",
        "weights": cgk_weights,
        "rows": cgk_rows,
    }
    return f12_mat, fm4_mat, cgk_out, audit, {"md_recs": len(md_recs), "cgk_recs": len(cgk_recs)}


def run_eval(models: Sequence[str], out_name: str = "track2_v41_micro_comparison.json") -> None:
    p_d, kal_d, pi_d, s_d, q_times, realized_q = simulate_model_d_panel()
    paired_theory = compute_paired_theory_benchmarks(p_d, kal_d, pi_d, s_d, q_times, realized_q)

    llm_out: Dict[str, Any] = {}
    mats: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    cgk_rows_by_model: Dict[str, List[Dict[str, Any]]] = {}

    for m in models:
        t_lvl = MODEL_CFG[m][0]
        cpath = CACHE_DIR / f"{_cache_name_for_model(m, t_lvl)}.jsonl"
        if not cpath.exists():
            raise FileNotFoundError(f"Missing Track 2 cache: {cpath}")
        dedup = _load_dedup_cache(cpath)
        f12_m, fm4_m, cgk_m, aud_m, _ = _extract_model_arrays(dedup)
        assert not np.isnan(f12_m).any(), f"{m} has missing Model D cells ({int(np.isnan(f12_m).sum())} NaN)"
        assert not np.isnan(fm4_m).any(), f"{m} has missing Model D m4_to_m15 cells"
        md_res = _eval_model_d_panel_robust(f12_m, fm4_m, realized_q)
        llm_out[m] = {
            "model": m,
            "thinking_level": t_lvl,
            "audit": aud_m,
            "model_d": md_res,
            "cgk_2018": cgk_m,
        }
        mats[m] = (f12_m, fm4_m)
        cgk_rows_by_model[m] = cgk_m["rows"]

    cross_family: Dict[str, Any] = {}
    if "deepseek-v4-pro" in mats and "gemini-4-carbon" in mats:
        f12_ds, fm4_ds = mats["deepseek-v4-pro"]
        f12_gm, fm4_gm = mats["gemini-4-carbon"]

        # 1. Full 16-firm 50/50 Cross-Family Panel (8 DS + 8 GM = 512 firm-quarter obs)
        f12_16 = np.concatenate([f12_ds, f12_gm], axis=1)
        fm4_16 = np.concatenate([fm4_ds, fm4_gm], axis=1)
        eval_16 = _eval_model_d_panel_robust(f12_16, fm4_16, realized_q)

        # Variance decomposition of cross-firm forecast dispersion (within-family vs between-family)
        var_tot = float(np.mean(np.var(f12_16, axis=1, ddof=0)))
        var_w_ds = float(np.mean(np.var(f12_ds, axis=1, ddof=0)))
        var_w_gm = float(np.mean(np.var(f12_gm, axis=1, ddof=0)))
        var_within = 0.5 * (var_w_ds + var_w_gm)
        mean_ds = np.mean(f12_ds, axis=1)
        mean_gm = np.mean(f12_gm, axis=1)
        var_between = float(np.mean(0.25 * ((mean_ds - mean_gm) ** 2)))
        eval_16["dispersion_variance_decomp"] = {
            "total_var_pp2": round(var_tot, 4),
            "within_family_var_pp2": round(var_within, 4),
            "between_family_var_pp2": round(var_between, 4),
            "between_family_share_pct": round(100.0 * var_between / max(var_tot, 1e-12), 2),
            "mean_abs_family_gap_pp": round(float(np.mean(np.abs(mean_ds - mean_gm))), 4),
            "family_consensus_corr": round(float(np.corrcoef(mean_ds, mean_gm)[0, 1]), 4),
        }

        # 2. Strictly disjoint private-signal-path 8-firm 50/50 Cross-Family splits (zero duplicate signals!)
        f12_spA = np.concatenate([f12_ds[:, :4], f12_gm[:, 4:]], axis=1)
        fm4_spA = np.concatenate([fm4_ds[:, :4], fm4_gm[:, 4:]], axis=1)
        f12_spB = np.concatenate([f12_ds[:, 4:], f12_gm[:, :4]], axis=1)
        fm4_spB = np.concatenate([fm4_ds[:, 4:], fm4_gm[:, :4]], axis=1)
        ev_spA = _eval_model_d_panel_robust(f12_spA, fm4_spA, realized_q)
        ev_spB = _eval_model_d_panel_robust(f12_spB, fm4_spB, realized_q)

        # 3. 50/50 Cross-Family CGK (2018) pooled RCT weights (24 profile-family obs)
        cgk_pool_weights: Dict[str, Any] = {}
        cgk_avg_weights: Dict[str, Any] = {}
        r_ds = cgk_rows_by_model["deepseek-v4-pro"]
        r_gm = cgk_rows_by_model["gemini-4-carbon"]
        for arm in ("T_cb_target", "T_recent_cpi"):
            gaps_p = np.array([3.4 - r["prior_f12"] for r in (r_ds + r_gm)], dtype=np.float64)
            revs_p = np.array([r[arm] - r["prior_f12"] for r in (r_ds + r_gm)], dtype=np.float64)
            wp, sep = _ols_slope_se(gaps_p, revs_p)
            cgk_pool_weights[arm] = {"update_weight_w": round(wp, 4), "se_ols": round(sep, 4)}

            # Equal-weight mean across the two model families per prior profile (12 obs)
            gaps_a = np.array([3.4 - 0.5 * (a["prior_f12"] + b["prior_f12"]) for a, b in zip(r_ds, r_gm)], dtype=np.float64)
            revs_a = np.array([0.5 * ((a[arm] - a["prior_f12"]) + (b[arm] - b["prior_f12"])) for a, b in zip(r_ds, r_gm)], dtype=np.float64)
            wa, sea = _ols_slope_se(gaps_a, revs_a)
            cgk_avg_weights[arm] = {"update_weight_w": round(wa, 4), "se_ols": round(sea, 4)}

        cross_family = {
            "pooled_16f_50_50": eval_16,
            "disjoint_8f_splitA_ds03_gm47": ev_spA,
            "disjoint_8f_splitB_ds47_gm03": ev_spB,
            "disjoint_8f_mean_fixed_target": {
                "beta_cg": round(0.5 * (ev_spA["fixed_target"]["beta_cg"] + ev_spB["fixed_target"]["beta_cg"]), 4),
                "beta_ind_fe": round(0.5 * (ev_spA["fixed_target"]["beta_ind_fe"] + ev_spB["fixed_target"]["beta_ind_fe"]), 4),
                "cross_firm_sd_pp": round(0.5 * (ev_spA["cross_firm_sd_pp"] + ev_spB["cross_firm_sd_pp"]), 4),
                "consensus_rmse_pp": round(0.5 * (ev_spA["consensus_rmse_pp"] + ev_spB["consensus_rmse_pp"]), 4),
            },
            "cgk_2018_pooled_24obs": cgk_pool_weights,
            "cgk_2018_family_avg_12obs": cgk_avg_weights,
        }

    out = {
        "meta": {
            "experiment": "Track 2 Unified Micro Private-Signal Evaluation — Model D (32Q x 8f) + CGK (2018) RCT (SPP v4.1 Version B)",
            "dgp": {
                "seed": DGP_SEED,
                "pi_bar_monthly": p_d.pi_bar,
                "rho_z": p_d.rho_z,
                "sigma_u": p_d.sigma_u,
                "sigma_eta": p_d.sigma_eta,
                "sigma_eps": p_d.sigma_eps,
                "kalman_K_pi": round(float(kal_d.K_pi), 5),
                "kalman_K_s": round(float(kal_d.K_s), 5),
                "n_quarters": N_QUARTERS,
                "n_firms_per_model": N_FIRMS,
                "hist_window_months": HIST_WINDOW,
                "realized_12m_mean_pct": round(float(np.mean(realized_q)), 3),
                "realized_12m_sd_pct": round(float(np.std(realized_q, ddof=1)), 3),
            },
            "menu_cost_usd": FORMAL_MENU_COST_USD,
            "demand_table_tiers": 9,
            "include_current_status_line": True,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "paired_theory_benchmarks": paired_theory,
        "llm_models": llm_out,
        "cross_family_panel": cross_family,
    }
    out_path = OUT_DIR / out_name
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")

    print("\n================ Track 2 Micro Evaluation Summary (Fixed-Target Primary) ================")
    for k, v in paired_theory.items():
        ft = v["fixed_target"]
        print(
            f"  [Theory {k:14s}] beta_CG={ft['beta_cg']:+.3f} (NW4 {ft['beta_cg_se_nw4']:.3f}) | "
            f"beta_ind_FE={ft['beta_ind_fe']:+.3f} (clQ {ft['beta_ind_fe_se_cluster_q']:.3f}, DK4 {ft['beta_ind_fe_se_dk4']:.3f}) | "
            f"SD={v['cross_firm_sd_pp']:.3f} | RMSE={v['consensus_rmse_pp']:.3f}"
        )
    for m, d in llm_out.items():
        ft = d["model_d"]["fixed_target"]
        w_cb = d["cgk_2018"]["weights"]["T_cb_target"]["update_weight_w"]
        w_cpi = d["cgk_2018"]["weights"]["T_recent_cpi"]["update_weight_w"]
        print(
            f"  [LLM {m:17s}] beta_CG={ft['beta_cg']:+.3f} (NW4 {ft['beta_cg_se_nw4']:.3f}) | "
            f"beta_ind_FE={ft['beta_ind_fe']:+.3f} (clQ {ft['beta_ind_fe_se_cluster_q']:.3f}, DK4 {ft['beta_ind_fe_se_dk4']:.3f}) | "
            f"SD={d['model_d']['cross_firm_sd_pp']:.3f} | RMSE={d['model_d']['consensus_rmse_pp']:.3f} | "
            f"CGK w(CB)={w_cb:.3f}, w(CPI)={w_cpi:.3f} | bell={d['audit']['bellman_mentions']} e43={d['audit']['e43_mentions']}"
        )
    if cross_family:
        p16 = cross_family["pooled_16f_50_50"]
        ft16 = p16["fixed_target"]
        d8 = cross_family["disjoint_8f_mean_fixed_target"]
        print(
            f"  [50/50 Cross-Fam 16f  ] beta_CG={ft16['beta_cg']:+.3f} (NW4 {ft16['beta_cg_se_nw4']:.3f}) | "
            f"beta_ind_FE={ft16['beta_ind_fe']:+.3f} (clQ {ft16['beta_ind_fe_se_cluster_q']:.3f}, DK4 {ft16['beta_ind_fe_se_dk4']:.3f}) | "
            f"SD={p16['cross_firm_sd_pp']:.3f} (between={p16['dispersion_variance_decomp']['between_family_share_pct']}%) | "
            f"RMSE={p16['consensus_rmse_pp']:.3f}"
        )
        print(
            f"  [50/50 Disjoint 8f avg] beta_CG={d8['beta_cg']:+.3f} | beta_ind_FE={d8['beta_ind_fe']:+.3f} | "
            f"SD={d8['cross_firm_sd_pp']:.3f} | RMSE={d8['consensus_rmse_pp']:.3f}"
        )
    print(f"Saved Track 2 comparison -> {out_path}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Track 2 SPP v4.1 Cross-Family Micro Private-Signal Runner")
    parser.add_argument("--mode", choices=("dry-run", "run", "eval"), required=True)
    parser.add_argument(
        "--models",
        nargs="+",
        default=["deepseek-v4-pro", "gemini-4-carbon"],
        help="Models to run/eval",
    )
    parser.add_argument("--workers", type=int, default=60)
    parser.add_argument("--chunk-size", type=int, default=170)
    parser.add_argument("--out-name", default="track2_v41_micro_comparison.json")
    args = parser.parse_args()

    if args.mode == "dry-run":
        run_dry_run(args.models)
    elif args.mode == "run":
        run_api(args.models, workers=args.workers, chunk_size=args.chunk_size)
    elif args.mode == "eval":
        run_eval(args.models, out_name=args.out_name)


if __name__ == "__main__":
    main()
