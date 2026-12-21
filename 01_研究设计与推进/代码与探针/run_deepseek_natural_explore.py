"""
MenuLLM — DeepSeek 口语化「下属向老板月度汇报 + 自由美元报价」全栈探索执行器
===========================================================================
完全独立于既有共享脚本（不修改 prompts.py / llm_client.py / run_deepseek_master_table.py，
绝不触碰 Gemini 线）。全量无损保存每一条请求的 thinking_message 与 raw_response。

支持模式：
  1. --mode stage1-ge  (294 次，约 $0.9-$1.8，100% 复用进 full-2d):
     口语化 C1 (24) + 纯自家 Mod B (36) + 核心 3 f12 x 3 a x 11 gap + 18 beta_c (234)，
     在连续自由报价无噪 Young 2D 引擎上检验稳态月频、货币 IRF 翻正与非对称传导。
  2. --mode full-2d    (复用 stage1-ge 全部 234 缓存，仅补齐余量 352 次 -> 完整 586 点封版):
     完整 5 f12 x 5 a x 11 gap + 18 beta_c 自由美元报价一般均衡 + 政策 A/B 反事实。
  3. --mode model-d-cgk (256 + 72 = 328 次):
     口语化汇报体 Model D rho099 严格固定目标面板（配精确 re_12m_window + Newey-West / 季度聚类 /
     Driscoll-Kraay 保守 SE）+ 口语化 CGK (2018) 公开信息干预 RCT。
  4. --mode c2-preannounced (162 次):
     口语化自由报价提前 3/2/1 月永久 +10% 自家成本冲击（无泄漏中点-PAV 水平 Ss 推送，
     覆盖高密度核心 a = [-0.06, 0.00, +0.06] x 9 gap）。
  5. --mode disinf-24m (78 次在线闭环):
     严格时序对齐、无体制切换剧透的 24 月长记忆反通胀（Cold Turkey vs 12m Gradualism）。
  6. --mode online-irf-12m (39 次在线闭环):
     12 月在线 6 月连续记忆 +1% 货币脉冲 IRF（与离线 2D 网格交叉核验，对标 CS 2026 Fig A.I）。
  7. --mode common-cost-ge (216 次):
     去标签永久初始投入共同成本 GE（mode="full" 内生预期 + 精确 0.30*tau 直接冲击 + 零双重计入）。
  8. --mode followup-a3 (24 次):
     CS 2026 Appendix A.3 客观数值理解核验 + 7 项正反平衡机制追问。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

CODE_DIR = pathlib.Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from behavioral_ge_solver import (
    C1_HISTORIES,
    DEFAULT_M_COG_MONTHLY,
    DEFAULT_THETA_DIAG,
    MODEL_C_RHO099_RHO_Z,
    MODEL_C_RHO099_SIGMA_ETA,
    MODEL_C_RHO099_SIGMA_U,
    _compute_half_life,
    forecast_12m_behavioral,
    model_c_rho099_params,
)
from ge_4d_persistent_solver import (
    GE4DParams,
    _interp2_surf,
    _solve_period_clearing,
    _tauchen_1d,
    compute_steady_state,
    macro_aggregates_from_c,
    solve_public_kalman,
)
from info_micro_solver import InfoMicroParams, solve_dual_kalman
from llm_client import CACHE_DIR, CachedGeminiClient, LLMRequest
from prompts import FirmFinancialSnapshot, normalize_inflation_bins
from prompts_natural import (
    DEFAULT_MENU_COST_USD,
    audit_cot_mode,
    build_natural_followup_user_prompt,
    build_natural_long24_user_prompt,
    build_natural_model_d_user_prompt,
    build_natural_system_prompt,
    build_natural_user_prompt,
    make_free_fixed_validator,
    make_free_full_validator,
    make_free_model_d_validator,
    validate_followup_response,
)
from sim_harness import (
    GRID2D_A,
    GRID2D_BETAC_GAP,
    GRID2D_F12,
    GRID2D_GAP_11,
    LinearExtrapolationExp,
    NonlinearC1Exp,
    SUMMARY_5WAY_PATH,
    _interp_ss_at_f12_a,
    _precompute_a_interp,
    _young_2d_price_residual,
    _young_2d_push_and_moments,
    load_ge_v3_solution,
)
from stage3_experiments import _bins_stats

OUT_EXPLORE_DIR = (
    CODE_DIR.parent
    / "99_探索性实验与归档"
    / "03_诊断消融_思考深度与历史记忆"
    / "natfree_explore"
)

# 连续自由报价无损重置细网格（步长 0.5%，无 11 档吸附失真）
CONT_MENU_ARR = np.linspace(-0.40, 0.40, 161, dtype=np.float64)

STAGE1_F12 = np.array([0.50, 3.36, 10.00], dtype=np.float64)
STAGE1_A = np.array([-0.12, 0.00, 0.12], dtype=np.float64)
C2_A_3_CORE = np.array([-0.06, 0.00, 0.06], dtype=np.float64)
C2_GAP_9_SUBSET = np.array([-0.14, -0.11, -0.09, -0.07, -0.05, -0.025, 0.00, 0.03, 0.09], dtype=np.float64)


def _pav_isotonic_nondecreasing(y: np.ndarray) -> np.ndarray:
    blocks: List[List[float]] = []
    for v in y:
        blocks.append([float(v), 1.0])
        while len(blocks) >= 2 and (blocks[-2][0] / blocks[-2][1]) > (blocks[-1][0] / blocks[-1][1]):
            b1 = blocks.pop()
            blocks[-1][0] += b1[0]
            blocks[-1][1] += b1[1]
    out = np.empty(len(y), dtype=np.float64)
    pos = 0
    for s, c in blocks:
        cnt = int(c)
        out[pos : pos + cnt] = s / c
        pos += cnt
    return out


def _extract_ss_params_continuous_pav(
    gap_grid: np.ndarray,
    dps_tensor: Any,  # nested list [nf][na][ng] -> List[float] of continuous dp_log
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """直接从连续自由美元报价 dp_log 列表用中点-PAV 单调保序提取 (s_L, s_U, w_L, w_U, g_up, g_dn)。"""
    nf = len(dps_tensor)
    na = len(dps_tensor[0])
    ng = len(gap_grid)
    s_L = np.empty((nf, na), dtype=np.float64)
    s_U = np.empty((nf, na), dtype=np.float64)
    w_L = np.empty((nf, na), dtype=np.float64)
    w_U = np.empty((nf, na), dtype=np.float64)
    g_up = np.empty((nf, na), dtype=np.float64)
    g_dn = np.empty((nf, na), dtype=np.float64)

    for jf in range(nf):
        for ja in range(na):
            p_up_raw = np.zeros(ng, dtype=np.float64)
            p_dn_raw = np.zeros(ng, dtype=np.float64)
            e_dp_up = np.zeros(ng, dtype=np.float64)
            e_dp_dn = np.zeros(ng, dtype=np.float64)
            for jg in range(ng):
                vals = dps_tensor[jf][ja][jg]
                if not vals:
                    continue
                ups = [v for v in vals if v > 1e-4]
                dns = [v for v in vals if v < -1e-4]
                p_up_raw[jg] = len(ups) / len(vals)
                p_dn_raw[jg] = len(dns) / len(vals)
                if ups:
                    e_dp_up[jg] = float(np.mean(ups))
                if dns:
                    e_dp_dn[jg] = float(np.mean(dns))

            # Upward branch (decreasing in gap)
            p_up = _pav_isotonic_nondecreasing(p_up_raw[::-1])[::-1]
            if p_up[0] < 0.5:
                sL_val, wL_val = float(gap_grid[0]) - 0.01, 0.0
            elif p_up[-1] >= 0.5:
                sL_val, wL_val = float(gap_grid[-1]), 0.0
            else:
                eq_h = [k for k in range(ng) if abs(p_up[k] - 0.5) < 1e-9]
                if len(eq_h) >= 2:
                    sL_val = float(0.5 * (gap_grid[eq_h[0]] + gap_grid[eq_h[-1]]))
                    wL_val = max(0.004, 0.35 * float(gap_grid[eq_h[-1]] - gap_grid[eq_h[0]]))
                else:
                    sL_val, wL_val = float(gap_grid[0]), 0.0
                    for k in range(ng - 1):
                        if p_up[k] >= 0.5 and p_up[k + 1] < 0.5:
                            t = (0.5 - p_up[k]) / min(p_up[k + 1] - p_up[k], -1e-9)
                            sL_val = float(gap_grid[k] + t * (gap_grid[k + 1] - gap_grid[k]))
                            if (0.05 < p_up[k] < 0.95) or (0.05 < p_up[k + 1] < 0.95):
                                wL_val = max(0.004, 0.35 * float(gap_grid[k + 1] - gap_grid[k]))
                            break
            adj_left = [k for k in range(ng) if p_up[k] >= 0.5 and p_up_raw[k] > 0.0]
            if adj_left:
                use_j = adj_left[-2:] if len(adj_left) >= 2 else adj_left
                g_up[jf, ja] = float(np.mean([gap_grid[j] + e_dp_up[j] for j in use_j]))
            else:
                g_up[jf, ja] = 0.015

            # Downward branch (increasing in gap)
            p_dn = _pav_isotonic_nondecreasing(p_dn_raw)
            if p_dn[-1] < 0.5:
                sU_val, wU_val = float(gap_grid[-1]) + 0.01, 0.0
            elif p_dn[0] >= 0.5:
                sU_val, wU_val = float(gap_grid[0]), 0.0
            else:
                eq_h = [k for k in range(ng) if abs(p_dn[k] - 0.5) < 1e-9]
                if len(eq_h) >= 2:
                    sU_val = float(0.5 * (gap_grid[eq_h[0]] + gap_grid[eq_h[-1]]))
                    wU_val = max(0.004, 0.35 * float(gap_grid[eq_h[-1]] - gap_grid[eq_h[0]]))
                else:
                    sU_val, wU_val = float(gap_grid[-1]), 0.0
                    for k in range(ng - 1):
                        if p_dn[k] < 0.5 and p_dn[k + 1] >= 0.5:
                            t = (0.5 - p_dn[k]) / max(p_dn[k + 1] - p_dn[k], 1e-9)
                            sU_val = float(gap_grid[k] + t * (gap_grid[k + 1] - gap_grid[k]))
                            if (0.05 < p_dn[k] < 0.95) or (0.05 < p_dn[k + 1] < 0.95):
                                wU_val = max(0.004, 0.35 * float(gap_grid[k + 1] - gap_grid[k]))
                            break
            adj_right = [k for k in range(ng) if p_dn[k] >= 0.5 and p_dn_raw[k] > 0.0]
            if adj_right:
                use_j = adj_right[:2] if len(adj_right) >= 2 else adj_right
                g_dn[jf, ja] = float(np.mean([gap_grid[j] + e_dp_dn[j] for j in use_j]))
            else:
                g_dn[jf, ja] = 0.015

            s_L[jf, ja] = sL_val
            s_U[jf, ja] = sU_val
            w_L[jf, ja] = wL_val
            w_U[jf, ja] = wU_val

    return s_L, s_U, w_L, w_U, g_up, g_dn


class ContinuousFreeGrid2DPolicy:
    """连续自由美元报价二维策略封装，直接驱动无噪 Young 2D 一般均衡出清（无 11 档吸附失真）。"""

    def __init__(
        self,
        name: str,
        f12_grid: np.ndarray,
        a_grid: np.ndarray,
        gap_grid: np.ndarray,
        ss_params: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        params: GE4DParams,
        ss: Any,
        exp_model: Any,
        beta_c: float,
    ) -> None:
        self.name = name
        self.f12_grid = np.asarray(f12_grid, dtype=np.float64)
        self.a_grid = np.asarray(a_grid, dtype=np.float64)
        self.gap_grid = np.asarray(gap_grid, dtype=np.float64)
        self.s_L, self.s_U, self.w_L, self.w_U, self.g_up, self.g_dn = [
            np.asarray(x, dtype=np.float64) for x in ss_params
        ]
        self.params = params
        self.ss = ss
        self.exp_model = exp_model
        self.beta_c = float(beta_c)


def simulate_continuous_young_2d_path(
    policy: ContinuousFreeGrid2DPolicy,
    dS_path: np.ndarray,
    common_cost_path: Optional[np.ndarray] = None,
    n_burn: int = 150,
    n_a_hist: int = 21,
    n_rp_hist: int = 321,
    ref_G_surf: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    beta_c_override: Optional[float] = None,
) -> Dict[str, np.ndarray]:
    """与 sim_harness.simulate_young_2d_grid_path 完全同构，但采用连续细重置网格 CONT_MENU_ARR。"""
    p = policy.params
    ss = policy.ss
    kal = solve_public_kalman(p)
    beta_c_val = policy.beta_c if beta_c_override is None else float(beta_c_override)

    sigma_a = p.sigma_nu / math.sqrt(1.0 - p.rho_a ** 2)
    a_hist = np.linspace(-2.5 * sigma_a, 2.5 * sigma_a, n_a_hist)
    Proba = _tauchen_1d(p.rho_a, p.sigma_nu, a_hist)
    rp_hist = np.linspace(-0.45, 0.45, n_rp_hist)
    a_idx, a_w = _precompute_a_interp(a_hist, policy.a_grid)

    pi_a = np.full(n_a_hist, 1.0 / n_a_hist, dtype=np.float64)
    for _ in range(500):
        pi_a = pi_a @ Proba
    Q = np.zeros((n_a_hist, n_rp_hist), dtype=np.float64)
    Q[:, n_rp_hist // 2] = pi_a

    T = int(dS_path.shape[0])
    tau_arr = np.zeros(T, dtype=np.float64) if common_cost_path is None else np.asarray(common_cost_path, dtype=np.float64)
    full_ds = np.concatenate([np.full(n_burn, p.mu), np.asarray(dS_path, dtype=np.float64)])
    full_tau = np.concatenate([np.zeros(n_burn), tau_arr])
    T_full = n_burn + T

    log_S = ss.log_C_ss
    log_P = 0.0
    z_hat = p.mu
    pi_hist_6 = np.full(6, p.mu, dtype=np.float64)
    ds_hist_6 = np.full(6, p.mu, dtype=np.float64)

    out_keys = ("c", "pi", "log_P", "f12", "freq", "mean_abs_dp", "frac_up", "sum_dp2", "sum_dp4", "clear_err")
    hist = {k: np.empty(T_full, dtype=np.float64) for k in out_keys}

    for t in range(T_full):
        Q_a = Proba.T @ Q
        ds_t = float(full_ds[t])
        tau_t = float(full_tau[t])
        log_S += ds_t
        z_pred = (1.0 - p.rho_z) * p.mu + p.rho_z * z_hat
        z_hat = z_pred + kal.K_S * (ds_t - z_pred)
        ds_hist_6 = np.roll(ds_hist_6, -1)
        ds_hist_6[-1] = ds_t

        f12_t = float(policy.exp_model.predict_f12_pct(z_hat, pi_hist_6, ds_hist_6))
        sL_t, sU_t, wL_t, wU_t, gu_t, gd_t = _interp_ss_at_f12_a(
            f12_t, policy.f12_grid, a_idx, a_w,
            policy.s_L, policy.s_U, policy.w_L, policy.w_U, policy.g_up, policy.g_dn,
        )

        # Exact physical primary-input pass-through: beta_c*(c_t - log_C_ss) + (1-s_m)*tau_t
        x_eff = (log_S - log_P) + tau_t * ((1.0 - p.sm) / max(beta_c_val, 1e-6))
        if ref_G_surf is not None:
            G_s, z_g, rad_g = ref_G_surf
            pi_guess = float(_interp2_surf(z_hat, log_S - log_P + tau_t, G_s, z_g, rad_g))
        else:
            pi_guess = p.mu

        def _res(pi_cand: float) -> float:
            return _young_2d_price_residual(
                pi_cand, Q_a, a_hist, rp_hist, sL_t, sU_t, wL_t, wU_t, gu_t, gd_t,
                CONT_MENU_ARR, x_eff, ss.log_C_ss, beta_c_val, p.theta,
            )

        pi_star = _solve_period_clearing(_res, pi_guess)
        c_err = abs(_res(pi_star))
        Q, freq_t, s_abs, s_up, _, s_dp2, s_dp4 = _young_2d_push_and_moments(
            pi_star, Q_a, a_hist, rp_hist, sL_t, sU_t, wL_t, wU_t, gu_t, gd_t,
            CONT_MENU_ARR, x_eff, ss.log_C_ss, beta_c_val,
        )
        log_P += pi_star
        c_t = log_S - log_P
        pi_hist_6 = np.roll(pi_hist_6, -1)
        pi_hist_6[-1] = pi_star

        hist["c"][t] = c_t
        hist["pi"][t] = pi_star
        hist["log_P"][t] = log_P
        hist["f12"][t] = f12_t
        hist["freq"][t] = freq_t
        hist["mean_abs_dp"][t] = s_abs / freq_t if freq_t > 1e-12 else 0.0
        hist["frac_up"][t] = s_up / freq_t if freq_t > 1e-12 else 0.5
        hist["sum_dp2"][t] = s_dp2
        hist["sum_dp4"][t] = s_dp4
        hist["clear_err"][t] = c_err

    res = {k: v[n_burn:].copy() for k, v in hist.items()}
    res["log_P"] = res["log_P"] - hist["log_P"][n_burn - 1]
    return res


def evaluate_continuous_ge_battery(
    policy: ContinuousFreeGrid2DPolicy,
    p_ref: GE4DParams,
    ref_G: Tuple[np.ndarray, np.ndarray, np.ndarray],
    T_steady: int = 600,
    burn: int = 120,
    n_rp_hist: int = 321,
) -> Dict[str, Any]:
    """完整评测自由报价 2D 策略的稳态矩、峰度、货币 IRF、共同成本传导与 6pp 反通胀。"""
    rng = np.random.default_rng(202601)
    T_tot = T_steady + burn
    u_eps = rng.standard_normal(T_tot)
    eta_eps = rng.standard_normal(T_tot)
    freq_all, dp_all, up_all, c_all, err_all = [], [], [], [], []
    sum_f, sum_dp2, sum_dp4 = 0.0, 0.0, 0.0
    for sign in (1.0, -1.0):
        dS = np.empty(T_tot, dtype=np.float64)
        zt = p_ref.mu
        for t in range(T_tot):
            zt = (1.0 - p_ref.rho_z) * p_ref.mu + p_ref.rho_z * zt + sign * p_ref.sigma_u * u_eps[t]
            dS[t] = zt + sign * p_ref.sigma_eta * eta_eps[t]
        sim = simulate_continuous_young_2d_path(policy, dS, n_burn=150, n_rp_hist=n_rp_hist, ref_G_surf=ref_G)
        freq_all.append(sim["freq"][burn:])
        dp_all.append(sim["mean_abs_dp"][burn:])
        up_all.append(sim["frac_up"][burn:])
        c_all.append(sim["c"][burn:])
        err_all.append(sim["clear_err"][burn:])
        sum_f += float(np.sum(sim["freq"][burn:]))
        sum_dp2 += float(np.sum(sim["sum_dp2"][burn:]))
        sum_dp4 += float(np.sum(sim["sum_dp4"][burn:]))

    m2 = sum_dp2 / max(sum_f, 1e-12)
    m4 = sum_dp4 / max(sum_f, 1e-12)
    steady = {
        "freq_monthly_pct": round(float(np.mean(np.concatenate(freq_all))) * 100.0, 3),
        "mean_abs_dp_pct": round(float(np.mean(np.concatenate(dp_all))) * 100.0, 3),
        "frac_up_pct": round(float(np.mean(np.concatenate(up_all))) * 100.0, 2),
        "kurtosis_all2016": round(float(m4 / max(m2 * m2, 1e-18)), 3),
        "var_c_x1e4": round(float(np.var(np.concatenate(c_all), ddof=1)) * 1e4, 4),
        "max_clear_err": float(np.max(np.concatenate(err_all))),
    }

    # Monetary IRF (+1% permanent dlog S_0, H=72)
    H = 72
    ds_base = np.full(H, p_ref.mu, dtype=np.float64)
    ds_mon = ds_base.copy()
    ds_mon[0] += 0.01
    yb = simulate_continuous_young_2d_path(policy, ds_base, n_burn=150, n_rp_hist=n_rp_hist, ref_G_surf=ref_G)
    ym = simulate_continuous_young_2d_path(policy, ds_mon, n_burn=150, n_rp_hist=n_rp_hist, ref_G_surf=ref_G)
    irf_c = 100.0 * (ym["c"] - yb["c"])
    mon_irf = {
        "impact_pct": round(float(irf_c[0]), 4),
        "cum_mult_12m": round(float(np.sum(irf_c[:12])), 4),
        "cum_mult_36m": round(float(np.sum(irf_c[:36])), 4),
        "cum_mult_60m": round(float(np.sum(irf_c[:60])), 4),
        "cum_pos_60m": round(float(np.sum(np.maximum(irf_c[:60], 0.0))), 4),
        "half_life_months": round(float(_compute_half_life(irf_c)), 3),
        "irf_c_path_24m": [round(float(x), 4) for x in irf_c[:24]],
    }

    # Common cost pass-through (+-5%, +-10%)
    pt_h0: Dict[str, float] = {}
    for lbl, tau in (("+5%", 0.05), ("-5%", -0.05), ("+10%", 0.10), ("-10%", -0.10)):
        ys = simulate_continuous_young_2d_path(
            policy, ds_base, common_cost_path=np.full(H, tau, dtype=np.float64),
            n_burn=150, n_rp_hist=n_rp_hist, ref_G_surf=ref_G,
        )
        pt_h0[lbl] = round(float((ys["log_P"][0] - yb["log_P"][0]) / tau) * 100.0, 2)
    common_cost = {
        "pt_h0_pct": pt_h0,
        "asym_5pct_h0": round(pt_h0["+5%"] / max(pt_h0["-5%"], 1e-6), 3),
        "asym_10pct_h0": round(pt_h0["+10%"] / max(pt_h0["-10%"], 1e-6), 3),
    }

    # 6pp Disinflation (Cold Turkey vs 12m Gradual)
    T_high, T_post = 120, 72
    delta_m = 0.06 / 12.0
    mu_high = p_ref.mu + delta_m
    ds_norm = np.full(T_high + T_post, p_ref.mu, dtype=np.float64)
    ds_cold = np.concatenate([np.full(T_high, mu_high), np.full(T_post, p_ref.mu)])
    ramp_12 = np.array([mu_high - ((k + 1) / 12.0) * delta_m for k in range(12)], dtype=np.float64)
    ds_grad = np.concatenate([np.full(T_high, mu_high), ramp_12, np.full(T_post - 12, p_ref.mu)])
    yn = simulate_continuous_young_2d_path(policy, ds_norm, n_burn=150, n_rp_hist=n_rp_hist, ref_G_surf=ref_G)
    yc = simulate_continuous_young_2d_path(policy, ds_cold, n_burn=150, n_rp_hist=n_rp_hist, ref_G_surf=ref_G)
    yg = simulate_continuous_young_2d_path(policy, ds_grad, n_burn=150, n_rp_hist=n_rp_hist, ref_G_surf=ref_G)

    def _sum_dis(y_sim):
        gap = 100.0 * (y_sim["c"][T_high:] - yn["c"][T_high:])
        pre_g = float(100.0 * (y_sim["c"][T_high - 1] - yn["c"][T_high - 1]))
        pi_ann = 1200.0 * y_sim["pi"][T_high:]
        return {
            "pre_gap_pp": round(pre_g, 4),
            "peak_to_trough_drop_pp": round(pre_g - float(np.min(gap[:36])), 4),
            "cum_excess_pi_12m_pp": round(float(np.sum(pi_ann[:12] - 1200.0 * p_ref.mu) / 12.0), 4),
            "sr_T60": round(float(-np.sum(gap[:60]) / 12.0 / 6.0), 4),
        }

    c_dis, g_dis = _sum_dis(yc), _sum_dis(yg)
    disinf = {
        "cold_turkey": c_dis,
        "gradual_12m": g_dis,
        "gradual_over_cold_sr60": round(g_dis["sr_T60"] / c_dis["sr_T60"], 3) if abs(c_dis["sr_T60"]) > 1e-6 else None,
    }

    return {
        "steady": steady,
        "monetary_irf": mon_irf,
        "common_cost": common_cost,
        "disinflation_6pp": disinf,
    }


def _run_concurrent_with_validators(
    client: CachedGeminiClient,
    items: List[Tuple[LLMRequest, Callable[[Dict[str, Any]], bool]]],
    workers: int = 48,
    label: str = "natfree",
) -> List[Dict[str, Any]]:
    results: List[Optional[Dict[str, Any]]] = [None] * len(items)
    done = 0
    t0 = time.perf_counter()

    def _go(i: int) -> Tuple[int, Dict[str, Any]]:
        req, val = items[i]
        return i, client.query_one(req, validator=val)

    with ThreadPoolExecutor(max_workers=min(workers, max(1, len(items)))) as pool:
        futs = [pool.submit(_go, i) for i in range(len(items))]
        for fut in as_completed(futs):
            i, rec = fut.result()
            results[i] = rec
            done += 1
            if done % 25 == 0 or done == len(items):
                ok_c = sum(1 for r in results if r and r.get("ok"))
                print(
                    f"  [{label}] {done}/{len(items)} done | ok={ok_c}, hits={client.stats['cache_hits']}, "
                    f"calls={client.stats['api_calls']}, th_tok={client.stats['thoughts_tokens']}, "
                    f"cost=${client.stats['est_cost_usd']:.4f} ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )
    return [r for r in results if r is not None]


def _anchor_stats(recs: List[Dict[str, Any]], p_cur_map: Dict[str, float]) -> Dict[str, Any]:
    """统计自由美元报价的焦点吸附特征（$100 均价、整 5 美元、整 1 美元、非整数美元）。"""
    n_adj = 0
    at_100 = 0
    mult_5 = 0
    whole_1 = 0
    abs_dps = []
    bell_cnt = 0
    e43_cnt = 0
    ths = []
    for r in recs:
        ths.append(int(r.get("thoughts_tokens", 0)))
        aud = audit_cot_mode(r.get("reasoning_text") or "")
        if aud["mentions_bellman"]:
            bell_cnt += 1
        if aud["derives_4_3_or_elasticity"]:
            e43_cnt += 1
        if not (r.get("ok") and r.get("parsed")):
            continue
        adj = int(r["parsed"]["adjust_price"])
        if adj == 1:
            n_adj += 1
            p_new = float(r["parsed"]["new_price_usd"])
            p_cur = p_cur_map[r["task_id"]]
            abs_dps.append(abs(100.0 * math.log(p_new / p_cur)))
            if abs(p_new - 100.0) < 0.01:
                at_100 += 1
            if abs(p_new - round(p_new / 5.0) * 5.0) < 0.01:
                mult_5 += 1
            if abs(p_new - round(p_new)) < 0.01:
                whole_1 += 1
    return {
        "n_total": len(recs),
        "n_adjusted": n_adj,
        "frac_exact_100_pct": round(100.0 * at_100 / max(1, n_adj), 1),
        "frac_mult_5_pct": round(100.0 * mult_5 / max(1, n_adj), 1),
        "frac_whole_dollar_pct": round(100.0 * whole_1 / max(1, n_adj), 1),
        "mean_abs_dp_when_adj_pct": round(float(np.mean(abs_dps)), 2) if abs_dps else 0.0,
        "mean_thoughts_tokens": round(float(np.mean(ths)), 1) if ths else 0.0,
        "median_thoughts_tokens": round(float(np.median(ths)), 1) if ths else 0.0,
        "bellman_mentions": bell_cnt,
        "derives_4_3_mentions": e43_cnt,
    }


GRID2D_GAP_14_EXT = np.array(
    [-0.18, -0.14, -0.11, -0.09, -0.07, -0.05, -0.03, 0.00, 0.03, 0.06, 0.09, 0.13, 0.17, 0.21],
    dtype=np.float64,
)
GRID2D_BETAC_GAP_EXT = np.array([-0.15, -0.11, -0.08, -0.05, 0.00, 0.06, 0.09, 0.15], dtype=np.float64)


def run_ge_grid(
    model: str = "deepseek-v4-pro",
    thinking_level: str = "LOW",
    full_5x5: bool = False,
    reps_grid: int = 2,
    reps_ss_slice: int = 2,
    reps_probe: int = 3,
    workers: int = 60,
    menu_cost_usd: float = DEFAULT_MENU_COST_USD,
    alt_demand_table: bool = False,
    gricean_clean: bool = False,
    manager_type: str = "regular",
    extend_tails: bool = False,
) -> Dict[str, Any]:
    """统一执行阶段 1 紧凑 GE（3x3x11 + 18 beta_c + C1 + Mod B = 294 次）或完整 5x5x11/14 封版（复用全部缓存）。"""
    t0 = time.perf_counter()
    f12_grid = GRID2D_F12 if full_5x5 else STAGE1_F12
    a_grid = GRID2D_A if full_5x5 else STAGE1_A
    gap_grid = GRID2D_GAP_14_EXT if extend_tails else GRID2D_GAP_11
    betac_gaps = GRID2D_BETAC_GAP_EXT if extend_tails else GRID2D_BETAC_GAP
    mode_tag = "full5x5" if full_5x5 else "stage1_3x3"
    alt_tag = "_alttab" if alt_demand_table else ""
    clean_tag = "_v2clean" if gricean_clean else ""
    mgr_tag = f"_{manager_type}" if manager_type != "regular" else ""
    base_tag = f"{model.replace('/', '_')}_{thinking_level.lower()}{alt_tag}{mgr_tag}"
    tag = f"{base_tag}{clean_tag}"

    print(
        f"=== [natfree-{mode_tag}{mgr_tag}{clean_tag}] {model} ({thinking_level}) | mgr={manager_type} | f12={len(f12_grid)} x a={len(a_grid)} x gap={len(gap_grid)} "
        f"+ 18 beta_c + C1 + Mod B | alt_table={alt_demand_table}, gricean_clean={gricean_clean}, reps_ss={reps_ss_slice} ===",
        flush=True,
    )

    re_sol, _ = load_ge_v3_solution("re")
    p_ref = re_sol.sol.params
    ss = re_sol.sol.ss
    kal = solve_public_kalman(p_ref)
    ref_G = (re_sol.sol.G_surf, re_sol.sol.z_grid, re_sol.sol.rad_grid)

    sys_full = build_natural_system_prompt(
        menu_cost_usd, mode="full", manager_type=manager_type, alt_demand_table=alt_demand_table
    )
    sys_fix = build_natural_system_prompt(
        menu_cost_usd, mode="fixed_expectation", manager_type=manager_type,
        alt_demand_table=alt_demand_table, gricean_clean=gricean_clean,
    )

    # Part A: C1 (8 x reps_probe) + Mod B (4 x 3 x reps_probe)
    probe_client = CachedGeminiClient(model=model, cache_name=f"natfree_probe_{base_tag}", timeout=300, max_retries=2)
    probe_items: List[Tuple[LLMRequest, Callable[[Dict[str, Any]], bool]]] = []
    probe_pcur: Dict[str, float] = {}

    for sc_name, hist in C1_HISTORIES.items():
        snap = FirmFinancialSnapshot(
            rp_cur=0.0, a_cur=0.0, c_dev=0.0, y_scale=1.0, mc_macro_ratio=1.0,
            menu_cost_usd=menu_cost_usd, history_pi_monthly_pct=hist,
        )
        up = build_natural_user_prompt(snap, mode="full")
        cid = f"NF_C1_{sc_name}"
        probe_pcur[cid] = snap.current_price_usd
        val = make_free_full_validator(snap.current_price_usd)
        for r in range(reps_probe):
            probe_items.append((LLMRequest(cid, sys_full, up, rep_idx=r, thinking_level=thinking_level), val))

    for w in (10.0, -10.0, 5.0, -5.0):
        for rp0 in (-0.02, 0.00, 0.02):
            snap = FirmFinancialSnapshot(
                rp_cur=rp0, a_cur=0.0, c_dev=0.0, y_scale=1.0, mc_macro_ratio=1.0,
                menu_cost_usd=menu_cost_usd, cost_wedge_pct=w, fixed_expected_inflation_12m_pct=3.36,
            )
            up = build_natural_user_prompt(snap, mode="fixed_expectation")
            cid = f"NF_ModB_w{w:+.0f}_rp{rp0:+.2f}"
            probe_pcur[cid] = snap.current_price_usd
            val = make_free_fixed_validator(snap.current_price_usd)
            for r in range(reps_probe):
                probe_items.append((LLMRequest(cid, sys_fix, up, rep_idx=r, thinking_level=thinking_level), val))

    # Part B: 2D Grid + 18 beta_c (shared cache between stage1_3x3 and full5x5 -> 100% reuse!)
    grid_client = CachedGeminiClient(model=model, cache_name=f"natfree_grid2d_{tag}", timeout=300, max_retries=2)
    grid_items: List[Tuple[LLMRequest, Callable[[Dict[str, Any]], bool]]] = []
    grid_pcur: Dict[str, float] = {}

    for f12 in f12_grid:
        for a_val in a_grid:
            for gap_val in gap_grid:
                snap = FirmFinancialSnapshot(
                    rp_cur=float(gap_val) - float(a_val),
                    a_cur=float(a_val),
                    c_dev=0.0,
                    y_scale=1.0,
                    mc_macro_ratio=1.0,
                    menu_cost_usd=menu_cost_usd,
                    fixed_expected_inflation_12m_pct=float(f12),
                )
                up = build_natural_user_prompt(snap, mode="fixed_expectation")
                cid = f"NF_G2_f{float(f12):.2f}_a{float(a_val):+.3f}_g{float(gap_val):+.3f}"
                grid_pcur[cid] = snap.current_price_usd
                val = make_free_fixed_validator(snap.current_price_usd)
                n_r = reps_ss_slice if abs(float(f12) - 3.36) < 0.05 else reps_grid
                for r in range(n_r):
                    grid_items.append((LLMRequest(cid, sys_fix, up, rep_idx=r, thinking_level=thinking_level), val))

    Y_ss_arr, mc_ss_arr, _ = macro_aggregates_from_c(np.array([ss.log_C_ss]), p_ref, ss)
    y_ss_val, mc_ss_val = float(Y_ss_arr[0]), float(mc_ss_arr[0])
    for dc in (-0.02, 0.02):
        Y_arr, mc_arr, _ = macro_aggregates_from_c(np.array([ss.log_C_ss + dc]), p_ref, ss)
        y_sc, mc_rat = float(Y_arr[0] / y_ss_val), float(mc_arr[0] / mc_ss_val)
        for gap_val in betac_gaps:
            snap = FirmFinancialSnapshot(
                rp_cur=float(gap_val), a_cur=0.0, c_dev=dc, y_scale=y_sc, mc_macro_ratio=mc_rat,
                menu_cost_usd=menu_cost_usd, fixed_expected_inflation_12m_pct=3.36,
            )
            up = build_natural_user_prompt(snap, mode="fixed_expectation")
            cid = f"NF_BC_dc{dc:+.2f}_g{float(gap_val):+.3f}"
            grid_pcur[cid] = snap.current_price_usd
            val = make_free_fixed_validator(snap.current_price_usd)
            for r in range(reps_grid):
                grid_items.append((LLMRequest(cid, sys_fix, up, rep_idx=r, thinking_level=thinking_level), val))

    probe_recs = _run_concurrent_with_validators(probe_client, probe_items, workers=workers, label="NatFree-C1+ModB")
    grid_recs = _run_concurrent_with_validators(grid_client, grid_items, workers=workers, label=f"NatFree-Grid-{mode_tag}")

    # Analyze C1
    p_by_id: Dict[str, List[Dict[str, Any]]] = {}
    for rec in probe_recs:
        p_by_id.setdefault(rec["task_id"], []).append(rec)

    base_f12 = float(np.mean([
        float(r["parsed"]["expected_inflation_12m_pct"]) for r in p_by_id["NF_C1_base_flat"] if r.get("ok")
    ]))
    c1_rows, ratios_all, rmap = [], [], {}
    for sc_name, hist in C1_HISTORIES.items():
        zh = p_ref.mu
        for pi_m in hist:
            zp = (1.0 - p_ref.rho_z) * p_ref.mu + p_ref.rho_z * zh
            zh = zp + kal.K_S * (pi_m / 100.0 - zp)
        re_f12 = float(forecast_12m_behavioral(np.array([zh]), p_ref, m_cog=1.0)[0]) * 100.0
        oks = [r["parsed"] for r in p_by_id[f"NF_C1_{sc_name}"] if r.get("ok")]
        ai_f12 = float(np.mean([float(x["expected_inflation_12m_pct"]) for x in oks]))
        re_rev = re_f12 - 1200.0 * p_ref.mu
        ai_rev = ai_f12 - base_f12
        rat = ai_rev / re_rev if abs(re_rev) > 0.05 else float("nan")
        if math.isfinite(rat):
            ratios_all.append(rat)
            rmap[sc_name] = rat
        c1_rows.append({
            "scenario": sc_name, "re_f12": round(re_f12, 3), "ai_f12": round(ai_f12, 3),
            "ratio": round(rat, 3) if math.isfinite(rat) else None,
        })
    slope_1m = float(np.mean([rmap[k] for k in ("one_shock_+0.6", "one_shock_+1.2", "one_shock_-0.6") if k in rmap]))
    slope_up = float(np.mean([rmap[k] for k in ("two_shocks_+0.6", "three_shocks_+0.6", "three_shocks_+1.0") if k in rmap]))
    slope_dn = float(rmap.get("two_shocks_-0.6", slope_1m))
    lin_slope = float(np.mean(ratios_all))

    # Analyze Mod B PE (pure firm-specific permanent cost shock)
    pt_b: Dict[str, float] = {}
    modb_detail: Dict[str, Any] = {}
    for w in (10.0, -10.0, 5.0, -5.0):
        dps = []
        sub = {}
        for rp0 in (-0.02, 0.00, 0.02):
            cid = f"NF_ModB_w{w:+.0f}_rp{rp0:+.2f}"
            p0 = probe_pcur[cid]
            cell_dps = []
            for r in p_by_id.get(cid, []):
                if r.get("ok") and r.get("parsed"):
                    adj = int(r["parsed"]["adjust_price"])
                    pn = float(r["parsed"]["new_price_usd"])
                    dp_pct = 0.0 if adj == 0 else 100.0 * math.log(pn / p0)
                    dps.append(dp_pct)
                    cell_dps.append(round(dp_pct, 2))
            sub[f"rp{rp0:+.2f}"] = cell_dps
        # Exact log/log pass-through: log(pn/p0) / log(1 + w/100) eliminates 10.6% log/arithmetic distortion!
        w_log_pct = 100.0 * math.log(1.0 + w / 100.0)
        pt_b[f"{w:+.0f}%"] = float(np.mean(dps)) / w_log_pct if dps else 0.0
        modb_detail[f"{w:+.0f}%"] = sub
    mod_b_res = {
        "pt_pct": {k: round(v * 100.0, 2) for k, v in pt_b.items()},
        "asym_10pct": round(pt_b["+10%"] / max(pt_b["-10%"], 1e-6), 3) if pt_b["-10%"] > 1e-4 else None,
        "asym_5pct": round(pt_b["+5%"] / max(pt_b["-5%"], 1e-6), 3) if pt_b["-5%"] > 1e-4 else None,
        "by_rp0_dp_log_pct": modb_detail,
    }

    # Build continuous dp_log tensor for 2D grid and beta_c
    g_by_id: Dict[str, List[Dict[str, Any]]] = {}
    for rec in grid_recs:
        g_by_id.setdefault(rec["task_id"], []).append(rec)

    dps_tensor = [[[[] for _ in range(len(gap_grid))] for _ in range(len(a_grid))] for _ in range(len(f12_grid))]
    grid_ok, grid_tot = 0, 0
    for jf, f12 in enumerate(f12_grid):
        for ja, a_val in enumerate(a_grid):
            for jg, gap_val in enumerate(gap_grid):
                cid = f"NF_G2_f{float(f12):.2f}_a{float(a_val):+.3f}_g{float(gap_val):+.3f}"
                p0 = grid_pcur[cid]
                for r in g_by_id.get(cid, []):
                    grid_tot += 1
                    if r.get("ok") and r.get("parsed"):
                        grid_ok += 1
                        adj = int(r["parsed"]["adjust_price"])
                        pn = float(r["parsed"]["new_price_usd"])
                        dps_tensor[jf][ja][jg].append(0.0 if adj == 0 else math.log(pn / p0))

    bc_tensor = [[[[] for _ in range(len(betac_gaps))]] for _ in range(2)]
    for jdc, dc in enumerate((-0.02, 0.02)):
        for jg, gap_val in enumerate(betac_gaps):
            cid = f"NF_BC_dc{dc:+.2f}_g{float(gap_val):+.3f}"
            p0 = grid_pcur[cid]
            for r in g_by_id.get(cid, []):
                grid_tot += 1
                if r.get("ok") and r.get("parsed"):
                    grid_ok += 1
                    adj = int(r["parsed"]["adjust_price"])
                    pn = float(r["parsed"]["new_price_usd"])
                    bc_tensor[jdc][0][jg].append(0.0 if adj == 0 else math.log(pn / p0))

    bc_sL, bc_sU, _, _, bc_gu, _ = _extract_ss_params_continuous_pav(betac_gaps, bc_tensor)
    raw_bc = float(np.mean([
        float(bc_sL[1, 0] - bc_sL[0, 0]) / 0.04,
        float(bc_sU[1, 0] - bc_sU[0, 0]) / 0.04,
        float(bc_gu[1, 0] - bc_gu[0, 0]) / 0.04,
    ]))
    floor_bc = 1.0 - p_ref.sm
    beta_c_used = float(np.clip(raw_bc, floor_bc, 0.70)) if math.isfinite(raw_bc) else floor_bc

    ss_params = _extract_ss_params_continuous_pav(gap_grid, dps_tensor)
    p_mc = model_c_rho099_params(psi_rev=menu_cost_usd / 100_000.0)
    ss_mc = compute_steady_state(p_mc)
    exp_nl = NonlinearC1Exp(p_ref, slope_1m=slope_1m, slope_up_run=slope_up, slope_dn_run=slope_dn, f12_base_pct=base_f12)
    exp_lin = LinearExtrapolationExp(p_ref, extrap_slope=lin_slope, f12_base_pct=base_f12)

    pol_nl = ContinuousFreeGrid2DPolicy(
        name=f"DS-NatFree-{mode_tag}", f12_grid=f12_grid, a_grid=a_grid, gap_grid=gap_grid,
        ss_params=ss_params, params=p_mc, ss=ss_mc, exp_model=exp_nl, beta_c=beta_c_used,
    )
    pol_lin = ContinuousFreeGrid2DPolicy(
        name=f"DS-NatFree-Lin-{mode_tag}", f12_grid=f12_grid, a_grid=a_grid, gap_grid=gap_grid,
        ss_params=ss_params, params=p_mc, ss=ss_mc, exp_model=exp_lin, beta_c=beta_c_used,
    )

    ev_nl = evaluate_continuous_ge_battery(pol_nl, p_ref, ref_G, T_steady=600, burn=120, n_rp_hist=321)
    ev_lin = evaluate_continuous_ge_battery(pol_lin, p_ref, ref_G, T_steady=600, burn=120, n_rp_hist=321)

    # Also compute constant-f12 counterfactual (freeze Ss at f12=3.36%) to decompose pricing vs expectation channel
    jf336 = int(np.argmin(np.abs(f12_grid - 3.36)))
    ss_frozen = tuple(np.repeat(arr[jf336 : jf336 + 1], len(f12_grid), axis=0) for arr in ss_params)
    pol_froz = ContinuousFreeGrid2DPolicy(
        name="DS-NatFree-FrozenF12", f12_grid=f12_grid, a_grid=a_grid, gap_grid=gap_grid,
        ss_params=ss_frozen, params=p_mc, ss=ss_mc, exp_model=exp_nl, beta_c=beta_c_used,
    )
    ev_froz = evaluate_continuous_ge_battery(pol_froz, p_ref, ref_G, T_steady=600, burn=120, n_rp_hist=321)

    ja0 = int(np.argmin(np.abs(a_grid - 0.0)))
    ss_by_f12 = {
        f"{float(f12):.2f}": {
            "s_L_a0": round(float(pol_nl.s_L[jf, ja0]), 4),
            "s_U_a0": round(float(pol_nl.s_U[jf, ja0]), 4),
            "g_up_a0": round(float(pol_nl.g_up[jf, ja0]), 4),
            "g_dn_a0": round(float(pol_nl.g_dn[jf, ja0]), 4),
        }
        for jf, f12 in enumerate(f12_grid)
    }

    OUT_EXPLORE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_EXPLORE_DIR / f"natfree_{mode_tag}_{tag}.json"
    out = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": model,
            "thinking_level": thinking_level,
            "mode_tag": mode_tag,
            "alt_demand_table": alt_demand_table,
            "menu_cost_usd": menu_cost_usd,
            "grid_ok_rate": round(grid_ok / max(1, grid_tot), 4),
            "probe_api_stats": dict(probe_client.stats),
            "grid_api_stats": dict(grid_client.stats),
            "total_new_cost_usd": round(probe_client.stats["est_cost_usd"] + grid_client.stats["est_cost_usd"], 4),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "anchor_and_cot_stats": {
            "probe_c1_modb": _anchor_stats(probe_recs, probe_pcur),
            "grid2d_and_betac": _anchor_stats(grid_recs, grid_pcur),
        },
        "c1_natural": {
            "base_flat_f12": round(base_f12, 3),
            "slope_1m": round(slope_1m, 3),
            "slope_up_run": round(slope_up, 3),
            "slope_dn_run": round(slope_dn, 3),
            "linear_slope": round(lin_slope, 3),
            "rows": c1_rows,
        },
        "mod_b_pe_natural": mod_b_res,
        "beta_c_detail": {
            "sL_lo": round(float(bc_sL[0, 0]), 4), "sL_hi": round(float(bc_sL[1, 0]), 4),
            "sU_lo": round(float(bc_sU[0, 0]), 4), "sU_hi": round(float(bc_sU[1, 0]), 4),
            "raw_slope": round(raw_bc, 4), "used_beta_c": round(beta_c_used, 4),
        },
        "ss_at_f336_all_a": {
            "a_grid": [round(float(x), 3) for x in a_grid],
            "s_L": [round(float(x), 4) for x in pol_nl.s_L[jf336]],
            "s_U": [round(float(x), 4) for x in pol_nl.s_U[jf336]],
            "g_up": [round(float(x), 4) for x in pol_nl.g_up[jf336]],
            "g_dn": [round(float(x), 4) for x in pol_nl.g_dn[jf336]],
        },
        "ss_by_f12_at_a0": ss_by_f12,
        "ge_nonlinear_c1": ev_nl,
        "ge_linear_c1": ev_lin,
        "ge_frozen_f12_decomp": {
            "irf_36m": ev_froz["monetary_irf"]["cum_mult_36m"],
            "irf_hl": ev_froz["monetary_irf"]["half_life_months"],
        },
    }
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    st, irf, cc = ev_nl["steady"], ev_nl["monetary_irf"], ev_nl["common_cost"]
    anc = out["anchor_and_cot_stats"]["grid2d_and_betac"]
    print(f"\n================ [natfree-{mode_tag} DONE] ================", flush=True)
    print(
        f"  C1: base={base_f12:.2f}% | 1m={slope_1m:.2f}x, up_run={slope_up:.2f}x, dn_run={slope_dn:.2f}x | "
        f"ModB PE: {mod_b_res['pt_pct']} (±5%={mod_b_res['asym_5pct']}, ±10%={mod_b_res['asym_10pct']})",
        flush=True,
    )
    print(
        f"  Steady: freq={st['freq_monthly_pct']:.2f}%, |dp|={st['mean_abs_dp_pct']:.2f}%, "
        f"up={st['frac_up_pct']:.1f}%, Kurt={st['kurtosis_all2016']:.2f}, V(C)={st['var_c_x1e4']:.4f}",
        flush=True,
    )
    print(
        f"  Monetary IRF: h0={irf['impact_pct']:.3f}%, 12m={irf['cum_mult_12m']:+.3f}, "
        f"36m={irf['cum_mult_36m']:+.3f}, 60m={irf['cum_mult_60m']:+.3f}, HL={irf['half_life_months']:.2f}m "
        f"(frozen-f12 36m={ev_froz['monetary_irf']['cum_mult_36m']:+.3f})",
        flush=True,
    )
    print(
        f"  Common Cost GE: {cc['pt_h0_pct']} | ±5%={cc['asym_5pct_h0']}x, ±10%={cc['asym_10pct_h0']}x",
        flush=True,
    )
    print(
        f"  Ss by f12 (a=0): {ss_by_f12}",
        flush=True,
    )
    print(
        f"  Free-price anchors (grid): n_adj={anc['n_adjusted']}, @$100={anc['frac_exact_100_pct']}%, "
        f"mult$5={anc['frac_mult_5_pct']}%, whole$={anc['frac_whole_dollar_pct']}% | "
        f"med_th={anc['median_thoughts_tokens']:.0f}, bellman={anc['bellman_mentions']}/{anc['n_total']}",
        flush=True,
    )
    print(f"  New spend: ${out['meta']['total_new_cost_usd']:.4f} | Saved -> {out_path}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="MenuLLM DeepSeek Natural-Briefing Free-Price Explorer")
    ap.add_argument("--mode", choices=["stage1-ge", "full-2d"], required=True)
    ap.add_argument("--model", type=str, default="deepseek-v4-pro")
    ap.add_argument("--thinking-level", type=str, default="LOW", choices=["LOW", "MEDIUM", "HIGH"])
    ap.add_argument("--workers", type=int, default=60)
    ap.add_argument("--alt-demand-table", action="store_true")
    ap.add_argument("--v2-clean", action="store_true", help="Remove Gricean '# Special condition' spotlight & use reps=3 on steady f12=3.36%")
    ap.add_argument("--manager-type", choices=["regular", "proactive"], default="regular")
    ap.add_argument("--extend-tails", action="store_true", help="Extend gap grid to [-0.18..+0.21] (14 pts) & beta_c to [-0.15..+0.15] reusing all 641 cached calls")
    args = ap.parse_args()

    if args.mode == "stage1-ge":
        run_ge_grid(
            model=args.model,
            thinking_level=args.thinking_level,
            full_5x5=False,
            reps_ss_slice=3 if args.v2_clean else 2,
            workers=args.workers,
            alt_demand_table=args.alt_demand_table,
            gricean_clean=args.v2_clean,
            manager_type=args.manager_type,
            extend_tails=args.extend_tails,
        )
    elif args.mode == "full-2d":
        run_ge_grid(
            model=args.model,
            thinking_level=args.thinking_level,
            full_5x5=True,
            reps_ss_slice=3 if args.v2_clean else 2,
            workers=args.workers,
            alt_demand_table=args.alt_demand_table,
            gricean_clean=args.v2_clean,
            manager_type=args.manager_type,
            extend_tails=args.extend_tails,
        )


if __name__ == "__main__":
    main()
