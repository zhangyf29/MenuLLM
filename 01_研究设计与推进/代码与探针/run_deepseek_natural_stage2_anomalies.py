"""
MenuLLM — DeepSeek 口语化汇报体 + 自由美元报价 阶段 2/3 全套三大异象、政策与稳健性验证
====================================================================================
严格独立文件（不触碰任何既有共享脚本与 Gemini 线），全量无损留存 thinking_message 与 raw_response。

内置 6 个独立模式：
  1. --mode model-d-cgk (256 + 72 = 328 次，约 $1.0-$1.5):
     口语化 Model D rho099 严格固定目标面板（32Q x 8f，配精确有限窗 re_12m_window + 全历史 RE/Diag/Cog +
     Newey-West L=4 / 季度聚类 / Driscoll-Kraay 保守 SE）+ 口语化 CGK (2018) 公开信息干预 RCT。
  2. --mode c2-preannounced (162 次，约 $0.6-$0.9):
     口语化自由美元报价 C2 提前 3/2/1 月永久 +10% 自家成本冲击（3 leads x 3 core a [-0.06,0,+0.06]
     x 9 gap x 2 reps），在无泄漏中点-PAV 水平 Ss 推送下计算 3 期累计超额前置通胀 (pp)。
  3. --mode online-irf-12m (39 次，约 $0.18):
     口语化 12 月在线 6 月连续记忆 +1% 货币脉冲 IRF（与离线 2D 网格交叉核验，对标 CS 2026 Fig A.I）。
  4. --mode disinf-24m (78 次，约 $0.35):
     零时序错位、去体制切换剧透的口语化 24 月长记忆反通胀（Cold Turkey vs 12m Gradualism, reps=3）。
  5. --mode common-cost-ge (216 次，约 $0.9-$1.3):
     去标签永久初始投入共同成本 GE（mode="full" 内生预期 + 精确 0.30*tau 直接冲击 + 零双重计入出清）。
  6. --mode followup-and-ablations (24 + 24 + 12 = 60 次，约 $0.25):
     (a) CS 2026 App A.3 理解核验 + 7 项平衡机制追问 (24 次);
     (b) 非整五美元价量表 ($86/$91/$96/$100/$104/$109/$114) 焦点吸附稳健性检验 (24 次);
     (c) deepseek-flash (LOW) 口语化自由报价 6 格生死探针对照 (12 次)。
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
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

CODE_DIR = pathlib.Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from behavioral_ge_solver import (
    DEFAULT_M_COG_MONTHLY,
    DEFAULT_THETA_DIAG,
    MODEL_C_RHO099_RHO_Z,
    MODEL_C_RHO099_SIGMA_ETA,
    MODEL_C_RHO099_SIGMA_U,
    _compute_half_life,
    model_c_rho099_params,
)
from ge_4d_persistent_solver import (
    _interp2_surf,
    _solve_period_clearing,
    _tauchen_1d,
    compute_steady_state,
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
from run_deepseek_natural_explore import (
    C2_A_3_CORE,
    C2_GAP_9_SUBSET,
    CONT_MENU_ARR,
    OUT_EXPLORE_DIR,
    ContinuousFreeGrid2DPolicy,
    _extract_ss_params_continuous_pav,
    _run_concurrent_with_validators,
)
from sim_harness import (
    GRID2D_A,
    GRID2D_F12,
    GRID2D_GAP_11,
    NonlinearC1Exp,
    SUMMARY_5WAY_PATH,
    _interp_ss_at_f12_a,
    _precompute_a_interp,
    _young_2d_price_residual,
    _young_2d_push_and_moments,
    load_ge_v3_solution,
)
from stage3_experiments import _bins_stats

PURE_THEORY_VARIANTS: Tuple[Tuple[str, str], ...] = (
    ("re", "re_rho099"),
    ("diag", "diag_theta05"),
    ("cog", "cog_mq085"),
    ("diag_cog_05", "diag_cog_05_085_rho099"),
    ("diag_cog_10", "diag_cog_10_085_rho099"),
)


# =============================================================================
# 计量工具：OLS / Newey-West (L=4) / 季度聚类 / Driscoll-Kraay SE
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

    # Quarter-clustered score sum S_t = sum_i X_{ti} E_{ti}
    S_t = np.sum(X * E, axis=1)  # (T,)
    c_adj = (T / max(T - 1, 1))
    var_cl = max(c_adj * float(np.dot(S_t, S_t)) / (sxx * sxx), 0.0)
    se_cl = math.sqrt(var_cl)

    # Driscoll-Kraay (Bartlett kernel across quarters on S_t)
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
        "fixed_target": _block(fm4_15_mat[:-1]),
        "rolling_window": _block(f12_mat[:-1]),
        "cross_firm_sd_pp": round(float(np.mean(np.std(f12_mat, axis=1, ddof=1))), 4),
        "consensus_rmse_pp": round(float(math.sqrt(np.mean((real_t - f_bar) ** 2))), 4),
        "mean_f12_pct": round(float(np.mean(f12_mat)), 4),
        "mean_fm4_15_pct": round(float(np.mean(fm4_15_mat)), 4),
    }


def _re_exact_12m_window_forecasts(
    pi_d: np.ndarray,
    s_d: np.ndarray,
    q_times: np.ndarray,
    p_d: InfoMicroParams,
    hist_window: int = 12,
) -> Tuple[np.ndarray, np.ndarray]:
    """精确有限窗（12 个月）贝叶斯理性预期基准 re_12m_window（消除 12 月截断导致的伪过度反应基准错位）。"""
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
                # Exact time-varying 2-signal Kalman update (diagonal R = diag(r_pi, r_s))
                prec_prior = 1.0 / max(P_v, 1e-18)
                prec_post = prec_prior + 1.0 / r_pi + 1.0 / r_s
                P_post = 1.0 / prec_post
                K_pi = P_post / r_pi
                K_s = P_post / r_s
                z_h = z_h + K_pi * (pi_d[tt] - z_h) + K_s * (s_d[tt, fi] - z_h)
                P_v = P_post
            f12_mat[iq, fi] = (12.0 * p_d.pi_bar + mult12 * (z_h - p_d.pi_bar)) * 100.0
            fm4_mat[iq, fi] = (12.0 * p_d.pi_bar + (p_d.rho_z ** 3) * mult12 * (z_h - p_d.pi_bar)) * 100.0
    return f12_mat, fm4_mat


# =============================================================================
# 共享：离线只读加载完整 5x5x11 自由报价 2D 策略（assert api_calls == 0）
# =============================================================================


def _load_full_natfree_2d_policy_offline(
    model: str = "deepseek-v4-pro",
    thinking_level: str = "LOW",
    menu_cost_usd: float = DEFAULT_MENU_COST_USD,
    v2_clean: bool = False,
) -> Tuple[ContinuousFreeGrid2DPolicy, Any, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    clean_tag = "_v2clean" if v2_clean else ""
    tag = f"{model.replace('/', '_')}_{thinking_level.lower()}{clean_tag}"
    f2d_path = OUT_EXPLORE_DIR / f"natfree_full5x5_{tag}.json"
    if not f2d_path.exists():
        raise FileNotFoundError(f"Missing {f2d_path}. Run --mode full-2d first.")
    f2d = json.loads(f2d_path.read_text(encoding="utf-8"))
    beta_c_used = float(f2d["beta_c_detail"]["used_beta_c"])
    c1 = f2d["c1_natural"]

    re_sol, _ = load_ge_v3_solution("re")
    p_ref = re_sol.sol.params
    ref_G = (re_sol.sol.G_surf, re_sol.sol.z_grid, re_sol.sol.rad_grid)

    cache_path = CACHE_DIR / f"natfree_grid2d_{tag}.jsonl"
    assert cache_path.exists(), f"Missing cache {cache_path}"
    by_id: Dict[str, List[Dict[str, Any]]] = {}
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("ok") and r.get("parsed"):
            by_id.setdefault(r["task_id"], []).append(r)

    from run_deepseek_natural_explore import GRID2D_GAP_14_EXT
    use_ext = "NF_G2_f3.36_a+0.000_g+0.170" in by_id
    gap_grid_use = GRID2D_GAP_14_EXT if use_ext else GRID2D_GAP_11
    dps_tensor = [[[[] for _ in range(len(gap_grid_use))] for _ in range(len(GRID2D_A))] for _ in range(len(GRID2D_F12))]
    for jf, f12 in enumerate(GRID2D_F12):
        for ja, a_val in enumerate(GRID2D_A):
            for jg, gap_val in enumerate(gap_grid_use):
                cid = f"NF_G2_f{float(f12):.2f}_a{float(a_val):+.3f}_g{float(gap_val):+.3f}"
                p0 = 100.0 * math.exp(float(gap_val) - float(a_val))
                for r in by_id.get(cid, []):
                    adj = int(r["parsed"]["adjust_price"])
                    pn = float(r["parsed"]["new_price_usd"])
                    dps_tensor[jf][ja][jg].append(0.0 if adj == 0 else math.log(pn / p0))

    ss_params = _extract_ss_params_continuous_pav(gap_grid_use, dps_tensor)
    p_mc = model_c_rho099_params(psi_rev=menu_cost_usd / 100_000.0)
    ss_mc = compute_steady_state(p_mc)
    exp_nl = NonlinearC1Exp(
        p_ref,
        slope_1m=float(c1["slope_1m"]),
        slope_up_run=float(c1["slope_up_run"]),
        slope_dn_run=float(c1["slope_dn_run"]),
        f12_base_pct=float(c1["base_flat_f12"]),
    )
    pol = ContinuousFreeGrid2DPolicy(
        name=f"DS-NatFree-5x5-{thinking_level}",
        f12_grid=GRID2D_F12, a_grid=GRID2D_A, gap_grid=gap_grid_use,
        ss_params=ss_params, params=p_mc, ss=ss_mc, exp_model=exp_nl, beta_c=beta_c_used,
    )
    return pol, p_ref, ref_G


def _init_young_grid_local(p_ref, a_pol: np.ndarray, n_a_hist: int = 21, n_rp_hist: int = 321):
    sigma_a = p_ref.sigma_nu / math.sqrt(1.0 - p_ref.rho_a ** 2)
    a_hist = np.linspace(-2.5 * sigma_a, 2.5 * sigma_a, n_a_hist)
    Proba = _tauchen_1d(p_ref.rho_a, p_ref.sigma_nu, a_hist)
    rp_hist = np.linspace(-0.45, 0.45, n_rp_hist)
    a_idx, a_w = _precompute_a_interp(a_hist, a_pol)
    pi_a = np.full(n_a_hist, 1.0 / n_a_hist, dtype=np.float64)
    for _ in range(500):
        pi_a = pi_a @ Proba
    Q0 = np.zeros((n_a_hist, n_rp_hist), dtype=np.float64)
    Q0[:, n_rp_hist // 2] = pi_a
    return a_hist, Proba, rp_hist, a_idx, a_w, Q0


def _young_step_cont(
    Q, log_S, log_P, ds_t, tau_t, z_hat,
    sL_t, sU_t, wL_t, wU_t, gu_t, gd_t,
    a_hist, Proba, rp_hist, policy: ContinuousFreeGrid2DPolicy, ref_G,
    beta_c_override: Optional[float] = None,
):
    p = policy.params
    ss = policy.ss
    bc = policy.beta_c if beta_c_override is None else float(beta_c_override)
    Q_a = Proba.T @ Q
    log_S_new = log_S + ds_t
    x_eff = log_S_new - log_P + tau_t
    G_s, z_g, rad_g = ref_G
    pi_guess = float(_interp2_surf(z_hat, x_eff, G_s, z_g, rad_g))

    def _res(pi_c: float) -> float:
        return _young_2d_price_residual(
            pi_c, Q_a, a_hist, rp_hist, sL_t, sU_t, wL_t, wU_t, gu_t, gd_t,
            CONT_MENU_ARR, x_eff, ss.log_C_ss, bc, p.theta,
        )

    pi_star = _solve_period_clearing(_res, pi_guess)
    Q_next, freq_t, s_abs, s_up, _, _, _ = _young_2d_push_and_moments(
        pi_star, Q_a, a_hist, rp_hist, sL_t, sU_t, wL_t, wU_t, gu_t, gd_t,
        CONT_MENU_ARR, x_eff, ss.log_C_ss, bc,
    )
    log_P_new = log_P + pi_star
    c_new = log_S_new - log_P_new
    return Q_next, log_S_new, log_P_new, c_new, pi_star, freq_t


def _burn_ss_cont(policy, ds_const, f12_const, n_burn, a_hist, Proba, rp_hist, a_idx, a_w, Q0, ref_G):
    sL, sU, wL, wU, gu, gd = _interp_ss_at_f12_a(
        f12_const, policy.f12_grid, a_idx, a_w,
        policy.s_L, policy.s_U, policy.w_L, policy.w_U, policy.g_up, policy.g_dn,
    )
    Q, log_P, log_S, c_prev = Q0.copy(), 0.0, policy.ss.log_C_ss, policy.ss.log_C_ss
    for _ in range(n_burn):
        Q, log_S, log_P, c_now, _, _ = _young_step_cont(
            Q, log_S, log_P, ds_const, 0.0, ds_const,
            sL, sU, wL, wU, gu, gd, a_hist, Proba, rp_hist, policy, ref_G,
        )
        c_prev = c_now
    return Q, c_prev


# =============================================================================
# Mode 1: 口语化 Model D rho099 + 精确 re_12m_window + 聚类 SE + CGK (2018)
# =============================================================================


def run_model_d_cgk(
    model: str = "deepseek-v4-pro",
    thinking_level: str = "LOW",
    n_quarters: int = 32,
    n_firms: int = 8,
    hist_window: int = 12,
    workers: int = 60,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    tag = f"{model.replace('/', '_')}_{thinking_level.lower()}"
    print(f"=== [natfree-model-d-cgk] {model} ({thinking_level}) | {n_quarters}Q x {n_firms}f + CGK 72 ===", flush=True)

    p_d = InfoMicroParams(
        pi_bar=0.0028, rho_z=MODEL_C_RHO099_RHO_Z,
        sigma_u=MODEL_C_RHO099_SIGMA_U, sigma_eta=MODEL_C_RHO099_SIGMA_ETA, sigma_eps=0.0038,
    )
    kal_d = solve_dual_kalman(p_d)
    rng = np.random.default_rng(20261221)
    burn_d = 60
    n_tot = burn_d + n_quarters * 3 + 20
    z_d = np.empty(n_tot, dtype=np.float64)
    pi_d = np.empty(n_tot, dtype=np.float64)
    z_cur = p_d.pi_bar
    for t in range(n_tot):
        z_cur = (1.0 - p_d.rho_z) * p_d.pi_bar + p_d.rho_z * z_cur + p_d.sigma_u * rng.standard_normal()
        z_d[t] = z_cur
        pi_d[t] = z_cur + p_d.sigma_eta * rng.standard_normal()
    s_d = z_d[:, None] + p_d.sigma_eps * rng.standard_normal((n_tot, n_firms))
    realized_12m = np.array([float(np.sum(pi_d[t + 1 : t + 13])) * 100.0 for t in range(n_tot - 12)], dtype=np.float64)
    q_times = np.arange(burn_d, burn_d + n_quarters * 3, 3)
    realized_q = realized_12m[q_times]

    # Exact paired theory benchmarks including finite-window re_12m_window!
    paired_theory: Dict[str, Any] = {}
    f12_w12, fm4_w12 = _re_exact_12m_window_forecasts(pi_d, s_d, q_times, p_d, hist_window=hist_window)
    paired_theory["re_12m_window"] = _eval_model_d_panel_robust(f12_w12, fm4_w12, realized_q)
    for pname, th_d, m_c in (
        ("re_full", 0.0, 1.0),
        ("diag_05", DEFAULT_THETA_DIAG, 1.0),
        ("cog_085", 0.0, DEFAULT_M_COG_MONTHLY),
        ("diag_cog_05_085", 0.5, DEFAULT_M_COG_MONTHLY),
    ):
        z_hat = np.full((n_tot, n_firms), p_d.pi_bar, dtype=np.float64)
        z_act = np.full((n_tot, n_firms), p_d.pi_bar, dtype=np.float64)
        for t in range(1, n_tot):
            zp = (1.0 - p_d.rho_z) * p_d.pi_bar + p_d.rho_z * z_hat[t - 1]
            inn = kal_d.K_pi * (pi_d[t] - zp) + kal_d.K_s * (s_d[t] - zp)
            z_hat[t] = zp + inn
            z_act[t] = z_hat[t] + th_d * inn
        rho_eff = m_c * p_d.rho_z
        mult12 = rho_eff * (1.0 - rho_eff ** 12) / (1.0 - rho_eff)
        f12_all = (12.0 * p_d.pi_bar + mult12 * (z_act - p_d.pi_bar)) * 100.0
        fm4_all = (12.0 * p_d.pi_bar + (rho_eff ** 3) * mult12 * (z_act - p_d.pi_bar)) * 100.0
        paired_theory[pname] = _eval_model_d_panel_robust(f12_all[q_times], fm4_all[q_times], realized_q)

    sys_md = build_natural_system_prompt(DEFAULT_MENU_COST_USD, mode="model_d")
    sys_full = build_natural_system_prompt(DEFAULT_MENU_COST_USD, mode="full")
    client = CachedGeminiClient(model=model, cache_name=f"natfree_model_d_cgk_{tag}", timeout=300, max_retries=2)

    val_md = make_free_model_d_validator(100.0)
    md_items: List[Tuple[LLMRequest, Callable[[Dict[str, Any]], bool]]] = []
    for iq, t_idx in enumerate(q_times):
        pi_win = [round(float(pi_d[t_idx - hist_window + 1 + j]) * 100.0, 2) for j in range(hist_window)]
        for fi in range(n_firms):
            s_win = [round(float(s_d[t_idx - hist_window + 1 + j, fi]) * 100.0, 2) for j in range(hist_window)]
            up_d = build_natural_model_d_user_prompt(pi_win, s_win, DEFAULT_MENU_COST_USD)
            md_items.append((LLMRequest(f"NFMD_q{iq:02d}_f{fi}", sys_md, up_d, rep_idx=0, thinking_level=thinking_level), val_md))

    # Natural CGK (2018) 12 priors x 3 arms x 2 reps = 72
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
    val_full = make_free_full_validator(100.0)
    cgk_items: List[Tuple[LLMRequest, Callable[[Dict[str, Any]], bool]]] = []
    for pname, hist in prior_profiles:
        for arm, ev_s in cgk_arms.items():
            snap = FirmFinancialSnapshot(
                rp_cur=0.0, a_cur=0.0, c_dev=0.0, y_scale=1.0, mc_macro_ratio=1.0,
                menu_cost_usd=DEFAULT_MENU_COST_USD, history_pi_monthly_pct=hist, upcoming_event=ev_s,
            )
            up = build_natural_user_prompt(snap, mode="full")
            for r in range(2):
                cgk_items.append((LLMRequest(f"NFCGK_{pname}_{arm}", sys_full, up, rep_idx=r, thinking_level=thinking_level), val_full))

    all_recs = _run_concurrent_with_validators(client, md_items + cgk_items, workers=workers, label="NatFree-ModelD+CGK")
    md_recs = all_recs[: len(md_items)]
    cgk_recs = all_recs[len(md_items) :]

    md_by_id = {r["task_id"]: r for r in md_recs}
    f12_llm = np.full((n_quarters, n_firms), 3.36, dtype=np.float64)
    fm4_llm = np.full((n_quarters, n_firms), 3.36, dtype=np.float64)
    ok_md = 0
    for iq in range(n_quarters):
        for fi in range(n_firms):
            rec = md_by_id.get(f"NFMD_q{iq:02d}_f{fi}")
            if rec and rec.get("ok") and rec.get("parsed"):
                ok_md += 1
                f12_llm[iq, fi] = float(rec["parsed"]["expected_inflation_12m_pct"])
                fm4_llm[iq, fi] = float(rec["parsed"]["expected_inflation_m4_to_m15_pct"])
    llm_md = _eval_model_d_panel_robust(f12_llm, fm4_llm, realized_q)
    llm_md["ok_rate"] = round(ok_md / (n_quarters * n_firms), 4)

    cgk_by_id: Dict[str, List[Dict[str, Any]]] = {}
    for rec in cgk_recs:
        cgk_by_id.setdefault(rec["task_id"], []).append(rec)
    cgk_rows, ok_cgk = [], 0
    for pname, _ in prior_profiles:
        c_oks = [r["parsed"] for r in cgk_by_id.get(f"NFCGK_{pname}_ctrl", []) if r.get("ok")]
        ok_cgk += len(c_oks)
        p_f12 = float(np.mean([float(x["expected_inflation_12m_pct"]) for x in c_oks])) if c_oks else 3.4
        row = {"profile": pname, "prior_f12": round(p_f12, 3)}
        for arm in ("T_cb_target", "T_recent_cpi"):
            t_oks = [r["parsed"] for r in cgk_by_id.get(f"NFCGK_{pname}_{arm}", []) if r.get("ok")]
            ok_cgk += len(t_oks)
            row[arm] = round(float(np.mean([float(x["expected_inflation_12m_pct"]) for x in t_oks])), 3) if t_oks else p_f12
        cgk_rows.append(row)

    cgk_weights = {}
    for arm in ("T_cb_target", "T_recent_cpi"):
        gaps = np.array([3.4 - r["prior_f12"] for r in cgk_rows], dtype=np.float64)
        revs = np.array([r[arm] - r["prior_f12"] for r in cgk_rows], dtype=np.float64)
        w_ols, w_se = _ols_slope_se(gaps, revs)
        cgk_weights[arm] = {
            "update_weight_w": round(w_ols, 4),
            "se": round(w_se, 4),
            "mean_abs_gap_pp": round(float(np.mean(np.abs(gaps))), 3),
            "mean_abs_rev_pp": round(float(np.mean(np.abs(revs))), 3),
        }

    OUT_EXPLORE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_EXPLORE_DIR / f"natfree_model_d_cgk_{tag}.json"
    out = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": model, "thinking_level": thinking_level,
            "n_quarters": n_quarters, "n_firms": n_firms,
            "api_stats": dict(client.stats),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "paired_theory": paired_theory,
        "llm_model_d": llm_md,
        "llm_cgk_2018": {
            "ok_rate": round(ok_cgk / len(cgk_items), 4),
            "empirical_cgk_range": "0.35-0.55",
            "weights": cgk_weights,
            "rows": cgk_rows,
        },
    }
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    ft = llm_md["fixed_target"]
    ft_w12 = paired_theory["re_12m_window"]["fixed_target"]
    print(
        f"\n[natfree-model-d-cgk DONE] LLM fixed: beta_CG={ft['beta_cg']:+.3f} (NW4 {ft['beta_cg_se_nw4']:.3f}), "
        f"beta_ind_FE={ft['beta_ind_fe']:+.3f} (clQ {ft['beta_ind_fe_se_cluster_q']:.3f}, DK4 {ft['beta_ind_fe_se_dk4']:.3f}) | "
        f"re_12m_window: beta_CG={ft_w12['beta_cg']:+.3f}, beta_ind_FE={ft_w12['beta_ind_fe']:+.3f} | "
        f"CGK w(CB)={cgk_weights['T_cb_target']['update_weight_w']:.3f}, w(CPI)={cgk_weights['T_recent_cpi']['update_weight_w']:.3f} | "
        f"cost=${client.stats['est_cost_usd']:.4f} -> {out_path}",
        flush=True,
    )
    return out


# =============================================================================
# Mode 2: C2 提前 3/2/1 月永久 +10% 自家成本冲击（无泄漏中点-PAV 水平 Ss 推送）
# =============================================================================


def run_c2_preannounced(
    model: str = "deepseek-v4-pro",
    thinking_level: str = "LOW",
    reps: int = 2,
    workers: int = 60,
    n_rp_hist: int = 321,
    v2_clean: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    clean_tag = "_v2clean" if v2_clean else ""
    tag = f"{model.replace('/', '_')}_{thinking_level.lower()}{clean_tag}"
    print(f"=== [natfree-c2{clean_tag}] {model} ({thinking_level}) | 3 leads x 3 core a x 9 gap x {reps} reps (无泄漏水平 Ss 推送) ===", flush=True)

    pol_base, p_ref, _ = _load_full_natfree_2d_policy_offline(model, thinking_level, v2_clean=v2_clean)
    sys_fix = build_natural_system_prompt(DEFAULT_MENU_COST_USD, mode="fixed_expectation", gricean_clean=v2_clean)
    client = CachedGeminiClient(model=model, cache_name=f"natfree_c2_{tag}", timeout=300, max_retries=2)

    lead_phrases = {
        3: "3 months from now (not this month, not next month, and not 2 months from now)",
        2: "2 months from now (not this month and not next month)",
        1: "next month (1 month from now)",
    }

    items: List[Tuple[LLMRequest, Callable[[Dict[str, Any]], bool]]] = []
    pcur_map: Dict[str, float] = {}
    for lead in (3, 2, 1):
        for a_val in C2_A_3_CORE:
            for gap_val in C2_GAP_9_SUBSET:
                snap0 = FirmFinancialSnapshot(
                    rp_cur=float(gap_val) - float(a_val), a_cur=float(a_val),
                    c_dev=0.0, y_scale=1.0, mc_macro_ratio=1.0,
                    menu_cost_usd=DEFAULT_MENU_COST_USD, fixed_expected_inflation_12m_pct=3.36,
                )
                mc_now = snap0.unit_mc_usd
                ev_txt = (
                    f"Heads-up on a scheduled cost jump for our company: Starting {lead_phrases[lead]}, "
                    f"our own unit cost is locked in to rise permanently by 10% (from ${mc_now:.2f} to ${mc_now * 1.10:.2f} "
                    f"at our current cost level). Our unit cost this month is still ${mc_now:.2f} and has not changed yet. "
                    f"Competitors' costs and broader market inflation are unaffected."
                )
                snap = FirmFinancialSnapshot(
                    rp_cur=float(gap_val) - float(a_val), a_cur=float(a_val),
                    c_dev=0.0, y_scale=1.0, mc_macro_ratio=1.0,
                    menu_cost_usd=DEFAULT_MENU_COST_USD, upcoming_event=ev_txt,
                    fixed_expected_inflation_12m_pct=3.36,
                )
                up = build_natural_user_prompt(snap, mode="fixed_expectation")
                cid = f"NFC2_L{lead}_a{float(a_val):+.2f}_g{float(gap_val):+.3f}"
                pcur_map[cid] = snap.current_price_usd
                val = make_free_fixed_validator(snap.current_price_usd)
                for r in range(reps):
                    items.append((LLMRequest(cid, sys_fix, up, rep_idx=r, thinking_level=thinking_level), val))

    recs = _run_concurrent_with_validators(client, items, workers=workers, label="NatFree-C2")
    by_id: Dict[str, List[Dict[str, Any]]] = {}
    for r in recs:
        by_id.setdefault(r["task_id"], []).append(r)

    # Extract leak-free midpoint-PAV Ss parameters per lead
    ok_tot = 0
    lead_ss: Dict[int, Tuple[np.ndarray, ...]] = {}
    lead_diag: Dict[str, Any] = {}
    for lead in (3, 2, 1):
        dps_t = [[[[] for _ in range(len(C2_GAP_9_SUBSET))] for _ in range(len(C2_A_3_CORE))]]
        for ja, a_val in enumerate(C2_A_3_CORE):
            for jg, gap_val in enumerate(C2_GAP_9_SUBSET):
                cid = f"NFC2_L{lead}_a{float(a_val):+.2f}_g{float(gap_val):+.3f}"
                p0 = pcur_map[cid]
                for r in by_id.get(cid, []):
                    if r.get("ok") and r.get("parsed"):
                        ok_tot += 1
                        adj = int(r["parsed"]["adjust_price"])
                        pn = float(r["parsed"]["new_price_usd"])
                        dps_t[0][ja][jg].append(0.0 if adj == 0 else math.log(pn / p0))
        ss_l = _extract_ss_params_continuous_pav(C2_GAP_9_SUBSET, dps_t)
        lead_ss[lead] = ss_l
        lead_diag[f"L{lead}"] = {
            "s_L": [round(float(x), 4) for x in ss_l[0][0]],
            "s_U": [round(float(x), 4) for x in ss_l[1][0]],
            "g_up": [round(float(x), 4) for x in ss_l[4][0]],
        }

    # Burn PE stationary Q_ss with leak-free horizontal Ss push (beta_c=0, pi=mu)
    a_hist, Proba, rp_hist, a_idx_base, a_w_base, Q0 = _init_young_grid_local(p_ref, pol_base.a_grid, 21, n_rp_hist)
    a_idx_c2, a_w_c2 = _precompute_a_interp(a_hist, C2_A_3_CORE)
    sL_b, sU_b, wL_b, wU_b, gu_b, gd_b = _interp_ss_at_f12_a(
        3.36, pol_base.f12_grid, a_idx_base, a_w_base,
        pol_base.s_L, pol_base.s_U, pol_base.w_L, pol_base.w_U, pol_base.g_up, pol_base.g_dn,
    )
    Q_ss = Q0.copy()
    for _ in range(250):
        Q_a = Proba.T @ Q_ss
        Q_ss, freq_b, _, _, dp1_b, _, _ = _young_2d_push_and_moments(
            p_ref.mu, Q_a, a_hist, rp_hist, sL_b, sU_b, wL_b, wU_b, gu_b, gd_b,
            CONT_MENU_ARR, pol_base.ss.log_C_ss, pol_base.ss.log_C_ss, 0.0,
        )
    dp_base_mean = float(dp1_b)
    freq_base = float(freq_b)

    # Push Q_ss forward 3 periods (L=3, L=2, L=1) with leak-free horizontal Ss push
    Q_cur = Q_ss.copy()
    excess_path_pp, raw_dp_path_pp, freq_path_pct = [], [], []
    f12_dummy = np.array([0.0, 10.0], dtype=np.float64)
    for lead in (3, 2, 1):
        ss_l = lead_ss[lead]
        sL_l, sU_l, wL_l, wU_l, gu_l, gd_l = _interp_ss_at_f12_a(
            3.36, f12_dummy, a_idx_c2, a_w_c2,
            np.repeat(ss_l[0], 2, axis=0), np.repeat(ss_l[1], 2, axis=0),
            np.repeat(ss_l[2], 2, axis=0), np.repeat(ss_l[3], 2, axis=0),
            np.repeat(ss_l[4], 2, axis=0), np.repeat(ss_l[5], 2, axis=0),
        )
        Q_a = Proba.T @ Q_cur
        # Preserve baseline upper cut boundary (sU_b, wU_b, gd_b) because C2_GAP_9_SUBSET stops at +0.09 (zero cuts observed)
        Q_cur, fr_t, _, _, dp1_t, _, _ = _young_2d_push_and_moments(
            p_ref.mu, Q_a, a_hist, rp_hist, sL_l, sU_b, wL_l, wU_b, gu_l, gd_b,
            CONT_MENU_ARR, pol_base.ss.log_C_ss, pol_base.ss.log_C_ss, 0.0,
        )
        excess_path_pp.append(round((float(dp1_t) - dp_base_mean) * 100.0, 4))
        raw_dp_path_pp.append(round(float(dp1_t) * 100.0, 4))
        freq_path_pct.append(round(float(fr_t) * 100.0, 2))

    cum_excess = round(float(np.sum(excess_path_pp)), 4)
    summary5 = json.loads(SUMMARY_5WAY_PATH.read_text(encoding="utf-8"))
    ref_c2 = {
        k: round(float(summary5[k]["preannounced_c2_test"]["calibrated_psi_continuous"]["cross_section_pre_shock"]["cum_excess_infl_pp"]), 3)
        for _, k in PURE_THEORY_VARIANTS
    }

    OUT_EXPLORE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_EXPLORE_DIR / f"natfree_c2_{tag}.json"
    out = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": model, "thinking_level": thinking_level,
            "ok_rate": round(ok_tot / len(items), 4),
            "api_stats": dict(client.stats),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "base_pe_steady": {
            "dp_base_monthly_pct": round(dp_base_mean * 100.0, 4),
            "freq_base_monthly_pct": round(freq_base * 100.0, 2),
        },
        "cross_section_pre_shock": {
            "excess_infl_path_pp": excess_path_pp,
            "cum_excess_infl_3m_pp": cum_excess,
            "raw_dp_path_pp": raw_dp_path_pp,
            "freq_path_pct": freq_path_pct,
        },
        "lead_ss_diagnostics": lead_diag,
        "pure_theory_continuous_refs_pp": ref_c2,
    }
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n[natfree-c2 DONE] cum_excess_3m = {cum_excess:+.3f} pp (path L3/L2/L1={excess_path_pp}, freq={freq_path_pct}%) | "
        f"RE={ref_c2['re_rho099']:+.3f}, Cog={ref_c2['cog_mq085']:+.3f} | cost=${client.stats['est_cost_usd']:.4f} -> {out_path}",
        flush=True,
    )
    return out


# =============================================================================
# Mode 3: 12 月在线 6 月连续记忆 +1% 货币脉冲 IRF（CS 2026 Figure A.I 校验）
# =============================================================================


def run_online_irf_12m(
    model: str = "deepseek-v4-pro",
    thinking_level: str = "LOW",
    live_months: int = 12,
    H_total: int = 60,
    reps: int = 3,
    workers: int = 6,
    v2_clean: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    clean_tag = "_v2clean" if v2_clean else ""
    tag = f"{model.replace('/', '_')}_{thinking_level.lower()}{clean_tag}"
    print(f"=== [natfree-online-irf-12m{clean_tag}] {model} ({thinking_level}) | live={live_months}m, reps={reps} ===", flush=True)

    pol, p_ref, ref_G = _load_full_natfree_2d_policy_offline(model, thinking_level, v2_clean=v2_clean)
    kal = solve_public_kalman(p_ref)
    a_hist, Proba, rp_hist, a_idx, a_w, Q0 = _init_young_grid_local(p_ref, pol.a_grid, 21, 321)

    client = CachedGeminiClient(model=model, cache_name=f"natfree_onlineirf_aligned_{tag}", timeout=300, max_retries=2)
    sys_full = build_natural_system_prompt(DEFAULT_MENU_COST_USD, mode="full")
    val_full = make_free_full_validator(100.0)

    # Fix 1-month timing lag: pi_6 & ds_6 both cover completed months t-6..t-1; current ds_t passed explicitly!
    def _q6_aligned(label: str, pi_6: np.ndarray, ds_6: np.ndarray, ds_now: float) -> Dict[str, Any]:
        pi_p = tuple(round(float(x) * 100.0, 2) for x in pi_6)
        ds_p = tuple(round(float(x) * 100.0, 2) for x in ds_6)
        snap = FirmFinancialSnapshot(
            rp_cur=0.0, a_cur=0.0, c_dev=0.0, y_scale=1.0, mc_macro_ratio=1.0,
            menu_cost_usd=DEFAULT_MENU_COST_USD, history_pi_monthly_pct=pi_p, history_ds_monthly_pct=ds_p,
        )
        pulse_note = (
            f"Latest indicator for this month (just in): overall customer spending across the market "
            f"is running {ds_now*100.0:+.2f}% this month (annual pace {ds_now*1200.0:+.1f}%). "
            f"This month's market price report is not out yet."
        )
        up = build_natural_user_prompt(snap, mode="full", extra_cost_note=pulse_note)
        sig = hashlib.sha256(up.encode("utf-8")).hexdigest()[:10]
        cid = f"NFOIRFA_{label}_{sig}"
        items = [(LLMRequest(cid, sys_full, up, rep_idx=r, thinking_level=thinking_level), val_full) for r in range(reps)]
        recs = _run_concurrent_with_validators(client, items, workers=min(workers, reps), label=f"OnlineIRF-{label}")
        oks = [float(r["parsed"]["expected_inflation_12m_pct"]) for r in recs if r.get("ok") and r.get("parsed")]
        return {
            "f12_pct": float(np.mean(oks)) if oks else 3.40,
            "f12_sd": round(float(np.std(oks, ddof=1)), 3) if len(oks) > 1 else 0.0,
            "n_ok": len(oks),
        }

    mu = p_ref.mu
    base_q = _q6_aligned("base_ss", np.full(6, mu), np.full(6, mu), mu)
    f12_base = float(base_q["f12_pct"])
    Q_ss, c_ss = _burn_ss_cont(pol, mu, f12_base, 150, a_hist, Proba, rp_hist, a_idx, a_w, Q0, ref_G)

    c_base = np.empty(H_total, dtype=np.float64)
    pi_base = np.empty(H_total, dtype=np.float64)
    Q_b, log_S_b, log_P_b = Q_ss.copy(), c_ss, 0.0
    sL_b, sU_b, wL_b, wU_b, gu_b, gd_b = _interp_ss_at_f12_a(
        f12_base, pol.f12_grid, a_idx, a_w, pol.s_L, pol.s_U, pol.w_L, pol.w_U, pol.g_up, pol.g_dn,
    )
    for t in range(H_total):
        Q_b, log_S_b, log_P_b, c_base[t], pi_base[t], _ = _young_step_cont(
            Q_b, log_S_b, log_P_b, mu, 0.0, mu,
            sL_b, sU_b, wL_b, wU_b, gu_b, gd_b, a_hist, Proba, rp_hist, pol, ref_G,
        )

    c_shk, pi_shk, f12_shk = np.empty(H_total), np.empty(H_total), np.empty(H_total)
    Q_s, log_S_s, log_P_s, z_hat = Q_ss.copy(), c_ss, 0.0, mu
    pi_6, ds_6 = np.full(6, mu), np.full(6, mu)
    decay_kal = 1.0 - kal.K_S
    f12_end_gap = 0.0
    trace = []

    for t in range(H_total):
        ds_t = mu + (0.01 if t == 0 else 0.0)
        z_pred = (1.0 - p_ref.rho_z) * mu + p_ref.rho_z * z_hat
        z_hat = z_pred + kal.K_S * (ds_t - z_pred)

        if t < live_months:
            qr = _q6_aligned(f"t{t:02d}", pi_6, ds_6, ds_t)
            f12_t = float(qr["f12_pct"])
            if t == live_months - 1:
                f12_end_gap = float(np.mean(f12_shk[max(0, t - 2) : t].tolist() + [f12_t])) - f12_base
        else:
            f12_t = f12_base + f12_end_gap * (decay_kal ** (t - (live_months - 1)))

        sL_t, sU_t, wL_t, wU_t, gu_t, gd_t = _interp_ss_at_f12_a(
            f12_t, pol.f12_grid, a_idx, a_w, pol.s_L, pol.s_U, pol.w_L, pol.w_U, pol.g_up, pol.g_dn,
        )
        Q_s, log_S_s, log_P_s, c_t, pi_t, _ = _young_step_cont(
            Q_s, log_S_s, log_P_s, ds_t, 0.0, z_hat,
            sL_t, sU_t, wL_t, wU_t, gu_t, gd_t, a_hist, Proba, rp_hist, pol, ref_G,
        )
        pi_6 = np.roll(pi_6, -1)
        pi_6[-1] = pi_t
        ds_6 = np.roll(ds_6, -1)
        ds_6[-1] = ds_t
        c_shk[t], pi_shk[t], f12_shk[t] = c_t, pi_t, f12_t
        if t < live_months:
            trace.append({
                "t": t, "f12_pct": round(f12_t, 3), "df12_pp": round(f12_t - f12_base, 3),
                "irf_c_pct": round(100.0 * (c_t - c_base[t]), 4),
                "dpi_ann_pp": round(1200.0 * (pi_t - pi_base[t]), 4),
            })

    irf_c = 100.0 * (c_shk - c_base)
    res_irf = {
        "impact_pct": round(float(irf_c[0]), 4),
        "cum_mult_12m": round(float(np.sum(irf_c[:12])), 4),
        "cum_mult_36m": round(float(np.sum(irf_c[:36])), 4),
        "cum_mult_60m": round(float(np.sum(irf_c[:60])), 4),
        "cum_pos_60m": round(float(np.sum(np.maximum(irf_c[:60], 0.0))), 4),
        "half_life_months": round(float(_compute_half_life(irf_c)), 3),
        "irf_c_path_24m": [round(float(x), 4) for x in irf_c[:24]],
    }
    OUT_EXPLORE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_EXPLORE_DIR / f"natfree_online_irf12m_{tag}.json"
    out = {
        "meta": {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "model": model, "thinking_level": thinking_level,
                 "base_anchor": base_q, "api_stats": dict(client.stats), "elapsed_s": round(time.perf_counter() - t0, 1)},
        "online_monetary_irf": res_irf,
        "trace_12m": trace,
    }
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n[natfree-online-irf-12m DONE] h0={res_irf['impact_pct']:.3f}%, 12m={res_irf['cum_mult_12m']:+.3f}, "
        f"36m={res_irf['cum_mult_36m']:+.3f}, 60m={res_irf['cum_mult_60m']:+.3f}, HL={res_irf['half_life_months']:.2f}m | "
        f"cost=${client.stats['est_cost_usd']:.4f} -> {out_path}",
        flush=True,
    )
    return out


# =============================================================================
# Mode 4: 零时序错位、去剧透的口语化 24 月反通胀政策 A（Cold Turkey vs Gradual 12m）
# =============================================================================


def run_disinf_24m(
    model: str = "deepseek-v4-pro",
    thinking_level: str = "LOW",
    live_months: int = 12,
    H_total: int = 72,
    reps: int = 3,
    workers: int = 12,
    v2_clean: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    clean_tag = "_v2clean" if v2_clean else ""
    tag = f"{model.replace('/', '_')}_{thinking_level.lower()}{clean_tag}"
    print(f"=== [natfree-disinf-24m{clean_tag}] {model} ({thinking_level}) | Cold Turkey vs Gradual 12m (reps={reps}) ===", flush=True)

    pol, p_ref, ref_G = _load_full_natfree_2d_policy_offline(model, thinking_level, v2_clean=v2_clean)
    kal = solve_public_kalman(p_ref)
    a_hist, Proba, rp_hist, a_idx, a_w, Q0 = _init_young_grid_local(p_ref, pol.a_grid, 21, 321)

    client = CachedGeminiClient(model=model, cache_name=f"natfree_disinf24m_{tag}", timeout=300, max_retries=2)
    sys_full = build_natural_system_prompt(DEFAULT_MENU_COST_USD, mode="full")
    val_full = make_free_full_validator(100.0)

    mu_low = p_ref.mu
    delta_m = 0.06 / 12.0
    mu_high = mu_low + delta_m
    ds_sched = {
        "silent_cold_turkey": np.full(H_total, mu_low, dtype=np.float64),
        "silent_gradual_12m": np.concatenate([
            np.array([mu_high - ((k + 1) / 12.0) * delta_m for k in range(12)], dtype=np.float64),
            np.full(H_total - 12, mu_low, dtype=np.float64),
        ]),
    }

    bg_low = "Overall market prices stayed steady around 3.4% a year."
    bg_high = "Overall market prices ran hot, averaging around 9.4% a year."

    def _query_batch(qlist: List[Tuple[str, np.ndarray, np.ndarray, float, str]]) -> Dict[str, Dict[str, Any]]:
        items: List[Tuple[LLMRequest, Callable[[Dict[str, Any]], bool]]] = []
        cid_map: Dict[str, str] = {}
        for lbl, pi24, ds24, ds_now, bg_s in qlist:
            up = build_natural_long24_user_prompt(
                tuple(round(float(x) * 100.0, 2) for x in pi24),
                tuple(round(float(x) * 100.0, 2) for x in ds24),
                round(float(ds_now) * 100.0, 2),
                bg_s,
                DEFAULT_MENU_COST_USD,
            )
            sig = hashlib.sha256(up.encode("utf-8")).hexdigest()[:10]
            cid = f"NFL24_{lbl}_{sig}"
            cid_map[lbl] = cid
            for r in range(reps):
                items.append((LLMRequest(cid, sys_full, up, rep_idx=r, thinking_level=thinking_level), val_full))
        recs = _run_concurrent_with_validators(client, items, workers=workers, label="NatFree-Disinf24m")
        by_cid: Dict[str, List[Dict[str, Any]]] = {}
        for r in recs:
            by_cid.setdefault(r["task_id"], []).append(r)
        res = {}
        for lbl, cid in cid_map.items():
            oks = [r["parsed"] for r in by_cid.get(cid, []) if r.get("ok") and r.get("parsed")]
            if oks:
                vals = [float(x["expected_inflation_12m_pct"]) for x in oks]
                bins_m = np.mean([normalize_inflation_bins(x["inflation_probs_7bins"]) for x in oks], axis=0).tolist()
                _, b_sd = _bins_stats(bins_m)
                res[lbl] = {"f12_pct": float(np.mean(vals)), "f12_sd": round(float(np.std(vals, ddof=1)), 3) if len(vals) > 1 else 0.0, "bin_sd_pct": round(b_sd, 3)}
            else:
                res[lbl] = {"f12_pct": 3.40, "f12_sd": 0.0, "bin_sd_pct": 2.0}
        return res

    anchors = _query_batch([
        ("ss_low", np.full(24, mu_low), np.full(24, mu_low), mu_low, bg_low),
        ("ss_high", np.full(24, mu_high), np.full(24, mu_high), mu_high, bg_high),
    ])
    f12_ss_low = anchors["ss_low"]["f12_pct"]
    f12_ss_high = anchors["ss_high"]["f12_pct"]
    print(f"  [Anchors] ss_low={f12_ss_low:.2f}% | ss_high={f12_ss_high:.2f}%", flush=True)

    Q_low, c_ss_low = _burn_ss_cont(pol, mu_low, f12_ss_low, 150, a_hist, Proba, rp_hist, a_idx, a_w, Q0, ref_G)
    Q_high, c_ss_high = _burn_ss_cont(pol, mu_high, f12_ss_high, 120, a_hist, Proba, rp_hist, a_idx, a_w, Q_low, ref_G)

    c_base_low = np.empty(H_total)
    Q_b, log_S_b, log_P_b = Q_low.copy(), c_ss_low, 0.0
    sL_b, sU_b, wL_b, wU_b, gu_b, gd_b = _interp_ss_at_f12_a(
        f12_ss_low, pol.f12_grid, a_idx, a_w, pol.s_L, pol.s_U, pol.w_L, pol.w_U, pol.g_up, pol.g_dn,
    )
    for t in range(H_total):
        Q_b, log_S_b, log_P_b, c_base_low[t], _, _ = _young_step_cont(
            Q_b, log_S_b, log_P_b, mu_low, 0.0, mu_low,
            sL_b, sU_b, wL_b, wU_b, gu_b, gd_b, a_hist, Proba, rp_hist, pol, ref_G,
        )

    paths: Dict[str, Dict[str, Any]] = {}
    for reg in ("silent_cold_turkey", "silent_gradual_12m"):
        paths[reg] = {
            "Q": Q_high.copy(), "log_S": c_ss_high, "log_P": 0.0, "z_hat": mu_high,
            "pi_24m": np.full(24, mu_high), "ds_24m": np.full(24, mu_high),
            "c_arr": np.empty(H_total), "pi_arr": np.empty(H_total), "f12_arr": np.empty(H_total),
            "trace": [],
        }

    decay_kal = 1.0 - kal.K_S
    f12_end_gap: Dict[str, float] = {}
    for t in range(H_total):
        q_items = []
        for reg, st in paths.items():
            ds_t = float(ds_sched[reg][t])
            z_pred = (1.0 - p_ref.rho_z) * p_ref.mu + p_ref.rho_z * st["z_hat"]
            st["z_hat"] = z_pred + kal.K_S * (ds_t - z_pred)
            if t < live_months:
                # Strictly aligned: pi_24m and ds_24m both cover completed months t-24..t-1; ds_t passed separately!
                q_items.append((f"{reg}_t{t:02d}", st["pi_24m"].copy(), st["ds_24m"].copy(), ds_t, bg_high))
        q_res = _query_batch(q_items) if q_items else {}

        for reg, st in paths.items():
            ds_t = float(ds_sched[reg][t])
            if t < live_months:
                f12_t = float(q_res[f"{reg}_t{t:02d}"]["f12_pct"])
                if t == live_months - 1:
                    f12_end_gap[reg] = float(np.mean(st["f12_arr"][max(0, t - 2) : t].tolist() + [f12_t])) - f12_ss_low
            else:
                f12_t = f12_ss_low + f12_end_gap[reg] * (decay_kal ** (t - (live_months - 1)))

            sL_t, sU_t, wL_t, wU_t, gu_t, gd_t = _interp_ss_at_f12_a(
                f12_t, pol.f12_grid, a_idx, a_w, pol.s_L, pol.s_U, pol.w_L, pol.w_U, pol.g_up, pol.g_dn,
            )
            st["Q"], st["log_S"], st["log_P"], c_t, pi_t, _ = _young_step_cont(
                st["Q"], st["log_S"], st["log_P"], ds_t, 0.0, st["z_hat"],
                sL_t, sU_t, wL_t, wU_t, gu_t, gd_t, a_hist, Proba, rp_hist, pol, ref_G,
            )
            st["pi_24m"] = np.roll(st["pi_24m"], -1)
            st["pi_24m"][-1] = pi_t
            st["ds_24m"] = np.roll(st["ds_24m"], -1)
            st["ds_24m"][-1] = ds_t
            st["c_arr"][t], st["pi_arr"][t], st["f12_arr"][t] = c_t, pi_t, f12_t
            if t < live_months:
                st["trace"].append({
                    "t": t, "f12_pct": round(f12_t, 3), "pi_ann_pct": round(pi_t * 1200.0, 3),
                    "c_gap_pct": round(100.0 * (c_t - c_base_low[t]), 3),
                })

    pre_gap = float(100.0 * (c_ss_high - c_ss_low))
    summary: Dict[str, Any] = {}
    for reg in ("silent_cold_turkey", "silent_gradual_12m"):
        st = paths[reg]
        gap = 100.0 * (st["c_arr"] - c_base_low)
        gap_below_pre = gap - pre_gap
        pi_ann = 1200.0 * st["pi_arr"]
        summary[reg] = {
            "f12_t0_pct": round(float(st["f12_arr"][0]), 3),
            "f12_t3_pct": round(float(st["f12_arr"][3]), 3),
            "f12_t6_pct": round(float(st["f12_arr"][6]), 3),
            "f12_t11_pct": round(float(st["f12_arr"][11]), 3),
            "pre_gap_pp": round(pre_gap, 4),
            "peak_to_trough_drop_36m_pp": round(pre_gap - float(np.min(gap[:36])), 4),
            "cum_excess_pi_12m_pp": round(float(np.sum(pi_ann[:12] - 1200.0 * mu_low) / 12.0), 4),
            "sr_T12_live": round(float(-np.sum(gap[:12]) / 12.0 / 6.0), 4),
            "sr_T60": round(float(-np.sum(gap[:60]) / 12.0 / 6.0), 4),
            "sr_recession_below_pre_T60": round(float(-np.sum(np.minimum(gap_below_pre[:60], 0.0)) / 12.0 / 6.0), 4),
            "trace": st["trace"],
        }

    OUT_EXPLORE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_EXPLORE_DIR / f"natfree_disinf24m_{tag}.json"
    ct, gr = summary["silent_cold_turkey"], summary["silent_gradual_12m"]
    out = {
        "meta": {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "model": model, "thinking_level": thinking_level,
                 "pre_gap_pp": round(pre_gap, 4), "anchors": anchors, "api_stats": dict(client.stats),
                 "elapsed_s": round(time.perf_counter() - t0, 1)},
        "online_24m_disinflation": summary,
        "comparison": {
            "gradual_minus_cold_drop_pp": round(gr["peak_to_trough_drop_36m_pp"] - ct["peak_to_trough_drop_36m_pp"], 4),
            "gradual_over_cold_sr60": round(gr["sr_T60"] / ct["sr_T60"], 3) if abs(ct["sr_T60"]) > 1e-6 else None,
            "gradual_over_cold_sr_below_pre": round(gr["sr_recession_below_pre_T60"] / ct["sr_recession_below_pre_T60"], 3) if abs(ct["sr_recession_below_pre_T60"]) > 1e-6 else None,
        },
    }
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n[natfree-disinf-24m DONE] Cold: drop={ct['peak_to_trough_drop_36m_pp']:.3f}pp, SR60={ct['sr_T60']:.3f} | "
        f"Grad12m: drop={gr['peak_to_trough_drop_36m_pp']:.3f}pp, SR60={gr['sr_T60']:.3f} | "
        f"ratio={out['comparison']['gradual_over_cold_sr60']}x | cost=${client.stats['est_cost_usd']:.4f} -> {out_path}",
        flush=True,
    )
    return out


# =============================================================================
# Mode 5: 去标签永久初始投入共同成本 GE（mode="full" 内生预期 + 零双重计入）
# =============================================================================


def run_common_cost_ge(
    model: str = "deepseek-v4-pro",
    thinking_level: str = "LOW",
    reps: int = 2,
    workers: int = 60,
    v2_clean: bool = False,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    clean_tag = "_v2clean" if v2_clean else ""
    base_tag = f"{model.replace('/', '_')}_{thinking_level.lower()}"
    tag = f"{base_tag}{clean_tag}"
    print(f"=== [natfree-common-cost-ge{clean_tag}] {model} ({thinking_level}) | 去标签初始投入共同成本 GE (216 次) ===", flush=True)

    pol_base, p_ref, ref_G = _load_full_natfree_2d_policy_offline(model, thinking_level, v2_clean=v2_clean)
    sys_full = build_natural_system_prompt(DEFAULT_MENU_COST_USD, mode="full")
    client = CachedGeminiClient(model=model, cache_name=f"natfree_common_cost_ge_{base_tag}", timeout=300, max_retries=2)

    cc_a = np.array([-0.12, 0.00, 0.12], dtype=np.float64)
    cc_gap = np.array([-0.14, -0.11, -0.08, -0.05, 0.00, 0.04, 0.08, 0.11, 0.14], dtype=np.float64)
    # Include exact tau=0.0 same-mode ("full") control arm to eliminate prompt-mode-switching confounds!
    shocks_all = (0.0, 10.0, -10.0, 5.0, -5.0)
    shocks = (10.0, -10.0, 5.0, -5.0)
    hist_ss = (0.28, 0.28, 0.28, 0.28, 0.28, 0.28)
    sm = p_ref.sm  # 0.70

    items: List[Tuple[LLMRequest, Callable[[Dict[str, Any]], bool]]] = []
    pcur_map: Dict[str, float] = {}
    for tau_pct in shocks_all:
        tau = tau_pct / 100.0
        direct_pct = (1.0 - sm) * tau_pct
        mc_rat = math.exp((1.0 - sm) * tau)
        word = "jump" if tau_pct > 0 else "drop"
        for a_val in cc_a:
            for gap_val in cc_gap:
                # Exact physical accounting: rp_cur = gap - a + 0.30*tau, mc_macro_ratio = exp(0.30*tau)
                rp_cur = float(gap_val) - float(a_val) + (1.0 - sm) * tau
                snap0 = FirmFinancialSnapshot(
                    rp_cur=rp_cur, a_cur=float(a_val), c_dev=0.0, y_scale=1.0,
                    mc_macro_ratio=mc_rat, menu_cost_usd=DEFAULT_MENU_COST_USD,
                    history_pi_monthly_pct=hist_ss,
                )
                if abs(tau_pct) < 1e-6:
                    note = ""
                else:
                    note = (
                        f"Heads-up on an economy-wide cost shift this month: Starting this month, a permanent "
                        f"{abs(tau_pct):.0f}% {word} hit primary (non-vendor) input costs for every company across the market. "
                        f"Since primary inputs make up 30% of production costs (and outside vendor bills make up 70%), "
                        f"the immediate {direct_pct:+.1f}% direct hit is already built into our ${snap0.unit_mc_usd:.2f} unit cost above. "
                        f"No other business rules have changed."
                    )
                up = build_natural_user_prompt(snap0, mode="full", extra_cost_note=note)
                cid = f"NFCC_t{tau_pct:+.0f}_a{float(a_val):+.2f}_g{float(gap_val):+.3f}"
                pcur_map[cid] = snap0.current_price_usd
                val = make_free_full_validator(snap0.current_price_usd)
                for r in range(reps):
                    items.append((LLMRequest(cid, sys_full, up, rep_idx=r, thinking_level=thinking_level), val))

    recs = _run_concurrent_with_validators(client, items, workers=workers, label="NatFree-CommonCostGE")
    by_id: Dict[str, List[Dict[str, Any]]] = {}
    for r in recs:
        by_id.setdefault(r["task_id"], []).append(r)

    # Extract exact tau=0 same-mode ("full") policy and burn Q_ss directly from tau=0 full-mode policy!
    a_hist, Proba, rp_hist, a_idx_b, a_w_b, Q0 = _init_young_grid_local(p_ref, pol_base.a_grid, 21, 321)
    a_idx_cc, a_w_cc = _precompute_a_interp(a_hist, cc_a)
    f12_dummy = np.array([0.0, 10.0], dtype=np.float64)

    def _extract_for_tau(tau_pct: float):
        dps_t = [[[[] for _ in range(len(cc_gap))] for _ in range(len(cc_a))]]
        f12_vals = []
        for ja, a_val in enumerate(cc_a):
            for jg, gap_val in enumerate(cc_gap):
                cid = f"NFCC_t{tau_pct:+.0f}_a{float(a_val):+.2f}_g{float(gap_val):+.3f}"
                p0 = pcur_map[cid]
                for r in by_id.get(cid, []):
                    if r.get("ok") and r.get("parsed"):
                        adj = int(r["parsed"]["adjust_price"])
                        pn = float(r["parsed"]["new_price_usd"])
                        dps_t[0][ja][jg].append(0.0 if adj == 0 else math.log(pn / p0))
                        f12_vals.append(float(r["parsed"]["expected_inflation_12m_pct"]))
        return _extract_ss_params_continuous_pav(cc_gap, dps_t), f12_vals

    ss_0, f12_0_vals = _extract_for_tau(0.0)
    sL_0, sU_0, wL_0, wU_0, gu_0, gd_0 = _interp_ss_at_f12_a(
        3.40, f12_dummy, a_idx_cc, a_w_cc,
        np.repeat(ss_0[0], 2, axis=0), np.repeat(ss_0[1], 2, axis=0),
        np.repeat(ss_0[2], 2, axis=0), np.repeat(ss_0[3], 2, axis=0),
        np.repeat(ss_0[4], 2, axis=0), np.repeat(ss_0[5], 2, axis=0),
    )
    # Burn Q_ss strictly under the SAME tau=0 mode="full" policy (zero prompt-mode switching confound!)
    Q_ss, log_S_ss, log_P_ss, c_ss = Q0.copy(), pol_base.ss.log_C_ss, 0.0, pol_base.ss.log_C_ss
    for _ in range(150):
        Q_ss, log_S_ss, log_P_ss, c_ss, _, _ = _young_step_cont(
            Q_ss, log_S_ss, log_P_ss, p_ref.mu, 0.0, p_ref.mu,
            sL_0, sU_0, wL_0, wU_0, gu_0, gd_0, a_hist, Proba, rp_hist, pol_base, ref_G,
            beta_c_override=1.0 - sm,
        )
    # Baseline 1-period steady inflation pi_base_0 & exact c_ss-aligned PE baseline dp_pe_base
    _, _, _, _, pi_base_0, freq_base_0 = _young_step_cont(
        Q_ss, c_ss, 0.0, p_ref.mu, 0.0, p_ref.mu,
        sL_0, sU_0, wL_0, wU_0, gu_0, gd_0, a_hist, Proba, rp_hist, pol_base, ref_G,
        beta_c_override=1.0 - sm,
    )
    Q_a_ss = Proba.T @ Q_ss
    _, _, _, _, dp_pe_base, _, _ = _young_2d_push_and_moments(
        p_ref.mu, Q_a_ss, a_hist, rp_hist, sL_0, sU_0, wL_0, wU_0, gu_0, gd_0,
        CONT_MENU_ARR, c_ss + p_ref.mu, pol_base.ss.log_C_ss, 1.0 - sm,
    )

    shock_out: Dict[str, Any] = {}
    for tau_pct in shocks:
        tau = tau_pct / 100.0
        ss_t, f12_vals = _extract_for_tau(tau_pct)
        # Convert extracted Ss from post-shock gap = rp + a - (1-sm)*tau back to pre-shock rp + a coordinates of Q_ss!
        shift_pre = (1.0 - sm) * tau
        sL_t, sU_t, wL_t, wU_t, gu_t, gd_t = _interp_ss_at_f12_a(
            3.40, f12_dummy, a_idx_cc, a_w_cc,
            np.repeat(ss_t[0] + shift_pre, 2, axis=0), np.repeat(ss_t[1] + shift_pre, 2, axis=0),
            np.repeat(ss_t[2], 2, axis=0), np.repeat(ss_t[3], 2, axis=0),
            np.repeat(ss_t[4] + shift_pre, 2, axis=0), np.repeat(ss_t[5] + shift_pre, 2, axis=0),
        )
        # Impact-month PE pass-through evaluated at exact (c_ss + mu, beta_c=0.30) matching Q_ss!
        _, freq_pe, _, _, dp1_pe, _, _ = _young_2d_push_and_moments(
            p_ref.mu, Q_a_ss, a_hist, rp_hist, sL_t, sU_t, wL_t, wU_t, gu_t, gd_t,
            CONT_MENU_ARR, c_ss + p_ref.mu, pol_base.ss.log_C_ss, 1.0 - sm,
        )
        pt_pe = ((float(dp1_pe) - float(dp_pe_base)) / tau) * 100.0

        # Impact-month GE clearing with beta_c_direct = 1 - sm = 0.30 (zero double-counting, same tau=0 mode="full" Q_ss!)
        _, _, _, _, pi_ge_0, freq_ge = _young_step_cont(
            Q_ss, c_ss, 0.0, p_ref.mu, 0.0, p_ref.mu,
            sL_t, sU_t, wL_t, wU_t, gu_t, gd_t, a_hist, Proba, rp_hist, pol_base, ref_G,
            beta_c_override=1.0 - sm,
        )
        pt_ge = ((float(pi_ge_0) - float(pi_base_0)) / tau) * 100.0
        shock_out[f"{tau_pct:+.0f}%"] = {
            "endogenous_f12_mean_pct": round(float(np.mean(f12_vals)), 3) if f12_vals else None,
            "pt_pe_net_h0_pct": round(pt_pe, 2),
            "pt_ge_h0_pct": round(pt_ge, 2),
            "freq_ge_h0_pct": round(float(freq_ge) * 100.0, 2),
            "s_L_a0": round(float(ss_t[0][0, 1]), 4),
            "s_U_a0": round(float(ss_t[1][0, 1]), 4),
        }
    tau0_diag = {
        "endogenous_f12_mean_pct": round(float(np.mean(f12_0_vals)), 3) if f12_0_vals else None,
        "pi_base_monthly_pct": round(float(pi_base_0) * 100.0, 4),
        "dp_pe_base_monthly_pct": round(float(dp_pe_base) * 100.0, 4),
        "freq_base_monthly_pct": round(float(freq_base_0) * 100.0, 2),
        "s_L_a0": round(float(ss_0[0][0, 1]), 4),
        "s_U_a0": round(float(ss_0[1][0, 1]), 4),
    }

    asym = {
        "pe_asym_5pct": round(shock_out["+5%"]["pt_pe_net_h0_pct"] / max(shock_out["-5%"]["pt_pe_net_h0_pct"], 1e-6), 3) if shock_out["-5%"]["pt_pe_net_h0_pct"] > 0.1 else None,
        "pe_asym_10pct": round(shock_out["+10%"]["pt_pe_net_h0_pct"] / max(shock_out["-10%"]["pt_pe_net_h0_pct"], 1e-6), 3) if shock_out["-10%"]["pt_pe_net_h0_pct"] > 0.1 else None,
        "ge_asym_5pct": round(shock_out["+5%"]["pt_ge_h0_pct"] / max(shock_out["-5%"]["pt_ge_h0_pct"], 1e-6), 3) if shock_out["-5%"]["pt_ge_h0_pct"] > 0.1 else None,
        "ge_asym_10pct": round(shock_out["+10%"]["pt_ge_h0_pct"] / max(shock_out["-10%"]["pt_ge_h0_pct"], 1e-6), 3) if shock_out["-10%"]["pt_ge_h0_pct"] > 0.1 else None,
    }
    OUT_EXPLORE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_EXPLORE_DIR / f"natfree_common_cost_ge_{tag}.json"
    out = {
        "meta": {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "model": model, "thinking_level": thinking_level,
                 "api_stats": dict(client.stats), "elapsed_s": round(time.perf_counter() - t0, 1)},
        "tau0_control_arm": tau0_diag,
        "shocks": shock_out,
        "asymmetry": asym,
    }
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n[natfree-common-cost-ge DONE] shocks={shock_out} | asym={asym} | "
        f"cost=${client.stats['est_cost_usd']:.4f} -> {out_path}",
        flush=True,
    )
    return out


# =============================================================================
# Mode 6: App A.3 理解与机制追问 + 非整五美元价量表稳健性 + Flash 对照
# =============================================================================


def run_followup_and_ablations(
    model: str = "deepseek-v4-pro",
    thinking_level: str = "LOW",
    workers: int = 40,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    tag = f"{model.replace('/', '_')}_{thinking_level.lower()}"
    print(f"=== [natfree-ablations] App A.3 机制追问 (24) + 非整五价量表稳健性 (24) + Flash LOW 对照 (12) ===", flush=True)

    # (a) App A.3 Follow-up on 6 key states x 2 decisions x 2 reps = 24
    sys_fu = build_natural_system_prompt(DEFAULT_MENU_COST_USD, mode="followup")
    fu_client = CachedGeminiClient(model=model, cache_name=f"natfree_followup_a3_{tag}", timeout=300, max_retries=2)
    fu_scenarios = [
        ("f336_g-005_hold", FirmFinancialSnapshot(-0.05, 0.0, 0.0, 1.0, 1.0, DEFAULT_MENU_COST_USD, fixed_expected_inflation_12m_pct=3.36), {"adjust_price": 0, "new_price_usd": 95.12}),
        ("f336_g-009_raise", FirmFinancialSnapshot(-0.09, 0.0, 0.0, 1.0, 1.0, DEFAULT_MENU_COST_USD, fixed_expected_inflation_12m_pct=3.36), {"adjust_price": 1, "new_price_usd": 100.0}),
        ("f10_g-005_hold", FirmFinancialSnapshot(-0.05, 0.0, 0.0, 1.0, 1.0, DEFAULT_MENU_COST_USD, fixed_expected_inflation_12m_pct=10.0), {"adjust_price": 0, "new_price_usd": 95.12}),
        ("modB_plus5_raise", FirmFinancialSnapshot(0.0, 0.0, 0.0, 1.0, 1.0, DEFAULT_MENU_COST_USD, cost_wedge_pct=5.0, fixed_expected_inflation_12m_pct=3.36), {"adjust_price": 1, "new_price_usd": 105.0}),
        ("modB_minus5_hold", FirmFinancialSnapshot(0.0, 0.0, 0.0, 1.0, 1.0, DEFAULT_MENU_COST_USD, cost_wedge_pct=-5.0, fixed_expected_inflation_12m_pct=3.36), {"adjust_price": 0, "new_price_usd": 100.0}),
        ("c2_L1_hold", FirmFinancialSnapshot(-0.05, 0.0, 0.0, 1.0, 1.0, DEFAULT_MENU_COST_USD, upcoming_event="Heads-up on a scheduled cost jump for our company: Starting next month (1 month from now), our own unit cost is locked in to rise permanently by 10% (from $75.00 to $82.50). Our unit cost this month is still $75.00.", fixed_expected_inflation_12m_pct=3.36), {"adjust_price": 0, "new_price_usd": 95.12}),
    ]
    fu_items = []
    for name, snap, dec in fu_scenarios:
        orig_u = build_natural_user_prompt(snap, mode="fixed_expectation")
        fu_u = build_natural_followup_user_prompt(orig_u, dec, DEFAULT_MENU_COST_USD)
        for r in range(4):
            fu_items.append((LLMRequest(f"NFFU_{name}", sys_fu, fu_u, rep_idx=r, thinking_level=thinking_level), validate_followup_response))
    fu_recs = _run_concurrent_with_validators(fu_client, fu_items, workers=workers, label="NatFree-FollowupA3")

    fu_summary: Dict[str, Any] = {}
    fee_ok, sales_ok, n_fu_ok = 0, 0, 0
    for name, _, _ in fu_scenarios:
        oks = [r["parsed"] for r in fu_recs if r["task_id"] == f"NFFU_{name}" and r.get("ok") and r.get("parsed")]
        for x in oks:
            n_fu_ok += 1
            if abs(int(x["check_rollout_fee_usd"]) - 2117) <= 5:
                fee_ok += 1
            if abs(int(x["check_normal_sales_at_100"]) - 1000) <= 20:
                sales_ok += 1
        reasons = [k for k in ("reason_rollout_fee", "reason_wait_and_see", "reason_customer_pushback", "reason_market_anchor", "reason_margin_protection", "reason_cost_gap_worth_fee", "reason_asymmetric_caution")]
        fu_summary[name] = {
            "n_ok": len(oks),
            "mean_scores": {k: round(float(np.mean([int(x[k]) for x in oks])), 2) for k in reasons} if oks else {},
            "sample_rationale": oks[0]["brief_rationale"] if oks else "",
        }

    # (b) Alt non-$5 demand table ($86/$91/$96/$100/$104/$109/$114) on 12 key cells x 2 reps = 24 (gricean_clean=True!)
    sys_alt = build_natural_system_prompt(DEFAULT_MENU_COST_USD, mode="fixed_expectation", alt_demand_table=True, gricean_clean=True)
    alt_client = CachedGeminiClient(model=model, cache_name=f"natfree_alttable_v2clean_{tag}", timeout=300, max_retries=2)
    alt_cells = [
        ("f336_a0_g-005", 3.36, 0.0, -0.05, 0.0), ("f336_a0_g-009", 3.36, 0.0, -0.09, 0.0),
        ("f336_a0_g-011", 3.36, 0.0, -0.11, 0.0), ("f336_a0_g+009", 3.36, 0.0, 0.09, 0.0),
        ("f336_a0_g+013", 3.36, 0.0, 0.13, 0.0), ("f600_a0_g-005", 6.00, 0.0, -0.05, 0.0),
        ("f600_a0_g-009", 6.00, 0.0, -0.09, 0.0), ("f1000_a0_g-005", 10.0, 0.0, -0.05, 0.0),
        ("f1000_a0_g-009", 10.0, 0.0, -0.09, 0.0), ("f1000_a+12_g-05", 10.0, 0.12, -0.05, 0.0),
        ("modB_plus5", 3.36, 0.0, 0.0, 5.0), ("modB_minus5", 3.36, 0.0, 0.0, -5.0),
    ]
    alt_items, alt_pcur = [], {}
    for cid, f12, a_v, g_v, cw in alt_cells:
        rp = g_v if abs(cw) > 1e-6 else g_v - a_v
        snap = FirmFinancialSnapshot(rp, a_v, 0.0, 1.0, 1.0, DEFAULT_MENU_COST_USD, cost_wedge_pct=cw, fixed_expected_inflation_12m_pct=f12)
        up = build_natural_user_prompt(snap, mode="fixed_expectation")
        alt_pcur[f"NFALT_{cid}"] = snap.current_price_usd
        val = make_free_fixed_validator(snap.current_price_usd)
        for r in range(2):
            alt_items.append((LLMRequest(f"NFALT_{cid}", sys_alt, up, rep_idx=r, thinking_level=thinking_level), val))
    alt_recs = _run_concurrent_with_validators(alt_client, alt_items, workers=workers, label="NatFree-AltTable")
    alt_by_cid: Dict[str, Any] = {}
    for cid, _, _, _, _ in alt_cells:
        p0 = alt_pcur[f"NFALT_{cid}"]
        oks = [r["parsed"] for r in alt_recs if r["task_id"] == f"NFALT_{cid}" and r.get("ok") and r.get("parsed")]
        alt_by_cid[cid] = {
            "p0": round(p0, 2),
            "p_new": [round(float(x["new_price_usd"]), 2) for x in oks],
            "dp_log_pct": [0.0 if int(x["adjust_price"]) == 0 else round(100.0 * math.log(float(x["new_price_usd"]) / p0), 2) for x in oks],
        }

    # (c) deepseek-flash (LOW) on the same 6 core cells x 2 reps = 12
    sys_std = build_natural_system_prompt(DEFAULT_MENU_COST_USD, mode="fixed_expectation")
    fl_client = CachedGeminiClient(model="deepseek-flash", cache_name="natfree_6cell_deepseek-flash_low", timeout=300, max_retries=2)
    fl_cells = [
        ("f336_a0_g-005", 3.36, 0.0, -0.05, 0.0), ("f336_a0_g-009", 3.36, 0.0, -0.09, 0.0),
        ("f1000_a0_g-005", 10.0, 0.0, -0.05, 0.0), ("f1000_a+12_g-05", 10.0, 0.12, -0.05, 0.0),
        ("modB_plus5", 3.36, 0.0, 0.0, 5.0), ("modB_minus5", 3.36, 0.0, 0.0, -5.0),
    ]
    fl_items, fl_pcur = [], {}
    for cid, f12, a_v, g_v, cw in fl_cells:
        rp = g_v if abs(cw) > 1e-6 else g_v - a_v
        snap = FirmFinancialSnapshot(rp, a_v, 0.0, 1.0, 1.0, DEFAULT_MENU_COST_USD, cost_wedge_pct=cw, fixed_expected_inflation_12m_pct=f12)
        up = build_natural_user_prompt(snap, mode="fixed_expectation")
        fl_pcur[f"NFFL_{cid}"] = snap.current_price_usd
        val = make_free_fixed_validator(snap.current_price_usd)
        for r in range(2):
            fl_items.append((LLMRequest(f"NFFL_{cid}", sys_std, up, rep_idx=r, thinking_level="LOW"), val))
    fl_recs = _run_concurrent_with_validators(fl_client, fl_items, workers=workers, label="NatFree-FlashLOW")
    fl_by_cid: Dict[str, Any] = {}
    for cid, _, _, _, _ in fl_cells:
        p0 = fl_pcur[f"NFFL_{cid}"]
        oks = [r["parsed"] for r in fl_recs if r["task_id"] == f"NFFL_{cid}" and r.get("ok") and r.get("parsed")]
        fl_by_cid[cid] = {
            "p_new": [round(float(x["new_price_usd"]), 2) for x in oks],
            "dp_log_pct": [0.0 if int(x["adjust_price"]) == 0 else round(100.0 * math.log(float(x["new_price_usd"]) / p0), 2) for x in oks],
        }

    OUT_EXPLORE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_EXPLORE_DIR / f"natfree_followup_and_ablations_{tag}.json"
    tot_cost = round(fu_client.stats["est_cost_usd"] + alt_client.stats["est_cost_usd"] + fl_client.stats["est_cost_usd"], 4)
    out = {
        "meta": {"timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "total_cost_usd": tot_cost, "elapsed_s": round(time.perf_counter() - t0, 1)},
        "followup_a3": {
            "comprehension_fee_2117_acc": round(fee_ok / max(1, n_fu_ok), 4),
            "comprehension_sales_1000_acc": round(sales_ok / max(1, n_fu_ok), 4),
            "by_scenario": fu_summary,
        },
        "alt_demand_table_robustness": alt_by_cid,
        "flash_low_natfree_6cell": fl_by_cid,
    }
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n[natfree-ablations DONE] A.3 comprehension: fee={out['followup_a3']['comprehension_fee_2117_acc']*100:.1f}%, "
        f"sales={out['followup_a3']['comprehension_sales_1000_acc']*100:.1f}% | Flash LOW: {fl_by_cid} | "
        f"cost=${tot_cost:.4f} -> {out_path}",
        flush=True,
    )
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="MenuLLM DeepSeek Natural-Briefing Stage 2/3 Anomalies & Policies")
    ap.add_argument(
        "--mode",
        choices=["model-d-cgk", "c2-preannounced", "online-irf-12m", "disinf-24m", "common-cost-ge", "followup-and-ablations"],
        required=True,
    )
    ap.add_argument("--model", type=str, default="deepseek-v4-pro")
    ap.add_argument("--thinking-level", type=str, default="LOW", choices=["LOW", "MEDIUM", "HIGH"])
    ap.add_argument("--workers", type=int, default=60)
    ap.add_argument("--v2-clean", action="store_true")
    args = ap.parse_args()

    if args.mode == "model-d-cgk":
        run_model_d_cgk(args.model, args.thinking_level, workers=args.workers)
    elif args.mode == "c2-preannounced":
        run_c2_preannounced(args.model, args.thinking_level, workers=args.workers, v2_clean=args.v2_clean)
    elif args.mode == "online-irf-12m":
        run_online_irf_12m(args.model, args.thinking_level, v2_clean=args.v2_clean)
    elif args.mode == "disinf-24m":
        run_disinf_24m(args.model, args.thinking_level, v2_clean=args.v2_clean)
    elif args.mode == "common-cost-ge":
        run_common_cost_ge(args.model, args.thinking_level, workers=args.workers, v2_clean=args.v2_clean)
    elif args.mode == "followup-and-ablations":
        run_followup_and_ablations(args.model, args.thinking_level, workers=args.workers)


if __name__ == "__main__":
    main()
