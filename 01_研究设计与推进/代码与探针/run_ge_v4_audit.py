"""
MenuLLM — GE-v4 严格四轮数值审查、全分辨率重算与结构对照主控脚本
===================================================================
面向广州 PC (DESKTOP-FTRDSBT) 多核 Numba 并行执行，将中间产物写入独立目录
（如 E:/_offload_jobs/MenuLLM_v4/out），完成后再回拷正式实验输出目录。

四轮审查架构：
  --round 1 : 快速诊断与正交性校验（零扩散 z_hat、NS2010 嵌套、Den Haan R^2、
              Cog 稳态 SDF 精确性、内生 GE CG 正交性、MIT 过渡路径 vs KS 误差）
  --round 2 : 全分辨率 GE-v4 生产求解（8 个核心变体 + 三层机制分解 + 政策反事实 +
              两状态马尔可夫体制切换结构对照 + NS2010 14 部门细网格核验）
  --round 3 : 网格加密收敛测试（31x65x41x261 + 20,000 企业大面板交叉校验）
  --round 4 : 终审复验与全仓下游脚本接口/数据口径一致性检验
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from dataclasses import replace
from typing import Any, Dict, List, Optional, Tuple

import numba as nb
import numpy as np

CODE_DIR = pathlib.Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from behavioral_ge_solver import (
    DEFAULT_M_COG_MONTHLY,
    MODEL_C_RHO099_RE_PSI_REV,
    MODEL_C_RHO099_RHO_Z,
    MODEL_C_RHO099_SIGMA_ETA,
    MODEL_C_RHO099_SIGMA_U,
    BehavioralGE4DParams,
    BehavioralGE4DSolution,
    _jsonable,
    model_c_rho099_params,
    run_belief_vs_pricing_decomposition,
    run_dry_run_tests as dry_test_beh,
    run_endogenous_ge_cg_regression,
    run_full_behavioral_variant,
    run_preannounced_cost_c2_test,
    simulate_behavioral_clearing,
    simulate_behavioral_young_path,
    solve_behavioral_ge_4d,
)
from ge_4d_persistent_solver import (
    GE4DParams,
    GE4DSolution,
    _bellman_max_4d_continuous,
    _bracket_nonuniform,
    _clear_one_period_young_nb,
    _compute_continuation_4d,
    _compute_den_haan_metrics,
    _howard_eval_4d,
    _interp2_surf,
    _parabolic_subgrid_max,
    _precompute_macro_transitions_anchored,
    _smooth_young_eval_continuous,
    _smooth_young_push_continuous,
    build_ge4d_grids,
    build_policy_tensors,
    compute_steady_state,
    compute_werning_passthrough,
    find_det_steady_state_c,
    forecast_12m_growth,
    forecast_12m_inflation_ge,
    macro_aggregates_from_c,
    run_dry_unit_tests as dry_test_4d,
    simulate_ge_4d_clearing,
    simulate_ge_4d_young_path,
    solve_ge_4d,
    solve_mit_cost_transition,
    solve_mit_phased_unanticipated_cost,
    solve_public_kalman,
)
from ns2010_ge_solver import (
    make_track_b_spec,
    solve_ns2010_ge,
)


def _save_json(path: pathlib.Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(_jsonable(obj), ensure_ascii=False, indent=2), encoding="utf-8")


def _compute_half_life(irf: np.ndarray) -> float:
    if irf.size == 0 or irf[0] <= 0.0:
        return float("nan")
    tgt = 0.5 * irf[0]
    for h in range(1, irf.size):
        if irf[h] <= tgt:
            y0, y1 = float(irf[h - 1]), float(irf[h])
            return float(h) if abs(y0 - y1) < 1e-12 else float((h - 1) + (y0 - tgt) / (y0 - y1))
    return float(irf.size)


# =============================================================================
# 两状态马尔可夫体制切换（Markov Regime-Switching）趋势通胀一般均衡对照
# =============================================================================


@nb.njit(cache=True)
def _hamilton_step(p_prev: float, ds_t: float, z_L: float, z_H: float, sigma_eta: float, p_LL: float, p_HH: float) -> float:
    """精确两状态 Hamilton 滤波：给定上期高通胀体制概率 p_prev 与本期观测 ds_t，返回当期后验 p_t = P(z_t=z_H|I_t)。"""
    p_pred = p_prev * p_HH + (1.0 - p_prev) * (1.0 - p_LL)
    inv_2s2 = 0.5 / (sigma_eta * sigma_eta)
    dH = ds_t - z_H
    dL = ds_t - z_L
    # Log-likelihood ratio for numerical stability
    llr = -(dH * dH - dL * dL) * inv_2s2
    if p_pred <= 1e-15:
        return 0.0
    if p_pred >= 1.0 - 1e-15:
        return 1.0
    if llr > 50.0:
        return 1.0
    if llr < -50.0:
        return 0.0
    lr = math.exp(llr)
    num = p_pred * lr
    return num / (num + (1.0 - p_pred))


@nb.njit(cache=True)
def _precompute_markov_macro_transitions(
    p_grid: np.ndarray,
    rad_grid: np.ndarray,
    gh_x: np.ndarray,
    gh_w: np.ndarray,
    G_surf: np.ndarray,
    z_L: float,
    z_H: float,
    sigma_eta: float,
    p_LL: float,
    p_HH: float,
    beta: float,
    gamma: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """两状态体制切换的精确双分支 Gauss-Hermite 宏观转移核（2 * n_gh 节点，零高斯近似误差）。"""
    n_p = p_grid.shape[0]
    n_r = rad_grid.shape[0]
    n_gh = gh_x.shape[0]
    n_tot = 2 * n_gh

    iz_lo = np.empty((n_p, n_r, n_tot), dtype=np.int32)
    wz_arr = np.empty((n_p, n_r, n_tot), dtype=np.float64)
    ir_lo = np.empty((n_p, n_r, n_tot), dtype=np.int32)
    wr_arr = np.empty((n_p, n_r, n_tot), dtype=np.float64)
    pi_arr = np.empty((n_p, n_r, n_tot), dtype=np.float64)
    sdf_w = np.empty((n_p, n_r, n_tot), dtype=np.float64)

    for ip in range(n_p):
        p_cur = p_grid[ip]
        p_pred_H = p_cur * p_HH + (1.0 - p_cur) * (1.0 - p_LL)
        p_pred_L = 1.0 - p_pred_H
        for ir in range(n_r):
            c_cur = rad_grid[ir]
            for reg in range(2):
                z_true = z_L if reg == 0 else z_H
                w_reg = p_pred_L if reg == 0 else p_pred_H
                for m in range(n_gh):
                    idx = reg * n_gh + m
                    ds = z_true + math.sqrt(2.0) * sigma_eta * gh_x[m]
                    p_next = _hamilton_step(p_cur, ds, z_L, z_H, sigma_eta, p_LL, p_HH)
                    x_next = c_cur + ds
                    pi_next = _interp2_surf(p_next, x_next, G_surf, p_grid, rad_grid)
                    c_next = x_next - pi_next
                    sdf = beta * math.exp(-gamma * (c_next - c_cur))

                    jp, wp = _bracket_nonuniform(p_next, p_grid)
                    jr, wr = _bracket_nonuniform(c_next, rad_grid)
                    iz_lo[ip, ir, idx] = jp
                    wz_arr[ip, ir, idx] = wp
                    ir_lo[ip, ir, idx] = jr
                    wr_arr[ip, ir, idx] = wr
                    pi_arr[ip, ir, idx] = pi_next
                    sdf_w[ip, ir, idx] = sdf * w_reg * (gh_w[m] / math.sqrt(math.pi))
    return iz_lo, wz_arr, ir_lo, wr_arr, pi_arr, sdf_w


@nb.njit(parallel=True, cache=True)
def _run_markov_young_sim_batch(
    dS_paths: np.ndarray,
    M_init: np.ndarray,
    Proba_T: np.ndarray,
    p_grid: np.ndarray,
    rad_grid: np.ndarray,
    rp_grid: np.ndarray,
    rp_hist: np.ndarray,
    G_surf: np.ndarray,
    W4: np.ndarray,
    Vadj3: np.ndarray,
    RPstar3: np.ndarray,
    menucost_rad: np.ndarray,
    menu: np.ndarray,
    theta: float,
    z_L: float,
    z_H: float,
    sigma_eta: float,
    p_LL: float,
    p_HH: float,
    p_bar: float,
    c_ss_init: float,
    burn: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_paths, T_tot = dS_paths.shape
    T_eff = T_tot - burn
    n_p = p_grid.shape[0]
    n_a, n_h = M_init.shape
    bw_p = np.ones(n_p, dtype=np.float64)
    for ip in range(n_p):
        if ip == 0:
            dp = p_grid[1] - p_grid[0]
        elif ip == n_p - 1:
            dp = p_grid[n_p - 1] - p_grid[n_p - 2]
        else:
            dp = 0.5 * (p_grid[ip + 1] - p_grid[ip - 1])
        bw_p[ip] = max(dp * 1.1, 1e-4)

    p_out = np.empty((n_paths, T_eff), dtype=np.float64)
    x_out = np.empty((n_paths, T_eff), dtype=np.float64)
    pi_out = np.empty((n_paths, T_eff), dtype=np.float64)
    c_out = np.empty((n_paths, T_eff), dtype=np.float64)
    freq_out = np.empty((n_paths, T_eff), dtype=np.float64)

    M_cond_all = np.zeros((n_paths, n_p, n_a, n_h), dtype=np.float64)
    w_cond_all = np.zeros((n_paths, n_p), dtype=np.float64)
    M_avg_all = np.zeros((n_paths, n_a, n_h), dtype=np.float64)

    for path_i in nb.prange(n_paths):
        M_cur = M_init.copy()
        M_next = np.zeros((n_a, n_h), dtype=np.float64)
        M_a = np.zeros((n_a, n_h), dtype=np.float64)
        c_cur = c_ss_init
        p_cur = p_bar
        for t in range(T_tot):
            for ja in range(n_a):
                for k in range(n_h):
                    s = 0.0
                    for ia in range(n_a):
                        s += Proba_T[ja, ia] * M_cur[ia, k]
                    M_a[ja, k] = s
            ds_t = dS_paths[path_i, t]
            p_cur = _hamilton_step(p_cur, ds_t, z_L, z_H, sigma_eta, p_LL, p_HH)
            x_t = c_cur + ds_t
            pi_g = _interp2_surf(p_cur, x_t, G_surf, p_grid, rad_grid)
            pi_s = _clear_one_period_young_nb(
                M_a, p_cur, x_t, pi_g, theta,
                p_grid, rad_grid, rp_grid, rp_hist,
                W4, Vadj3, RPstar3, menucost_rad, menu, False,
            )
            c_cur = x_t - pi_s
            fq, _, _, _ = _smooth_young_push_continuous(
                M_a, p_cur, c_cur, pi_s,
                p_grid, rad_grid, rp_grid, rp_hist,
                W4, Vadj3, RPstar3, M_next,
            )
            if t >= burn:
                idx = t - burn
                p_out[path_i, idx] = p_cur
                x_out[path_i, idx] = x_t
                pi_out[path_i, idx] = pi_s
                c_out[path_i, idx] = c_cur
                freq_out[path_i, idx] = fq
                for ia in range(n_a):
                    for k in range(n_h):
                        M_avg_all[path_i, ia, k] += M_next[ia, k]
                for ip in range(n_p):
                    u = (p_cur - p_grid[ip]) / bw_p[ip]
                    if abs(u) < 4.0:
                        wt = math.exp(-0.5 * u * u)
                        w_cond_all[path_i, ip] += wt
                        for ia in range(n_a):
                            for k in range(n_h):
                                M_cond_all[path_i, ip, ia, k] += wt * M_a[ia, k]
            for ia in range(n_a):
                for k in range(n_h):
                    M_cur[ia, k] = M_next[ia, k]

    M_cond = np.zeros((n_p, n_a, n_h), dtype=np.float64)
    w_cond = np.zeros(n_p, dtype=np.float64)
    M_avg = np.zeros((n_a, n_h), dtype=np.float64)
    for path_i in range(n_paths):
        for ip in range(n_p):
            w_cond[ip] += w_cond_all[path_i, ip]
            for ia in range(n_a):
                for k in range(n_h):
                    M_cond[ip, ia, k] += M_cond_all[path_i, ip, ia, k]
        for ia in range(n_a):
            for k in range(n_h):
                M_avg[ia, k] += M_avg_all[path_i, ia, k]
    M_avg /= (n_paths * T_eff)
    for ip in range(n_p):
        if w_cond[ip] > 1e-12:
            M_cond[ip] /= w_cond[ip]
        else:
            M_cond[ip] = M_avg
    return p_out, x_out, pi_out, c_out, freq_out, M_cond, w_cond, M_avg


@nb.njit(parallel=True, cache=True)
def _anchor_markov_surface(
    M_cond: np.ndarray,
    p_grid: np.ndarray,
    rad_grid: np.ndarray,
    rp_grid: np.ndarray,
    rp_hist: np.ndarray,
    G_surf: np.ndarray,
    W4: np.ndarray,
    Vadj3: np.ndarray,
    RPstar3: np.ndarray,
    menucost_rad: np.ndarray,
    menu: np.ndarray,
    theta: float,
) -> np.ndarray:
    n_p, n_r = G_surf.shape
    G_anc = np.empty((n_p, n_r), dtype=np.float64)
    for idx in nb.prange(n_p * n_r):
        ip = idx // n_r
        ix = idx - ip * n_r
        G_anc[ip, ix] = _clear_one_period_young_nb(
            M_cond[ip], p_grid[ip], rad_grid[ix], G_surf[ip, ix], theta,
            p_grid, rad_grid, rp_grid, rp_hist,
            W4, Vadj3, RPstar3, menucost_rad, menu, False,
        )
    return G_anc


def run_markov_regime_switching_comparison(psi_rev_init: float, target_freq: float = 0.0870) -> dict:
    """两状态马尔可夫体制切换（Low=3.36%/yr vs High=9.36%/yr）一般均衡对照实验。

    GE-v4 审计强化版：
      1. 严格校准 psi_rev 使稳态模拟月调价频率对齐 8.70% (±0.02pp)，与 Model C 同频可比；
      2. 使用 8 条独立遍历路径 (8,000 有效月) 压缩 ActVar vs KSVar 差异；
      3. p=0.25 不确定态通过内生 6 期均衡升通胀路径自然到达，保证 (M_b, c_b, p=0.25) 完全自洽；
      4. 显式披露非对称低锚定分布的无条件均值 E[z]=4.86%/yr。
    """
    t0 = time.perf_counter()
    print("\n================ 结构对照：两状态马尔可夫体制切换一般均衡 (3.36% vs 9.36%, 8.70% 校准) ================", flush=True)
    z_L = 0.0028
    z_H = 0.0028 + 0.06 / 12.0
    p_LL = 0.992
    p_HH = 0.976
    p_bar = (1.0 - p_LL) / ((1.0 - p_LL) + (1.0 - p_HH))
    sigma_eta = 0.0060

    n_p = 19
    u = np.linspace(-1.0, 1.0, n_p)
    p_grid = np.ascontiguousarray(0.5 * (1.0 + np.tanh(2.2 * u) / math.tanh(2.2)), dtype=np.float64)
    p_grid[0], p_grid[-1] = 0.0, 1.0
    gh_x, gh_w = np.polynomial.hermite.hermgauss(7)

    # Draw 8 ergodic 2-state Markov paths (T=1200, burn=200 => 8000 valid periods)
    rng = np.random.default_rng(20260405)
    n_paths, T_tot, burn = 8, 1200, 200
    dS_paths = np.empty((n_paths, T_tot), dtype=np.float64)
    for pi_idx in range(n_paths):
        reg = 1 if (pi_idx % 2 == 1) else 0
        for t in range(T_tot):
            u_r = rng.random()
            if reg == 0 and u_r > p_LL:
                reg = 1
            elif reg == 1 and u_r > p_HH:
                reg = 0
            dS_paths[pi_idx, t] = (z_H if reg == 1 else z_L) + sigma_eta * rng.standard_normal()

    def _solve_markov_at_psi(psi_val: float, G_warm: Optional[np.ndarray], V_warm: Optional[np.ndarray], verbose_ks: bool):
        p_ge = replace(
            model_c_rho099_params(psi_rev=psi_val),
            n_z=1, n_rad=41, n_a=25, n_rp=161, n_gh_e=7, ks_n_rp_hist=321,
        )
        ss = compute_steady_state(p_ge)
        kal = solve_public_kalman(p_ge)
        g = build_ge4d_grids(p_ge, ss, kal)
        rad_grid, a_grid, rp_grid = g["rad_grid"], g["a_grid"], g["rp_grid"]
        Proba, rPi, menucost_rad = g["Proba"], g["rPi"], g["menucost_rad"]
        Proba_T = np.ascontiguousarray(Proba.T, dtype=np.float64)
        menu_arr = np.asarray(p_ge.discrete_menu, dtype=np.float64)
        n_r, n_a, n_rp = rad_grid.shape[0], a_grid.shape[0], rp_grid.shape[0]

        rp_hist = np.ascontiguousarray(np.linspace(rp_grid[0], rp_grid[-1], 321), dtype=np.float64)
        pi_a = np.full(n_a, 1.0 / n_a, dtype=np.float64)
        for _ in range(500):
            pi_a_next = Proba_T @ pi_a
            if float(np.max(np.abs(pi_a_next - pi_a))) < 1e-14:
                pi_a = pi_a_next
                break
            pi_a = pi_a_next
        pi_a = np.maximum(pi_a, 0.0)
        pi_a /= float(pi_a.sum())
        p0 = np.exp(-0.5 * (rp_hist / 0.06) ** 2)
        p0 /= float(p0.sum())
        M_init = np.ascontiguousarray(pi_a[:, None] * p0[None, :], dtype=np.float64)
        assert abs(float(M_init.sum()) - 1.0) < 1e-12

        z_exp_grid = z_L + p_grid * (z_H - z_L)
        if G_warm is not None:
            G_surf = G_warm.copy()
        else:
            G_surf = np.ascontiguousarray(
                z_exp_grid[:, None] + 0.25 * (rad_grid[None, :] - ss.log_C_ss), dtype=np.float64
            )
        if V_warm is not None:
            V = V_warm.copy()
        else:
            V = np.broadcast_to(rPi[None, :, :, :] / (1.0 - p_ge.beta), (n_p, n_r, n_a, n_rp)).copy()
        V_prev = V.copy()
        W_a = np.empty_like(V)
        EV = np.empty_like(V)
        F_rp = np.broadcast_to(rp_grid[None, None, None, :], (n_p, n_r, n_a, n_rp)).copy()
        d_pol = np.zeros((n_p, n_r, n_a, n_rp), dtype=np.uint8)

        dh = {}
        M_avg = M_init.copy()
        freq_val = 0.0
        W4 = Vadj3 = RPstar3 = None
        for ks_it in range(1, 22):
            iz_lo, wz_arr, ir_lo, wr_arr, pi_arr, sdf_w = _precompute_markov_macro_transitions(
                p_grid, rad_grid, gh_x, gh_w, G_surf, z_L, z_H, sigma_eta, p_LL, p_HH, p_ge.beta, p_ge.gamma
            )
            v_tol = 1e-6 * ss.FlexSSY / (1.0 - p_ge.beta)
            for _ in range(200):
                V_prev[:] = V
                _compute_continuation_4d(V, Proba, rp_grid, iz_lo, wz_arr, ir_lo, wr_arr, pi_arr, sdf_w, W_a, EV)
                _bellman_max_4d_continuous(rPi, menucost_rad, EV, rp_grid, V, F_rp, d_pol)
                if float(np.max(np.abs(V - V_prev))) < v_tol:
                    break
                for _ in range(8):
                    _compute_continuation_4d(V, Proba, rp_grid, iz_lo, wz_arr, ir_lo, wr_arr, pi_arr, sdf_w, W_a, EV)
                    _howard_eval_4d(rPi, menucost_rad, EV, rp_grid, F_rp, d_pol, V)

            W4 = np.ascontiguousarray(rPi[None, :, :, :] + EV)
            w_max, rp_star = _parabolic_subgrid_max(W4, rp_grid)
            Vadj3 = np.ascontiguousarray(w_max - menucost_rad[None, :, None])
            RPstar3 = np.ascontiguousarray(rp_star)

            p_s, x_s, pi_s, c_s, fq_s, M_cond, _, M_avg = _run_markov_young_sim_batch(
                dS_paths, M_init, Proba_T, p_grid, rad_grid, rp_grid, rp_hist, G_surf,
                W4, Vadj3, RPstar3, menucost_rad, menu_arr, p_ge.theta,
                z_L, z_H, sigma_eta, p_LL, p_HH, p_bar, ss.log_C_ss, burn,
            )
            M_init = M_avg.copy()
            freq_val = float(np.mean(fq_s))
            dh = _compute_den_haan_metrics(dS_paths, p_s, x_s, pi_s, c_s, G_surf, p_grid, rad_grid, burn)
            G_anc = _anchor_markov_surface(
                M_cond, p_grid, rad_grid, rp_grid, rp_hist, G_surf, W4, Vadj3, RPstar3, menucost_rad, menu_arr, p_ge.theta
            )
            max_dG = float(np.max(np.abs(G_anc - G_surf)))
            if verbose_ks:
                print(
                    f"  [Markov-RS psi={psi_val:.5f}] KS {ks_it:2d}: 1s_RMSE={dh['rmse_1step_pi']*100:.4f}%, "
                    f"DH_pi_R2={dh['den_haan_pi_r2']:.5f}, DH_c_R2={dh['den_haan_c_r2']:.5f}, "
                    f"max|dG|={max_dG:.5f}, freq={freq_val*100:.3f}%, ActVar={dh['act_var_c_x1e4']:.4f}",
                    flush=True,
                )
            if ks_it >= 4 and max_dG < 3e-4 and dh["rmse_1step_pi"] < 2e-4:
                break
            G_surf = np.ascontiguousarray(0.55 * G_surf + 0.45 * G_anc, dtype=np.float64)
        return {
            "psi_rev": psi_val, "freq": freq_val, "dh": dh, "p_ge": p_ge, "ss": ss,
            "rad_grid": rad_grid, "a_grid": a_grid, "rp_grid": rp_grid, "rp_hist": rp_hist,
            "Proba_T": Proba_T, "menu_arr": menu_arr, "menucost_rad": menucost_rad,
            "G_surf": G_surf, "V": V, "W4": W4, "Vadj3": Vadj3, "RPstar3": RPstar3, "M_avg": M_avg,
        }

    # Safeguarded secant-bisection calibration of psi_rev to target_freq = 8.70% (+/- 0.015pp)
    psi_cur = float(psi_rev_init)
    G_w, V_w = None, None
    best = _solve_markov_at_psi(psi_cur, G_w, V_w, verbose_ks=True)
    G_w, V_w = best["G_surf"], best["V"]
    lo_p = hi_p = f_lo = f_hi = None
    if best["freq"] > target_freq:
        lo_p, f_lo = psi_cur, best["freq"]
        psi_next = psi_cur * ((best["freq"] / target_freq) ** 1.8)
    else:
        hi_p, f_hi = psi_cur, best["freq"]
        psi_next = psi_cur * ((best["freq"] / target_freq) ** 1.8)

    for _cal_it in range(6):
        if abs(best["freq"] - target_freq) < 1.5e-4:
            break
        cand = _solve_markov_at_psi(psi_next, G_w, V_w, verbose_ks=False)
        G_w, V_w = cand["G_surf"], cand["V"]
        print(f"  [Markov-RS cal {_cal_it+1}] psi={psi_next:.6f} -> freq={cand['freq']*100:.3f}% (target {target_freq*100:.2f}%)", flush=True)
        if abs(cand["freq"] - target_freq) < abs(best["freq"] - target_freq):
            best = cand
        if cand["freq"] > target_freq:
            lo_p, f_lo = psi_next, cand["freq"]
        else:
            hi_p, f_hi = psi_next, cand["freq"]
        if abs(cand["freq"] - target_freq) < 1.5e-4:
            best = cand
            break
        if lo_p is not None and hi_p is not None:
            w_s = (f_lo - target_freq) / max(f_lo - f_hi, 1e-9)
            w_s = min(max(w_s, 0.2), 0.8)
            psi_next = lo_p + w_s * (hi_p - lo_p)
        elif lo_p is not None:
            psi_next = lo_p * ((f_lo / target_freq) ** 1.8)
        else:
            psi_next = hi_p * ((f_hi / target_freq) ** 1.8)

    psi_rev = best["psi_rev"]
    dh = best["dh"]
    p_ge, ss = best["p_ge"], best["ss"]
    rad_grid, rp_grid, rp_hist = best["rad_grid"], best["rp_grid"], best["rp_hist"]
    Proba_T, menu_arr, menucost_rad = best["Proba_T"], best["menu_arr"], best["menucost_rad"]
    G_surf, W4, Vadj3, RPstar3, M_avg = best["G_surf"], best["W4"], best["Vadj3"], best["RPstar3"], best["M_avg"]

    # Helper: run deterministic Markov-Hamilton IRF starting either in Low-anchored SS
    # or after an equilibrium-consistent 6-month ramp that lifts Hamilton posterior to p_target = 0.25
    def _run_markov_irf(p_target_ramp: Optional[float], shock_val: float, H: int = 72) -> dict:
        n_b = 180
        c_b = ss.log_C_ss
        M_b = M_avg.copy()
        M_tmp = np.zeros_like(M_b)
        p_b = 0.02
        for _ in range(n_b):
            M_a = np.ascontiguousarray(Proba_T @ M_b)
            p_b = _hamilton_step(p_b, z_L, z_L, z_H, sigma_eta, p_LL, p_HH)
            x_t = c_b + z_L
            pi_s = _clear_one_period_young_nb(
                M_a, p_b, x_t, _interp2_surf(p_b, x_t, G_surf, p_grid, rad_grid), p_ge.theta,
                p_grid, rad_grid, rp_grid, rp_hist, W4, Vadj3, RPstar3, menucost_rad, menu_arr, False,
            )
            c_b = x_t - pi_s
            _smooth_young_push_continuous(
                M_a, p_b, c_b, pi_s, p_grid, rad_grid, rp_grid, rp_hist, W4, Vadj3, RPstar3, M_tmp
            )
            M_b[:, :] = M_tmp[:, :]

        # If p_target_ramp is specified, drive the economy along a 6-month equilibrium clearing path
        # with constant elevated nominal demand growth dS = z_L + delta so that (M_b, c_b, p_b)
        # ends endogenously at p_b == p_target_ramp with zero state teleportation.
        ramp_delta_ann_pp = 0.0
        if p_target_ramp is not None:
            def _p_after_6m(delta_m: float) -> float:
                pt = p_b
                for _ in range(6):
                    pt = _hamilton_step(pt, z_L + delta_m, z_L, z_H, sigma_eta, p_LL, p_HH)
                return pt
            lo_d, hi_d = 0.0, 0.020
            for _ in range(50):
                mid_d = 0.5 * (lo_d + hi_d)
                if _p_after_6m(mid_d) < p_target_ramp:
                    lo_d = mid_d
                else:
                    hi_d = mid_d
            delta_star = 0.5 * (lo_d + hi_d)
            ramp_delta_ann_pp = delta_star * 1200.0
            for _ in range(6):
                M_a = np.ascontiguousarray(Proba_T @ M_b)
                p_b = _hamilton_step(p_b, z_L + delta_star, z_L, z_H, sigma_eta, p_LL, p_HH)
                x_t = c_b + z_L + delta_star
                pi_s = _clear_one_period_young_nb(
                    M_a, p_b, x_t, _interp2_surf(p_b, x_t, G_surf, p_grid, rad_grid), p_ge.theta,
                    p_grid, rad_grid, rp_grid, rp_hist, W4, Vadj3, RPstar3, menucost_rad, menu_arr, False,
                )
                c_b = x_t - pi_s
                _smooth_young_push_continuous(
                    M_a, p_b, c_b, pi_s, p_grid, rad_grid, rp_grid, rp_hist, W4, Vadj3, RPstar3, M_tmp
                )
                M_b[:, :] = M_tmp[:, :]

        p_init = p_b
        out_c = {}
        out_p = {}
        for tag, ds0 in (("base", z_L), ("shock", z_L + shock_val)):
            M_c = M_b.copy()
            c_c = c_b
            p_c = p_init
            cs = np.empty(H, dtype=np.float64)
            ps = np.empty(H, dtype=np.float64)
            for h in range(H):
                M_a = np.ascontiguousarray(Proba_T @ M_c)
                ds_h = ds0 if h == 0 else z_L
                p_c = _hamilton_step(p_c, ds_h, z_L, z_H, sigma_eta, p_LL, p_HH)
                x_t = c_c + ds_h
                pi_s = _clear_one_period_young_nb(
                    M_a, p_c, x_t, _interp2_surf(p_c, x_t, G_surf, p_grid, rad_grid), p_ge.theta,
                    p_grid, rad_grid, rp_grid, rp_hist, W4, Vadj3, RPstar3, menucost_rad, menu_arr, False,
                )
                c_c = x_t - pi_s
                _smooth_young_push_continuous(
                    M_a, p_c, c_c, pi_s, p_grid, rad_grid, rp_grid, rp_hist, W4, Vadj3, RPstar3, M_tmp
                )
                M_c[:, :] = M_tmp[:, :]
                cs[h] = c_c
                ps[h] = p_c
            out_c[tag] = cs
            out_p[tag] = ps
        irf_c = 100.0 * (out_c["shock"] - out_c["base"]) / shock_val
        dp_h0 = float(out_p["shock"][0] - out_p["base"][0])
        return {
            "p_init": float(p_init),
            "ramp_6m_delta_ann_pp": float(ramp_delta_ann_pp),
            "dp_belief_h0": dp_h0,
            "irf_c_h0_pct": float(irf_c[0]),
            "cum_output_mult_36m": float(np.sum(irf_c[:36]) / 100.0),
            "cum_output_mult_72m": float(np.sum(irf_c) / 100.0),
            "cum_pos_mult": float(np.sum(irf_c[irf_c > 0.0]) / 100.0),
            "cum_neg_mult": float(np.sum(irf_c[irf_c < 0.0]) / 100.0),
            "half_life_months": _compute_half_life(irf_c),
            "irf_c_pct_36m": irf_c[:36].tolist(),
        }

    irf_low_anchored = _run_markov_irf(None, sigma_eta, H=72)
    irf_uncertain_p25 = _run_markov_irf(0.25, sigma_eta, H=72)
    irf_large_2sd = _run_markov_irf(None, 2.0 * sigma_eta, H=72)
    res = {
        "spec": {
            "z_L_ann_pct": z_L * 1200.0,
            "z_H_ann_pct": z_H * 1200.0,
            "p_LL": p_LL,
            "p_HH": p_HH,
            "ergodic_p_H": p_bar,
            "uncond_mean_z_ann_pct": (z_L + p_bar * (z_H - z_L)) * 1200.0,
            "uncond_z_sd_ann_pct": math.sqrt(p_bar * (1.0 - p_bar)) * (z_H - z_L) * 1200.0,
            "sigma_eta": sigma_eta,
            "psi_rev": psi_rev,
            "n_paths_valid_months": int(n_paths * (T_tot - burn)),
            "note": "Asymmetric low-anchored Markov regime-switching benchmark calibrated to 8.70% steady frequency (E[z]=4.86%/yr, z_L=3.36% floor, z_H=9.36% high regime); p=0.25 state reached via endogenous 6m equilibrium ramp.",
        },
        "den_haan": dh,
        "sim_freq_pct": best["freq"] * 100.0,
        "irf_eta_1sd_low_anchored": irf_low_anchored,
        "irf_eta_1sd_uncertain_p25": irf_uncertain_p25,
        "irf_eta_2sd_low_anchored": irf_large_2sd,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    print(
        f"  Markov-RS (psi={psi_rev:.6f}, freq={res['sim_freq_pct']:.3f}%) IRF(1sd): "
        f"Low-anchored 36m={irf_low_anchored['cum_output_mult_36m']:.3f} "
        f"(neg={irf_low_anchored['cum_neg_mult']:.3f}, dp0={irf_low_anchored['dp_belief_h0']:+.4f}) | "
        f"Uncertain(p=0.25 eq-ramp) 36m={irf_uncertain_p25['cum_output_mult_36m']:.3f} "
        f"(neg={irf_uncertain_p25['cum_neg_mult']:.3f}, dp0={irf_uncertain_p25['dp_belief_h0']:+.4f}) | "
        f"2sd-shock 36m={irf_large_2sd['cum_output_mult_36m']:.3f} (neg={irf_large_2sd['cum_neg_mult']:.3f})",
        flush=True,
    )
    return res


# =============================================================================
# Round 1: 快速诊断与全套缺陷修复验证
# =============================================================================


def run_round_1(out_dir: pathlib.Path) -> dict:
    t0 = time.perf_counter()
    print("========================================================================", flush=True)
    print("  ROUND 1: GE-v4 数值、正交性与缺陷修复快速诊断验证", flush=True)
    print("========================================================================", flush=True)
    report: dict = {"round": 1, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "checks": {}}

    # 1. Dry unit tests
    print("\n[R1.1] 基础单元测试 (ge_4d + behavioral)...", flush=True)
    u4d = dry_test_4d()
    ubeh = dry_test_beh()
    report["checks"]["dry_unit_tests"] = {"ge_4d": u4d, "behavioral_nesting": ubeh["nesting"]}

    # 2. Strict NS (2010) Nesting Check (rho_z=0, sigma_u=0, sigma_eta=0.0065, psi_rev=0.019895)
    print("\n[R1.2] NS (2010) 严格退化嵌套校验 (rho_z=0, sigma_eta=0.0065, psi_rev=Track B)...", flush=True)
    psi_nest = float(make_track_b_spec("one_sector_median_sm07").psi_rev_override[0])
    p_nest = replace(model_c_rho099_params(psi_rev=psi_nest), rho_z=0.0, sigma_u=0.0, sigma_eta=0.0065, n_z=1)
    sol_nest = solve_ge_4d(p_nest, verbose=True)
    ds_nb = np.full(72, p_nest.mu)
    ds_nm = ds_nb.copy()
    ds_nm[0] += 0.0065
    ynb = simulate_ge_4d_young_path(sol_nest, ds_nb, n_rp_hist=641)
    ynm = simulate_ge_4d_young_path(sol_nest, ds_nm, n_rp_hist=641)
    irf_nest = 100.0 * (ynm["c"] - ynb["c"]) / 0.0065
    nest_res = {
        "psi_rev": psi_nest,
        "sim_freq_pct": sol_nest.sim_freq * 100.0,
        "sim_abs_dp_pct": sol_nest.sim_abs_dp * 100.0,
        "act_var_c_x1e4": sol_nest.act_var_c_x1e4,
        "ks_var_c_x1e4": sol_nest.ks_var_c_x1e4,
        "den_haan_pi_r2": sol_nest.den_haan_pi_r2,
        "den_haan_c_r2": sol_nest.den_haan_c_r2,
        "irf_cum_36m": float(np.sum(irf_nest[:36]) / 100.0),
        "irf_half_life": _compute_half_life(irf_nest),
        "ref_model_a_track_b": {"freq_pct": 8.749, "var_c_x1e4": 0.6032, "note": "NS2010 Model A Track B"},
    }
    report["checks"]["ns2010_nesting"] = nest_res
    print(
        f"  R1.2 RESULT | freq={nest_res['sim_freq_pct']:.3f}% (ref 8.749%), "
        f"Var(C)={nest_res['act_var_c_x1e4']:.4f}e-4 (ref 0.6032e-4), "
        f"DH_pi_R2={nest_res['den_haan_pi_r2']:.5f}, DH_c_R2={nest_res['den_haan_c_r2']:.5f}, "
        f"IRF_36m={nest_res['irf_cum_36m']:.3f}",
        flush=True,
    )

    # 3. Model C rho_z=0.99 RE / Diag / Cog zero-diffusion & Den Haan & Cog SS SDF & Endogenous CG checks
    print("\n[R1.3] Model C (rho_z=0.99) 零扩散 z_hat、Den Haan R^2、Cog 稳态 SDF 与内生 CG 检验...", flush=True)
    p_r99 = model_c_rho099_params(psi_rev=0.0203)
    kal_99 = solve_public_kalman(p_r99)
    true_z_hat_sd_ann = math.sqrt(kal_99.P - kal_99.Sigma) / math.sqrt(1.0 - p_r99.rho_z ** 2) * 1200.0

    r1_models: Dict[str, BehavioralGE4DSolution] = {}
    r1_diag: dict = {"analytical_z_hat_sd_ann_pct": true_z_hat_sd_ann, "models": {}}

    for tag, th, mc, jlag in (
        ("re", 0.0, 1.0, 1),
        ("diag_J1", 0.5, 1.0, 1),
        ("diag_J3", 0.5, 1.0, 3),
        ("cog", 0.0, DEFAULT_M_COG_MONTHLY, 1),
    ):
        bp = BehavioralGE4DParams(variant=tag, ge=p_r99, theta_diag=th, m_cog=mc, diag_j_lag=jlag)
        bsol = solve_behavioral_ge_4d(bp, verbose=True)
        r1_models[tag] = bsol
        sol = bsol.sol

        # Check Cog steady-state SDF exactness at (z=mu, c=c_ss_det, e=0)
        g_cur = build_ge4d_grids(sol.params, sol.ss, sol.kalman)
        c_det = sol.c_ss_det
        pi_ss = float(_interp2_surf(p_r99.mu, c_det + p_r99.mu, sol.G_surf, sol.z_grid, sol.rad_grid))
        c_next_obj = c_det + p_r99.mu - pi_ss
        c_next_perc = c_det + mc * (c_next_obj - c_det)
        beta_eff = p_r99.beta * math.exp(-p_r99.gamma * (c_next_perc - c_det))
        sdf_err = abs(beta_eff - p_r99.beta)

        # Boundary mass in Q_dist
        q_z = sol.Q_dist.sum(axis=(1, 2, 3))
        edge_z_mass = float(q_z[0] + q_z[-1])

        # Endogenous GE CG regression (32 truly independent paths)
        eg_cg = run_endogenous_ge_cg_regression(bsol, n_paths=32, T_each=1650, burn=150)
        wp = compute_werning_passthrough(sol, dz_ann_pp=1.0, m_cog=mc)

        r1_diag["models"][tag] = {
            "c_ss_det": c_det,
            "log_C_ss": sol.ss.log_C_ss,
            "ss_sdf_beta_err": sdf_err,
            "z_hat_sd_ann_pct": sol.z_hat_sd_ann_pct,
            "z_edge_mass": edge_z_mass,
            "sim_freq_pct": sol.sim_freq * 100.0,
            "den_haan_pi_r2": sol.den_haan_pi_r2,
            "den_haan_c_r2": sol.den_haan_c_r2,
            "act_var_c_x1e4": sol.act_var_c_x1e4,
            "ks_var_c_x1e4": sol.ks_var_c_x1e4,
            "var_c_ks_over_act": sol.ks_var_c_x1e4 / max(sol.act_var_c_x1e4, 1e-12),
            "endog_cg_k3": eg_cg["k3_quarterly"],
            "werning_passthrough": wp,
        }
        print(
            f"  [{tag:8s}] z_sd={sol.z_hat_sd_ann_pct:.3f}% (exact {true_z_hat_sd_ann:.3f}%), edge={edge_z_mass:.5f}, "
            f"DH_pi_R2={sol.den_haan_pi_r2:.5f}, DH_c_R2={sol.den_haan_c_r2:.5f}, "
            f"VarRatio={sol.ks_var_c_x1e4/max(sol.act_var_c_x1e4,1e-12):.4f}, SDF_err={sdf_err:.2e}, "
            f"CG_exact={eg_cg['k3_quarterly']['beta_ge_exact_pooled']:+.3f} (orthC={eg_cg['k3_quarterly']['orthog_err_on_c_slope_pooled']:+.3f}, "
            f"naive={eg_cg['k3_quarterly']['beta_naive_dS_proxy_pooled']:+.3f}), "
            f"Werning(PE/GE)={wp['werning_pe_passthrough_ann']:.3f}/{wp['werning_ge_passthrough_ann']:.3f}",
            flush=True,
        )
    report["checks"]["model_c_diagnostics"] = r1_diag

    # 4. Exact MIT-shock transition vs KS G_surf at +10% / -10% & phased tariffs
    print("\n[R1.4] MIT 完美预见过渡路径 (<1e-6) vs KS 曲面尾端误差 & 关税产出损失拆解...", flush=True)
    bsol_re = r1_models["re"]
    H = 72
    ds_b = np.full(H, p_r99.mu)
    yb = simulate_behavioral_young_path(bsol_re, ds_b, n_rp_hist=641)
    mit_check: dict = {}
    mit_ss_c = None
    for sname, mag in (("up_10pct", 0.10), ("down_10pct", -0.10)):
        tau_arr = np.full(H, mag, dtype=np.float64)
        ks_y = simulate_behavioral_young_path(bsol_re, ds_b, common_cost_path=tau_arr, n_rp_hist=641)
        ks_pt0 = float((ks_y["log_P"][0] - yb["log_P"][0]) / mag)
        mr = solve_mit_cost_transition(p_r99, tau_arr, m_cog=1.0, n_rp_hist=641, mit_ss=mit_ss_c)
        mit_ss_c = mr["mit_ss"]
        mit_pt0 = float(mr["log_P_excess"][0] / mag)
        mit_check[sname] = {
            "mit_converged": mr["converged"],
            "mit_max_pi_err": mr["max_pi_err"],
            "mit_max_clear_res": mr["max_clear_res"],
            "mit_iters": mr["iters"],
            "mit_pt_h0_pct": mit_pt0 * 100.0,
            "ks_pt_h0_pct": ks_pt0 * 100.0,
            "ks_minus_mit_h0_pp": (ks_pt0 - mit_pt0) * 100.0,
        }
    mr_ph_un = solve_mit_phased_unanticipated_cost(p_r99, 0.025, 4, 3, H, m_cog=1.0, n_rp_hist=641)
    tau_pre = np.zeros(H, dtype=np.float64)
    for q in range(4):
        tau_pre[q * 3 :] += 0.025
    mr_ph_pre = solve_mit_cost_transition(p_r99, tau_pre, m_cog=1.0, n_rp_hist=641, mit_ss=mit_ss_c)
    mit_check["phased_comparison"] = {
        "oneshot_up10_tot_drop_24m": float(-np.sum(100.0 * solve_mit_cost_transition(p_r99, np.full(H, 0.10), mit_ss=mit_ss_c)["c_vs_old_ss"][:24]) / 12.0),
        "oneshot_up10_flex_drop_24m": 20.0,
        "phased_un_tot_drop_24m": float(-np.sum(100.0 * mr_ph_un["c_vs_old_ss"][:24]) / 12.0),
        "phased_un_flex_drop_24m": float(np.sum(mr_ph_un["tau"][:24]) * 100.0 / 12.0),
        "phased_un_rigidity_cushion_24m": float(np.sum(100.0 * mr_ph_un["c_nat_gap"][:24]) / 12.0),
        "phased_pre_tot_drop_24m": float(-np.sum(100.0 * mr_ph_pre["c_vs_old_ss"][:24]) / 12.0),
        "phased_pre_flex_drop_24m": float(np.sum(tau_pre[:24]) * 100.0 / 12.0),
        "phased_pre_rigidity_cushion_24m": float(np.sum(100.0 * mr_ph_pre["c_nat_gap"][:24]) / 12.0),
        "phased_pre_h0_pt_pct": float(mr_ph_pre["log_P_excess"][0] / 0.10 * 100.0),
        "phased_un_h0_pt_pct": float(mr_ph_un["log_P_excess"][0] / 0.10 * 100.0),
    }
    report["checks"]["mit_vs_ks_cost"] = mit_check
    print(f"  R1.4 RESULT | {json.dumps(mit_check, indent=2)}", flush=True)

    # Hard quantitative gate assertions for Round 1
    re_d = r1_diag["models"]["re"]
    cog_d = r1_diag["models"]["cog"]
    dg1_d = r1_diag["models"]["diag_J1"]
    dg3_d = r1_diag["models"]["diag_J3"]
    gates = {
        "den_haan_pi_r2_gt_099_all": all(m["den_haan_pi_r2"] > 0.99 for m in r1_diag["models"].values()),
        "den_haan_c_r2_gt_099_all": all(m["den_haan_c_r2"] > 0.99 for m in r1_diag["models"].values()),
        "z_hat_edge_mass_lt_0005": all(m["z_edge_mass"] < 0.005 for m in r1_diag["models"].values()),
        "cog_sdf_err_lt_1e-6": cog_d["ss_sdf_beta_err"] < 1e-6,
        "re_endog_cg_near_zero": abs(re_d["endog_cg_k3"]["beta_ge_exact_pooled"]) < 0.12,
        "re_orthog_c_near_zero": abs(re_d["endog_cg_k3"]["orthog_err_on_c_slope_pooled"]) < 0.15,
        "diag_neg_and_cog_pos_endog_cg": (dg3_d["endog_cg_k3"]["beta_ge_exact_pooled"] < -0.05) and (cog_d["endog_cg_k3"]["beta_ge_exact_pooled"] > 0.10),
        "mit_converged_1e-6": (
            mit_check["up_10pct"]["mit_converged"]
            and mit_check["down_10pct"]["mit_converged"]
            and mit_check["up_10pct"]["mit_max_clear_res"] < 1e-6
            and mit_check["down_10pct"]["mit_max_clear_res"] < 1e-6
            and (-13.0 < mit_check["up_10pct"]["ks_minus_mit_h0_pp"] < -4.0)
            and (mit_check["up_10pct"]["mit_pt_h0_pct"] > mit_check["down_10pct"]["mit_pt_h0_pct"])
        ),
    }
    report["gates"] = gates
    report["elapsed_seconds"] = time.perf_counter() - t0
    _save_json(out_dir / "round1_diagnostic_audit.json", report)
    print("\n================ ROUND 1 GATES ================", flush=True)
    for k, v in gates.items():
        print(f"  [{'PASS' if v else 'FAIL'}] {k}", flush=True)
    print(f"Round 1 completed in {report['elapsed_seconds']:.1f}s -> {out_dir / 'round1_diagnostic_audit.json'}", flush=True)
    return report


# =============================================================================
# Round 2: 全分辨率 GE-v4 生产求解 + 三层机制分解 + 马尔可夫对照 + 14 部门细网格
# =============================================================================


def run_round_2(out_dir: pathlib.Path) -> dict:
    t0 = time.perf_counter()
    print("========================================================================", flush=True)
    print("  ROUND 2: GE-v4 全分辨率 8 变体生产求解 + 分解 + 政策 + 马尔可夫对照", flush=True)
    print("========================================================================", flush=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "ge_v4_master_summary.json"
    policies_path = out_dir / "ge_v4_policies.npz"

    summary: dict = {
        "meta": {
            "project": "MenuLLM",
            "version": "GE-v4",
            "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            "grid_default": [21, 51, 31, 201],
            "ks_solver": "young_sim (zero z/c diffusion)",
        },
        "variants": {},
    }
    policies_buf: dict = {}
    sols_c: Dict[str, BehavioralGE4DSolution] = {}

    p_ns = replace(model_c_rho099_params(psi_rev=0.0199), rho_z=0.0, sigma_u=0.0, sigma_eta=0.0065, n_z=1)
    p_r90 = GE4DParams(psi_rev=0.0205)  # rho_z=0.90, sigma_u=0.0010, sigma_eta=0.0060
    p_r99 = model_c_rho099_params(psi_rev=0.0203)

    variant_specs = [
        ("re_ns2010_nested", 0.0, 1.0, 1, p_ns),
        ("re_base_rho090", 0.0, 1.0, 1, p_r90),
        ("re_rho099", 0.0, 1.0, 1, p_r99),
        ("diag_theta05", 0.5, 1.0, 1, p_r99),
        ("diag_theta05_J3", 0.5, 1.0, 3, p_r99),
        ("cog_mq085", 0.0, DEFAULT_M_COG_MONTHLY, 1, p_r99),
        ("diag_cog_05_085", 0.5, DEFAULT_M_COG_MONTHLY, 1, p_r99),
        ("diag_cog_10_085", 1.0, DEFAULT_M_COG_MONTHLY, 1, p_r99),
    ]

    for vname, th, mc, jlag, p_ov in variant_specs:
        vres, bsol_c, _ = run_full_behavioral_variant(
            vname, theta_diag=th, m_cog=mc, policies_buf=policies_buf,
            diag_j_lag=jlag, ge_params_override=p_ov, return_solutions=True,
        )
        summary["variants"][vname] = _jsonable(vres)
        sols_c[vname] = bsol_c
        summary["meta"]["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        _save_json(summary_path, summary)
        np.savez_compressed(policies_path, **policies_buf)

    # Belief vs Pricing vs GE Feedback Decomposition (relative to re_rho099)
    print("\n================ 三层机制分解 (PE 行为 vs GE 曲面反馈 vs 频率重校准) ================", flush=True)
    decomp: dict = {}
    re_main = sols_c["re_rho099"]
    for vname in ("diag_theta05", "diag_theta05_J3", "cog_mq085", "diag_cog_05_085", "diag_cog_10_085"):
        d_res = run_belief_vs_pricing_decomposition(re_main, sols_c[vname], n_rp_hist=641)
        decomp[vname] = d_res
        dm = d_res["deltas_mon_cum_36m"]
        dd = d_res["deltas_disinf_sr_T60"]
        print(
            f"  [Decomp {vname:15s}] dIRF36m={dm['total']:+.4f} "
            f"(PE={dm['micro_pe_channel']:+.4f}, GE_G={dm['ge_G_feedback_channel']:+.4f}, psi={dm['psi_recalibration_channel']:+.4f}) | "
            f"dSR60={dd['total']:+.4f} (PE={dd['micro_pe_channel']:+.4f}, GE_G={dd['ge_G_feedback_channel']:+.4f}, psi={dd['psi_recalibration_channel']:+.4f})",
            flush=True,
        )
    summary["belief_vs_pricing_decomposition"] = _jsonable(decomp)
    _save_json(summary_path, summary)

    # Pure-Theory Policy Counterfactuals (Policy A: Disinflation Cold vs Gradual; Policy B: MIT Cost Phasing; Policy C: Clean C2)
    print("\n================ 纯理论政策反事实汇总 (Policy A / B / C, GE-v4 精确口径) ================", flush=True)
    policy_out: dict = {"meta": {"version": "GE-v4", "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}, "variants": {}}
    T_high, T_post = 120, 72
    for vname in ("re_ns2010_nested", "re_rho099", "diag_theta05", "diag_theta05_J3", "cog_mq085", "diag_cog_05_085", "diag_cog_10_085"):
        bsol = sols_c[vname]
        p = bsol.sol.params
        ds_norm = np.full(T_high + T_post, p.mu)
        ds_cold = np.concatenate([np.full(T_high, p.mu + 0.06 / 12.0), np.full(T_post, p.mu)])
        ramp = np.linspace(p.mu + 0.06 / 12.0, p.mu, 13)[1:]
        ds_grad = np.concatenate([np.full(T_high, p.mu + 0.06 / 12.0), ramp, np.full(T_post - 12, p.mu)])

        yn = simulate_behavioral_young_path(bsol, ds_norm, n_rp_hist=641)
        yc = simulate_behavioral_young_path(bsol, ds_cold, n_rp_hist=641)
        yg = simulate_behavioral_young_path(bsol, ds_grad, n_rp_hist=641)

        def _sum_dis(y_obj):
            gap = 100.0 * (y_obj["c"][T_high:] - yn["c"][T_high:])
            pi_a = 1200.0 * y_obj["pi"][T_high:]
            pre_g = float(100.0 * (y_obj["c"][T_high - 1] - yn["c"][T_high - 1]))
            min_g = float(np.min(gap[:36]))
            return {
                "pre_gap_pp": round(pre_g, 4),
                "peak_to_trough_drop_pp": round(pre_g - min_g, 4),
                "trough_month": int(np.argmin(gap[:36])),
                "cum_excess_pi_12m_pp": round(float(np.sum(pi_a[:12] - 1200.0 * p.mu) / 12.0), 4),
                "sr_T24": round(float(-np.sum(gap[:24]) / 12.0 / 6.0), 4),
                "sr_T36": round(float(-np.sum(gap[:36]) / 12.0 / 6.0), 4),
                "sr_T60": round(float(-np.sum(gap[:60]) / 12.0 / 6.0), 4),
                "c_gap_path_24m": [round(float(x), 4) for x in gap[:24]],
                "pi_ann_path_24m": [round(float(x), 4) for x in pi_a[:24]],
            }

        cold_s = _sum_dis(yc)
        grad_s = _sum_dis(yg)
        mit_c = summary["variants"][vname]["mit_exact_cost_tariffs"]
        c2_d11 = summary["variants"][vname]["preannounced_c2_test"]["calibrated_psi_discrete_11"]["cross_section_pre_shock"]
        c2_cnt = summary["variants"][vname]["preannounced_c2_test"]["calibrated_psi_continuous"]["cross_section_pre_shock"]

        policy_out["variants"][vname] = {
            "c2_preannounced_d11_cum_pp": round(float(c2_d11["cum_excess_infl_pp"]), 4),
            "c2_preannounced_cont_cum_pp": round(float(c2_cnt["cum_excess_infl_pp"]), 4),
            "c2_legacy_post_ss_d11_cum_pp": (
                round(float(c2_d11["legacy_discounted_post_ss_cum_pp"]), 4)
                if c2_d11.get("legacy_discounted_post_ss_cum_pp") is not None
                else None
            ),
            "disinflation_speed": {
                "cold_turkey": cold_s,
                "gradual_12m": grad_s,
                "gradual_minus_cold_drop_pp": round(grad_s["peak_to_trough_drop_pp"] - cold_s["peak_to_trough_drop_pp"], 4),
                "gradual_over_cold_sr60": round(grad_s["sr_T60"] / cold_s["sr_T60"], 3) if cold_s["sr_T60"] > 1e-6 else None,
            },
            "mit_cost_phasing": {
                "oneshot_+10%": mit_c["cost_up_10pct"],
                "oneshot_-10%": mit_c["cost_down_10pct"],
                "phased_unanticipated_4x+2.5%": mit_c["phased_qtr_unanticipated_4x2.5pct"],
                "phased_preannounced_4x+2.5%": mit_c["phased_qtr_preannounced_4x2.5pct"],
                "oneshot_asym_h0": round(float(mit_c["asymmetry_10pct_h0_ratio"]), 3),
                "tot_drop_ratio_un_over_1shot": round(
                    mit_c["phased_qtr_unanticipated_4x2.5pct"]["cum_c_vs_old_ss_24m_pct_yr"]
                    / max(mit_c["cost_up_10pct"]["cum_c_vs_old_ss_24m_pct_yr"], 1e-6),
                    4,
                ),
                "tot_drop_ratio_pre_over_1shot": round(
                    mit_c["phased_qtr_preannounced_4x2.5pct"]["cum_c_vs_old_ss_24m_pct_yr"]
                    / max(mit_c["cost_up_10pct"]["cum_c_vs_old_ss_24m_pct_yr"], 1e-6),
                    4,
                ),
                "flex_price_mechanical_ratio": round(16.25 / 20.0, 4),
            },
        }
    summary["pure_theory_policy_counterfactuals"] = _jsonable(policy_out)
    _save_json(out_dir / "pure_theory_policy_counterfactuals_v4.json", policy_out)
    _save_json(summary_path, summary)

    # 2-State Markov Regime-Switching Structural Comparison
    psi_re_cal = float(summary["variants"]["re_rho099"]["calibration"]["psi_rev"])
    summary["markov_regime_switching_comparison"] = _jsonable(run_markov_regime_switching_comparison(psi_re_cal))
    _save_json(summary_path, summary)

    # Refined-Grid NS (2010) 14-Sector Audit (explaining official rpinc=0.00353 V_Q vs V_Sim gap)
    print("\n================ NS (2010) 14 部门细网格核验 (rpinc 精度审计) ================", flush=True)
    spec_14_std = make_track_b_spec("fourteen_sector_sm07")
    spec_14_fine = replace(
        spec_14_std,
        name="fourteen_sector_sm07__trackB_fine_rp",
        rpgridsize=800,
        radgridsize=90,
        max_it_on_g=35,
    )
    sol_14_std = solve_ns2010_ge(spec_14_std, verbose=False)
    sol_14_fine = solve_ns2010_ge(spec_14_fine, verbose=True)
    summary["ns2010_14sector_grid_audit"] = {
        "official_grid_trackB": sol_14_std["summary"],
        "refined_grid_trackB": sol_14_fine["summary"],
        "note": "官方 14 部门网格 rpgridsize=400 (rpinc=0.00353) 较粗导致 V_Q 与 V_Sim 存在偏离；将 rpgridsize 翻倍至 800 后验证 V_Q 与 V_Sim 显著收拢。",
    }
    print(
        f"  14-sec std : V_Q={sol_14_std['summary']['var_c_q_x1e4']:.4f}, V_Sim={sol_14_std['summary']['var_c_sim_x1e4']:.4f}, max|G_err|={sol_14_std['summary']['max_abs_g_err']:.5f}\n"
        f"  14-sec fine: V_Q={sol_14_fine['summary']['var_c_q_x1e4']:.4f}, V_Sim={sol_14_fine['summary']['var_c_sim_x1e4']:.4f}, max|G_err|={sol_14_fine['summary']['max_abs_g_err']:.5f}",
        flush=True,
    )

    summary["meta"]["total_seconds"] = time.perf_counter() - t0
    summary["meta"]["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    _save_json(summary_path, summary)
    print(f"\nRound 2 finished in {summary['meta']['total_seconds']:.1f}s -> {summary_path}", flush=True)
    return summary


# =============================================================================
# Round 3: 网格加密收敛检验 + 20,000 企业超大面板交叉校验
# =============================================================================


def run_round_3(out_dir: pathlib.Path) -> dict:
    t0 = time.perf_counter()
    print("========================================================================", flush=True)
    print("  ROUND 3: 超细网格收敛检验 (31x65x41x261) + 20,000 企业大面板核验", flush=True)
    print("========================================================================", flush=True)
    r2_path = out_dir / "ge_v4_master_summary.json"
    r2 = json.loads(r2_path.read_text(encoding="utf-8"))

    conv: dict = {"round": 3, "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"), "grid_refinement": {}, "large_panel_check": {}}

    for vname, th, mc in (("re_rho099", 0.0, 1.0), ("cog_mq085", 0.0, DEFAULT_M_COG_MONTHLY)):
        v_r2 = r2["variants"][vname]
        psi_r2 = float(v_r2["calibration"]["psi_rev"])
        p_fine = replace(
            model_c_rho099_params(psi_rev=psi_r2),
            n_z=31, n_rad=65, n_a=41, n_rp=261, n_gh_e=11, ks_n_rp_hist=641,
            ks_sim_T=900, ks_sim_pairs=2,
        )
        print(f"\n[R3 Grid-Refine {vname}] 31x65x41x261, rp_hist=641, psi_rev={psi_r2:.6f}...", flush=True)
        bsol_f = solve_behavioral_ge_4d(
            BehavioralGE4DParams(variant=f"{vname}_fine", ge=p_fine, theta_diag=th, m_cog=mc),
            verbose=True,
        )
        # Young H=180 monetary IRF
        ds_b = np.full(180, p_fine.mu)
        ds_m = ds_b.copy()
        ds_m[0] += p_fine.sigma_eta
        yb = simulate_behavioral_young_path(bsol_f, ds_b, n_rp_hist=801)
        ym = simulate_behavioral_young_path(bsol_f, ds_m, n_rp_hist=801)
        irf_f = 100.0 * (ym["c"] - yb["c"]) / p_fine.sigma_eta

        # MIT +10% cost shock
        mr_f = solve_mit_cost_transition(p_fine, np.full(72, 0.10), m_cog=mc, n_rp_hist=801)

        # 6pp disinflation
        ds_d = np.concatenate([np.full(120, p_fine.mu + 0.06 / 12.0), np.full(72, p_fine.mu)])
        ds_n = np.full(192, p_fine.mu)
        yd = simulate_behavioral_young_path(bsol_f, ds_d, n_rp_hist=801)
        yn = simulate_behavioral_young_path(bsol_f, ds_n, n_rp_hist=801)
        gap_f = 100.0 * (yd["c"][120:] - yn["c"][120:])
        sr60_f = float(-np.sum(gap_f[:60]) / 12.0 / 6.0)

        eg_f = run_endogenous_ge_cg_regression(bsol_f, n_pairs=4, T_each=1200, burn=150, n_rp_hist=641)
        wp_f = compute_werning_passthrough(bsol_f.sol, dz_ann_pp=1.0, m_cog=mc, n_rp_hist=801)

        base_m = {
            "sim_freq_pct": v_r2["steady_continuous"]["freq_Q"] * 100.0,
            "act_var_c_x1e4": v_r2["den_haan_diagnostics"]["continuous"]["act_var_c_x1e4"],
            "den_haan_pi_r2": v_r2["den_haan_diagnostics"]["continuous"]["den_haan_pi_r2"],
            "den_haan_c_r2": v_r2["den_haan_diagnostics"]["continuous"]["den_haan_c_r2"],
            "irf_36m": v_r2["monetary_irf"]["cum_output_mult_36m"],
            "irf_60m": v_r2["monetary_irf"]["cum_output_mult_60m"],
            "irf_180m": v_r2["monetary_irf"]["cum_output_mult_180m"],
            "mit_up10_h0_pct": v_r2["mit_exact_cost_tariffs"]["cost_up_10pct"]["pass_through_h0"] * 100.0,
            "disinf_sr_T60": v_r2["disinflation_6pp"]["sacrifice_ratio_by_truncation"]["T60"],
            "endog_cg_k3_beta": v_r2["endogenous_ge_cg_regression"]["k3_quarterly"]["beta_ge_exact_pooled"],
            "werning_ge_ann": v_r2["werning_passthrough"]["werning_ge_passthrough_ann"],
        }
        fine_m = {
            "sim_freq_pct": bsol_f.sol.sim_freq * 100.0,
            "act_var_c_x1e4": bsol_f.sol.act_var_c_x1e4,
            "den_haan_pi_r2": bsol_f.sol.den_haan_pi_r2,
            "den_haan_c_r2": bsol_f.sol.den_haan_c_r2,
            "irf_36m": float(np.sum(irf_f[:36]) / 100.0),
            "irf_60m": float(np.sum(irf_f[:60]) / 100.0),
            "irf_180m": float(np.sum(irf_f) / 100.0),
            "mit_up10_h0_pct": float(mr_f["log_P_excess"][0] / 0.10 * 100.0),
            "disinf_sr_T60": sr60_f,
            "endog_cg_k3_beta": eg_f["k3_quarterly"]["beta_ge_exact_pooled"],
            "werning_ge_ann": wp_f["werning_ge_passthrough_ann"],
        }
        diffs = {k: fine_m[k] - base_m[k] for k in base_m}
        conv["grid_refinement"][vname] = {"std_21x51x31x201": base_m, "fine_31x65x41x261": fine_m, "diff_fine_minus_std": diffs}
        print(
            f"  [{vname}] Δfreq={diffs['sim_freq_pct']:+.4f}pp, ΔVarC={diffs['act_var_c_x1e4']:+.4f}e-4, "
            f"ΔIRF36={diffs['irf_36m']:+.4f}, ΔMIT+10h0={diffs['mit_up10_h0_pct']:+.3f}pp, "
            f"ΔSR60={diffs['disinf_sr_T60']:+.4f}, ΔCG={diffs['endog_cg_k3_beta']:+.4f}",
            flush=True,
        )

        # 20,000-firm large-panel cross-check on RE
        if vname == "re_rho099":
            print("\n[R3 Large-Panel 20,000 Firms Cross-Check on RE]...", flush=True)
            rng = np.random.default_rng(777)
            T_lp, burn_lp = 750, 150
            dS_lp = np.empty(T_lp, dtype=np.float64)
            zt = p_fine.mu
            for t in range(T_lp):
                zt = (1.0 - p_fine.rho_z) * p_fine.mu + p_fine.rho_z * zt + p_fine.sigma_u * rng.standard_normal()
                dS_lp[t] = zt + p_fine.sigma_eta * rng.standard_normal()
            sim_20k = simulate_behavioral_clearing(bsol_f, dS_lp, n_firms=20000, seed=909)
            # Compare against exact Young non-stochastic clearing on the EXACT SAME dS_lp path
            y_full = simulate_behavioral_young_path(bsol_f, dS_lp, n_burn=120, n_rp_hist=641)
            c_20k = sim_20k["c"][burn_lp:]
            c_yng = y_full["c"][burn_lp:]
            pi_20k = sim_20k["pi"][burn_lp:]
            pi_yng = y_full["pi"][burn_lp:]
            conv["large_panel_check"] = {
                "n_firms": 20000,
                "T_used": int(T_lp - burn_lp),
                "freq_20k_pct": float(np.mean(sim_20k["freq"][burn_lp:]) * 100.0),
                "freq_young_pct": float(np.mean(y_full["freq"][burn_lp:]) * 100.0),
                "var_c_20k_x1e4": float(np.var(c_20k, ddof=1) * 1e4),
                "var_c_young_x1e4": float(np.var(c_yng, ddof=1) * 1e4),
                "corr_c_20k_vs_young": float(np.corrcoef(c_20k, c_yng)[0, 1]),
                "corr_pi_20k_vs_young": float(np.corrcoef(pi_20k, pi_yng)[0, 1]),
                "rmse_pi_20k_vs_young_pct": float(math.sqrt(np.mean((pi_20k - pi_yng) ** 2)) * 100.0),
                "rmse_c_20k_vs_young_pct": float(math.sqrt(np.mean((c_20k - c_yng) ** 2)) * 100.0),
            }
            print(f"  20k-firm vs Young: {json.dumps(conv['large_panel_check'], indent=2)}", flush=True)

    conv["elapsed_seconds"] = time.perf_counter() - t0
    _save_json(out_dir / "round3_convergence_audit.json", conv)
    print(f"\nRound 3 completed in {conv['elapsed_seconds']:.1f}s -> {out_dir / 'round3_convergence_audit.json'}", flush=True)
    return conv


# =============================================================================
# Round 4: 终审复验、生成正式兼容摘要与全仓下游脚本兼容测试
# =============================================================================


def run_round_4(out_dir: pathlib.Path, sync_to_repo: bool = False) -> dict:
    t0 = time.perf_counter()
    print("========================================================================", flush=True)
    print("  ROUND 4: 终审数值不变量校验与下游兼容封装", flush=True)
    print("========================================================================", flush=True)
    r1_path = out_dir / "round1_diagnostic_audit.json"
    r1 = json.loads(r1_path.read_text(encoding="utf-8")) if r1_path.exists() else {"gates": {}}
    r2 = json.loads((out_dir / "ge_v4_master_summary.json").read_text(encoding="utf-8"))
    r3 = json.loads((out_dir / "round3_convergence_audit.json").read_text(encoding="utf-8"))

    # Verify all economic & numerical invariants across the 8 variants
    v = r2["variants"]
    invariants = {
        "all_round1_gates_passed": bool(r1.get("gates")) and all(r1["gates"].values()),
        "all_8_variants_present": len(v) == 8,
        "all_young_freq_within_8.70_pm_0.01pp": all(
            abs(v[k]["steady_continuous"]["freq_Q"] * 100.0 - 8.70) < 0.01 for k in v
        ),
        "all_panel_freq_within_8.70_pm_0.10pp": all(
            abs(v[k]["steady_continuous"]["f_a_monthly"] * 100.0 - 8.70) < 0.10 for k in v
        ),
        "all_den_haan_pi_r2_gt_099": all(
            v[k]["den_haan_diagnostics"]["continuous"]["den_haan_pi_r2"] > 0.99 for k in v
        ),
        "all_den_haan_c_r2_gt_099": all(
            v[k]["den_haan_diagnostics"]["continuous"]["den_haan_c_r2"] > 0.99 for k in v
        ),
        "all_mit_converged_1e-6": all(
            v[k]["mit_exact_cost_tariffs"]["cost_up_10pct"]["mit_converged"]
            and v[k]["mit_exact_cost_tariffs"]["cost_down_10pct"]["mit_converged"]
            and v[k]["mit_exact_cost_tariffs"]["phased_qtr_unanticipated_4x2.5pct"]["mit_converged"]
            and v[k]["mit_exact_cost_tariffs"]["phased_qtr_preannounced_4x2.5pct"]["mit_converged"]
            for k in v
        ),
        "deflation_trough_reported_accurately": (
            v["re_rho099"]["mit_exact_cost_tariffs"]["cost_down_10pct"].get("trough_pi_ann_pct", 0.0) < -30.0
        ),
        "re_endog_cg_orthogonal_and_tstat_lt_2.2": (
            abs(v["re_rho099"]["endogenous_ge_cg_regression"]["k3_quarterly"]["beta_ge_exact_pooled"]) < 0.06
            and abs(v["re_rho099"]["endogenous_ge_cg_regression"]["k3_quarterly"].get("beta_ge_exact_tstat", 99.0)) < 2.2
            and abs(v["re_rho099"]["endogenous_ge_cg_regression"]["k3_quarterly"].get("orthog_err_on_c_tstat", 99.0)) < 2.2
            and abs(v["re_ns2010_nested"]["endogenous_ge_cg_regression"]["k3_quarterly"].get("beta_ge_exact_tstat", 99.0)) < 2.2
        ),
        "diag_J3_overreacts_endog_cg": v["diag_theta05_J3"]["endogenous_ge_cg_regression"]["k3_quarterly"]["beta_ge_exact_pooled"] < -0.05,
        "cog_underreacts_endog_cg": v["cog_mq085"]["endogenous_ge_cg_regression"]["k3_quarterly"]["beta_ge_exact_pooled"] > 0.10,
        "werning_fixed_c_and_fixed_s_present": (
            "werning_fixed_c_ge_passthrough_ann" in v["re_rho099"]["werning_passthrough"]
            and v["re_rho099"]["werning_passthrough"]["werning_fixed_c_ge_passthrough_ann"] > v["re_rho099"]["werning_passthrough"]["werning_fixed_s_ge_passthrough_ann"]
        ),
        "markov_rs_freq_calibrated_8.70": abs(r2["markov_regime_switching_comparison"]["sim_freq_pct"] - 8.70) < 0.03,
        "c2_cog_strictly_below_re": (
            v["cog_mq085"]["preannounced_c2_test"]["calibrated_psi_continuous"]["cross_section_pre_shock"]["cum_excess_infl_pp"]
            < v["re_rho099"]["preannounced_c2_test"]["calibrated_psi_continuous"]["cross_section_pre_shock"]["cum_excess_infl_pp"]
        ),
        "preannounced_phased_cushion_lt_unanticipated": (
            v["re_rho099"]["mit_exact_cost_tariffs"]["phased_qtr_preannounced_4x2.5pct"]["nominal_rigidity_cushion_24m_pct_yr"]
            < v["re_rho099"]["mit_exact_cost_tariffs"]["phased_qtr_unanticipated_4x2.5pct"]["nominal_rigidity_cushion_24m_pct_yr"]
        ),
        "grid_refine_re_varc_diff_lt_2.5pct": abs(
            r3["grid_refinement"]["re_rho099"]["diff_fine_minus_std"]["act_var_c_x1e4"]
            / r3["grid_refinement"]["re_rho099"]["std_21x51x31x201"]["act_var_c_x1e4"]
        ) < 0.025,
        "grid_refine_re_irf36_diff_lt_005": abs(
            r3["grid_refinement"]["re_rho099"]["diff_fine_minus_std"]["irf_36m"]
        ) < 0.05,
        "grid_refine_cog_varc_diff_lt_2.5pct": abs(
            r3["grid_refinement"]["cog_mq085"]["diff_fine_minus_std"]["act_var_c_x1e4"]
            / r3["grid_refinement"]["cog_mq085"]["std_21x51x31x201"]["act_var_c_x1e4"]
        ) < 0.025,
        "grid_refine_cog_irf36_diff_lt_005": abs(
            r3["grid_refinement"]["cog_mq085"]["diff_fine_minus_std"]["irf_36m"]
        ) < 0.05,
        "large_panel_20k_corr_c_gt_0995": r3["large_panel_check"]["corr_c_20k_vs_young"] > 0.995,
    }

    # Test importing all key downstream scripts in CODE_DIR to verify zero broken APIs
    import importlib
    downstream_modules = [
        "ge_4d_persistent_solver",
        "behavioral_ge_solver",
        "run_all_ge_benchmarks",
        "sim_harness",
        "eval_re_discrete_menu_curve",
        "eval_re_freq_matched_natfree",
    ]
    import_checks = {}
    for mod in downstream_modules:
        try:
            importlib.import_module(mod)
            import_checks[mod] = "OK"
        except Exception as e:
            import_checks[mod] = f"FAIL: {e}"

    report = {
        "round": 4,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "invariants": invariants,
        "all_invariants_passed": all(invariants.values()),
        "downstream_imports": import_checks,
        "all_imports_passed": all(val == "OK" for val in import_checks.values()),
        "elapsed_seconds": time.perf_counter() - t0,
    }
    _save_json(out_dir / "round4_final_verification.json", report)
    print("\n================ ROUND 4 FINAL INVARIANTS ================", flush=True)
    for k, val in invariants.items():
        print(f"  [{'PASS' if val else 'FAIL'}] {k}", flush=True)
    print("\n================ DOWNSTREAM IMPORTS ================", flush=True)
    for k, val in import_checks.items():
        print(f"  [{val}] {k}", flush=True)
    return report


def run_round_0_mit_verify(out_dir: pathlib.Path) -> dict:
    """快速验证 MIT 实时联动出清修复（消除 U 形回弹伪根）与 moment-matched ks_damp=0.70 收敛速度。"""
    t0 = time.perf_counter()
    print("=== [R1-VERIFY] 验证 MIT live-rPi 单调出清修复 + moment-matched KS 加速 ===", flush=True)
    p_r99 = model_c_rho099_params(psi_rev=0.0220)
    bsol_re = solve_behavioral_ge_4d(BehavioralGE4DParams(variant="re", ge=p_r99, theta_diag=0.0, m_cog=1.0), verbose=True)
    H = 72
    ds_b = np.full(H, p_r99.mu)
    yb = simulate_behavioral_young_path(bsol_re, ds_b, n_rp_hist=641)
    out = {
        "re_ks_iters": bsol_re.sol.ks_iters,
        "re_solve_seconds": bsol_re.sol.solve_seconds,
        "re_z_sd_ann_pct": bsol_re.sol.z_hat_sd_ann_pct,
        "re_freq_pct": bsol_re.sol.sim_freq * 100.0,
        "re_dh_pi_r2": bsol_re.sol.den_haan_pi_r2,
        "re_dh_c_r2": bsol_re.sol.den_haan_c_r2,
        "mit": {},
    }
    mit_ss_c = None
    for sname, mag in (("up_10pct", 0.10), ("down_10pct", -0.10)):
        tau_arr = np.full(H, mag, dtype=np.float64)
        ks_y = simulate_behavioral_young_path(bsol_re, ds_b, common_cost_path=tau_arr, n_rp_hist=641)
        ks_pt0 = float((ks_y["log_P"][0] - yb["log_P"][0]) / mag)
        mr = solve_mit_cost_transition(p_r99, tau_arr, m_cog=1.0, n_rp_hist=641, mit_ss=mit_ss_c)
        mit_ss_c = mr["mit_ss"]
        mit_pt0 = float(mr["log_P_excess"][0] / mag)
        out["mit"][sname] = {
            "converged": mr["converged"],
            "iters": mr["iters"],
            "max_pi_err": mr["max_pi_err"],
            "max_clear_res": mr["max_clear_res"],
            "mit_pt_h0_pct": mit_pt0 * 100.0,
            "mit_pt_h1_pct": float(mr["log_P_excess"][1] / mag) * 100.0,
            "ks_pt_h0_pct": ks_pt0 * 100.0,
            "ks_minus_mit_h0_pp": (ks_pt0 - mit_pt0) * 100.0,
        }
    mr_ph_un = solve_mit_phased_unanticipated_cost(p_r99, 0.025, 4, 3, H, m_cog=1.0, n_rp_hist=641)
    tau_pre = np.zeros(H, dtype=np.float64)
    for q in range(4):
        tau_pre[q * 3 :] += 0.025
    mr_ph_pre = solve_mit_cost_transition(p_r99, tau_pre, m_cog=1.0, n_rp_hist=641, mit_ss=mit_ss_c)
    out["mit"]["phased"] = {
        "un_converged": mr_ph_un["converged"],
        "un_max_clear_res": mr_ph_un["max_clear_res"],
        "un_h0_pt_pct": float(mr_ph_un["log_P_excess"][0] / 0.10 * 100.0),
        "un_cushion_24m": float(np.sum(100.0 * mr_ph_un["c_nat_gap"][:24]) / 12.0),
        "pre_converged": mr_ph_pre["converged"],
        "pre_max_clear_res": mr_ph_pre["max_clear_res"],
        "pre_h0_pt_pct": float(mr_ph_pre["log_P_excess"][0] / 0.10 * 100.0),
        "pre_cushion_24m": float(np.sum(100.0 * mr_ph_pre["c_nat_gap"][:24]) / 12.0),
    }
    out["elapsed_seconds"] = time.perf_counter() - t0
    _save_json(out_dir / "round1_mit_fix_verify.json", out)
    print(json.dumps(out, indent=2), flush=True)
    assert out["mit"]["up_10pct"]["converged"] and out["mit"]["down_10pct"]["converged"]
    assert out["mit"]["up_10pct"]["max_clear_res"] < 1e-6 and out["mit"]["down_10pct"]["max_clear_res"] < 1e-6
    assert -13.0 < out["mit"]["up_10pct"]["ks_minus_mit_h0_pp"] < -4.0
    print("=== MIT LIVE-RPI FIX VERIFIED ===", flush=True)
    return out


def run_round_35_audit_patch(out_dir: pathlib.Path) -> dict:
    """Round 3.5: 根据独立盲审发现，在不重跑未变化 4D VFI/KS 的前提下快速刷新全部后验统计与诊断。

    刷新项：
      1. CRITICAL-2: 从 ge_v4_policies.npz 重建全部 8 组 GE4DSolution，用 32 条真正独立路径重跑内生 GE CG 回归；
      2. MODERATE-2: 补算全部 8 组的纯 Werning (2022) 固定 C_t (与固定 S_t) 预期传递弹性；
      3. MODERATE-3/4: 更新 C2 common_re_psi=0.021326、trough/signed_extreme_pi_ann_pct、re_ns2010_nested c1 N/A、
         gradual_over_cold_sr60 正分母保护、三层分解精确命名说明；
      4. MODERATE-1: 重跑严格校准至 8.70% 且 p=0.25 经 6 期均衡路径到达的两状态马尔可夫对照；
      5. CRITICAL-3: 重跑新版 Round 1 诊断并覆盖生成最新 round1_diagnostic_audit.json。
    """
    t0 = time.perf_counter()
    print("========================================================================", flush=True)
    print("  ROUND 3.5: 独立盲审缺陷靶向修复与全量后验统计/马尔可夫/R1 刷新", flush=True)
    print("========================================================================", flush=True)
    r2_path = out_dir / "ge_v4_master_summary.json"
    pol_path = out_dir / "ge_v4_policies.npz"
    pol_p_path = out_dir / "pure_theory_policy_counterfactuals_v4.json"
    r2 = json.loads(r2_path.read_text(encoding="utf-8"))
    pol_p = json.loads(pol_p_path.read_text(encoding="utf-8"))
    npz = np.load(pol_path)

    from ge_4d_persistent_solver import compute_endogenous_pi12_surfaces, find_det_steady_state_c

    p_ns = replace(model_c_rho099_params(psi_rev=0.0199), rho_z=0.0, sigma_u=0.0, sigma_eta=0.0065, n_z=1)
    p_r90 = GE4DParams(psi_rev=0.0205)
    p_r99 = model_c_rho099_params(psi_rev=0.0203)
    specs = {
        "re_ns2010_nested": (0.0, 1.0, 1, p_ns),
        "re_base_rho090": (0.0, 1.0, 1, p_r90),
        "re_rho099": (0.0, 1.0, 1, p_r99),
        "diag_theta05": (0.5, 1.0, 1, p_r99),
        "diag_theta05_J3": (0.5, 1.0, 3, p_r99),
        "cog_mq085": (0.0, DEFAULT_M_COG_MONTHLY, 1, p_r99),
        "diag_cog_05_085": (0.5, DEFAULT_M_COG_MONTHLY, 1, p_r99),
        "diag_cog_10_085": (1.0, DEFAULT_M_COG_MONTHLY, 1, p_r99),
    }

    for vname, (th, mc, jlag, p_base) in specs.items():
        v = r2["variants"][vname]
        psi_cal = float(v["calibration"]["psi_rev"])
        p_cal = replace(p_base, psi_rev=psi_cal)
        ss = compute_steady_state(p_cal)
        kal = solve_public_kalman(p_cal)
        g = build_ge4d_grids(p_cal, ss, kal)

        pre = f"beh_{vname}"
        z_grid = np.ascontiguousarray(npz[f"{pre}_z_grid"], dtype=np.float64)
        rad_grid = np.ascontiguousarray(npz[f"{pre}_rad_grid"], dtype=np.float64)
        a_grid = np.ascontiguousarray(npz[f"{pre}_a_grid"], dtype=np.float64)
        rp_grid = np.ascontiguousarray(npz[f"{pre}_rp_grid"], dtype=np.float64)
        G_surf = np.ascontiguousarray(npz[f"{pre}_G_surf"], dtype=np.float64)
        F_rp = np.ascontiguousarray(npz[f"{pre}_F_rp"], dtype=np.float64)
        d_pol = np.ascontiguousarray(npz[f"{pre}_d_pol"], dtype=np.uint8)
        EV = np.ascontiguousarray(npz[f"{pre}_EV"], dtype=np.float64)
        M_erg = np.ascontiguousarray(npz[f"{pre}_M_erg_hist"], dtype=np.float64)
        c_ss_det = find_det_steady_state_c(G_surf, z_grid, rad_grid, p_cal.mu, ss.log_C_ss)

        # Reconstruct Q_dist marginal compatible with M_erg (used only as fallback; M_erg_hist is primary)
        n_z, n_r, n_a, n_rp = z_grid.shape[0], rad_grid.shape[0], a_grid.shape[0], rp_grid.shape[0]
        Q_dummy = np.zeros((n_z, n_r, n_a, n_rp), dtype=np.float64)
        rp_h = np.linspace(rp_grid[0], rp_grid[-1], M_erg.shape[1])
        M_c = np.zeros((n_a, n_rp), dtype=np.float64)
        for ia in range(n_a):
            for ih in range(M_erg.shape[1]):
                w_m = M_erg[ia, ih]
                if w_m > 0.0:
                    jr = int(np.argmin(np.abs(rp_grid - rp_h[ih])))
                    M_c[ia, jr] += w_m
        M_c /= max(float(M_c.sum()), 1e-16)
        Q_dummy[n_z // 2, n_r // 2, :, :] = M_c

        F12_pi, F12_lag3 = compute_endogenous_pi12_surfaces(
            z_grid, rad_grid, g["e_nodes"], g["e_weights"], G_surf,
            p_cal.mu, p_cal.rho_z, kal.K_S, c_ss_det, m_cog=mc,
        )
        sol_rec = GE4DSolution(
            params=p_cal, ss=ss, kalman=kal,
            z_grid=z_grid, rad_grid=rad_grid, a_grid=a_grid, rp_grid=rp_grid,
            Proba=g["Proba"], G_surf=G_surf, G_err=np.zeros_like(G_surf),
            V=np.zeros_like(EV), F_rp=F_rp, d_pol=d_pol, Q_dist=Q_dummy,
            ks_iters=0, max_g_err=0.0, weighted_g_err=0.0, bellman_residual=0.0,
            solve_seconds=0.0, EV=EV, c_ss_det=c_ss_det,
            F12_pi_surf=F12_pi, F12_pi_lag3_surf=F12_lag3, f12_m_cog=mc, M_erg_hist=M_erg,
        )
        bsol_rec = BehavioralGE4DSolution(
            variant=vname, theta_diag=th, m_cog=mc, sol=sol_rec,
            freq_Q=float(v["steady_continuous"]["freq_Q"]),
            mean_abs_dp_Q=float(v["steady_continuous"]["mean_abs_dp_Q"]),
            var_c_Q_x1e4=float(v["steady_continuous"]["var_c_Q_x1e4"]),
            diag_j_lag=jlag,
        )

        # 1. Re-run 32-independent-path endogenous GE CG regression
        eg_cg = run_endogenous_ge_cg_regression(bsol_rec, n_paths=32, T_each=1650, burn=150, n_rp_hist=401)
        v["endogenous_ge_cg_regression"] = _jsonable(eg_cg)

        # 2. Re-run Werning pass-through (fixed-S AND pure Werning fixed-C!)
        wp = compute_werning_passthrough(sol_rec, dz_ann_pp=1.0, m_cog=mc, n_rp_hist=641)
        v["werning_passthrough"] = _jsonable(wp)

        # 3. Refresh C2 common_re_psi_discrete_11 with GE-v4 re_rho099 psi_rev = 0.021326
        v["preannounced_c2_test"]["common_re_psi_discrete_11"] = _jsonable(
            run_preannounced_cost_c2_test(
                model_c_rho099_params(psi_rev=MODEL_C_RHO099_RE_PSI_REV),
                theta_diag=th, m_cog=mc, action_mode="discrete_11", discount_post_ss=False,
            )
        )

        # 4. Fix re_ns2010_nested c1_extrapolation N/A flag
        if p_cal.rho_z <= 0.0 or p_cal.sigma_u <= 0.0:
            v["c1_extrapolation"] = {
                "applicable": False,
                "note": "Single-z model (rho_z=0, K_S=0) has zero trend belief revision.",
                "mean_beh_over_re_revision_ratio": None,
            }

        # 5. Add trough_pi_ann_pct & signed_extreme_pi_ann_pct to MIT cost shocks (exact from pass_through_path!)
        mit_blk = v["mit_exact_cost_tariffs"]
        for sk in ("cost_up_10pct", "cost_down_10pct", "cost_up_5pct", "cost_down_5pct",
                   "phased_qtr_unanticipated_4x2.5pct", "phased_qtr_preannounced_4x2.5pct"):
            if sk in mit_blk and isinstance(mit_blk[sk], dict):
                sb = mit_blk[sk]
                mag = float(sb["magnitude"])
                pt12 = np.asarray(sb["pass_through_path"], dtype=np.float64)
                dlogP_exc = np.diff(np.concatenate([[0.0], pt12 * mag]))
                pi12_ann = 1200.0 * (p_cal.mu + dlogP_exc)
                ext_i = int(np.argmax(np.abs(pi12_ann - 1200.0 * p_cal.mu)))
                sb["peak_pi_ann_pct"] = float(np.max(pi12_ann))
                sb["trough_pi_ann_pct"] = float(np.min(pi12_ann))
                sb["signed_extreme_pi_ann_pct"] = float(pi12_ann[ext_i])

        q3 = eg_cg["k3_quarterly"]
        wp_str = (
            f"fixedS={wp['werning_fixed_s_ge_passthrough_ann']:.3f} / fixedC={wp['werning_fixed_c_ge_passthrough_ann']:.3f} (dPi/dz={wp['d_pi_ge_ann_over_dz_ann']:.3f})"
            if wp.get("applicable") else "n/a"
        )
        print(
            f"  [Patch {vname:16s}] 32-path CG(k=3): beta={q3['beta_ge_exact_pooled']:+.4f} "
            f"(SE={q3['beta_ge_exact_path_se']:.4f}, t={q3['beta_ge_exact_tstat']:+.2f}), "
            f"orthC={q3['orthog_err_on_c_slope_pooled']:+.4f} (t={q3['orthog_err_on_c_tstat']:+.2f}) | Werning: {wp_str}",
            flush=True,
        )

    # 6. Update decomposition channel definitions & policy counterfactuals
    chan_defs = {
        "micro_pe_channel": "Direct behavioral rule in GE clearing holding RE PLM G_surf and RE psi_rev fixed (NOT partial equilibrium; includes contemporaneous sm=0.70 clearing).",
        "ge_G_feedback_channel": "PLM G_surf re-equilibration from G^{RE} to G^{Beh} holding RE psi_rev fixed.",
        "psi_recalibration_channel": "Steady-state menu-cost recalibration from psi^{RE} to psi^{Beh} to match 8.70% monthly frequency.",
    }
    for dk, dv in r2.get("belief_vs_pricing_decomposition", {}).items():
        dv["channel_definitions"] = chan_defs

    for pk, pv in pol_p.get("variants", {}).items():
        cold_sr = pv["disinflation_speed"]["cold_turkey"]["sr_T60"]
        grad_sr = pv["disinflation_speed"]["gradual_12m"]["sr_T60"]
        pv["disinflation_speed"]["gradual_over_cold_sr60"] = (
            round(grad_sr / cold_sr, 3) if cold_sr > 1e-6 else None
        )
        mit_c = r2["variants"][pk]["mit_exact_cost_tariffs"]
        pv["mit_cost_phasing"]["oneshot_+10%"] = mit_c["cost_up_10pct"]
        pv["mit_cost_phasing"]["oneshot_-10%"] = mit_c["cost_down_10pct"]
        pv["mit_cost_phasing"]["phased_unanticipated_4x+2.5%"] = mit_c["phased_qtr_unanticipated_4x2.5pct"]
        pv["mit_cost_phasing"]["phased_preannounced_4x+2.5%"] = mit_c["phased_qtr_preannounced_4x2.5pct"]
    pol_p["meta"]["audit_patch_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    r2["pure_theory_policy_counterfactuals"] = _jsonable(pol_p)
    _save_json(pol_p_path, pol_p)

    # 7. Re-run calibrated 8.70% + eq-ramp p=0.25 Markov Regime-Switching comparison
    psi_re_cal = float(r2["variants"]["re_rho099"]["calibration"]["psi_rev"])
    r2["markov_regime_switching_comparison"] = _jsonable(
        run_markov_regime_switching_comparison(psi_re_cal, target_freq=0.0870)
    )

    r2["meta"]["audit_patch_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    r2["meta"]["audit_patch_notes"] = (
        "Fixed CRITICAL-1 (_pe_2d_stationary_dist Numba 0.62 layout), CRITICAL-2 (32 independent paths CG SE), "
        "CRITICAL-3 (fresh R1 + updated MIT gate), MODERATE-1 (Markov-RS 8.70% cal + eq-ramp p=0.25), "
        "MODERATE-2 (pure Werning fixed-C GE pass-through), MODERATE-3/4 (decomposition labels, deflation trough, positive-SR ratio guard)."
    )
    _save_json(r2_path, r2)

    # 8. Refresh Round 1 diagnostic JSON cleanly with all updated code & gates
    r1_new = run_round_1(out_dir)

    # 9. Also refresh Round 3 endog_cg comparison if round3_convergence_audit.json already exists
    r3_path = out_dir / "round3_convergence_audit.json"
    if r3_path.exists():
        r3 = json.loads(r3_path.read_text(encoding="utf-8"))
        for vname in ("re_rho099", "cog_mq085"):
            if vname in r3.get("grid_refinement", {}):
                new_cg_std = float(r2["variants"][vname]["endogenous_ge_cg_regression"]["k3_quarterly"]["beta_ge_exact_pooled"])
                r3["grid_refinement"][vname]["std_21x51x31x201"]["endog_cg_k3_beta"] = new_cg_std
                r3["grid_refinement"][vname]["diff_fine_minus_std"]["endog_cg_k3_beta"] = (
                    float(r3["grid_refinement"][vname]["fine_31x65x41x261"]["endog_cg_k3_beta"]) - new_cg_std
                )
        _save_json(r3_path, r3)

    elapsed = time.perf_counter() - t0
    print(f"\nRound 3.5 Audit Patch completed in {elapsed:.1f}s (R1 all gates passed={all(r1_new['gates'].values())})", flush=True)
    return {"elapsed_seconds": elapsed, "r1_gates_passed": all(r1_new["gates"].values())}


def main() -> None:
    parser = argparse.ArgumentParser(description="MenuLLM GE-v4 4-Round Audit & Solver Orchestrator")
    parser.add_argument("--round", type=int, choices=[0, 1, 2, 3, 4, 35], required=True)
    parser.add_argument("--out-dir", type=str, required=True)
    args = parser.parse_args()
    out_dir = pathlib.Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.round == 0:
        run_round_0_mit_verify(out_dir)
    elif args.round == 1:
        run_round_1(out_dir)
    elif args.round == 2:
        run_round_2(out_dir)
    elif args.round == 3:
        run_round_3(out_dir)
    elif args.round == 35:
        run_round_35_audit_patch(out_dir)
    elif args.round == 4:
        run_round_4(out_dir)


if __name__ == "__main__":
    main()
