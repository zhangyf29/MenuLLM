"""
MenuLLM — 行为一般均衡基准求解器：Model C-Diag (诊断预期) 与 Model C-Cog (认知贴现)
======================================================================================
在完全相同的 Model C (rho099, sm=0.70) 经济环境下，实现两类单参数行为一般均衡变体，
用于与标准理性预期（RE）基准和冻结大语言模型（LLM）进行「四方赛马」定量对照：

1. Model C-Diag — 单参数诊断预期 (Bordalo et al. 2020 AER / L'Huillier, Singh & Yoo 2023 JME)
   - 唯一行为参数：theta_diag >= 0（默认 0.5；theta_diag = 0.0 时严格退化为 RE）。
   - 客观趋势信念仍按稳态公共卡尔曼滤波演化：
       z_pred = (1 - rho_z) * mu + rho_z * z_hat_{t-1}
       e_t    = dlog(S_t) - z_pred
       z_hat_t = z_pred + K_S * e_t
   - 企业在 t 期形成代表性扭曲后的诊断信念（截断在 z_grid 安全范围内）：
       z_hat_t^theta = z_hat_t + theta_diag * K_S * e_t
   - 遵循 L'Huillier-Singh-Yoo (2023) 与 Bianchi-Ilut-Saijo (2024) 的标准天真诊断预期处理：
     * 企业在 t 期把 z_hat_t^theta 作为当期趋势信念状态，读取贝尔曼最优定价策略并形成 12 个月通胀预测；
     * 贝尔曼方程内部延续价值按标准前瞻转移（不预判自身未来的诊断偏差）求解，但其感知的宏观通胀曲面
       G_surf(z_active, x) 经外层 Krusell-Smith 迭代严格与诊断定价下实际生成的市场出清通胀对齐；
     * 平稳分布 Young (2010) 迭代以客观后验 z_hat_t 作为跨期状态推进，每期新息到来后按 z_hat_t^theta
       触发实际调价与价格指数出清，再通过稳态月调价频率 8.7% 单独重校准菜单成本 psi_rev。

2. Model C-Cog — 单参数认知贴现 (Gabaix 2020 AER)
   - 唯一行为参数：m_cog in (0, 1]（默认季度 0.85 => 月度 m_cog = 0.85**(1/3) ≈ 0.947268；
     m_cog = 1.0 时严格退化为 RE）。
   - Gabaix (2020) 精确递归实现：
     * 企业在当期准确观测当前状态 (z_hat_t, c_t)，但在求解贝尔曼方程形成主观延续价值时，对下期所有
       宏观变量偏离稳态的部分施加一步认知贴现收缩 m_cog：
         z_tilde'  = mu       + m_cog * (z_next_obj  - mu)
         c_tilde'  = log_C_ss + m_cog * (c_next_obj  - log_C_ss)
         pi_tilde' = mu       + m_cog * (pi_next_obj - mu)
       并同步以感知消费 c_tilde' 评估主观随机贴现因子 beta * exp(-gamma * (c_tilde' - c_cur))，
       以感知通胀 pi_tilde' 评估下期相对价格侵蚀 rp' = rp_cur - pi_tilde'。
     * 企业特质生产率 a_t 保持客观转移矩阵 Proba（认知贴现仅作用于宏观变量偏离稳态的前瞻预期）。
     * 实际物理经济（z_t, S_t, P_t 市场出清与 Young 平稳分布）仍按客观规律演化；外层 KS 曲面
       G_surf(z_hat, x) 重新迭代收敛至认知贴现均衡，并重校准 psi_rev 使稳态月频保持 8.7%。
     * 在 12 个月通胀预测端，Gabaix 认知贴现使第 h 月趋势偏离被贴现为 (m_cog * rho_z)^h * (z_hat_t - mu)，
       从而在固定目标预期回归中内生给出正的个体斜率 beta_ind > 0（反应不足），与诊断预期的
       beta_ind < 0（过度反应）方向相反。

命令行用法：
  # 本地秒级单元测试与机制校验（不跑全分辨率 4D 重计算）
  python behavioral_ge_solver.py --mode dry-run

  # 远程 PC 全分辨率 4D 一般均衡求解（单变体或双变体）
  python behavioral_ge_solver.py --mode full --variant both --out-dir E:/_offload_jobs/behavioral_ge/out
  python behavioral_ge_solver.py --mode full --variant diag --theta-diag 0.5 --out-dir ...
  python behavioral_ge_solver.py --mode full --variant cog --m-cog-quarterly 0.85 --out-dir ...
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Tuple

import numba as nb
import numpy as np

CODE_DIR = pathlib.Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from ge_4d_persistent_solver import (
    DEFAULT_DISCRETE_MENU,
    GE4DParams,
    GE4DSolution,
    GE4DSteadyState,
    KalmanPublicResult,
    _bellman_max_4d_continuous,
    _bellman_max_4d_discrete,
    _bracket_nonuniform,
    _compute_continuation_4d,
    _compute_g_error_2d,
    _eval_re4d_policy_value,
    _extrapolate_zero_mass_2d,
    _howard_eval_4d,
    _interp2_surf,
    _interp_3d,
    _interp_w4,
    _parabolic_subgrid_max,
    _precompute_macro_transitions,
    _precompute_macro_transitions_anchored,
    _project_coarse_M_to_hist,
    _run_young_ks_sim_batch,
    _smooth_young_eval_continuous,
    _smooth_young_eval_discrete,
    _smooth_young_push_continuous,
    _smooth_young_push_discrete,
    _solve_period_clearing,
    _stadist_4d_step,
    _young_split_rp,
    build_ge4d_grids,
    build_policy_tensors,
    compute_endogenous_pi12_surfaces,
    compute_steady_state,
    compute_werning_passthrough,
    find_det_steady_state_c,
    forecast_12m_growth,
    forecast_12m_inflation_ge,
    forecast_12m_inflation_ge_lag,
    macro_aggregates_from_c,
    make_re_policy_fn,
    simulate_ge_4d_clearing,
    simulate_ge_4d_young_path,
    solve_ge_4d_unified,
    solve_mit_cost_transition,
    solve_mit_phased_unanticipated_cost,
    solve_public_kalman,
)
from info_micro_solver import (
    InfoMicroParams,
    _ols_slope,
    solve_dual_kalman,
)


ROOT_DIR = CODE_DIR.parent
DEFAULT_OUT_DIR = ROOT_DIR / "实验输出"
RE_SUMMARY_PATH = DEFAULT_OUT_DIR / "ge_benchmark_summary.json"

# Model C (rho099, sm=0.70) exact RE anchor parameters
MODEL_C_RHO099_RHO_Z: float = 0.99
MODEL_C_RHO099_SIGMA_U: float = 0.0010 * math.sqrt((1.0 - 0.99 ** 2) / (1.0 - 0.90 ** 2))
MODEL_C_RHO099_SIGMA_ETA: float = 0.0060
MODEL_C_RHO099_RE_PSI_REV: float = 0.021326

DEFAULT_THETA_DIAG: float = 0.5
DEFAULT_M_COG_QUARTERLY: float = 0.85
DEFAULT_M_COG_MONTHLY: float = DEFAULT_M_COG_QUARTERLY ** (1.0 / 3.0)  # 0.9472682371859101

C1_HISTORIES: Dict[str, List[float]] = {
    "base_flat": [0.28, 0.28, 0.28, 0.28, 0.28, 0.28],
    "one_shock_+0.6": [0.28, 0.28, 0.28, 0.28, 0.28, 0.88],
    "one_shock_+1.2": [0.28, 0.28, 0.28, 0.28, 0.28, 1.48],
    "one_shock_-0.6": [0.28, 0.28, 0.28, 0.28, 0.28, -0.32],
    "two_shocks_+0.6": [0.28, 0.28, 0.28, 0.28, 0.88, 0.88],
    "three_shocks_+0.6": [0.28, 0.28, 0.28, 0.88, 0.88, 0.88],
    "two_shocks_-0.6": [0.28, 0.28, 0.28, 0.28, -0.32, -0.32],
    "three_shocks_+1.0": [0.28, 0.28, 0.28, 1.28, 1.28, 1.28],
}

C2_INIT_RPS: Tuple[float, ...] = (-0.06, -0.04, -0.02, 0.00, 0.02, 0.04)


def model_c_rho099_params(
    psi_rev: float = MODEL_C_RHO099_RE_PSI_REV,
    action_mode: str = "continuous",
) -> GE4DParams:
    """构造与 Model C (rho099, sm=0.70) 完全一致的基础经济参数。"""
    return GE4DParams(
        theta=4.0,
        psi=0.0,
        gamma=1.0,
        flex_ss_l=1.0 / 3.0,
        beta=0.96 ** (1.0 / 12.0),
        sm=0.70,
        mu=0.0028,
        rho_z=MODEL_C_RHO099_RHO_Z,
        sigma_u=MODEL_C_RHO099_SIGMA_U,
        sigma_eta=MODEL_C_RHO099_SIGMA_ETA,
        rho_a=0.70,
        sigma_nu=0.0415,
        psi_rev=psi_rev,
        action_mode=action_mode,
    )


@dataclass
class BehavioralGE4DParams:
    variant: str = "re"  # "re", "diag", "cog", or custom
    ge: GE4DParams = field(default_factory=model_c_rho099_params)
    theta_diag: float = 0.0
    m_cog: float = 1.0  # Monthly cognitive discounting factor in (0, 1]
    diag_j_lag: int = 1  # Diagnostic reference lag J (1=monthly, 3=quarterly BGMS/LSY)


@dataclass
class BehavioralGE4DSolution:
    variant: str
    theta_diag: float
    m_cog: float
    sol: GE4DSolution
    freq_Q: float
    mean_abs_dp_Q: float
    var_c_Q_x1e4: float
    diag_j_lag: int = 1


def forecast_12m_behavioral(
    z_act: np.ndarray,
    p: GE4DParams,
    m_cog: float = 1.0,
) -> np.ndarray:
    """给定当期有效趋势信念 z_act（RE/Cog 为 z_hat，Diag 为 z_hat^theta），返回未来 12 个月通胀预测。

    Gabaix (2020): E_t^BR[pi_{t+h} - mu] = (m_cog * rho_z)^h * (z_act - mu), h = 1..12.
    当 m_cog == 1.0 时严格退化为 forecast_12m_growth(z_act, p)。
    """
    z_arr = np.asarray(z_act, dtype=np.float64)
    if p.rho_z <= 0.0 or p.sigma_u <= 0.0:
        return np.full_like(z_arr, 12.0 * p.mu, dtype=np.float64)
    if m_cog == 1.0:
        return forecast_12m_growth(z_arr, p)
    rho_eff = m_cog * p.rho_z
    if abs(1.0 - rho_eff) < 1e-12:
        mult = 12.0
    else:
        mult = rho_eff * (1.0 - rho_eff ** 12) / (1.0 - rho_eff)
    return 12.0 * p.mu + mult * (z_arr - p.mu)


# =============================================================================
# 1. Numba 内核：行为宏观转移核（认知贴现）与诊断预期 Young 平稳分布引擎
# =============================================================================


@nb.njit(cache=True)
def _precompute_macro_transitions_behavioral(
    z_grid: np.ndarray,
    rad_grid: np.ndarray,
    e_nodes: np.ndarray,
    e_weights: np.ndarray,
    G_surf: np.ndarray,
    mu: float,
    rho_z: float,
    K_S: float,
    beta: float,
    gamma: float,
    log_c_ss: float,
    m_cog: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """预计算所有 (iz, ir, m) 宏观转移权重与贴现因子（支持 Gabaix 2020 一步认知贴现 m_cog）。

    当 m_cog == 1.0 时与 ge_4d_persistent_solver._precompute_macro_transitions 逐位等价。
    当 m_cog < 1.0 时，企业对下期宏观变量偏离稳态的部分按 m_cog 收缩：
        z_tilde'  = mu       + m_cog * (z_next_obj  - mu)
        c_tilde'  = log_c_ss + m_cog * (c_next_obj  - log_c_ss)
        pi_tilde' = mu       + m_cog * (pi_next_obj - mu)
        sdf_tilde = beta * exp(-gamma * (c_tilde' - c_cur))
    """
    n_z = z_grid.shape[0]
    n_rad = rad_grid.shape[0]
    n_e = e_nodes.shape[0]

    iz_lo = np.empty((n_z, n_rad, n_e), dtype=np.int32)
    wz_arr = np.empty((n_z, n_rad, n_e), dtype=np.float64)
    ir_lo = np.empty((n_z, n_rad, n_e), dtype=np.int32)
    wr_arr = np.empty((n_z, n_rad, n_e), dtype=np.float64)
    pi_arr = np.empty((n_z, n_rad, n_e), dtype=np.float64)
    sdf_w = np.empty((n_z, n_rad, n_e), dtype=np.float64)

    for iz in range(n_z):
        z_pred = (1.0 - rho_z) * mu + rho_z * z_grid[iz]
        for ir in range(n_rad):
            c_cur = rad_grid[ir]
            for m in range(n_e):
                e = e_nodes[m]
                ds = z_pred + e
                z_next_obj = z_pred + K_S * e
                x_next = c_cur + ds
                pi_next_obj = _interp2_surf(z_next_obj, x_next, G_surf, z_grid, rad_grid)
                c_next_obj = x_next - pi_next_obj

                if m_cog == 1.0:
                    z_next = z_next_obj
                    c_next = c_next_obj
                    pi_next = pi_next_obj
                else:
                    z_next = mu + m_cog * (z_next_obj - mu)
                    c_next = log_c_ss + m_cog * (c_next_obj - log_c_ss)
                    pi_next = mu + m_cog * (pi_next_obj - mu)

                sdf = beta * math.exp(-gamma * (c_next - c_cur))

                jz, wz = _bracket_nonuniform(z_next, z_grid)
                jr, wr = _bracket_nonuniform(c_next, rad_grid)
                iz_lo[iz, ir, m] = jz
                wz_arr[iz, ir, m] = wz
                ir_lo[iz, ir, m] = jr
                wr_arr[iz, ir, m] = wr
                pi_arr[iz, ir, m] = pi_next
                sdf_w[iz, ir, m] = sdf * e_weights[m]
    return iz_lo, wz_arr, ir_lo, wr_arr, pi_arr, sdf_w


@nb.njit(cache=True)
def _interp_w4_exact_a(
    jz: int,
    wz: float,
    jr: int,
    wr: float,
    ja: int,
    rp: float,
    rp_grid: np.ndarray,
    W4: np.ndarray,
    single_z: bool,
) -> float:
    jp, wp = _bracket_nonuniform(rp, rp_grid)
    w00 = (1.0 - wr) * (1.0 - wp)
    w01 = (1.0 - wr) * wp
    w10 = wr * (1.0 - wp)
    w11 = wr * wp
    v0 = (
        w00 * W4[jz, jr, ja, jp]
        + w01 * W4[jz, jr, ja, jp + 1]
        + w10 * W4[jz, jr + 1, ja, jp]
        + w11 * W4[jz, jr + 1, ja, jp + 1]
    )
    if single_z:
        return v0
    v1 = (
        w00 * W4[jz + 1, jr, ja, jp]
        + w01 * W4[jz + 1, jr, ja, jp + 1]
        + w10 * W4[jz + 1, jr + 1, ja, jp]
        + w11 * W4[jz + 1, jr + 1, ja, jp + 1]
    )
    return (1.0 - wz) * v0 + wz * v1


@nb.njit(cache=True)
def _interp_3d_exact_a(
    jz: int,
    wz: float,
    jr: int,
    wr: float,
    ja: int,
    T3: np.ndarray,
    single_z: bool,
) -> float:
    v0 = (1.0 - wr) * T3[jz, jr, ja] + wr * T3[jz, jr + 1, ja]
    if single_z:
        return v0
    v1 = (1.0 - wr) * T3[jz + 1, jr, ja] + wr * T3[jz + 1, jr + 1, ja]
    return (1.0 - wz) * v0 + wz * v1


@nb.njit(parallel=True, cache=True)
def _precompute_diag_policy_tables(
    z_grid: np.ndarray,
    rad_grid: np.ndarray,
    rp_grid: np.ndarray,
    e_nodes: np.ndarray,
    G_surf: np.ndarray,
    W4: np.ndarray,
    Vadj3: np.ndarray,
    RPstar3: np.ndarray,
    menucost_rad: np.ndarray,
    menu: np.ndarray,
    discrete: bool,
    mu: float,
    rho_z: float,
    K_S: float,
    theta_diag: float,
) -> Tuple[
    np.ndarray, np.ndarray,
    np.ndarray, np.ndarray,
    np.ndarray, np.ndarray,
    np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray,
]:
    """为诊断预期平稳分布预计算 (iz_obj, ir, m) 宏观转移与按 z_diag 评估的调价映射表。

    在每个 KS 外层迭代仅需调用一次；随后 Young 迭代直接查表推进 Q_post(z_obj, c, a, rp_post)，
    同时保留客观状态演化与诊断信念定价的严格分离。
    """
    n_z = z_grid.shape[0]
    n_rad = rad_grid.shape[0]
    n_e = e_nodes.shape[0]
    n_a = W4.shape[2]
    n_rp = rp_grid.shape[0]
    n_m = menu.shape[0]
    single_z = (n_z == 1)
    z_lo_b = z_grid[0]
    z_hi_b = z_grid[n_z - 1]
    rp_lo_b = rp_grid[0]
    rp_hi_b = rp_grid[n_rp - 1]

    jz_obj = np.empty((n_z, n_rad, n_e), dtype=np.int32)
    wz_obj = np.empty((n_z, n_rad, n_e), dtype=np.float64)
    jz_diag = np.empty((n_z, n_rad, n_e), dtype=np.int32)
    wz_diag = np.empty((n_z, n_rad, n_e), dtype=np.float64)
    jx_arr = np.empty((n_z, n_rad, n_e), dtype=np.int32)
    wx_arr = np.empty((n_z, n_rad, n_e), dtype=np.float64)
    jc_arr = np.empty((n_z, n_rad, n_e), dtype=np.int32)
    wc_arr = np.empty((n_z, n_rad, n_e), dtype=np.float64)
    pi_diag_arr = np.empty((n_z, n_rad, n_e), dtype=np.float64)

    for iz in range(n_z):
        z_pred = (1.0 - rho_z) * mu + rho_z * z_grid[iz]
        for ir in range(n_rad):
            c_cur = rad_grid[ir]
            for m in range(n_e):
                e = e_nodes[m]
                z_o = z_pred + K_S * e
                z_d = z_o + theta_diag * K_S * e
                if z_d < z_lo_b:
                    z_d = z_lo_b
                elif z_d > z_hi_b:
                    z_d = z_hi_b
                x_n = c_cur + z_pred + e
                pi_n = _interp2_surf(z_d, x_n, G_surf, z_grid, rad_grid)
                c_n = x_n - pi_n

                jzo, wzo = _bracket_nonuniform(z_o, z_grid)
                jzd, wzd = _bracket_nonuniform(z_d, z_grid)
                jx, wx = _bracket_nonuniform(x_n, rad_grid)
                jc, wc = _bracket_nonuniform(c_n, rad_grid)

                jz_obj[iz, ir, m] = jzo
                wz_obj[iz, ir, m] = wzo
                jz_diag[iz, ir, m] = jzd
                wz_diag[iz, ir, m] = wzd
                jx_arr[iz, ir, m] = jx
                wx_arr[iz, ir, m] = wx
                jc_arr[iz, ir, m] = jc
                wc_arr[iz, ir, m] = wc
                pi_diag_arr[iz, ir, m] = pi_n

    jp_map = np.empty((n_z, n_rad, n_e, n_a, n_rp), dtype=np.int16)
    wp_map = np.empty((n_z, n_rad, n_e, n_a, n_rp), dtype=np.float64)
    adj_map = np.empty((n_z, n_rad, n_e, n_a, n_rp), dtype=np.uint8)
    abs_dp_map = np.empty((n_z, n_rad, n_e, n_a, n_rp), dtype=np.float64)

    for ja in nb.prange(n_a):
        for iz in range(n_z):
            for ir in range(n_rad):
                for m in range(n_e):
                    jzd = jz_diag[iz, ir, m]
                    wzd = wz_diag[iz, ir, m]
                    jc = jc_arr[iz, ir, m]
                    wc = wc_arr[iz, ir, m]
                    pi_n = pi_diag_arr[iz, ir, m]
                    mc = (1.0 - wc) * menucost_rad[jc] + wc * menucost_rad[jc + 1]

                    if not discrete:
                        v_adj = _interp_3d_exact_a(jzd, wzd, jc, wc, ja, Vadj3, single_z)
                        rp_star = _interp_3d_exact_a(jzd, wzd, jc, wc, ja, RPstar3, single_z)
                        jp_star, wp_star = _bracket_nonuniform(rp_star, rp_grid)
                        for irp in range(n_rp):
                            rp_pre = rp_grid[irp] - pi_n
                            v_stay = _interp_w4_exact_a(jzd, wzd, jc, wc, ja, rp_pre, rp_grid, W4, single_z)
                            if v_adj > v_stay:
                                jp_map[iz, ir, m, ja, irp] = jp_star
                                wp_map[iz, ir, m, ja, irp] = wp_star
                                adj_map[iz, ir, m, ja, irp] = 1
                                abs_dp_map[iz, ir, m, ja, irp] = abs(rp_star - rp_pre)
                            else:
                                jp_s, wp_s = _bracket_nonuniform(rp_pre, rp_grid)
                                jp_map[iz, ir, m, ja, irp] = jp_s
                                wp_map[iz, ir, m, ja, irp] = wp_s
                                adj_map[iz, ir, m, ja, irp] = 0
                                abs_dp_map[iz, ir, m, ja, irp] = 0.0
                    else:
                        for irp in range(n_rp):
                            rp_pre = rp_grid[irp] - pi_n
                            best_v = _interp_w4_exact_a(jzd, wzd, jc, wc, ja, rp_pre, rp_grid, W4, single_z)
                            best_rp = rp_pre
                            best_d = 0
                            for im in range(n_m):
                                dp = menu[im]
                                if abs(dp) < 1e-12:
                                    continue
                                rc = rp_pre + dp
                                if rc < rp_lo_b:
                                    rc = rp_lo_b
                                elif rc > rp_hi_b:
                                    rc = rp_hi_b
                                v_c = _interp_w4_exact_a(jzd, wzd, jc, wc, ja, rc, rp_grid, W4, single_z) - mc
                                if v_c > best_v:
                                    best_v = v_c
                                    best_rp = rc
                                    best_d = 1
                            jp_b, wp_b = _bracket_nonuniform(best_rp, rp_grid)
                            jp_map[iz, ir, m, ja, irp] = jp_b
                            wp_map[iz, ir, m, ja, irp] = wp_b
                            adj_map[iz, ir, m, ja, irp] = best_d
                            abs_dp_map[iz, ir, m, ja, irp] = abs(best_rp - rp_pre) if best_d == 1 else 0.0

    return (
        jz_obj, wz_obj, jz_diag, wz_diag, jx_arr, wx_arr, jc_arr, wc_arr,
        jp_map, wp_map, adj_map, abs_dp_map,
    )


@nb.njit(parallel=True, cache=True)
def _stadist_4d_diag_step(
    Q_post: np.ndarray,     # (N_z, N_rad, N_a, N_rp) end-of-period post-pricing dist on (z_obj, c, a, rp_post)
    Proba: np.ndarray,
    e_weights: np.ndarray,
    jz_obj: np.ndarray,
    wz_obj: np.ndarray,
    jc_arr: np.ndarray,
    wc_arr: np.ndarray,
    jp_map: np.ndarray,
    wp_map: np.ndarray,
    Q_a: np.ndarray,
    Q_new: np.ndarray,
) -> float:
    """诊断预期下的 Young (2010) 4D 平稳分布一步推进（状态为期末调价后分布 Q_post）。"""
    n_z, n_rad, n_a, n_rp = Q_post.shape
    n_e = e_weights.shape[0]
    single_z = (n_z == 1)

    # 1. Apply idiosyncratic productivity transition Proba
    for idx in nb.prange(n_z * n_rad):
        iz = idx // n_rad
        ir = idx - iz * n_rad
        for ja in range(n_a):
            for irp in range(n_rp):
                Q_a[iz, ir, ja, irp] = 0.0
        for ia in range(n_a):
            for irp in range(n_rp):
                q = Q_post[iz, ir, ia, irp]
                if q > 1e-15:
                    for ja in range(n_a):
                        Q_a[iz, ir, ja, irp] += q * Proba[ia, ja]

    # 2. Push macro shock e' and apply diagnostic pricing policy (parallel over ja — zero race condition)
    for ja in nb.prange(n_a):
        for jz in range(n_z):
            for jc in range(n_rad):
                for jp in range(n_rp):
                    Q_new[jz, jc, ja, jp] = 0.0
        for iz in range(n_z):
            for ir in range(n_rad):
                for m in range(n_e):
                    we = e_weights[m]
                    jzo = jz_obj[iz, ir, m]
                    wzo = wz_obj[iz, ir, m]
                    jc = jc_arr[iz, ir, m]
                    wc = wc_arr[iz, ir, m]
                    tz0 = 1.0 if single_z else (1.0 - wzo)
                    tz1 = 0.0 if single_z else wzo
                    tc0 = 1.0 - wc
                    tc1 = wc
                    for irp in range(n_rp):
                        q = Q_a[iz, ir, ja, irp] * we
                        if q > 1e-15:
                            jp = int(jp_map[iz, ir, m, ja, irp])
                            wp = float(wp_map[iz, ir, m, ja, irp])
                            tp0 = 1.0 - wp
                            tp1 = wp
                            q00 = q * tz0 * tc0
                            q01 = q * tz0 * tc1
                            Q_new[jzo, jc, ja, jp] += q00 * tp0
                            Q_new[jzo, jc, ja, jp + 1] += q00 * tp1
                            Q_new[jzo, jc + 1, ja, jp] += q01 * tp0
                            Q_new[jzo, jc + 1, ja, jp + 1] += q01 * tp1
                            if not single_z:
                                q10 = q * tz1 * tc0
                                q11 = q * tz1 * tc1
                                Q_new[jzo + 1, jc, ja, jp] += q10 * tp0
                                Q_new[jzo + 1, jc, ja, jp + 1] += q10 * tp1
                                Q_new[jzo + 1, jc + 1, ja, jp] += q11 * tp0
                                Q_new[jzo + 1, jc + 1, ja, jp + 1] += q11 * tp1

    tot_q = 0.0
    for iz in range(n_z):
        for ir in range(n_rad):
            for ia in range(n_a):
                for irp in range(n_rp):
                    tot_q += Q_new[iz, ir, ia, irp]
    if tot_q > 0.0 and abs(tot_q - 1.0) > 1e-12:
        inv_q = 1.0 / tot_q
        for idx in nb.prange(n_z * n_rad):
            iz = idx // n_rad
            ir = idx - iz * n_rad
            for ia in range(n_a):
                for irp in range(n_rp):
                    Q_new[iz, ir, ia, irp] *= inv_q

    sup_d = 0.0
    for iz in range(n_z):
        for ir in range(n_rad):
            for ia in range(n_a):
                for irp in range(n_rp):
                    d = abs(Q_new[iz, ir, ia, irp] - Q_post[iz, ir, ia, irp])
                    if d > sup_d:
                        sup_d = d
    return sup_d


@nb.njit(parallel=True, cache=True)
def _build_diag_preG_and_stats(
    Q_post: np.ndarray,
    Proba: np.ndarray,
    e_weights: np.ndarray,
    jz_diag: np.ndarray,
    wz_diag: np.ndarray,
    jx_arr: np.ndarray,
    wx_arr: np.ndarray,
    adj_map: np.ndarray,
    abs_dp_map: np.ndarray,
    Q_a: np.ndarray,
    Q_preG_diag: np.ndarray,
) -> Tuple[float, float]:
    """在 Q_post 收敛后做一次扫描，构造按 (z_diag, x) 索引的 Q_preG_diag 并计算 (freq_Q, mean_abs_dp_Q)。"""
    n_z, n_rad, n_a, n_rp = Q_post.shape
    n_e = e_weights.shape[0]
    single_z = (n_z == 1)

    for idx in nb.prange(n_z * n_rad):
        iz = idx // n_rad
        ir = idx - iz * n_rad
        for ja in range(n_a):
            for irp in range(n_rp):
                Q_a[iz, ir, ja, irp] = 0.0
        for ia in range(n_a):
            for irp in range(n_rp):
                q = Q_post[iz, ir, ia, irp]
                if q > 1e-15:
                    for ja in range(n_a):
                        Q_a[iz, ir, ja, irp] += q * Proba[ia, ja]

    freq_per_a = np.zeros(n_a, dtype=np.float64)
    dp_per_a = np.zeros(n_a, dtype=np.float64)

    for ja in nb.prange(n_a):
        for jz in range(n_z):
            for jx in range(n_rad):
                for irp in range(n_rp):
                    Q_preG_diag[jz, jx, ja, irp] = 0.0
        for iz in range(n_z):
            for ir in range(n_rad):
                for m in range(n_e):
                    we = e_weights[m]
                    jzd = jz_diag[iz, ir, m]
                    wzd = wz_diag[iz, ir, m]
                    jx = jx_arr[iz, ir, m]
                    wx = wx_arr[iz, ir, m]
                    for irp in range(n_rp):
                        q = Q_a[iz, ir, ja, irp] * we
                        if q > 1e-15:
                            if single_z:
                                Q_preG_diag[0, jx, ja, irp] += q * (1.0 - wx)
                                Q_preG_diag[0, jx + 1, ja, irp] += q * wx
                            else:
                                Q_preG_diag[jzd, jx, ja, irp] += q * (1.0 - wzd) * (1.0 - wx)
                                Q_preG_diag[jzd, jx + 1, ja, irp] += q * (1.0 - wzd) * wx
                                Q_preG_diag[jzd + 1, jx, ja, irp] += q * wzd * (1.0 - wx)
                                Q_preG_diag[jzd + 1, jx + 1, ja, irp] += q * wzd * wx
                            if adj_map[iz, ir, m, ja, irp] == 1:
                                freq_per_a[ja] += q
                                dp_per_a[ja] += q * float(abs_dp_map[iz, ir, m, ja, irp])

    freq_tot = 0.0
    dp_tot = 0.0
    for ja in range(n_a):
        freq_tot += freq_per_a[ja]
        dp_tot += dp_per_a[ja]
    mean_abs_dp = dp_tot / max(freq_tot, 1e-12)
    return freq_tot, mean_abs_dp


# =============================================================================
# 2. 核心 4D 行为一般均衡求解器 (RE / Model C-Diag / Model C-Cog 统一入口)
# =============================================================================


def solve_behavioral_ge_4d(
    bparams: BehavioralGE4DParams,
    verbose: bool = True,
    G_init: Optional[np.ndarray] = None,
    V_init: Optional[np.ndarray] = None,
) -> BehavioralGE4DSolution:
    """求解 4D 行为一般均衡模型（支持 RE、Model C-Diag 与 Model C-Cog，默认走 GE-v4 零扩散 Young 引擎）。"""
    p = bparams.ge
    theta_diag = float(bparams.theta_diag)
    m_cog = float(bparams.m_cog)
    diag_j_lag = max(1, int(bparams.diag_j_lag))

    if p.ks_solver != "legacy_4d":
        ge_sol = solve_ge_4d_unified(
            p,
            theta_diag=theta_diag,
            m_cog=m_cog,
            diag_j_lag=diag_j_lag,
            tag=f"Beh-GE {bparams.variant}",
            verbose=verbose,
            G_init=G_init,
            V_init=V_init,
        )
        return BehavioralGE4DSolution(
            variant=bparams.variant,
            theta_diag=theta_diag,
            m_cog=m_cog,
            sol=ge_sol,
            freq_Q=ge_sol.sim_freq,
            mean_abs_dp_Q=ge_sol.sim_abs_dp,
            var_c_Q_x1e4=ge_sol.act_var_c_x1e4,
            diag_j_lag=diag_j_lag,
        )

    t0 = time.perf_counter()
    ss = compute_steady_state(p)
    kal = solve_public_kalman(p)
    g = build_ge4d_grids(p, ss, kal)

    z_grid, rad_grid, a_grid, rp_grid = g["z_grid"], g["rad_grid"], g["a_grid"], g["rp_grid"]
    e_nodes, e_weights = g["e_nodes"], g["e_weights"]
    Proba, rPi, menucost_rad = g["Proba"], g["rPi"], g["menucost_rad"]
    n_z, n_rad, n_a, n_rp = z_grid.shape[0], rad_grid.shape[0], a_grid.shape[0], rp_grid.shape[0]
    menu_arr = np.asarray(p.discrete_menu, dtype=np.float64)
    is_discrete = (p.action_mode == "discrete_11")

    G_surf = (
        p.mu
        + 0.25 * (rad_grid[None, :] - ss.log_C_ss)
        + 0.45 * (z_grid[:, None] - p.mu)
    )
    G_surf = np.ascontiguousarray(G_surf, dtype=np.float64)

    V = np.broadcast_to(rPi[None, :, :, :] / (1.0 - p.beta), (n_z, n_rad, n_a, n_rp)).copy()
    V_prev = V.copy()
    W_a = np.empty_like(V)
    EV = np.empty_like(V)
    F_rp = np.broadcast_to(rp_grid[None, None, None, :], (n_z, n_rad, n_a, n_rp)).copy()
    d_pol = np.zeros((n_z, n_rad, n_a, n_rp), dtype=np.uint8)

    Q_dist = np.full((n_z, n_rad, n_a, n_rp), 1.0 / (n_z * n_rad * n_a * n_rp), dtype=np.float64)
    Q_a = np.empty_like(Q_dist)
    Q_preG = np.empty_like(Q_dist)
    Q_tmp = np.empty_like(Q_dist)

    bellman_res = 1.0
    max_g_err = 1.0
    w_g_err = 1.0
    G_err = np.zeros_like(G_surf)
    ks_iters = 0
    freq_Q = 0.0
    mean_abs_dp_Q = 0.0
    c_ss_det = ss.log_C_ss

    for ks_it in range(1, p.max_ks_iters + 1):
        ks_iters = ks_it
        c_ss_det = find_det_steady_state_c(G_surf, z_grid, rad_grid, p.mu, c_ss_det)
        iz_lo, wz_arr, ir_lo, wr_arr, pi_arr, sdf_w = _precompute_macro_transitions_behavioral(
            z_grid, rad_grid, e_nodes, e_weights, G_surf,
            p.mu, p.rho_z, kal.K_S, p.beta, p.gamma, c_ss_det, m_cog,
        )

        # 1. VFI with Howard acceleration
        v_tol = 1e-6 * ss.FlexSSY / (1.0 - p.beta)
        for _ in range(1, 200):
            V_prev[:] = V
            _compute_continuation_4d(
                V, Proba, rp_grid, iz_lo, wz_arr, ir_lo, wr_arr, pi_arr, sdf_w, W_a, EV,
            )
            if p.action_mode == "continuous":
                _bellman_max_4d_continuous(rPi, menucost_rad, EV, rp_grid, V, F_rp, d_pol)
            elif p.action_mode == "discrete_11":
                _bellman_max_4d_discrete(rPi, menucost_rad, EV, rp_grid, menu_arr, V, F_rp, d_pol)
            else:
                raise ValueError(f"Unknown action_mode: {p.action_mode}")

            bellman_res = float(np.max(np.abs(V - V_prev)))
            if bellman_res < v_tol:
                break
            for _ in range(8):
                _compute_continuation_4d(
                    V, Proba, rp_grid, iz_lo, wz_arr, ir_lo, wr_arr, pi_arr, sdf_w, W_a, EV,
                )
                _howard_eval_4d(rPi, menucost_rad, EV, rp_grid, F_rp, d_pol, V)

        # 2. Stationary distribution via unified single-split low-dissipation Young (2010) kernel
        #    (all three models RE / Diag / Cog use identical Young dissipation and parabolic subgrid RP*)
        q_tol = 1e-9
        W4 = np.ascontiguousarray(rPi[None, :, :, :] + EV)
        if is_discrete:
            best_k = np.argmax(W4, axis=3)
            Vadj3 = np.ascontiguousarray(np.max(W4, axis=3) - menucost_rad[None, :, None])
            RPstar3 = np.ascontiguousarray(rp_grid[best_k])
        else:
            w_max, rp_star = _parabolic_subgrid_max(W4, rp_grid)
            Vadj3 = np.ascontiguousarray(w_max - menucost_rad[None, :, None])
            RPstar3 = np.ascontiguousarray(rp_star)

        (
            jz_obj, wz_obj, jz_diag, wz_diag, jx_arr, wx_arr, jc_arr, wc_arr,
            jp_map, wp_map, adj_map, abs_dp_map,
        ) = _precompute_diag_policy_tables(
            z_grid, rad_grid, rp_grid, e_nodes, G_surf,
            W4, Vadj3, RPstar3, menucost_rad, menu_arr, is_discrete,
            p.mu, p.rho_z, kal.K_S, theta_diag,
        )
        for _ in range(600):
            sup_q = _stadist_4d_diag_step(
                Q_dist, Proba, e_weights,
                jz_obj, wz_obj, jc_arr, wc_arr, jp_map, wp_map,
                Q_a, Q_tmp,
            )
            Q_dist, Q_tmp = Q_tmp, Q_dist
            if sup_q < q_tol:
                break
        freq_Q, mean_abs_dp_Q = _build_diag_preG_and_stats(
            Q_dist, Proba, e_weights,
            jz_diag, wz_diag, jx_arr, wx_arr, adj_map, abs_dp_map,
            Q_a, Q_preG,
        )

        # 3. 2D equilibrium residual on G_surf(z_active, x) and damped KS update
        G_err, w_mass = _compute_g_error_2d(Q_preG, F_rp, G_surf, rad_grid, rp_grid, p.theta)
        valid_mask = w_mass > 1e-4
        max_g_err = float(np.max(np.abs(G_err[valid_mask]))) if np.any(valid_mask) else 0.0
        w_g_err = float(np.sum(w_mass * np.abs(G_err)))

        q_c = Q_dist.sum(axis=(0, 2, 3))
        e_c = float(np.sum(q_c * rad_grid))
        var_c_Q_x1e4 = float(np.sum(q_c * (rad_grid - e_c) ** 2)) * 1e4

        if verbose:
            print(
                f"  [Beh-GE {bparams.variant} | {p.action_mode} | th={theta_diag:.2f}, m={m_cog:.4f}] "
                f"KS {ks_it:2d}: w|G_err|={w_g_err:.6f}, max|G_err|={max_g_err:.6f}, "
                f"freqQ={freq_Q*100:.2f}%, VarQ={var_c_Q_x1e4:.4f}e-4",
                flush=True,
            )

        if w_g_err < p.ks_tol and max_g_err < 4.0 * p.ks_tol:
            break

        G_target = G_surf + G_err
        G_target = _extrapolate_zero_mass_2d(G_target, w_mass, rad_grid, z_grid)
        G_surf = (1.0 - p.ks_damp) * G_surf + p.ks_damp * G_target

    elapsed = time.perf_counter() - t0
    q_c = Q_dist.sum(axis=(0, 2, 3))
    e_c = float(np.sum(q_c * rad_grid))
    var_c_Q_x1e4 = float(np.sum(q_c * (rad_grid - e_c) ** 2)) * 1e4

    ge_sol = GE4DSolution(
        params=p, ss=ss, kalman=kal,
        z_grid=z_grid, rad_grid=rad_grid, a_grid=a_grid, rp_grid=rp_grid,
        Proba=Proba, G_surf=G_surf, G_err=G_err, V=V, F_rp=F_rp, d_pol=d_pol,
        Q_dist=Q_dist, ks_iters=ks_iters, max_g_err=max_g_err,
        weighted_g_err=w_g_err, bellman_residual=bellman_res, solve_seconds=elapsed,
        EV=EV.copy(),
    )
    return BehavioralGE4DSolution(
        variant=bparams.variant,
        theta_diag=theta_diag,
        m_cog=m_cog,
        sol=ge_sol,
        freq_Q=freq_Q,
        mean_abs_dp_Q=mean_abs_dp_Q,
        var_c_Q_x1e4=var_c_Q_x1e4,
    )


# =============================================================================
# 3. 行为一般均衡精确出清仿真引擎（面板 + 无噪 Young 路径）
# =============================================================================


def simulate_behavioral_clearing(
    bsol: BehavioralGE4DSolution,
    dS_path: np.ndarray,
    common_cost_path: Optional[np.ndarray] = None,
    n_firms: int = 3000,
    seed: int = 42,
    policy_fn: Optional[Callable] = None,
) -> dict:
    """行为一般均衡逐期一维市场出清面板仿真引擎（严格嵌套 simulate_ge_4d_clearing）。"""
    sol = bsol.sol
    p = sol.params
    kal = sol.kalman
    theta_diag = bsol.theta_diag
    m_cog = bsol.m_cog

    T = int(dS_path.shape[0])
    if common_cost_path is None:
        common_cost_path = np.zeros(T, dtype=np.float64)
    if policy_fn is None:
        policy_fn = make_re_policy_fn(sol)

    rng = np.random.default_rng(seed)
    sigma_a = p.sigma_nu / math.sqrt(1.0 - p.rho_a ** 2)
    a_i = rng.normal(0.0, sigma_a, size=n_firms)
    log_p_i = np.zeros(n_firms, dtype=np.float64)

    log_P = 0.0
    log_S = sol.c_ss_det if math.isfinite(sol.c_ss_det) else sol.ss.log_C_ss
    z_hat = p.mu
    z_lo_b = float(sol.z_grid[0])
    z_hi_b = float(sol.z_grid[-1])
    j_lag = max(1, int(getattr(bsol, "diag_j_lag", 1)))
    rho_j = p.rho_z ** j_lag
    z_ring = np.full(j_lag + 1, p.mu, dtype=np.float64)

    keys = (
        "c", "pi", "log_P", "z_hat", "z_act", "f12", "f12_pi", "f12_dS",
        "freq", "frac_up", "mean_abs_dp", "mean_dp_nz", "off_menu_frac",
    )
    hist = {k: np.empty(T, dtype=np.float64) for k in keys}
    menu = np.asarray(p.discrete_menu, dtype=np.float64)

    for t in range(T):
        a_i = p.rho_a * a_i + p.sigma_nu * rng.standard_normal(n_firms)
        tau_t = float(common_cost_path[t])
        ds_t = float(dS_path[t])
        log_S += ds_t

        z_pred = (1.0 - p.rho_z) * p.mu + p.rho_z * z_hat
        e_t = ds_t - z_pred
        z_hat = z_pred + kal.K_S * e_t
        if theta_diag != 0.0:
            if j_lag == 1:
                z_ref = z_pred
            else:
                z_prev_j = float(z_ring[(t - j_lag) % (j_lag + 1)]) if t >= j_lag else p.mu
                z_ref = (1.0 - rho_j) * p.mu + rho_j * z_prev_j
            z_act = min(max(z_hat + theta_diag * (z_hat - z_ref), z_lo_b), z_hi_b)
        else:
            z_act = z_hat
        z_ring[t % (j_lag + 1)] = z_hat

        x_eff = log_S - log_P + tau_t
        pi_guess = float(_interp2_surf(z_act, x_eff, sol.G_surf, sol.z_grid, sol.rad_grid))

        def price_residual(pi_cand: float) -> float:
            log_P_cand = log_P + pi_cand
            rp_new, _ = policy_fn(z_act, (log_S - log_P_cand) + tau_t, a_i, log_p_i - log_P_cand)
            agg = float(np.mean(np.exp((1.0 - p.theta) * rp_new)))
            return math.log(max(agg, 1e-300)) / (1.0 - p.theta)

        pi_star = _solve_period_clearing(price_residual, pi_guess)
        log_P_new = log_P + pi_star
        c_t = log_S - log_P_new
        rp_pre = log_p_i - log_P_new
        rp_new, adj = policy_fn(z_act, c_t + tau_t, a_i, rp_pre)

        log_p_new = log_P_new + rp_new
        dp = log_p_new - log_p_i
        log_p_i = log_p_new
        log_P = log_P_new

        adj_mask = adj == 1
        hist["c"][t] = c_t
        hist["pi"][t] = pi_star
        hist["log_P"][t] = log_P
        hist["z_hat"][t] = z_hat
        hist["z_act"][t] = z_act
        hist["freq"][t] = float(np.mean(adj_mask))
        if np.any(adj_mask):
            dp_nz = dp[adj_mask]
            hist["frac_up"][t] = float(np.mean(dp_nz > 0.0))
            hist["mean_abs_dp"][t] = float(np.mean(np.abs(dp_nz)))
            hist["mean_dp_nz"][t] = float(np.mean(dp_nz))
            dist_menu = np.min(np.abs(dp_nz[:, None] - menu[None, :]), axis=1)
            hist["off_menu_frac"][t] = float(np.mean(dist_menu > 1e-9))
        else:
            hist["frac_up"][t] = 0.5
            hist["mean_abs_dp"][t] = 0.0
            hist["mean_dp_nz"][t] = 0.0
            hist["off_menu_frac"][t] = 0.0

    hist["f12_dS"] = forecast_12m_behavioral(hist["z_act"], p, m_cog=m_cog)
    hist["f12_pi"] = forecast_12m_inflation_ge(hist["z_act"], hist["c"], sol, m_cog=m_cog)
    hist["f12"] = hist["f12_pi"]
    return hist


def simulate_behavioral_young_path(
    bsol: BehavioralGE4DSolution,
    dS_path: np.ndarray,
    common_cost_path: Optional[np.ndarray] = None,
    n_burn: int = 240,
    policy_fn: Optional[Callable] = None,
    n_rp_hist: int = 641,
) -> dict:
    """无蒙特卡洛噪声的确定性宏观路径行为一般均衡（独立加密细网格 n_rp_hist=641 + 连续子格阈值切分）。"""
    sol = bsol.sol
    p = sol.params
    kal = sol.kalman
    theta_diag = bsol.theta_diag
    m_cog = bsol.m_cog

    use_smooth_cont = (policy_fn is None) and (p.action_mode != "discrete_11")
    pol = build_policy_tensors(sol) if use_smooth_cont else None
    if policy_fn is None and not use_smooth_cont:
        policy_fn = make_re_policy_fn(sol)
    T = int(dS_path.shape[0])
    if common_cost_path is None:
        common_cost_path = np.zeros(T, dtype=np.float64)
    full_ds = np.concatenate([np.full(n_burn, p.mu), np.asarray(dS_path, dtype=np.float64)])
    full_tau = np.concatenate([np.zeros(n_burn), np.asarray(common_cost_path, dtype=np.float64)])

    a_grid, rp_grid = sol.a_grid, sol.rp_grid
    rp_hist = np.ascontiguousarray(np.linspace(rp_grid[0], rp_grid[-1], n_rp_hist), dtype=np.float64)
    n_a, n_h = a_grid.shape[0], rp_hist.shape[0]
    if sol.M_erg_hist is not None and sol.M_erg_hist.shape == (n_a, n_h):
        M = sol.M_erg_hist.copy()
    else:
        M_coarse = sol.Q_dist.sum(axis=(0, 1))
        M_coarse = M_coarse / M_coarse.sum()
        M = _project_coarse_M_to_hist(M_coarse, rp_grid, rp_hist)
    M_next = np.zeros_like(M)

    ia_all = np.repeat(np.arange(n_a, dtype=np.int64), n_h)
    a_all = a_grid[ia_all]
    rp_all = np.tile(rp_hist, n_a)
    PT = np.ascontiguousarray(sol.Proba.T)

    log_P = 0.0
    log_S = sol.c_ss_det if math.isfinite(sol.c_ss_det) else sol.ss.log_C_ss
    z_hat = p.mu
    z_lo_b = float(sol.z_grid[0])
    z_hi_b = float(sol.z_grid[-1])
    j_lag = max(1, int(getattr(bsol, "diag_j_lag", 1)))
    rho_j = p.rho_z ** j_lag
    z_ring = np.full(j_lag + 1, p.mu, dtype=np.float64)

    T_full = n_burn + T
    keys = ("c", "pi", "log_P", "z_hat", "z_act", "f12", "f12_pi", "f12_dS", "freq", "frac_up", "mean_abs_dp", "mean_dp_nz")
    hist = {k: np.empty(T_full, dtype=np.float64) for k in keys}

    for t in range(T_full):
        M_a = np.ascontiguousarray(PT @ M)
        ds_t = float(full_ds[t])
        tau_t = float(full_tau[t])
        log_S += ds_t

        z_pred = (1.0 - p.rho_z) * p.mu + p.rho_z * z_hat
        e_t = ds_t - z_pred
        z_hat = z_pred + kal.K_S * e_t
        if theta_diag != 0.0:
            if j_lag == 1:
                z_ref = z_pred
            else:
                z_prev_j = float(z_ring[(t - j_lag) % (j_lag + 1)]) if t >= j_lag else p.mu
                z_ref = (1.0 - rho_j) * p.mu + rho_j * z_prev_j
            z_act = min(max(z_hat + theta_diag * (z_hat - z_ref), z_lo_b), z_hi_b)
        else:
            z_act = z_hat
        z_ring[t % (j_lag + 1)] = z_hat

        x_eff = log_S - log_P + tau_t
        pi_guess = float(_interp2_surf(z_act, x_eff, sol.G_surf, sol.z_grid, sol.rad_grid))

        if use_smooth_cont:
            assert pol is not None

            def price_residual(pi_cand: float) -> float:
                return _smooth_young_eval_continuous(
                    M_a, z_act, (log_S - log_P - pi_cand) + tau_t, pi_cand, p.theta,
                    sol.z_grid, sol.rad_grid, rp_grid, rp_hist,
                    pol["W4"], pol["Vadj3"], pol["RPstar3"],
                )

            pi_star = _solve_period_clearing(price_residual, pi_guess)
            log_P += pi_star
            c_t = log_S - log_P
            freq, frac_up, mean_abs_dp, mean_dp_nz = _smooth_young_push_continuous(
                M_a, z_act, c_t + tau_t, pi_star,
                sol.z_grid, sol.rad_grid, rp_grid, rp_hist,
                pol["W4"], pol["Vadj3"], pol["RPstar3"], M_next,
            )
            M, M_next = M_next, M
            hist["c"][t] = c_t
            hist["pi"][t] = pi_star
            hist["log_P"][t] = log_P
            hist["z_hat"][t] = z_hat
            hist["z_act"][t] = z_act
            hist["freq"][t] = freq
            hist["frac_up"][t] = frac_up
            hist["mean_abs_dp"][t] = mean_abs_dp
            hist["mean_dp_nz"][t] = mean_dp_nz
        else:
            w_all = M_a.ravel()
            mask = w_all > 1e-14
            w = w_all[mask] / w_all[mask].sum()
            a_m = a_all[mask]
            rp0 = rp_all[mask]
            ia_m = ia_all[mask]

            def price_residual(pi_cand: float) -> float:
                rp_new, _ = policy_fn(z_act, (log_S - log_P - pi_cand) + tau_t, a_m, rp0 - pi_cand)
                agg = float(np.dot(w, np.exp((1.0 - p.theta) * rp_new)))
                return math.log(max(agg, 1e-300)) / (1.0 - p.theta)

            pi_star = _solve_period_clearing(price_residual, pi_guess)
            log_P += pi_star
            c_t = log_S - log_P
            rp_pre = rp0 - pi_star
            rp_new, adj = policy_fn(z_act, c_t + tau_t, a_m, rp_pre)

            M = np.zeros((n_a, n_h), dtype=np.float64)
            _young_split_rp(rp_new, w, ia_m, rp_hist, M)

            adj_w = w * (adj == 1)
            freq = float(adj_w.sum())
            dp = rp_new - rp_pre
            hist["c"][t] = c_t
            hist["pi"][t] = pi_star
            hist["log_P"][t] = log_P
            hist["z_hat"][t] = z_hat
            hist["z_act"][t] = z_act
            hist["freq"][t] = freq
            if freq > 1e-12:
                hist["frac_up"][t] = float(np.sum(adj_w * (dp > 0.0))) / freq
                hist["mean_abs_dp"][t] = float(np.sum(adj_w * np.abs(dp))) / freq
                hist["mean_dp_nz"][t] = float(np.sum(adj_w * dp)) / freq
            else:
                hist["frac_up"][t] = 0.5
                hist["mean_abs_dp"][t] = 0.0
                hist["mean_dp_nz"][t] = 0.0

    hist["f12_dS"] = forecast_12m_behavioral(hist["z_act"], p, m_cog=m_cog)
    hist["f12_pi"] = forecast_12m_inflation_ge(hist["z_act"], hist["c"], sol, m_cog=m_cog)
    hist["f12"] = hist["f12_pi"]
    out = {k: v[n_burn:].copy() for k, v in hist.items()}
    out["log_P"] = out["log_P"] - hist["log_P"][n_burn - 1] if n_burn > 0 else out["log_P"]
    out["burn_c_drift"] = float(abs(hist["c"][n_burn - 1] - hist["c"][n_burn - 2])) if n_burn > 1 else float("nan")
    out["c_ss_det"] = float(hist["c"][n_burn - 1]) if n_burn > 0 else float("nan")
    return out


# =============================================================================
# 4. 预期回归引擎：CG (2015) / BGMS (2020)（Model D 双信号 & 单序列公共信号）+ C1 外推对照
# =============================================================================


def _forecast_12m_info_behavioral(
    z_act: np.ndarray,
    pi_bar: float,
    rho_z: float,
    m_cog: float,
) -> Tuple[np.ndarray, float]:
    rho_eff = m_cog * rho_z
    if abs(1.0 - rho_eff) < 1e-12:
        mult12 = 12.0
    else:
        mult12 = rho_eff * (1.0 - rho_eff ** 12) / (1.0 - rho_eff)
    return 12.0 * pi_bar + mult12 * (z_act - pi_bar), mult12


def run_behavioral_expectation_regressions(
    p_info: Optional[InfoMicroParams] = None,
    theta_diag: float = 0.0,
    m_cog: float = 1.0,
    public_only: bool = False,
    n_histories: int = 80,
    n_firms: int = 200,
    T: int = 240,
    burn: int = 60,
    seed: int = 2026,
    diag_j_lag: int = 1,
) -> Dict[str, dict]:
    """运行固定目标修正的 CG (2015) 群体与 BGMS (2020) 个体预期回归。

    - public_only=False: Model D 双信号环境（公共通胀 pi_t + 私人信号 s_it）。
    - public_only=True : Model C 公共信号单序列环境（无私人信号，所有企业信念相同，beta_CG == beta_ind）。
    """
    if p_info is None:
        if public_only:
            p_info = InfoMicroParams(
                pi_bar=0.0028,
                rho_z=MODEL_C_RHO099_RHO_Z,
                sigma_u=MODEL_C_RHO099_SIGMA_U,
                sigma_eta=MODEL_C_RHO099_SIGMA_ETA,
                sigma_eps=1e9,
            )
        else:
            p_info = InfoMicroParams()

    if public_only:
        kal_pub = solve_public_kalman(
            GE4DParams(
                mu=p_info.pi_bar,
                rho_z=p_info.rho_z,
                sigma_u=p_info.sigma_u,
                sigma_eta=p_info.sigma_eta,
            )
        )
        K_pi = kal_pub.K_S
        K_s = 0.0
        n_f = 1
    else:
        kal_dual = solve_dual_kalman(p_info)
        K_pi = kal_dual.K_pi
        K_s = kal_dual.K_s
        n_f = n_firms

    rng = np.random.default_rng(seed)
    n_tot = T + burn + 16
    rho_eff = m_cog * p_info.rho_z

    out: Dict[str, dict] = {
        "meta": {
            "public_only": public_only,
            "theta_diag": theta_diag,
            "m_cog": m_cog,
            "rho_z": p_info.rho_z,
            "K_pi": K_pi,
            "K_s": K_s,
            "n_histories": n_histories,
            "n_firms": n_f,
            "T": T,
        }
    }

    for label, k in (("k1_monthly", 1), ("k3_quarterly", 3)):
        cg_list: List[float] = []
        ind_pool_list: List[float] = []
        ind_fe_list: List[float] = []

        for _ in range(n_histories):
            z = np.empty(n_tot, dtype=np.float64)
            pi = np.empty(n_tot, dtype=np.float64)
            z_cur = p_info.pi_bar
            for t in range(n_tot):
                z_cur = (1.0 - p_info.rho_z) * p_info.pi_bar + p_info.rho_z * z_cur + p_info.sigma_u * rng.standard_normal()
                z[t] = z_cur
                pi[t] = z_cur + p_info.sigma_eta * rng.standard_normal()

            z_hat = np.full((n_tot, n_f), p_info.pi_bar, dtype=np.float64)
            z_act = np.full((n_tot, n_f), p_info.pi_bar, dtype=np.float64)
            j_lag = max(1, int(diag_j_lag))
            rho_j = p_info.rho_z ** j_lag
            for t in range(1, n_tot):
                z_pred = (1.0 - p_info.rho_z) * p_info.pi_bar + p_info.rho_z * z_hat[t - 1]
                if public_only:
                    inn = K_pi * (pi[t] - z_pred)
                else:
                    s_it = z[t] + p_info.sigma_eps * rng.standard_normal(n_f)
                    inn = K_pi * (pi[t] - z_pred) + K_s * (s_it - z_pred)
                z_hat[t] = z_pred + inn
                if theta_diag != 0.0:
                    if j_lag == 1:
                        z_ref = z_pred
                    else:
                        z_prev_j = z_hat[t - j_lag] if t >= j_lag else p_info.pi_bar
                        z_ref = (1.0 - rho_j) * p_info.pi_bar + rho_j * z_prev_j
                    z_act[t] = z_hat[t] + theta_diag * (z_hat[t] - z_ref)
                else:
                    z_act[t] = z_hat[t]

            f12, mult12 = _forecast_12m_info_behavioral(z_act, p_info.pi_bar, p_info.rho_z, m_cog)
            realized = np.zeros(n_tot, dtype=np.float64)
            for t in range(n_tot - 12):
                realized[t] = float(np.sum(pi[t + 1 : t + 13]))

            ts = np.arange(burn + k, burn + T, k)
            f12_lag_fixed = 12.0 * p_info.pi_bar + (rho_eff ** k) * mult12 * (z_act[ts - k] - p_info.pi_bar)

            # Consensus CG regression
            f_bar = np.mean(f12, axis=1)
            err_cg = realized[ts] - f_bar[ts]
            rev_cg = f_bar[ts] - np.mean(f12_lag_fixed, axis=1)
            cg_list.append(_ols_slope(rev_cg, err_cg))

            # Individual BGMS regressions (Pooled & Firm Fixed Effects)
            err_ind = realized[ts, None] - f12[ts]
            rev_ind = f12[ts] - f12_lag_fixed
            ind_pool_list.append(_ols_slope(rev_ind.ravel(), err_ind.ravel()))
            err_dm = err_ind - np.mean(err_ind, axis=0, keepdims=True)
            rev_dm = rev_ind - np.mean(rev_ind, axis=0, keepdims=True)
            ind_fe_list.append(_ols_slope(rev_dm.ravel(), err_dm.ravel()))

        def _stats(vals: List[float]) -> dict:
            arr = np.asarray(vals, dtype=np.float64)
            m_val = float(np.mean(arr))
            sd_val = float(np.std(arr, ddof=1)) if arr.size > 1 else 0.0
            se_val = sd_val / math.sqrt(arr.size)
            return {"mean": m_val, "sd": sd_val, "se": se_val, "ci95": [m_val - 1.96 * se_val, m_val + 1.96 * se_val]}

        out[label] = {
            "beta_cg": _stats(cg_list),
            "beta_ind_pooled": _stats(ind_pool_list),
            "beta_ind_fe": _stats(ind_fe_list),
        }
    return out


def run_c1_extrapolation_check(
    p: GE4DParams,
    kal: KalmanPublicResult,
    theta_diag: float = 0.0,
    m_cog: float = 1.0,
    diag_j_lag: int = 1,
) -> dict:
    """在主线探针 Module C1 的 8 条历史新息路径上评估 12 个月通胀预测与相对 RE 修正倍数。"""
    rows = []
    ratios = []
    base_f12 = None
    j_lag = max(1, int(diag_j_lag))
    rho_j = p.rho_z ** j_lag
    for name, hist_pct in C1_HISTORIES.items():
        z_hist = [p.mu]
        z_hat = p.mu
        z_act = p.mu
        for ds_pct in hist_pct:
            z_pred = (1.0 - p.rho_z) * p.mu + p.rho_z * z_hat
            e = (ds_pct / 100.0) - z_pred
            z_hat = z_pred + kal.K_S * e
            if theta_diag != 0.0:
                if j_lag == 1:
                    z_ref = z_pred
                else:
                    z_prev_j = z_hist[-j_lag] if len(z_hist) >= j_lag else p.mu
                    z_ref = (1.0 - rho_j) * p.mu + rho_j * z_prev_j
                z_act = z_hat + theta_diag * (z_hat - z_ref)
            else:
                z_act = z_hat
            z_hist.append(z_hat)
        re_f12 = 100.0 * float(forecast_12m_growth(np.array([z_hat]), p)[0])
        beh_f12 = 100.0 * float(forecast_12m_behavioral(np.array([z_act]), p, m_cog=m_cog)[0])
        if name == "base_flat":
            base_f12 = beh_f12
        rows.append({
            "scenario": name,
            "re_f12_pct": re_f12,
            "beh_f12_pct": beh_f12,
            "re_rev_vs_base": re_f12 - 1200.0 * p.mu,
        })
    for r in rows:
        beh_rev = r["beh_f12_pct"] - (base_f12 if base_f12 is not None else 1200.0 * p.mu)
        r["beh_rev_vs_base"] = beh_rev
        if abs(r["re_rev_vs_base"]) > 0.05:
            ratio = beh_rev / r["re_rev_vs_base"]
            r["beh_over_re_revision_ratio"] = ratio
            ratios.append(ratio)
    return {
        "diag_j_lag": j_lag,
        "mean_beh_over_re_revision_ratio": float(np.mean(ratios)) if ratios else 1.0,
        "rows": rows,
    }


def run_endogenous_ge_cg_regression(
    bsol: BehavioralGE4DSolution,
    n_pairs: Optional[int] = None,
    T_each: int = 1650,
    burn: int = 150,
    seed: int = 20260402,
    n_rp_hist: int = 401,
    n_paths: int = 32,
) -> dict:
    """在 Model C 实际内生一般均衡通胀轨迹 pi_t 上执行固定目标 CG (2015) 回归与正交性检验。

    注意：OLS 斜率是二阶矩比值，反对称取反 (-u,-eta) 会产生几乎相同的斜率并错误压缩 SE，
    因此 GE-v4 严格采用 n_paths 条真正独立的随机路径（默认 32 条 x 1500 有效月 = 48,000 月）。

    同步对比：
      1. 精确内生 GE 12 个月通胀预期 F_t^{GE}(z_act_t, c_t)（RE 下应满足 beta_CG ≈ 0 且对 c_t 残差斜率 ≈ 0）；
      2. 朴素外生名义总需求预期 proxy F_t^{dS}(z_act_t)（揭露忽略 +(c_t - E_t[c_{t+12}]) 导致的伪 +1.07 斜率）。
    """
    sol = bsol.sol
    p = sol.params
    kal = sol.kalman
    pol = build_policy_tensors(sol)
    j_lag = max(1, int(getattr(bsol, "diag_j_lag", 1)))
    m_cog = float(bsol.m_cog)
    theta_diag = float(bsol.theta_diag)

    n_indep = int(n_paths) if n_pairs is None else max(int(n_paths), 2 * int(n_pairs))
    rng = np.random.default_rng(seed)
    paths = np.empty((n_indep, T_each), dtype=np.float64)
    for row in range(n_indep):
        u_eps = rng.standard_normal(T_each)
        eta_eps = rng.standard_normal(T_each)
        zt = p.mu
        for t in range(T_each):
            if p.rho_z > 0.0 and p.sigma_u > 0.0:
                zt = (1.0 - p.rho_z) * p.mu + p.rho_z * zt + p.sigma_u * u_eps[t]
            else:
                zt = p.mu
            paths[row, t] = zt + p.sigma_eta * eta_eps[t]

    rp_hist = np.ascontiguousarray(np.linspace(sol.rp_grid[0], sol.rp_grid[-1], n_rp_hist), dtype=np.float64)
    if sol.M_erg_hist is not None and sol.M_erg_hist.shape == (sol.a_grid.shape[0], n_rp_hist):
        M_init = sol.M_erg_hist.copy()
    else:
        M_c = sol.Q_dist.sum(axis=(0, 1))
        M_c /= max(float(M_c.sum()), 1e-16)
        M_init = _project_coarse_M_to_hist(M_c, sol.rp_grid, rp_hist)
    Proba_T = np.ascontiguousarray(sol.Proba.T, dtype=np.float64)
    c_ss = sol.c_ss_det if math.isfinite(sol.c_ss_det) else sol.ss.log_C_ss

    z_hat_s, z_act_s, _, pi_s, c_s, _, _, _, _, _, _ = _run_young_ks_sim_batch(
        paths, M_init, Proba_T,
        sol.z_grid, sol.rad_grid, sol.rp_grid, rp_hist, sol.G_surf,
        pol["W4"], pol["Vadj3"], pol["RPstar3"], pol["menucost_rad"], pol["menu"], pol["discrete"],
        p.theta, p.mu, p.rho_z, kal.K_S, theta_diag, j_lag, c_ss, burn,
    )

    n_paths, T_eff = pi_s.shape
    rho_eff = m_cog * p.rho_z
    mult12_dS = (
        0.0 if (p.rho_z <= 0.0 or p.sigma_u <= 0.0)
        else (12.0 if abs(1.0 - rho_eff) < 1e-12 else rho_eff * (1.0 - rho_eff ** 12) / (1.0 - rho_eff))
    )

    out: dict = {
        "n_paths": int(n_paths),
        "T_eff_per_path": int(T_eff),
        "total_months": int(n_paths * T_eff),
        "theta_diag": theta_diag,
        "diag_j_lag": j_lag,
        "m_cog": m_cog,
    }

    # Precompute exact GE 12m expectations and naive dS expectations
    f12_ge = forecast_12m_inflation_ge(z_act_s, c_s, sol, m_cog=m_cog)
    f12_dS = forecast_12m_behavioral(z_act_s, p, m_cog=m_cog)

    for label, k in (("k1_monthly", 1), ("k3_quarterly", 3)):
        f12_ge_lag = forecast_12m_inflation_ge_lag(z_act_s, c_s, sol, k_lag=k, m_cog=m_cog)
        f12_dS_lag = 12.0 * p.mu + (rho_eff ** k) * mult12_dS * (z_act_s - p.mu)

        b_ge_list, b_ds_list, orth_c_list, bias_ge_list, rmse_ge_list, rmse_ds_list = [], [], [], [], [], []
        err_ge_all, rev_ge_all, err_ds_all, rev_ds_all, c_all = [], [], [], [], []

        for ip in range(n_paths):
            pi_row = pi_s[ip]
            real12 = np.zeros(T_eff, dtype=np.float64)
            for t in range(T_eff - 12):
                real12[t] = float(np.sum(pi_row[t + 1 : t + 13]))
            ts = np.arange(k, T_eff - 12, k)

            e_ge = real12[ts] - f12_ge[ip, ts]
            r_ge = f12_ge[ip, ts] - f12_ge_lag[ip, ts - k]
            e_ds = real12[ts] - f12_dS[ip, ts]
            r_ds = f12_dS[ip, ts] - f12_dS_lag[ip, ts - k]
            c_sub = c_s[ip, ts] - float(np.mean(c_s[ip, ts]))

            b_ge_list.append(_ols_slope(r_ge, e_ge))
            b_ds_list.append(_ols_slope(r_ds, e_ds))
            orth_c_list.append(_ols_slope(c_sub, e_ge))
            bias_ge_list.append(float(np.mean(e_ge)) * 100.0)
            rmse_ge_list.append(float(math.sqrt(np.mean(e_ge * e_ge))) * 100.0)
            rmse_ds_list.append(float(math.sqrt(np.mean(e_ds * e_ds))) * 100.0)

            err_ge_all.append(e_ge)
            rev_ge_all.append(r_ge)
            err_ds_all.append(e_ds)
            rev_ds_all.append(r_ds)
            c_all.append(c_sub)

        e_ge_p = np.concatenate(err_ge_all)
        r_ge_p = np.concatenate(rev_ge_all)
        e_ds_p = np.concatenate(err_ds_all)
        r_ds_p = np.concatenate(rev_ds_all)
        c_p = np.concatenate(c_all)

        b_mean = float(np.mean(b_ge_list))
        b_se = float(np.std(b_ge_list, ddof=1) / math.sqrt(len(b_ge_list)))
        oc_mean = float(np.mean(orth_c_list))
        oc_se = float(np.std(orth_c_list, ddof=1) / math.sqrt(len(orth_c_list)))
        out[label] = {
            "beta_ge_exact_pooled": float(_ols_slope(r_ge_p, e_ge_p)),
            "beta_ge_exact_path_mean": b_mean,
            "beta_ge_exact_path_se": b_se,
            "beta_ge_exact_tstat": float(b_mean / max(b_se, 1e-12)),
            "beta_naive_dS_proxy_pooled": float(_ols_slope(r_ds_p, e_ds_p)),
            "beta_naive_dS_proxy_path_mean": float(np.mean(b_ds_list)),
            "orthog_err_on_c_slope_pooled": float(_ols_slope(c_p, e_ge_p)),
            "orthog_err_on_c_path_mean": oc_mean,
            "orthog_err_on_c_path_se": oc_se,
            "orthog_err_on_c_tstat": float(oc_mean / max(oc_se, 1e-12)),
            "mean_forecast_error_pp": float(np.mean(bias_ge_list)),
            "rmse_ge_exact_pp": float(np.mean(rmse_ge_list)),
            "rmse_naive_dS_proxy_pp": float(np.mean(rmse_ds_list)),
        }
    return out


def run_belief_vs_pricing_decomposition(
    re_bsol: BehavioralGE4DSolution,
    beh_bsol: BehavioralGE4DSolution,
    n_rp_hist: int = 641,
) -> dict:
    """将行为一般均衡相对 RE 的总效应严格拆解为三层渠道：
      1. 微观行为渠道（PE：固定 RE 的 G_surf 与 RE 的 psi_rev，仅打开行为预期/贴现规则）；
      2. 一般均衡曲面反馈（GE-fixed-psi：固定 RE 的 psi_rev，迭代更新至行为均衡 G_surf）；
      3. 频率重校准效应（Recal：由 RE psi_rev 调至目标 8.70% 稳态频率）。
    """
    p_re = re_bsol.sol.params
    th = float(beh_bsol.theta_diag)
    mc = float(beh_bsol.m_cog)
    j_lag = max(1, int(getattr(beh_bsol, "diag_j_lag", 1)))

    # Helper to measure monetary IRF (H=72) and 6pp disinflation (T=60) on a BehavioralGE4DSolution
    def _eval_macro(b_obj: BehavioralGE4DSolution) -> dict:
        p = b_obj.sol.params
        H = 72
        ds_b = np.full(H, p.mu)
        ds_m = ds_b.copy()
        ds_m[0] += p.sigma_eta
        yb = simulate_behavioral_young_path(b_obj, ds_b, n_rp_hist=n_rp_hist)
        ym = simulate_behavioral_young_path(b_obj, ds_m, n_rp_hist=n_rp_hist)
        irf_c = 100.0 * (ym["c"] - yb["c"]) / p.sigma_eta

        T_hi, T_po = 120, 72
        ds_d = np.concatenate([np.full(T_hi, p.mu + 0.06 / 12.0), np.full(T_po, p.mu)])
        ds_n = np.full(T_hi + T_po, p.mu)
        yd = simulate_behavioral_young_path(b_obj, ds_d, n_rp_hist=n_rp_hist)
        yn = simulate_behavioral_young_path(b_obj, ds_n, n_rp_hist=n_rp_hist)
        gap = 100.0 * (yd["c"][T_hi:] - yn["c"][T_hi:])
        pre_g = float(100.0 * (yd["c"][T_hi - 1] - yn["c"][T_hi - 1]))
        min_g = float(np.min(gap[:36]))
        return {
            "psi_rev": float(p.psi_rev),
            "det_ss_freq_pct": float(yb["freq"][0] * 100.0),
            "mon_irf_h0_pct": float(irf_c[0]),
            "mon_cum_36m": float(np.sum(irf_c[:36]) / 100.0),
            "mon_cum_60m": float(np.sum(irf_c[:60]) / 100.0),
            "mon_cum_pos": float(np.sum(irf_c[irf_c > 0.0]) / 100.0),
            "mon_cum_neg": float(np.sum(irf_c[irf_c < 0.0]) / 100.0),
            "disinf_sr_T60": float(-np.sum(gap[:60]) / 12.0 / 6.0),
            "disinf_peak_to_trough_pp": float(pre_g - min_g),
        }

    # Layer 0: RE baseline
    m_re = _eval_macro(re_bsol)

    # Layer 1: Behavioral micro rule on FIXED RE G_surf and FIXED RE psi_rev
    if abs(mc - 1.0) <= 1e-12:
        # Pure Diag: Bellman policy is identical to RE on fixed RE G_surf; only belief z_act changes!
        pe_bsol = BehavioralGE4DSolution(
            variant=f"{beh_bsol.variant}_pe_on_re_G",
            theta_diag=th, m_cog=1.0, sol=re_bsol.sol,
            freq_Q=re_bsol.freq_Q, mean_abs_dp_Q=re_bsol.mean_abs_dp_Q,
            var_c_Q_x1e4=re_bsol.var_c_Q_x1e4, diag_j_lag=j_lag,
        )
    else:
        # Cog / Diag+Cog: Re-solve ONLY the Bellman VFI with m_cog on FIXED RE G_surf & RE psi_rev
        sol_re = re_bsol.sol
        g = build_ge4d_grids(p_re, sol_re.ss, sol_re.kalman)
        c_ss_re = sol_re.c_ss_det if math.isfinite(sol_re.c_ss_det) else sol_re.ss.log_C_ss
        iz_lo, wz_arr, ir_lo, wr_arr, pi_arr, sdf_w = _precompute_macro_transitions_anchored(
            sol_re.z_grid, sol_re.rad_grid, g["e_nodes"], g["e_weights"], sol_re.G_surf,
            p_re.mu, p_re.rho_z, sol_re.kalman.K_S, p_re.beta, p_re.gamma, c_ss_re, mc,
        )
        V = sol_re.V.copy()
        V_prev = V.copy()
        W_a = np.empty_like(V)
        EV = np.empty_like(V)
        F_rp = sol_re.F_rp.copy()
        d_pol = sol_re.d_pol.copy()
        v_tol = 1e-6 * sol_re.ss.FlexSSY / (1.0 - p_re.beta)
        for _ in range(220):
            V_prev[:] = V
            _compute_continuation_4d(V, sol_re.Proba, sol_re.rp_grid, iz_lo, wz_arr, ir_lo, wr_arr, pi_arr, sdf_w, W_a, EV)
            _bellman_max_4d_continuous(g["rPi"], g["menucost_rad"], EV, sol_re.rp_grid, V, F_rp, d_pol)
            if float(np.max(np.abs(V - V_prev))) < v_tol:
                break
            for _ in range(8):
                _compute_continuation_4d(V, sol_re.Proba, sol_re.rp_grid, iz_lo, wz_arr, ir_lo, wr_arr, pi_arr, sdf_w, W_a, EV)
                _howard_eval_4d(g["rPi"], g["menucost_rad"], EV, sol_re.rp_grid, F_rp, d_pol, V)
        sol_pe = replace(sol_re, V=V, F_rp=F_rp, d_pol=d_pol, EV=EV.copy())
        if hasattr(sol_pe, "_policy_tensors"):
            delattr(sol_pe, "_policy_tensors")
        pe_bsol = BehavioralGE4DSolution(
            variant=f"{beh_bsol.variant}_pe_on_re_G",
            theta_diag=th, m_cog=mc, sol=sol_pe,
            freq_Q=re_bsol.freq_Q, mean_abs_dp_Q=re_bsol.mean_abs_dp_Q,
            var_c_Q_x1e4=re_bsol.var_c_Q_x1e4, diag_j_lag=j_lag,
        )
    m_pe = _eval_macro(pe_bsol)

    # Layer 2: Full GE convergence at FIXED RE psi_rev (separating GE G_surf feedback from psi recalibration)
    ge_fixed_psi = solve_behavioral_ge_4d(
        BehavioralGE4DParams(
            variant=f"{beh_bsol.variant}_re_psi",
            ge=p_re, theta_diag=th, m_cog=mc, diag_j_lag=j_lag,
        ),
        verbose=False,
        G_init=beh_bsol.sol.G_surf,
        V_init=beh_bsol.sol.V,
    )
    m_ge_fixed = _eval_macro(ge_fixed_psi)

    # Layer 3: Full recalibrated behavioral GE
    m_full = _eval_macro(beh_bsol)

    return {
        "variant": beh_bsol.variant,
        "theta_diag": th,
        "diag_j_lag": j_lag,
        "m_cog": mc,
        "channel_definitions": {
            "micro_pe_channel": "Direct behavioral rule in GE clearing holding RE PLM G_surf and RE psi_rev fixed (NOT partial equilibrium; includes contemporaneous sm=0.70 clearing).",
            "ge_G_feedback_channel": "PLM G_surf re-equilibration from G^{RE} to G^{Beh} holding RE psi_rev fixed.",
            "psi_recalibration_channel": "Steady-state menu-cost recalibration from psi^{RE} to psi^{Beh} to match 8.70% monthly frequency.",
        },
        "L0_re_baseline": m_re,
        "L1_pe_behavioral_on_re_G_and_psi": m_pe,
        "L2_ge_behavioral_at_re_psi": m_ge_fixed,
        "L3_ge_behavioral_recalibrated": m_full,
        "deltas_mon_cum_36m": {
            "total": m_full["mon_cum_36m"] - m_re["mon_cum_36m"],
            "micro_pe_channel": m_pe["mon_cum_36m"] - m_re["mon_cum_36m"],
            "ge_G_feedback_channel": m_ge_fixed["mon_cum_36m"] - m_pe["mon_cum_36m"],
            "psi_recalibration_channel": m_full["mon_cum_36m"] - m_ge_fixed["mon_cum_36m"],
        },
        "deltas_disinf_sr_T60": {
            "total": m_full["disinf_sr_T60"] - m_re["disinf_sr_T60"],
            "micro_pe_channel": m_pe["disinf_sr_T60"] - m_re["disinf_sr_T60"],
            "ge_G_feedback_channel": m_ge_fixed["disinf_sr_T60"] - m_pe["disinf_sr_T60"],
            "psi_recalibration_channel": m_full["disinf_sr_T60"] - m_ge_fixed["disinf_sr_T60"],
        },
    }


# =============================================================================
# 5. C2 前瞻检验：提前宣布 3 个月后永久 +10% 成本冲击的后向归纳对比
# =============================================================================


@nb.njit(cache=True)
def _pe_2d_bellman_step(
    V_next: np.ndarray,       # (N_a, N_rp)
    Proba: np.ndarray,        # (N_a, N_a)
    rp_grid: np.ndarray,      # (N_rp,)
    rPi_cur: np.ndarray,      # (N_a, N_rp)
    menucost: float,
    beta: float,
    pi_erode: float,
    menu: np.ndarray,
    discrete: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """单期 2D (a, rp) 贝尔曼后向更新（支持连续与 11 档离散菜单）。"""
    n_a, n_rp = V_next.shape
    n_m = menu.shape[0]
    rp_lo = rp_grid[0]
    rp_hi = rp_grid[n_rp - 1]

    # Expectation over a'
    W_a = np.empty((n_a, n_rp), dtype=np.float64)
    for ia in range(n_a):
        for irp in range(n_rp):
            s = 0.0
            for ja in range(n_a):
                s += Proba[ia, ja] * V_next[ja, irp]
            W_a[ia, irp] = s

    # Discounted continuation at rp - pi_erode
    EV = np.empty((n_a, n_rp), dtype=np.float64)
    for ia in range(n_a):
        for irp in range(n_rp):
            jp, wp = _bracket_nonuniform(rp_grid[irp] - pi_erode, rp_grid)
            EV[ia, irp] = beta * ((1.0 - wp) * W_a[ia, jp] + wp * W_a[ia, jp + 1])

    V_cur = np.empty((n_a, n_rp), dtype=np.float64)
    F_cur = np.empty((n_a, n_rp), dtype=np.float64)
    d_cur = np.zeros((n_a, n_rp), dtype=np.uint8)

    if not discrete:
        for ia in range(n_a):
            best_adj = -1e300
            best_k = 0
            for irp in range(n_rp):
                v = rPi_cur[ia, irp] - menucost + EV[ia, irp]
                if v > best_adj:
                    best_adj = v
                    best_k = irp
            rp_star = rp_grid[best_k]
            for irp in range(n_rp):
                v_stay = rPi_cur[ia, irp] + EV[ia, irp]
                if best_adj > v_stay:
                    V_cur[ia, irp] = best_adj
                    F_cur[ia, irp] = rp_star
                    d_cur[ia, irp] = 1
                else:
                    V_cur[ia, irp] = v_stay
                    F_cur[ia, irp] = rp_grid[irp]
                    d_cur[ia, irp] = 0
    else:
        for ia in range(n_a):
            for irp in range(n_rp):
                rp0 = rp_grid[irp]
                best_v = rPi_cur[ia, irp] + EV[ia, irp]
                best_rp = rp0
                best_d = 0
                for im in range(n_m):
                    dp = menu[im]
                    if abs(dp) < 1e-12:
                        continue
                    rc = rp0 + dp
                    if rc < rp_lo:
                        rc = rp_lo
                    elif rc > rp_hi:
                        rc = rp_hi
                    jp, wp = _bracket_nonuniform(rc, rp_grid)
                    pi_c = (1.0 - wp) * rPi_cur[ia, jp] + wp * rPi_cur[ia, jp + 1]
                    ev_c = (1.0 - wp) * EV[ia, jp] + wp * EV[ia, jp + 1]
                    v_c = pi_c - menucost + ev_c
                    if v_c > best_v:
                        best_v = v_c
                        best_rp = rc
                        best_d = 1
                V_cur[ia, irp] = best_v
                F_cur[ia, irp] = best_rp
                d_cur[ia, irp] = best_d
    return V_cur, F_cur, d_cur


def _solve_pe_2d_stationary(
    p: GE4DParams,
    ss: GE4DSteadyState,
    a_grid: np.ndarray,
    rp_grid: np.ndarray,
    Proba: np.ndarray,
    cost_wedge: float,
    discrete: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """在固定宏观稳态 (c = log_C_ss, pi = mu) 与永久成本楔子 (1 + cost_wedge) 下求解 2D 平稳贝尔曼方程。"""
    Y_arr, mc_arr, mcst_arr = macro_aggregates_from_c(np.array([ss.log_C_ss]), p, ss)
    Y_ss = float(Y_arr[0])
    mc_ss = float(mc_arr[0]) * (1.0 + cost_wedge)
    mcst = float(mcst_arr[0])
    menu = np.asarray(p.discrete_menu, dtype=np.float64)

    exp_1m = np.exp((1.0 - p.theta) * rp_grid)
    exp_m = np.exp(-p.theta * rp_grid)
    exp_ma = np.exp(-a_grid)
    rPi = Y_ss * exp_1m[None, :] - (Y_ss * mc_ss) * exp_ma[:, None] * exp_m[None, :]

    V = rPi / (1.0 - p.beta)
    F = np.broadcast_to(rp_grid[None, :], V.shape).copy()
    d = np.zeros(V.shape, dtype=np.uint8)
    tol = 1e-8 * ss.FlexSSY / (1.0 - p.beta)
    for _ in range(1500):
        V_new, F, d = _pe_2d_bellman_step(V, Proba, rp_grid, rPi, mcst, p.beta, p.mu, menu, discrete)
        if float(np.max(np.abs(V_new - V))) < tol:
            V = V_new
            break
        V = V_new
    return V, F, d


def _eval_pe_2d_at_rps(
    V_next: np.ndarray,
    Proba: np.ndarray,
    a_grid: np.ndarray,
    rp_grid: np.ndarray,
    p: GE4DParams,
    ss: GE4DSteadyState,
    cost_wedge_today: float,
    init_rps: Tuple[float, ...],
    discrete: bool,
) -> List[dict]:
    """在 a=0 与指定初始相对价位列表 init_rps 上精确评估当期 (t=0) 最优调价决策与有符号净收益。"""
    ia0 = int(np.argmin(np.abs(a_grid - 0.0)))
    Y_arr, mc_arr, mcst_arr = macro_aggregates_from_c(np.array([ss.log_C_ss]), p, ss)
    Y_ss = float(Y_arr[0])
    mc_firm = float(mc_arr[0]) * math.exp(-float(a_grid[ia0])) * (1.0 + cost_wedge_today)
    mcst = float(mcst_arr[0])
    menu = np.asarray(p.discrete_menu, dtype=np.float64)

    # Expected continuation at ia0: EV(rp) = beta * sum_ja Proba[ia0, ja] * V_next(ja, rp - mu)
    W_a0 = Proba[ia0] @ V_next
    ev_slice = p.beta * np.interp(rp_grid - p.mu, rp_grid, W_a0)

    def _val(rp_val: float, pay_mc: bool) -> float:
        p_real = math.exp(rp_val)
        prof = (p_real - mc_firm) * (p_real ** (-p.theta)) * Y_ss
        if pay_mc:
            prof -= mcst
        return prof + float(np.interp(rp_val, rp_grid, ev_slice))

    if not discrete:
        vals_all = np.array([_val(float(r), True) for r in rp_grid], dtype=np.float64)
        best_k = int(np.argmax(vals_all))
        v_adj_cont = float(vals_all[best_k])
        rp_star_cont = float(rp_grid[best_k])

    rows = []
    for rp0 in init_rps:
        v_stay = _val(rp0, False)
        if not discrete:
            net_gain = v_adj_cont - v_stay
            if net_gain > 0.0:
                adj = 1
                dp = rp_star_cont - rp0
            else:
                adj = 0
                dp = 0.0
        else:
            best_adj_v = -1e300
            best_adj_dp = 0.0
            for d_cand in menu:
                if abs(d_cand) < 1e-12:
                    continue
                rc = float(np.clip(rp0 + d_cand, rp_grid[0], rp_grid[-1]))
                vc = _val(rc, True)
                if vc > best_adj_v:
                    best_adj_v = vc
                    best_adj_dp = rc - rp0
            net_gain = best_adj_v - v_stay
            if net_gain > 0.0:
                adj = 1
                dp = best_adj_dp
            else:
                adj = 0
                dp = 0.0
        rows.append({
            "rp0": float(rp0),
            "adjust": int(adj),
            "dp_pct": float(dp * 100.0),
            "net_value_gain_usd": float(net_gain / ss.FlexSSY * 100_000.0),
        })
    return rows


@nb.njit(cache=True)
def _pe_2d_stationary_dist(
    F_base: np.ndarray,
    Proba: np.ndarray,
    rp_grid: np.ndarray,
    mu: float,
) -> np.ndarray:
    """求解固定宏观稳态下的 2D (a, rp) 调价前平稳截面分布 M(a, rp)。

    使用显式标量三重循环替代 @nb.njit 内的 BLAS matmul，彻底规避 Numba 0.62.1 + NumPy 2.3.5
    在 F-contiguous matmul 输出与循环复用下的静默内存布局缺陷。
    """
    n_a, n_rp = F_base.shape
    M = np.full((n_a, n_rp), 1.0 / (n_a * n_rp), dtype=np.float64)
    PT = np.ascontiguousarray(Proba.T)
    M_f = np.zeros((n_a, n_rp), dtype=np.float64)
    M_new = np.zeros((n_a, n_rp), dtype=np.float64)
    for _ in range(800):
        for ia in range(n_a):
            for irp in range(n_rp):
                M_f[ia, irp] = 0.0
        for ia in range(n_a):
            for irp in range(n_rp):
                q = M[ia, irp]
                if q > 1e-15:
                    jp, wp = _bracket_nonuniform(F_base[ia, irp] - mu, rp_grid)
                    M_f[ia, jp] += q * (1.0 - wp)
                    M_f[ia, jp + 1] += q * wp
        for ja in range(n_a):
            for irp in range(n_rp):
                acc = 0.0
                for ia in range(n_a):
                    acc += PT[ja, ia] * M_f[ia, irp]
                M_new[ja, irp] = acc
        s = 0.0
        for ia in range(n_a):
            for irp in range(n_rp):
                s += M_new[ia, irp]
        if s > 0.0:
            inv_s = 1.0 / s
            for ia in range(n_a):
                for irp in range(n_rp):
                    M_new[ia, irp] *= inv_s
        sup_d = 0.0
        for ia in range(n_a):
            for irp in range(n_rp):
                d = abs(M_new[ia, irp] - M[ia, irp])
                if d > sup_d:
                    sup_d = d
        for ia in range(n_a):
            for irp in range(n_rp):
                M[ia, irp] = M_new[ia, irp]
        if sup_d < 1e-11:
            break
    return M


@nb.njit(cache=True)
def _pe_2d_push_one_step(
    M: np.ndarray,
    F_step: np.ndarray,
    Proba: np.ndarray,
    rp_grid: np.ndarray,
    mu: float,
) -> np.ndarray:
    n_a, n_rp = M.shape
    M_f = np.zeros((n_a, n_rp), dtype=np.float64)
    for ia in range(n_a):
        for irp in range(n_rp):
            q = M[ia, irp]
            if q > 1e-15:
                jp, wp = _bracket_nonuniform(F_step[ia, irp] - mu, rp_grid)
                M_f[ia, jp] += q * (1.0 - wp)
                M_f[ia, jp + 1] += q * wp
    PT = np.ascontiguousarray(Proba.T)
    M_new = np.zeros((n_a, n_rp), dtype=np.float64)
    s = 0.0
    for ja in range(n_a):
        for irp in range(n_rp):
            acc = 0.0
            for ia in range(n_a):
                acc += PT[ja, ia] * M_f[ia, irp]
            M_new[ja, irp] = acc
            s += acc
    if s > 0.0:
        inv_s = 1.0 / s
        for ia in range(n_a):
            for irp in range(n_rp):
                M_new[ia, irp] *= inv_s
    return M_new


def run_preannounced_cost_c2_test(
    p: GE4DParams,
    theta_diag: float = 0.0,
    m_cog: float = 1.0,
    lead_months: int = 3,
    cost_wedge: float = 0.10,
    init_rps: Tuple[float, ...] = C2_INIT_RPS,
    action_mode: str = "discrete_11",
    discount_post_ss: bool = False,
) -> dict:
    """与主线 Module C2 同口径的提前宣布 3 个月后永久 +10% 成本冲击前瞻检验（GE-v4 修正版）。

    GE-v4 理论一致性修正（discount_post_ss=False 为默认规范）：
    - t = 0, 1, 2 成本不变（tau = 0），t >= 3 永久上涨 +10%（tau = +0.10）；
    - 当冲击在 t >= 3 实际落地后，企业对自身已实现的永久高成本采用精确稳态价值 V_post（不对其自身已落地的确定成本再施加宏观认知贴现）；
    - 在提前宣布的 3 个月预告期内（t = 0, 1, 2），每一步对未来预告事件偏离稳态的价值差施加认知贴现 m_cog（3 期累积权重 m_cog^3）；
    - 当 m_cog < 1 且 discount_post_ss=False 时，同步计算并附带 legacy_discounted_post_ss_cum_pp 以便与 GE-v3 透明对照。
    """
    ss = compute_steady_state(p)
    kal = solve_public_kalman(p)
    grids = build_ge4d_grids(p, ss, kal)
    a_grid, rp_grid, Proba = grids["a_grid"], grids["rp_grid"], grids["Proba"]
    ia0 = int(np.argmin(np.abs(a_grid - 0.0)))
    discrete = (action_mode == "discrete_11")

    Y_arr, mc_arr, mcst_arr = macro_aggregates_from_c(np.array([ss.log_C_ss]), p, ss)
    Y_ss = float(Y_arr[0])
    mc_ss = float(mc_arr[0])
    mcst = float(mcst_arr[0])
    menu = np.asarray(p.discrete_menu, dtype=np.float64)

    exp_1m = np.exp((1.0 - p.theta) * rp_grid)
    exp_m = np.exp(-p.theta * rp_grid)
    exp_ma = np.exp(-a_grid)

    def _rpi_for_wedge(w: float) -> np.ndarray:
        return Y_ss * exp_1m[None, :] - (Y_ss * mc_ss * (1.0 + w)) * exp_ma[:, None] * exp_m[None, :]

    rPi_zero = _rpi_for_wedge(0.0)
    rPi_post = _rpi_for_wedge(cost_wedge)

    # 1. Stationary baselines (no-event & exact post-shock; optional legacy post-SS discounting for audit comparison)
    V_base, F_base, d_base = _solve_pe_2d_stationary(p, ss, a_grid, rp_grid, Proba, 0.0, discrete)
    if (not discount_post_ss) or abs(m_cog - 1.0) < 1e-12:
        V_post, _, _ = _solve_pe_2d_stationary(p, ss, a_grid, rp_grid, Proba, cost_wedge, discrete)
    else:
        V_post = V_base.copy()
        tol = 1e-9 * ss.FlexSSY / (1.0 - p.beta)
        for _ in range(1000):
            V_perc = V_base + m_cog * (V_post - V_base)
            V_n, _, _ = _pe_2d_bellman_step(V_perc, Proba, rp_grid, rPi_post, mcst, p.beta, p.mu, menu, discrete)
            if float(np.max(np.abs(V_n - V_post))) < tol:
                V_post = V_n
                break
            V_post = V_n

    # 2. Backward induction across lead = 1, 2, ..., lead_months (t = 2, 1, 0)
    V_cur = V_post
    F_by_lead: Dict[int, np.ndarray] = {}
    d_by_lead: Dict[int, np.ndarray] = {}
    Vperc_by_lead: Dict[int, np.ndarray] = {}
    band_by_lead: Dict[str, dict] = {}

    M_stat = _pe_2d_stationary_dist(F_base, Proba, rp_grid, p.mu)
    base_inact = rp_grid[d_base[ia0] == 0]
    base_band = [float(base_inact[0]), float(base_inact[-1])] if base_inact.size else [0.0, 0.0]
    if not discrete:
        base_rp_star = float(F_base[ia0, 0])
    else:
        w_adj0 = M_stat * (d_base == 1)
        base_rp_star = float(np.sum(w_adj0 * F_base) / max(float(np.sum(w_adj0)), 1e-12))

    for lead in range(1, lead_months + 1):
        V_perc = V_cur if abs(m_cog - 1.0) < 1e-12 else (V_base + m_cog * (V_cur - V_base))
        V_cur, F_l, d_l = _pe_2d_bellman_step(V_perc, Proba, rp_grid, rPi_zero, mcst, p.beta, p.mu, menu, discrete)
        F_by_lead[lead] = F_l
        d_by_lead[lead] = d_l
        Vperc_by_lead[lead] = V_perc
        inact = rp_grid[d_l[ia0] == 0]
        lo_b = float(inact[0]) if inact.size else 0.0
        hi_b = float(inact[-1]) if inact.size else 0.0
        if not discrete:
            rp_star_l = float(F_l[ia0, 0])
        else:
            w_adj_l = M_stat * (d_l == 1)
            rp_star_l = float(np.sum(w_adj_l * F_l) / max(float(np.sum(w_adj_l)), 1e-12))
        band_by_lead[f"L{lead}"] = {
            "lower_band": lo_b,
            "upper_band": hi_b,
            "upper_band_shift_pp": (hi_b - base_band[1]) * 100.0,
            "rp_star_pct": rp_star_l * 100.0,
            "rp_star_shift_pp": (rp_star_l - base_rp_star) * 100.0,
        }

    # 3. Evaluate the 6 probe initial relative prices at t = 0 (lead = lead_months)
    no_event_rows = _eval_pe_2d_at_rps(V_base, Proba, a_grid, rp_grid, p, ss, 0.0, init_rps, discrete)
    preann_rows = _eval_pe_2d_at_rps(Vperc_by_lead[lead_months], Proba, a_grid, rp_grid, p, ss, 0.0, init_rps, discrete)

    # 4. Cross-sectional pre-shock anticipatory inflation over t = 0..lead_months-1 on stationary M(a, rp)
    dp_base_mean = float(np.sum(M_stat * (F_base - rp_grid[None, :])))
    freq_base_mean = float(np.sum(M_stat * d_base))
    M_cur = M_stat.copy()
    excess_infl_path_pp: List[float] = []
    freq_path_pct: List[float] = []
    for lead in range(lead_months, 0, -1):  # t = 0 (L3), t = 1 (L2), t = 2 (L1)
        Ft = F_by_lead[lead]
        dt = d_by_lead[lead]
        dp_t = float(np.sum(M_cur * (Ft - rp_grid[None, :])))
        excess_infl_path_pp.append((dp_t - dp_base_mean) * 100.0)
        freq_path_pct.append(float(np.sum(M_cur * dt)) * 100.0)
        M_cur = _pe_2d_push_one_step(M_cur, Ft, Proba, rp_grid, p.mu)

    legacy_cum_pp = None
    if (not discount_post_ss) and abs(m_cog - 1.0) > 1e-12:
        V_post_leg = V_base.copy()
        tol = 1e-9 * ss.FlexSSY / (1.0 - p.beta)
        for _ in range(1000):
            V_perc_leg = V_base + m_cog * (V_post_leg - V_base)
            V_n_leg, _, _ = _pe_2d_bellman_step(V_perc_leg, Proba, rp_grid, rPi_post, mcst, p.beta, p.mu, menu, discrete)
            if float(np.max(np.abs(V_n_leg - V_post_leg))) < tol:
                V_post_leg = V_n_leg
                break
            V_post_leg = V_n_leg
        V_c_leg = V_post_leg
        F_leg_map: Dict[int, np.ndarray] = {}
        for lead in range(1, lead_months + 1):
            V_c_leg, F_l_leg, _ = _pe_2d_bellman_step(
                V_base + m_cog * (V_c_leg - V_base), Proba, rp_grid, rPi_zero, mcst, p.beta, p.mu, menu, discrete
            )
            F_leg_map[lead] = F_l_leg
        M_leg = M_stat.copy()
        leg_list = []
        for lead in range(lead_months, 0, -1):
            Ft_leg = F_leg_map[lead]
            leg_list.append((float(np.sum(M_leg * (Ft_leg - rp_grid[None, :]))) - dp_base_mean) * 100.0)
            M_leg = _pe_2d_push_one_step(M_leg, Ft_leg, Proba, rp_grid, p.mu)
        legacy_cum_pp = float(np.sum(leg_list))

    return {
        "action_mode": action_mode,
        "discount_post_ss": bool(discount_post_ss),
        "psi_rev": p.psi_rev,
        "theta_diag": theta_diag,
        "m_cog": m_cog,
        "m_cog_lead3_weight": m_cog ** lead_months,
        "lead_months": lead_months,
        "cost_wedge": cost_wedge,
        "steady_inaction_band": base_band,
        "steady_rp_star_pct": base_rp_star * 100.0,
        "steady_cross_section_freq_pct": freq_base_mean * 100.0,
        "band_by_lead": band_by_lead,
        "cross_section_pre_shock": {
            "excess_infl_path_pp": excess_infl_path_pp,
            "cum_excess_infl_pp": float(np.sum(excess_infl_path_pp)),
            "freq_path_pct": freq_path_pct,
            "legacy_discounted_post_ss_cum_pp": legacy_cum_pp,
        },
        "probe_6pt_no_event": {
            "adj_rate": float(np.mean([r["adjust"] for r in no_event_rows])),
            "mean_dp_pct": float(np.mean([r["dp_pct"] for r in no_event_rows])),
            "mean_net_gain_usd": float(np.mean([r["net_value_gain_usd"] for r in no_event_rows])),
            "rows": no_event_rows,
        },
        "probe_6pt_preannounced_t0": {
            "adj_rate": float(np.mean([r["adjust"] for r in preann_rows])),
            "mean_dp_pct": float(np.mean([r["dp_pct"] for r in preann_rows])),
            "mean_net_gain_usd": float(np.mean([r["net_value_gain_usd"] for r in preann_rows])),
            "rows": preann_rows,
        },
    }


# =============================================================================
# 6. 全量 4D 行为一般均衡基准套件（与 run_all_ge_benchmarks.py Model C rho099 完全同口径）
# =============================================================================


def _draw_macro_path(p: GE4DParams, T: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dS = np.empty(T, dtype=np.float64)
    zt = p.mu
    for t in range(T):
        zt = (1.0 - p.rho_z) * p.mu + p.rho_z * zt + p.sigma_u * rng.standard_normal()
        dS[t] = zt + p.sigma_eta * rng.standard_normal()
    return dS


def _compute_half_life(irf_c_pct: np.ndarray) -> float:
    if irf_c_pct.size == 0 or irf_c_pct[0] <= 0.0:
        return float("nan")
    half_target = 0.5 * irf_c_pct[0]
    for h in range(1, irf_c_pct.size):
        if irf_c_pct[h] <= half_target:
            y0, y1 = float(irf_c_pct[h - 1]), float(irf_c_pct[h])
            if abs(y0 - y1) < 1e-12:
                return float(h)
            return float((h - 1) + (y0 - half_target) / (y0 - y1))
    return float(irf_c_pct.size)


def _draw_antithetic_macro_paths(p: GE4DParams, T_each: int, n_pairs: int, seed: int) -> List[np.ndarray]:
    """生成 n_pairs 对正负对偶（antithetic）宏观名义总需求路径，数学上严格消除 rho_z=0.99 下的单路径均值漂移。"""
    rng = np.random.default_rng(seed)
    paths: List[np.ndarray] = []
    for _ in range(n_pairs):
        u_eps = rng.standard_normal(T_each)
        eta_eps = rng.standard_normal(T_each)
        for sign in (1.0, -1.0):
            dS = np.empty(T_each, dtype=np.float64)
            zt = p.mu
            for t in range(T_each):
                zt = (1.0 - p.rho_z) * p.mu + p.rho_z * zt + sign * p.sigma_u * u_eps[t]
                dS[t] = zt + sign * p.sigma_eta * eta_eps[t]
            paths.append(dS)
    return paths


def _eval_antithetic_steady_panel(
    bsol: BehavioralGE4DSolution,
    paths: List[np.ndarray],
    burn: int,
    n_firms: int,
    base_seed: int,
) -> dict:
    """在多条正负对偶路径上运行精确市场出清面板并汇总无均值漂移稳态统计量。"""
    c_chunks, pi_chunks, f12_pi_chunks, f12_dS_chunks = [], [], [], []
    freq_chunks, abs_dp_chunks, up_chunks, off_chunks = [], [], [], []
    for k, dS in enumerate(paths):
        sim = simulate_behavioral_clearing(bsol, dS, n_firms=n_firms, seed=base_seed + k)
        c_chunks.append(sim["c"][burn:])
        pi_chunks.append(sim["pi"][burn:])
        f12_pi_chunks.append(100.0 * sim["f12_pi"][burn:])
        f12_dS_chunks.append(100.0 * sim["f12_dS"][burn:])
        freq_chunks.append(sim["freq"][burn:])
        abs_dp_chunks.append(sim["mean_abs_dp"][burn:])
        up_chunks.append(sim["frac_up"][burn:])
        off_chunks.append(sim["off_menu_frac"][burn:])
    c_p = np.concatenate(c_chunks)
    pi_p = np.concatenate(pi_chunks)
    f12_pi = np.concatenate(f12_pi_chunks)
    f12_dS = np.concatenate(f12_dS_chunks)
    freq_p = np.concatenate(freq_chunks)
    sol = bsol.sol
    return {
        "psi_rev": sol.params.psi_rev,
        "action_mode": sol.params.action_mode,
        "grid": [len(sol.z_grid), len(sol.rad_grid), len(sol.a_grid), len(sol.rp_grid)],
        "ks_solver": sol.params.ks_solver,
        "ks_iters": sol.ks_iters,
        "weighted_g_err": sol.weighted_g_err,
        "max_g_err": sol.max_g_err,
        "bellman_residual": sol.bellman_residual,
        "solve_seconds": sol.solve_seconds,
        "c_ss_det": sol.c_ss_det,
        "z_hat_sd_ann_pct": sol.z_hat_sd_ann_pct,
        "den_haan_pi_r2": sol.den_haan_pi_r2,
        "den_haan_pi_rmse": sol.den_haan_pi_rmse,
        "den_haan_pi_max_err": sol.den_haan_pi_max_err,
        "den_haan_c_r2": sol.den_haan_c_r2,
        "den_haan_c_max_err": sol.den_haan_c_max_err,
        "ks_var_c_x1e4": sol.ks_var_c_x1e4,
        "act_var_c_x1e4": sol.act_var_c_x1e4,
        "n_antithetic_paths": len(paths),
        "T_used": int(c_p.shape[0]),
        "f_a_monthly": float(np.mean(freq_p)),
        "n_a_annual": float(12.0 * np.mean(freq_p)),
        "mean_abs_dp": float(np.mean(np.concatenate(abs_dp_chunks))),
        "frac_increases": float(np.mean(np.concatenate(up_chunks))),
        "off_menu_frac": float(np.mean(np.concatenate(off_chunks))),
        "var_c_x1e4": float(np.var(c_p, ddof=1)) * 1e4,
        "sd_c": float(np.std(c_p, ddof=1)),
        "pi_ann_mean_pct": float(np.mean(pi_p)) * 1200.0,
        "pi_monthly_sd_pct": float(np.std(pi_p, ddof=1)) * 100.0,
        "exp_12m_mean_pct": float(np.mean(f12_pi)),
        "exp_12m_sd_pct": float(np.std(f12_pi, ddof=1)),
        "exp_12m_dS_mean_pct": float(np.mean(f12_dS)),
        "exp_12m_dS_sd_pct": float(np.std(f12_dS, ddof=1)),
        "freq_Q": bsol.freq_Q,
        "mean_abs_dp_Q": bsol.mean_abs_dp_Q,
        "var_c_Q_x1e4": bsol.var_c_Q_x1e4,
    }


def _calibrate_behavioral_psi_rev(
    bparams0: BehavioralGE4DParams,
    cal_paths: List[np.ndarray],
    burn: int,
    n_firms: int,
    target_freq: float = 0.087,
) -> Tuple[float, BehavioralGE4DSolution, List[dict]]:
    """按零扩散 Young 精确遍历频率（带 G/V 热启动 + 保护割线二分）高精度校准 psi_rev（目标 8.700% ± 0.003pp）。"""
    lo, hi = 0.0200, 0.0228
    f_lo: Optional[float] = None
    f_hi: Optional[float] = None
    hist = []
    best = None
    G_warm = None
    V_warm = None
    use_young_freq = (bparams0.ge.ks_solver != "legacy_4d")

    for it in range(11):
        if f_lo is not None and f_hi is not None and abs(f_lo - f_hi) > 1e-9:
            # Safeguarded secant inside [lo + 0.15*(hi-lo), hi - 0.15*(hi-lo)]
            sec = lo + (target_freq - f_lo) * (hi - lo) / (f_hi - f_lo)
            pad = 0.15 * (hi - lo)
            mid = float(np.clip(sec, lo + pad, hi - pad))
        else:
            mid = 0.5 * (lo + hi)
        bp_mid = replace(bparams0, ge=replace(bparams0.ge, psi_rev=mid))
        bsol = solve_behavioral_ge_4d(bp_mid, verbose=False, G_init=G_warm, V_init=V_warm)
        G_warm = bsol.sol.G_surf
        V_warm = bsol.sol.V
        if use_young_freq:
            f_sim = float(bsol.sol.sim_freq)
        else:
            f_vals = []
            for k, dS in enumerate(cal_paths):
                sim = simulate_behavioral_clearing(bsol, dS, n_firms=n_firms, seed=42 + k)
                f_vals.append(float(np.mean(sim["freq"][burn:])))
            f_sim = float(np.mean(f_vals))
        hist.append({
            "psi_rev": mid,
            "freq_sim": f_sim,
            "freq_Q": bsol.freq_Q,
            "ks_iters": bsol.sol.ks_iters,
            "weighted_g_err": bsol.sol.weighted_g_err,
            "den_haan_pi_r2": bsol.sol.den_haan_pi_r2,
        })
        print(
            f"  [{bparams0.variant} cal {it+1:2d}] psi_rev={mid:.6f} -> freq={f_sim*100:.4f}%, "
            f"KS={bsol.sol.ks_iters}, DH_pi_R2={bsol.sol.den_haan_pi_r2:.5f}, "
            f"1s_RMSE={bsol.sol.weighted_g_err:.2e} ({bsol.sol.solve_seconds:.0f}s)",
            flush=True,
        )
        if best is None or abs(f_sim - target_freq) < abs(best[2] - target_freq):
            best = (mid, bsol, f_sim)
        if abs(f_sim - target_freq) < 3e-5:
            break
        if f_sim > target_freq:
            lo = mid
            f_lo = f_sim
            if f_hi is None and hi - lo < 6e-4:
                hi += 0.0025
        else:
            hi = mid
            f_hi = f_sim
            if f_lo is None and hi - lo < 6e-4:
                lo = max(0.015, lo - 0.0025)
    assert best is not None
    return best[0], best[1], hist


def _panel_stats_behavioral(bsol: BehavioralGE4DSolution, sim: dict, burn: int) -> dict:
    sol = bsol.sol
    c_p = sim["c"][burn:]
    pi_p = sim["pi"][burn:]
    f12 = 100.0 * sim["f12"][burn:]
    return {
        "psi_rev": sol.params.psi_rev,
        "action_mode": sol.params.action_mode,
        "grid": [len(sol.z_grid), len(sol.rad_grid), len(sol.a_grid), len(sol.rp_grid)],
        "ks_iters": sol.ks_iters,
        "weighted_g_err": sol.weighted_g_err,
        "max_g_err": sol.max_g_err,
        "bellman_residual": sol.bellman_residual,
        "solve_seconds": sol.solve_seconds,
        "T_used": int(c_p.shape[0]),
        "f_a_monthly": float(np.mean(sim["freq"][burn:])),
        "n_a_annual": float(12.0 * np.mean(sim["freq"][burn:])),
        "mean_abs_dp": float(np.mean(sim["mean_abs_dp"][burn:])),
        "frac_increases": float(np.mean(sim["frac_up"][burn:])),
        "off_menu_frac": float(np.mean(sim["off_menu_frac"][burn:])),
        "var_c_x1e4": float(np.var(c_p, ddof=1)) * 1e4,
        "sd_c": float(np.std(c_p, ddof=1)),
        "pi_ann_mean_pct": float(np.mean(pi_p)) * 1200.0,
        "pi_monthly_sd_pct": float(np.std(pi_p, ddof=1)) * 100.0,
        "exp_12m_mean_pct": float(np.mean(f12)),
        "exp_12m_sd_pct": float(np.std(f12, ddof=1)),
        "freq_Q": bsol.freq_Q,
        "mean_abs_dp_Q": bsol.mean_abs_dp_Q,
        "var_c_Q_x1e4": bsol.var_c_Q_x1e4,
    }


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def _summarize_mit_cost_result(mit_res: dict, tau_arr: np.ndarray, w_total: float, design: str, ks_h0: Optional[float] = None) -> dict:
    pt = mit_res["log_P_excess"] / w_total
    c_old = 100.0 * mit_res["c_vs_old_ss"]
    c_gap = 100.0 * mit_res["c_nat_gap"]
    pi_ann = 1200.0 * mit_res["pi"]
    flex_drop_24m = float(np.sum(tau_arr[:24]) * 100.0 / 12.0)  # +20.00%·yr for oneshot +10%, +16.25%·yr for phased 4x2.5% qtr
    tot_drop_24m = float(-np.sum(c_old[:24]) / 12.0)
    nat_gap_24m = float(np.sum(c_gap[:24]) / 12.0)  # = flex_drop_24m - tot_drop_24m (nominal rigidity cushion when > 0)
    pi_mu_ann = 1200.0 * float(mit_res.get("pi_ss", 0.0028))
    ext_idx = int(np.argmax(np.abs(pi_ann[:12] - pi_mu_ann)))
    out = {
        "magnitude": float(w_total),
        "design": design,
        "mit_converged": bool(mit_res.get("converged", True)),
        "mit_max_pi_err": float(mit_res["max_pi_err"]),
        "mit_max_clear_res": float(mit_res.get("max_clear_res", 0.0)),
        "impact_freq_pct": float(mit_res["freq"][0]) * 100.0,
        "pass_through_h0": float(pt[0]),
        "pass_through_h1": float(pt[1]),
        "pass_through_h3": float(pt[3]),
        "pass_through_h6": float(pt[6]),
        "pass_through_h9": float(pt[9]),
        "pass_through_h11": float(pt[11]),
        "pass_through_h23": float(pt[23]),
        "pass_through_mean_12m": float(np.mean(pt[:12])),
        "pass_through_path": pt[:12].tolist(),
        "pass_through_path_24m": pt[:24].tolist(),
        "peak_pi_ann_pct": float(np.max(pi_ann[:12])),
        "trough_pi_ann_pct": float(np.min(pi_ann[:12])),
        "signed_extreme_pi_ann_pct": float(pi_ann[ext_idx]),
        "cum_c_vs_old_ss_12m_pct_yr": float(-np.sum(c_old[:12]) / 12.0),
        "cum_c_vs_old_ss_24m_pct_yr": tot_drop_24m,
        "flex_price_natural_drop_24m_pct_yr": flex_drop_24m,
        "nominal_rigidity_cushion_24m_pct_yr": nat_gap_24m,
        "cum_abs_nat_gap_24m_pct_yr": float(np.sum(np.abs(c_gap[:24])) / 12.0),
        "output_vs_old_ss_pct": c_old[:24].tolist(),
        "output_gap_vs_new_natural_pct": c_gap[:24].tolist(),
    }
    if ks_h0 is not None:
        out["ks_vs_mit_h0_pt_diff_pp"] = float((ks_h0 - float(pt[0])) * 100.0)
    return out


def run_full_behavioral_variant(
    variant: str,
    theta_diag: float,
    m_cog: float,
    policies_buf: dict,
    diag_j_lag: int = 1,
    ge_params_override: Optional[GE4DParams] = None,
    return_solutions: bool = False,
) -> dict:
    """运行单个行为一般均衡变体的全分辨率 GE-v4 4D 求解与全套宏观/微观实验。"""
    t0 = time.perf_counter()
    ge_base = ge_params_override if ge_params_override is not None else model_c_rho099_params()
    print(
        f"\n================ Model C-{variant.upper()}: GE-v4 4D 行为一般均衡 "
        f"(rho_z={ge_base.rho_z}, sm={ge_base.sm}, theta_diag={theta_diag}, J={diag_j_lag}, m_cog={m_cog:.6f}) ================",
        flush=True,
    )
    bp0 = BehavioralGE4DParams(
        variant=variant,
        ge=ge_base,
        theta_diag=theta_diag,
        m_cog=m_cog,
        diag_j_lag=diag_j_lag,
    )
    res: dict = {
        "variant": variant,
        "theta_diag": theta_diag,
        "diag_j_lag": diag_j_lag,
        "m_cog_monthly": m_cog,
        "m_cog_quarterly_equiv": m_cog ** 3,
    }

    # 1. High-precision antithetic calibration to 8.700% +- 0.005pp (zero mean drift)
    cal_paths = _draw_antithetic_macro_paths(bp0.ge, T_each=900, n_pairs=2, seed=123)
    psi_star, bsol_c, cal_hist = _calibrate_behavioral_psi_rev(bp0, cal_paths, burn=150, n_firms=3000)
    p_cal = bsol_c.sol.params
    res["calibration"] = {"target_freq": 0.087, "tol": 5e-5, "psi_rev": psi_star, "history": cal_hist}

    # Solve 11-point discrete menu at calibrated psi_rev (warm-started from continuous equilibrium)
    bp_disc = replace(bp0, ge=replace(p_cal, action_mode="discrete_11"))
    bsol_d = solve_behavioral_ge_4d(
        bp_disc, verbose=False, G_init=bsol_c.sol.G_surf, V_init=bsol_c.sol.V
    )

    res["kalman_public"] = {
        "K_S": bsol_c.sol.kalman.K_S,
        "sd_e": bsol_c.sol.kalman.sd_e,
        "rho_z": p_cal.rho_z,
        "sigma_u": p_cal.sigma_u,
        "sigma_eta": p_cal.sigma_eta,
    }
    res["den_haan_diagnostics"] = {
        "continuous": {
            "c_ss_det": bsol_c.sol.c_ss_det,
            "z_hat_sd_ann_pct": bsol_c.sol.z_hat_sd_ann_pct,
            "1step_pi_rmse_pct": bsol_c.sol.weighted_g_err * 100.0,
            "1step_pi_max_err_pct": bsol_c.sol.max_g_err * 100.0,
            "den_haan_pi_r2": bsol_c.sol.den_haan_pi_r2,
            "den_haan_pi_rmse_pct": bsol_c.sol.den_haan_pi_rmse * 100.0,
            "den_haan_pi_max_err_pct": bsol_c.sol.den_haan_pi_max_err * 100.0,
            "den_haan_c_r2": bsol_c.sol.den_haan_c_r2,
            "den_haan_c_max_err_pct": bsol_c.sol.den_haan_c_max_err * 100.0,
            "act_var_c_x1e4": bsol_c.sol.act_var_c_x1e4,
            "ks_var_c_x1e4": bsol_c.sol.ks_var_c_x1e4,
        },
        "discrete_11": {
            "c_ss_det": bsol_d.sol.c_ss_det,
            "den_haan_pi_r2": bsol_d.sol.den_haan_pi_r2,
            "den_haan_c_r2": bsol_d.sol.den_haan_c_r2,
            "act_var_c_x1e4": bsol_d.sol.act_var_c_x1e4,
            "ks_var_c_x1e4": bsol_d.sol.ks_var_c_x1e4,
        },
    }

    # 2. Long-sample antithetic steady state panel (4 pairs = 8 paths x 750 valid months = 6,000 months, exact 3.36% mean)
    ss_paths = _draw_antithetic_macro_paths(p_cal, T_each=900, n_pairs=4, seed=321)
    res["steady_continuous"] = _eval_antithetic_steady_panel(bsol_c, ss_paths, burn=150, n_firms=4000, base_seed=7)
    res["steady_discrete_11"] = _eval_antithetic_steady_panel(bsol_d, ss_paths, burn=150, n_firms=4000, base_seed=7)
    print(
        f"  steady cont: freq={res['steady_continuous']['f_a_monthly']*100:.3f}%, "
        f"|dp|={res['steady_continuous']['mean_abs_dp']*100:.2f}%, "
        f"pi={res['steady_continuous']['pi_ann_mean_pct']:.3f}%, "
        f"Var(C)={res['steady_continuous']['var_c_x1e4']:.4f}e-4, "
        f"DH_pi_R2={bsol_c.sol.den_haan_pi_r2:.5f}, DH_c_R2={bsol_c.sol.den_haan_c_r2:.5f}",
        flush=True,
    )
    print(
        f"  steady disc: freq={res['steady_discrete_11']['f_a_monthly']*100:.3f}%, "
        f"|dp|={res['steady_discrete_11']['mean_abs_dp']*100:.2f}%, "
        f"Var(C)={res['steady_discrete_11']['var_c_x1e4']:.4f}e-4, "
        f"off-menu={res['steady_discrete_11']['off_menu_frac']*100:.3f}%",
        flush=True,
    )

    # 3. Monetary shock IRF (Transitory level eta_0 = +sigma_eta, H=180 + 20-seed CRN panel H=72)
    H = 72
    H_long = 180
    ds_base_long = np.full(H_long, p_cal.mu)
    ds_mon_long = ds_base_long.copy()
    ds_mon_long[0] += p_cal.sigma_eta
    yb_long = simulate_behavioral_young_path(bsol_c, ds_base_long, n_rp_hist=641)
    ym_long = simulate_behavioral_young_path(bsol_c, ds_mon_long, n_rp_hist=641)
    irf_c_long = 100.0 * (ym_long["c"] - yb_long["c"]) / p_cal.sigma_eta
    irf_p_long = 100.0 * (ym_long["log_P"] - yb_long["log_P"]) / p_cal.sigma_eta
    irf_c = irf_c_long[:H]
    irf_p = irf_p_long[:H]
    yb = {k: (v[:H] if isinstance(v, np.ndarray) else v) for k, v in yb_long.items()}
    ds_base = ds_base_long[:H]

    pre, Hp, n_seeds = 150, 72, 20
    panel_irfs = []
    for s in range(n_seeds):
        dsb = np.full(pre + Hp, p_cal.mu)
        dsm = dsb.copy()
        dsm[pre] += p_cal.sigma_eta
        eb = simulate_behavioral_clearing(bsol_c, dsb, n_firms=4000, seed=1000 + s)
        em = simulate_behavioral_clearing(bsol_c, dsm, n_firms=4000, seed=1000 + s)
        panel_irfs.append(100.0 * (em["c"][pre:] - eb["c"][pre:]) / p_cal.sigma_eta)
    panel_irfs = np.asarray(panel_irfs)
    panel_mean = panel_irfs.mean(axis=0)
    res["monetary_irf"] = {
        "method": "Fine-grid smooth Young (n_rp_hist=641, H=180) + 20-seed CRN panel (H=72)",
        "shock_size": p_cal.sigma_eta,
        "n_rp_hist": 641,
        "irf_c_pct": irf_c.tolist(),
        "irf_p_pct": irf_p.tolist(),
        "irf_c_pct_180m": irf_c_long.tolist(),
        "cum_output_mult": float(np.sum(irf_c[:36]) / 100.0),
        "cum_output_mult_36m": float(np.sum(irf_c[:36]) / 100.0),
        "cum_output_mult_60m": float(np.sum(irf_c[:60]) / 100.0),
        "cum_output_mult_72m": float(np.sum(irf_c) / 100.0),
        "cum_output_mult_180m": float(np.sum(irf_c_long) / 100.0),
        "cum_pos_mult": float(np.sum(irf_c_long[irf_c_long > 0.0]) / 100.0),
        "cum_neg_mult": float(np.sum(irf_c_long[irf_c_long < 0.0]) / 100.0),
        "half_life_months": _compute_half_life(irf_c),
        "burn_c_drift": yb_long["burn_c_drift"],
        "panel_check": {
            "n_seeds": n_seeds,
            "n_firms": 4000,
            "prewarm": pre,
            "irf_c_mean_pct": panel_mean.tolist(),
            "irf_c_sd_pct": panel_irfs.std(axis=0, ddof=1).tolist(),
            "cum_output_mult_mean": float(panel_irfs[:, :36].sum(axis=1).mean() / 100.0),
            "cum_output_mult_36m_mean": float(panel_irfs[:, :36].sum(axis=1).mean() / 100.0),
            "cum_output_mult_60m_mean": float(panel_irfs[:, :60].sum(axis=1).mean() / 100.0),
            "cum_output_mult_72m_mean": float(panel_irfs.sum(axis=1).mean() / 100.0),
            "cum_pos_mult_mean": float(np.sum(panel_mean[panel_mean > 0.0]) / 100.0),
            "cum_neg_mult_mean": float(np.sum(panel_mean[panel_mean < 0.0]) / 100.0),
            "half_life_months": _compute_half_life(panel_mean),
        },
    }
    print(
        f"  monetary IRF (eta_0): Young 36m/60m/180m={res['monetary_irf']['cum_output_mult_36m']:.3f}/"
        f"{res['monetary_irf']['cum_output_mult_60m']:.3f}/{res['monetary_irf']['cum_output_mult_180m']:.3f} "
        f"(pos={res['monetary_irf']['cum_pos_mult']:.3f}, neg={res['monetary_irf']['cum_neg_mult']:.3f}, "
        f"HL={res['monetary_irf']['half_life_months']:.2f}m), "
        f"panel 36m={res['monetary_irf']['panel_check']['cum_output_mult_36m_mean']:.3f}",
        flush=True,
    )

    # 3b. Persistent trend shock IRF (u_0 = +sigma_u => dS_h = mu + rho_z^h * sigma_u, H=180)
    if p_cal.rho_z > 0.0 and p_cal.sigma_u > 0.0:
        # Scale impulse by +0.01/12 (+1pp annualized initial trend shock) so units are directly readable (% output per +1pp ann trend shock)
        u0_imp = 0.01 / 12.0
        ds_trend = p_cal.mu + (p_cal.rho_z ** np.arange(H_long)) * u0_imp
        yt_tr = simulate_behavioral_young_path(bsol_c, ds_trend, n_rp_hist=641)
        dc_tr_pct = 100.0 * (yt_tr["c"] - yb_long["c"])
        dpi_tr_ann = 1200.0 * (yt_tr["pi"] - yb_long["pi"])
        df12_tr_pp = 100.0 * (yt_tr["f12_pi"] - yb_long["f12_pi"])
        res["persistent_trend_irf"] = {
            "shock_design": "Persistent trend innovation u_0 = +1.0pp/yr (decays as rho_z^h)",
            "u0_ann_pp": 1.0,
            "c_pct_72m": dc_tr_pct[:72].tolist(),
            "pi_ann_pp_72m": dpi_tr_ann[:72].tolist(),
            "f12_pi_pp_72m": df12_tr_pp[:72].tolist(),
            "cum_output_pct_yr_36m": float(np.sum(dc_tr_pct[:36]) / 12.0),
            "cum_output_pct_yr_60m": float(np.sum(dc_tr_pct[:60]) / 12.0),
            "cum_output_pct_yr_180m": float(np.sum(dc_tr_pct) / 12.0),
            "peak_c_pct": float(np.max(dc_tr_pct)),
            "peak_c_month": int(np.argmax(dc_tr_pct)),
            "pi_ann_h0_pp": float(dpi_tr_ann[0]),
            "pi_ann_h12_pp": float(dpi_tr_ann[12]),
            "pi_ann_h24_pp": float(dpi_tr_ann[24]),
        }
    else:
        res["persistent_trend_irf"] = {"applicable": False}

    # 4. +8% persistent surge (with both exact endogenous f12_pi and exogenous f12_dS)
    ds_surge = np.full(H, p_cal.mu + 0.08 / 12.0)
    ys = simulate_behavioral_young_path(bsol_c, ds_surge)
    res["realtime_8pct_surge"] = [
        {
            "h": h,
            "true_z_ann_pct": (p_cal.mu + 0.08 / 12.0) * 1200.0,
            "obj_z_hat_ann_pct": float(ys["z_hat"][h]) * 1200.0,
            "act_z_belief_ann_pct": float(ys["z_act"][h]) * 1200.0,
            "exp_12m_pct": float(ys["f12_pi"][h]) * 100.0,
            "exp_12m_dS_pct": float(ys["f12_dS"][h]) * 100.0,
            "pi_ann_pct": float(ys["pi"][h]) * 1200.0,
            "freq_pct": float(ys["freq"][h]) * 100.0,
            "output_gap_pct": float(ys["c"][h] - yb["c"][h]) * 100.0,
        }
        for h in range(24)
    ]

    # 5. Common cost / tariff shocks: BOTH KS-surface simulation AND exact MIT-shock perfect-foresight paths
    shock_specs = {
        "cost_up_10pct": (0.10, "oneshot"),
        "cost_down_10pct": (-0.10, "oneshot"),
        "cost_up_5pct": (0.05, "oneshot"),
        "cost_down_5pct": (-0.05, "oneshot"),
        "tariff_phased_4x2.5pct": (0.10, "phased4"),
    }
    cost_results = {}
    for sname, (mag, kind) in shock_specs.items():
        tau = np.zeros(H)
        if kind == "oneshot":
            tau[:] = mag
        else:
            for q in range(4):
                tau[q:] += mag / 4.0
        yt = simulate_behavioral_young_path(bsol_c, ds_base, common_cost_path=tau)
        dP = yt["log_P"] - yb["log_P"]
        dc = yt["c"] - yb["c"]
        pt = dP / mag
        cost_results[sname] = {
            "magnitude": mag,
            "design": (
                "KS-surface unanticipated one-time permanent primary-cost wedge"
                if kind == "oneshot"
                else "KS-surface four sequential monthly unanticipated +2.5% wedges"
            ),
            "impact_freq_pct": float(yt["freq"][0]) * 100.0,
            "pass_through_h0": float(pt[0]),
            "pass_through_h1": float(pt[1]),
            "pass_through_h3": float(pt[3]),
            "pass_through_h6": float(pt[6]),
            "pass_through_h11": float(pt[11]),
            "pass_through_path": pt[:12].tolist(),
            "pass_through_path_long": pt.tolist(),
            "output_vs_old_ss_pct": (100.0 * dc[:24]).tolist(),
            "output_gap_vs_new_natural_pct": (100.0 * (dc + tau)[:24]).tolist(),
        }
    for m_str in ("10", "5"):
        up = cost_results[f"cost_up_{m_str}pct"]
        dn = cost_results[f"cost_down_{m_str}pct"]
        cost_results[f"asymmetry_{m_str}pct_h0_ratio"] = up["pass_through_h0"] / max(dn["pass_through_h0"], 1e-9)
    res["common_cost_tariffs"] = cost_results

    # 5b. Exact MIT-shock transitions (zero G_surf extrapolation error, <1e-6 precision)
    mit_results: dict = {}
    mit_ss_cache = None
    for sname, mag in (("cost_up_10pct", 0.10), ("cost_down_10pct", -0.10), ("cost_up_5pct", 0.05), ("cost_down_5pct", -0.05)):
        tau_arr = np.full(H, mag, dtype=np.float64)
        mr = solve_mit_cost_transition(p_cal, tau_arr, m_cog=m_cog, n_rp_hist=641, mit_ss=mit_ss_cache)
        mit_ss_cache = mr["mit_ss"]
        mit_results[sname] = _summarize_mit_cost_result(
            mr, tau_arr, mag,
            "Exact MIT unanticipated permanent primary-cost wedge (normalized Bellman V/C)",
            ks_h0=cost_results[sname]["pass_through_h0"],
        )
    # Quarterly phased 4 x +2.5% (months 0, 3, 6, 9): BOTH unanticipated AND pre-announced at t=0
    mr_ph_un = solve_mit_phased_unanticipated_cost(
        p_cal, step_mag=0.025, n_steps=4, step_interval=3, H_total=H, m_cog=m_cog, n_rp_hist=641,
    )
    mit_results["phased_qtr_unanticipated_4x2.5pct"] = _summarize_mit_cost_result(
        mr_ph_un, mr_ph_un["tau"], 0.10,
        "Exact MIT four sequential unanticipated quarterly +2.5% wedges (months 0,3,6,9)",
    )
    tau_ph_pre = np.zeros(H, dtype=np.float64)
    for q in range(4):
        tau_ph_pre[q * 3 :] += 0.025
    mr_ph_pre = solve_mit_cost_transition(p_cal, tau_ph_pre, m_cog=m_cog, n_rp_hist=641, mit_ss=mit_ss_cache)
    mit_results["phased_qtr_preannounced_4x2.5pct"] = _summarize_mit_cost_result(
        mr_ph_pre, tau_ph_pre, 0.10,
        "Exact MIT pre-announced quarterly +2.5% tariff schedule announced at t=0 (months 0,3,6,9)",
    )
    for m_str in ("10", "5"):
        up = mit_results[f"cost_up_{m_str}pct"]
        dn = mit_results[f"cost_down_{m_str}pct"]
        mit_results[f"asymmetry_{m_str}pct_h0_ratio"] = up["pass_through_h0"] / max(dn["pass_through_h0"], 1e-9)
    res["mit_exact_cost_tariffs"] = mit_results
    print(
        f"  MIT cost h0: +10%={mit_results['cost_up_10pct']['pass_through_h0']*100:.2f}% "
        f"(KS diff={mit_results['cost_up_10pct']['ks_vs_mit_h0_pt_diff_pp']:+.2f}pp), "
        f"-10%={mit_results['cost_down_10pct']['pass_through_h0']*100:.2f}% "
        f"(asym={mit_results['asymmetry_10pct_h0_ratio']:.2f}x) | "
        f"Phased cushion(un/pre)={mit_results['phased_qtr_unanticipated_4x2.5pct']['nominal_rigidity_cushion_24m_pct_yr']:.3f}/"
        f"{mit_results['phased_qtr_preannounced_4x2.5pct']['nominal_rigidity_cushion_24m_pct_yr']:.3f}",
        flush=True,
    )

    # 6. 6pp unannounced Kalman-learning disinflation sacrifice ratio & peak-to-trough drop
    T_high, T_post = 120, 72
    ds_dis = np.concatenate([np.full(T_high, p_cal.mu + 0.06 / 12.0), np.full(T_post, p_cal.mu)])
    ds_norm = np.full(T_high + T_post, p_cal.mu)
    yd = simulate_behavioral_young_path(bsol_c, ds_dis, n_rp_hist=641)
    yn = simulate_behavioral_young_path(bsol_c, ds_norm, n_rp_hist=641)
    gap = 100.0 * (yd["c"][T_high:] - yn["c"][T_high:])
    pi_post_ann = 1200.0 * yd["pi"][T_high:]
    pre_gap = float(100.0 * (yd["c"][T_high - 1] - yn["c"][T_high - 1]))
    min_gap = float(np.min(gap[:36]))
    sr = {f"T{n}": float(-np.sum(gap[:n]) / 12.0 / 6.0) for n in (24, 36, 60, 72)}
    sr_rec = {f"T{n}": float(-np.sum(np.minimum(gap[:n], 0.0)) / 12.0 / 6.0) for n in (24, 36, 60, 72)}
    res["disinflation_6pp"] = {
        "design": "Unannounced Kalman-learning disinflation: 120m at mu+6pp, then permanent return to mu; gap vs deterministic low-inflation steady state",
        "sacrifice_ratio_ann": sr["T60"],
        "sacrifice_ratio_by_truncation": sr,
        "recession_only_sr": sr_rec,
        "pre_switch_output_gap_pct": pre_gap,
        "min_gap_pct": min_gap,
        "peak_to_trough_drop_pct": pre_gap - min_gap,
        "cum_excess_pi_12m_pct": float(np.sum(pi_post_ann[:12] - 1200.0 * p_cal.mu) / 12.0),
        "pre_switch_z_hat_ann_pct": float(yd["z_hat"][T_high - 1]) * 1200.0,
        "pre_switch_z_act_ann_pct": float(yd["z_act"][T_high - 1]) * 1200.0,
        "pre_switch_true_trend_ann_pct": (p_cal.mu + 0.06 / 12.0) * 1200.0,
        "output_gap_path_pct": gap[:36].tolist(),
        "pi_ann_path_pct": pi_post_ann[:36].tolist(),
        "end_gap_pct": float(gap[-1]),
    }
    print(
        f"  disinflation: SR(T24/36/60)={sr['T24']:.3f}/{sr['T36']:.3f}/{sr['T60']:.3f}, "
        f"peak-to-trough={pre_gap - min_gap:.3f}pp, cum_exc_pi_12m={res['disinflation_6pp']['cum_excess_pi_12m_pct']:.3f}pp",
        flush=True,
    )

    # 7. Endogenous GE CG (2015) orthogonality regression & Werning (2022) expectation pass-through
    res["endogenous_ge_cg_regression"] = run_endogenous_ge_cg_regression(bsol_c)
    res["werning_passthrough"] = compute_werning_passthrough(bsol_c.sol, dz_ann_pp=1.0, m_cog=m_cog)
    eg_q = res["endogenous_ge_cg_regression"]["k3_quarterly"]
    wp = res["werning_passthrough"]
    print(
        f"  Endog GE CG(k=3): beta_exact={eg_q['beta_ge_exact_pooled']:+.3f} (SE {eg_q['beta_ge_exact_path_se']:.3f}), "
        f"orthog_c={eg_q['orthog_err_on_c_slope_pooled']:+.3f}, naive_dS={eg_q['beta_naive_dS_proxy_pooled']:+.3f} | "
        f"Werning PE/GE={wp.get('werning_pe_passthrough_ann', float('nan')):.3f}/{wp.get('werning_ge_passthrough_ann', float('nan')):.3f}",
        flush=True,
    )

    # 8. Expectation regressions (Model D private-signal & public-only)
    res["expectation_regressions"] = {
        "model_d_default_rho090": run_behavioral_expectation_regressions(
            p_info=InfoMicroParams(),
            theta_diag=theta_diag,
            m_cog=m_cog,
            public_only=False,
            n_histories=400,
            n_firms=200,
            T=240,
            burn=60,
            seed=2026,
            diag_j_lag=diag_j_lag,
        ),
        "model_d_large_sample_T4800": run_behavioral_expectation_regressions(
            p_info=InfoMicroParams(),
            theta_diag=theta_diag,
            m_cog=m_cog,
            public_only=False,
            n_histories=24,
            n_firms=200,
            T=4800,
            burn=60,
            seed=2027,
            diag_j_lag=diag_j_lag,
        ),
        "model_d_rho099_matched": run_behavioral_expectation_regressions(
            p_info=InfoMicroParams(
                pi_bar=0.0028,
                rho_z=MODEL_C_RHO099_RHO_Z,
                sigma_u=MODEL_C_RHO099_SIGMA_U,
                sigma_eta=MODEL_C_RHO099_SIGMA_ETA,
                sigma_eps=0.0038,
            ),
            theta_diag=theta_diag,
            m_cog=m_cog,
            public_only=False,
            n_histories=400,
            n_firms=200,
            T=240,
            burn=60,
            seed=2026,
            diag_j_lag=diag_j_lag,
        ),
        "model_c_public_only_rho099_T2400": run_behavioral_expectation_regressions(
            theta_diag=theta_diag,
            m_cog=m_cog,
            public_only=True,
            n_histories=40,
            T=2400,
            burn=200,
            seed=2026,
            diag_j_lag=diag_j_lag,
        ),
    }

    # 9. C1 extrapolation & C2 3-month pre-announced +10% cost shock test (GE-v4 clean horizon-only discounting)
    if p_cal.rho_z > 0.0 and p_cal.sigma_u > 0.0:
        res["c1_extrapolation"] = run_c1_extrapolation_check(
            p_cal, bsol_c.sol.kalman, theta_diag=theta_diag, m_cog=m_cog, diag_j_lag=diag_j_lag
        )
    else:
        res["c1_extrapolation"] = {
            "applicable": False,
            "note": "Single-z model (rho_z=0, K_S=0) has zero trend belief revision.",
            "mean_beh_over_re_revision_ratio": None,
        }
    res["preannounced_c2_test"] = {
        "calibrated_psi_discrete_11": run_preannounced_cost_c2_test(
            p_cal, theta_diag=theta_diag, m_cog=m_cog, action_mode="discrete_11", discount_post_ss=False
        ),
        "calibrated_psi_continuous": run_preannounced_cost_c2_test(
            p_cal, theta_diag=theta_diag, m_cog=m_cog, action_mode="continuous", discount_post_ss=False
        ),
        "common_re_psi_discrete_11": run_preannounced_cost_c2_test(
            model_c_rho099_params(psi_rev=MODEL_C_RHO099_RE_PSI_REV),
            theta_diag=theta_diag,
            m_cog=m_cog,
            action_mode="discrete_11",
            discount_post_ss=False,
        ),
    }

    res["total_seconds"] = time.perf_counter() - t0

    # Save policy tensors
    pre = f"beh_{variant}"
    policies_buf[f"{pre}_z_grid"] = bsol_c.sol.z_grid
    policies_buf[f"{pre}_rad_grid"] = bsol_c.sol.rad_grid
    policies_buf[f"{pre}_a_grid"] = bsol_c.sol.a_grid
    policies_buf[f"{pre}_rp_grid"] = bsol_c.sol.rp_grid
    policies_buf[f"{pre}_G_surf"] = bsol_c.sol.G_surf
    policies_buf[f"{pre}_F_rp"] = bsol_c.sol.F_rp
    policies_buf[f"{pre}_d_pol"] = bsol_c.sol.d_pol
    policies_buf[f"{pre}_EV"] = bsol_c.sol.EV
    policies_buf[f"{pre}_disc_EV"] = bsol_d.sol.EV
    if bsol_c.sol.F12_pi_surf is not None:
        policies_buf[f"{pre}_F12_pi_surf"] = bsol_c.sol.F12_pi_surf
    if bsol_c.sol.M_erg_hist is not None:
        policies_buf[f"{pre}_M_erg_hist"] = bsol_c.sol.M_erg_hist
    if return_solutions:
        return res, bsol_c, bsol_d
    return res


def _load_re_reference() -> Optional[dict]:
    if not RE_SUMMARY_PATH.exists():
        return None
    try:
        full = json.loads(RE_SUMMARY_PATH.read_text(encoding="utf-8"))
        return {
            "model_c_rho099": full.get("model_c_ge_4d_persistent_rho099"),
            "model_d_info_micro": full.get("model_d_info_micro"),
        }
    except Exception:
        return None


def write_behavioral_markdown_report(summary: dict, report_path: pathlib.Path) -> None:
    re_ref = summary.get("re_reference", {})
    re_c = (re_ref or {}).get("model_c_rho099") or {}
    re_d = (re_ref or {}).get("model_d_info_micro") or {}
    variants = summary.get("variants", {})

    cols = []
    if re_c:
        cols.append(("RE (Model C rho099)", "re", re_c))
    for vname, vobj in variants.items():
        cols.append((f"Model C-{vname.upper()}", vname, vobj))

    lines = [
        "# MenuLLM 行为一般均衡对照报告（RE vs 诊断预期 vs 认知贴现）",
        "",
        f"> 更新时间：{summary.get('meta', {}).get('updated_at', '')}",
        f"> 环境锚点：Model C (`rho099`, $s_m=0.70$, $\\rho_z=0.99$, $\\sigma_u={MODEL_C_RHO099_SIGMA_U:.6f}$, $\\sigma_\\eta=0.0060$)",
        "",
        "## 一、核心一般均衡与微观预期赛马汇总表",
        "",
    ]

    header = "| 指标 | " + " | ".join(c[0] for c in cols) + " |"
    sep = "| :--- | " + " | ".join(":---:" for _ in cols) + " |"
    lines += [header, sep]

    def _row(label: str, fn: Callable[[str, dict], str]) -> None:
        vals = [fn(tag, obj) for _, tag, obj in cols]
        lines.append(f"| {label} | " + " | ".join(vals) + " |")

    _row("校准菜单成本 $\\psi_{rev}$", lambda t, o: f"{o['calibration']['psi_rev']:.5f}")
    _row("稳态月调价频率 (连续)", lambda t, o: f"{o['steady_continuous']['f_a_monthly']*100:.2f}%")
    _row("稳态平均绝对调幅 (连续)", lambda t, o: f"{o['steady_continuous']['mean_abs_dp']*100:.2f}%")
    _row("稳态产出方差 $V(C)\\times 10^4$ (连续)", lambda t, o: f"{o['steady_continuous']['var_c_x1e4']:.4f}")
    _row("稳态产出方差 $V(C)\\times 10^4$ (11 档)", lambda t, o: f"{o['steady_discrete_11']['var_c_x1e4']:.4f}")
    _row("货币冲击累计产出乘数 (Young)", lambda t, o: f"{o['monetary_irf']['cum_output_mult']:.3f}")
    _row("货币冲击累计产出乘数 (20 种子均值)", lambda t, o: f"{o['monetary_irf']['panel_check']['cum_output_mult_mean']:.3f}")
    def _cost_blk(o: dict) -> dict:
        return o.get("mit_exact_cost_tariffs") or o["common_cost_tariffs"]

    _row("+10% 共同成本首月传导 (精确 MIT)", lambda t, o: f"{_cost_blk(o)['cost_up_10pct']['pass_through_h0']*100:.1f}%")
    _row("-10% 共同成本首月传导 (精确 MIT)", lambda t, o: f"{_cost_blk(o)['cost_down_10pct']['pass_through_h0']*100:.1f}%")
    _row("±10% 传导非对称比值 (涨/跌, 精确 MIT)", lambda t, o: f"{_cost_blk(o)['asymmetry_10pct_h0_ratio']:.2f}x")
    _row("+5% / -5% 传导非对称比值 (精确 MIT)", lambda t, o: f"{_cost_blk(o)['asymmetry_5pct_h0_ratio']:.2f}x")
    _row("6pp 反通胀牺牲率 (T=60)", lambda t, o: f"{o['disinflation_6pp']['sacrifice_ratio_by_truncation']['T60']:.3f}")
    _row("6pp 反通胀牺牲率 (T=24 / T=36)", lambda t, o: f"{o['disinflation_6pp']['sacrifice_ratio_by_truncation']['T24']:.3f} / {o['disinflation_6pp']['sacrifice_ratio_by_truncation']['T36']:.3f}")

    def _cg_val(t: str, o: dict, field_key: str) -> str:
        q = o.get("expectation_regressions", {}).get("model_d_default_rho090", {}).get("k3_quarterly")
        if q is None and t == "re":
            q = (re_d.get("cg_bgms") or {}).get("k3_quarterly")
        return f"{q[field_key]['mean']:+.3f}" if q else "—"

    _row("Model D 季度群体斜率 $\\beta_{CG}$", lambda t, o: _cg_val(t, o, "beta_cg"))
    _row("Model D 季度个体斜率 $\\beta_{ind}$ (Pooled)", lambda t, o: _cg_val(t, o, "beta_ind_pooled"))
    _row("Model D 季度个体斜率 $\\beta_{ind}$ (FE)", lambda t, o: _cg_val(t, o, "beta_ind_fe"))
    _row(
        "C1 新息预期修正倍数 (相对 RE)",
        lambda t, o: (
            f"{o['c1_extrapolation']['mean_beh_over_re_revision_ratio']:.2f}x"
            if "c1_extrapolation" in o
            else ("1.00x" if t == "re" else "—")
        ),
    )
    _row(
        "C2 提前宣布 +10% 冲击前 3 月累计超额前置通胀 (连续)",
        lambda t, o: (
            f"{o['preannounced_c2_test']['calibrated_psi_continuous']['cross_section_pre_shock']['cum_excess_infl_pp']:+.3f} pp"
            if "preannounced_c2_test" in o
            else "—"
        ),
    )
    _row(
        "C2 提前宣布 +10% 临近重置价 rp*(L1) (连续)",
        lambda t, o: (
            f"{o['preannounced_c2_test']['calibrated_psi_continuous']['band_by_lead']['L1']['rp_star_pct']:+.2f}%"
            if "preannounced_c2_test" in o
            else "—"
        ),
    )
    _row(
        "C2 提前宣布 +10% t=0 上界展宽 ΔS(L3) (连续)",
        lambda t, o: (
            f"{o['preannounced_c2_test']['calibrated_psi_continuous']['band_by_lead']['L3']['upper_band_shift_pp']:+.2f} pp"
            if "preannounced_c2_test" in o
            else "—"
        ),
    )

    lines.append("")
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")


# =============================================================================
# 7. 本地秒级单元测试与机制校验 (--mode dry-run)
# =============================================================================


def run_dry_run_tests(
    theta_diag: float = DEFAULT_THETA_DIAG,
    m_cog: float = DEFAULT_M_COG_MONTHLY,
) -> dict:
    """运行全部 4 项轻量级单元测试与机制校验（笔记本秒级完成，不跑全分辨率 4D 重计算）。"""
    t0 = time.perf_counter()
    print("=== [DRY-RUN] 行为一般均衡求解器（Model C-Diag & Model C-Cog）四项严格校验 ===", flush=True)

    # ------------------------------------------------------------------
    # Test 1: Strict Nesting Degeneration (theta_diag=0.0, m_cog=1.0 vs Model C rho099 RE)
    # ------------------------------------------------------------------
    print("\n[1/4] 嵌套退化校验 (theta_diag=0.0, m_cog=1.0 vs Model C rho099 RE)...", flush=True)
    p_ref = model_c_rho099_params()
    # Use a compact grid for instant one-step Bellman test (same exact formulas as full grid)
    p_test = replace(p_ref, n_z=5, n_rad=15, n_a=9, n_rp=41, n_gh_e=5)
    ss_ref = compute_steady_state(p_ref)
    kal_ref = solve_public_kalman(p_ref)
    kal_ks_err = abs(kal_ref.K_S - 0.04407579256041802)
    kal_sde_err = abs(kal_ref.sd_e - 0.006136765391996874)
    riccati_err = abs(kal_ref.Sigma - 1.0 / (1.0 / kal_ref.P + 1.0 / (p_ref.sigma_eta ** 2)))

    ss_t = compute_steady_state(p_test)
    kal_t = solve_public_kalman(p_test)
    g_t = build_ge4d_grids(p_test, ss_t, kal_t)
    z_g, rad_g, a_g, rp_g = g_t["z_grid"], g_t["rad_grid"], g_t["a_grid"], g_t["rp_grid"]
    e_n, e_w = g_t["e_nodes"], g_t["e_weights"]
    Proba, rPi, mc_rad = g_t["Proba"], g_t["rPi"], g_t["menucost_rad"]
    G0 = np.ascontiguousarray(p_test.mu + 0.25 * (rad_g[None, :] - ss_t.log_C_ss) + 0.45 * (z_g[:, None] - p_test.mu))

    tr_re = _precompute_macro_transitions(
        z_g, rad_g, e_n, e_w, G0, p_test.mu, p_test.rho_z, kal_t.K_S, p_test.beta, p_test.gamma
    )
    tr_beh = _precompute_macro_transitions_behavioral(
        z_g, rad_g, e_n, e_w, G0, p_test.mu, p_test.rho_z, kal_t.K_S, p_test.beta, p_test.gamma, ss_t.log_C_ss, 1.0
    )
    trans_max_err = max(float(np.max(np.abs(a - b))) for a, b in zip(tr_re, tr_beh))

    V0 = np.broadcast_to(rPi[None, :, :, :] / (1.0 - p_test.beta), (len(z_g), len(rad_g), len(a_g), len(rp_g))).copy()
    W_a = np.empty_like(V0)
    EV_re, EV_beh = np.empty_like(V0), np.empty_like(V0)
    V_re, V_beh = np.empty_like(V0), np.empty_like(V0)
    F_re, F_beh = np.empty_like(V0), np.empty_like(V0)
    d_re = np.zeros(V0.shape, dtype=np.uint8)
    d_beh = np.zeros(V0.shape, dtype=np.uint8)

    _compute_continuation_4d(V0, Proba, rp_g, *tr_re, W_a, EV_re)
    _compute_continuation_4d(V0, Proba, rp_g, *tr_beh, W_a, EV_beh)
    _bellman_max_4d_continuous(rPi, mc_rad, EV_re, rp_g, V_re, F_re, d_re)
    _bellman_max_4d_continuous(rPi, mc_rad, EV_beh, rp_g, V_beh, F_beh, d_beh)

    ev_err = float(np.max(np.abs(EV_re - EV_beh)))
    v_err = float(np.max(np.abs(V_re - V_beh)))
    f_err = float(np.max(np.abs(F_re - F_beh)))
    d_err = float(np.max(np.abs(d_re.astype(np.int32) - d_beh.astype(np.int32))))
    f12_err = float(np.max(np.abs(forecast_12m_growth(z_g, p_test) - forecast_12m_behavioral(z_g, p_test, m_cog=1.0))))

    assert kal_ks_err < 1e-12 and kal_sde_err < 1e-12 and riccati_err < 1e-15
    assert trans_max_err < 1e-12 and ev_err < 1e-12 and v_err < 1e-12 and f_err < 1e-12 and d_err == 0.0 and f12_err < 1e-12
    nesting_res = {
        "kalman_K_S_err_vs_benchmark": kal_ks_err,
        "kalman_sd_e_err_vs_benchmark": kal_sde_err,
        "riccati_res": riccati_err,
        "transition_kernel_max_err": trans_max_err,
        "bellman_EV_max_err": ev_err,
        "bellman_V_max_err": v_err,
        "bellman_F_rp_max_err": f_err,
        "bellman_d_pol_max_err": d_err,
        "forecast_12m_max_err": f12_err,
    }
    print(f"  PASS | trans_err={trans_max_err:.2e}, V_err={v_err:.2e}, F_err={f_err:.2e}, K_S_err={kal_ks_err:.2e}", flush=True)

    # ------------------------------------------------------------------
    # Test 2: Expectation Regressions (Model D private-signal & public-only)
    # ------------------------------------------------------------------
    print("\n[2/4] 预期回归校验 (RE vs Diag theta=0.5 vs Cog m=0.9473 / m=0.85)...", flush=True)
    exp_specs = [
        ("re", 0.0, 1.0),
        ("diag_0.5", theta_diag, 1.0),
        ("cog_0.9473", 0.0, m_cog),
        ("cog_0.85_strong", 0.0, 0.85),
    ]
    exp_results: Dict[str, dict] = {"model_d_private": {}, "model_c_public_only": {}}
    for name, th, mc in exp_specs:
        r_d = run_behavioral_expectation_regressions(
            p_info=InfoMicroParams(),
            theta_diag=th,
            m_cog=mc,
            public_only=False,
            n_histories=60,
            n_firms=150,
            T=240,
            burn=60,
            seed=2026,
        )
        r_pub = run_behavioral_expectation_regressions(
            theta_diag=th,
            m_cog=mc,
            public_only=True,
            n_histories=24,
            T=2400,
            burn=200,
            seed=2026,
        )
        exp_results["model_d_private"][name] = r_d["k3_quarterly"]
        exp_results["model_c_public_only"][name] = r_pub["k3_quarterly"]
        q = r_d["k3_quarterly"]
        qp = r_pub["k3_quarterly"]
        print(
            f"  {name:16s} | Model D k=3: beta_CG={q['beta_cg']['mean']:+.3f} (SE {q['beta_cg']['se']:.3f}), "
            f"beta_ind(pool)={q['beta_ind_pooled']['mean']:+.3f} (SE {q['beta_ind_pooled']['se']:.3f}), "
            f"beta_ind(FE)={q['beta_ind_fe']['mean']:+.3f} | Public-only(T2400) beta={qp['beta_cg']['mean']:+.3f}",
            flush=True,
        )

    b_ind_diag = exp_results["model_d_private"]["diag_0.5"]["beta_ind_pooled"]["mean"]
    b_ind_cog = exp_results["model_d_private"]["cog_0.9473"]["beta_ind_pooled"]["mean"]
    b_ind_cog_strong = exp_results["model_d_private"]["cog_0.85_strong"]["beta_ind_pooled"]["mean"]
    b_pub_diag = exp_results["model_c_public_only"]["diag_0.5"]["beta_cg"]["mean"]
    b_pub_cog = exp_results["model_c_public_only"]["cog_0.9473"]["beta_cg"]["mean"]
    assert b_ind_diag < -0.05, f"Expected negative beta_ind for Diag, got {b_ind_diag}"
    assert b_ind_cog > 0.05, f"Expected positive beta_ind for Cog(0.9473), got {b_ind_cog}"
    assert b_ind_cog_strong > b_ind_cog, f"Expected stronger positive beta_ind for Cog(0.85), got {b_ind_cog_strong}"
    assert b_pub_diag < -0.05 and b_pub_cog > 0.20, f"Public-only sign check failed: diag={b_pub_diag}, cog={b_pub_cog}"
    print("  PASS | 符号反转验证通过: Model D 与单序列均满足 beta_ind(Diag) < 0 < beta_ind(Cog_0.9473) < beta_ind(Cog_0.85)", flush=True)

    # ------------------------------------------------------------------
    # Test 3: C2 Pre-announced 3-month-ahead +10% cost shock forward-looking test
    # ------------------------------------------------------------------
    print("\n[3/4] C2 提前宣布 3 个月后永久 +10% 成本冲击前瞻检验 (6 探测价位 + 不调价区间 + 截面超额前置通胀)...", flush=True)
    c2_results: Dict[str, dict] = {}
    for mode in ("continuous", "discrete_11"):
        c2_results[mode] = {}
        print(f"  -- Action mode: {mode} --", flush=True)
        for name, th, mc in (("re", 0.0, 1.0), ("diag_0.5", theta_diag, 1.0), ("cog_0.9473", 0.0, m_cog), ("cog_0.85", 0.0, 0.85)):
            r_c2 = run_preannounced_cost_c2_test(
                p_ref, theta_diag=th, m_cog=mc, action_mode=mode
            )
            c2_results[mode][name] = r_c2
            pre6 = r_c2["probe_6pt_preannounced_t0"]
            cs = r_c2["cross_section_pre_shock"]
            bL3 = r_c2["band_by_lead"]["L3"]
            bL1 = r_c2["band_by_lead"]["L1"]
            gains_s = ", ".join(f"{r['rp0']:+.2f}:${r['net_value_gain_usd']:+.0f}" for r in pre6["rows"])
            print(
                f"    {name:11s} | 6pt adj={pre6['adj_rate']*100:4.1f}% | "
                f"L3上界ΔS={bL3['upper_band_shift_pp']:+5.2f}pp, L1重置rp*={bL1['rp_star_pct']:+5.2f}% | "
                f"截面3月累计前置通胀={cs['cum_excess_infl_pp']:+.3f}pp "
                f"({cs['excess_infl_path_pp'][0]:+.3f}/{cs['excess_infl_path_pp'][1]:+.3f}/{cs['excess_infl_path_pp'][2]:+.3f})",
                flush=True,
            )
            if mode == "discrete_11":
                print(f"                  6pt net gain ($): [{gains_s}]", flush=True)

    c_re = c2_results["continuous"]["re"]
    c_dg = c2_results["continuous"]["diag_0.5"]
    c_cg = c2_results["continuous"]["cog_0.9473"]
    c_cg85 = c2_results["continuous"]["cog_0.85"]
    assert abs(c_re["cross_section_pre_shock"]["cum_excess_infl_pp"] - c_dg["cross_section_pre_shock"]["cum_excess_infl_pp"]) < 1e-12
    assert c_cg85["cross_section_pre_shock"]["cum_excess_infl_pp"] < c_cg["cross_section_pre_shock"]["cum_excess_infl_pp"] < c_re["cross_section_pre_shock"]["cum_excess_infl_pp"]
    assert c_cg85["band_by_lead"]["L1"]["rp_star_pct"] < c_cg["band_by_lead"]["L1"]["rp_star_pct"] < c_re["band_by_lead"]["L1"]["rp_star_pct"]
    assert c_cg85["band_by_lead"]["L3"]["upper_band_shift_pp"] < c_cg["band_by_lead"]["L3"]["upper_band_shift_pp"] < c_re["band_by_lead"]["L3"]["upper_band_shift_pp"]
    print("  PASS | 前瞻检验通过: Diag 保持完全前瞻 (=RE), Cog 在上界展宽、L1 重置价与 3 月截面累计前置通胀上均严格单调削弱", flush=True)

    # ------------------------------------------------------------------
    # Test 4: Small-grid full 4D GE smoke test (VFI + Young + KS + Clearing + Young path)
    # ------------------------------------------------------------------
    print("\n[4/4] 小网格全流程一般均衡冒烟测试 (VFI + Young + KS + 市场出清)...", flush=True)
    p_small = replace(p_ref, n_z=5, n_rad=15, n_a=9, n_rp=41, n_gh_e=5, max_ks_iters=12, ks_tol=5e-4)
    dS_smoke = _draw_macro_path(p_small, 60, seed=99)
    ds_base_s = np.full(12, p_small.mu)
    ds_mon_s = ds_base_s.copy()
    ds_mon_s[0] += p_small.sigma_eta

    smoke_results: Dict[str, dict] = {}
    for name, th, mc in (("re", 0.0, 1.0), ("diag_0.5", theta_diag, 1.0), ("cog_0.9473", 0.0, m_cog)):
        bp = BehavioralGE4DParams(variant=name, ge=p_small, theta_diag=th, m_cog=mc)
        bsol = solve_behavioral_ge_4d(bp, verbose=False)
        sim_p = simulate_behavioral_clearing(bsol, dS_smoke, n_firms=300, seed=42)
        yb = simulate_behavioral_young_path(bsol, ds_base_s, n_burn=60)
        ym = simulate_behavioral_young_path(bsol, ds_mon_s, n_burn=60)
        irf_c0 = float(100.0 * (ym["c"][0] - yb["c"][0]) / p_small.sigma_eta)
        smoke_results[name] = {
            "ks_iters": bsol.sol.ks_iters,
            "weighted_g_err": bsol.sol.weighted_g_err,
            "max_g_err": bsol.sol.max_g_err,
            "freq_Q": bsol.freq_Q,
            "var_c_Q_x1e4": bsol.var_c_Q_x1e4,
            "panel_freq_mean": float(np.mean(sim_p["freq"][20:])),
            "mon_irf_h0_pct": irf_c0,
            "solve_seconds": bsol.sol.solve_seconds,
        }
        assert np.isfinite(bsol.sol.weighted_g_err) and bsol.sol.weighted_g_err < 0.01
        assert bsol.freq_Q > 0.01 and bsol.freq_Q < 0.30, f"Abnormal freq_Q={bsol.freq_Q}"
        assert np.isfinite(irf_c0)
        print(
            f"  {name:11s} | KS={bsol.sol.ks_iters:2d}, w|G_err|={bsol.sol.weighted_g_err:.2e}, "
            f"freqQ={bsol.freq_Q*100:.2f}%, sim_freq={smoke_results[name]['panel_freq_mean']*100:.2f}%, "
            f"IRF_c(0)={irf_c0:.1f}% ({bsol.sol.solve_seconds:.2f}s)",
            flush=True,
        )

    # Extra check: small-grid RE clearing matches ge_4d_persistent_solver.simulate_ge_4d_clearing
    # Note: GE-v4 initializes log_S at c_ss_det in simulate_behavioral_clearing; compare with identical start when c_ss_det=nan
    bsol_re_small = solve_behavioral_ge_4d(
        BehavioralGE4DParams(variant="re", ge=p_small, theta_diag=0.0, m_cog=1.0), verbose=False
    )
    sol_re_cmp = replace(bsol_re_small.sol, c_ss_det=float("nan"))
    bsol_re_cmp = replace(bsol_re_small, sol=sol_re_cmp)
    sim_beh_re = simulate_behavioral_clearing(bsol_re_cmp, dS_smoke, n_firms=200, seed=11)
    sim_orig_re = simulate_ge_4d_clearing(sol_re_cmp, dS_smoke, n_firms=200, seed=11)
    sim_pi_err = float(np.max(np.abs(sim_beh_re["pi"] - sim_orig_re["pi"])))
    sim_c_err = float(np.max(np.abs(sim_beh_re["c"] - sim_orig_re["c"])))
    assert sim_pi_err < 1e-12 and sim_c_err < 1e-12
    nesting_res["clearing_sim_pi_max_err"] = sim_pi_err
    nesting_res["clearing_sim_c_max_err"] = sim_c_err
    print(f"  PASS | 市场出清仿真嵌套误差: pi_err={sim_pi_err:.2e}, c_err={sim_c_err:.2e}", flush=True)

    # C1 extrapolation quick summary
    c1_diag = run_c1_extrapolation_check(p_ref, kal_ref, theta_diag=theta_diag, m_cog=1.0)
    c1_cog = run_c1_extrapolation_check(p_ref, kal_ref, theta_diag=0.0, m_cog=m_cog)
    print(
        f"\n  [C1 附加校验] 相对 RE 新息修正倍数: Diag(theta={theta_diag})={c1_diag['mean_beh_over_re_revision_ratio']:.2f}x, "
        f"Cog(m={m_cog:.4f})={c1_cog['mean_beh_over_re_revision_ratio']:.2f}x",
        flush=True,
    )

    elapsed = time.perf_counter() - t0
    print(f"\n=== 全部 4 项 DRY-RUN 校验通过 ({elapsed:.1f}s) ===", flush=True)
    return {
        "nesting": nesting_res,
        "expectation_regressions": exp_results,
        "c2_preannounced": c2_results,
        "c1_extrapolation": {"diag": c1_diag, "cog": c1_cog},
        "small_grid_smoke": smoke_results,
        "elapsed_seconds": elapsed,
    }


# =============================================================================
# 8. CLI 入口
# =============================================================================


def main() -> None:
    parser = argparse.ArgumentParser(
        description="MenuLLM Behavioral GE Solver: Model C-Diag (Diagnostic Expectations) & Model C-Cog (Cognitive Discounting)"
    )
    parser.add_argument("--mode", choices=["dry-run", "full"], default="dry-run")
    parser.add_argument("--variant", choices=["re", "diag", "cog", "diag_cog", "both", "all"], default="both")
    parser.add_argument("--theta-diag", type=float, default=DEFAULT_THETA_DIAG, help="Diagnosticity parameter (default: 0.5)")
    parser.add_argument("--diag-j-lag", type=int, default=1, help="Diagnostic reference lag J (1=monthly, 3=quarterly)")
    parser.add_argument(
        "--m-cog",
        type=float,
        default=None,
        help="Monthly cognitive discounting factor m_cog in (0, 1] (overrides --m-cog-quarterly)",
    )
    parser.add_argument(
        "--m-cog-quarterly",
        type=float,
        default=DEFAULT_M_COG_QUARTERLY,
        help="Quarterly cognitive discounting factor (default: 0.85 => monthly 0.947268)",
    )
    parser.add_argument("--out-dir", default=None, help="Output directory for --mode full")
    args = parser.parse_args()

    m_cog_monthly = float(args.m_cog) if args.m_cog is not None else float(args.m_cog_quarterly) ** (1.0 / 3.0)
    if not (0.0 < m_cog_monthly <= 1.0):
        raise ValueError(f"m_cog must be in (0, 1], got {m_cog_monthly}")
    if args.theta_diag < 0.0:
        raise ValueError(f"theta_diag must be >= 0, got {args.theta_diag}")

    if args.mode == "dry-run":
        run_dry_run_tests(theta_diag=args.theta_diag, m_cog=m_cog_monthly)
        return

    out_dir = pathlib.Path(args.out_dir).resolve() if args.out_dir else DEFAULT_OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = out_dir / "behavioral_ge_summary.json"
    policies_path = out_dir / "behavioral_ge_policies.npz"
    report_path = out_dir / "behavioral_ge_report.md"

    t_all = time.perf_counter()
    if summary_path.exists():
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    else:
        summary = {"meta": {"project": "MenuLLM", "module": "behavioral_ge_v1"}, "variants": {}}

    policies_buf: dict = {}
    if policies_path.exists():
        with np.load(policies_path) as existing:
            policies_buf.update({k: existing[k] for k in existing.files})

    re_ref = _load_re_reference()
    if re_ref is not None:
        summary["re_reference"] = re_ref

    run_list: List[Tuple[str, float, float]] = []
    if args.variant in ("re", "all"):
        run_list.append(("re", 0.0, 1.0))
    if args.variant in ("diag", "both", "all"):
        run_list.append(("diag", args.theta_diag, 1.0))
    if args.variant in ("cog", "both", "all"):
        run_list.append(("cog", 0.0, m_cog_monthly))
    if args.variant in ("diag_cog", "all"):
        run_list.append(("diag_cog", args.theta_diag, m_cog_monthly))

    for vname, th, mc in run_list:
        vres = run_full_behavioral_variant(vname, theta_diag=th, m_cog=mc, policies_buf=policies_buf, diag_j_lag=args.diag_j_lag)
        summary.setdefault("variants", {})[vname] = _jsonable(vres)
        summary["meta"]["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        summary["meta"]["total_seconds"] = time.perf_counter() - t_all
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        np.savez_compressed(policies_path, **policies_buf)
        write_behavioral_markdown_report(summary, report_path)

    print(
        f"\nDone in {time.perf_counter() - t_all:.1f}s. Outputs saved to:\n"
        f"  JSON:     {summary_path}\n"
        f"  Policies: {policies_path}\n"
        f"  Report:   {report_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
