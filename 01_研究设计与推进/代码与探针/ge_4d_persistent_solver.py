"""
MenuLLM — Model C: 单部门 4 维持久趋势一般均衡 RE 求解器 (sm = 0.70)
====================================================================
在 NS (2010, QJE) 单部门中位数一般均衡（精确总产出 Y_t = C_t + M_t，含 2021 勘误 SDF）基础上，
将名义总需求增长升级为持久性趋势 + 暂时性噪音分解：
    dlog(S_t) = z_t + eta_t,    z_t = (1 - rho_z) * mu + rho_z * z_{t-1} + u_t
公共观测 dlog(S_t) 经稳态标量 Riccati 卡尔曼滤波更新公共后验 z_hat_t，规避价格揭示与高阶预期悖论。

核心模块：
1. 4 维状态空间 (z_hat, rad, a, rp) + 2 维连续 Krusell-Smith 曲面 G(x, z_hat)
2. 支持连续调价与对称 11 档离散价档菜单（校验面向 LLM 的离散无损性）
3. 精确逐期一维市场出清仿真引擎 simulate_ge_4d_clearing（支持任意政策函数/未来 AI 策略接入）
4. 内置全部宏观事件实验：稳态与 V(C_t)、货币脉冲 IRF、+8% 实时持久飙升、
   含 sm=0.70 战略互补的永久 +-10% / +-5% 及分阶段 4x2.5% 关税冲击、高通胀反通胀牺牲率
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import Callable, Dict, List, Optional, Tuple

import numba as nb
import numpy as np
from scipy.optimize import brentq, root as scipy_root
from scipy.special import ndtr


DEFAULT_DISCRETE_MENU: Tuple[float, ...] = (
    -0.20, -0.15, -0.10, -0.06, -0.03,
    0.0,
    0.03, 0.06, 0.10, 0.15, 0.20,
)


@dataclass
class GE4DParams:
    theta: float = 4.0
    psi: float = 0.0
    gamma: float = 1.0
    flex_ss_l: float = 1.0 / 3.0
    beta: float = 0.96 ** (1.0 / 12.0)
    sm: float = 0.70
    # Nominal demand growth: dlog(S_t) = z_t + eta_t; z_t = (1-rho_z)*mu + rho_z*z_{t-1} + u_t
    mu: float = 0.0028
    rho_z: float = 0.90
    sigma_u: float = 0.0010
    sigma_eta: float = 0.0060
    # Idiosyncratic productivity: a_t = rho_a * a_{t-1} + nu_t
    rho_a: float = 0.70
    sigma_nu: float = 0.0415
    # Menu cost as fraction of flexible steady-state gross revenue Y_ss (under econ_exact Y=C+M)
    psi_rev: float = 0.02025
    # Action space
    action_mode: str = "continuous"  # "continuous" or "discrete_11"
    discrete_menu: Tuple[float, ...] = field(default_factory=lambda: DEFAULT_DISCRETE_MENU)
    # GE-v4 高精度网格：彻底消除 z_grid 数值扩散与 Tauchen 方差畸变
    n_z: int = 21
    n_rad: int = 51
    n_a: int = 31
    n_rp: int = 201
    n_gh_e: int = 9
    # Outer KS loop settings (True Young 2010 non-stochastic clearing simulation — zero z/c diffusion)
    max_ks_iters: int = 30
    ks_damp: float = 0.70
    ks_tol: float = 5e-5
    ks_solver: str = "young_sim"   # "young_sim" (GE-v4 zero-diffusion) or "legacy_4d"
    ks_n_rp_hist: int = 401
    ks_sim_T: int = 750
    ks_sim_burn: int = 150
    ks_sim_pairs: int = 4          # 4 moment-matched antithetic pairs = 8 parallel paths x 600 valid = 4800 periods
    ks_sim_seed: int = 20260401


@dataclass
class KalmanPublicResult:
    P: float
    Sigma: float
    K_S: float
    sd_e: float


@dataclass
class GE4DSteadyState:
    FlexSSL: float
    FlexSSC: float
    FlexSSM: float
    FlexSSY: float
    log_L_ss: float
    log_C_ss: float
    log_M_ss: float
    log_Y_ss: float
    omega: float
    omega2: float
    kappa: float
    p1: float
    p2: float
    p3: float
    p4: float
    p5: float


@dataclass
class GE4DSolution:
    params: GE4DParams
    ss: GE4DSteadyState
    kalman: KalmanPublicResult
    z_grid: np.ndarray      # (N_z,)
    rad_grid: np.ndarray    # (N_rad,)
    a_grid: np.ndarray      # (N_a,)
    rp_grid: np.ndarray     # (N_rp,)
    Proba: np.ndarray       # (N_a, N_a)
    G_surf: np.ndarray      # (N_z, N_rad) perceived inflation pi(x, z_hat)
    G_err: np.ndarray       # (N_z, N_rad) final equilibrium residual
    V: np.ndarray           # (N_z, N_rad, N_a, N_rp)
    F_rp: np.ndarray        # (N_z, N_rad, N_a, N_rp) optimal real price
    d_pol: np.ndarray       # (N_z, N_rad, N_a, N_rp) uint8 adjust indicator
    Q_dist: np.ndarray      # (N_z, N_rad, N_a, N_rp) stationary distribution
    ks_iters: int
    max_g_err: float
    weighted_g_err: float
    bellman_residual: float
    solve_seconds: float
    EV: Optional[np.ndarray] = None  # (N_z, N_rad, N_a, N_rp) 与 F_rp/d_pol 同一轮的延续价值
    # GE-v4 诊断与内生通胀预期字段（默认值保持向后兼容）
    c_ss_det: float = float("nan")
    sim_freq: float = float("nan")
    sim_abs_dp: float = float("nan")
    z_hat_sd_ann_pct: float = float("nan")
    den_haan_pi_r2: float = float("nan")
    den_haan_pi_rmse: float = float("nan")
    den_haan_pi_max_err: float = float("nan")
    den_haan_c_r2: float = float("nan")
    den_haan_c_max_err: float = float("nan")
    ks_var_c_x1e4: float = float("nan")
    act_var_c_x1e4: float = float("nan")
    F12_pi_surf: Optional[np.ndarray] = None       # (N_z, N_rad) 精确内生 E_t[sum_{h=1}^{12} pi_{t+h}]
    F12_pi_lag3_surf: Optional[np.ndarray] = None  # (N_z, N_rad) 精确固定目标 E_{t-3}[sum_{h=1}^{12} pi_{t+h}]
    f12_m_cog: float = 1.0                         # 构造 F12_pi_surf 时使用的认知贴现因子
    M_erg_hist: Optional[np.ndarray] = None        # (N_a, ks_n_rp_hist) 零扩散遍历横截面分布


def compute_steady_state(p: GE4DParams) -> GE4DSteadyState:
    theta, psi, gamma, sm = p.theta, p.psi, p.gamma, p.sm
    FlexSSL = p.flex_ss_l
    par1 = sm * (theta - 1.0) / (theta - sm * (theta - 1.0)) if sm > 0.0 else 0.0
    if sm > 0.0:
        FlexSSC = FlexSSL * (par1 ** (sm / (1.0 - sm))) * ((1.0 + par1) ** (-1.0 / (1.0 - sm)))
        FlexSSM = par1 * FlexSSC
    else:
        FlexSSC = FlexSSL
        FlexSSM = 0.0
    FlexSSY = FlexSSC + FlexSSM
    omega = ((theta - 1.0) / theta) * (1.0 - sm) * (1.0 + par1) * (FlexSSL ** (-psi - 1.0)) * (FlexSSC ** (1.0 - gamma))
    omega2 = omega * (FlexSSL ** psi)
    kappa = ((1.0 - sm) ** (sm - 1.0)) * ((sm ** (-sm)) if sm > 0.0 else 1.0)
    return GE4DSteadyState(
        FlexSSL=FlexSSL, FlexSSC=FlexSSC, FlexSSM=FlexSSM, FlexSSY=FlexSSY,
        log_L_ss=math.log(FlexSSL), log_C_ss=math.log(FlexSSC),
        log_M_ss=math.log(FlexSSM) if sm > 0.0 else 0.0,
        log_Y_ss=math.log(FlexSSY),
        omega=omega, omega2=omega2, kappa=kappa,
        p1=psi + 1.0, p2=gamma, p3=FlexSSC / FlexSSY,
        p4=(FlexSSM / FlexSSY) - sm, p5=1.0 - sm,
    )


def solve_public_kalman(p: GE4DParams) -> KalmanPublicResult:
    """稳态公共信号标量 Riccati 方程: dlog(S_t) = z_t + eta_t。"""
    if p.sigma_u <= 0.0 or p.rho_z <= 0.0:
        return KalmanPublicResult(P=0.0, Sigma=0.0, K_S=0.0, sd_e=p.sigma_eta)
    inv_eta2 = 1.0 / (p.sigma_eta ** 2)
    Sigma = p.sigma_u ** 2
    P = Sigma
    for _ in range(5000):
        P = (p.rho_z ** 2) * Sigma + (p.sigma_u ** 2)
        Sigma_new = 1.0 / (1.0 / P + inv_eta2)
        if abs(Sigma_new - Sigma) < 1e-16:
            Sigma = Sigma_new
            break
        Sigma = Sigma_new
    P = (p.rho_z ** 2) * Sigma + (p.sigma_u ** 2)
    K_S = P / (P + p.sigma_eta ** 2)
    return KalmanPublicResult(P=P, Sigma=Sigma, K_S=K_S, sd_e=math.sqrt(P + p.sigma_eta ** 2))


def forecast_12m_growth(z_hat: np.ndarray, p: GE4DParams) -> np.ndarray:
    """给定后验月度持久趋势 z_hat，返回未来 12 个月累积【外生名义总需求增速】期望 E_t[sum_{h=1}^{12} dlog S_{t+h}] (小数)。

    注意：在一般均衡粘性价格下，真实 12 个月内生通胀预期满足
        E_t[pi_{t+1..t+12}] = E_t[dlog S_{t+1..t+12}] + (c_t - E_t[c_{t+12}]),
    二者并不相等；评估一般均衡内生通胀预期请使用 forecast_12m_inflation_ge()。
    """
    if p.rho_z <= 0.0 or p.sigma_u <= 0.0:
        return np.full_like(z_hat, 12.0 * p.mu, dtype=np.float64)
    mult = p.rho_z * (1.0 - p.rho_z ** 12) / (1.0 - p.rho_z)
    return 12.0 * p.mu + mult * (z_hat - p.mu)


def find_det_steady_state_c(
    G_surf: np.ndarray,
    z_grid: np.ndarray,
    rad_grid: np.ndarray,
    mu: float,
    fallback_c: float,
) -> float:
    """在给定二维感知曲面 G_surf(z, x) 上精确求根确定性稳态实际消费 c_ss_det：满足 G(mu, c + mu) = mu。"""
    n_r = rad_grid.shape[0]
    lo = float(rad_grid[0]) - mu
    hi = float(rad_grid[n_r - 1]) - mu
    # Scan densely to bracket cleanly around fallback_c
    xs = np.linspace(float(rad_grid[0]), float(rad_grid[n_r - 1]), 2001)
    vals = np.empty_like(xs)
    for i in range(xs.shape[0]):
        vals[i] = float(_interp2_surf(mu, float(xs[i]), G_surf, z_grid, rad_grid)) - mu
    # Find sign change closest to fallback_c + mu
    best_c = fallback_c
    best_dist = 1e30
    found = False
    for i in range(xs.shape[0] - 1):
        if vals[i] * vals[i + 1] <= 0.0:
            x0, x1 = float(xs[i]), float(xs[i + 1])
            v0, v1 = float(vals[i]), float(vals[i + 1])
            x_root = x0 if abs(v1 - v0) < 1e-15 else x0 - v0 * (x1 - x0) / (v1 - v0)
            c_root = x_root - mu
            if abs(c_root - fallback_c) < best_dist:
                best_dist = abs(c_root - fallback_c)
                best_c = c_root
                found = True
    if found:
        return float(np.clip(best_c, lo, hi))
    idx_min = int(np.argmin(np.abs(vals)))
    return float(np.clip(float(xs[idx_min]) - mu, lo, hi))


@nb.njit(cache=True)
def compute_endogenous_pi12_surfaces(
    z_grid: np.ndarray,
    rad_grid: np.ndarray,
    e_nodes: np.ndarray,
    e_weights: np.ndarray,
    G_surf: np.ndarray,
    mu: float,
    rho_z: float,
    K_S: float,
    c_ss_det: float,
    m_cog: float = 1.0,
    horizon: int = 12,
    k_lag: int = 3,
) -> Tuple[np.ndarray, np.ndarray]:
    """用精确高斯-埃尔米特前向递推在 (z_grid, rad_grid) 上计算一般均衡内生通胀预期曲面：
      - H_h(z, c)   = E_t[ sum_{j=1}^{h} pi_{t+j} | z_hat_t = z, c_t = c ]
      - L_k(z, c)   = E_{t-k}[ sum_{j=1}^{h} pi_{t+j} | z_hat_{t-k} = z, c_{t-k} = c ] (固定目标滞后预测)
    支持 Gabaix (2020) 认知贴现 m_cog <= 1.0（围绕真实确定性稳态 (mu, c_ss_det) 收缩）。
    """
    n_z = z_grid.shape[0]
    n_r = rad_grid.shape[0]
    n_e = e_nodes.shape[0]
    single_z = (n_z == 1)

    # Precompute 1-step macro transitions on (n_z, n_r, n_e)
    iz_lo = np.empty((n_z, n_r, n_e), dtype=np.int32)
    wz_arr = np.empty((n_z, n_r, n_e), dtype=np.float64)
    ir_lo = np.empty((n_z, n_r, n_e), dtype=np.int32)
    wr_arr = np.empty((n_z, n_r, n_e), dtype=np.float64)
    pi_arr = np.empty((n_z, n_r, n_e), dtype=np.float64)

    for iz in range(n_z):
        z_pred = (1.0 - rho_z) * mu + rho_z * z_grid[iz]
        for ir in range(n_r):
            c_cur = rad_grid[ir]
            for m in range(n_e):
                e = e_nodes[m]
                z_n_obj = z_pred + K_S * e
                x_n = c_cur + z_pred + e
                pi_n_obj = _interp2_surf(z_n_obj, x_n, G_surf, z_grid, rad_grid)
                c_n_obj = x_n - pi_n_obj
                if m_cog == 1.0:
                    z_n = z_n_obj
                    c_n = c_n_obj
                    pi_n = pi_n_obj
                else:
                    z_n = mu + m_cog * (z_n_obj - mu)
                    c_n = c_ss_det + m_cog * (c_n_obj - c_ss_det)
                    pi_n = mu + m_cog * (pi_n_obj - mu)
                jz, wz = _bracket_nonuniform(z_n, z_grid)
                jr, wr = _bracket_nonuniform(c_n, rad_grid)
                iz_lo[iz, ir, m] = jz
                wz_arr[iz, ir, m] = wz
                ir_lo[iz, ir, m] = jr
                wr_arr[iz, ir, m] = wr
                pi_arr[iz, ir, m] = pi_n

    # Backward/forward recursion for H_h(z, c) = E[ pi' + H_{h-1}(z', c') ]
    H_cur = np.zeros((n_z, n_r), dtype=np.float64)
    H_nxt = np.zeros((n_z, n_r), dtype=np.float64)
    for _ in range(horizon):
        for iz in range(n_z):
            for ir in range(n_r):
                acc = 0.0
                for m in range(n_e):
                    jz = iz_lo[iz, ir, m]
                    wz = wz_arr[iz, ir, m]
                    jr = ir_lo[iz, ir, m]
                    wr = wr_arr[iz, ir, m]
                    v0 = (1.0 - wr) * H_cur[jz, jr] + wr * H_cur[jz, jr + 1]
                    if single_z:
                        hv = v0
                    else:
                        v1 = (1.0 - wr) * H_cur[jz + 1, jr] + wr * H_cur[jz + 1, jr + 1]
                        hv = (1.0 - wz) * v0 + wz * v1
                    acc += e_weights[m] * (pi_arr[iz, ir, m] + hv)
                H_nxt[iz, ir] = acc
        H_cur[:, :] = H_nxt[:, :]

    # Fixed-target k_lag-step-ahead conditional expectation: E_{t-k}[ H_horizon(z_t, c_t) ]
    L_cur = H_cur.copy()
    L_nxt = np.zeros((n_z, n_r), dtype=np.float64)
    for _ in range(k_lag):
        for iz in range(n_z):
            for ir in range(n_r):
                acc = 0.0
                for m in range(n_e):
                    jz = iz_lo[iz, ir, m]
                    wz = wz_arr[iz, ir, m]
                    jr = ir_lo[iz, ir, m]
                    wr = wr_arr[iz, ir, m]
                    v0 = (1.0 - wr) * L_cur[jz, jr] + wr * L_cur[jz, jr + 1]
                    if single_z:
                        lv = v0
                    else:
                        v1 = (1.0 - wr) * L_cur[jz + 1, jr] + wr * L_cur[jz + 1, jr + 1]
                        lv = (1.0 - wz) * v0 + wz * v1
                    acc += e_weights[m] * lv
                L_nxt[iz, ir] = acc
        L_cur[:, :] = L_nxt[:, :]

    return H_cur, L_cur


def forecast_12m_inflation_ge(
    z_act: np.ndarray,
    c_val: np.ndarray,
    sol: GE4DSolution,
    m_cog: float = 1.0,
) -> np.ndarray:
    """评估一般均衡精确 12 个月内生通胀预期 E_t[sum_{h=1}^{12} pi_{t+h} | z_act, c_t]。"""
    z_arr = np.asarray(z_act, dtype=np.float64)
    c_arr = np.asarray(c_val, dtype=np.float64)
    surf = sol.F12_pi_surf
    if surf is None or abs(m_cog - sol.f12_m_cog) > 1e-12:
        g = build_ge4d_grids(sol.params, sol.ss, sol.kalman)
        c_ss = sol.c_ss_det if math.isfinite(sol.c_ss_det) else find_det_steady_state_c(
            sol.G_surf, sol.z_grid, sol.rad_grid, sol.params.mu, sol.ss.log_C_ss
        )
        surf, _ = compute_endogenous_pi12_surfaces(
            sol.z_grid, sol.rad_grid, g["e_nodes"], g["e_weights"], sol.G_surf,
            sol.params.mu, sol.params.rho_z, sol.kalman.K_S, c_ss, m_cog=m_cog,
        )
    out = np.empty(z_arr.shape, dtype=np.float64)
    flat_z = z_arr.ravel()
    flat_c = c_arr.ravel()
    flat_o = out.ravel()
    for i in range(flat_z.shape[0]):
        flat_o[i] = _interp2_surf(float(flat_z[i]), float(flat_c[i]), surf, sol.z_grid, sol.rad_grid)
    return out


def forecast_12m_inflation_ge_lag(
    z_act_lag: np.ndarray,
    c_lag: np.ndarray,
    sol: GE4DSolution,
    k_lag: int = 3,
    m_cog: float = 1.0,
) -> np.ndarray:
    """评估一般均衡固定目标 k_lag 期滞后内生通胀预期 E_{t-k}[sum_{h=1}^{12} pi_{t+h} | z_{t-k}, c_{t-k}]。"""
    z_arr = np.asarray(z_act_lag, dtype=np.float64)
    c_arr = np.asarray(c_lag, dtype=np.float64)
    if sol.F12_pi_lag3_surf is not None and k_lag == 3 and abs(m_cog - sol.f12_m_cog) <= 1e-12:
        surf = sol.F12_pi_lag3_surf
    else:
        g = build_ge4d_grids(sol.params, sol.ss, sol.kalman)
        c_ss = sol.c_ss_det if math.isfinite(sol.c_ss_det) else find_det_steady_state_c(
            sol.G_surf, sol.z_grid, sol.rad_grid, sol.params.mu, sol.ss.log_C_ss
        )
        _, surf = compute_endogenous_pi12_surfaces(
            sol.z_grid, sol.rad_grid, g["e_nodes"], g["e_weights"], sol.G_surf,
            sol.params.mu, sol.params.rho_z, sol.kalman.K_S, c_ss, m_cog=m_cog, k_lag=k_lag,
        )
    out = np.empty(z_arr.shape, dtype=np.float64)
    flat_z = z_arr.ravel()
    flat_c = c_arr.ravel()
    flat_o = out.ravel()
    for i in range(flat_z.shape[0]):
        flat_o[i] = _interp2_surf(float(flat_z[i]), float(flat_c[i]), surf, sol.z_grid, sol.rad_grid)
    return out


def _tauchen_1d(rho: float, sigma: float, grid: np.ndarray) -> np.ndarray:
    n = grid.shape[0]
    mid = 0.5 * (grid[:-1] + grid[1:])
    z = (mid[None, :] - (rho * grid)[:, None]) / sigma
    cdf = ndtr(z)
    P = np.empty((n, n), dtype=np.float64)
    P[:, 0] = cdf[:, 0]
    P[:, 1:-1] = cdf[:, 1:] - cdf[:, :-1]
    P[:, -1] = 1.0 - cdf[:, -1]
    P /= P.sum(axis=1, keepdims=True)
    return np.ascontiguousarray(P)


def macro_aggregates_from_c(c_val: np.ndarray, p: GE4DParams, ss: GE4DSteadyState) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """按 NS (2010) 精确总产出方程 Y_t = C_t + M_t 计算 (Y_t, mc_macro_t, menucost_t)。"""
    if p.sm > 0.0:
        l_val = ss.log_L_ss + (ss.p3 + ss.p2 * ss.p4) / (ss.p5 - ss.p1 * ss.p4) * (c_val - ss.log_C_ss)
        m_val = ss.log_M_ss + ss.p1 * (l_val - ss.log_L_ss) + ss.p2 * (c_val - ss.log_C_ss)
        Y_val = np.exp(c_val) + np.exp(m_val)
    else:
        l_val = ss.log_L_ss + (c_val - ss.log_C_ss)
        Y_val = np.exp(c_val)
    mc_macro = (
        ss.kappa
        * (ss.omega ** (1.0 - p.sm))
        * (np.exp(l_val) ** (p.psi * (1.0 - p.sm)))
        * (np.exp(c_val) ** (p.gamma * (1.0 - p.sm)))
    )
    menucost = (
        p.psi_rev * ss.FlexSSY
        * ((np.exp(l_val) / ss.FlexSSL) ** p.psi)
        * ((np.exp(c_val) / ss.FlexSSC) ** p.gamma)
    )
    return Y_val, mc_macro, menucost


def build_ge4d_grids(p: GE4DParams, ss: GE4DSteadyState, kal: KalmanPublicResult) -> dict:
    sigma_a = p.sigma_nu / math.sqrt(1.0 - p.rho_a ** 2)
    a_grid = np.linspace(-3.5 * sigma_a, 3.5 * sigma_a, p.n_a)

    # Non-uniform stretched rp grid concentrated near 0
    u_rp = np.linspace(-1.0, 1.0, p.n_rp)
    rp_max = max(0.32, 3.0 * sigma_a + 0.08)
    rp_grid = rp_max * np.sinh(1.8 * u_rp) / math.sinh(1.8)

    # Real aggregate demand c = log(S/P) stretched around log_C_ss (dense near SS, covers +-15% shocks)
    u_rad = np.linspace(-1.0, 1.0, p.n_rad)
    rad_half = 0.15
    rad_grid = ss.log_C_ss + rad_half * np.sinh(1.9 * u_rad) / math.sinh(1.9)

    # Posterior trend z_hat grid covering steady state & +8% surge
    if p.sigma_u > 0.0 and p.rho_z > 0.0:
        sigma_z_post = math.sqrt(max(kal.P - kal.Sigma, 1e-12) / (1.0 - p.rho_z ** 2))
        z_half = max(0.012, 4.5 * sigma_z_post)
        u_z = np.linspace(-1.0, 1.0, p.n_z)
        z_grid = p.mu + z_half * np.sinh(1.6 * u_z) / math.sinh(1.6)
    else:
        z_grid = np.array([p.mu], dtype=np.float64)

    # Gauss-Hermite nodes for scalar innovation e_{t+1} ~ N(0, sd_e^2)
    gx, gw = np.polynomial.hermite.hermgauss(p.n_gh_e)
    e_nodes = math.sqrt(2.0) * kal.sd_e * gx
    e_weights = gw / math.sqrt(math.pi)

    Proba = _tauchen_1d(p.rho_a, p.sigma_nu, a_grid)

    Y_rad, mc_macro_rad, menucost_rad = macro_aggregates_from_c(rad_grid, p, ss)
    # Profit tensor (N_rad, N_a, N_rp)
    exp_rp_1m = np.exp((1.0 - p.theta) * rp_grid)
    exp_rp_m = np.exp(-p.theta * rp_grid)
    exp_ma = np.exp(-a_grid)
    rPi = (
        Y_rad[:, None, None] * exp_rp_1m[None, None, :]
        - (Y_rad * mc_macro_rad)[:, None, None] * exp_ma[None, :, None] * exp_rp_m[None, None, :]
    )

    return {
        "z_grid": np.ascontiguousarray(z_grid, dtype=np.float64),
        "rad_grid": np.ascontiguousarray(rad_grid, dtype=np.float64),
        "a_grid": np.ascontiguousarray(a_grid, dtype=np.float64),
        "rp_grid": np.ascontiguousarray(rp_grid, dtype=np.float64),
        "e_nodes": np.ascontiguousarray(e_nodes, dtype=np.float64),
        "e_weights": np.ascontiguousarray(e_weights, dtype=np.float64),
        "Proba": Proba,
        "rPi": np.ascontiguousarray(rPi, dtype=np.float64),
        "menucost_rad": np.ascontiguousarray(menucost_rad, dtype=np.float64),
    }


@nb.njit(cache=True)
def _bracket_nonuniform(x: float, grid: np.ndarray) -> Tuple[int, float]:
    n = grid.shape[0]
    if n == 1 or x <= grid[0]:
        return 0, 0.0
    if x >= grid[n - 1]:
        return n - 2, 1.0
    lo = 0
    hi = n - 1
    while hi - lo > 1:
        mid = (lo + hi) >> 1
        if grid[mid] <= x:
            lo = mid
        else:
            hi = mid
    return lo, (x - grid[lo]) / (grid[lo + 1] - grid[lo])


@nb.njit(cache=True)
def _interp2_surf(z: float, x: float, surf: np.ndarray, z_grid: np.ndarray, x_grid: np.ndarray) -> float:
    iz, wz = _bracket_nonuniform(z, z_grid)
    ix, wx = _bracket_nonuniform(x, x_grid)
    if z_grid.shape[0] == 1:
        return (1.0 - wx) * surf[0, ix] + wx * surf[0, ix + 1]
    v0 = (1.0 - wx) * surf[iz, ix] + wx * surf[iz, ix + 1]
    v1 = (1.0 - wx) * surf[iz + 1, ix] + wx * surf[iz + 1, ix + 1]
    return (1.0 - wz) * v0 + wz * v1


@nb.njit(cache=True)
def _precompute_macro_transitions(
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
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """对给定 2D 感知律 G(x, z_hat)，预计算所有 (iz, ir, m) 宏观转移插值权重与修正贴现因子。"""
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
                z_next = z_pred + K_S * e
                x_next = c_cur + ds
                pi_next = _interp2_surf(z_next, x_next, G_surf, z_grid, rad_grid)
                c_next = x_next - pi_next
                # Exact 2021-erratum corrected SDF: beta * (C_{t+1} / C_t)^(-gamma)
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


@nb.njit(parallel=True, cache=True)
def _compute_continuation_4d(
    V: np.ndarray,             # (N_z, N_rad, N_a, N_rp)
    Proba: np.ndarray,         # (N_a, N_a)
    rp_grid: np.ndarray,       # (N_rp,)
    iz_lo: np.ndarray,
    wz_arr: np.ndarray,
    ir_lo: np.ndarray,
    wr_arr: np.ndarray,
    pi_arr: np.ndarray,
    sdf_w: np.ndarray,
    W_a: np.ndarray,           # scratch (N_z, N_rad, N_a, N_rp)
    EV_out: np.ndarray,        # output (N_z, N_rad, N_a, N_rp)
) -> None:
    n_z, n_rad, n_a, n_rp = V.shape
    n_e = iz_lo.shape[2]
    single_z = (n_z == 1)

    # 1. Expectation over a'
    for idx in nb.prange(n_z * n_rad):
        iz = idx // n_rad
        ir = idx - iz * n_rad
        for ia in range(n_a):
            for irp in range(n_rp):
                s = 0.0
                for ja in range(n_a):
                    s += Proba[ia, ja] * V[iz, ir, ja, irp]
                W_a[iz, ir, ia, irp] = s

    # 2. Expectation over macro shock e' with 3D interpolation in (z', c', rp')
    for idx in nb.prange(n_z * n_rad):
        iz = idx // n_rad
        ir = idx - iz * n_rad
        for ia in range(n_a):
            for irp in range(n_rp):
                rp_cur = rp_grid[irp]
                acc = 0.0
                for m in range(n_e):
                    jz = iz_lo[iz, ir, m]
                    wz = wz_arr[iz, ir, m]
                    jr = ir_lo[iz, ir, m]
                    wr = wr_arr[iz, ir, m]
                    jp, wp = _bracket_nonuniform(rp_cur - pi_arr[iz, ir, m], rp_grid)

                    w00 = (1.0 - wr) * (1.0 - wp)
                    w01 = (1.0 - wr) * wp
                    w10 = wr * (1.0 - wp)
                    w11 = wr * wp

                    v0 = (
                        w00 * W_a[jz, jr, ia, jp]
                        + w01 * W_a[jz, jr, ia, jp + 1]
                        + w10 * W_a[jz, jr + 1, ia, jp]
                        + w11 * W_a[jz, jr + 1, ia, jp + 1]
                    )
                    if single_z:
                        v_interp = v0
                    else:
                        v1 = (
                            w00 * W_a[jz + 1, jr, ia, jp]
                            + w01 * W_a[jz + 1, jr, ia, jp + 1]
                            + w10 * W_a[jz + 1, jr + 1, ia, jp]
                            + w11 * W_a[jz + 1, jr + 1, ia, jp + 1]
                        )
                        v_interp = (1.0 - wz) * v0 + wz * v1
                    acc += sdf_w[iz, ir, m] * v_interp
                EV_out[iz, ir, ia, irp] = acc


@nb.njit(parallel=True, cache=True)
def _bellman_max_4d_continuous(
    rPi: np.ndarray,
    menucost_rad: np.ndarray,
    EV: np.ndarray,
    rp_grid: np.ndarray,
    V_new: np.ndarray,
    F_rp: np.ndarray,
    d_pol: np.ndarray,
) -> None:
    n_z, n_rad, n_a, n_rp = EV.shape
    for idx in nb.prange(n_z * n_rad):
        iz = idx // n_rad
        ir = idx - iz * n_rad
        mc = menucost_rad[ir]
        for ia in range(n_a):
            best_adj = -1e300
            best_k = 0
            for irp in range(n_rp):
                v = rPi[ir, ia, irp] - mc + EV[iz, ir, ia, irp]
                if v > best_adj:
                    best_adj = v
                    best_k = irp
            rp_star = rp_grid[best_k]
            for irp in range(n_rp):
                v_stay = rPi[ir, ia, irp] + EV[iz, ir, ia, irp]
                if best_adj > v_stay:
                    V_new[iz, ir, ia, irp] = best_adj
                    F_rp[iz, ir, ia, irp] = rp_star
                    d_pol[iz, ir, ia, irp] = 1
                else:
                    V_new[iz, ir, ia, irp] = v_stay
                    F_rp[iz, ir, ia, irp] = rp_grid[irp]
                    d_pol[iz, ir, ia, irp] = 0


@nb.njit(parallel=True, cache=True)
def _bellman_max_4d_discrete(
    rPi: np.ndarray,
    menucost_rad: np.ndarray,
    EV: np.ndarray,
    rp_grid: np.ndarray,
    menu: np.ndarray,
    V_new: np.ndarray,
    F_rp: np.ndarray,
    d_pol: np.ndarray,
) -> None:
    """对称离散价档菜单 (如 11 档 -20%..+20%) 下的 4D 贝尔曼极大化。"""
    n_z, n_rad, n_a, n_rp = EV.shape
    n_m = menu.shape[0]
    for idx in nb.prange(n_z * n_rad):
        iz = idx // n_rad
        ir = idx - iz * n_rad
        mc = menucost_rad[ir]
        for ia in range(n_a):
            for irp in range(n_rp):
                rp0 = rp_grid[irp]
                best_v = rPi[ir, ia, irp] + EV[iz, ir, ia, irp]
                best_rp = rp0
                best_d = 0
                for im in range(n_m):
                    dp = menu[im]
                    if abs(dp) < 1e-12:
                        continue
                    rp_cand = rp0 + dp
                    if rp_cand < rp_grid[0]:
                        rp_cand = rp_grid[0]
                    elif rp_cand > rp_grid[n_rp - 1]:
                        rp_cand = rp_grid[n_rp - 1]
                    jp, wp = _bracket_nonuniform(rp_cand, rp_grid)
                    pi_c = (1.0 - wp) * rPi[ir, ia, jp] + wp * rPi[ir, ia, jp + 1]
                    ev_c = (1.0 - wp) * EV[iz, ir, ia, jp] + wp * EV[iz, ir, ia, jp + 1]
                    v_c = pi_c - mc + ev_c
                    if v_c > best_v:
                        best_v = v_c
                        best_rp = rp_cand
                        best_d = 1
                V_new[iz, ir, ia, irp] = best_v
                F_rp[iz, ir, ia, irp] = best_rp
                d_pol[iz, ir, ia, irp] = best_d


@nb.njit(parallel=True, cache=True)
def _howard_eval_4d(
    rPi: np.ndarray,
    menucost_rad: np.ndarray,
    EV: np.ndarray,
    rp_grid: np.ndarray,
    F_rp: np.ndarray,
    d_pol: np.ndarray,
    V_out: np.ndarray,
) -> None:
    n_z, n_rad, n_a, n_rp = EV.shape
    for idx in nb.prange(n_z * n_rad):
        iz = idx // n_rad
        ir = idx - iz * n_rad
        mc = menucost_rad[ir]
        for ia in range(n_a):
            for irp in range(n_rp):
                if d_pol[iz, ir, ia, irp] == 0:
                    V_out[iz, ir, ia, irp] = rPi[ir, ia, irp] + EV[iz, ir, ia, irp]
                else:
                    rp_t = F_rp[iz, ir, ia, irp]
                    jp, wp = _bracket_nonuniform(rp_t, rp_grid)
                    pi_c = (1.0 - wp) * rPi[ir, ia, jp] + wp * rPi[ir, ia, jp + 1]
                    ev_c = (1.0 - wp) * EV[iz, ir, ia, jp] + wp * EV[iz, ir, ia, jp + 1]
                    V_out[iz, ir, ia, irp] = pi_c - mc + ev_c


@nb.njit(parallel=True, cache=True)
def _stadist_4d_step(
    Q_old: np.ndarray,      # (N_z, N_rad, N_a, N_rp)
    F_rp: np.ndarray,
    Proba: np.ndarray,
    z_grid: np.ndarray,
    rad_grid: np.ndarray,
    rp_grid: np.ndarray,
    e_nodes: np.ndarray,
    e_weights: np.ndarray,
    G_surf: np.ndarray,
    mu: float,
    rho_z: float,
    K_S: float,
    Q_f: np.ndarray,
    Q_a: np.ndarray,
    Q_preG: np.ndarray,     # (N_z, N_rad, N_a, N_rp) indexed by (z_next, x_next, a_next, rp_pre)
    Q_new: np.ndarray,
) -> float:
    """Young (2010) 非随机直方图前推平稳分布（多核并行版，按 ia/iz 线程隔离无写冲突）。"""
    n_z, n_rad, n_a, n_rp = Q_old.shape
    n_e = e_nodes.shape[0]
    single_z = (n_z == 1)

    # 1. Apply F (parallel over iz)
    for idx in nb.prange(n_z * n_rad):
        iz = idx // n_rad
        ir = idx - iz * n_rad
        for ia in range(n_a):
            for irp in range(n_rp):
                Q_f[iz, ir, ia, irp] = 0.0
            for irp in range(n_rp):
                q = Q_old[iz, ir, ia, irp]
                if q > 1e-15:
                    jp, wp = _bracket_nonuniform(F_rp[iz, ir, ia, irp], rp_grid)
                    Q_f[iz, ir, ia, jp] += q * (1.0 - wp)
                    Q_f[iz, ir, ia, jp + 1] += q * wp

    # 2. Apply Proba (parallel over iz)
    for idx in nb.prange(n_z * n_rad):
        iz = idx // n_rad
        ir = idx - iz * n_rad
        for ja in range(n_a):
            for irp in range(n_rp):
                Q_a[iz, ir, ja, irp] = 0.0
        for ia in range(n_a):
            for irp in range(n_rp):
                q = Q_f[iz, ir, ia, irp]
                if q > 1e-15:
                    for ja in range(n_a):
                        Q_a[iz, ir, ja, irp] += q * Proba[ia, ja]

    # 3. Push macro shock e' to pre-inflation state (parallel over ia — zero race condition)
    for ia in nb.prange(n_a):
        for jz in range(n_z):
            for jx in range(n_rad):
                for irp in range(n_rp):
                    Q_preG[jz, jx, ia, irp] = 0.0
        for iz in range(n_z):
            z_pred = (1.0 - rho_z) * mu + rho_z * z_grid[iz]
            for ir in range(n_rad):
                c_cur = rad_grid[ir]
                for m in range(n_e):
                    e = e_nodes[m]
                    we = e_weights[m]
                    z_next = z_pred + K_S * e
                    x_next = c_cur + z_pred + e
                    jz, wz = _bracket_nonuniform(z_next, z_grid)
                    jx, wx = _bracket_nonuniform(x_next, rad_grid)
                    for irp in range(n_rp):
                        q = Q_a[iz, ir, ia, irp] * we
                        if q > 1e-15:
                            if single_z:
                                Q_preG[0, jx, ia, irp] += q * (1.0 - wx)
                                Q_preG[0, jx + 1, ia, irp] += q * wx
                            else:
                                Q_preG[jz, jx, ia, irp] += q * (1.0 - wz) * (1.0 - wx)
                                Q_preG[jz, jx + 1, ia, irp] += q * (1.0 - wz) * wx
                                Q_preG[jz + 1, jx, ia, irp] += q * wz * (1.0 - wx)
                                Q_preG[jz + 1, jx + 1, ia, irp] += q * wz * wx

    # 4. Apply G(x, z_next) to get post-inflation state (parallel over ia)
    for ia in nb.prange(n_a):
        for jz in range(n_z):
            for jc in range(n_rad):
                for jp in range(n_rp):
                    Q_new[jz, jc, ia, jp] = 0.0
        for jz in range(n_z):
            for jx in range(n_rad):
                pi_val = G_surf[jz, jx]
                c_next = rad_grid[jx] - pi_val
                jc, wc = _bracket_nonuniform(c_next, rad_grid)
                for irp in range(n_rp):
                    q = Q_preG[jz, jx, ia, irp]
                    if q > 1e-15:
                        jp, wp = _bracket_nonuniform(rp_grid[irp] - pi_val, rp_grid)
                        Q_new[jz, jc, ia, jp] += q * (1.0 - wc) * (1.0 - wp)
                        Q_new[jz, jc, ia, jp + 1] += q * (1.0 - wc) * wp
                        Q_new[jz, jc + 1, ia, jp] += q * wc * (1.0 - wp)
                        Q_new[jz, jc + 1, ia, jp + 1] += q * wc * wp

    # Normalize & compute sup norm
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
                    d = abs(Q_new[iz, ir, ia, irp] - Q_old[iz, ir, ia, irp])
                    if d > sup_d:
                        sup_d = d
    return sup_d


@nb.njit(cache=True)
def _compute_g_error_2d(
    Q_preG: np.ndarray,
    F_rp: np.ndarray,
    G_surf: np.ndarray,
    rad_grid: np.ndarray,
    rp_grid: np.ndarray,
    theta: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """在每个 (jz, jx) 上评估 CES 价格指数残差 G_err(jz, jx) 与概率质量 W(jz, jx)。"""
    n_z, n_rad, n_a, n_rp = Q_preG.shape
    g_err = np.zeros((n_z, n_rad), dtype=np.float64)
    w_mass = np.zeros((n_z, n_rad), dtype=np.float64)

    for jz in range(n_z):
        for jx in range(n_rad):
            pi_val = G_surf[jz, jx]
            c_post = rad_grid[jx] - pi_val
            jc, wc = _bracket_nonuniform(c_post, rad_grid)
            sw = 0.0
            sf = 0.0
            for ia in range(n_a):
                for irp in range(n_rp):
                    q = Q_preG[jz, jx, ia, irp]
                    if q > 1e-15:
                        jp, wp = _bracket_nonuniform(rp_grid[irp] - pi_val, rp_grid)
                        # 与 Young 分配一致：先对各角点指数化再加权，避免对不连续 F_rp 先插值带来的 Jensen 偏误
                        e00 = math.exp((1.0 - theta) * F_rp[jz, jc, ia, jp])
                        e01 = math.exp((1.0 - theta) * F_rp[jz, jc, ia, jp + 1])
                        e10 = math.exp((1.0 - theta) * F_rp[jz, jc + 1, ia, jp])
                        e11 = math.exp((1.0 - theta) * F_rp[jz, jc + 1, ia, jp + 1])
                        sw += q
                        sf += q * (
                            (1.0 - wc) * (1.0 - wp) * e00
                            + (1.0 - wc) * wp * e01
                            + wc * (1.0 - wp) * e10
                            + wc * wp * e11
                        )
            w_mass[jz, jx] = sw
            if sw > 1e-9 and sf > 1e-12:
                g_err[jz, jx] = math.log((sf / sw) ** (1.0 / (1.0 - theta)))
    return g_err, w_mass


def _extrapolate_zero_mass_2d(G_target: np.ndarray, w_mass: np.ndarray, rad_grid: np.ndarray, z_grid: np.ndarray) -> np.ndarray:
    """对概率质量极低的 2D 网格边缘做平滑单调线性外推，保持 2D 感知律全局良态。"""
    n_z, n_rad = G_target.shape
    out = G_target.copy()
    valid = w_mass > 1e-6

    # First interpolate/extrapolate along rad for each z row that has >= 2 valid points
    row_has_data = np.zeros(n_z, dtype=bool)
    for iz in range(n_z):
        idx = np.flatnonzero(valid[iz])
        if idx.size >= 2:
            row_has_data[iz] = True
            # Weighted linear regression on valid support for safe extrapolation at tails
            x_v = rad_grid[idx]
            y_v = out[iz, idx]
            w_v = w_mass[iz, idx]
            # Keep interior valid points as-is; fill invalid edges via local boundary slope
            slope_lo = (y_v[min(2, idx.size - 1)] - y_v[0]) / max(x_v[min(2, idx.size - 1)] - x_v[0], 1e-8)
            slope_hi = (y_v[-1] - y_v[max(0, idx.size - 3)]) / max(x_v[-1] - x_v[max(0, idx.size - 3)], 1e-8)
            slope_lo = float(np.clip(slope_lo, 0.05, 1.0))
            slope_hi = float(np.clip(slope_hi, 0.05, 1.0))
            for ix in range(n_rad):
                if not valid[iz, ix]:
                    if ix < idx[0]:
                        out[iz, ix] = y_v[0] + slope_lo * (rad_grid[ix] - x_v[0])
                    elif ix > idx[-1]:
                        out[iz, ix] = y_v[-1] + slope_hi * (rad_grid[ix] - x_v[-1])
                    else:
                        out[iz, ix] = float(np.interp(rad_grid[ix], x_v, y_v))

    # Fill z rows with insufficient mass by interpolating/shifting from nearest valid z rows
    valid_rows = np.flatnonzero(row_has_data)
    if valid_rows.size >= 1 and n_z > 1:
        for iz in range(n_z):
            if not row_has_data[iz]:
                nearest = int(valid_rows[np.argmin(np.abs(valid_rows - iz))])
                dz = z_grid[iz] - z_grid[nearest]
                out[iz] = out[nearest] + 0.5 * dz
    return out


@nb.njit(cache=True)
def _parabolic_subgrid_max(W4: np.ndarray, rp_grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """对连续价值张量 W4(z, c, a, rp) 在离散极值邻域 (k-1, k, k+1) 做非均匀 3 点二次抛物线亚网格求极值，
    彻底消除单格硬对齐跳变（grid snapping）。"""
    n_z, n_r, n_a, n_rp = W4.shape
    w_max = np.empty((n_z, n_r, n_a), dtype=np.float64)
    rp_star = np.empty((n_z, n_r, n_a), dtype=np.float64)
    for iz in range(n_z):
        for ir in range(n_r):
            for ia in range(n_a):
                best_k = 0
                best_v = W4[iz, ir, ia, 0]
                for k in range(1, n_rp):
                    v = W4[iz, ir, ia, k]
                    if v > best_v:
                        best_v = v
                        best_k = k
                if best_k <= 0 or best_k >= n_rp - 1:
                    w_max[iz, ir, ia] = best_v
                    rp_star[iz, ir, ia] = rp_grid[best_k]
                else:
                    x0 = rp_grid[best_k - 1]
                    x1 = rp_grid[best_k]
                    x2 = rp_grid[best_k + 1]
                    y0 = W4[iz, ir, ia, best_k - 1]
                    y1 = best_v
                    y2 = W4[iz, ir, ia, best_k + 1]
                    u0 = x0 - x1
                    u2 = x2 - x1
                    dy0 = y0 - y1
                    dy2 = y2 - y1
                    denom = u0 * u2 * (u0 - u2)
                    if abs(denom) > 1e-24:
                        a_q = (dy0 * u2 - dy2 * u0) / denom
                        b_q = (dy2 * u0 * u0 - dy0 * u2 * u2) / denom
                        if a_q < -1e-18:
                            u_star = -0.5 * b_q / a_q
                            if u_star < u0:
                                u_star = u0
                            elif u_star > u2:
                                u_star = u2
                            val_star = y1 + b_q * u_star + a_q * u_star * u_star
                            if val_star >= y1:
                                w_max[iz, ir, ia] = val_star
                                rp_star[iz, ir, ia] = x1 + u_star
                            else:
                                w_max[iz, ir, ia] = y1
                                rp_star[iz, ir, ia] = x1
                        else:
                            w_max[iz, ir, ia] = y1
                            rp_star[iz, ir, ia] = x1
                    else:
                        w_max[iz, ir, ia] = y1
                        rp_star[iz, ir, ia] = x1
    return w_max, rp_star


@nb.njit(cache=True)
def _young_split_rp(rp_new: np.ndarray, w: np.ndarray, ia_idx: np.ndarray, rp_grid: np.ndarray, M_out: np.ndarray) -> None:
    for i in range(rp_new.shape[0]):
        jp, wp = _bracket_nonuniform(rp_new[i], rp_grid)
        ia = ia_idx[i]
        M_out[ia, jp] += w[i] * (1.0 - wp)
        M_out[ia, jp + 1] += w[i] * wp


@nb.njit(cache=True)
def _half_cell_pos_frac(a0: float, a1: float) -> float:
    """给定半格两端价值差 diff = V_adj - V_stay，返回该半格内触发调价 (diff > 0) 的精确线性比例。"""
    if a0 > 0.0 and a1 > 0.0:
        return 1.0
    if a0 <= 0.0 and a1 <= 0.0:
        return 0.0
    denom = abs(a0) + abs(a1)
    if denom < 1e-30:
        return 0.5
    pos = a0 if a0 > 0.0 else a1
    return pos / denom


@nb.njit(cache=True)
def _smooth_young_eval_continuous(
    M_a: np.ndarray,
    z_act: float,
    c_eff: float,
    pi_cand: float,
    theta: float,
    z_grid: np.ndarray,
    rad_grid: np.ndarray,
    rp_grid: np.ndarray,
    rp_hist: np.ndarray,
    W4: np.ndarray,
    Vadj3: np.ndarray,
    RPstar3: np.ndarray,
) -> float:
    """在独立加密均匀网格 rp_hist 上带子格平滑阈值切分评估 CES 价格残差（严格光滑连续，零硬阶跃）。"""
    n_a, n_h = M_a.shape
    single_z = z_grid.shape[0] == 1
    jz, wz = _bracket_nonuniform(z_act, z_grid)
    jr, wr = _bracket_nonuniform(c_eff, rad_grid)
    nz = 1 if single_z else 2
    diff_row = np.empty(n_h, dtype=np.float64)
    rp_pre_row = np.empty(n_h, dtype=np.float64)
    for k in range(n_h):
        rp_pre_row[k] = rp_hist[k] - pi_cand

    agg = 0.0
    for ia in range(n_a):
        v_adj = 0.0
        rp_star = 0.0
        for dz in range(nz):
            tz = 1.0 if single_z else (wz if dz == 1 else 1.0 - wz)
            for dr in range(2):
                tr = wr if dr == 1 else 1.0 - wr
                wzr = tz * tr
                v_adj += wzr * Vadj3[jz + dz, jr + dr, ia]
                rp_star += wzr * RPstar3[jz + dz, jr + dr, ia]
        exp_star = math.exp((1.0 - theta) * rp_star)

        for k in range(n_h):
            jp, wp = _bracket_nonuniform(rp_pre_row[k], rp_grid)
            v_stay = 0.0
            for dz in range(nz):
                tz = 1.0 if single_z else (wz if dz == 1 else 1.0 - wz)
                for dr in range(2):
                    tr = wr if dr == 1 else 1.0 - wr
                    v_stay += tz * tr * (
                        (1.0 - wp) * W4[jz + dz, jr + dr, ia, jp]
                        + wp * W4[jz + dz, jr + dr, ia, jp + 1]
                    )
            diff_row[k] = v_adj - v_stay

        for k in range(n_h):
            w_cell = M_a[ia, k]
            if w_cell <= 1e-16:
                continue
            d_mid = diff_row[k]
            d_l = 0.5 * (diff_row[k - 1] + d_mid) if k > 0 else d_mid
            d_r = 0.5 * (d_mid + diff_row[k + 1]) if k < n_h - 1 else d_mid
            p_adj = 0.5 * _half_cell_pos_frac(d_l, d_mid) + 0.5 * _half_cell_pos_frac(d_mid, d_r)
            agg += w_cell * (p_adj * exp_star + (1.0 - p_adj) * math.exp((1.0 - theta) * rp_pre_row[k]))
    return math.log(max(agg, 1e-300)) / (1.0 - theta)


@nb.njit(cache=True)
def _smooth_young_push_continuous(
    M_a: np.ndarray,
    z_act: float,
    c_eff: float,
    pi_star: float,
    z_grid: np.ndarray,
    rad_grid: np.ndarray,
    rp_grid: np.ndarray,
    rp_hist: np.ndarray,
    W4: np.ndarray,
    Vadj3: np.ndarray,
    RPstar3: np.ndarray,
    M_out: np.ndarray,
) -> Tuple[float, float, float, float]:
    """在加密均匀网格 rp_hist 上执行带子格平滑切分的 Young 质量推进，并返回 (freq, frac_up, mean_abs_dp, mean_dp_nz)。"""
    n_a, n_h = M_a.shape
    M_out[:, :] = 0.0
    single_z = z_grid.shape[0] == 1
    jz, wz = _bracket_nonuniform(z_act, z_grid)
    jr, wr = _bracket_nonuniform(c_eff, rad_grid)
    nz = 1 if single_z else 2
    diff_row = np.empty(n_h, dtype=np.float64)
    rp_pre_row = np.empty(n_h, dtype=np.float64)
    for k in range(n_h):
        rp_pre_row[k] = rp_hist[k] - pi_star

    rp_min = rp_hist[0]
    rp_max = rp_hist[n_h - 1]
    inv_step = (n_h - 1) / (rp_max - rp_min)

    freq = 0.0
    up_w = 0.0
    abs_dp_w = 0.0
    dp_w = 0.0

    for ia in range(n_a):
        v_adj = 0.0
        rp_star = 0.0
        for dz in range(nz):
            tz = 1.0 if single_z else (wz if dz == 1 else 1.0 - wz)
            for dr in range(2):
                tr = wr if dr == 1 else 1.0 - wr
                wzr = tz * tr
                v_adj += wzr * Vadj3[jz + dz, jr + dr, ia]
                rp_star += wzr * RPstar3[jz + dz, jr + dr, ia]

        pos_s = (rp_star - rp_min) * inv_step
        if pos_s <= 0.0:
            js, ws = 0, 0.0
        elif pos_s >= n_h - 1:
            js, ws = n_h - 2, 1.0
        else:
            js = int(pos_s)
            ws = pos_s - js

        for k in range(n_h):
            jp, wp = _bracket_nonuniform(rp_pre_row[k], rp_grid)
            v_stay = 0.0
            for dz in range(nz):
                tz = 1.0 if single_z else (wz if dz == 1 else 1.0 - wz)
                for dr in range(2):
                    tr = wr if dr == 1 else 1.0 - wr
                    v_stay += tz * tr * (
                        (1.0 - wp) * W4[jz + dz, jr + dr, ia, jp]
                        + wp * W4[jz + dz, jr + dr, ia, jp + 1]
                    )
            diff_row[k] = v_adj - v_stay

        adj_mass_ia = 0.0
        for k in range(n_h):
            w_cell = M_a[ia, k]
            if w_cell <= 1e-16:
                continue
            d_mid = diff_row[k]
            d_l = 0.5 * (diff_row[k - 1] + d_mid) if k > 0 else d_mid
            d_r = 0.5 * (d_mid + diff_row[k + 1]) if k < n_h - 1 else d_mid
            p_adj = 0.5 * _half_cell_pos_frac(d_l, d_mid) + 0.5 * _half_cell_pos_frac(d_mid, d_r)

            w_adj = w_cell * p_adj
            w_stay = w_cell - w_adj
            if w_adj > 0.0:
                adj_mass_ia += w_adj
                dp = rp_star - rp_pre_row[k]
                freq += w_adj
                if dp > 0.0:
                    up_w += w_adj
                abs_dp_w += w_adj * abs(dp)
                dp_w += w_adj * dp
            if w_stay > 0.0:
                pos_p = (rp_pre_row[k] - rp_min) * inv_step
                if pos_p <= 0.0:
                    M_out[ia, 0] += w_stay
                elif pos_p >= n_h - 1:
                    M_out[ia, n_h - 1] += w_stay
                else:
                    jp2 = int(pos_p)
                    wp2 = pos_p - jp2
                    M_out[ia, jp2] += w_stay * (1.0 - wp2)
                    M_out[ia, jp2 + 1] += w_stay * wp2

        if adj_mass_ia > 0.0:
            M_out[ia, js] += adj_mass_ia * (1.0 - ws)
            M_out[ia, js + 1] += adj_mass_ia * ws

    if freq > 1e-12:
        return freq, up_w / freq, abs_dp_w / freq, dp_w / freq
    return 0.0, 0.5, 0.0, 0.0


def _project_coarse_M_to_hist(M_coarse: np.ndarray, rp_coarse: np.ndarray, rp_hist: np.ndarray) -> np.ndarray:
    n_a, n_c = M_coarse.shape
    n_h = rp_hist.shape[0]
    M_h = np.zeros((n_a, n_h), dtype=np.float64)
    ia_all = np.repeat(np.arange(n_a, dtype=np.int64), n_c)
    rp_all = np.tile(rp_coarse, n_a)
    _young_split_rp(rp_all, M_coarse.ravel(), ia_all, rp_hist, M_h)
    s = M_h.sum()
    if s > 0.0:
        M_h /= s
    return M_h


@nb.njit(cache=True)
def _smooth_young_eval_discrete(
    M_a: np.ndarray,
    z_act: float,
    c_eff: float,
    pi_cand: float,
    theta: float,
    z_grid: np.ndarray,
    rad_grid: np.ndarray,
    rp_grid: np.ndarray,
    rp_hist: np.ndarray,
    W4: np.ndarray,
    menucost_rad: np.ndarray,
    menu: np.ndarray,
) -> float:
    """在加密均匀网格 rp_hist 上对离散菜单带子格平滑切分评估 CES 价格残差。"""
    n_a, n_h = M_a.shape
    n_m = menu.shape[0]
    single_z = z_grid.shape[0] == 1
    jz, wz = _bracket_nonuniform(z_act, z_grid)
    jr, wr = _bracket_nonuniform(c_eff, rad_grid)
    nz = 1 if single_z else 2
    mc = (1.0 - wr) * menucost_rad[jr] + wr * menucost_rad[jr + 1]
    rp_lo = rp_grid[0]
    rp_hi = rp_grid[rp_grid.shape[0] - 1]

    diff_row = np.empty(n_h, dtype=np.float64)
    best_rp_row = np.empty(n_h, dtype=np.float64)
    rp_pre_row = np.empty(n_h, dtype=np.float64)
    for k in range(n_h):
        rp_pre_row[k] = rp_hist[k] - pi_cand

    agg = 0.0
    for ia in range(n_a):
        for k in range(n_h):
            rp0 = rp_pre_row[k]
            jp0, wp0 = _bracket_nonuniform(rp0, rp_grid)
            v_stay = 0.0
            for dz in range(nz):
                tz = 1.0 if single_z else (wz if dz == 1 else 1.0 - wz)
                for dr in range(2):
                    tr = wr if dr == 1 else 1.0 - wr
                    v_stay += tz * tr * (
                        (1.0 - wp0) * W4[jz + dz, jr + dr, ia, jp0]
                        + wp0 * W4[jz + dz, jr + dr, ia, jp0 + 1]
                    )
            best_adj = -1e300
            best_rc = rp0
            for im in range(n_m):
                dp = menu[im]
                if abs(dp) < 1e-12:
                    continue
                rc = rp0 + dp
                if rc < rp_lo:
                    rc = rp_lo
                elif rc > rp_hi:
                    rc = rp_hi
                jpc, wpc = _bracket_nonuniform(rc, rp_grid)
                vc = 0.0
                for dz in range(nz):
                    tz = 1.0 if single_z else (wz if dz == 1 else 1.0 - wz)
                    for dr in range(2):
                        tr = wr if dr == 1 else 1.0 - wr
                        vc += tz * tr * (
                            (1.0 - wpc) * W4[jz + dz, jr + dr, ia, jpc]
                            + wpc * W4[jz + dz, jr + dr, ia, jpc + 1]
                        )
                vc -= mc
                if vc > best_adj:
                    best_adj = vc
                    best_rc = rc
            diff_row[k] = best_adj - v_stay
            best_rp_row[k] = best_rc

        for k in range(n_h):
            w_cell = M_a[ia, k]
            if w_cell <= 1e-16:
                continue
            d_mid = diff_row[k]
            d_l = 0.5 * (diff_row[k - 1] + d_mid) if k > 0 else d_mid
            d_r = 0.5 * (d_mid + diff_row[k + 1]) if k < n_h - 1 else d_mid
            p_adj = 0.5 * _half_cell_pos_frac(d_l, d_mid) + 0.5 * _half_cell_pos_frac(d_mid, d_r)
            agg += w_cell * (
                p_adj * math.exp((1.0 - theta) * best_rp_row[k])
                + (1.0 - p_adj) * math.exp((1.0 - theta) * rp_pre_row[k])
            )
    return math.log(max(agg, 1e-300)) / (1.0 - theta)


@nb.njit(cache=True)
def _smooth_young_push_discrete(
    M_a: np.ndarray,
    z_act: float,
    c_eff: float,
    pi_star: float,
    z_grid: np.ndarray,
    rad_grid: np.ndarray,
    rp_grid: np.ndarray,
    rp_hist: np.ndarray,
    W4: np.ndarray,
    menucost_rad: np.ndarray,
    menu: np.ndarray,
    M_out: np.ndarray,
) -> Tuple[float, float, float, float]:
    """在加密均匀网格 rp_hist 上执行离散菜单带子格平滑切分的 Young 质量推进。"""
    n_a, n_h = M_a.shape
    n_m = menu.shape[0]
    M_out[:, :] = 0.0
    single_z = z_grid.shape[0] == 1
    jz, wz = _bracket_nonuniform(z_act, z_grid)
    jr, wr = _bracket_nonuniform(c_eff, rad_grid)
    nz = 1 if single_z else 2
    mc = (1.0 - wr) * menucost_rad[jr] + wr * menucost_rad[jr + 1]
    rp_lo = rp_grid[0]
    rp_hi = rp_grid[rp_grid.shape[0] - 1]

    diff_row = np.empty(n_h, dtype=np.float64)
    best_rp_row = np.empty(n_h, dtype=np.float64)
    rp_pre_row = np.empty(n_h, dtype=np.float64)
    for k in range(n_h):
        rp_pre_row[k] = rp_hist[k] - pi_star

    rp_min = rp_hist[0]
    rp_max = rp_hist[n_h - 1]
    inv_step = (n_h - 1) / (rp_max - rp_min)

    freq = 0.0
    up_w = 0.0
    abs_dp_w = 0.0
    dp_w = 0.0

    for ia in range(n_a):
        for k in range(n_h):
            rp0 = rp_pre_row[k]
            jp0, wp0 = _bracket_nonuniform(rp0, rp_grid)
            v_stay = 0.0
            for dz in range(nz):
                tz = 1.0 if single_z else (wz if dz == 1 else 1.0 - wz)
                for dr in range(2):
                    tr = wr if dr == 1 else 1.0 - wr
                    v_stay += tz * tr * (
                        (1.0 - wp0) * W4[jz + dz, jr + dr, ia, jp0]
                        + wp0 * W4[jz + dz, jr + dr, ia, jp0 + 1]
                    )
            best_adj = -1e300
            best_rc = rp0
            for im in range(n_m):
                dp = menu[im]
                if abs(dp) < 1e-12:
                    continue
                rc = rp0 + dp
                if rc < rp_lo:
                    rc = rp_lo
                elif rc > rp_hi:
                    rc = rp_hi
                jpc, wpc = _bracket_nonuniform(rc, rp_grid)
                vc = 0.0
                for dz in range(nz):
                    tz = 1.0 if single_z else (wz if dz == 1 else 1.0 - wz)
                    for dr in range(2):
                        tr = wr if dr == 1 else 1.0 - wr
                        vc += tz * tr * (
                            (1.0 - wpc) * W4[jz + dz, jr + dr, ia, jpc]
                            + wpc * W4[jz + dz, jr + dr, ia, jpc + 1]
                        )
                vc -= mc
                if vc > best_adj:
                    best_adj = vc
                    best_rc = rc
            diff_row[k] = best_adj - v_stay
            best_rp_row[k] = best_rc

        for k in range(n_h):
            w_cell = M_a[ia, k]
            if w_cell <= 1e-16:
                continue
            d_mid = diff_row[k]
            d_l = 0.5 * (diff_row[k - 1] + d_mid) if k > 0 else d_mid
            d_r = 0.5 * (d_mid + diff_row[k + 1]) if k < n_h - 1 else d_mid
            p_adj = 0.5 * _half_cell_pos_frac(d_l, d_mid) + 0.5 * _half_cell_pos_frac(d_mid, d_r)

            w_adj = w_cell * p_adj
            w_stay = w_cell - w_adj
            if w_adj > 0.0:
                rc = best_rp_row[k]
                dp = rc - rp_pre_row[k]
                freq += w_adj
                if dp > 0.0:
                    up_w += w_adj
                abs_dp_w += w_adj * abs(dp)
                dp_w += w_adj * dp
                pos_s = (rc - rp_min) * inv_step
                if pos_s <= 0.0:
                    M_out[ia, 0] += w_adj
                elif pos_s >= n_h - 1:
                    M_out[ia, n_h - 1] += w_adj
                else:
                    js = int(pos_s)
                    ws = pos_s - js
                    M_out[ia, js] += w_adj * (1.0 - ws)
                    M_out[ia, js + 1] += w_adj * ws
            if w_stay > 0.0:
                pos_p = (rp_pre_row[k] - rp_min) * inv_step
                if pos_p <= 0.0:
                    M_out[ia, 0] += w_stay
                elif pos_p >= n_h - 1:
                    M_out[ia, n_h - 1] += w_stay
                else:
                    jp2 = int(pos_p)
                    wp2 = pos_p - jp2
                    M_out[ia, jp2] += w_stay * (1.0 - wp2)
                    M_out[ia, jp2 + 1] += w_stay * wp2

    if freq > 1e-12:
        return freq, up_w / freq, abs_dp_w / freq, dp_w / freq
    return 0.0, 0.5, 0.0, 0.0


@nb.njit(cache=True)
def _clear_one_period_young_nb(
    M_a: np.ndarray,
    z_act: float,
    x_eff: float,
    pi_guess: float,
    theta: float,
    z_grid: np.ndarray,
    rad_grid: np.ndarray,
    rp_grid: np.ndarray,
    rp_hist: np.ndarray,
    W4: np.ndarray,
    Vadj3: np.ndarray,
    RPstar3: np.ndarray,
    menucost_rad: np.ndarray,
    menu: np.ndarray,
    discrete: bool,
) -> float:
    """纯 Numba 保护割线-二分一维市场出清求根（零 Python 回调，高精度 1e-8）。"""
    lo = pi_guess - 0.03
    hi = pi_guess + 0.03
    if discrete:
        f_lo = _smooth_young_eval_discrete(M_a, z_act, x_eff - lo, lo, theta, z_grid, rad_grid, rp_grid, rp_hist, W4, menucost_rad, menu)
        f_hi = _smooth_young_eval_discrete(M_a, z_act, x_eff - hi, hi, theta, z_grid, rad_grid, rp_grid, rp_hist, W4, menucost_rad, menu)
    else:
        f_lo = _smooth_young_eval_continuous(M_a, z_act, x_eff - lo, lo, theta, z_grid, rad_grid, rp_grid, rp_hist, W4, Vadj3, RPstar3)
        f_hi = _smooth_young_eval_continuous(M_a, z_act, x_eff - hi, hi, theta, z_grid, rad_grid, rp_grid, rp_hist, W4, Vadj3, RPstar3)

    expand = 0
    while f_lo * f_hi > 0.0 and expand < 10:
        lo -= 0.05
        hi += 0.05
        if discrete:
            f_lo = _smooth_young_eval_discrete(M_a, z_act, x_eff - lo, lo, theta, z_grid, rad_grid, rp_grid, rp_hist, W4, menucost_rad, menu)
            f_hi = _smooth_young_eval_discrete(M_a, z_act, x_eff - hi, hi, theta, z_grid, rad_grid, rp_grid, rp_hist, W4, menucost_rad, menu)
        else:
            f_lo = _smooth_young_eval_continuous(M_a, z_act, x_eff - lo, lo, theta, z_grid, rad_grid, rp_grid, rp_hist, W4, Vadj3, RPstar3)
            f_hi = _smooth_young_eval_continuous(M_a, z_act, x_eff - hi, hi, theta, z_grid, rad_grid, rp_grid, rp_hist, W4, Vadj3, RPstar3)
        expand += 1

    if f_lo * f_hi > 0.0:
        return pi_guess
    if abs(f_lo) < 1e-10:
        return lo
    if abs(f_hi) < 1e-10:
        return hi

    a, b = lo, hi
    fa, fb = f_lo, f_hi
    for it in range(45):
        if abs(b - a) < 1e-8:
            break
        # Safeguarded secant inside [a + 0.05*(b-a), b - 0.05*(b-a)], else midpoint
        mid = 0.5 * (a + b)
        if it % 3 != 2 and abs(fb - fa) > 1e-15:
            sec = b - fb * (b - a) / (fb - fa)
            pad = 0.05 * (b - a)
            c = sec if (sec > a + pad and sec < b - pad) else mid
        else:
            c = mid
        if discrete:
            fc = _smooth_young_eval_discrete(M_a, z_act, x_eff - c, c, theta, z_grid, rad_grid, rp_grid, rp_hist, W4, menucost_rad, menu)
        else:
            fc = _smooth_young_eval_continuous(M_a, z_act, x_eff - c, c, theta, z_grid, rad_grid, rp_grid, rp_hist, W4, Vadj3, RPstar3)
        if abs(fc) < 1e-9:
            return c
        if fa * fc <= 0.0:
            b, fb = c, fc
        else:
            a, fa = c, fc
    return 0.5 * (a + b)


@nb.njit(parallel=True, cache=True)
def _run_young_ks_sim_batch(
    dS_paths: np.ndarray,     # (n_paths, T_tot)
    M_init: np.ndarray,       # (n_a, n_h)
    Proba_T: np.ndarray,      # (n_a, n_a)
    z_grid: np.ndarray,
    rad_grid: np.ndarray,
    rp_grid: np.ndarray,
    rp_hist: np.ndarray,
    G_surf: np.ndarray,
    W4: np.ndarray,
    Vadj3: np.ndarray,
    RPstar3: np.ndarray,
    menucost_rad: np.ndarray,
    menu: np.ndarray,
    discrete: bool,
    theta: float,
    mu: float,
    rho_z: float,
    K_S: float,
    theta_diag: float,
    diag_j_lag: int,
    c_ss_init: float,
    burn: int,
) -> Tuple[
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray,
    np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray
]:
    """并行零扩散 Young (2010) 非随机精确市场出清仿真（GE-v4 KS 核心引擎）。

    在精确连续 float64 的 (z_hat_t, c_t) 宏观轨迹上推进横截面价格分布 M(a, rp_hist)，
    彻底消除粗 z_grid/rad_grid 的 Young 数值扩散，并同步聚合条件分布 M_cond_z(iz, a, rp_hist)。
    """
    n_paths, T_tot = dS_paths.shape
    T_eff = T_tot - burn
    n_z = z_grid.shape[0]
    n_a, n_h = M_init.shape
    single_z = (n_z == 1)
    z_lo_b = z_grid[0]
    z_hi_b = z_grid[n_z - 1]

    # Adaptive Gaussian kernel bandwidth along z_grid for conditional distribution M_cond_z
    bw_z = np.ones(n_z, dtype=np.float64)
    if not single_z:
        for iz in range(n_z):
            if iz == 0:
                dz_loc = z_grid[1] - z_grid[0]
            elif iz == n_z - 1:
                dz_loc = z_grid[n_z - 1] - z_grid[n_z - 2]
            else:
                dz_loc = 0.5 * (z_grid[iz + 1] - z_grid[iz - 1])
            bw_z[iz] = max(dz_loc * 0.9, 1e-6)

    z_hat_out = np.empty((n_paths, T_eff), dtype=np.float64)
    z_act_out = np.empty((n_paths, T_eff), dtype=np.float64)
    x_out = np.empty((n_paths, T_eff), dtype=np.float64)
    pi_out = np.empty((n_paths, T_eff), dtype=np.float64)
    c_out = np.empty((n_paths, T_eff), dtype=np.float64)
    freq_out = np.empty((n_paths, T_eff), dtype=np.float64)
    abs_dp_out = np.empty((n_paths, T_eff), dtype=np.float64)
    up_out = np.empty((n_paths, T_eff), dtype=np.float64)

    M_cond_all = np.zeros((n_paths, n_z, n_a, n_h), dtype=np.float64)
    w_cond_all = np.zeros((n_paths, n_z), dtype=np.float64)
    M_avg_all = np.zeros((n_paths, n_a, n_h), dtype=np.float64)

    j_lag = diag_j_lag if diag_j_lag >= 1 else 1
    rho_j = rho_z ** j_lag

    for ip in nb.prange(n_paths):
        M_cur = M_init.copy()
        M_next = np.zeros((n_a, n_h), dtype=np.float64)
        M_a = np.zeros((n_a, n_h), dtype=np.float64)
        c_cur = c_ss_init
        z_hat = mu
        z_ring = np.full(j_lag + 1, mu, dtype=np.float64)

        for t in range(T_tot):
            # M_a = Proba_T @ M_cur
            for ja in range(n_a):
                for k in range(n_h):
                    s = 0.0
                    for ia in range(n_a):
                        s += Proba_T[ja, ia] * M_cur[ia, k]
                    M_a[ja, k] = s

            ds_t = dS_paths[ip, t]
            z_pred = (1.0 - rho_z) * mu + rho_z * z_hat
            e_t = ds_t - z_pred
            z_hat = z_pred + K_S * e_t
            if theta_diag != 0.0:
                if j_lag == 1:
                    z_ref = z_pred
                else:
                    z_prev_j = z_ring[(t - j_lag) % (j_lag + 1)] if t >= j_lag else mu
                    z_ref = (1.0 - rho_j) * mu + rho_j * z_prev_j
                z_act = z_hat + theta_diag * (z_hat - z_ref)
                if z_act < z_lo_b:
                    z_act = z_lo_b
                elif z_act > z_hi_b:
                    z_act = z_hi_b
            else:
                z_act = z_hat
            z_ring[t % (j_lag + 1)] = z_hat

            x_t = c_cur + ds_t
            pi_guess = _interp2_surf(z_act, x_t, G_surf, z_grid, rad_grid)
            pi_star = _clear_one_period_young_nb(
                M_a, z_act, x_t, pi_guess, theta,
                z_grid, rad_grid, rp_grid, rp_hist,
                W4, Vadj3, RPstar3, menucost_rad, menu, discrete,
            )
            c_cur = x_t - pi_star
            if discrete:
                fq, fup, adp, _ = _smooth_young_push_discrete(
                    M_a, z_act, c_cur, pi_star,
                    z_grid, rad_grid, rp_grid, rp_hist,
                    W4, menucost_rad, menu, M_next,
                )
            else:
                fq, fup, adp, _ = _smooth_young_push_continuous(
                    M_a, z_act, c_cur, pi_star,
                    z_grid, rad_grid, rp_grid, rp_hist,
                    W4, Vadj3, RPstar3, M_next,
                )

            if t >= burn:
                idx = t - burn
                z_hat_out[ip, idx] = z_hat
                z_act_out[ip, idx] = z_act
                x_out[ip, idx] = x_t
                pi_out[ip, idx] = pi_star
                c_out[ip, idx] = c_cur
                freq_out[ip, idx] = fq
                abs_dp_out[ip, idx] = adp
                up_out[ip, idx] = fup

                for ia in range(n_a):
                    for k in range(n_h):
                        M_avg_all[ip, ia, k] += M_next[ia, k]
                if single_z:
                    w_cond_all[ip, 0] += 1.0
                    for ia in range(n_a):
                        for k in range(n_h):
                            M_cond_all[ip, 0, ia, k] += M_a[ia, k]
                else:
                    for iz in range(n_z):
                        u = (z_act - z_grid[iz]) / bw_z[iz]
                        if abs(u) < 4.0:
                            wt = math.exp(-0.5 * u * u)
                            w_cond_all[ip, iz] += wt
                            for ia in range(n_a):
                                for k in range(n_h):
                                    M_cond_all[ip, iz, ia, k] += wt * M_a[ia, k]

            # Swap M_cur and M_next
            for ia in range(n_a):
                for k in range(n_h):
                    M_cur[ia, k] = M_next[ia, k]

    # Aggregate across paths
    M_cond_z = np.zeros((n_z, n_a, n_h), dtype=np.float64)
    w_cond_z = np.zeros(n_z, dtype=np.float64)
    M_avg = np.zeros((n_a, n_h), dtype=np.float64)
    for ip in range(n_paths):
        for iz in range(n_z):
            w_cond_z[iz] += w_cond_all[ip, iz]
            for ia in range(n_a):
                for k in range(n_h):
                    M_cond_z[iz, ia, k] += M_cond_all[ip, iz, ia, k]
        for ia in range(n_a):
            for k in range(n_h):
                M_avg[ia, k] += M_avg_all[ip, ia, k]
    inv_tot = 1.0 / (n_paths * T_eff)
    for ia in range(n_a):
        for k in range(n_h):
            M_avg[ia, k] *= inv_tot
    for iz in range(n_z):
        if w_cond_z[iz] > 1e-12:
            inv_w = 1.0 / w_cond_z[iz]
            for ia in range(n_a):
                for k in range(n_h):
                    M_cond_z[iz, ia, k] *= inv_w

    return (
        z_hat_out, z_act_out, x_out, pi_out, c_out,
        freq_out, abs_dp_out, up_out,
        M_cond_z, w_cond_z, M_avg,
    )


@nb.njit(parallel=True, cache=True)
def _fill_tail_cond_distributions_and_anchor(
    M_cond_z: np.ndarray,     # (n_z, n_a, n_h)
    w_cond_z: np.ndarray,     # (n_z,)
    M_avg: np.ndarray,        # (n_a, n_h)
    Proba_T: np.ndarray,
    z_grid: np.ndarray,
    rad_grid: np.ndarray,
    rp_grid: np.ndarray,
    rp_hist: np.ndarray,
    G_surf: np.ndarray,
    W4: np.ndarray,
    Vadj3: np.ndarray,
    RPstar3: np.ndarray,
    menucost_rad: np.ndarray,
    menu: np.ndarray,
    discrete: bool,
    theta: float,
    c_ss_init: float,
) -> np.ndarray:
    """对尾部低权重 z_grid 行通过确定性稳态预热构造真实趋势通胀横截面分布，再并行在全部 (iz, ix) 精确出清得到 G_anchor。"""
    n_z = z_grid.shape[0]
    n_r = rad_grid.shape[0]
    n_a, n_h = M_avg.shape
    M_eff = np.empty((n_z, n_a, n_h), dtype=np.float64)

    # Step 1: Ensure every z row has an accurate pre-inflation conditional distribution M_eff[iz]
    for iz in nb.prange(n_z):
        w_sim = w_cond_z[iz]
        if w_sim >= 40.0:
            for ia in range(n_a):
                for k in range(n_h):
                    M_eff[iz, ia, k] = M_cond_z[iz, ia, k]
        else:
            # Burn 50 deterministic months at dS = z_grid[iz] to obtain true conditional cross-sectional distribution
            z_val = z_grid[iz]
            M_cur = M_avg.copy()
            M_next = np.zeros((n_a, n_h), dtype=np.float64)
            M_a = np.zeros((n_a, n_h), dtype=np.float64)
            c_cur = c_ss_init
            for _ in range(50):
                for ja in range(n_a):
                    for k in range(n_h):
                        s = 0.0
                        for ia in range(n_a):
                            s += Proba_T[ja, ia] * M_cur[ia, k]
                        M_a[ja, k] = s
                x_t = c_cur + z_val
                pi_g = _interp2_surf(z_val, x_t, G_surf, z_grid, rad_grid)
                pi_s = _clear_one_period_young_nb(
                    M_a, z_val, x_t, pi_g, theta,
                    z_grid, rad_grid, rp_grid, rp_hist,
                    W4, Vadj3, RPstar3, menucost_rad, menu, discrete,
                )
                c_cur = x_t - pi_s
                if discrete:
                    _smooth_young_push_discrete(
                        M_a, z_val, c_cur, pi_s,
                        z_grid, rad_grid, rp_grid, rp_hist,
                        W4, menucost_rad, menu, M_next,
                    )
                else:
                    _smooth_young_push_continuous(
                        M_a, z_val, c_cur, pi_s,
                        z_grid, rad_grid, rp_grid, rp_hist,
                        W4, Vadj3, RPstar3, M_next,
                    )
                for ia in range(n_a):
                    for k in range(n_h):
                        M_cur[ia, k] = M_next[ia, k]
            # Final pre-inflation M_a at steady state of z_val
            for ja in range(n_a):
                for k in range(n_h):
                    s = 0.0
                    for ia in range(n_a):
                        s += Proba_T[ja, ia] * M_cur[ia, k]
                    M_a[ja, k] = s
            alpha_sim = w_sim / 40.0 if w_sim > 0.0 else 0.0
            for ia in range(n_a):
                for k in range(n_h):
                    M_eff[iz, ia, k] = alpha_sim * M_cond_z[iz, ia, k] + (1.0 - alpha_sim) * M_a[ia, k]

    # Step 2: Solve exact nonlinear CES market clearing at EVERY (iz, ix) node in parallel
    G_anchor = np.empty((n_z, n_r), dtype=np.float64)
    for idx in nb.prange(n_z * n_r):
        iz = idx // n_r
        ix = idx - iz * n_r
        z_val = z_grid[iz]
        x_val = rad_grid[ix]
        pi_g = G_surf[iz, ix]
        G_anchor[iz, ix] = _clear_one_period_young_nb(
            M_eff[iz], z_val, x_val, pi_g, theta,
            z_grid, rad_grid, rp_grid, rp_hist,
            W4, Vadj3, RPstar3, menucost_rad, menu, discrete,
        )
    return G_anchor


def _fit_ks_surface_from_sim(
    G_anchor: np.ndarray,
    z_act_sim: np.ndarray,
    x_sim: np.ndarray,
    pi_sim: np.ndarray,
    z_grid: np.ndarray,
    rad_grid: np.ndarray,
) -> np.ndarray:
    """结合全局非线性出清锚点 G_anchor 与遍历云上的光滑残差拟合，构造全局良态且高 Den Haan R^2 的目标曲面 G_target。"""
    n_z, n_r = G_anchor.shape
    zf = z_act_sim.ravel()
    xf = x_sim.ravel()
    pf = pi_sim.ravel()
    n_obs = pf.shape[0]

    # Residuals of actual simulated clearing vs G_anchor
    anc_vals = np.empty(n_obs, dtype=np.float64)
    for i in range(n_obs):
        anc_vals[i] = _interp2_surf(float(zf[i]), float(xf[i]), G_anchor, z_grid, rad_grid)
    res = pf - anc_vals

    x_mean = float(np.mean(xf))
    x_sd = max(float(np.std(xf)), 1e-4)
    dx = (xf - x_mean) / x_sd

    if n_z == 1:
        X = np.column_stack([np.ones(n_obs), dx, dx * dx])
        reg = np.diag([1e-6, 1e-4, 1e-3])
        coef = np.linalg.solve(X.T @ X + reg, X.T @ res)
        dx_g = (rad_grid - x_mean) / x_sd
        env = np.exp(-0.5 * np.maximum(0.0, np.abs(dx_g) - 2.5) ** 2)
        corr = (coef[0] + coef[1] * dx_g + coef[2] * dx_g * dx_g) * env
        G_target = G_anchor.copy()
        G_target[0] = G_anchor[0] + corr
    else:
        z_mean = float(np.mean(zf))
        z_sd = max(float(np.std(zf)), 1e-5)
        dz = (zf - z_mean) / z_sd
        X = np.column_stack([np.ones(n_obs), dx, dz, dx * dx, dx * dz, dz * dz])
        reg = np.diag([1e-6, 1e-4, 1e-4, 1e-3, 1e-3, 1e-3])
        coef = np.linalg.solve(X.T @ X + reg, X.T @ res)
        dx_g = (rad_grid[None, :] - x_mean) / x_sd
        dz_g = (z_grid[:, None] - z_mean) / z_sd
        d_mahal = np.sqrt(dx_g * dx_g + dz_g * dz_g)
        env = np.exp(-0.5 * np.maximum(0.0, d_mahal - 2.5) ** 2)
        corr = (
            coef[0]
            + coef[1] * dx_g
            + coef[2] * dz_g
            + coef[3] * dx_g * dx_g
            + coef[4] * dx_g * dz_g
            + coef[5] * dz_g * dz_g
        ) * env
        G_target = G_anchor + corr

    # Enforce monotonicity along x (rad_grid) to prevent numerical kinks
    for iz in range(n_z):
        for ix in range(1, n_r):
            if G_target[iz, ix] < G_target[iz, ix - 1]:
                G_target[iz, ix] = G_target[iz, ix - 1]
    return np.ascontiguousarray(G_target, dtype=np.float64)


def _compute_den_haan_metrics(
    dS_paths: np.ndarray,
    z_act_sim: np.ndarray,
    x_sim: np.ndarray,
    pi_sim: np.ndarray,
    c_sim: np.ndarray,
    G_surf: np.ndarray,
    z_grid: np.ndarray,
    rad_grid: np.ndarray,
    burn: int,
) -> dict:
    """计算真正的 Den Haan (2010) 一步与多期无重置 Krusell-Smith 精度检验指标。"""
    n_paths, T_eff = pi_sim.shape
    pi_1s = np.empty_like(pi_sim)
    pi_dh = np.empty_like(pi_sim)
    c_dh = np.empty_like(c_sim)

    for ip in range(n_paths):
        c_prev_dh = float(x_sim[ip, 0] - dS_paths[ip, burn])
        for t in range(T_eff):
            za = float(z_act_sim[ip, t])
            ds_t = float(dS_paths[ip, burn + t])
            pi_1s[ip, t] = _interp2_surf(za, float(x_sim[ip, t]), G_surf, z_grid, rad_grid)
            x_dh = c_prev_dh + ds_t
            p_dh = _interp2_surf(za, x_dh, G_surf, z_grid, rad_grid)
            pi_dh[ip, t] = p_dh
            c_prev_dh = x_dh - p_dh
            c_dh[ip, t] = c_prev_dh

    e1 = (pi_sim - pi_1s).ravel()
    edh_pi = (pi_sim - pi_dh).ravel()
    edh_c = (c_sim - c_dh).ravel()
    pi_flat = pi_sim.ravel()
    c_flat = c_sim.ravel()

    var_pi = max(float(np.var(pi_flat)), 1e-16)
    var_c = max(float(np.var(c_flat)), 1e-16)
    return {
        "r2_1step_pi": float(1.0 - float(np.var(e1)) / var_pi),
        "rmse_1step_pi": float(math.sqrt(float(np.mean(e1 * e1)))),
        "max_err_1step_pi": float(np.max(np.abs(e1))),
        "den_haan_pi_r2": float(1.0 - float(np.var(edh_pi)) / var_pi),
        "den_haan_pi_rmse": float(math.sqrt(float(np.mean(edh_pi * edh_pi)))),
        "den_haan_pi_max_err": float(np.max(np.abs(edh_pi))),
        "den_haan_c_r2": float(1.0 - float(np.var(edh_c)) / var_c),
        "den_haan_c_rmse": float(math.sqrt(float(np.mean(edh_c * edh_c)))),
        "den_haan_c_max_err": float(np.max(np.abs(edh_c))),
        "act_var_c_x1e4": float(np.var(c_flat, ddof=1)) * 1e4,
        "ks_var_c_x1e4": float(np.var(c_dh.ravel(), ddof=1)) * 1e4,
    }


def _build_ergodic_q_from_sim(
    z_hat_sim: np.ndarray,
    c_sim: np.ndarray,
    M_avg_hist: np.ndarray,
    z_grid: np.ndarray,
    rad_grid: np.ndarray,
    rp_grid: np.ndarray,
    rp_hist: np.ndarray,
) -> np.ndarray:
    """由零扩散仿真轨迹构造向后兼容的 Q_dist(n_z, n_rad, n_a, n_rp)，严格保留无扩散的 (z, c) 与 (a, rp) 遍历边际。"""
    n_z, n_r = z_grid.shape[0], rad_grid.shape[0]
    n_a, n_p = M_avg_hist.shape[0], rp_grid.shape[0]
    single_z = (n_z == 1)

    # Joint (z_hat, c) histogram from continuous simulation (zero z/c diffusion)
    q_zc = np.zeros((n_z, n_r), dtype=np.float64)
    zf = z_hat_sim.ravel()
    cf = c_sim.ravel()
    n_obs = zf.shape[0]
    w_one = 1.0 / max(n_obs, 1)
    for i in range(n_obs):
        jc, wc = _bracket_nonuniform(float(cf[i]), rad_grid)
        if single_z:
            q_zc[0, jc] += w_one * (1.0 - wc)
            q_zc[0, jc + 1] += w_one * wc
        else:
            jz, wz = _bracket_nonuniform(float(zf[i]), z_grid)
            q_zc[jz, jc] += w_one * (1.0 - wz) * (1.0 - wc)
            q_zc[jz, jc + 1] += w_one * (1.0 - wz) * wc
            q_zc[jz + 1, jc] += w_one * wz * (1.0 - wc)
            q_zc[jz + 1, jc + 1] += w_one * wz * wc
    q_zc /= max(float(q_zc.sum()), 1e-16)

    # Project fine M_avg_hist(n_a, n_h) onto rp_grid(n_p)
    M_rp = np.zeros((n_a, n_p), dtype=np.float64)
    ia_all = np.repeat(np.arange(n_a, dtype=np.int64), rp_hist.shape[0])
    rp_all = np.tile(rp_hist, n_a)
    _young_split_rp(rp_all, M_avg_hist.ravel(), ia_all, rp_grid, M_rp)
    M_rp /= max(float(M_rp.sum()), 1e-16)

    return np.ascontiguousarray(q_zc[:, :, None, None] * M_rp[None, None, :, :], dtype=np.float64)


def _draw_ks_antithetic_paths(p: GE4DParams) -> np.ndarray:
    """生成均值精确归零（对偶）且样本方差精确归 1（矩匹配）的宏观冲击路径，消除有限样本方差漂移。"""
    rng = np.random.default_rng(p.ks_sim_seed)
    T_tot = p.ks_sim_burn + p.ks_sim_T
    burn = p.ks_sim_burn
    n_pairs = max(1, int(p.ks_sim_pairs))
    u_raw = rng.standard_normal((n_pairs, T_tot))
    eta_raw = rng.standard_normal((n_pairs, T_tot))
    # Moment-match effective post-burn shock draws across pairs to exact mean 0 & variance 1
    u_eff = u_raw[:, burn:]
    eta_eff = eta_raw[:, burn:]
    u_sd = max(float(np.std(u_eff)), 1e-12)
    eta_sd = max(float(np.std(eta_eff)), 1e-12)
    u_raw = (u_raw - float(np.mean(u_eff))) / u_sd
    eta_raw = (eta_raw - float(np.mean(eta_eff))) / eta_sd

    paths = np.empty((2 * n_pairs, T_tot), dtype=np.float64)
    row = 0
    for ip in range(n_pairs):
        u_eps = u_raw[ip]
        eta_eps = eta_raw[ip]
        for sign in (1.0, -1.0):
            zt = p.mu
            for t in range(T_tot):
                if p.rho_z > 0.0 and p.sigma_u > 0.0:
                    zt = (1.0 - p.rho_z) * p.mu + p.rho_z * zt + sign * p.sigma_u * u_eps[t]
                else:
                    zt = p.mu
                paths[row, t] = zt + sign * p.sigma_eta * eta_eps[t]
            row += 1
    return paths


@nb.njit(cache=True)
def _precompute_macro_transitions_anchored(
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
    c_anchor: float,
    m_cog: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """支持 Gabaix (2020) 认知贴现且锚定在真实确定性稳态 c_anchor (= c_ss_det) 的宏观转移核。"""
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
                    c_next = c_anchor + m_cog * (c_next_obj - c_anchor)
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


def solve_ge_4d_unified(
    params: GE4DParams,
    theta_diag: float = 0.0,
    m_cog: float = 1.0,
    diag_j_lag: int = 1,
    tag: str = "GE-4D",
    verbose: bool = True,
    G_init: Optional[np.ndarray] = None,
    V_init: Optional[np.ndarray] = None,
) -> GE4DSolution:
    """GE-v4 统一零扩散 4D 一般均衡求解器（RE / Diag / Cog / Diag+Cog / NS2010 退化完全共享同一内核）。"""
    t0 = time.perf_counter()
    ss = compute_steady_state(params)
    kal = solve_public_kalman(params)
    g = build_ge4d_grids(params, ss, kal)

    z_grid, rad_grid, a_grid, rp_grid = g["z_grid"], g["rad_grid"], g["a_grid"], g["rp_grid"]
    e_nodes, e_weights = g["e_nodes"], g["e_weights"]
    Proba, rPi, menucost_rad = g["Proba"], g["rPi"], g["menucost_rad"]
    Proba_T = np.ascontiguousarray(Proba.T, dtype=np.float64)
    n_z, n_rad, n_a, n_rp = z_grid.shape[0], rad_grid.shape[0], a_grid.shape[0], rp_grid.shape[0]
    menu_arr = np.asarray(params.discrete_menu, dtype=np.float64)
    is_discrete = (params.action_mode == "discrete_11")

    # Initial smooth 2D guess (or warm-start from matching shape)
    if G_init is not None and G_init.shape == (n_z, n_rad):
        G_surf = np.ascontiguousarray(G_init.copy(), dtype=np.float64)
    else:
        G_surf = (
            params.mu
            + 0.25 * (rad_grid[None, :] - ss.log_C_ss)
            + 0.45 * (z_grid[:, None] - params.mu)
        )
        G_surf = np.ascontiguousarray(G_surf, dtype=np.float64)

    if V_init is not None and V_init.shape == (n_z, n_rad, n_a, n_rp):
        V = np.ascontiguousarray(V_init.copy(), dtype=np.float64)
    else:
        V = np.broadcast_to(rPi[None, :, :, :] / (1.0 - params.beta), (n_z, n_rad, n_a, n_rp)).copy()
    V_prev = V.copy()
    W_a = np.empty_like(V)
    EV = np.empty_like(V)
    F_rp = np.broadcast_to(rp_grid[None, None, None, :], (n_z, n_rad, n_a, n_rp)).copy()
    d_pol = np.zeros((n_z, n_rad, n_a, n_rp), dtype=np.uint8)

    # Pre-draw fixed antithetic ergodic macro paths for zero-diffusion Young KS simulation
    dS_paths = _draw_ks_antithetic_paths(params)
    n_h = int(params.ks_n_rp_hist)
    rp_hist = np.ascontiguousarray(np.linspace(rp_grid[0], rp_grid[-1], n_h), dtype=np.float64)

    # Stationary a distribution via guaranteed-positive power iteration x Gaussian initial rp density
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
    assert abs(float(M_init.sum()) - 1.0) < 1e-12, f"M_init mass corrupted: {M_init.sum()}"

    bellman_res = 1.0
    max_g_err = 1.0
    w_g_err = 1.0
    G_err = np.zeros_like(G_surf)
    ks_iters = 0
    c_ss_det = ss.log_C_ss
    dh: dict = {}
    sim_freq = 0.0
    sim_abs_dp = 0.0
    z_hat_sd_ann = 0.0
    z_hat_sim = np.zeros((1, 1), dtype=np.float64)
    c_sim = np.zeros((1, 1), dtype=np.float64)
    M_avg_hist = M_init.copy()

    for ks_it in range(1, params.max_ks_iters + 1):
        ks_iters = ks_it
        # Exact deterministic steady state c_ss_det of current G_surf (fixes Cog SDF steady-state bias!)
        c_ss_det = find_det_steady_state_c(G_surf, z_grid, rad_grid, params.mu, c_ss_det)

        iz_lo, wz_arr, ir_lo, wr_arr, pi_arr, sdf_w = _precompute_macro_transitions_anchored(
            z_grid, rad_grid, e_nodes, e_weights, G_surf,
            params.mu, params.rho_z, kal.K_S, params.beta, params.gamma,
            c_ss_det, m_cog,
        )

        # 1. VFI with Howard policy improvement
        v_tol = 1e-6 * ss.FlexSSY / (1.0 - params.beta)
        for _ in range(1, 220):
            V_prev[:] = V
            _compute_continuation_4d(
                V, Proba, rp_grid, iz_lo, wz_arr, ir_lo, wr_arr, pi_arr, sdf_w, W_a, EV,
            )
            if not is_discrete:
                _bellman_max_4d_continuous(rPi, menucost_rad, EV, rp_grid, V, F_rp, d_pol)
            else:
                _bellman_max_4d_discrete(rPi, menucost_rad, EV, rp_grid, menu_arr, V, F_rp, d_pol)

            bellman_res = float(np.max(np.abs(V - V_prev)))
            if bellman_res < v_tol:
                break
            for _ in range(8):
                _compute_continuation_4d(
                    V, Proba, rp_grid, iz_lo, wz_arr, ir_lo, wr_arr, pi_arr, sdf_w, W_a, EV,
                )
                _howard_eval_4d(rPi, menucost_rad, EV, rp_grid, F_rp, d_pol, V)

        # Build parabolic subgrid policy tensors from converged EV
        W4 = np.ascontiguousarray(rPi[None, :, :, :] + EV)
        if is_discrete:
            best_k = np.argmax(W4, axis=3)
            Vadj3 = np.ascontiguousarray(np.max(W4, axis=3) - menucost_rad[None, :, None])
            RPstar3 = np.ascontiguousarray(rp_grid[best_k])
        else:
            w_max, rp_star = _parabolic_subgrid_max(W4, rp_grid)
            Vadj3 = np.ascontiguousarray(w_max - menucost_rad[None, :, None])
            RPstar3 = np.ascontiguousarray(rp_star)

        # 2. Zero-diffusion Young (2010) non-stochastic clearing simulation on exact continuous (z_hat, c)
        (
            z_hat_sim, z_act_sim, x_sim, pi_sim, c_sim,
            freq_sim, abs_dp_sim, _,
            M_cond_z, w_cond_z, M_avg_hist,
        ) = _run_young_ks_sim_batch(
            dS_paths, M_init, Proba_T,
            z_grid, rad_grid, rp_grid, rp_hist, G_surf,
            W4, Vadj3, RPstar3, menucost_rad, menu_arr, is_discrete,
            params.theta, params.mu, params.rho_z, kal.K_S,
            theta_diag, diag_j_lag, c_ss_det, params.ks_sim_burn,
        )
        M_init = M_avg_hist.copy()

        # 3. Compute exact Den Haan (2010) 1-step & multi-period diagnostics on current G_surf
        dh = _compute_den_haan_metrics(
            dS_paths, z_act_sim, x_sim, pi_sim, c_sim,
            G_surf, z_grid, rad_grid, params.ks_sim_burn,
        )
        sim_freq = float(np.mean(freq_sim))
        sim_abs_dp = float(np.mean(abs_dp_sim))
        z_hat_sd_ann = float(np.std(z_hat_sim.ravel(), ddof=1)) * 1200.0

        # 4. Global nonlinear anchor G_anchor + ergodic residual fit -> G_target
        G_anchor = _fill_tail_cond_distributions_and_anchor(
            M_cond_z, w_cond_z, M_avg_hist, Proba_T,
            z_grid, rad_grid, rp_grid, rp_hist, G_surf,
            W4, Vadj3, RPstar3, menucost_rad, menu_arr, is_discrete,
            params.theta, c_ss_det,
        )
        G_target = _fit_ks_surface_from_sim(G_anchor, z_act_sim, x_sim, pi_sim, z_grid, rad_grid)
        G_err = G_target - G_surf

        # Evaluate convergence on both ergodic core and global surface
        max_surf_diff = float(np.max(np.abs(G_err)))
        core_z = (w_cond_z >= 5.0) if n_z > 1 else np.array([True])
        core_x = np.abs(rad_grid - c_ss_det) <= 0.08
        core_mask = core_z[:, None] & core_x[None, :]
        max_surf_core = float(np.max(np.abs(G_err[core_mask]))) if np.any(core_mask) else max_surf_diff
        w_g_err = dh["rmse_1step_pi"]
        max_g_err = dh["max_err_1step_pi"]

        if verbose:
            print(
                f"  [{tag} {params.action_mode}] KS {ks_it:2d}: "
                f"1s_RMSE={dh['rmse_1step_pi']*100:.4f}%, DH_pi_R2={dh['den_haan_pi_r2']:.5f}, "
                f"DH_c_R2={dh['den_haan_c_r2']:.5f}, dG(core/all)={max_surf_core:.5f}/{max_surf_diff:.5f}, "
                f"freq={sim_freq*100:.3f}%, ActVar={dh['act_var_c_x1e4']:.4f}/KSVar={dh['ks_var_c_x1e4']:.4f}",
                flush=True,
            )

        if ks_it >= 4 and max_surf_core < params.ks_tol and max_surf_diff < max(params.ks_tol * 5.0, 3.0e-4):
            break

        G_surf = np.ascontiguousarray((1.0 - params.ks_damp) * G_surf + params.ks_damp * G_target, dtype=np.float64)

    # Recompute exact c_ss_det & endogenous 12m inflation expectation surfaces on converged G_surf
    c_ss_det = find_det_steady_state_c(G_surf, z_grid, rad_grid, params.mu, c_ss_det)
    F12_pi_surf, F12_pi_lag3_surf = compute_endogenous_pi12_surfaces(
        z_grid, rad_grid, e_nodes, e_weights, G_surf,
        params.mu, params.rho_z, kal.K_S, c_ss_det, m_cog=m_cog, horizon=12, k_lag=3,
    )
    Q_dist = _build_ergodic_q_from_sim(z_hat_sim, c_sim, M_avg_hist, z_grid, rad_grid, rp_grid, rp_hist)

    elapsed = time.perf_counter() - t0
    return GE4DSolution(
        params=params, ss=ss, kalman=kal,
        z_grid=z_grid, rad_grid=rad_grid, a_grid=a_grid, rp_grid=rp_grid,
        Proba=Proba, G_surf=G_surf, G_err=G_err, V=V, F_rp=F_rp, d_pol=d_pol,
        Q_dist=Q_dist, ks_iters=ks_iters, max_g_err=max_g_err,
        weighted_g_err=w_g_err, bellman_residual=bellman_res, solve_seconds=elapsed,
        EV=EV.copy(),
        c_ss_det=c_ss_det,
        sim_freq=sim_freq,
        sim_abs_dp=sim_abs_dp,
        z_hat_sd_ann_pct=z_hat_sd_ann,
        den_haan_pi_r2=dh.get("den_haan_pi_r2", float("nan")),
        den_haan_pi_rmse=dh.get("den_haan_pi_rmse", float("nan")),
        den_haan_pi_max_err=dh.get("den_haan_pi_max_err", float("nan")),
        den_haan_c_r2=dh.get("den_haan_c_r2", float("nan")),
        den_haan_c_max_err=dh.get("den_haan_c_max_err", float("nan")),
        ks_var_c_x1e4=dh.get("ks_var_c_x1e4", float("nan")),
        act_var_c_x1e4=dh.get("act_var_c_x1e4", float("nan")),
        F12_pi_surf=F12_pi_surf,
        F12_pi_lag3_surf=F12_pi_lag3_surf,
        f12_m_cog=m_cog,
        M_erg_hist=M_avg_hist.copy(),
    )


def solve_ge_4d(params: GE4DParams, verbose: bool = True) -> GE4DSolution:
    """求解 Model C (单部门 4 维持久趋势一般均衡 RE 模型)。默认采用 GE-v4 零扩散 Young KS 引擎。"""
    if params.ks_solver != "legacy_4d":
        return solve_ge_4d_unified(params, theta_diag=0.0, m_cog=1.0, diag_j_lag=1, tag="GE-4D", verbose=verbose)
    t0 = time.perf_counter()
    ss = compute_steady_state(params)
    kal = solve_public_kalman(params)
    g = build_ge4d_grids(params, ss, kal)

    z_grid, rad_grid, a_grid, rp_grid = g["z_grid"], g["rad_grid"], g["a_grid"], g["rp_grid"]
    e_nodes, e_weights = g["e_nodes"], g["e_weights"]
    Proba, rPi, menucost_rad = g["Proba"], g["rPi"], g["menucost_rad"]
    n_z, n_rad, n_a, n_rp = z_grid.shape[0], rad_grid.shape[0], a_grid.shape[0], rp_grid.shape[0]
    menu_arr = np.asarray(params.discrete_menu, dtype=np.float64)

    # Initial smooth 2D guess: G(x, z) = 0.25*(x - log_C_ss) + 0.5*(z - mu) + mu
    G_surf = (
        params.mu
        + 0.25 * (rad_grid[None, :] - ss.log_C_ss)
        + 0.45 * (z_grid[:, None] - params.mu)
    )
    G_surf = np.ascontiguousarray(G_surf, dtype=np.float64)

    V = np.broadcast_to(rPi[None, :, :, :] / (1.0 - params.beta), (n_z, n_rad, n_a, n_rp)).copy()
    V_prev = V.copy()
    W_a = np.empty_like(V)
    EV = np.empty_like(V)
    F_rp = np.broadcast_to(rp_grid[None, None, None, :], (n_z, n_rad, n_a, n_rp)).copy()
    d_pol = np.zeros((n_z, n_rad, n_a, n_rp), dtype=np.uint8)

    Q_dist = np.full((n_z, n_rad, n_a, n_rp), 1.0 / (n_z * n_rad * n_a * n_rp), dtype=np.float64)
    Q_f = np.empty_like(Q_dist)
    Q_a = np.empty_like(Q_dist)
    Q_preG = np.empty_like(Q_dist)
    Q_tmp = np.empty_like(Q_dist)

    bellman_res = 1.0
    max_g_err = 1.0
    w_g_err = 1.0
    G_err = np.zeros_like(G_surf)
    ks_iters = 0

    for ks_it in range(1, params.max_ks_iters + 1):
        ks_iters = ks_it
        iz_lo, wz_arr, ir_lo, wr_arr, pi_arr, sdf_w = _precompute_macro_transitions(
            z_grid, rad_grid, e_nodes, e_weights, G_surf,
            params.mu, params.rho_z, kal.K_S, params.beta, params.gamma,
        )

        # 1. VFI with Howard policy improvement
        v_tol = 1e-6 * ss.FlexSSY / (1.0 - params.beta)
        for v_it in range(1, 200):
            V_prev[:] = V
            _compute_continuation_4d(
                V, Proba, rp_grid, iz_lo, wz_arr, ir_lo, wr_arr, pi_arr, sdf_w, W_a, EV,
            )
            if params.action_mode == "continuous":
                _bellman_max_4d_continuous(rPi, menucost_rad, EV, rp_grid, V, F_rp, d_pol)
            elif params.action_mode == "discrete_11":
                _bellman_max_4d_discrete(rPi, menucost_rad, EV, rp_grid, menu_arr, V, F_rp, d_pol)
            else:
                raise ValueError(f"Unknown action_mode: {params.action_mode}")

            bellman_res = float(np.max(np.abs(V - V_prev)))
            if bellman_res < v_tol:
                break
            # Howard acceleration steps (8 evaluations per max step)
            for _ in range(8):
                _compute_continuation_4d(
                    V, Proba, rp_grid, iz_lo, wz_arr, ir_lo, wr_arr, pi_arr, sdf_w, W_a, EV,
                )
                _howard_eval_4d(rPi, menucost_rad, EV, rp_grid, F_rp, d_pol, V)

        # 2. Stationary distribution via Young (2010) non-stochastic histogram
        q_tol = 1e-9
        for _ in range(600):
            sup_q = _stadist_4d_step(
                Q_dist, F_rp, Proba, z_grid, rad_grid, rp_grid,
                e_nodes, e_weights, G_surf, params.mu, params.rho_z, kal.K_S,
                Q_f, Q_a, Q_preG, Q_tmp,
            )
            Q_dist, Q_tmp = Q_tmp, Q_dist
            if sup_q < q_tol:
                break

        # 3. Compute 2D equilibrium residual and damped update
        G_err, w_mass = _compute_g_error_2d(Q_preG, F_rp, G_surf, rad_grid, rp_grid, params.theta)
        valid_mask = w_mass > 1e-4
        max_g_err = float(np.max(np.abs(G_err[valid_mask]))) if np.any(valid_mask) else 0.0
        w_g_err = float(np.sum(w_mass * np.abs(G_err)))

        if verbose:
            q_c = Q_dist.sum(axis=(0, 2, 3))
            vc = float(np.sum(q_c * (rad_grid - float(np.sum(q_c * rad_grid))) ** 2)) * 1e4
            fa = float(np.sum(Q_dist * d_pol))
            print(f"  [GE-4D {params.action_mode}] KS iter {ks_it:2d}: "
                  f"w|G_err|={w_g_err:.6f}, max|G_err|={max_g_err:.6f}, "
                  f"freq={fa*100:.2f}%, VarQ={vc:.4f}e-4", flush=True)

        if w_g_err < params.ks_tol and max_g_err < 4.0 * params.ks_tol:
            break

        G_target = G_surf + G_err
        G_target = _extrapolate_zero_mass_2d(G_target, w_mass, rad_grid, z_grid)
        G_surf = (1.0 - params.ks_damp) * G_surf + params.ks_damp * G_target

    elapsed = time.perf_counter() - t0
    return GE4DSolution(
        params=params, ss=ss, kalman=kal,
        z_grid=z_grid, rad_grid=rad_grid, a_grid=a_grid, rp_grid=rp_grid,
        Proba=Proba, G_surf=G_surf, G_err=G_err, V=V, F_rp=F_rp, d_pol=d_pol,
        Q_dist=Q_dist, ks_iters=ks_iters, max_g_err=max_g_err,
        weighted_g_err=w_g_err, bellman_residual=bellman_res, solve_seconds=elapsed,
        EV=EV.copy(),
    )


# =============================================================================
# 政策评估：按价值函数比较是否调价（修正旧版对不连续 F_rp 做 16 角点线性混算的错误）
# =============================================================================


def build_policy_tensors(sol: GE4DSolution) -> dict:
    """由最终延续价值 EV 构造仿真所需的政策张量，结果缓存在 sol 上。

    W4[z, c, a, rp]   = rPi + EV           （不调价价值，rp 为调价前相对价格）
    Vadj3[z, c, a]    = max_rp W4 - menucost（调价价值；连续模式采用 3 点抛物线亚网格极值）
    RPstar3[z, c, a]  = argmax_rp W4        （光滑连续重置价，消除 grid snapping）
    """
    cached = getattr(sol, "_policy_tensors", None)
    if cached is not None:
        return cached
    if sol.EV is None:
        raise ValueError("GE4DSolution.EV is missing; re-solve with the current solve_ge_4d().")
    p = sol.params
    g = build_ge4d_grids(p, sol.ss, sol.kalman)
    W4 = np.ascontiguousarray(g["rPi"][None, :, :, :] + sol.EV)
    is_discrete = p.action_mode == "discrete_11"
    if is_discrete:
        best_k = np.argmax(W4, axis=3)
        w_max = np.max(W4, axis=3)
        rp_star = sol.rp_grid[best_k]
    else:
        w_max, rp_star = _parabolic_subgrid_max(W4, sol.rp_grid)
    out = {
        "W4": W4,
        "Vadj3": np.ascontiguousarray(w_max - g["menucost_rad"][None, :, None]),
        "RPstar3": np.ascontiguousarray(rp_star),
        "menucost_rad": np.ascontiguousarray(g["menucost_rad"]),
        "menu": np.asarray(p.discrete_menu, dtype=np.float64),
        "discrete": is_discrete,
    }
    sol._policy_tensors = out
    return out


@nb.njit(cache=True)
def _interp_w4(jz, wz, jr, wr, ja, wa, rp, rp_grid, W4, single_z):
    jp, wp = _bracket_nonuniform(rp, rp_grid)
    acc = 0.0
    nz = 1 if single_z else 2
    for dz in range(nz):
        tz = 1.0 if single_z else (wz if dz == 1 else 1.0 - wz)
        for dr in range(2):
            tr = wr if dr == 1 else 1.0 - wr
            for da in range(2):
                ta = wa if da == 1 else 1.0 - wa
                acc += tz * tr * ta * (
                    (1.0 - wp) * W4[jz + dz, jr + dr, ja + da, jp]
                    + wp * W4[jz + dz, jr + dr, ja + da, jp + 1]
                )
    return acc


@nb.njit(cache=True)
def _interp_3d(jz, wz, jr, wr, ja, wa, T3, single_z):
    acc = 0.0
    nz = 1 if single_z else 2
    for dz in range(nz):
        tz = 1.0 if single_z else (wz if dz == 1 else 1.0 - wz)
        for dr in range(2):
            tr = wr if dr == 1 else 1.0 - wr
            acc += tz * tr * ((1.0 - wa) * T3[jz + dz, jr + dr, ja] + wa * T3[jz + dz, jr + dr, ja + 1])
    return acc


@nb.njit(cache=True)
def _eval_re4d_policy_value(
    z_hat: float,
    c_val: float,
    a_vec: np.ndarray,
    rp_pre: np.ndarray,
    z_grid: np.ndarray,
    rad_grid: np.ndarray,
    a_grid: np.ndarray,
    rp_grid: np.ndarray,
    W4: np.ndarray,
    Vadj3: np.ndarray,
    RPstar3: np.ndarray,
    menucost_rad: np.ndarray,
    menu: np.ndarray,
    discrete: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """给定宏观状态 (z_hat, c) 与企业 (a_i, rp_pre_i)，按价值比较返回 (rp_new, adjusted)。

    连续菜单：调价价值 Vadj 与不调价价值 W4(rp_pre) 比较，调价则重置到 RPstar(z, c, a)。
    11 档离散菜单：逐档比较 W4(rp_pre + dp) - menucost，结果只可能落在合法档位上。
    """
    n = a_vec.shape[0]
    rp_out = np.empty(n, dtype=np.float64)
    adj_out = np.empty(n, dtype=np.uint8)
    single_z = z_grid.shape[0] == 1
    jz, wz = _bracket_nonuniform(z_hat, z_grid)
    jr, wr = _bracket_nonuniform(c_val, rad_grid)
    mc = (1.0 - wr) * menucost_rad[jr] + wr * menucost_rad[jr + 1]
    lo = rp_grid[0]
    hi = rp_grid[rp_grid.shape[0] - 1]
    for i in range(n):
        ja, wa = _bracket_nonuniform(a_vec[i], a_grid)
        v_stay = _interp_w4(jz, wz, jr, wr, ja, wa, rp_pre[i], rp_grid, W4, single_z)
        if discrete:
            best_v = v_stay
            best_rp = rp_pre[i]
            best_d = 0
            for im in range(menu.shape[0]):
                dp = menu[im]
                if abs(dp) < 1e-12:
                    continue
                rc = rp_pre[i] + dp
                if rc < lo:
                    rc = lo
                elif rc > hi:
                    rc = hi
                v = _interp_w4(jz, wz, jr, wr, ja, wa, rc, rp_grid, W4, single_z) - mc
                if v > best_v:
                    best_v = v
                    best_rp = rc
                    best_d = 1
            rp_out[i] = best_rp
            adj_out[i] = best_d
        else:
            v_adj = _interp_3d(jz, wz, jr, wr, ja, wa, Vadj3, single_z)
            if v_adj > v_stay:
                rp_out[i] = _interp_3d(jz, wz, jr, wr, ja, wa, RPstar3, single_z)
                adj_out[i] = 1
            else:
                rp_out[i] = rp_pre[i]
                adj_out[i] = 0
    return rp_out, adj_out


def make_re_policy_fn(sol: GE4DSolution) -> Callable:
    pol = build_policy_tensors(sol)

    def policy_fn(z_hat: float, c_eff: float, a_vec: np.ndarray, rp_pre: np.ndarray):
        return _eval_re4d_policy_value(
            z_hat, c_eff, a_vec, rp_pre,
            sol.z_grid, sol.rad_grid, sol.a_grid, sol.rp_grid,
            pol["W4"], pol["Vadj3"], pol["RPstar3"], pol["menucost_rad"],
            pol["menu"], pol["discrete"],
        )

    return policy_fn


def _solve_period_clearing(residual: Callable, pi_guess: float) -> float:
    """逐期一维求根：寻找使 CES 价格指数自洽的当期通胀 pi_t。"""
    lo = pi_guess - 0.05
    hi = pi_guess + 0.05
    f_lo = residual(lo)
    f_hi = residual(hi)
    expand = 0
    while f_lo * f_hi > 0.0 and expand < 8:
        lo -= 0.06
        hi += 0.06
        f_lo = residual(lo)
        f_hi = residual(hi)
        expand += 1
    if f_lo * f_hi <= 0.0:
        return float(brentq(residual, lo, hi, xtol=1e-7, maxiter=80))
    return pi_guess


def simulate_ge_4d_clearing(
    sol: GE4DSolution,
    dS_path: np.ndarray,
    common_cost_path: Optional[np.ndarray] = None,
    n_firms: int = 3000,
    seed: int = 42,
    policy_fn: Optional[Callable] = None,
) -> dict:
    """
    逐期一维市场出清一般均衡面板仿真引擎（RE 与未来 AI 策略通用接口）。
    在每一期 t 精确求解 CES 价格指数出清方程：
        (1/N) sum_i exp((1 - theta) * (log p_{it} - log P_t)) = 1
    common_cost_path[t]: 初始投入/关税成本楔子 tau_t，进入边际成本 (C_t * exp(tau_t))^(1-sm) / A_t。
    企业政策在有效状态 c_eff = log(S_t/P_t) + tau_t 上评估（gamma=1, psi=0 下对意外永久冲击近似成立，
    毛产出比 Y/C 的偏移带来约 3% 量级的二阶误差）。
    初始名义价格全部为 0，调用方须丢弃足够长的预热期。
    """
    p = sol.params
    kal = sol.kalman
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
    log_S = sol.ss.log_C_ss
    z_hat = p.mu

    keys = ("c", "pi", "log_P", "z_hat", "freq", "frac_up", "mean_abs_dp", "mean_dp_nz", "off_menu_frac")
    hist = {k: np.empty(T, dtype=np.float64) for k in keys}
    menu = np.asarray(p.discrete_menu, dtype=np.float64)

    for t in range(T):
        a_i = p.rho_a * a_i + p.sigma_nu * rng.standard_normal(n_firms)
        tau_t = float(common_cost_path[t])
        ds_t = float(dS_path[t])
        log_S += ds_t

        z_pred = (1.0 - p.rho_z) * p.mu + p.rho_z * z_hat
        z_hat = z_pred + kal.K_S * (ds_t - z_pred)

        x_eff = log_S - log_P + tau_t
        pi_guess = float(_interp2_surf(z_hat, x_eff, sol.G_surf, sol.z_grid, sol.rad_grid))

        def price_residual(pi_cand: float) -> float:
            log_P_cand = log_P + pi_cand
            rp_new, _ = policy_fn(z_hat, (log_S - log_P_cand) + tau_t, a_i, log_p_i - log_P_cand)
            agg = float(np.mean(np.exp((1.0 - p.theta) * rp_new)))
            return math.log(max(agg, 1e-300)) / (1.0 - p.theta)

        pi_star = _solve_period_clearing(price_residual, pi_guess)
        log_P_new = log_P + pi_star
        c_t = log_S - log_P_new
        rp_pre = log_p_i - log_P_new
        rp_new, adj = policy_fn(z_hat, c_t + tau_t, a_i, rp_pre)

        log_p_new = log_P_new + rp_new
        dp = log_p_new - log_p_i
        log_p_i = log_p_new
        log_P = log_P_new

        adj_mask = adj == 1
        hist["c"][t] = c_t
        hist["pi"][t] = pi_star
        hist["log_P"][t] = log_P
        hist["z_hat"][t] = z_hat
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
    return hist


def simulate_ge_4d_young_path(
    sol: GE4DSolution,
    dS_path: np.ndarray,
    common_cost_path: Optional[np.ndarray] = None,
    n_burn: int = 240,
    policy_fn: Optional[Callable] = None,
    n_rp_hist: int = 641,
) -> dict:
    """无蒙特卡洛噪声的确定性宏观路径一般均衡（独立加密 Young 细网格 n_rp_hist=641 + 连续子格阈值切分）。

    先以 dS_t = mu 运行 n_burn 期收敛到确定性稳态，再沿给定 dS_path / common_cost_path 逐期出清。
    """
    p = sol.params
    kal = sol.kalman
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
    log_S = sol.ss.log_C_ss
    z_hat = p.mu
    T_full = n_burn + T
    keys = ("c", "pi", "log_P", "z_hat", "freq", "frac_up", "mean_abs_dp", "mean_dp_nz")
    hist = {k: np.empty(T_full, dtype=np.float64) for k in keys}

    for t in range(T_full):
        M_a = np.ascontiguousarray(PT @ M)
        ds_t = float(full_ds[t])
        tau_t = float(full_tau[t])
        log_S += ds_t
        z_pred = (1.0 - p.rho_z) * p.mu + p.rho_z * z_hat
        z_hat = z_pred + kal.K_S * (ds_t - z_pred)

        x_eff = log_S - log_P + tau_t
        pi_guess = float(_interp2_surf(z_hat, x_eff, sol.G_surf, sol.z_grid, sol.rad_grid))

        if use_smooth_cont:
            assert pol is not None

            def price_residual(pi_cand: float) -> float:
                return _smooth_young_eval_continuous(
                    M_a, z_hat, (log_S - log_P - pi_cand) + tau_t, pi_cand, p.theta,
                    sol.z_grid, sol.rad_grid, rp_grid, rp_hist,
                    pol["W4"], pol["Vadj3"], pol["RPstar3"],
                )

            pi_star = _solve_period_clearing(price_residual, pi_guess)
            log_P += pi_star
            c_t = log_S - log_P
            freq, frac_up, mean_abs_dp, mean_dp_nz = _smooth_young_push_continuous(
                M_a, z_hat, c_t + tau_t, pi_star,
                sol.z_grid, sol.rad_grid, rp_grid, rp_hist,
                pol["W4"], pol["Vadj3"], pol["RPstar3"], M_next,
            )
            M, M_next = M_next, M
            hist["c"][t] = c_t
            hist["pi"][t] = pi_star
            hist["log_P"][t] = log_P
            hist["z_hat"][t] = z_hat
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
                rp_new, _ = policy_fn(z_hat, (log_S - log_P - pi_cand) + tau_t, a_m, rp0 - pi_cand)
                agg = float(np.dot(w, np.exp((1.0 - p.theta) * rp_new)))
                return math.log(max(agg, 1e-300)) / (1.0 - p.theta)

            pi_star = _solve_period_clearing(price_residual, pi_guess)
            log_P += pi_star
            c_t = log_S - log_P
            rp_pre = rp0 - pi_star
            rp_new, adj = policy_fn(z_hat, c_t + tau_t, a_m, rp_pre)

            M = np.zeros((n_a, n_h), dtype=np.float64)
            _young_split_rp(rp_new, w, ia_m, rp_hist, M)

            adj_w = w * (adj == 1)
            freq = float(adj_w.sum())
            dp = rp_new - rp_pre
            hist["c"][t] = c_t
            hist["pi"][t] = pi_star
            hist["log_P"][t] = log_P
            hist["z_hat"][t] = z_hat
            hist["freq"][t] = freq
            if freq > 1e-12:
                hist["frac_up"][t] = float(np.sum(adj_w * (dp > 0.0))) / freq
                hist["mean_abs_dp"][t] = float(np.sum(adj_w * np.abs(dp))) / freq
                hist["mean_dp_nz"][t] = float(np.sum(adj_w * dp)) / freq
            else:
                hist["frac_up"][t] = 0.5
                hist["mean_abs_dp"][t] = 0.0
                hist["mean_dp_nz"][t] = 0.0

    out = {k: v[n_burn:].copy() for k, v in hist.items()}
    out["log_P"] = out["log_P"] - hist["log_P"][n_burn - 1] if n_burn > 0 else out["log_P"]
    out["burn_c_drift"] = float(abs(hist["c"][n_burn - 1] - hist["c"][n_burn - 2])) if n_burn > 1 else float("nan")
    out["c_ss_det"] = float(hist["c"][n_burn - 1]) if n_burn > 0 else float("nan")
    return out


@nb.njit(cache=True)
def _parabolic_subgrid_max_2d(W2: np.ndarray, rp_grid: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """2D (n_a, n_rp) 版本的非均匀 3 点抛物线亚网格求极值（供 MIT 精确过渡路径后向归纳使用）。"""
    n_a, n_rp = W2.shape
    w_max = np.empty(n_a, dtype=np.float64)
    rp_star = np.empty(n_a, dtype=np.float64)
    for ia in range(n_a):
        best_k = 0
        best_v = W2[ia, 0]
        for k in range(1, n_rp):
            v = W2[ia, k]
            if v > best_v:
                best_v = v
                best_k = k
        if best_k <= 0 or best_k >= n_rp - 1:
            w_max[ia] = best_v
            rp_star[ia] = rp_grid[best_k]
        else:
            x0, x1, x2 = rp_grid[best_k - 1], rp_grid[best_k], rp_grid[best_k + 1]
            y0, y1, y2 = W2[ia, best_k - 1], best_v, W2[ia, best_k + 1]
            u0, u2 = x0 - x1, x2 - x1
            dy0, dy2 = y0 - y1, y2 - y1
            denom = u0 * u2 * (u0 - u2)
            if abs(denom) > 1e-24:
                a_q = (dy0 * u2 - dy2 * u0) / denom
                b_q = (dy2 * u0 * u0 - dy0 * u2 * u2) / denom
                if a_q < -1e-18:
                    u_star = -0.5 * b_q / a_q
                    if u_star < u0:
                        u_star = u0
                    elif u_star > u2:
                        u_star = u2
                    val_star = y1 + b_q * u_star + a_q * u_star * u_star
                    if val_star >= y1:
                        w_max[ia] = val_star
                        rp_star[ia] = x1 + u_star
                    else:
                        w_max[ia] = y1
                        rp_star[ia] = x1
                else:
                    w_max[ia] = y1
                    rp_star[ia] = x1
            else:
                w_max[ia] = y1
                rp_star[ia] = x1
    return w_max, rp_star


@nb.njit(cache=True)
def _mit_bellman_step_2d(
    V_perc: np.ndarray,       # (n_a, n_rp)
    Proba: np.ndarray,        # (n_a, n_a)
    rp_grid: np.ndarray,      # (n_rp,)
    rPi_t: np.ndarray,        # (n_a, n_rp)
    mcst_norm: float,
    beta: float,
    pi_perc: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """单期归一化 2D 贝尔曼后向步（返回 V_cur, W_cur, Vadj_cur, RPstar_cur, EV_cur）。"""
    n_a, n_rp = V_perc.shape
    W_a = np.empty((n_a, n_rp), dtype=np.float64)
    for ia in range(n_a):
        for irp in range(n_rp):
            s = 0.0
            for ja in range(n_a):
                s += Proba[ia, ja] * V_perc[ja, irp]
            W_a[ia, irp] = s

    EV_cur = np.empty((n_a, n_rp), dtype=np.float64)
    W_cur = np.empty((n_a, n_rp), dtype=np.float64)
    for ia in range(n_a):
        for irp in range(n_rp):
            jp, wp = _bracket_nonuniform(rp_grid[irp] - pi_perc, rp_grid)
            ev = beta * ((1.0 - wp) * W_a[ia, jp] + wp * W_a[ia, jp + 1])
            EV_cur[ia, irp] = ev
            W_cur[ia, irp] = rPi_t[ia, irp] + ev

    w_max, rp_star = _parabolic_subgrid_max_2d(W_cur, rp_grid)
    Vadj = w_max - mcst_norm
    V_cur = np.empty((n_a, n_rp), dtype=np.float64)
    for ia in range(n_a):
        va = Vadj[ia]
        for irp in range(n_rp):
            vs = W_cur[ia, irp]
            V_cur[ia, irp] = va if va > vs else vs
    return V_cur, W_cur, Vadj, rp_star, EV_cur


@nb.njit(cache=True)
def _mit_build_W_live_nb(
    c_eff: float,
    EV2: np.ndarray,
    exp_1m: np.ndarray,
    exp_m: np.ndarray,
    exp_ma: np.ndarray,
    rp_grid: np.ndarray,
    mcst_norm: float,
    sm: float,
    psi: float,
    gamma: float,
    log_L_ss: float,
    log_C_ss: float,
    log_M_ss: float,
    kappa: float,
    omega: float,
    p1: float,
    p2: float,
    p3: float,
    p4: float,
    p5: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """给定候选有效需求 c_eff = x_eff - pi_cand 与已知延续价值 EV2，即时构建精确归一化 W2, Vadj1, RPstar1。"""
    if sm > 0.0:
        l_val = log_L_ss + (p3 + p2 * p4) / (p5 - p1 * p4) * (c_eff - log_C_ss)
        m_val = log_M_ss + p1 * (l_val - log_L_ss) + p2 * (c_eff - log_C_ss)
        y_over_c = 1.0 + math.exp(m_val - c_eff)
    else:
        l_val = log_L_ss + (c_eff - log_C_ss)
        y_over_c = 1.0
    mc_mac = (
        kappa
        * (omega ** (1.0 - sm))
        * (math.exp(l_val) ** (psi * (1.0 - sm)))
        * (math.exp(c_eff) ** (gamma * (1.0 - sm)))
    )
    n_a, n_rp = EV2.shape
    W2 = np.empty((n_a, n_rp), dtype=np.float64)
    for ia in range(n_a):
        mc_a = mc_mac * exp_ma[ia]
        for irp in range(n_rp):
            W2[ia, irp] = y_over_c * (exp_1m[irp] - mc_a * exp_m[irp]) + EV2[ia, irp]
    w_max, rp_star = _parabolic_subgrid_max_2d(W2, rp_grid)
    Vadj1 = w_max - mcst_norm
    return W2, Vadj1, rp_star


@nb.njit(cache=True)
def _mit_eval_live_2d(
    M_a: np.ndarray,
    x_eff: float,
    pi_c: float,
    theta: float,
    rp_grid: np.ndarray,
    rp_hist: np.ndarray,
    EV2: np.ndarray,
    exp_1m: np.ndarray,
    exp_m: np.ndarray,
    exp_ma: np.ndarray,
    mcst_norm: float,
    sm: float,
    psi: float,
    gamma: float,
    log_L_ss: float,
    log_C_ss: float,
    log_M_ss: float,
    kappa: float,
    omega: float,
    p1: float,
    p2: float,
    p3: float,
    p4: float,
    p5: float,
) -> float:
    W_c, Va_c, RPs_c = _mit_build_W_live_nb(
        x_eff - pi_c, EV2, exp_1m, exp_m, exp_ma, rp_grid, mcst_norm,
        sm, psi, gamma, log_L_ss, log_C_ss, log_M_ss, kappa, omega, p1, p2, p3, p4, p5,
    )
    return _mit_young_eval_2d(M_a, pi_c, theta, rp_grid, rp_hist, W_c, Va_c, RPs_c)


@nb.njit(cache=True)
def _mit_clear_live_2d(
    M_a: np.ndarray,
    x_eff: float,
    pi_guess: float,
    theta: float,
    rp_grid: np.ndarray,
    rp_hist: np.ndarray,
    EV2: np.ndarray,
    exp_1m: np.ndarray,
    exp_m: np.ndarray,
    exp_ma: np.ndarray,
    mcst_norm: float,
    sm: float,
    psi: float,
    gamma: float,
    log_L_ss: float,
    log_C_ss: float,
    log_M_ss: float,
    kappa: float,
    omega: float,
    p1: float,
    p2: float,
    p3: float,
    p4: float,
    p5: float,
) -> Tuple[float, float, np.ndarray, np.ndarray, np.ndarray]:
    """实时联动 c_eff = x_eff - pi_cand 的稳健 MIT 市场出清求根。

    在大正冲击 + sm=0.70 强战略互补下，f(pi) 在远离真根处可能出现 100% 集体调价导致的
    多根 S 形回弹；此处从 pi_guess 出发以细步长 (0.004) 向两侧扫描，锁定距离 pi_guess
    最近的 Walrasian 稳定下穿根 (f(a) >= 0 >= f(b))，彻底杜绝跨过谷底跳入 +25% 伪分支。
    """
    f0 = _mit_eval_live_2d(
        M_a, x_eff, pi_guess, theta, rp_grid, rp_hist, EV2, exp_1m, exp_m, exp_ma, mcst_norm,
        sm, psi, gamma, log_L_ss, log_C_ss, log_M_ss, kappa, omega, p1, p2, p3, p4, p5,
    )
    found = False
    a = pi_guess
    b = pi_guess
    fa = f0
    fb = f0

    if abs(f0) < 1e-10:
        found = True
    else:
        # Walk in the Walrasian stable direction first (f0 > 0 => increase pi; f0 < 0 => decrease pi)
        step = 0.004
        direction = 1.0 if f0 > 0.0 else -1.0
        p_prev = pi_guess
        f_prev = f0
        for k in range(1, 80):
            p_cur = pi_guess + direction * k * step
            f_cur = _mit_eval_live_2d(
                M_a, x_eff, p_cur, theta, rp_grid, rp_hist, EV2, exp_1m, exp_m, exp_ma, mcst_norm,
                sm, psi, gamma, log_L_ss, log_C_ss, log_M_ss, kappa, omega, p1, p2, p3, p4, p5,
            )
            if f_prev * f_cur <= 0.0:
                if p_prev < p_cur:
                    a, b, fa, fb = p_prev, p_cur, f_prev, f_cur
                else:
                    a, b, fa, fb = p_cur, p_prev, f_cur, f_prev
                found = True
                break
            p_prev = p_cur
            f_prev = f_cur

        # Fallback: scan opposite direction if needed
        if not found:
            p_prev = pi_guess
            f_prev = f0
            for k in range(1, 80):
                p_cur = pi_guess - direction * k * step
                f_cur = _mit_eval_live_2d(
                    M_a, x_eff, p_cur, theta, rp_grid, rp_hist, EV2, exp_1m, exp_m, exp_ma, mcst_norm,
                    sm, psi, gamma, log_L_ss, log_C_ss, log_M_ss, kappa, omega, p1, p2, p3, p4, p5,
                )
                if f_prev * f_cur <= 0.0:
                    if p_prev < p_cur:
                        a, b, fa, fb = p_prev, p_cur, f_prev, f_cur
                    else:
                        a, b, fa, fb = p_cur, p_prev, f_cur, f_prev
                    found = True
                    break
                p_prev = p_cur
                f_prev = f_cur

    pi_star = pi_guess
    if found and abs(b - a) > 0.0:
        for it in range(55):
            if abs(b - a) < 1e-10:
                break
            mid = 0.5 * (a + b)
            if it % 3 != 2 and abs(fb - fa) > 1e-15:
                sec = b - fb * (b - a) / (fb - fa)
                pad = 0.05 * (b - a)
                c = sec if (sec > a + pad and sec < b - pad) else mid
            else:
                c = mid
            fc = _mit_eval_live_2d(
                M_a, x_eff, c, theta, rp_grid, rp_hist, EV2, exp_1m, exp_m, exp_ma, mcst_norm,
                sm, psi, gamma, log_L_ss, log_C_ss, log_M_ss, kappa, omega, p1, p2, p3, p4, p5,
            )
            if abs(fc) < 1e-10:
                a = b = c
                break
            if fa * fc <= 0.0:
                b, fb = c, fc
            else:
                a, fa = c, fc
        pi_star = 0.5 * (a + b)

    W_s, Va_s, RPs_s = _mit_build_W_live_nb(
        x_eff - pi_star, EV2, exp_1m, exp_m, exp_ma, rp_grid, mcst_norm,
        sm, psi, gamma, log_L_ss, log_C_ss, log_M_ss, kappa, omega, p1, p2, p3, p4, p5,
    )
    res_s = _mit_young_eval_2d(M_a, pi_star, theta, rp_grid, rp_hist, W_s, Va_s, RPs_s)
    return pi_star, res_s, W_s, Va_s, RPs_s


@nb.njit(cache=True)
def _mit_young_eval_2d(
    M_a: np.ndarray,          # (n_a, n_h)
    pi_cand: float,
    theta: float,
    rp_grid: np.ndarray,
    rp_hist: np.ndarray,
    W2: np.ndarray,           # (n_a, n_rp)
    Vadj1: np.ndarray,        # (n_a,)
    RPstar1: np.ndarray,      # (n_a,)
) -> float:
    n_a, n_h = M_a.shape
    diff_row = np.empty(n_h, dtype=np.float64)
    rp_pre_row = np.empty(n_h, dtype=np.float64)
    for k in range(n_h):
        rp_pre_row[k] = rp_hist[k] - pi_cand

    agg = 0.0
    for ia in range(n_a):
        v_adj = Vadj1[ia]
        exp_star = math.exp((1.0 - theta) * RPstar1[ia])
        for k in range(n_h):
            jp, wp = _bracket_nonuniform(rp_pre_row[k], rp_grid)
            v_stay = (1.0 - wp) * W2[ia, jp] + wp * W2[ia, jp + 1]
            diff_row[k] = v_adj - v_stay
        for k in range(n_h):
            w_cell = M_a[ia, k]
            if w_cell <= 1e-16:
                continue
            d_mid = diff_row[k]
            d_l = 0.5 * (diff_row[k - 1] + d_mid) if k > 0 else d_mid
            d_r = 0.5 * (d_mid + diff_row[k + 1]) if k < n_h - 1 else d_mid
            p_adj = 0.5 * _half_cell_pos_frac(d_l, d_mid) + 0.5 * _half_cell_pos_frac(d_mid, d_r)
            agg += w_cell * (p_adj * exp_star + (1.0 - p_adj) * math.exp((1.0 - theta) * rp_pre_row[k]))
    return math.log(max(agg, 1e-300)) / (1.0 - theta)


@nb.njit(cache=True)
def _mit_young_clear_2d(
    M_a: np.ndarray,
    pi_guess: float,
    theta: float,
    rp_grid: np.ndarray,
    rp_hist: np.ndarray,
    W2: np.ndarray,
    Vadj1: np.ndarray,
    RPstar1: np.ndarray,
) -> float:
    lo = pi_guess - 0.04
    hi = pi_guess + 0.04
    fa = _mit_young_eval_2d(M_a, lo, theta, rp_grid, rp_hist, W2, Vadj1, RPstar1)
    fb = _mit_young_eval_2d(M_a, hi, theta, rp_grid, rp_hist, W2, Vadj1, RPstar1)
    ex = 0
    while fa * fb > 0.0 and ex < 10:
        lo -= 0.06
        hi += 0.06
        fa = _mit_young_eval_2d(M_a, lo, theta, rp_grid, rp_hist, W2, Vadj1, RPstar1)
        fb = _mit_young_eval_2d(M_a, hi, theta, rp_grid, rp_hist, W2, Vadj1, RPstar1)
        ex += 1
    if fa * fb > 0.0:
        return pi_guess
    a, b = lo, hi
    for it in range(50):
        if abs(b - a) < 1e-9:
            break
        mid = 0.5 * (a + b)
        if it % 3 != 2 and abs(fb - fa) > 1e-15:
            sec = b - fb * (b - a) / (fb - fa)
            pad = 0.05 * (b - a)
            c = sec if (sec > a + pad and sec < b - pad) else mid
        else:
            c = mid
        fc = _mit_young_eval_2d(M_a, c, theta, rp_grid, rp_hist, W2, Vadj1, RPstar1)
        if abs(fc) < 1e-10:
            return c
        if fa * fc <= 0.0:
            b, fb = c, fc
        else:
            a, fa = c, fc
    return 0.5 * (a + b)


@nb.njit(cache=True)
def _mit_young_push_2d(
    M_a: np.ndarray,
    pi_star: float,
    rp_grid: np.ndarray,
    rp_hist: np.ndarray,
    W2: np.ndarray,
    Vadj1: np.ndarray,
    RPstar1: np.ndarray,
    M_out: np.ndarray,
) -> Tuple[float, float, float]:
    n_a, n_h = M_a.shape
    M_out[:, :] = 0.0
    diff_row = np.empty(n_h, dtype=np.float64)
    rp_pre_row = np.empty(n_h, dtype=np.float64)
    for k in range(n_h):
        rp_pre_row[k] = rp_hist[k] - pi_star
    rp_min, rp_max = rp_hist[0], rp_hist[n_h - 1]
    inv_step = (n_h - 1) / (rp_max - rp_min)

    freq = 0.0
    up_w = 0.0
    abs_dp_w = 0.0
    for ia in range(n_a):
        v_adj = Vadj1[ia]
        rp_star = RPstar1[ia]
        pos_s = (rp_star - rp_min) * inv_step
        if pos_s <= 0.0:
            js, ws = 0, 0.0
        elif pos_s >= n_h - 1:
            js, ws = n_h - 2, 1.0
        else:
            js = int(pos_s)
            ws = pos_s - js
        for k in range(n_h):
            jp, wp = _bracket_nonuniform(rp_pre_row[k], rp_grid)
            v_stay = (1.0 - wp) * W2[ia, jp] + wp * W2[ia, jp + 1]
            diff_row[k] = v_adj - v_stay
        adj_mass = 0.0
        for k in range(n_h):
            w_cell = M_a[ia, k]
            if w_cell <= 1e-16:
                continue
            d_mid = diff_row[k]
            d_l = 0.5 * (diff_row[k - 1] + d_mid) if k > 0 else d_mid
            d_r = 0.5 * (d_mid + diff_row[k + 1]) if k < n_h - 1 else d_mid
            p_adj = 0.5 * _half_cell_pos_frac(d_l, d_mid) + 0.5 * _half_cell_pos_frac(d_mid, d_r)
            w_adj = w_cell * p_adj
            w_stay = w_cell - w_adj
            if w_adj > 0.0:
                adj_mass += w_adj
                dp = rp_star - rp_pre_row[k]
                freq += w_adj
                if dp > 0.0:
                    up_w += w_adj
                abs_dp_w += w_adj * abs(dp)
            if w_stay > 0.0:
                pos_p = (rp_pre_row[k] - rp_min) * inv_step
                if pos_p <= 0.0:
                    M_out[ia, 0] += w_stay
                elif pos_p >= n_h - 1:
                    M_out[ia, n_h - 1] += w_stay
                else:
                    jp2 = int(pos_p)
                    wp2 = pos_p - jp2
                    M_out[ia, jp2] += w_stay * (1.0 - wp2)
                    M_out[ia, jp2 + 1] += w_stay * wp2
        if adj_mass > 0.0:
            M_out[ia, js] += adj_mass * (1.0 - ws)
            M_out[ia, js + 1] += adj_mass * ws
    if freq > 1e-12:
        return freq, up_w / freq, abs_dp_w / freq
    return 0.0, 0.5, 0.0


def _mit_normalized_rpi(c_eff: float, p: GE4DParams, ss: GE4DSteadyState, a_grid: np.ndarray, rp_grid: np.ndarray) -> Tuple[np.ndarray, float]:
    """精确构造 gamma=1, psi=0 下的消费归一化当期利润 rPi/C 与归一化菜单成本 Psi/C（零 c_eff 尺度误差）。"""
    Y_arr, mc_arr, mcst_arr = macro_aggregates_from_c(np.array([c_eff]), p, ss)
    exp_c = math.exp(c_eff)
    y_over_c = float(Y_arr[0]) / exp_c
    mc_mac = float(mc_arr[0])
    mcst_norm = float(mcst_arr[0]) / exp_c
    exp_1m = np.exp((1.0 - p.theta) * rp_grid)
    exp_m = np.exp(-p.theta * rp_grid)
    exp_ma = np.exp(-a_grid)
    rPi_norm = y_over_c * (exp_1m[None, :] - mc_mac * exp_ma[:, None] * exp_m[None, :])
    return np.ascontiguousarray(rPi_norm, dtype=np.float64), mcst_norm


def _solve_mit_det_steady_state(
    p: GE4DParams,
    ss: GE4DSteadyState,
    a_grid: np.ndarray,
    rp_grid: np.ndarray,
    Proba: np.ndarray,
    n_rp_hist: int = 641,
) -> dict:
    """精确求解无总冲击确定性稳态 (c_ss_mit, V_tilde_ss, M_ss)，用于 MIT 完美预见过渡路径两端边界。"""
    rp_hist = np.ascontiguousarray(np.linspace(rp_grid[0], rp_grid[-1], n_rp_hist), dtype=np.float64)
    Proba_T = np.ascontiguousarray(Proba.T, dtype=np.float64)
    n_a, n_rp = a_grid.shape[0], rp_grid.shape[0]

    # Stationary a marginal via guaranteed-positive power iteration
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
    M_cur = np.ascontiguousarray(pi_a[:, None] * p0[None, :], dtype=np.float64)
    assert abs(float(M_cur.sum()) - 1.0) < 1e-12, f"MIT M_cur mass corrupted: {M_cur.sum()}"
    M_next = np.zeros_like(M_cur)

    # Outer scalar fixed point on c_ss_mit so steady-state clearing gives pi == mu
    c_ss = ss.log_C_ss + 0.005
    V_ss = np.zeros((n_a, n_rp), dtype=np.float64)
    for outer in range(25):
        rPi_ss, mcst_norm = _mit_normalized_rpi(c_ss, p, ss, a_grid, rp_grid)
        if outer == 0:
            V_ss = rPi_ss / (1.0 - p.beta)
        for _ in range(1500):
            V_new, W_ss, Vadj_ss, RPstar_ss, _ = _mit_bellman_step_2d(
                V_ss, Proba, rp_grid, rPi_ss, mcst_norm, p.beta, p.mu
            )
            if float(np.max(np.abs(V_new - V_ss))) < 1e-10 * (1.0 / (1.0 - p.beta)):
                V_ss = V_new
                break
            V_ss = V_new
        # Push M_cur at fixed pi = mu until stationary
        for _ in range(400):
            M_a = np.ascontiguousarray(Proba_T @ M_cur)
            _mit_young_push_2d(M_a, p.mu, rp_grid, rp_hist, W_ss, Vadj_ss, RPstar_ss, M_next)
            if float(np.max(np.abs(M_next - M_cur))) < 1e-11:
                M_cur[:, :] = M_next[:, :]
                break
            M_cur[:, :] = M_next[:, :]
        M_a = np.ascontiguousarray(Proba_T @ M_cur)
        res = _mit_young_eval_2d(M_a, p.mu, p.theta, rp_grid, rp_hist, W_ss, Vadj_ss, RPstar_ss)
        # Positive residual => aggregate P too high => c_ss should move down
        if abs(res) < 1e-8:
            break
        c_ss -= 0.7 * res

    M_a = np.ascontiguousarray(Proba_T @ M_cur)
    fq, fup, adp = _mit_young_push_2d(M_a, p.mu, rp_grid, rp_hist, W_ss, Vadj_ss, RPstar_ss, M_next)
    return {
        "c_ss_mit": float(c_ss),
        "V_ss": V_ss,
        "W_ss": W_ss,
        "Vadj_ss": Vadj_ss,
        "RPstar_ss": RPstar_ss,
        "M_ss": M_cur,
        "rp_hist": rp_hist,
        "freq_ss": float(fq),
        "abs_dp_ss": float(adp),
    }


def solve_mit_cost_transition(
    p: GE4DParams,
    tau_path: np.ndarray,
    m_cog: float = 1.0,
    n_rp_hist: int = 641,
    max_iters: int = 120,
    damp: float = 0.20,
    tol: float = 1e-6,
    mit_ss: Optional[dict] = None,
    M_start: Optional[np.ndarray] = None,
    c_start: Optional[float] = None,
) -> dict:
    """精确 MIT 完美预见一般均衡过渡路径求解器（永久/预宣布分期共同初始要素成本楔子 tau_t）。

    经济学定义（严格基于 NS 2010 中间品循环生产函数 Y_{it} = A_{it}(e^{-tau_t} L_{it})^{1-sm} M_{it}^{sm}）：
    - 在 gamma=1, psi=0 下，企业实际边际成本 mc_{it} = kappa*(omega*C_t*e^{tau_t})^{1-sm}/A_{it} = mc_macro(c_t+tau_t)/A_{it}；
    - 成本最小化与资源约束给出 Y_t/C_t = Y^{NS}(c_t+tau_t)/exp(c_t+tau_t) 且 menucost_t/C_t = 常数；
    - 对贝尔曼方程两边同除以 C_t 定义归一化价值 V_tilde = V/C，随机贴现因子 C_t/C_{t+1} 精确相消（零近似误差）；
    - 首期直接成本冲击为 (1-sm)*tau_t，在 sm=0.70 战略互补反馈后长期价格传导精确为 100%*tau_t、自然产出下降 -tau_t。
    - 逐期精确后向归纳并前向 Young (n_rp_hist=641) 出清，彻底消除 G_surf 线性外推误差（<1e-6）。
    """
    assert abs(p.gamma - 1.0) < 1e-12 and abs(p.psi) < 1e-12, (
        f"Exact V/C MIT normalization requires gamma=1 and psi=0, got gamma={p.gamma}, psi={p.psi}"
    )
    ss = compute_steady_state(p)
    kal = solve_public_kalman(p)
    g = build_ge4d_grids(p, ss, kal)
    a_grid, rp_grid, Proba = g["a_grid"], g["rp_grid"], g["Proba"]
    Proba_T = np.ascontiguousarray(Proba.T, dtype=np.float64)

    if mit_ss is None:
        mit_ss = _solve_mit_det_steady_state(p, ss, a_grid, rp_grid, Proba, n_rp_hist=n_rp_hist)
    c_ss_mit = mit_ss["c_ss_mit"]
    V_ss = mit_ss["V_ss"]
    rp_hist = mit_ss["rp_hist"]
    M0 = mit_ss["M_ss"].copy() if M_start is None else M_start.copy()
    c0 = c_ss_mit if c_start is None else float(c_start)

    tau = np.asarray(tau_path, dtype=np.float64)
    H = int(tau.shape[0])
    n_a, n_rp = a_grid.shape[0], rp_grid.shape[0]

    # Initial guess for inflation path (smooth exponential pass-through profile)
    pi_path = np.full(H, p.mu, dtype=np.float64)
    dtau = np.diff(np.concatenate([[0.0], tau]))
    for t_s in range(H):
        if abs(dtau[t_s]) > 1e-12:
            for k_h in range(H - t_s):
                pi_path[t_s + k_h] += dtau[t_s] * 0.35 * (0.65 ** k_h)

    EV_all = np.empty((H, n_a, n_rp), dtype=np.float64)
    exp_1m = np.ascontiguousarray(np.exp((1.0 - p.theta) * rp_grid), dtype=np.float64)
    exp_m = np.ascontiguousarray(np.exp(-p.theta * rp_grid), dtype=np.float64)
    exp_ma = np.ascontiguousarray(np.exp(-a_grid), dtype=np.float64)
    _, mcst_norm_const = _mit_normalized_rpi(c_ss_mit, p, ss, a_grid, rp_grid)

    pi_new = np.empty(H, dtype=np.float64)
    freq_path = np.empty(H, dtype=np.float64)
    up_path = np.empty(H, dtype=np.float64)
    adp_path = np.empty(H, dtype=np.float64)
    max_diff = 1.0
    max_clear_res = 1.0
    iters_used = 0
    M_traj_end = M0.copy()
    M_snapshots: List[np.ndarray] = []

    # Helper: evaluate one exact backward-bellman + forward-live-Young-clearing pass for a candidate pi_vec
    def _eval_mit_step(pi_vec: np.ndarray) -> Tuple[np.ndarray, float]:
        c_path = c0 + np.cumsum(p.mu - pi_vec)
        c_eff_path = c_path + tau
        V_next = V_ss
        for t in range(H - 1, -1, -1):
            rPi_t, mcst_norm = _mit_normalized_rpi(float(c_eff_path[t]), p, ss, a_grid, rp_grid)
            pi_next = float(pi_vec[t + 1]) if t + 1 < H else p.mu
            if abs(m_cog - 1.0) < 1e-12:
                V_perc = V_next
                pi_perc = pi_next
            else:
                V_perc = V_ss + m_cog * (V_next - V_ss)
                pi_perc = p.mu + m_cog * (pi_next - p.mu)
            V_cur, _, _, _, EV_t = _mit_bellman_step_2d(
                V_perc, Proba, rp_grid, rPi_t, mcst_norm, p.beta, pi_perc
            )
            EV_all[t] = EV_t
            V_next = V_cur

        M_cur = M0.copy()
        M_next = np.zeros_like(M_cur)
        M_snapshots.clear()
        c_prev = c0
        loc_max_clr = 0.0
        for t in range(H):
            M_a = np.ascontiguousarray(Proba_T @ M_cur)
            x_eff_t = c_prev + p.mu + float(tau[t])
            pi_star, res_t, W_s, Va_s, RPs_s = _mit_clear_live_2d(
                M_a, x_eff_t, float(pi_vec[t]), p.theta, rp_grid, rp_hist, EV_all[t],
                exp_1m, exp_m, exp_ma, mcst_norm_const,
                p.sm, p.psi, p.gamma, ss.log_L_ss, ss.log_C_ss, ss.log_M_ss,
                ss.kappa, ss.omega, ss.p1, ss.p2, ss.p3, ss.p4, ss.p5,
            )
            if abs(res_t) > loc_max_clr:
                loc_max_clr = abs(res_t)
            pi_new[t] = pi_star
            c_prev = c_prev + p.mu - pi_star
            fq, fup, adp = _mit_young_push_2d(
                M_a, pi_star, rp_grid, rp_hist, W_s, Va_s, RPs_s, M_next,
            )
            freq_path[t] = fq
            up_path[t] = fup
            adp_path[t] = adp
            M_cur[:, :] = M_next[:, :]
            M_snapshots.append(M_cur.copy())
        M_traj_end[:, :] = M_cur[:, :]
        return pi_new.copy(), loc_max_clr

    # Direct sequence-space CES residual R(pi_vec) = 0 (Auclert et al. 2021 exact MIT GE condition)
    def _eval_seq_ces_residual(pi_vec: np.ndarray) -> np.ndarray:
        c_path = c0 + np.cumsum(p.mu - pi_vec)
        c_eff_path = c_path + tau
        W_seq = np.empty((H, n_a, n_rp), dtype=np.float64)
        Va_seq = np.empty((H, n_a), dtype=np.float64)
        RPs_seq = np.empty((H, n_a), dtype=np.float64)
        V_next = V_ss
        for t in range(H - 1, -1, -1):
            rPi_t, mcst_norm = _mit_normalized_rpi(float(c_eff_path[t]), p, ss, a_grid, rp_grid)
            pi_next = float(pi_vec[t + 1]) if t + 1 < H else p.mu
            if abs(m_cog - 1.0) < 1e-12:
                V_perc = V_next
                pi_perc = pi_next
            else:
                V_perc = V_ss + m_cog * (V_next - V_ss)
                pi_perc = p.mu + m_cog * (pi_next - p.mu)
            V_cur, W_t, Va_t, RPs_t, _ = _mit_bellman_step_2d(
                V_perc, Proba, rp_grid, rPi_t, mcst_norm, p.beta, pi_perc
            )
            W_seq[t] = W_t
            Va_seq[t] = Va_t
            RPs_seq[t] = RPs_t
            V_next = V_cur

        M_cur = M0.copy()
        M_next = np.zeros_like(M_cur)
        M_snapshots.clear()
        res_vec = np.empty(H, dtype=np.float64)
        for t in range(H):
            M_a = np.ascontiguousarray(Proba_T @ M_cur)
            pi_t = float(pi_vec[t])
            res_vec[t] = _mit_young_eval_2d(M_a, pi_t, p.theta, rp_grid, rp_hist, W_seq[t], Va_seq[t], RPs_seq[t])
            fq, fup, adp = _mit_young_push_2d(M_a, pi_t, rp_grid, rp_hist, W_seq[t], Va_seq[t], RPs_seq[t], M_next)
            freq_path[t] = fq
            up_path[t] = fup
            adp_path[t] = adp
            M_cur[:, :] = M_next[:, :]
            M_snapshots.append(M_cur.copy())
        M_traj_end[:, :] = M_cur[:, :]
        return res_vec

    # Stage 1: Fast Safeguarded Anderson Acceleration on live clearing (anchors on Walrasian continuous branch)
    aa_m = 6
    aa_cap = min(max_iters, 25)
    hist_x: List[np.ndarray] = []
    hist_f: List[np.ndarray] = []

    for it in range(1, aa_cap + 1):
        iters_used = it
        pi_out, max_clear_res = _eval_mit_step(pi_path)
        f_cur = pi_out - pi_path
        max_diff = float(np.max(np.abs(f_cur)))
        if max_diff < tol and max_clear_res < 1e-6:
            pi_path[:] = pi_out[:]
            break

        hist_x.append(pi_path.copy())
        hist_f.append(f_cur.copy())
        if len(hist_x) > aa_m + 1:
            hist_x.pop(0)
            hist_f.pop(0)

        m_k = len(hist_x) - 1
        if m_k >= 1:
            dF = np.column_stack([hist_f[j + 1] - hist_f[j] for j in range(m_k)])
            dX = np.column_stack([hist_x[j + 1] - hist_x[j] for j in range(m_k)])
            reg = 1e-8 * max(float(np.sum(dF * dF)), 1e-12) * np.eye(m_k)
            try:
                gam = np.linalg.solve(dF.T @ dF + reg, dF.T @ f_cur)
                x_aa = pi_path - dX @ gam
                f_aa = f_cur - dF @ gam
                cand = x_aa + damp * f_aa
                step = cand - pi_path
                max_step = float(np.max(np.abs(step)))
                if np.all(np.isfinite(cand)) and max_step <= 0.05:
                    pi_path = cand
                else:
                    pi_path = pi_path + damp * f_cur
            except np.linalg.LinAlgError:
                pi_path = pi_path + damp * f_cur
        else:
            pi_path = pi_path + damp * f_cur

    # Stage 2: Exact Sequence-Space Newton-Krylov directly on CES residual R(pi) = 0 (fast & immune to flat inner slope)
    res_seq = _eval_seq_ces_residual(pi_path)
    max_seq_res = float(np.max(np.abs(res_seq)))
    if max_seq_res >= tol:
        sol_k = scipy_root(
            _eval_seq_ces_residual, pi_path, method="krylov",
            options={"fatol": tol * 0.5, "xatol": tol * 0.5, "maxiter": 60, "line_search": "armijo"},
        )
        pi_cand = np.asarray(sol_k.x, dtype=np.float64)
        res_cand = _eval_seq_ces_residual(pi_cand)
        err_cand = float(np.max(np.abs(res_cand)))
        if err_cand < max_seq_res:
            pi_path = pi_cand
            max_seq_res = err_cand
            iters_used += int(getattr(sol_k, "nit", 0))
        else:
            res_seq = _eval_seq_ces_residual(pi_path)
            max_seq_res = float(np.max(np.abs(res_seq)))

    max_clear_res = max_seq_res
    max_diff = min(max_diff, max_seq_res) if max_seq_res < tol else max_seq_res

    c_final = c0 + np.cumsum(p.mu - pi_path)
    log_P_excess = np.cumsum(pi_path - p.mu)
    c_vs_old_ss = c_final - c_ss_mit
    c_nat_gap = c_vs_old_ss + tau  # True output gap relative to new natural output c* - tau_t

    return {
        "converged": bool(max_seq_res < tol),
        "max_pi_err": float(max_seq_res),
        "max_clear_res": float(max_seq_res),
        "iters": int(iters_used),
        "c_ss_mit": float(c_ss_mit),
        "pi": pi_path,
        "log_P_excess": log_P_excess,
        "c": c_final,
        "c_vs_old_ss": c_vs_old_ss,
        "c_nat_gap": c_nat_gap,
        "freq": freq_path,
        "frac_up": up_path,
        "mean_abs_dp": adp_path,
        "M_snapshots": M_snapshots,
        "M_end": M_traj_end,
        "mit_ss": mit_ss,
    }


def solve_mit_phased_unanticipated_cost(
    p: GE4DParams,
    step_mag: float = 0.025,
    n_steps: int = 4,
    step_interval: int = 3,
    H_total: int = 72,
    m_cog: float = 1.0,
    n_rp_hist: int = 641,
) -> dict:
    """精确求解“连续 4 次意外分阶段”共同成本楔子（每 step_interval 月落地一次 step_mag，企业事先不知后续加征）。"""
    assert abs(p.gamma - 1.0) < 1e-12 and abs(p.psi) < 1e-12, (
        f"Exact V/C MIT normalization requires gamma=1 and psi=0, got gamma={p.gamma}, psi={p.psi}"
    )
    ss = compute_steady_state(p)
    kal = solve_public_kalman(p)
    g = build_ge4d_grids(p, ss, kal)
    mit_ss = _solve_mit_det_steady_state(p, ss, g["a_grid"], g["rp_grid"], g["Proba"], n_rp_hist=n_rp_hist)

    M_cur = mit_ss["M_ss"].copy()
    c_cur = mit_ss["c_ss_mit"]
    pi_full = np.empty(H_total, dtype=np.float64)
    c_full = np.empty(H_total, dtype=np.float64)
    tau_full = np.empty(H_total, dtype=np.float64)
    freq_full = np.empty(H_total, dtype=np.float64)
    max_err_all = 0.0
    max_clr_all = 0.0

    t_pos = 0
    for s in range(n_steps):
        tau_level = (s + 1) * step_mag
        seg_len = step_interval if s < n_steps - 1 else (H_total - t_pos)
        H_solve = max(60, seg_len + 48)
        seg = solve_mit_cost_transition(
            p, np.full(H_solve, tau_level, dtype=np.float64),
            m_cog=m_cog, n_rp_hist=n_rp_hist, mit_ss=mit_ss, M_start=M_cur, c_start=c_cur,
        )
        max_err_all = max(max_err_all, seg["max_pi_err"])
        max_clr_all = max(max_clr_all, seg["max_clear_res"])
        pi_full[t_pos : t_pos + seg_len] = seg["pi"][:seg_len]
        c_full[t_pos : t_pos + seg_len] = seg["c"][:seg_len]
        tau_full[t_pos : t_pos + seg_len] = tau_level
        freq_full[t_pos : t_pos + seg_len] = seg["freq"][:seg_len]
        if s < n_steps - 1:
            M_cur = seg["M_snapshots"][seg_len - 1].copy()
            c_cur = float(seg["c"][seg_len - 1])
        t_pos += seg_len

    log_P_excess = np.cumsum(pi_full - p.mu)
    c_vs_old_ss = c_full - mit_ss["c_ss_mit"]
    c_nat_gap = c_vs_old_ss + tau_full
    return {
        "converged": bool(max_err_all < 1e-5 and max_clr_all < 1e-6),
        "max_pi_err": float(max_err_all),
        "max_clear_res": float(max_clr_all),
        "c_ss_mit": float(mit_ss["c_ss_mit"]),
        "tau": tau_full,
        "pi": pi_full,
        "log_P_excess": log_P_excess,
        "c": c_full,
        "c_vs_old_ss": c_vs_old_ss,
        "c_nat_gap": c_nat_gap,
        "freq": freq_full,
    }


def compute_werning_passthrough(
    sol: GE4DSolution,
    dz_ann_pp: float = 1.0,
    m_cog: float = 1.0,
    n_rp_hist: int = 641,
) -> dict:
    """Werning (2022) 预期向当期定价传递弹性检验：
    在确定性稳态 (M_ss, c_ss_det) 下，外生扰动通胀趋势信念 +dz_ann_pp (年化百分点)，测算：
      1. PE 预期传递弹性（固定总物价 P_t 与总需求 C_t，仅看企业重定价响应 / 12m 预期增量）；
      2. GE 预期传递弹性（固定名义总需求 S_t，在 sm=0.70 战略互补下求解出清当月年化通胀增量 / 12m 预期增量）。
    """
    p = sol.params
    dz_m = (dz_ann_pp / 100.0) / 12.0
    if sol.z_grid.shape[0] <= 1:
        return {"applicable": False, "note": "Single-z model (rho_z=0) has no trend belief state."}

    c_ss = sol.c_ss_det if math.isfinite(sol.c_ss_det) else find_det_steady_state_c(
        sol.G_surf, sol.z_grid, sol.rad_grid, p.mu, sol.ss.log_C_ss
    )
    pol = build_policy_tensors(sol)
    rp_hist = np.ascontiguousarray(np.linspace(sol.rp_grid[0], sol.rp_grid[-1], n_rp_hist), dtype=np.float64)
    M_coarse = sol.Q_dist.sum(axis=(0, 1))
    M_coarse /= M_coarse.sum()
    M = _project_coarse_M_to_hist(M_coarse, sol.rp_grid, rp_hist)
    PT = np.ascontiguousarray(sol.Proba.T, dtype=np.float64)
    M_next = np.zeros_like(M)

    # Burn 120 deterministic months at (z=mu, dS=mu) to exact M_ss
    c_cur = c_ss
    is_disc = bool(pol["discrete"])
    for _ in range(120):
        M_a = np.ascontiguousarray(PT @ M)
        x_t = c_cur + p.mu
        pi_s = _clear_one_period_young_nb(
            M_a, p.mu, x_t, p.mu, p.theta,
            sol.z_grid, sol.rad_grid, sol.rp_grid, rp_hist,
            pol["W4"], pol["Vadj3"], pol["RPstar3"], pol["menucost_rad"], pol["menu"], is_disc,
        )
        c_cur = x_t - pi_s
        if is_disc:
            _smooth_young_push_discrete(
                M_a, p.mu, c_cur, pi_s,
                sol.z_grid, sol.rad_grid, sol.rp_grid, rp_hist,
                pol["W4"], pol["menucost_rad"], pol["menu"], M_next,
            )
        else:
            _smooth_young_push_continuous(
                M_a, p.mu, c_cur, pi_s,
                sol.z_grid, sol.rad_grid, sol.rp_grid, rp_hist,
                pol["W4"], pol["Vadj3"], pol["RPstar3"], M_next,
            )
        M[:, :] = M_next[:, :]

    M_a = np.ascontiguousarray(PT @ M)
    x_ss = c_cur + p.mu
    z0, z1 = p.mu, min(p.mu + dz_m, float(sol.z_grid[-1]))

    # Baseline and perturbed GE clearing inflation (holding nominal spending S_t fixed at x_ss)
    pi_ge_0 = _clear_one_period_young_nb(
        M_a, z0, x_ss, p.mu, p.theta,
        sol.z_grid, sol.rad_grid, sol.rp_grid, rp_hist,
        pol["W4"], pol["Vadj3"], pol["RPstar3"], pol["menucost_rad"], pol["menu"], is_disc,
    )
    pi_ge_1 = _clear_one_period_young_nb(
        M_a, z1, x_ss, p.mu, p.theta,
        sol.z_grid, sol.rad_grid, sol.rp_grid, rp_hist,
        pol["W4"], pol["Vadj3"], pol["RPstar3"], pol["menucost_rad"], pol["menu"], is_disc,
    )
    c_ge_0 = x_ss - pi_ge_0
    c_ge_1 = x_ss - pi_ge_1

    # PE price index shift holding aggregate P_t (pi=pi_ge_0) and C_t (c=c_ge_0) fixed
    if is_disc:
        pe_res_1 = _smooth_young_eval_discrete(
            M_a, z1, c_ge_0, pi_ge_0, p.theta,
            sol.z_grid, sol.rad_grid, sol.rp_grid, rp_hist,
            pol["W4"], pol["menucost_rad"], pol["menu"],
        )
        fq0, _, _, _ = _smooth_young_push_discrete(
            M_a, z0, c_ge_0, pi_ge_0, sol.z_grid, sol.rad_grid, sol.rp_grid, rp_hist,
            pol["W4"], pol["menucost_rad"], pol["menu"], M_next,
        )
        fq1, _, _, _ = _smooth_young_push_discrete(
            M_a, z1, c_ge_1, pi_ge_1, sol.z_grid, sol.rad_grid, sol.rp_grid, rp_hist,
            pol["W4"], pol["menucost_rad"], pol["menu"], M_next,
        )
    else:
        pe_res_1 = _smooth_young_eval_continuous(
            M_a, z1, c_ge_0, pi_ge_0, p.theta,
            sol.z_grid, sol.rad_grid, sol.rp_grid, rp_hist,
            pol["W4"], pol["Vadj3"], pol["RPstar3"],
        )
        fq0, _, _, _ = _smooth_young_push_continuous(
            M_a, z0, c_ge_0, pi_ge_0, sol.z_grid, sol.rad_grid, sol.rp_grid, rp_hist,
            pol["W4"], pol["Vadj3"], pol["RPstar3"], M_next,
        )
        fq1, _, _, _ = _smooth_young_push_continuous(
            M_a, z1, c_ge_1, pi_ge_1, sol.z_grid, sol.rad_grid, sol.rp_grid, rp_hist,
            pol["W4"], pol["Vadj3"], pol["RPstar3"], M_next,
        )

    # Pure Werning (2022) fixed-real-activity (constant C_t = c_ge_0) GE clearing inflation
    # Accommodating nominal spending so real output/marginal cost stays at c_ge_0 while P_t clears
    def _eval_fixed_c(pi_cand: float) -> float:
        if is_disc:
            return float(_smooth_young_eval_discrete(
                M_a, z1, c_ge_0, pi_cand, p.theta,
                sol.z_grid, sol.rad_grid, sol.rp_grid, rp_hist,
                pol["W4"], pol["menucost_rad"], pol["menu"],
            ))
        return float(_smooth_young_eval_continuous(
            M_a, z1, c_ge_0, pi_cand, p.theta,
            sol.z_grid, sol.rad_grid, sol.rp_grid, rp_hist,
            pol["W4"], pol["Vadj3"], pol["RPstar3"],
        ))

    lo_fc, hi_fc = pi_ge_0 - 0.015, pi_ge_0 + 0.025
    f_lo_fc, f_hi_fc = _eval_fixed_c(lo_fc), _eval_fixed_c(hi_fc)
    pi_fixed_c = pi_ge_1
    if f_lo_fc * f_hi_fc <= 0.0:
        a_fc, b_fc = lo_fc, hi_fc
        fa_fc = f_lo_fc
        for _ in range(55):
            mid_fc = 0.5 * (a_fc + b_fc)
            fm_fc = _eval_fixed_c(mid_fc)
            if abs(fm_fc) < 1e-12 or (b_fc - a_fc) < 1e-12:
                pi_fixed_c = mid_fc
                break
            if fa_fc * fm_fc <= 0.0:
                b_fc = mid_fc
            else:
                a_fc, fa_fc = mid_fc, fm_fc
            pi_fixed_c = mid_fc

    # Exact 12-month endogenous inflation expectation shift (at fixed c=c_ge_0, and at cleared c_ge_1)
    f12_pi_0 = float(forecast_12m_inflation_ge(np.array([z0]), np.array([c_ge_0]), sol, m_cog=m_cog)[0])
    f12_pi_1_pe = float(forecast_12m_inflation_ge(np.array([z1]), np.array([c_ge_0]), sol, m_cog=m_cog)[0])
    f12_pi_1_ge = float(forecast_12m_inflation_ge(np.array([z1]), np.array([c_ge_1]), sol, m_cog=m_cog)[0])
    df12_pe = max(f12_pi_1_pe - f12_pi_0, 1e-9)
    df12_ge = max(f12_pi_1_ge - f12_pi_0, 1e-9)
    d_pi_ge_ann = (pi_ge_1 - pi_ge_0) * 12.0
    d_pi_fixed_c_ann = (pi_fixed_c - pi_ge_0) * 12.0
    d_pi_pe_ann = pe_res_1 * 12.0

    return {
        "applicable": True,
        "dz_ann_pp": float((z1 - z0) * 1200.0),
        "d_f12_pi_pe_pp": float(df12_pe * 100.0),
        "d_f12_pi_ge_pp": float(df12_ge * 100.0),
        "d_pi_pe_ann_pp": float(d_pi_pe_ann * 100.0),
        "d_pi_ge_ann_pp": float(d_pi_ge_ann * 100.0),
        "d_pi_fixed_c_ann_pp": float(d_pi_fixed_c_ann * 100.0),
        "d_pi_ge_ann_over_dz_ann": float(d_pi_ge_ann / max((z1 - z0) * 12.0, 1e-12)),
        "d_pi_fixed_c_ann_over_dz_ann": float(d_pi_fixed_c_ann / max((z1 - z0) * 12.0, 1e-12)),
        "werning_pe_passthrough_ann": float(d_pi_pe_ann / df12_pe),
        "werning_ge_passthrough_ann": float(d_pi_ge_ann / df12_ge),
        "werning_fixed_s_ge_passthrough_ann": float(d_pi_ge_ann / df12_ge),
        "werning_fixed_c_ge_passthrough_ann": float(d_pi_fixed_c_ann / df12_pe),
        "d_pi_ge_monthly_over_df12": float((pi_ge_1 - pi_ge_0) / df12_ge),
        "d_c_impact_pct": float((c_ge_1 - c_ge_0) * 100.0),
        "freq_base_pct": float(fq0 * 100.0),
        "freq_perturbed_pct": float(fq1 * 100.0),
    }


def run_dry_unit_tests() -> dict:
    """轻量零重计算单元测试：检查稳态恒等式、Riccati 残差、矩阵行和与接口完整性。"""
    p = GE4DParams()
    ss = compute_steady_state(p)
    kal = solve_public_kalman(p)
    # 1. Verify flexible steady state markup: mc_macro(log_C_ss) == (theta - 1) / theta
    _, mc_ss, _ = macro_aggregates_from_c(np.array([ss.log_C_ss]), p, ss)
    mc_err = abs(float(mc_ss[0]) - (p.theta - 1.0) / p.theta)
    # 2. Verify scalar Riccati residual
    riccati_res = abs(kal.Sigma - 1.0 / (1.0 / kal.P + 1.0 / (p.sigma_eta ** 2)))
    # 3. Verify nested degeneration when rho_z = 0, sigma_u = 0
    kal_ns = solve_public_kalman(replace(p, rho_z=0.0, sigma_u=0.0))
    # 4. Verify grid & Tauchen row sums
    grids = build_ge4d_grids(p, ss, kal)
    row_sum_err = float(np.max(np.abs(grids["Proba"].sum(axis=1) - 1.0)))
    # 5. Verify exact deterministic SS finder & endogenous pi12 consistency on linear G
    G_lin = np.ascontiguousarray(
        p.mu + 0.30 * (grids["rad_grid"][None, :] - (ss.log_C_ss + 0.005)) + 0.50 * (grids["z_grid"][:, None] - p.mu)
    )
    c_det = find_det_steady_state_c(G_lin, grids["z_grid"], grids["rad_grid"], p.mu, ss.log_C_ss)
    c_det_err = abs(c_det - (ss.log_C_ss + 0.005 - p.mu))
    H12, L3 = compute_endogenous_pi12_surfaces(
        grids["z_grid"], grids["rad_grid"], grids["e_nodes"], grids["e_weights"], G_lin,
        p.mu, p.rho_z, kal.K_S, c_det, m_cog=1.0,
    )
    pi12_ss_err = abs(float(_interp2_surf(p.mu, c_det, H12, grids["z_grid"], grids["rad_grid"])) - 12.0 * p.mu)
    # 6. Verify normalized menu cost invariance under gamma=1, psi=0
    _, mcst_lo = _mit_normalized_rpi(ss.log_C_ss - 0.10, p, ss, grids["a_grid"], grids["rp_grid"])
    _, mcst_hi = _mit_normalized_rpi(ss.log_C_ss + 0.10, p, ss, grids["a_grid"], grids["rp_grid"])
    mcst_inv_err = abs(mcst_hi - mcst_lo)

    assert mc_err < 1e-12, f"Steady-state markup error too large: {mc_err}"
    assert riccati_res < 1e-15, f"Riccati residual too large: {riccati_res}"
    assert kal_ns.K_S == 0.0, "Nested NS degeneration failed"
    assert row_sum_err < 1e-12, f"Tauchen row sum error: {row_sum_err}"
    assert c_det_err < 1e-6, f"find_det_steady_state_c error: {c_det_err}"
    assert pi12_ss_err < 1e-4, f"Endogenous pi12 SS error: {pi12_ss_err}"
    assert mcst_inv_err < 1e-12, f"Normalized menu cost invariance error: {mcst_inv_err}"
    return {
        "mc_ss_err": mc_err,
        "riccati_res": riccati_res,
        "kalman_K_S": kal.K_S,
        "kalman_sd_e": kal.sd_e,
        "tauchen_row_err": row_sum_err,
        "c_det_err": c_det_err,
        "pi12_ss_err": pi12_ss_err,
        "mcst_inv_err": mcst_inv_err,
        "state_grid_shape": (p.n_z, p.n_rad, p.n_a, p.n_rp),
    }


if __name__ == "__main__":
    print("Running GE-4D lightweight unit tests (no heavy equilibrium solve)...")
    res = run_dry_unit_tests()
    for k, v in res.items():
        print(f"  {k}: {v}")
    print("GE-4D unit tests PASSED.")
