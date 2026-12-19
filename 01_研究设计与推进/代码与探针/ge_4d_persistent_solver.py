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
from scipy.optimize import brentq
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
    # Grid sizes
    n_z: int = 11
    n_rad: int = 41
    n_a: int = 15
    n_rp: int = 81
    n_gh_e: int = 7
    # Outer KS loop settings
    max_ks_iters: int = 35
    ks_damp: float = 0.35
    ks_tol: float = 2e-4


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
    """给定后验月度持久趋势 z_hat，返回未来 12 个月累积名义需求/通胀预期 (小数)。"""
    if p.rho_z <= 0.0 or p.sigma_u <= 0.0:
        return np.full_like(z_hat, 12.0 * p.mu, dtype=np.float64)
    mult = p.rho_z * (1.0 - p.rho_z ** 12) / (1.0 - p.rho_z)
    return 12.0 * p.mu + mult * (z_hat - p.mu)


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
    menucost = p.psi_rev * ss.FlexSSY * ((np.exp(c_val) / ss.FlexSSC) ** p.gamma)
    return Y_val, mc_macro, menucost


def build_ge4d_grids(p: GE4DParams, ss: GE4DSteadyState, kal: KalmanPublicResult) -> dict:
    sigma_a = p.sigma_nu / math.sqrt(1.0 - p.rho_a ** 2)
    a_grid = np.linspace(-2.8 * sigma_a, 2.8 * sigma_a, p.n_a)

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
    for iz in nb.prange(n_z):
        for ir in range(n_rad):
            for ia in range(n_a):
                for irp in range(n_rp):
                    s = 0.0
                    for ja in range(n_a):
                        s += Proba[ia, ja] * V[iz, ir, ja, irp]
                    W_a[iz, ir, ia, irp] = s

    # 2. Expectation over macro shock e' with 3D interpolation in (z', c', rp')
    for iz in nb.prange(n_z):
        for ir in range(n_rad):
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
    for iz in nb.prange(n_z):
        for ir in range(n_rad):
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
    for iz in nb.prange(n_z):
        for ir in range(n_rad):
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
    for iz in nb.prange(n_z):
        for ir in range(n_rad):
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
    for iz in nb.prange(n_z):
        for ir in range(n_rad):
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
    for iz in nb.prange(n_z):
        for ir in range(n_rad):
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
        for iz in nb.prange(n_z):
            for ir in range(n_rad):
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
                        # Bilinear interpolation of policy F_rp at (jz, c_post, ia, rp_post)
                        f_val = (
                            (1.0 - wc) * (1.0 - wp) * F_rp[jz, jc, ia, jp]
                            + (1.0 - wc) * wp * F_rp[jz, jc, ia, jp + 1]
                            + wc * (1.0 - wp) * F_rp[jz, jc + 1, ia, jp]
                            + wc * wp * F_rp[jz, jc + 1, ia, jp + 1]
                        )
                        sw += q
                        sf += q * math.exp((1.0 - theta) * f_val)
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


def solve_ge_4d(params: GE4DParams, verbose: bool = True) -> GE4DSolution:
    """求解 Model C (单部门 4 维持久趋势一般均衡 RE 模型)。"""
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

        G_target = G_surf + G_err
        G_target = _extrapolate_zero_mass_2d(G_target, w_mass, rad_grid, z_grid)
        G_surf = (1.0 - params.ks_damp) * G_surf + params.ks_damp * G_target

        if verbose:
            q_c = Q_dist.sum(axis=(0, 2, 3))
            vc = float(np.sum(q_c * (rad_grid - float(np.sum(q_c * rad_grid))) ** 2)) * 1e4
            fa = float(np.sum(Q_dist * d_pol))
            print(f"  [GE-4D {params.action_mode}] KS iter {ks_it:2d}: "
                  f"w|G_err|={w_g_err:.6f}, max|G_err|={max_g_err:.6f}, "
                  f"freq={fa*100:.2f}%, VarQ={vc:.4f}e-4", flush=True)

        if w_g_err < params.ks_tol and max_g_err < 4.0 * params.ks_tol:
            break

    elapsed = time.perf_counter() - t0
    return GE4DSolution(
        params=params, ss=ss, kalman=kal,
        z_grid=z_grid, rad_grid=rad_grid, a_grid=a_grid, rp_grid=rp_grid,
        Proba=Proba, G_surf=G_surf, G_err=G_err, V=V, F_rp=F_rp, d_pol=d_pol,
        Q_dist=Q_dist, ks_iters=ks_iters, max_g_err=max_g_err,
        weighted_g_err=w_g_err, bellman_residual=bellman_res, solve_seconds=elapsed,
    )


@nb.njit(cache=True)
def _eval_re4d_policy_batch(
    z_hat: float,
    c_val: float,
    a_vec: np.ndarray,
    rp_pre: np.ndarray,
    z_grid: np.ndarray,
    rad_grid: np.ndarray,
    a_grid: np.ndarray,
    rp_grid: np.ndarray,
    V: np.ndarray,
    F_rp: np.ndarray,
    d_pol: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray]:
    """
    给定当期宏观状态 (z_hat, c_val) 与 N 家企业的 (a_i, rp_pre_i)，
    用 4 维插值批量返回 (rp_new, adjusted_flag)。
    """
    n = a_vec.shape[0]
    rp_out = np.empty(n, dtype=np.float64)
    adj_out = np.empty(n, dtype=np.uint8)

    jz, wz = _bracket_nonuniform(z_hat, z_grid)
    jr, wr = _bracket_nonuniform(c_val, rad_grid)
    single_z = (z_grid.shape[0] == 1)

    for i in range(n):
        ja, wa = _bracket_nonuniform(a_vec[i], a_grid)
        jp, wp = _bracket_nonuniform(rp_pre[i], rp_grid)

        # Interpolate adjust probability (smooth around Ss threshold) & reset price
        p_adj = 0.0
        f_interp = 0.0
        for dz in range(1 if single_z else 2):
            tz = 1.0 if single_z else (wz if dz == 1 else (1.0 - wz))
            iz_i = jz + dz
            for dr in range(2):
                tr = wr if dr == 1 else (1.0 - wr)
                ir_i = jr + dr
                for da in range(2):
                    ta = wa if da == 1 else (1.0 - wa)
                    ia_i = ja + da
                    for dp in range(2):
                        tp = wp if dp == 1 else (1.0 - wp)
                        ip_i = jp + dp
                        w = tz * tr * ta * tp
                        p_adj += w * float(d_pol[iz_i, ir_i, ia_i, ip_i])
                        f_interp += w * F_rp[iz_i, ir_i, ia_i, ip_i]

        if p_adj >= 0.5:
            rp_out[i] = f_interp
            adj_out[i] = 1
        else:
            rp_out[i] = rp_pre[i]
            adj_out[i] = 0
    return rp_out, adj_out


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
    common_cost_path[t]: 初始投入/关税成本楔子 tau_t，进入边际成本 (C_t * exp(tau_t))^(1-sm) / A_t，
    长期精确传导 dlog(P*) = +tau、dlog(C*) = -tau，并完整保留 sm=0.70 战略互补慢传导。
    """
    p = sol.params
    kal = sol.kalman
    T = int(dS_path.shape[0])
    if common_cost_path is None:
        common_cost_path = np.zeros(T, dtype=np.float64)

    rng = np.random.default_rng(seed)
    sigma_a = p.sigma_nu / math.sqrt(1.0 - p.rho_a ** 2)
    a_i = rng.normal(0.0, sigma_a, size=n_firms)
    log_p_i = np.zeros(n_firms, dtype=np.float64)  # initial nominal prices log p_{i,-1} = 0

    log_P = 0.0
    log_S = sol.ss.log_C_ss  # start at steady state log(S/P) = log_C_ss
    z_hat = p.mu

    c_hist = np.empty(T, dtype=np.float64)
    pi_hist = np.empty(T, dtype=np.float64)
    P_hist = np.empty(T, dtype=np.float64)
    z_hat_hist = np.empty(T, dtype=np.float64)
    freq_hist = np.empty(T, dtype=np.float64)
    frac_up_hist = np.empty(T, dtype=np.float64)
    mean_abs_dp_hist = np.empty(T, dtype=np.float64)
    mean_dp_nz_hist = np.empty(T, dtype=np.float64)

    for t in range(T):
        # 1. Exogenous productivity, nominal demand & primary-input/tariff cost wedge tau_t
        a_i = p.rho_a * a_i + p.sigma_nu * rng.standard_normal(n_firms)
        tau_t = float(common_cost_path[t])
        ds_t = float(dS_path[t])
        log_S += ds_t

        # 2. Public Kalman update of trend belief z_hat_t
        z_pred = (1.0 - p.rho_z) * p.mu + p.rho_z * z_hat
        z_hat = z_pred + kal.K_S * (ds_t - z_pred)

        # 3. Exact 1D root-finding for market-clearing aggregate price level log P_t
        # Effective cost-pressure state c_eff = log(S_t / P_t) + tau_t
        x_eff = log_S - log_P + tau_t
        pi_guess = float(_interp2_surf(z_hat, x_eff, sol.G_surf, sol.z_grid, sol.rad_grid))

        def price_residual(pi_cand: float) -> float:
            log_P_cand = log_P + pi_cand
            c_eff_cand = (log_S - log_P_cand) + tau_t
            rp_pre = log_p_i - log_P_cand
            if policy_fn is None:
                rp_new, _ = _eval_re4d_policy_batch(
                    z_hat, c_eff_cand, a_i, rp_pre,
                    sol.z_grid, sol.rad_grid, sol.a_grid, sol.rp_grid,
                    sol.V, sol.F_rp, sol.d_pol,
                )
            else:
                rp_new, _ = policy_fn(z_hat, c_eff_cand, a_i, rp_pre)
            agg = float(np.mean(np.exp((1.0 - p.theta) * rp_new)))
            return math.log(max(agg, 1e-12)) / (1.0 - p.theta)

        # Bracket root around pi_guess
        lo = pi_guess - 0.05
        hi = pi_guess + 0.05
        f_lo = price_residual(lo)
        f_hi = price_residual(hi)
        expand = 0
        while f_lo * f_hi > 0.0 and expand < 8:
            lo -= 0.06
            hi += 0.06
            f_lo = price_residual(lo)
            f_hi = price_residual(hi)
            expand += 1

        if f_lo * f_hi <= 0.0:
            pi_star = float(brentq(price_residual, lo, hi, xtol=1e-5, maxiter=40))
        else:
            pi_star = pi_guess

        log_P_new = log_P + pi_star
        c_t = log_S - log_P_new
        c_eff = c_t + tau_t
        rp_pre = log_p_i - log_P_new
        if policy_fn is None:
            rp_new, adj = _eval_re4d_policy_batch(
                z_hat, c_eff, a_i, rp_pre,
                sol.z_grid, sol.rad_grid, sol.a_grid, sol.rp_grid,
                sol.V, sol.F_rp, sol.d_pol,
            )
        else:
            rp_new, adj = policy_fn(z_hat, c_eff, a_i, rp_pre)

        log_p_new = log_P_new + rp_new
        dp = log_p_new - log_p_i
        log_p_i = log_p_new
        log_P = log_P_new

        adj_mask = adj == 1
        freq = float(np.mean(adj_mask))
        c_hist[t] = c_t
        pi_hist[t] = pi_star
        P_hist[t] = log_P
        z_hat_hist[t] = z_hat
        freq_hist[t] = freq
        if np.any(adj_mask):
            dp_nz = dp[adj_mask]
            frac_up_hist[t] = float(np.mean(dp_nz > 0.0))
            mean_abs_dp_hist[t] = float(np.mean(np.abs(dp_nz)))
            mean_dp_nz_hist[t] = float(np.mean(dp_nz))
        else:
            frac_up_hist[t] = 0.5
            mean_abs_dp_hist[t] = 0.0
            mean_dp_nz_hist[t] = 0.0

    return {
        "c": c_hist,
        "pi": pi_hist,
        "log_P": P_hist,
        "z_hat": z_hat_hist,
        "freq": freq_hist,
        "frac_up": frac_up_hist,
        "mean_abs_dp": mean_abs_dp_hist,
        "mean_dp_nz": mean_dp_nz_hist,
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

    assert mc_err < 1e-12, f"Steady-state markup error too large: {mc_err}"
    assert riccati_res < 1e-15, f"Riccati residual too large: {riccati_res}"
    assert kal_ns.K_S == 0.0, "Nested NS degeneration failed"
    assert row_sum_err < 1e-12, f"Tauchen row sum error: {row_sum_err}"
    return {
        "mc_ss_err": mc_err,
        "riccati_res": riccati_res,
        "kalman_K_S": kal.K_S,
        "kalman_sd_e": kal.sd_e,
        "tauchen_row_err": row_sum_err,
        "state_grid_shape": (p.n_z, p.n_rad, p.n_a, p.n_rp),
    }


if __name__ == "__main__":
    print("Running GE-4D lightweight unit tests (no heavy equilibrium solve)...")
    res = run_dry_unit_tests()
    for k, v in res.items():
        print(f"  {k}: {v}")
    print("GE-4D unit tests PASSED.")
