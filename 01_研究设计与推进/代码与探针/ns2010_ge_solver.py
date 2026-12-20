"""
MenuLLM — Model A & Model B: NS (2010, QJE; 2021 勘误) 单部门与多部门一般均衡 RE 求解器
======================================================================================
严格参照 Nakamura & Steinsson (2010, QJE) 2021 勘误官方代码 (ge1Basic.m / geNBasic.m):
1. 支持单部门 (Model A: 均值/中位数 x sm in {0, 0.7}) 与多部门 (Model B: 6/9/14 部门 x sm in {0, 0.7})
2. 完整实现 2021 勘误修正随机贴现因子索引 (CalculateGradInd)，同时提供官方字面与严格经济索引核对开关
3. 明确区分 scale_mode="ns2010_code" (1:1 复现官方 MATLAB 代码参数与 Table VI) 与
   scale_mode="econ_exact" (严格按正文方程 Y_t = C_t + M_t 计价，用于衔接 4D 持久趋势 GE 与 LLM)
4. Numba 16 核并行 VFI + 平稳分布迭代 + Krusell-Smith 1D 感知律更新 + Epanechnikov 核平滑仿真与 IRF
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numba as nb
import numpy as np
from scipy.special import ndtr


@dataclass
class NS2010Spec:
    name: str
    sm: float
    K: Tuple[float, ...]
    sigma_eps: Tuple[float, ...]
    rho: Tuple[float, ...]
    weights: Tuple[float, ...]
    rad_shift: float
    slope: int
    levelshift: int
    agridsize: int
    rpgridsize: int
    radgridsize: int
    theta: float = 4.0
    psi: float = 0.0
    gamma: float = 1.0
    flex_ss_l: float = 1.0 / 3.0
    beta: float = 0.96 ** (1.0 / 12.0)
    mu: float = 0.0028
    sigma_eta: float = 0.0065
    trunc_eps: float = 2.5
    max_it_on_g: int = 80
    scale_mode: str = "ns2010_code"  # "ns2010_code" or "econ_exact"
    sdf_mode: str = "exact_econ"     # "exact_econ" (rad[j]-G[j]) or "matlab_literal" (rad[j]-G[i])
    psi_rev_override: Optional[Tuple[float, ...]] = None  # used when scale_mode == "econ_exact"
    policy_extra_beta: Optional[bool] = None  # None -> True iff ns2010_code; explicit bool for ablation
    # strict_matlab=True 时逐字对齐官方外层迭代细节：UpdateG 提前退出判据、
    # MATLAB rng('default') 删点随机流 (MT19937, seed 5489)、SimboG1S burnin=20
    strict_matlab: bool = False


# =============================================================================
# NS (2010, QJE) 2021 勘误官方代码精确校准字典 (逐字对齐 ge1Basic.m / geNBasic.m)
# =============================================================================

SECTOR_NAMES_14: Tuple[str, ...] = (
    "Vehicle fuel & used cars",
    "Utilities",
    "Travel",
    "Unprocessed food",
    "Transportation goods",
    "Services (1)",
    "Processed food & other",
    "Services (2)",
    "Household furnishings",
    "Services (3)",
    "Recreation goods",
    "Services (4)",
    "Apparel",
    "Services (5)",
)

SECTOR_NAMES_6: Tuple[str, ...] = (
    "Vehicle fuel & used cars",
    "Transp. goods, utilities, travel",
    "Unprocessed food",
    "Processed food & other",
    "Services (excl. travel)",
    "Hh. furn., apparel, rec. goods",
)

WEIGHTS_14 = (
    0.0766198, 0.0531759, 0.0546954, 0.0592052, 0.0830783, 0.0768462, 0.1367988,
    0.0750842, 0.0500672, 0.0782608, 0.0363348, 0.0763454, 0.0647705, 0.0787175,
)

WEIGHTS_6_SM07 = (0.0766, 0.1909, 0.0592, 0.1368, 0.3853, 0.1530)
WEIGHTS_6_SM00 = (0.0766, 0.1909, 0.0592, 0.1368, 0.3853, 0.1512)


def get_official_specs() -> Dict[str, NS2010Spec]:
    return {
        "one_sector_mean_sm0": NS2010Spec(
            name="one_sector_mean_sm0", sm=0.0, K=(0.0122,), sigma_eps=(0.045,),
            rho=(0.7,), weights=(1.0,), rad_shift=0.008, slope=2, levelshift=3,
            agridsize=40, rpgridsize=400, radgridsize=50, max_it_on_g=100,
        ),
        "one_sector_mean_sm07": NS2010Spec(
            name="one_sector_mean_sm07", sm=0.7, K=(0.0033,), sigma_eps=(0.046,),
            rho=(0.7,), weights=(1.0,), rad_shift=0.008, slope=2, levelshift=3,
            agridsize=40, rpgridsize=400, radgridsize=50, max_it_on_g=100,
        ),
        "one_sector_median_sm0": NS2010Spec(
            name="one_sector_median_sm0", sm=0.0, K=(0.027,), sigma_eps=(0.041,),
            rho=(0.7,), weights=(1.0,), rad_shift=0.008, slope=2, levelshift=3,
            agridsize=40, rpgridsize=400, radgridsize=50, max_it_on_g=100,
        ),
        "one_sector_median_sm07": NS2010Spec(
            name="one_sector_median_sm07", sm=0.7, K=(0.00735,), sigma_eps=(0.0415,),
            rho=(0.7,), weights=(1.0,), rad_shift=0.008, slope=2, levelshift=3,
            agridsize=40, rpgridsize=400, radgridsize=50, max_it_on_g=100,
        ),
        "six_sector_sm0": NS2010Spec(
            name="six_sector_sm0", sm=0.0,
            K=(0.000070, 0.01157, 0.0353, 0.036, 0.0247, 0.066),
            sigma_eps=(0.0519, 0.0689, 0.0935, 0.0565, 0.0395, 0.053),
            rho=(0.7,) * 6, weights=WEIGHTS_6_SM00,
            rad_shift=0.5 * 0.0028 + 0.003, slope=2, levelshift=3,
            agridsize=60, rpgridsize=1200, radgridsize=60, max_it_on_g=60,
        ),
        "six_sector_sm07": NS2010Spec(
            name="six_sector_sm07", sm=0.7,
            K=(0.0000202, 0.00327, 0.0101, 0.01025, 0.00705, 0.01869),
            sigma_eps=(0.0519, 0.0689, 0.0937, 0.0568, 0.0399, 0.0532),
            rho=(0.7,) * 6, weights=WEIGHTS_6_SM07,
            rad_shift=0.021, slope=4, levelshift=2,
            agridsize=60, rpgridsize=1200, radgridsize=60, max_it_on_g=60,
        ),
        "fourteen_sector_sm0": NS2010Spec(
            name="fourteen_sector_sm0", sm=0.0,
            K=(0.000070, 0.00254, 0.0252, 0.0355, 0.0128, 0.0025, 0.0355,
               0.017, 0.047, 0.0375, 0.049, 0.04, 0.115, 0.17),
            sigma_eps=(0.0519, 0.0458, 0.1299, 0.091, 0.0477, 0.02, 0.056,
                       0.0304, 0.048, 0.0410, 0.048, 0.0365, 0.0605, 0.0675),
            rho=(0.7,) * 14, weights=WEIGHTS_14,
            rad_shift=0.5 * 0.0028 + 0.003, slope=3, levelshift=2,
            agridsize=150, rpgridsize=600, radgridsize=60, max_it_on_g=60,
        ),
        "fourteen_sector_sm07": NS2010Spec(
            name="fourteen_sector_sm07", sm=0.7,
            K=(0.00002, 0.000715, 0.00712, 0.01009, 0.00368, 0.000707, 0.01005,
               0.0048, 0.0132, 0.0104, 0.01395, 0.0111, 0.0315, 0.0462),
            sigma_eps=(0.0519, 0.0458, 0.1292, 0.091, 0.0483, 0.0208, 0.0566,
                       0.0315, 0.0485, 0.0415, 0.0488, 0.0375, 0.0606, 0.0679),
            rho=(0.7,) * 14, weights=WEIGHTS_14,
            rad_shift=0.01875, slope=5, levelshift=2,
            agridsize=150, rpgridsize=400, radgridsize=60, max_it_on_g=60,
        ),
    }


def equivalent_psi_rev_from_ns_code(spec: NS2010Spec) -> Tuple[float, ...]:
    """把官方 K_j 按弹性稳态“菜单成本 / 总营收”占比等价换算为正文 Y_t=C_t+M_t 口径下的 psi_rev_j。

    官方代码 sm>0 时营收尺度为 exp(rad+m) = C*M，sm=0 时为 C；在 c* = log C* 处两种口径的
    菜单成本占营收比例严格相等。
    """
    from dataclasses import replace as _replace
    env = build_steady_state_and_grids(_replace(spec, scale_mode="ns2010_code", psi_rev_override=None))
    rev_matlab = (env["FlexSSC"] * env["FlexSSM"]) if spec.sm > 0.0 else env["FlexSSC"]
    return tuple(
        float(env["omega2"] * (k_j * env["FlexSSY"]) * (env["FlexSSC"] ** spec.gamma) / rev_matlab)
        for k_j in spec.K
    )


def make_track_a_spec(key: str) -> NS2010Spec:
    """Track A：官方 2021 勘误 MATLAB 代码逐字复现（三处隐患全部保留 + 外层迭代细节逐字对齐）。"""
    from dataclasses import replace as _replace
    return _replace(
        get_official_specs()[key], name=f"{key}__verbatim",
        scale_mode="ns2010_code", sdf_mode="matlab_literal",
        policy_extra_beta=True, strict_matlab=True, psi_rev_override=None,
    )


def make_track_b_spec(key: str) -> NS2010Spec:
    """Track B：修正三处隐患（Y_t=C_t+M_t、下期通胀 G(j) 贴现、去除多余 beta），菜单成本按稳态营收占比等价换算。"""
    from dataclasses import replace as _replace
    base = get_official_specs()[key]
    return _replace(
        base, name=f"{key}__corrected",
        scale_mode="econ_exact", sdf_mode="exact_econ",
        policy_extra_beta=False, strict_matlab=False,
        psi_rev_override=equivalent_psi_rev_from_ns_code(base),
    )


def _matlab_mod(x: float, y: float) -> float:
    return x - math.floor(x / y) * y


def tauchen_proba(rho: float, sigma_eps: float, a: np.ndarray) -> np.ndarray:
    """严格对齐 CreateProba.m 的 Tauchen 转移矩阵。"""
    n = a.shape[0]
    mid = 0.5 * (a[:-1] + a[1:])
    z = (mid[None, :] - (rho * a)[:, None]) / sigma_eps
    cdf = ndtr(z)
    P = np.empty((n, n), dtype=np.float64)
    P[:, 0] = cdf[:, 0]
    P[:, 1:-1] = cdf[:, 1:] - cdf[:, :-1]
    P[:, -1] = 1.0 - cdf[:, -1]
    P[P <= 1e-6] = 0.0
    P /= P.sum(axis=1, keepdims=True)
    return np.ascontiguousarray(P)


def tauchen_prob_ngr(mu: float, sigma_eta: float, rad: np.ndarray) -> np.ndarray:
    """严格对齐 CreateProbNgr.m 的名义总需求转移矩阵。"""
    n = rad.shape[0]
    mid = 0.5 * (rad[:-1] + rad[1:])
    z = (mid[None, :] - (rad + mu)[:, None]) / sigma_eta
    cdf = ndtr(z)
    P = np.empty((n, n), dtype=np.float64)
    P[:, 0] = cdf[:, 0]
    P[:, 1:-1] = cdf[:, 1:] - cdf[:, :-1]
    P[:, -1] = 1.0 - cdf[:, -1]
    P[P <= 1e-6] = 0.0
    P /= P.sum(axis=1, keepdims=True)
    return np.ascontiguousarray(P)


def _nonzero_bounds(P: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    n = P.shape[0]
    lo = np.zeros(n, dtype=np.int32)
    hi = np.zeros(n, dtype=np.int32)
    for i in range(n):
        nz = np.flatnonzero(P[i] > 0.0)
        if nz.size == 0:
            lo[i], hi[i] = 0, 1
        else:
            lo[i], hi[i] = int(nz[0]), int(nz[-1]) + 1
    return lo, hi


@nb.njit(parallel=True, cache=True)
def _vfi_step_ns2010(
    rPi: np.ndarray,          # (N_rad, N_a, N_rp)
    menucost: np.ndarray,     # (N_rad,)
    ErV_old: np.ndarray,      # (N_rad, N_a, N_rp)
    Proba: np.ndarray,        # (N_a, N_a)
    pa_lo: np.ndarray,
    pa_hi: np.ndarray,
    ProbNgrNew: np.ndarray,   # (N_rad, N_rad)
    pn_lo: np.ndarray,
    pn_hi: np.ndarray,
    g_shift: np.ndarray,      # (N_rad,) int32
    beta: float,
    V_choice: np.ndarray,     # scratch (N_rad, N_a, N_rp)
    W_a: np.ndarray,          # scratch (N_rad, N_a, N_rp)
    ErV_new: np.ndarray,      # output (N_rad, N_a, N_rp)
) -> Tuple[float, float]:
    n_rad, n_a, n_rp = rPi.shape

    # Step 1: Optimal choice (adjust vs stay)
    for ir in nb.prange(n_rad):
        mc = menucost[ir]
        for ia in range(n_a):
            best_ch = -1e300
            for irp in range(n_rp):
                v = rPi[ir, ia, irp] - mc + ErV_old[ir, ia, irp]
                if v > best_ch:
                    best_ch = v
            for irp in range(n_rp):
                v_nc = rPi[ir, ia, irp] + ErV_old[ir, ia, irp]
                V_choice[ir, ia, irp] = best_ch if best_ch > v_nc else v_nc

    # Step 2: Expectation over idiosyncratic productivity a'
    for ir in nb.prange(n_rad):
        for ia in range(n_a):
            j0 = pa_lo[ia]
            j1 = pa_hi[ia]
            for irp in range(n_rp):
                s = 0.0
                for ja in range(j0, j1):
                    s += Proba[ia, ja] * V_choice[ir, ja, irp]
                W_a[ir, ia, irp] = s

    # Step 3: Apply G-shift and expectation over nominal demand growth + SDF
    for ir in nb.prange(n_rad):
        k0 = pn_lo[ir]
        k1 = pn_hi[ir]
        for ia in range(n_a):
            for irp in range(n_rp):
                s = 0.0
                for jr in range(k0, k1):
                    sh = g_shift[jr]
                    irp_p = irp - sh
                    if irp_p < 0:
                        irp_p = 0
                    elif irp_p >= n_rp:
                        irp_p = n_rp - 1
                    jr_p = jr - sh
                    if jr_p < 0:
                        jr_p = 0
                    elif jr_p >= n_rad:
                        jr_p = n_rad - 1
                    s += ProbNgrNew[ir, jr] * W_a[jr_p, ia, irp_p]
                ErV_new[ir, ia, irp] = beta * s

    # Compute max/min difference for MacQueen-Porteus bounds
    d_max = -1e300
    d_min = 1e300
    for ir in range(n_rad):
        for ia in range(n_a):
            for irp in range(n_rp):
                d = ErV_new[ir, ia, irp] - ErV_old[ir, ia, irp]
                if d > d_max:
                    d_max = d
                if d < d_min:
                    d_min = d
    return d_max, d_min


@nb.njit(parallel=True, cache=True)
def _extract_policy_ns2010(
    rPi: np.ndarray,
    menucost: np.ndarray,
    ErV: np.ndarray,
    extra_beta: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """提取最优离散索引策略 F_idx (N_rad, N_a, N_rp) 与价值函数 rV。"""
    n_rad, n_a, n_rp = rPi.shape
    F_idx = np.empty((n_rad, n_a, n_rp), dtype=np.int32)
    rV = np.empty((n_rad, n_a, n_rp), dtype=np.float64)
    for ir in nb.prange(n_rad):
        mc = menucost[ir]
        for ia in range(n_a):
            best_ch = -1e300
            best_k = 0
            for irp in range(n_rp):
                v = rPi[ir, ia, irp] - mc + extra_beta * ErV[ir, ia, irp]
                if v > best_ch:
                    best_ch = v
                    best_k = irp
            for irp in range(n_rp):
                v_nc = rPi[ir, ia, irp] + extra_beta * ErV[ir, ia, irp]
                if best_ch > v_nc:
                    F_idx[ir, ia, irp] = best_k
                    rV[ir, ia, irp] = best_ch
                else:
                    F_idx[ir, ia, irp] = irp
                    rV[ir, ia, irp] = v_nc
    return rV, F_idx


@nb.njit(parallel=True, cache=True)
def _stadist_step_ns2010(
    Q_old: np.ndarray,       # (N_rad, N_a, N_rp)
    F_idx: np.ndarray,       # (N_rad, N_a, N_rp) int32
    Proba: np.ndarray,       # (N_a, N_a)
    pa_lo: np.ndarray,
    pa_hi: np.ndarray,
    ProbNgr: np.ndarray,     # (N_rad, N_rad)
    pn_lo: np.ndarray,
    pn_hi: np.ndarray,
    g_shift: np.ndarray,     # (N_rad,) int32
    Q_f: np.ndarray,         # scratch (N_rad, N_a, N_rp)
    Q_a: np.ndarray,         # scratch (N_rad, N_a, N_rp)
    Q_preG: np.ndarray,      # output pre-inflation dist (N_rad, N_a, N_rp)
    Q_new: np.ndarray,       # output post-inflation dist (N_rad, N_a, N_rp)
) -> float:
    n_rad, n_a, n_rp = Q_old.shape

    # 1. Apply F
    for ir in nb.prange(n_rad):
        for ia in range(n_a):
            for irp in range(n_rp):
                Q_f[ir, ia, irp] = 0.0
            for irp in range(n_rp):
                q = Q_old[ir, ia, irp]
                if q > 0.0:
                    Q_f[ir, ia, F_idx[ir, ia, irp]] += q

    # 2. Apply Proba (forward push along a)
    for ir in nb.prange(n_rad):
        for ja in range(n_a):
            for irp in range(n_rp):
                Q_a[ir, ja, irp] = 0.0
        for ia in range(n_a):
            j0 = pa_lo[ia]
            j1 = pa_hi[ia]
            for irp in range(n_rp):
                q = Q_f[ir, ia, irp]
                if q > 0.0:
                    for ja in range(j0, j1):
                        Q_a[ir, ja, irp] += q * Proba[ia, ja]

    # 3. Apply ProbNgr (forward push along rad -> pre-inflation distribution Q_preG)
    for jr in nb.prange(n_rad):
        for ja in range(n_a):
            for irp in range(n_rp):
                Q_preG[jr, ja, irp] = 0.0
    for ja in nb.prange(n_a):
        for ir in range(n_rad):
            k0 = pn_lo[ir]
            k1 = pn_hi[ir]
            for irp in range(n_rp):
                q = Q_a[ir, ja, irp]
                if q > 0.0:
                    for jr in range(k0, k1):
                        Q_preG[jr, ja, irp] += q * ProbNgr[ir, jr]

    # 4. Apply G-shift (inflation divides both rp and rad)
    for jr in nb.prange(n_rad):
        for ja in range(n_a):
            for irp in range(n_rp):
                Q_new[jr, ja, irp] = 0.0
    for ja in nb.prange(n_a):
        for jr in range(n_rad):
            sh = g_shift[jr]
            jr_p = jr - sh
            if jr_p < 0:
                jr_p = 0
            elif jr_p >= n_rad:
                jr_p = n_rad - 1
            for irp in range(n_rp):
                q = Q_preG[jr, ja, irp]
                if q > 0.0:
                    irp_p = irp - sh
                    if irp_p < 0:
                        irp_p = 0
                    elif irp_p >= n_rp:
                        irp_p = n_rp - 1
                    Q_new[jr_p, ja, irp_p] += q

    sup_dif = 0.0
    for ir in range(n_rad):
        for ia in range(n_a):
            for irp in range(n_rp):
                d = abs(Q_new[ir, ia, irp] - Q_old[ir, ia, irp])
                if d > sup_dif:
                    sup_dif = d
    return sup_dif


@nb.njit(parallel=True, cache=True)
def _compute_sector_price_sums(
    Q_preG: np.ndarray,      # (N_rad, N_a, N_rp)
    F_idx: np.ndarray,       # (N_rad, N_a, N_rp) int32
    exp_rp_1mtheta: np.ndarray,  # (N_rp,)
    g_shift: np.ndarray,     # (N_rad,) int32
) -> Tuple[np.ndarray, np.ndarray]:
    n_rad, n_a, n_rp = Q_preG.shape
    w_sec = np.zeros(n_rad, dtype=np.float64)
    sf_sec = np.zeros(n_rad, dtype=np.float64)
    for jr in nb.prange(n_rad):
        sh = g_shift[jr]
        jr_p = jr - sh
        if jr_p < 0:
            jr_p = 0
        elif jr_p >= n_rad:
            jr_p = n_rad - 1
        sw = 0.0
        sf = 0.0
        for ja in range(n_a):
            for irp in range(n_rp):
                q = Q_preG[jr, ja, irp]
                if q > 0.0:
                    irp_p = irp - sh
                    if irp_p < 0:
                        irp_p = 0
                    elif irp_p >= n_rp:
                        irp_p = n_rp - 1
                    f_k = F_idx[jr_p, ja, irp_p]
                    sw += q
                    sf += q * exp_rp_1mtheta[f_k]
        w_sec[jr] = sw
        sf_sec[jr] = sf
    return w_sec, sf_sec


def ep_kernel_smooth(hh: float, xx: np.ndarray, yy: np.ndarray, xxsmooth: np.ndarray) -> np.ndarray:
    """对齐 KernelSmoother.m + ep_kernel.m 的 Epanechnikov 核平滑。"""
    u = (xxsmooth[:, None] - xx[None, :]) / hh
    w = np.where(np.abs(u) <= 1.0, 0.75 * (1.0 - u * u), 0.0)
    sw = w.sum(axis=1)
    return (w @ yy) / sw


def build_steady_state_and_grids(spec: NS2010Spec) -> dict:
    theta, psi, gamma, sm = spec.theta, spec.psi, spec.gamma, spec.sm
    FlexSSL = spec.flex_ss_l
    par1_ss = sm * (theta - 1.0) / (theta - sm * (theta - 1.0)) if sm > 0.0 else 0.0
    if sm > 0.0:
        FlexSSC = FlexSSL * (par1_ss ** (sm / (1.0 - sm))) * ((1.0 + par1_ss) ** (-1.0 / (1.0 - sm)))
        FlexSSM = par1_ss * FlexSSC
    else:
        FlexSSC = FlexSSL
        FlexSSM = 0.0
    FlexSSY = FlexSSC + FlexSSM

    omega = ((theta - 1.0) / theta) * (1.0 - sm) * (1.0 + par1_ss) * (FlexSSL ** (-psi - 1.0)) * (FlexSSC ** (1.0 - gamma))
    omega2 = omega * (FlexSSL ** psi)

    log_L_ss = math.log(FlexSSL)
    log_C_ss = math.log(FlexSSC)
    log_M_ss = math.log(FlexSSM) if sm > 0.0 else 0.0
    log_Y_ss = math.log(FlexSSY)

    # Grids matching ge1Basic.m / geNBasic.m exactly
    sig_arr = np.asarray(spec.sigma_eps, dtype=np.float64)
    rho_arr = np.asarray(spec.rho, dtype=np.float64)
    max_unc = float(np.max(sig_arr / np.sqrt(1.0 - rho_arr ** 2)))
    amax = spec.trunc_eps * max_unc
    amin = -spec.trunc_eps * max_unc
    raw_ainc = (amax - amin) / (spec.agridsize - 1)
    ainc = raw_ainc - _matlab_mod(raw_ainc, 1e-5)
    amin = amin - _matlab_mod(amin, 1e-5)
    a = amin + ainc * np.arange(spec.agridsize, dtype=np.float64)
    amax = float(a[-1])

    pimult = 200.0
    rpmax = max(0.15, -amin * (1.0 + pimult * abs(spec.mu)))
    rpmin = min(-0.15, -amax * (1.0 + pimult * abs(spec.mu)))
    raw_rpinc = (rpmax - rpmin) / (spec.rpgridsize - 1)
    rpinc = raw_rpinc - _matlab_mod(raw_rpinc, 1e-5)
    rpmin = rpmin - _matlab_mod(rpmin, 1e-5)
    rp = rpmin + rpinc * np.arange(spec.rpgridsize, dtype=np.float64)

    radmin = log_C_ss - (spec.radgridsize / 2.0) * rpinc + spec.rad_shift
    rad = radmin + rpinc * np.arange(spec.radgridsize, dtype=np.float64)

    # Initial step guess G (strictly integer multiples of rpinc)
    g_shift = np.zeros(spec.radgridsize, dtype=np.int32)
    base_step = -int(math.floor(spec.radgridsize / (2.0 * spec.slope))) + spec.levelshift
    g_shift[0] = base_step
    for ii in range(1, spec.radgridsize):
        # MATLAB 1-based mod(ii+1, slope) == 0
        g_shift[ii] = g_shift[ii - 1] + (1 if ((ii + 1) % spec.slope == 0) else 0)

    # Profit matrix (N_rad, N_a, N_rp)
    p1 = psi + 1.0
    p2 = gamma
    p3 = FlexSSC / FlexSSY
    p4 = (FlexSSM / FlexSSY) - sm
    p5 = 1.0 - sm

    if sm > 0.0:
        l_rad = log_L_ss + (p3 + p2 * p4) / (p5 - p1 * p4) * (rad - log_C_ss)
        m_rad = log_M_ss + p1 * (l_rad - log_L_ss) + p2 * (rad - log_C_ss)
    else:
        l_rad = log_L_ss + (rad - log_C_ss)
        m_rad = np.zeros_like(rad)

    if spec.scale_mode == "ns2010_code":
        Y_rad = np.exp(rad + m_rad)
    elif spec.scale_mode == "econ_exact":
        Y_rad = np.exp(rad) + (np.exp(m_rad) if sm > 0.0 else 0.0)
    else:
        raise ValueError(f"Unknown scale_mode: {spec.scale_mode}")

    kappa = ((1.0 - sm) ** (sm - 1.0)) * ((sm ** (-sm)) if sm > 0.0 else 1.0)
    mc_macro_rad = kappa * (omega ** (1.0 - sm)) * (np.exp(l_rad) ** (psi * (1.0 - sm))) * (np.exp(rad) ** (gamma * (1.0 - sm)))

    exp_rp_1m = np.exp((1.0 - theta) * rp)
    exp_rp_m = np.exp(-theta * rp)
    exp_ma = np.exp(-a)

    # rPi[ir, ia, irp]
    rPi = (
        Y_rad[:, None, None] * exp_rp_1m[None, None, :]
        - (Y_rad * mc_macro_rad)[:, None, None] * exp_ma[None, :, None] * exp_rp_m[None, None, :]
    )
    rPi = np.ascontiguousarray(rPi, dtype=np.float64)

    # Sector menu costs (N_sectors, N_rad)
    n_sec = len(spec.K)
    menucosts = np.empty((n_sec, spec.radgridsize), dtype=np.float64)
    if spec.scale_mode == "econ_exact" and sm > 0.0 and spec.psi_rev_override is None:
        raise ValueError(
            "scale_mode='econ_exact' with sm>0 requires psi_rev_override; "
            "official K is calibrated to the exp(rad+m) revenue scale (use make_track_b_spec)."
        )
    for j in range(n_sec):
        if spec.scale_mode == "econ_exact" and spec.psi_rev_override is not None:
            menucosts[j] = spec.psi_rev_override[j] * FlexSSY * ((np.exp(rad) / FlexSSC) ** gamma)
        else:
            K_eff = spec.K[j] * FlexSSY
            menucosts[j] = omega2 * K_eff * (np.exp(rad) ** gamma)

    # Transition matrices
    Probas = [tauchen_proba(spec.rho[j], spec.sigma_eps[j], a) for j in range(n_sec)]
    ProbNgr = tauchen_prob_ngr(spec.mu, spec.sigma_eta, rad)

    return {
        "FlexSSL": FlexSSL, "FlexSSC": FlexSSC, "FlexSSM": FlexSSM, "FlexSSY": FlexSSY,
        "log_C_ss": log_C_ss, "log_Y_ss": log_Y_ss, "omega": omega, "omega2": omega2,
        "a": a, "rp": rp, "rad": rad, "rpinc": rpinc, "g_shift_init": g_shift,
        "rPi": rPi, "menucosts": menucosts, "Probas": Probas, "ProbNgr": ProbNgr,
        "Y_rad": Y_rad, "mc_macro_rad": mc_macro_rad,
    }


def _compute_prob_ngr_new(
    ProbNgr: np.ndarray,
    rad: np.ndarray,
    g_shift: np.ndarray,
    gamma: float,
    sdf_mode: str,
) -> np.ndarray:
    """2021 勘误修正版随机贴现因子加权转移矩阵。"""
    n_rad = rad.shape[0]
    exp_rad = np.exp(rad)
    idx = np.arange(n_rad, dtype=np.int32)
    if sdf_mode == "exact_econ":
        jr_post = np.clip(idx - g_shift, 0, n_rad - 1)
        # RMU[ir, jr] = (C_{t+1}(jr_post) / C_t(ir))^(-gamma)
        rmu = (exp_rad[jr_post][None, :] / exp_rad[:, None]) ** (-gamma)
    elif sdf_mode == "matlab_literal":
        # Literal CalculateGradInd.m: rad2Value(i, j) = rad(j) - G(i)
        j_post = np.clip(idx[None, :] - g_shift[:, None], 0, n_rad - 1)
        rmu = (exp_rad[j_post] / exp_rad[:, None]) ** (-gamma)
    else:
        raise ValueError(f"Unknown sdf_mode: {sdf_mode}")
    return np.ascontiguousarray(ProbNgr * rmu, dtype=np.float64)


def _update_g_shift(
    g_shift_old: np.ndarray,
    g_err: np.ndarray,
    w_zero: np.ndarray,
    rpinc: float,
    g_move_old: np.ndarray,
    rng: np.random.Generator,
    is_single_sector: bool,
    strict_matlab: bool = False,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """忠实对齐 UpdateG.m / UpdateGMultiSector.m 的阶梯感知律更新。"""
    n = g_shift_old.shape[0]
    G_old = g_shift_old.astype(np.float64) * rpinc

    GstepH = np.zeros(n, dtype=bool)
    GstepH[1:] = np.abs(G_old[:-1] - G_old[1:]) > 0.5 * rpinc
    GstepH[0] = True

    GstepL = np.zeros(n, dtype=bool)
    GstepL[:-1] = np.abs(G_old[:-1] - G_old[1:]) > 0.5 * rpinc
    GstepL[-1] = True

    GmoveU = (g_err > rpinc / 1.6) & GstepL
    GmoveD = (g_err < -rpinc / 1.6) & GstepH

    GmoveTD = np.zeros(n, dtype=bool)
    GmoveBU = np.zeros(n, dtype=bool)
    if is_single_sector:
        # Handle zero-mass edges as in UpdateG.m
        GzerosT = np.zeros(n, dtype=bool)
        if w_zero[0]:
            GzerosT[0] = True
            lastT = 0
            for ii in range(1, n):
                if w_zero[ii] or w_zero[ii - 1]:
                    GzerosT[ii] = True
                    lastT = ii
                else:
                    break
            if g_err[lastT] < -rpinc / 1.6:
                GmoveTD = GzerosT
        GzerosB = np.zeros(n, dtype=bool)
        if w_zero[-1]:
            GzerosB[-1] = True
            firstB = n - 1
            for ii in range(1, n):
                idx = n - 1 - ii
                if w_zero[idx] or w_zero[idx + 1]:
                    GzerosB[idx] = True
                    firstB = idx
                else:
                    break
            if g_err[firstB] > rpinc / 1.6:
                GmoveBU = GzerosB

    GmoveUshift = np.zeros(n, dtype=bool)
    GmoveUshift[1:] = GmoveU[:-1]
    GmoveDshift = np.zeros(n, dtype=bool)
    GmoveDshift[:-1] = GmoveD[1:]

    MoveUp = GmoveU & (~GmoveDshift)
    MoveDw = GmoveD & (~GmoveUshift)

    while MoveUp.sum() > n / 5.0:
        MoveUp = MoveUp & (rng.random(n) > 0.25)
    while MoveDw.sum() > n / 5.0:
        MoveDw = MoveDw & (rng.random(n) > 0.25)

    MoveUp = MoveUp | GmoveBU
    MoveDw = MoveDw | GmoveTD

    g_move = MoveUp.astype(np.int32) - MoveDw.astype(np.int32)
    if np.max(np.abs(g_move + g_move_old)) == 0:
        g_move[:] = 0

    g_shift_new = g_shift_old + g_move
    if strict_matlab:
        # UpdateG.m / UpdateGMultiSector.m: supDifG = max|G_err|，无移动则置 0；
        # 外层在 supDifG < 0.99*rpinc 时退出（即便本轮刚移动了格点）
        sup_dif = float(np.max(np.abs(g_err))) if np.any(g_move != 0) else 0.0
    else:
        # 只要有格点移动就继续迭代，保证最终 (G, F, Q) 严格自洽
        sup_dif = max(float(np.max(np.abs(g_err))), rpinc) if np.any(g_move != 0) else 0.0
    return g_shift_new, g_move, sup_dif


def solve_ns2010_ge(spec: NS2010Spec, seed: int = 0, verbose: bool = True) -> dict:
    """求解 Model A (单部门) 或 Model B (多部门) NS (2010, QJE) 2021 勘误一般均衡。"""
    t0 = time.perf_counter()
    env = build_steady_state_and_grids(spec)
    a, rp, rad, rpinc = env["a"], env["rp"], env["rad"], env["rpinc"]
    rPi, menucosts = env["rPi"], env["menucosts"]
    Probas, ProbNgr = env["Probas"], env["ProbNgr"]
    n_sec = len(spec.K)
    weights = np.asarray(spec.weights, dtype=np.float64)
    weights = weights / weights.sum()

    n_rad, n_a, n_rp = rPi.shape
    ssize = n_rad * n_a * n_rp
    is_single = (n_sec == 1)

    pa_bounds = [_nonzero_bounds(P) for P in Probas]
    pn_lo, pn_hi = _nonzero_bounds(ProbNgr)

    # Tolerances matching ge1Basic.m / geNBasic.m
    # MATLAB 1-based rPi3d(floor(N_a/2), floor(N_rp/2), floor(N_rad/2)) -> 0-based 各维 N//2 - 1
    mid_pi = rPi[n_rad // 2 - 1, n_a // 2 - 1, n_rp // 2 - 1]
    tol_v = (0.001 if is_single else 0.005) * abs(mid_pi) / (1.0 - spec.beta)
    tol_q = (1.0 / ssize) / (15.0 if is_single else 10.0)

    init_v = 1.5 * max(0.0, float(np.mean(rPi)) / (1.0 - spec.beta))
    ErVs = [np.full((n_rad, n_a, n_rp), init_v, dtype=np.float64) for _ in range(n_sec)]
    Qs = [np.full((n_rad, n_a, n_rp), 1.0 / ssize, dtype=np.float64) for _ in range(n_sec)]
    F_idxs = [np.zeros((n_rad, n_a, n_rp), dtype=np.int32) for _ in range(n_sec)]
    rVs = [np.zeros((n_rad, n_a, n_rp), dtype=np.float64) for _ in range(n_sec)]

    # Reusable scratch arrays
    V_choice = np.empty((n_rad, n_a, n_rp), dtype=np.float64)
    W_a = np.empty((n_rad, n_a, n_rp), dtype=np.float64)
    ErV_tmp = np.empty((n_rad, n_a, n_rp), dtype=np.float64)
    Q_f = np.empty((n_rad, n_a, n_rp), dtype=np.float64)
    Q_a = np.empty((n_rad, n_a, n_rp), dtype=np.float64)
    Q_preGs = [np.empty((n_rad, n_a, n_rp), dtype=np.float64) for _ in range(n_sec)]
    Q_tmp = np.empty((n_rad, n_a, n_rp), dtype=np.float64)

    g_shift = env["g_shift_init"].copy()
    g_move_old = np.zeros(n_rad, dtype=np.int32)
    exp_rp_1m = np.ascontiguousarray(np.exp((1.0 - spec.theta) * rp), dtype=np.float64)
    # MATLAB rand 与 numpy RandomState 在相同 MT19937 种子下逐位同流
    rng = np.random.RandomState(5489) if spec.strict_matlab else np.random.default_rng(seed)

    use_extra_beta = (spec.scale_mode == "ns2010_code") if spec.policy_extra_beta is None else bool(spec.policy_extra_beta)
    extra_beta = spec.beta if use_extra_beta else 1.0
    g_err = np.zeros(n_rad, dtype=np.float64)
    outer_iters = 0

    for it in range(1, spec.max_it_on_g + 1):
        outer_iters = it
        ProbNgrNew = _compute_prob_ngr_new(ProbNgr, rad, g_shift, spec.gamma, spec.sdf_mode)

        # 1. VFI for each sector
        for j in range(n_sec):
            pa_lo, pa_hi = pa_bounds[j]
            erv = ErVs[j]
            v_subopt = 4.0 * tol_v
            v_adj = 0.0
            v_it = 0
            while v_subopt * 0.5 > tol_v and v_it < 1500:
                d_max, d_min = _vfi_step_ns2010(
                    rPi, menucosts[j], erv, Probas[j], pa_lo, pa_hi,
                    ProbNgrNew, pn_lo, pn_hi, g_shift, spec.beta,
                    V_choice, W_a, ErV_tmp,
                )
                erv, ErV_tmp = ErV_tmp, erv
                v_dif_max = (spec.beta / (1.0 - spec.beta)) * d_max
                v_dif_min = (spec.beta / (1.0 - spec.beta)) * d_min
                v_subopt = v_dif_max - v_dif_min
                v_adj = 0.5 * (v_dif_max + v_dif_min)
                v_it += 1
            erv += v_adj
            rVs[j], F_idxs[j] = _extract_policy_ns2010(rPi, menucosts[j], erv, extra_beta)
            # 对齐 EqSolverGE1Basic.m L30 / EqSolverGeNBasic.m L33：下一轮 VFI 以上一轮返回的 rV 热启动
            ErVs[j] = rVs[j].copy()
            if it == 1 and j + 1 < n_sec:
                ErVs[j + 1][:] = rVs[j]

        # 2. Stationary distribution for each sector
        for j in range(n_sec):
            pa_lo, pa_hi = pa_bounds[j]
            q_cur = Qs[j]
            q_it = 0
            sup_q = 2.0 * tol_q
            while sup_q > tol_q and q_it < 2500:
                sup_q = _stadist_step_ns2010(
                    q_cur, F_idxs[j], Probas[j], pa_lo, pa_hi,
                    ProbNgr, pn_lo, pn_hi, g_shift,
                    Q_f, Q_a, Q_preGs[j], Q_tmp,
                )
                q_cur, Q_tmp = Q_tmp, q_cur
                q_it += 1
            Qs[j] = q_cur
            # 对齐 UpdateG.m：用收敛后的 Q 重新前推一次得到当期 Q_preG（循环末步的 Q_preG 滞后一步）
            _stadist_step_ns2010(
                Qs[j], F_idxs[j], Probas[j], pa_lo, pa_hi,
                ProbNgr, pn_lo, pn_hi, g_shift,
                Q_f, Q_a, Q_preGs[j], Q_tmp,
            )
            if it == 1 and j + 1 < n_sec:
                Qs[j + 1][:] = q_cur

        # 3. Aggregate price index error on pre-inflation distribution Q_preG
        tot_w = np.zeros(n_rad, dtype=np.float64)
        tot_sf = np.zeros(n_rad, dtype=np.float64)
        for j in range(n_sec):
            w_s, sf_s = _compute_sector_price_sums(Q_preGs[j], F_idxs[j], exp_rp_1m, g_shift)
            tot_w += weights[j] * w_s
            tot_sf += weights[j] * sf_s

        w_zero = tot_w < 1e-10
        sf_zero = tot_sf < 1e-10
        safe_w = np.where(w_zero, 1.0, tot_w)
        safe_sf = np.where(sf_zero, 1.0, tot_sf)
        g_err = np.log((safe_sf / safe_w) ** (1.0 / (1.0 - spec.theta)))
        g_err = np.where(w_zero | sf_zero, 0.0, g_err)

        g_shift_new, g_move, sup_dif = _update_g_shift(
            g_shift, g_err, w_zero, rpinc, g_move_old, rng, is_single, spec.strict_matlab,
        )
        g_move_old = g_move
        g_shift = g_shift_new

        if verbose:
            q_rad = sum(weights[j] * Qs[j].sum(axis=(1, 2)) for j in range(n_sec))
            var_q = float(np.sum(q_rad * (rad - float(np.sum(q_rad * rad))) ** 2)) * 1e4
            print(f"  [{spec.name}] KS iter {it:2d}: max|G_err|={np.max(np.abs(g_err)):.5f} "
                  f"(rpinc={rpinc:.5f}), moves={int(np.sum(g_move != 0)):2d}, VarQ={var_q:.4f}e-4", flush=True)

        if sup_dif < 0.99 * rpinc:
            break

    # Final GError on converged G
    G = g_shift.astype(np.float64) * rpinc
    tot_w = np.zeros(n_rad, dtype=np.float64)
    tot_sf = np.zeros(n_rad, dtype=np.float64)
    for j in range(n_sec):
        pa_lo, pa_hi = pa_bounds[j]
        _stadist_step_ns2010(
            Qs[j], F_idxs[j], Probas[j], pa_lo, pa_hi,
            ProbNgr, pn_lo, pn_hi, g_shift,
            Q_f, Q_a, Q_preGs[j], Q_tmp,
        )
        w_s, sf_s = _compute_sector_price_sums(Q_preGs[j], F_idxs[j], exp_rp_1m, g_shift)
        tot_w += weights[j] * w_s
        tot_sf += weights[j] * sf_s
    w_zero = tot_w < 1e-10
    sf_zero = tot_sf < 1e-10
    G_err_final = np.where(
        w_zero | sf_zero,
        0.0,
        np.log((np.where(sf_zero, 1.0, tot_sf) / np.where(w_zero, 1.0, tot_w)) ** (1.0 / (1.0 - spec.theta))),
    )

    # Sector & aggregate rigidity statistics (exact RigidityStats.m / RigidityStatsMultiSector.m)
    rp_idx_grid = np.arange(n_rp, dtype=np.int32)[None, None, :]
    sec_stats: List[dict] = []
    for j in range(n_sec):
        Fj = F_idxs[j]
        Qj = Qs[j]
        changed = Fj != rp_idx_grid
        inc = Fj > rp_idx_grid
        dec = Fj < rp_idx_grid
        freq = float(np.sum(Qj[changed]))
        freq_up = float(np.sum(Qj[inc]))
        freq_dw = float(np.sum(Qj[dec]))
        frac_up = freq_up / freq if freq > 0 else 0.5
        abs_dp = np.abs(rp[Fj] - rp[None, None, :])
        size_pc = float(np.sum(abs_dp * Qj)) / freq if freq > 0 else 0.0
        size_up = float(np.sum(abs_dp[inc] * Qj[inc])) / freq_up if freq_up > 0 else 0.0
        size_dw = float(np.sum(abs_dp[dec] * Qj[dec])) / freq_dw if freq_dw > 0 else 0.0
        sec_stats.append({
            "sector": j + 1,
            "weight": float(weights[j]),
            "K": float(spec.K[j]),
            "sigma_eps": float(spec.sigma_eps[j]),
            "freq": freq,
            "frac_up": frac_up,
            "size_pc": size_pc,
            "size_up": size_up,
            "size_dw": size_dw,
        })

    av_freq = float(sum(s["weight"] * s["freq"] for s in sec_stats))
    av_frac_up = float(sum(s["weight"] * s["frac_up"] for s in sec_stats))
    av_size_pc = float(sum(s["weight"] * s["size_pc"] for s in sec_stats))

    # Monetary non-neutrality: VarFromQ (stationary distribution) & SimboG (kernel-smoothed G)
    q_rad = sum(weights[j] * Qs[j].sum(axis=(1, 2)) for j in range(n_sec))
    e_rad = float(np.sum(q_rad * rad))
    var_c_q = float(np.sum(q_rad * (rad - e_rad) ** 2)) * 1e4
    sd_c_q = math.sqrt(var_c_q * 1e-4)

    burnin = 20 if spec.strict_matlab else 50
    sim_res = simulate_smoothed_g(
        rad=rad, G=G, G_error=G_err_final, mu=spec.mu, sigma_eta=spec.sigma_eta,
        n_sim=25000, burnin=burnin, seed=42,
    )
    # 大样本渐近口径，剔除 25,000 期有限样本蒙特卡洛波动
    sim_long = simulate_smoothed_g(
        rad=rad, G=G, G_error=G_err_final, mu=spec.mu, sigma_eta=spec.sigma_eta,
        n_sim=500000, burnin=burnin, seed=20260101,
    )

    # 1-sigma nominal demand impulse response from smoothed G
    irf = compute_nominal_irf_from_g(
        rad_smooth=sim_res["rad_smooth"], g_smooth=sim_res["g_smooth"],
        mu=spec.mu, shock_size=spec.sigma_eta, horizon=24,
    )

    elapsed = time.perf_counter() - t0
    if verbose:
        print(f"==> [{spec.name}] done in {elapsed:.1f}s ({outer_iters} KS iters): "
              f"freq={av_freq*100:.2f}%, size={av_size_pc*100:.2f}%, frac_up={av_frac_up*100:.1f}%, "
              f"VarQ={var_c_q:.4f}e-4, VarSim={sim_res['var_c_x1e4']:.4f}e-4")

    return {
        "spec": spec,
        "env": env,
        "G": G,
        "G_error": G_err_final,
        "g_shift": g_shift,
        "F_idxs": F_idxs,
        "Qs": Qs,
        "rVs": rVs,
        "q_rad": q_rad,
        "rad": rad,
        "rp": rp,
        "a": a,
        "weights": weights,
        "sector_stats": sec_stats,
        "summary": {
            "name": spec.name,
            "n_sectors": n_sec,
            "sm": spec.sm,
            "scale_mode": spec.scale_mode,
            "sdf_mode": spec.sdf_mode,
            "outer_iters": outer_iters,
            "solve_seconds": elapsed,
            "av_freq": av_freq,
            "av_size_pc": av_size_pc,
            "av_frac_up": av_frac_up,
            "var_c_q_x1e4": var_c_q,
            "sd_c_q": sd_c_q,
            "var_c_sim_x1e4": sim_res["var_c_x1e4"],
            "var_c_sim_long_x1e4": sim_long["var_c_x1e4"],
            "sd_c_sim": sim_res["sd_c"],
            "policy_extra_beta": bool(use_extra_beta),
            "strict_matlab": bool(spec.strict_matlab),
            "psi_rev": list(spec.psi_rev_override) if spec.psi_rev_override is not None else None,
            "max_abs_g_err": float(np.max(np.abs(G_err_final))),
            "weighted_abs_g_err": float(np.sum(q_rad * np.abs(G_err_final))),
            "ks_r2": sim_res["ks_r2"],
            "irf_c_pct": irf["irf_c_pct"],
            "irf_p_pct": irf["irf_p_pct"],
            "cum_output_mult": irf["cum_output_mult"],
            "half_life_months": irf["half_life_months"],
        },
        "sim_smooth": sim_res,
    }


def simulate_smoothed_g(
    rad: np.ndarray,
    G: np.ndarray,
    G_error: np.ndarray,
    mu: float,
    sigma_eta: float,
    n_sim: int = 25000,
    burnin: int = 50,
    nhh: float = 2.2,
    seed: int = 42,
) -> dict:
    """对齐 SimboG1S.m: Epanechnikov 核平滑 G+GError 后模拟 25,000 期产出方差。"""
    radinc = float(rad[1] - rad[0])
    hh = nhh * radinc
    add_n = int(math.floor(hh / radinc))
    g_plus = G + G_error

    rad_ext = [rad]
    g_ext = [g_plus]
    for i in range(1, add_n + 1):
        rad_ext.insert(0, np.array([rad[0] - i * radinc]))
        rad_ext.append(np.array([rad[-1] + i * radinc]))
        g_ext.insert(0, np.array([2.0 * g_plus[0] - g_plus[i]]))
        g_ext.append(np.array([2.0 * g_plus[-1] - g_plus[-1 - i]]))
    rad_long = np.concatenate(rad_ext)
    g_long = np.concatenate(g_ext)

    rad_smooth = np.linspace(float(rad[0]), float(rad[-1]), 4001)
    g_smooth = ep_kernel_smooth(hh, rad_long, g_long, rad_smooth)

    rng = np.random.default_rng(seed)
    n_tot = n_sim + burnin
    dS = mu + sigma_eta * rng.standard_normal(n_tot)
    S = np.cumsum(dS) + float(rad_smooth[len(rad_smooth) // 2])

    P = 0.0
    SP = np.empty(n_tot, dtype=np.float64)
    Pi = np.empty(n_tot, dtype=np.float64)
    for t in range(n_tot):
        spm = float(np.clip(S[t] - P, rad_smooth[0], rad_smooth[-1]))
        pi_t = float(np.interp(spm, rad_smooth, g_smooth))
        P += pi_t
        Pi[t] = pi_t
        SP[t] = S[t] - P

    SP_post = SP[burnin:]
    Pi_post = Pi[burnin:]
    var_c = float(np.var(SP_post, ddof=1)) * 1e4

    # Krusell-Smith R^2 on discrete grid support
    ss_res = float(np.sum(G_error ** 2))
    ss_tot = float(np.sum((g_plus - np.mean(g_plus)) ** 2))
    ks_r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-16 else 1.0

    return {
        "rad_smooth": rad_smooth,
        "g_smooth": g_smooth,
        "var_c_x1e4": var_c,
        "sd_c": math.sqrt(var_c * 1e-4),
        "pi_mean_ann_pct": float(np.mean(Pi_post)) * 1200.0,
        "pi_sd_monthly_pct": float(np.std(Pi_post, ddof=1)) * 100.0,
        "ks_r2": ks_r2,
    }


def compute_nominal_irf_from_g(
    rad_smooth: np.ndarray,
    g_smooth: np.ndarray,
    mu: float,
    shock_size: float,
    horizon: int = 24,
) -> dict:
    """给定平滑感知律 G，计算 +1*shock_size 永久名义总需求冲击的产出与物价脉冲响应。"""
    # Find deterministic steady state x* where g_smooth(x*) = mu -> c* = x* - mu
    idx_ss = int(np.argmin(np.abs(g_smooth - mu)))
    x_ss = float(rad_smooth[idx_ss])
    c_ss = x_ss - float(g_smooth[idx_ss])

    # Baseline path vs shocked path
    c_base = c_ss
    c_shk = c_ss
    p_base = 0.0
    p_shk = 0.0
    irf_c = []
    irf_p = []
    for h in range(horizon + 1):
        ds_b = mu
        ds_s = mu + (shock_size if h == 0 else 0.0)
        xb = float(np.clip(c_base + ds_b, rad_smooth[0], rad_smooth[-1]))
        xs = float(np.clip(c_shk + ds_s, rad_smooth[0], rad_smooth[-1]))
        pb = float(np.interp(xb, rad_smooth, g_smooth))
        ps = float(np.interp(xs, rad_smooth, g_smooth))
        p_base += pb
        p_shk += ps
        c_base = xb - pb
        c_shk = xs - ps
        irf_c.append(100.0 * (c_shk - c_base) / shock_size)   # % of shock retained in real output
        irf_p.append(100.0 * (p_shk - p_base) / shock_size)   # % of shock passed through to P

    # Half-life of real output response (months)
    c0 = irf_c[0] if irf_c[0] > 0 else 1.0
    half_life = float(horizon)
    for h in range(1, len(irf_c)):
        if irf_c[h] <= 0.5 * c0:
            prev = irf_c[h - 1]
            frac = (prev - 0.5 * c0) / max(prev - irf_c[h], 1e-12)
            half_life = (h - 1) + frac
            break

    return {
        "irf_c_pct": irf_c,
        "irf_p_pct": irf_p,
        "cum_output_mult": float(sum(irf_c) / 100.0),  # cumulative output-months per unit shock
        "half_life_months": half_life,
    }


def calibrate_econ_exact_one_sector(
    sm: float = 0.7,
    target_freq: float = 0.087,
    sigma_eps: float = 0.0415,
    verbose: bool = True,
) -> dict:
    """在正文精确总产出 Y_t = C_t + M_t 口径下校准单部门中位数 GE 的菜单成本 psi_rev。"""
    lo, hi = 0.014, 0.028
    best = None
    for it in range(10):
        mid = 0.5 * (lo + hi)
        spec = NS2010Spec(
            name=f"one_sector_median_sm{int(sm*10)}_econ_exact",
            sm=sm, K=(0.00735,), sigma_eps=(sigma_eps,), rho=(0.7,), weights=(1.0,),
            rad_shift=0.008, slope=2, levelshift=3,
            agridsize=40, rpgridsize=400, radgridsize=50,
            max_it_on_g=80, scale_mode="econ_exact", sdf_mode="exact_econ",
            psi_rev_override=(mid,),
        )
        res = solve_ns2010_ge(spec, seed=0, verbose=False)
        fa = res["summary"]["av_freq"]
        best = (mid, res)
        if verbose:
            print(f"  [econ_exact cal iter {it+1}] psi_rev={mid:.5f} -> freq={fa*100:.2f}%, "
                  f"size={res['summary']['av_size_pc']*100:.2f}%, VarSim={res['summary']['var_c_sim_x1e4']:.4f}e-4")
        if abs(fa - target_freq) < 0.0015:
            break
        if fa > target_freq:
            lo = mid
        else:
            hi = mid
    psi_star, sol = best
    sol["summary"]["psi_rev_calibrated"] = psi_star
    return sol


if __name__ == "__main__":
    specs = get_official_specs()
    print("=== Quick Verification: One-Sector Median (sm=0 & sm=0.7) ===")
    r0 = solve_ns2010_ge(specs["one_sector_median_sm0"], verbose=True)
    r7 = solve_ns2010_ge(specs["one_sector_median_sm07"], verbose=True)
    print("\n=== SDF Mode Audit (exact_econ vs matlab_literal on median sm=0.7) ===")
    spec_lit = NS2010Spec(**{**specs["one_sector_median_sm07"].__dict__, "sdf_mode": "matlab_literal", "name": "one_sector_median_sm07_matlab_lit"})
    r7_lit = solve_ns2010_ge(spec_lit, verbose=True)
    print(f"SDF diff VarSim: exact={r7['summary']['var_c_sim_x1e4']:.4f} vs literal={r7_lit['summary']['var_c_sim_x1e4']:.4f}")
    print("\n=== Econ-Exact Y_t = C_t + M_t Calibration Check (sm=0.7) ===")
    r_ex = calibrate_econ_exact_one_sector(sm=0.7, target_freq=0.087, verbose=True)
    print(f"Econ-Exact: psi_rev={r_ex['summary']['psi_rev_calibrated']:.5f}, "
          f"freq={r_ex['summary']['av_freq']*100:.2f}%, size={r_ex['summary']['av_size_pc']*100:.2f}%, "
          f"VarSim={r_ex['summary']['var_c_sim_x1e4']:.4f}e-4")
