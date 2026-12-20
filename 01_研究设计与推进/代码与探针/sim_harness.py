"""
MenuLLM — 阶段 2 二维无噪一般均衡出清引擎与多方赛马框架 (sim_harness.py, v2)
==========================================================================
核心升级（针对阶段 1 连通诊断暴露的一维缺口坍缩、粗预期网格与面板抖动）：
1. 五方纯理论全重载：直接加载 GE-v3 封版 RE / Diag(0.5) / Cog(0.85) / D+C(0.5,0.85) / D+C(1.0,0.85)
   策略张量与精确 11 档离散贝尔曼值函数（零重算）。
2. 二维无失真状态网格 (f12, a, gap)：保留特质生产率 a_i 的真实 AR(1) 持续性 (rho_a=0.70)，
   以 gap = rp + a - (1-sm)*(c_eff - c*) 将每个 a 切片的 Ss 不调价区间精准对准中心加密节点，
   配 5 档通胀预期网格 [0.50, 2.00, 3.36, 6.00, 10.00]% 消除粗网格悬崖跳变。
3. 无噪确定性 Young (2010) 二维直方图市场出清（Numba 加速）：
   在 (n_a=21, n_rp=321) 细直方图上逐期精确求解 CES 市场出清残差 Phi_t(pi_t) = 0（精度 ~1e-11），
   彻底消除蒙特卡洛抽样噪声，并同步输出 Alvarez, Le Bihan & Lippi (2016) 非目标静态矩
   （调价频率、平均绝对调幅 |dp|、涨价占比 frac_up、调幅峰度 kurtosis = E[dp^4]/E[dp^2]^2）。
4. 在线 6 个月连续记忆宏观预期模块：支持查表斜率模式（长稳态）与在线 LLM 6 月历史窗模式
   （关键事件路径，零卡尔曼泄露），严格统一修订后的 prompts.py (no_hint, $2,117, 3.36%, 补齐 sigma_u 分位数)。

命令行入口：
  --mode verify-2d     零 API 调用：核验五方封版模型与 RE-Grid-2D（含静态峰度与全套动态矩）
  --mode probe-revised 轻量复测修订后 prompts.py 的 C1 外推与固定预期 ±5%/±10% 非对称（少量 API）
  --mode run-2d-llm    正式采样大模型二维策略网格并跑齐六方动态一般均衡总表
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numba as nb
import numpy as np

CODE_DIR = pathlib.Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from behavioral_ge_solver import (
    C1_HISTORIES,
    DEFAULT_M_COG_MONTHLY,
    DEFAULT_THETA_DIAG,
    MODEL_C_RHO099_RE_PSI_REV,
    BehavioralGE4DSolution,
    _compute_half_life,
    forecast_12m_behavioral,
    model_c_rho099_params,
    simulate_behavioral_young_path,
)
from ge_4d_persistent_solver import (
    GE4DParams,
    GE4DSolution,
    _interp2_surf,
    _solve_period_clearing,
    _tauchen_1d,
    compute_steady_state,
    macro_aggregates_from_c,
    solve_public_kalman,
)
from llm_client import CachedGeminiClient, LLMRequest
from prompts import (
    BASE_MC_USD,
    BASE_PRICE_USD,
    DISCRETE_MENU_PCT,
    FirmFinancialSnapshot,
    build_system_prompt,
    build_user_prompt,
    normalize_inflation_bins,
    validate_fixed_exp_response,
    validate_full_response,
)

OUT_DIR = CODE_DIR.parent / "实验输出"
SUMMARY_5WAY_PATH = OUT_DIR / "behavioral_ge_3way_summary.json"
MENU_ARR = np.asarray(DISCRETE_MENU_PCT, dtype=np.float64) / 100.0

# 二维解耦策略网格：5 档预期 x 5 档特质生产率 a x 13 档相对价格缺口 gap (共 325 点)
# 说明：a_i 稳态标准差 sigma_a = 0.0415 / sqrt(1 - 0.7^2) = 0.0581，5 节点覆盖 +-2.1 sigma_a；
# gap = rp_pre + a_i - (1 - sm)*(c_eff - c*)，在所有 a 切片上精准围绕 Ss 边界 [-0.09, +0.09] 加密。
GRID2D_F12 = np.array([0.50, 2.00, 3.36, 6.00, 10.00], dtype=np.float64)
GRID2D_A = np.array([-0.12, -0.06, 0.00, 0.06, 0.12], dtype=np.float64)
GRID2D_GAP = np.array(
    [-0.18, -0.13, -0.10, -0.08, -0.06, -0.04, -0.015, 0.01, 0.04, 0.065, 0.09, 0.12, 0.17],
    dtype=np.float64,
)
# 预算友好 11 档 Ss 密集缺口网格（5x5x11=275 点 + 18 个 beta_c 探测点 = 293 点，Batch 5 折 reps=2 仅约 $9.2）
GRID2D_GAP_11 = np.array(
    [-0.14, -0.11, -0.09, -0.07, -0.05, -0.025, 0.00, 0.03, 0.06, 0.09, 0.13],
    dtype=np.float64,
)
GRID2D_BETAC_GAP = np.array([-0.11, -0.09, -0.07, -0.05, -0.025, 0.00, 0.03, 0.06, 0.09], dtype=np.float64)


# =============================================================================
# 1. 重载 GE-v3 五方纯理论封版策略张量（含精确 11 档离散 disc_EV）
# =============================================================================


def load_ge_v3_solution(variant: str) -> Tuple[BehavioralGE4DSolution, np.ndarray]:
    """从 GE-v3 封版输出目录重载五方策略张量与 11 档离散延续价值 disc_EV（零重算）。"""
    summary = json.loads(SUMMARY_5WAY_PATH.read_text(encoding="utf-8"))
    cfg = {
        "re": ("out_beh_re", "beh_re", "re_rho099", 0.0, 1.0),
        "diag": ("out_beh_diag", "beh_diag", "diag_theta05", DEFAULT_THETA_DIAG, 1.0),
        "cog": ("out_beh_cog", "beh_cog", "cog_mq085", 0.0, DEFAULT_M_COG_MONTHLY),
        "diag_cog_05": ("out_beh_dc05", "beh_diag_cog", "diag_cog_05_085_rho099", 0.5, DEFAULT_M_COG_MONTHLY),
        "diag_cog_10": ("out_beh_dc10", "beh_diag_cog", "diag_cog_10_085_rho099", 1.0, DEFAULT_M_COG_MONTHLY),
    }
    if variant not in cfg:
        raise ValueError(f"Unknown variant: {variant}. Expected one of {list(cfg)}")
    subdir, pre, skey, theta_diag, m_cog = cfg[variant]
    vinfo = summary[skey]
    psi_rev = float(vinfo["calibration"]["psi_rev"])
    p = model_c_rho099_params(psi_rev=psi_rev)
    ss = compute_steady_state(p)
    kal = solve_public_kalman(p)

    npz_path = OUT_DIR / subdir / "behavioral_ge_policies.npz"
    z = np.load(npz_path)
    z_grid = np.asarray(z[f"{pre}_z_grid"], dtype=np.float64)
    rad_grid = np.asarray(z[f"{pre}_rad_grid"], dtype=np.float64)
    a_grid = np.asarray(z[f"{pre}_a_grid"], dtype=np.float64)
    rp_grid = np.asarray(z[f"{pre}_rp_grid"], dtype=np.float64)
    G_surf = np.asarray(z[f"{pre}_G_surf"], dtype=np.float64)
    F_rp = np.asarray(z[f"{pre}_F_rp"], dtype=np.float64)
    d_pol = np.asarray(z[f"{pre}_d_pol"], dtype=np.int8)
    EV = np.asarray(z[f"{pre}_EV"], dtype=np.float64)
    disc_EV = np.asarray(z[f"{pre}_disc_EV"], dtype=np.float64)
    Proba = _tauchen_1d(p.rho_a, p.sigma_nu, a_grid)
    pi_a = np.full(a_grid.shape[0], 1.0 / a_grid.shape[0], dtype=np.float64)
    for _ in range(500):
        pi_a = pi_a @ Proba
    Q_init = np.zeros((1, 1, a_grid.shape[0], rp_grid.shape[0]), dtype=np.float64)
    Q_init[0, 0, :, int(np.argmin(np.abs(rp_grid)))] = pi_a

    sol = GE4DSolution(
        params=p,
        ss=ss,
        kalman=kal,
        z_grid=z_grid,
        rad_grid=rad_grid,
        a_grid=a_grid,
        rp_grid=rp_grid,
        Proba=Proba,
        G_surf=G_surf,
        G_err=np.zeros_like(G_surf),
        V=np.zeros_like(EV),
        F_rp=F_rp,
        d_pol=d_pol,
        Q_dist=Q_init,
        ks_iters=int(vinfo["steady_continuous"]["ks_iters"]),
        max_g_err=float(vinfo["steady_continuous"]["max_g_err"]),
        weighted_g_err=float(vinfo["steady_continuous"]["weighted_g_err"]),
        bellman_residual=float(vinfo["steady_continuous"]["bellman_residual"]),
        solve_seconds=float(vinfo["steady_continuous"]["solve_seconds"]),
        EV=EV,
    )
    bsol = BehavioralGE4DSolution(
        variant=variant,
        theta_diag=theta_diag,
        m_cog=m_cog,
        sol=sol,
        freq_Q=float(vinfo["steady_continuous"]["freq_Q"]),
        mean_abs_dp_Q=float(vinfo["steady_continuous"]["mean_abs_dp_Q"]),
        var_c_Q_x1e4=float(vinfo["steady_continuous"]["var_c_Q_x1e4"]),
    )
    return bsol, disc_EV


def _eval_exact_disc11_from_ev(
    sol: GE4DSolution,
    disc_EV: np.ndarray,
    z_val: float,
    c_val: float,
    a_val: float,
    rp_pre: float,
) -> int:
    """用 GE-v3 封版 4D disc_EV 在任意 (z, c, a, rp_pre) 精确计算 11 档离散最优调价整数 (%)。"""
    p = sol.params
    ss = sol.ss
    Y_arr, mc_arr, _ = macro_aggregates_from_c(np.array([c_val]), p, ss)
    Y_t = float(Y_arr[0])
    mc_t = float(mc_arr[0]) * math.exp(-a_val)
    psi_c = p.psi_rev * ss.FlexSSY * math.exp(p.gamma * (c_val - ss.log_C_ss))

    # 3D linear interp weights on (z_grid, rad_grid, a_grid)
    def _w1d(grid: np.ndarray, x: float) -> Tuple[int, float]:
        xc = min(max(x, float(grid[0])), float(grid[-1]))
        idx = int(np.searchsorted(grid, xc, side="right")) - 1
        idx = max(0, min(idx, grid.shape[0] - 2))
        w = (xc - float(grid[idx])) / max(float(grid[idx + 1] - grid[idx]), 1e-12)
        return idx, w

    iz, wz = _w1d(sol.z_grid, z_val)
    ir, wr = _w1d(sol.rad_grid, c_val)
    ia, wa = _w1d(sol.a_grid, a_val)

    # Trilinear slice of disc_EV along rp_grid -> shape (n_rp,)
    ev_rp = (
        (1.0 - wz) * (1.0 - wr) * (1.0 - wa) * disc_EV[iz, ir, ia]
        + (1.0 - wz) * (1.0 - wr) * wa * disc_EV[iz, ir, ia + 1]
        + (1.0 - wz) * wr * (1.0 - wa) * disc_EV[iz, ir + 1, ia]
        + (1.0 - wz) * wr * wa * disc_EV[iz, ir + 1, ia + 1]
        + wz * (1.0 - wr) * (1.0 - wa) * disc_EV[iz + 1, ir, ia]
        + wz * (1.0 - wr) * wa * disc_EV[iz + 1, ir, ia + 1]
        + wz * wr * (1.0 - wa) * disc_EV[iz + 1, ir + 1, ia]
        + wz * wr * wa * disc_EV[iz + 1, ir + 1, ia + 1]
    )

    best_val = -1e30
    best_dp = 0
    for dp_int, dp_f in zip(DISCRETE_MENU_PCT, MENU_ARR):
        rp_new = rp_pre + float(dp_f)
        p_real = math.exp(rp_new)
        flow = Y_t * (p_real ** (1.0 - p.theta) - mc_t * (p_real ** (-p.theta)))
        if dp_int != 0:
            flow -= psi_c
        # Linear interp of ev_rp at rp_new
        irp, wrp = _w1d(sol.rp_grid, rp_new)
        cont = (1.0 - wrp) * float(ev_rp[irp]) + wrp * float(ev_rp[irp + 1])
        val = flow + cont
        if val > best_val:
            best_val = val
            best_dp = int(dp_int)
    return best_dp


def _f12_pct_to_z_val(f12_pct: float, p: GE4DParams) -> float:
    """把年化 12m 通胀预期 (%) 精确反算回 RE Model C 的公共趋势信念 z_hat。"""
    mult = p.rho_z * (1.0 - p.rho_z ** 12) / (1.0 - p.rho_z)
    return p.mu + ((f12_pct / 100.0) - 12.0 * p.mu) / mult


# =============================================================================
# 2. 在线 6 个月连续记忆宏观预期模块（零卡尔曼泄露）
# =============================================================================


class MacroExpectationModel:
    """统一的 12 个月通胀预期接口（可插拔：线性斜率 / 在线 6 月连续记忆 LLM）。"""

    def predict_f12_pct(
        self,
        z_hat: float,
        pi_hist_6m: np.ndarray,
        ds_hist_6m: np.ndarray,
        upcoming_event: str = "none.",
    ) -> float:
        raise NotImplementedError


class LinearExtrapolationExp(MacroExpectationModel):
    """快速稳态预期映射：基于校准的 C1 外推斜率（RE 取 1.0，LLM 取实测 C1 倍数）。"""

    def __init__(self, params: GE4DParams, extrap_slope: float = 1.0, f12_base_pct: Optional[float] = None) -> None:
        self.params = params
        self.extrap_slope = float(extrap_slope)
        self.f12_base_pct = float(1200.0 * params.mu if f12_base_pct is None else f12_base_pct)

    def predict_f12_pct(
        self,
        z_hat: float,
        pi_hist_6m: np.ndarray,
        ds_hist_6m: np.ndarray,
        upcoming_event: str = "none.",
    ) -> float:
        re_f12 = float(forecast_12m_behavioral(np.array([z_hat]), self.params, m_cog=1.0)[0]) * 100.0
        return float(self.f12_base_pct + self.extrap_slope * (re_f12 - 1200.0 * self.params.mu))


class NonlinearC1Exp(MacroExpectationModel):
    """反映实测非线性机制切换预期：用近 6 期平滑持续度（与 LLM 6 月历史窗严格一致）在冷静过滤 (slope_1m) 与持续外推 (slope_up / slope_dn) 间连续过渡。"""

    def __init__(
        self,
        params: GE4DParams,
        slope_1m: float = 0.65,
        slope_up_run: float = 1.34,
        slope_dn_run: float = 0.69,
        f12_base_pct: float = 3.40,
    ) -> None:
        self.params = params
        self.slope_1m = float(slope_1m)
        self.slope_up_run = float(slope_up_run)
        self.slope_dn_run = float(slope_dn_run)
        self.f12_base_pct = float(f12_base_pct)

    def predict_f12_pct(
        self,
        z_hat: float,
        pi_hist_6m: np.ndarray,
        ds_hist_6m: np.ndarray,
        upcoming_event: str = "none.",
    ) -> float:
        re_f12 = float(forecast_12m_behavioral(np.array([z_hat]), self.params, m_cog=1.0)[0]) * 100.0
        re_dev = re_f12 - 1200.0 * self.params.mu
        # Smooth persistence fraction over the exact 6-month window shown to the LLM (eliminates hard step cliff)
        dev6 = ds_hist_6m - self.params.mu
        thresh = 0.0015  # 0.15pp/month
        frac_pos = float(np.mean(dev6 > thresh))
        frac_neg = float(np.mean(dev6 < -thresh))
        # Single-month shock has frac=1/6 (~0.167 -> w=0); >=3/6 months ramps smoothly to w=1
        if re_dev > 0.0:
            w = float(np.clip((frac_pos - 1.0 / 6.0) / (2.0 / 6.0), 0.0, 1.0))
            slope = (1.0 - w) * self.slope_1m + w * self.slope_up_run
        elif re_dev < 0.0:
            w = float(np.clip((frac_neg - 1.0 / 6.0) / (2.0 / 6.0), 0.0, 1.0))
            slope = (1.0 - w) * self.slope_1m + w * self.slope_dn_run
        else:
            slope = self.slope_1m
        return float(self.f12_base_pct + slope * re_dev)


class OnlineLLMMacroExp(MacroExpectationModel):
    """在线 6 个月连续记忆宏观预期器：逐期把真实观测的 6 期 (pi, dS) 历史直接喂给缓存 LLM。"""

    def __init__(
        self,
        model: str,
        thinking_level: str = "LOW",
        menu_cost_usd: float = 2117.0,
        reps: int = 3,
        include_asymmetry_hint: bool = False,
        round_decimals: int = 2,
    ) -> None:
        self.model = model
        self.thinking_level = thinking_level
        self.menu_cost_usd = float(menu_cost_usd)
        self.reps = int(reps)
        self.round_decimals = int(round_decimals)
        cache_suffix = "" if thinking_level == "LOW" else f"_{thinking_level.lower()}"
        self.client = CachedGeminiClient(model=model, cache_name=f"stage2_online_exp_{model}{cache_suffix}")
        self.sys_prompt = build_system_prompt(
            menu_cost_usd=self.menu_cost_usd,
            manager_type="regular",
            mode="full",
            menu_order="asc",
            include_asymmetry_hint=include_asymmetry_hint,
        )
        self._memo: Dict[Tuple[Any, ...], Dict[str, Any]] = {}

    def predict_full(
        self,
        pi_hist_6m: np.ndarray,
        ds_hist_6m: np.ndarray,
        upcoming_event: str = "none.",
    ) -> Dict[str, Any]:
        pi_pct = tuple(round(float(x) * 100.0, self.round_decimals) for x in pi_hist_6m)
        ds_pct = tuple(round(float(x) * 100.0, self.round_decimals) for x in ds_hist_6m)
        key = (pi_pct, ds_pct, upcoming_event)
        if key in self._memo:
            return self._memo[key]

        snap = FirmFinancialSnapshot(
            rp_cur=0.0,
            a_cur=0.0,
            c_dev=0.0,
            y_scale=1.0,
            mc_macro_ratio=1.0,
            menu_cost_usd=self.menu_cost_usd,
            history_pi_monthly_pct=pi_pct,
            history_ds_monthly_pct=ds_pct,
            upcoming_event=upcoming_event,
        )
        up = build_user_prompt(snap, mode="full", template="A", include_profit_hint=False, include_3m_avg=False)
        cid = f"EXP_{abs(hash(key)) % 10**10}"
        reqs = [
            LLMRequest(
                task_id=cid,
                system_prompt=self.sys_prompt,
                user_prompt=up,
                rep_idx=r,
                thinking_level=self.thinking_level,
            )
            for r in range(self.reps)
        ]
        recs = self.client.run_batch(reqs, validator=validate_full_response, max_workers=min(self.reps, 4))
        ok_recs = [r["parsed"] for r in recs if r.get("ok") and r.get("parsed")]
        if ok_recs:
            f12_mean = float(np.mean([float(x["expected_inflation_12m_pct"]) for x in ok_recs]))
            bins_mean = np.mean([normalize_inflation_bins(x["inflation_probs_7bins"]) for x in ok_recs], axis=0).tolist()
        else:
            f12_mean = 3.36
            bins_mean = [0.0, 10.0, 60.0, 25.0, 5.0, 0.0, 0.0]
        out = {"f12_pct": f12_mean, "bins_7": bins_mean, "n_ok": len(ok_recs)}
        self._memo[key] = out
        return out

    def predict_f12_pct(
        self,
        z_hat: float,
        pi_hist_6m: np.ndarray,
        ds_hist_6m: np.ndarray,
        upcoming_event: str = "none.",
    ) -> float:
        return self.predict_full(pi_hist_6m, ds_hist_6m, upcoming_event)["f12_pct"]


# =============================================================================
# 3. 二维 Ss 阈值水平插值策略 (f12, a) -> (s_L, s_U, g*_up, g*_dn) + 无噪 Young 出清
# =============================================================================
# 数学关键：对阶跃型 Ss 策略在固定 gap 节点上直接做垂直概率插值，会在不调价区间内部制造
# 人工泄漏率（尤其在 rho_z=0.99 持久记忆下诱发持续过冲）。改为在每个 (f12, a) 切片提取
# 下/上调价阈值 (s_L, s_U)、平滑宽度 (w_L, w_U) 与重置目标 (g*_up, g*_dn) 并沿 (f12, a)
# 做水平阈值插值，既彻底消除内部泄漏，又原样保留 LLM 的概率过渡带与非对称调价行为。


class StochasticGrid2DPolicy:
    """将 (n_f12, n_a, n_gap, 11) 网格策略转为无泄漏 Ss 阈值水平插值张量，接入无噪 Young 出清。"""

    def __init__(
        self,
        name: str,
        f12_grid: np.ndarray,
        a_grid: np.ndarray,
        gap_grid: np.ndarray,
        probs: np.ndarray,  # shape (n_f12, n_a, n_gap, 11)
        params: GE4DParams,
        ss: Any,
        exp_model: Optional[MacroExpectationModel] = None,
        beta_c: Optional[float] = None,
        exact_ss_params: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = None,
    ) -> None:
        self.name = name
        self.f12_grid = np.ascontiguousarray(f12_grid, dtype=np.float64)
        self.a_grid = np.ascontiguousarray(a_grid, dtype=np.float64)
        self.gap_grid = np.ascontiguousarray(gap_grid, dtype=np.float64)
        self.probs = np.ascontiguousarray(probs, dtype=np.float64)
        self.params = params
        self.ss = ss
        # beta_c = d(s_L, s_U, rp*)/d(c_eff): combines direct (1-s_m) cost shift + forward macro demand effect
        self.beta_c = float(1.0 - params.sm) if beta_c is None else float(beta_c)
        self.exp_model = exp_model if exp_model is not None else LinearExtrapolationExp(params, extrap_slope=1.0)
        if exact_ss_params is not None:
            self.s_L, self.s_U, self.w_L, self.w_U, self.g_up, self.g_dn = [
                np.ascontiguousarray(x, dtype=np.float64) for x in exact_ss_params
            ]
        else:
            self.s_L, self.s_U, self.w_L, self.w_U, self.g_up, self.g_dn = _extract_ss_params_from_grid(
                self.gap_grid, self.probs
            )


def _extract_ss_params_from_grid(
    gap_grid: np.ndarray,
    probs: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """从 (n_f12, n_a, n_gap, 11) 概率网格提取平滑 Ss 阈值、过渡宽度与重置目标缺口。"""
    nf, na, ng, _ = probs.shape
    zero_idx = list(DISCRETE_MENU_PCT).index(0)
    s_L = np.empty((nf, na), dtype=np.float64)
    s_U = np.empty((nf, na), dtype=np.float64)
    w_L = np.empty((nf, na), dtype=np.float64)
    w_U = np.empty((nf, na), dtype=np.float64)
    g_up = np.empty((nf, na), dtype=np.float64)
    g_dn = np.empty((nf, na), dtype=np.float64)

    for jf in range(nf):
        for ja in range(na):
            p_adj = 1.0 - probs[jf, ja, :, zero_idx]  # (ng,)
            # Expected dp given adjust at each gap node
            p_nz = probs[jf, ja].copy()
            p_nz[:, zero_idx] = 0.0
            nz_sum = np.sum(p_nz, axis=1)
            e_dp = np.where(nz_sum > 1e-9, np.sum(p_nz * MENU_ARR[None, :], axis=1) / np.maximum(nz_sum, 1e-9), 0.0)

            # Left branch (gap <= 0): find where p_adj crosses 0.5 going left->right
            left_idx = [j for j in range(ng) if gap_grid[j] <= 0.01]
            sL_val = float(gap_grid[0])
            wL_val = 0.0
            for k in range(len(left_idx) - 1):
                j0, j1 = left_idx[k], left_idx[k + 1]
                if p_adj[j0] >= 0.5 and p_adj[j1] < 0.5:
                    t = (0.5 - p_adj[j0]) / min(p_adj[j1] - p_adj[j0], -1e-9)
                    sL_val = float(gap_grid[j0] + t * (gap_grid[j1] - gap_grid[j0]))
                    # Detect genuine probabilistic transition vs sharp 1-cell jump
                    if (0.05 < p_adj[j0] < 0.95) or (0.05 < p_adj[j1] < 0.95):
                        wL_val = max(0.004, 0.35 * float(gap_grid[j1] - gap_grid[j0]))
                    break
            adj_left = [j for j in left_idx if p_adj[j] >= 0.5 and e_dp[j] > 0.0]
            if adj_left:
                # Focus on boundary-adjacent adjusting nodes for reset target
                use_j = adj_left[-2:] if len(adj_left) >= 2 else adj_left
                g_up[jf, ja] = float(np.mean([gap_grid[j] + e_dp[j] for j in use_j]))
            else:
                g_up[jf, ja] = 0.015

            # Right branch (gap >= 0): find where p_adj crosses 0.5 going left->right
            right_idx = [j for j in range(ng) if gap_grid[j] >= -0.01]
            sU_val = float(gap_grid[-1])
            wU_val = 0.0
            for k in range(len(right_idx) - 1):
                j0, j1 = right_idx[k], right_idx[k + 1]
                if p_adj[j0] < 0.5 and p_adj[j1] >= 0.5:
                    t = (0.5 - p_adj[j0]) / max(p_adj[j1] - p_adj[j0], 1e-9)
                    sU_val = float(gap_grid[j0] + t * (gap_grid[j1] - gap_grid[j0]))
                    if (0.05 < p_adj[j0] < 0.95) or (0.05 < p_adj[j1] < 0.95):
                        wU_val = max(0.004, 0.35 * float(gap_grid[j1] - gap_grid[j0]))
                    break
            adj_right = [j for j in right_idx if p_adj[j] >= 0.5 and e_dp[j] < 0.0]
            if adj_right:
                use_j = adj_right[:2] if len(adj_right) >= 2 else adj_right
                g_dn[jf, ja] = float(np.mean([gap_grid[j] + e_dp[j] for j in use_j]))
            else:
                g_dn[jf, ja] = 0.015

            s_L[jf, ja] = sL_val
            s_U[jf, ja] = sU_val
            w_L[jf, ja] = wL_val
            w_U[jf, ja] = wU_val

    return s_L, s_U, w_L, w_U, g_up, g_dn


@nb.njit(cache=True)
def _interp_ss_at_f12_a(
    f12_pct: float,
    f12_grid: np.ndarray,
    a_idx: np.ndarray,
    a_w: np.ndarray,
    s_L: np.ndarray,
    s_U: np.ndarray,
    w_L: np.ndarray,
    w_U: np.ndarray,
    g_up: np.ndarray,
    g_dn: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """在指定 f12_pct 下双线性插值每个细直方图 a_hist 节点的 Ss 参数。"""
    nf = f12_grid.shape[0]
    if f12_pct <= f12_grid[0]:
        jf, wf = 0, 0.0
    elif f12_pct >= f12_grid[nf - 1]:
        jf, wf = nf - 2, 1.0
    else:
        jf = 0
        for j in range(nf - 1):
            if f12_grid[j + 1] >= f12_pct:
                jf = j
                break
        wf = (f12_pct - f12_grid[jf]) / max(f12_grid[jf + 1] - f12_grid[jf], 1e-12)

    na_h = a_idx.shape[0]
    o_sL = np.empty(na_h, dtype=np.float64)
    o_sU = np.empty(na_h, dtype=np.float64)
    o_wL = np.empty(na_h, dtype=np.float64)
    o_wU = np.empty(na_h, dtype=np.float64)
    o_gu = np.empty(na_h, dtype=np.float64)
    o_gd = np.empty(na_h, dtype=np.float64)
    for ia in range(na_h):
        k0 = a_idx[ia]
        wa = a_w[ia]
        w00 = (1.0 - wf) * (1.0 - wa)
        w01 = (1.0 - wf) * wa
        w10 = wf * (1.0 - wa)
        w11 = wf * wa
        o_sL[ia] = w00 * s_L[jf, k0] + w01 * s_L[jf, k0 + 1] + w10 * s_L[jf + 1, k0] + w11 * s_L[jf + 1, k0 + 1]
        o_sU[ia] = w00 * s_U[jf, k0] + w01 * s_U[jf, k0 + 1] + w10 * s_U[jf + 1, k0] + w11 * s_U[jf + 1, k0 + 1]
        o_wL[ia] = w00 * w_L[jf, k0] + w01 * w_L[jf, k0 + 1] + w10 * w_L[jf + 1, k0] + w11 * w_L[jf + 1, k0 + 1]
        o_wU[ia] = w00 * w_U[jf, k0] + w01 * w_U[jf, k0 + 1] + w10 * w_U[jf + 1, k0] + w11 * w_U[jf + 1, k0 + 1]
        o_gu[ia] = w00 * g_up[jf, k0] + w01 * g_up[jf, k0 + 1] + w10 * g_up[jf + 1, k0] + w11 * g_up[jf + 1, k0 + 1]
        o_gd[ia] = w00 * g_dn[jf, k0] + w01 * g_dn[jf, k0 + 1] + w10 * g_dn[jf + 1, k0] + w11 * g_dn[jf + 1, k0 + 1]
    return o_sL, o_sU, o_wL, o_wU, o_gu, o_gd


@nb.njit(cache=True)
def _cell_adj_probs(gap: float, h_step: float, sL: float, sU: float, wL: float, wU: float) -> Tuple[float, float]:
    """计算单个细直方图单元的向上/向下调价概率（锐边界用子格精确切分，概率边界用 Logistic 平滑）。"""
    # Left (upward repricing) probability
    if wL <= 1e-6:
        half = 0.5 * h_step
        lo = gap - half
        hi = gap + half
        if hi <= sL:
            p_up = 1.0
        elif lo >= sL:
            p_up = 0.0
        else:
            p_up = (sL - lo) / h_step
    else:
        z = (gap - sL) / wL
        if z > 30.0:
            p_up = 0.0
        elif z < -30.0:
            p_up = 1.0
        else:
            p_up = 1.0 / (1.0 + math.exp(z))

    # Right (downward repricing) probability
    if wU <= 1e-6:
        half = 0.5 * h_step
        lo = gap - half
        hi = gap + half
        if lo >= sU:
            p_dn = 1.0
        elif hi <= sU:
            p_dn = 0.0
        else:
            p_dn = (hi - sU) / h_step
    else:
        z = (sU - gap) / wU
        if z > 30.0:
            p_dn = 0.0
        elif z < -30.0:
            p_dn = 1.0
        else:
            p_dn = 1.0 / (1.0 + math.exp(z))

    tot = p_up + p_dn
    if tot > 1.0:
        p_up /= tot
        p_dn /= tot
    return p_up, p_dn


@nb.njit(cache=True)
def _snap_to_menu_mix(dp_target: float, menu: np.ndarray) -> Tuple[int, int, float]:
    """把目标调幅光滑映射到相邻两个离散菜单档位，保证残差对 pi_cand 严格连续可导。"""
    n_m = menu.shape[0]
    if dp_target <= menu[0]:
        return 0, 0, 1.0
    if dp_target >= menu[n_m - 1]:
        return n_m - 1, n_m - 1, 1.0
    for m in range(n_m - 1):
        if menu[m + 1] >= dp_target:
            w_hi = (dp_target - menu[m]) / max(menu[m + 1] - menu[m], 1e-12)
            return m, m + 1, 1.0 - w_hi
    return n_m - 1, n_m - 1, 1.0


@nb.njit(cache=True)
def _precompute_a_interp(a_hist: np.ndarray, a_pol: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """预计算细直方图 a_hist 在策略网格 a_pol 上的线性插值索引与权重。"""
    na_h = a_hist.shape[0]
    na_p = a_pol.shape[0]
    idx = np.empty(na_h, dtype=np.int32)
    w = np.empty(na_h, dtype=np.float64)
    for ia in range(na_h):
        av = a_hist[ia]
        if av <= a_pol[0]:
            idx[ia] = 0
            w[ia] = 0.0
        elif av >= a_pol[na_p - 1]:
            idx[ia] = na_p - 2
            w[ia] = 1.0
        else:
            k = 0
            for j in range(na_p - 1):
                if a_pol[j + 1] >= av:
                    k = j
                    break
            idx[ia] = k
            w[ia] = (av - a_pol[k]) / max(a_pol[k + 1] - a_pol[k], 1e-12)
    return idx, w


@nb.njit(cache=True)
def _young_2d_price_residual(
    pi_cand: float,
    Q_after_a: np.ndarray,
    a_hist: np.ndarray,
    rp_hist: np.ndarray,
    sL_a: np.ndarray,
    sU_a: np.ndarray,
    wL_a: np.ndarray,
    wU_a: np.ndarray,
    gu_a: np.ndarray,
    gd_a: np.ndarray,
    menu: np.ndarray,
    x_eff: float,
    log_c_ss: float,
    beta_c: float,
    theta: float,
) -> float:
    """给定候选通胀 pi_cand，在 (na_h, nrp_h) 直方图上计算无泄漏 Ss 平滑 CES 市场出清残差。"""
    na_h = a_hist.shape[0]
    nrp_h = rp_hist.shape[0]
    h_step = (rp_hist[nrp_h - 1] - rp_hist[0]) / (nrp_h - 1)
    one_m_theta = 1.0 - theta
    c_eff = x_eff - pi_cand
    mc_macro_dev = beta_c * (c_eff - log_c_ss)

    agg = 0.0
    for ia in range(na_h):
        a_val = a_hist[ia]
        sL = sL_a[ia]
        sU = sU_a[ia]
        wL = wL_a[ia]
        wU = wU_a[ia]
        gu = gu_a[ia]
        gd = gd_a[ia]
        for irp in range(nrp_h):
            mass = Q_after_a[ia, irp]
            if mass <= 1e-16:
                continue
            rp_pre = rp_hist[irp] - pi_cand
            gap = rp_pre + a_val - mc_macro_dev
            p_up, p_dn = _cell_adj_probs(gap, h_step, sL, sU, wL, wU)
            p_stay = 1.0 - p_up - p_dn

            e_cell = 0.0
            if p_stay > 1e-15:
                e_cell += p_stay * math.exp(one_m_theta * rp_pre)
            if p_up > 1e-15:
                m0, m1, wm0 = _snap_to_menu_mix(gu - gap, menu)
                e_cell += p_up * (
                    wm0 * math.exp(one_m_theta * (rp_pre + menu[m0]))
                    + (1.0 - wm0) * math.exp(one_m_theta * (rp_pre + menu[m1]))
                )
            if p_dn > 1e-15:
                m0, m1, wm0 = _snap_to_menu_mix(gd - gap, menu)
                e_cell += p_dn * (
                    wm0 * math.exp(one_m_theta * (rp_pre + menu[m0]))
                    + (1.0 - wm0) * math.exp(one_m_theta * (rp_pre + menu[m1]))
                )
            agg += mass * e_cell

    return math.log(max(agg, 1e-300)) / one_m_theta


@nb.njit(cache=True)
def _young_2d_push_and_moments(
    pi_star: float,
    Q_after_a: np.ndarray,
    a_hist: np.ndarray,
    rp_hist: np.ndarray,
    sL_a: np.ndarray,
    sU_a: np.ndarray,
    wL_a: np.ndarray,
    wU_a: np.ndarray,
    gu_a: np.ndarray,
    gd_a: np.ndarray,
    menu: np.ndarray,
    x_eff: float,
    log_c_ss: float,
    beta_c: float,
) -> Tuple[np.ndarray, float, float, float, float, float, float]:
    """按出清通胀 pi_star 推进无泄漏 Ss Young 直方图，并精确累计调价矩 (freq, |dp|, up, m1, m2, m4)。"""
    na_h = a_hist.shape[0]
    nrp_h = rp_hist.shape[0]
    rp_min = rp_hist[0]
    rp_step = (rp_hist[nrp_h - 1] - rp_min) / (nrp_h - 1)
    c_eff = x_eff - pi_star
    mc_macro_dev = beta_c * (c_eff - log_c_ss)

    Q_next = np.zeros((na_h, nrp_h), dtype=np.float64)
    freq = 0.0
    sum_abs_dp = 0.0
    sum_up = 0.0
    sum_dp1 = 0.0
    sum_dp2 = 0.0
    sum_dp4 = 0.0

    for ia in range(na_h):
        a_val = a_hist[ia]
        sL = sL_a[ia]
        sU = sU_a[ia]
        wL = wL_a[ia]
        wU = wU_a[ia]
        gu = gu_a[ia]
        gd = gd_a[ia]
        for irp in range(nrp_h):
            mass = Q_after_a[ia, irp]
            if mass <= 1e-16:
                continue
            rp_pre = rp_hist[irp] - pi_star
            gap = rp_pre + a_val - mc_macro_dev
            p_up, p_dn = _cell_adj_probs(gap, rp_step, sL, sU, wL, wU)
            p_stay = 1.0 - p_up - p_dn

            # Stay branch
            if p_stay > 1e-15:
                dm = mass * p_stay
                pos = (rp_pre - rp_min) / rp_step
                if pos <= 0.0:
                    Q_next[ia, 0] += dm
                elif pos >= nrp_h - 1:
                    Q_next[ia, nrp_h - 1] += dm
                else:
                    lo = int(pos)
                    hi_w = pos - lo
                    Q_next[ia, lo] += dm * (1.0 - hi_w)
                    Q_next[ia, lo + 1] += dm * hi_w

            # Upward adjust branch
            if p_up > 1e-15:
                m0, m1, wm0 = _snap_to_menu_mix(gu - gap, menu)
                for mm, ww in ((m0, wm0), (m1, 1.0 - wm0)):
                    if ww <= 1e-15:
                        continue
                    dm = mass * p_up * ww
                    dp = menu[mm]
                    rp_new = rp_pre + dp
                    pos = (rp_new - rp_min) / rp_step
                    if pos <= 0.0:
                        Q_next[ia, 0] += dm
                    elif pos >= nrp_h - 1:
                        Q_next[ia, nrp_h - 1] += dm
                    else:
                        lo = int(pos)
                        hi_w = pos - lo
                        Q_next[ia, lo] += dm * (1.0 - hi_w)
                        Q_next[ia, lo + 1] += dm * hi_w
                    if abs(dp) > 1e-9:
                        freq += dm
                        sum_abs_dp += dm * abs(dp)
                        if dp > 0.0:
                            sum_up += dm
                        sum_dp1 += dm * dp
                        dp2 = dp * dp
                        sum_dp2 += dm * dp2
                        sum_dp4 += dm * dp2 * dp2

            # Downward adjust branch
            if p_dn > 1e-15:
                m0, m1, wm0 = _snap_to_menu_mix(gd - gap, menu)
                for mm, ww in ((m0, wm0), (m1, 1.0 - wm0)):
                    if ww <= 1e-15:
                        continue
                    dm = mass * p_dn * ww
                    dp = menu[mm]
                    rp_new = rp_pre + dp
                    pos = (rp_new - rp_min) / rp_step
                    if pos <= 0.0:
                        Q_next[ia, 0] += dm
                    elif pos >= nrp_h - 1:
                        Q_next[ia, nrp_h - 1] += dm
                    else:
                        lo = int(pos)
                        hi_w = pos - lo
                        Q_next[ia, lo] += dm * (1.0 - hi_w)
                        Q_next[ia, lo + 1] += dm * hi_w
                    if abs(dp) > 1e-9:
                        freq += dm
                        sum_abs_dp += dm * abs(dp)
                        if dp > 0.0:
                            sum_up += dm
                        sum_dp1 += dm * dp
                        dp2 = dp * dp
                        sum_dp2 += dm * dp2
                        sum_dp4 += dm * dp2 * dp2

    tot = np.sum(Q_next)
    if tot > 0.0:
        Q_next /= tot
    return Q_next, freq, sum_abs_dp, sum_up, sum_dp1, sum_dp2, sum_dp4


def simulate_young_2d_grid_path(
    policy: StochasticGrid2DPolicy,
    dS_path: np.ndarray,
    common_cost_path: Optional[np.ndarray] = None,
    n_burn: int = 120,
    n_a_hist: int = 21,
    n_rp_hist: int = 321,
    ref_G_surf: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    upcoming_events: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """在无噪确定性 Young (2010) 二维直方图上模拟 StochasticGrid2DPolicy 的完整一般均衡路径。"""
    p = policy.params
    ss = policy.ss
    kal = solve_public_kalman(p)
    T = int(dS_path.shape[0])
    if common_cost_path is None:
        common_cost_path = np.zeros(T, dtype=np.float64)

    sigma_a = p.sigma_nu / math.sqrt(1.0 - p.rho_a ** 2)
    # Match exact ge_4d_persistent_solver Tauchen domain [-2.5*sigma_a, +2.5*sigma_a]
    a_hist = np.linspace(-2.5 * sigma_a, 2.5 * sigma_a, n_a_hist)
    Proba = _tauchen_1d(p.rho_a, p.sigma_nu, a_hist)
    rp_hist = np.linspace(-0.45, 0.45, n_rp_hist)
    a_idx, a_w = _precompute_a_interp(a_hist, policy.a_grid)
    beta_c = policy.beta_c

    pi_a = np.full(n_a_hist, 1.0 / n_a_hist, dtype=np.float64)
    for _ in range(500):
        pi_a = pi_a @ Proba
    Q = np.zeros((n_a_hist, n_rp_hist), dtype=np.float64)
    Q[:, n_rp_hist // 2] = pi_a

    # Deterministic low-inflation burn-in to exact steady-state distribution Q*
    log_P = 0.0
    log_S = ss.log_C_ss
    z_hat = p.mu
    pi_hist_6m = np.full(6, p.mu, dtype=np.float64)
    ds_hist_6m = np.full(6, p.mu, dtype=np.float64)
    f12_ss = float(policy.exp_model.predict_f12_pct(z_hat, pi_hist_6m, ds_hist_6m, "none."))
    sL_ss, sU_ss, wL_ss, wU_ss, gu_ss, gd_ss = _interp_ss_at_f12_a(
        f12_ss, policy.f12_grid, a_idx, a_w,
        policy.s_L, policy.s_U, policy.w_L, policy.w_U, policy.g_up, policy.g_dn,
    )

    c_burn_prev = ss.log_C_ss
    burn_c_drift = 0.0
    for _ in range(n_burn):
        Q_a = Proba.T @ Q
        log_S += p.mu
        x_eff = log_S - log_P

        def _res_b(pi_c: float) -> float:
            return _young_2d_price_residual(
                pi_c, Q_a, a_hist, rp_hist, sL_ss, sU_ss, wL_ss, wU_ss, gu_ss, gd_ss,
                MENU_ARR, x_eff, ss.log_C_ss, beta_c, p.theta,
            )

        pi_b = _solve_period_clearing(_res_b, p.mu)
        Q, _, _, _, _, _, _ = _young_2d_push_and_moments(
            pi_b, Q_a, a_hist, rp_hist, sL_ss, sU_ss, wL_ss, wU_ss, gu_ss, gd_ss,
            MENU_ARR, x_eff, ss.log_C_ss, beta_c,
        )
        log_P += pi_b
        c_b = log_S - log_P
        burn_c_drift = abs(c_b - c_burn_prev)
        c_burn_prev = c_b

    log_P = 0.0
    log_S = c_burn_prev
    pi_hist_6m = np.full(6, p.mu, dtype=np.float64)
    ds_hist_6m = np.full(6, p.mu, dtype=np.float64)

    out = {
        k: np.empty(T, dtype=np.float64)
        for k in ("c", "pi", "log_P", "f12_pct", "freq", "mean_abs_dp", "frac_up", "clear_err",
                  "sum_dp1", "sum_dp2", "sum_dp4")
    }

    for t in range(T):
        Q_a = Proba.T @ Q
        ds_t = float(dS_path[t])
        tau_t = float(common_cost_path[t])
        log_S += ds_t

        z_pred = (1.0 - p.rho_z) * p.mu + p.rho_z * z_hat
        e_t = ds_t - z_pred
        z_hat = z_pred + kal.K_S * e_t

        ds_hist_6m = np.roll(ds_hist_6m, -1)
        ds_hist_6m[-1] = ds_t
        ev_str = upcoming_events[t] if upcoming_events is not None else "none."
        f12_t = float(policy.exp_model.predict_f12_pct(z_hat, pi_hist_6m, ds_hist_6m, ev_str))
        sL_t, sU_t, wL_t, wU_t, gu_t, gd_t = _interp_ss_at_f12_a(
            f12_t, policy.f12_grid, a_idx, a_w,
            policy.s_L, policy.s_U, policy.w_L, policy.w_U, policy.g_up, policy.g_dn,
        )

        x_eff = log_S - log_P + tau_t
        if ref_G_surf is not None:
            G_s, z_g, rad_g = ref_G_surf
            pi_guess = float(_interp2_surf(z_hat, x_eff, G_s, z_g, rad_g))
        else:
            pi_guess = ds_t

        def _res_t(pi_c: float) -> float:
            return _young_2d_price_residual(
                pi_c, Q_a, a_hist, rp_hist, sL_t, sU_t, wL_t, wU_t, gu_t, gd_t,
                MENU_ARR, x_eff, ss.log_C_ss, beta_c, p.theta,
            )

        pi_star = _solve_period_clearing(_res_t, pi_guess)
        clear_err = abs(_res_t(pi_star))
        Q, freq_t, s_abs, s_up, s_dp1, s_dp2, s_dp4 = _young_2d_push_and_moments(
            pi_star, Q_a, a_hist, rp_hist, sL_t, sU_t, wL_t, wU_t, gu_t, gd_t,
            MENU_ARR, x_eff, ss.log_C_ss, beta_c,
        )
        log_P += pi_star
        c_t = log_S - log_P

        pi_hist_6m = np.roll(pi_hist_6m, -1)
        pi_hist_6m[-1] = pi_star

        out["c"][t] = c_t
        out["pi"][t] = pi_star
        out["log_P"][t] = log_P
        out["f12_pct"][t] = f12_t
        out["freq"][t] = freq_t
        out["mean_abs_dp"][t] = s_abs / freq_t if freq_t > 1e-12 else 0.0
        out["frac_up"][t] = s_up / freq_t if freq_t > 1e-12 else 0.5
        out["clear_err"][t] = clear_err
        out["sum_dp1"][t] = s_dp1
        out["sum_dp2"][t] = s_dp2
        out["sum_dp4"][t] = s_dp4

    out["burn_c_drift"] = burn_c_drift
    return out


# =============================================================================
# 4. 构造 RE-Grid-2D（零 API 对照）与 LLM-Grid-2D（修订后 prompts.py）
# =============================================================================


def build_re_grid_2d_policy(
    re_sol: BehavioralGE4DSolution,
    re_disc_EV: np.ndarray,
    f12_grid: np.ndarray = GRID2D_F12,
    a_grid: np.ndarray = GRID2D_A,
    gap_grid: np.ndarray = GRID2D_GAP,
) -> StochasticGrid2DPolicy:
    """在完全相同的 (f12, a) 切片上提取精确 GE-v3 RE Ss 阈值与实测宏观需求弹性 beta_c（零 API）。"""
    sol = re_sol.sol
    p = sol.params
    ss = sol.ss
    nf, na = len(f12_grid), len(a_grid)
    sL = np.empty((nf, na), dtype=np.float64)
    sU = np.empty((nf, na), dtype=np.float64)
    wL = np.zeros((nf, na), dtype=np.float64)
    wU = np.zeros((nf, na), dtype=np.float64)
    gu = np.empty((nf, na), dtype=np.float64)
    gd = np.empty((nf, na), dtype=np.float64)

    ir0 = int(np.argmin(np.abs(sol.rad_grid - ss.log_C_ss)))
    for jf, f12 in enumerate(f12_grid):
        z_val = _f12_pct_to_z_val(float(f12), p)
        iz = int(np.argmin(np.abs(sol.z_grid - z_val)))
        for ja, a_val in enumerate(a_grid):
            ia = int(np.argmin(np.abs(sol.a_grid - float(a_val))))
            a_ex = float(sol.a_grid[ia])
            d_row = sol.d_pol[iz, ir0, ia]
            f_row = sol.F_rp[iz, ir0, ia]
            stay = np.where(d_row == 0)[0]
            sL[jf, ja] = 0.5 * (sol.rp_grid[stay[0] - 1] + sol.rp_grid[stay[0]]) + a_ex
            sU[jf, ja] = 0.5 * (sol.rp_grid[stay[-1]] + sol.rp_grid[stay[-1] + 1]) + a_ex
            rp_s = float(f_row[0])
            gu[jf, ja] = rp_s + a_ex
            gd[jf, ja] = rp_s + a_ex

    # Measure exact c_dev sensitivity beta_c = d(sL, sU, rp*)/d(c) at steady z and a=0
    iz0 = int(np.argmin(np.abs(sol.z_grid - p.mu)))
    ia0 = int(np.argmin(np.abs(sol.a_grid)))
    ir_lo = max(0, ir0 - 4)
    ir_hi = min(len(sol.rad_grid) - 1, ir0 + 4)
    dc_span = float(sol.rad_grid[ir_hi] - sol.rad_grid[ir_lo])
    d_lo, d_hi = sol.d_pol[iz0, ir_lo, ia0], sol.d_pol[iz0, ir_hi, ia0]
    st_lo, st_hi = np.where(d_lo == 0)[0], np.where(d_hi == 0)[0]
    sL_lo = 0.5 * (sol.rp_grid[st_lo[0] - 1] + sol.rp_grid[st_lo[0]])
    sL_hi = 0.5 * (sol.rp_grid[st_hi[0] - 1] + sol.rp_grid[st_hi[0]])
    sU_lo = 0.5 * (sol.rp_grid[st_lo[-1]] + sol.rp_grid[st_lo[-1] + 1])
    sU_hi = 0.5 * (sol.rp_grid[st_hi[-1]] + sol.rp_grid[st_hi[-1] + 1])
    rp_lo, rp_hi = float(sol.F_rp[iz0, ir_lo, ia0, 0]), float(sol.F_rp[iz0, ir_hi, ia0, 0])
    beta_c_re = float(np.mean([(sL_hi - sL_lo) / dc_span, (sU_hi - sU_lo) / dc_span, (rp_hi - rp_lo) / dc_span]))

    return StochasticGrid2DPolicy(
        name=f"RE-Grid-2D ({nf}x{na}, beta_c={beta_c_re:.3f})",
        f12_grid=f12_grid,
        a_grid=a_grid,
        gap_grid=gap_grid,
        probs=np.zeros((nf, na, len(gap_grid), len(DISCRETE_MENU_PCT)), dtype=np.float64),
        params=p,
        ss=ss,
        exp_model=LinearExtrapolationExp(p, extrap_slope=1.0),
        beta_c=beta_c_re,
        exact_ss_params=(sL, sU, wL, wU, gu, gd),
    )


def build_llm_grid_2d_policy(
    model: str,
    thinking_level: str = "MEDIUM",
    menu_cost_usd: float = 2117.0,
    reps: int = 2,
    workers: int = 8,
    include_profit_hint: bool = False,
    include_asymmetry_hint: bool = False,
    exp_model: Optional[MacroExpectationModel] = None,
    f12_grid: np.ndarray = GRID2D_F12,
    a_grid: np.ndarray = GRID2D_A,
    gap_grid: np.ndarray = GRID2D_GAP_11,
    use_batch_api: bool = True,
    measure_beta_c: bool = True,
) -> Tuple[StochasticGrid2DPolicy, Dict[str, Any]]:
    """使用修订后信息对称 prompts.py 采样大模型 (f12, a, gap) 二维策略张量与 beta_c（支持 Gemini Batch API 5 折）。"""
    p = model_c_rho099_params(psi_rev=menu_cost_usd / 100_000.0)
    ss = compute_steady_state(p)
    cache_suffix = "" if thinking_level == "LOW" else f"_{thinking_level.lower()}"
    asym_tag = "_asym" if include_asymmetry_hint else ""
    hint_tag = "_hint" if include_profit_hint else ""
    mc_tag = "" if abs(menu_cost_usd - 2117.0) < 1.0 else f"_mc{int(round(menu_cost_usd))}"
    client = CachedGeminiClient(
        model=model,
        cache_name=f"stage2_grid2d_{model}{cache_suffix}{hint_tag}{asym_tag}{mc_tag}",
    )
    sys_fixed = build_system_prompt(
        menu_cost_usd=menu_cost_usd,
        manager_type="regular",
        mode="fixed_expectation",
        menu_order="asc",
        include_asymmetry_hint=include_asymmetry_hint,
    )

    reqs: List[LLMRequest] = []
    for jf, f12 in enumerate(f12_grid):
        for ja, a_val in enumerate(a_grid):
            for jg, gap_val in enumerate(gap_grid):
                rp_cur = float(gap_val) - float(a_val)
                snap = FirmFinancialSnapshot(
                    rp_cur=rp_cur,
                    a_cur=float(a_val),
                    c_dev=0.0,
                    y_scale=1.0,
                    mc_macro_ratio=1.0,
                    menu_cost_usd=menu_cost_usd,
                    fixed_expected_inflation_12m_pct=float(f12),
                )
                up = build_user_prompt(
                    snap,
                    mode="fixed_expectation",
                    template="A",
                    include_profit_hint=include_profit_hint,
                    include_3m_avg=False,
                )
                cid = f"G2_f{f12:.2f}_a{a_val:+.3f}_g{gap_val:+.3f}"
                for r in range(reps):
                    reqs.append(
                        LLMRequest(
                            task_id=cid,
                            system_prompt=sys_fixed,
                            user_prompt=up,
                            rep_idx=r,
                            thinking_level=thinking_level,
                        )
                    )

    # Append 18 c_dev = +-0.02 sensitivity points at (f12=3.36%, a=0) to directly measure LLM's beta_c
    if measure_beta_c:
        Y_ss_arr, mc_ss_arr, _ = macro_aggregates_from_c(np.array([ss.log_C_ss]), p, ss)
        y_ss_val = float(Y_ss_arr[0])
        mc_ss_val = float(mc_ss_arr[0])
        for dc in (-0.02, 0.02):
            Y_arr, mc_arr, _ = macro_aggregates_from_c(np.array([ss.log_C_ss + dc]), p, ss)
            y_sc = float(Y_arr[0] / y_ss_val)
            mc_rat = float(mc_arr[0] / mc_ss_val)
            for gap_val in GRID2D_BETAC_GAP:
                snap = FirmFinancialSnapshot(
                    rp_cur=float(gap_val),
                    a_cur=0.0,
                    c_dev=dc,
                    y_scale=y_sc,
                    mc_macro_ratio=mc_rat,
                    menu_cost_usd=menu_cost_usd,
                    fixed_expected_inflation_12m_pct=3.36,
                )
                up = build_user_prompt(
                    snap,
                    mode="fixed_expectation",
                    template="A",
                    include_profit_hint=include_profit_hint,
                    include_3m_avg=False,
                )
                cid = f"BC_dc{dc:+.2f}_g{gap_val:+.3f}"
                for r in range(reps):
                    reqs.append(
                        LLMRequest(
                            task_id=cid,
                            system_prompt=sys_fixed,
                            user_prompt=up,
                            rep_idx=r,
                            thinking_level=thinking_level,
                        )
                    )

    if use_batch_api:
        res = client.run_batch_api(
            reqs,
            validator=validate_fixed_exp_response,
            display_name=f"menullm_g2d_{model}_{thinking_level.lower()}",
            poll_interval_s=20.0,
            chunk_size=650,
        )
    else:
        res = client.run_batch(
            reqs,
            validator=validate_fixed_exp_response,
            max_workers=workers,
            progress_label=f"Grid2D-{model}",
        )

    by_id: Dict[str, List[Dict[str, Any]]] = {}
    for rec in res:
        by_id.setdefault(rec["task_id"], []).append(rec)

    menu_list = list(DISCRETE_MENU_PCT)
    probs = np.zeros((len(f12_grid), len(a_grid), len(gap_grid), len(menu_list)), dtype=np.float64)
    ok_total = 0
    for jf, f12 in enumerate(f12_grid):
        for ja, a_val in enumerate(a_grid):
            for jg, gap_val in enumerate(gap_grid):
                cid = f"G2_f{f12:.2f}_a{a_val:+.3f}_g{gap_val:+.3f}"
                ok_recs = [r for r in by_id.get(cid, []) if r.get("ok") and r.get("parsed")]
                ok_total += len(ok_recs)
                if ok_recs:
                    for r in ok_recs:
                        dp = int(round(float(r["parsed"]["price_change_pct"])))
                        probs[jf, ja, jg, menu_list.index(dp)] += 1.0
                    probs[jf, ja, jg] /= len(ok_recs)
                else:
                    probs[jf, ja, jg, menu_list.index(0)] = 1.0

    # Measure LLM's own macro demand elasticity beta_c from dc = -0.02 vs +0.02 slices
    beta_c_measured = 1.0 - p.sm  # default 0.30
    beta_c_detail: Dict[str, Any] = {}
    if measure_beta_c:
        bc_probs = np.zeros((2, 1, len(GRID2D_BETAC_GAP), len(menu_list)), dtype=np.float64)
        for jdc, dc in enumerate((-0.02, 0.02)):
            for jg, gap_val in enumerate(GRID2D_BETAC_GAP):
                cid = f"BC_dc{dc:+.2f}_g{gap_val:+.3f}"
                ok_recs = [r for r in by_id.get(cid, []) if r.get("ok") and r.get("parsed")]
                ok_total += len(ok_recs)
                if ok_recs:
                    for r in ok_recs:
                        dp = int(round(float(r["parsed"]["price_change_pct"])))
                        bc_probs[jdc, 0, jg, menu_list.index(dp)] += 1.0
                    bc_probs[jdc, 0, jg] /= len(ok_recs)
                else:
                    bc_probs[jdc, 0, jg, menu_list.index(0)] = 1.0
        bc_sL, bc_sU, _, _, bc_gu, bc_gd = _extract_ss_params_from_grid(GRID2D_BETAC_GAP, bc_probs)
        d_sL = float(bc_sL[1, 0] - bc_sL[0, 0]) / 0.04
        d_sU = float(bc_sU[1, 0] - bc_sU[0, 0]) / 0.04
        d_gu = float(bc_gu[1, 0] - bc_gu[0, 0]) / 0.04
        raw_bc = float(np.mean([d_sL, d_sU, d_gu]))
        # Physical direct cost floor is 1 - s_m = 0.30 (cannot be below direct marginal cost elasticity)
        floor_bc = 1.0 - p.sm
        beta_c_measured = float(np.clip(raw_bc, floor_bc, 0.70)) if math.isfinite(raw_bc) else floor_bc
        beta_c_detail = {
            "sL_lo": round(float(bc_sL[0, 0]), 4), "sL_hi": round(float(bc_sL[1, 0]), 4),
            "sU_lo": round(float(bc_sU[0, 0]), 4), "sU_hi": round(float(bc_sU[1, 0]), 4),
            "gu_lo": round(float(bc_gu[0, 0]), 4), "gu_hi": round(float(bc_gu[1, 0]), 4),
            "raw_slope": round(raw_bc, 4),
            "used_beta_c": round(beta_c_measured, 4),
        }

    pol = StochasticGrid2DPolicy(
        name=f"LLM-2D-{model}-{thinking_level}",
        f12_grid=f12_grid,
        a_grid=a_grid,
        gap_grid=gap_grid,
        probs=probs,
        params=p,
        ss=ss,
        exp_model=exp_model if exp_model is not None else LinearExtrapolationExp(p, extrap_slope=1.0),
        beta_c=beta_c_measured,
    )
    meta = {
        "model": model,
        "thinking_level": thinking_level,
        "menu_cost_usd": menu_cost_usd,
        "grid_shape": [len(f12_grid), len(a_grid), len(gap_grid)],
        "reps": reps,
        "use_batch_api": use_batch_api,
        "include_profit_hint": include_profit_hint,
        "include_asymmetry_hint": include_asymmetry_hint,
        "ok_rate": ok_total / max(1, len(reqs)),
        "beta_c_detail": beta_c_detail,
        "ss_summary": {
            "s_L_at_336": [round(float(x), 4) for x in pol.s_L[2]],
            "s_U_at_336": [round(float(x), 4) for x in pol.s_U[2]],
            "g_up_at_336": [round(float(x), 4) for x in pol.g_up[2]],
            "g_dn_at_336": [round(float(x), 4) for x in pol.g_dn[2]],
        },
        "api_stats": client.stats,
    }
    return pol, meta


# =============================================================================
# 5. 统一无噪 Young 动态与非目标静态矩评测套件（含 Alvarez et al. 2016 峰度）
# =============================================================================


def _compute_kurtosis_from_young(sim: Dict[str, Any], burn: int = 0) -> Dict[str, float]:
    """根据 Young 直方图累计的非零调价矩计算 Alvarez et al. (2016) 峰度与非目标静态矩。"""
    f_arr = sim["freq"][burn:]
    tot_f = float(np.sum(f_arr))
    if tot_f <= 1e-12:
        return {"kurtosis_raw": float("nan"), "kurtosis_centered": float("nan")}
    m1 = float(np.sum(sim["sum_dp1"][burn:])) / tot_f
    m2 = float(np.sum(sim["sum_dp2"][burn:])) / tot_f
    m4 = float(np.sum(sim["sum_dp4"][burn:])) / tot_f
    kurt_raw = m4 / max(m2 * m2, 1e-18)
    # Approximate centered variance & raw-vs-centered note
    var_c = max(m2 - m1 * m1, 1e-18)
    return {
        "mean_dp_pct": m1 * 100.0,
        "std_dp_pct": math.sqrt(var_c) * 100.0,
        "kurtosis_raw": kurt_raw,
    }


def evaluate_grid2d_battery(
    policy: StochasticGrid2DPolicy,
    p_ref: GE4DParams,
    ref_G_surf: Tuple[np.ndarray, np.ndarray, np.ndarray],
    T_steady: int = 600,
    burn: int = 120,
    n_rp_hist: int = 321,
) -> Dict[str, Any]:
    """在完全相同的无噪 Young 二维出清引擎上评测稳态矩（含峰度）、货币 IRF、共同成本与 6pp 反通胀。"""
    # 1. Antithetic steady-state pair (T_steady * 2 = 1,200 valid months, zero drift)
    rng = np.random.default_rng(202601)
    T_tot = T_steady + burn
    u_eps = rng.standard_normal(T_tot)
    eta_eps = rng.standard_normal(T_tot)

    c_all, pi_all, freq_all, dp_all, up_all, err_all = [], [], [], [], [], []
    sum_f, sum_dp1, sum_dp2, sum_dp4 = 0.0, 0.0, 0.0, 0.0
    for sign in (1.0, -1.0):
        dS = np.empty(T_tot, dtype=np.float64)
        zt = p_ref.mu
        for t in range(T_tot):
            zt = (1.0 - p_ref.rho_z) * p_ref.mu + p_ref.rho_z * zt + sign * p_ref.sigma_u * u_eps[t]
            dS[t] = zt + sign * p_ref.sigma_eta * eta_eps[t]
        sim = simulate_young_2d_grid_path(
            policy, dS, n_burn=120, n_rp_hist=n_rp_hist, ref_G_surf=ref_G_surf
        )
        c_all.append(sim["c"][burn:])
        pi_all.append(sim["pi"][burn:])
        freq_all.append(sim["freq"][burn:])
        dp_all.append(sim["mean_abs_dp"][burn:])
        up_all.append(sim["frac_up"][burn:])
        err_all.append(sim["clear_err"][burn:])
        sum_f += float(np.sum(sim["freq"][burn:]))
        sum_dp1 += float(np.sum(sim["sum_dp1"][burn:]))
        sum_dp2 += float(np.sum(sim["sum_dp2"][burn:]))
        sum_dp4 += float(np.sum(sim["sum_dp4"][burn:]))

    m1 = sum_dp1 / max(sum_f, 1e-12)
    m2 = sum_dp2 / max(sum_f, 1e-12)
    m4 = sum_dp4 / max(sum_f, 1e-12)
    kurt_raw = m4 / max(m2 * m2, 1e-18)

    c_cat = np.concatenate(c_all)
    pi_cat = np.concatenate(pi_all)
    steady = {
        "freq_monthly_pct": float(np.mean(np.concatenate(freq_all))) * 100.0,
        "mean_abs_dp_pct": float(np.mean(np.concatenate(dp_all))) * 100.0,
        "frac_up_pct": float(np.mean(np.concatenate(up_all))) * 100.0,
        "kurtosis_all2016": float(kurt_raw),
        "kurtosis_over_freq_ratio": float(kurt_raw / max(float(np.mean(np.concatenate(freq_all))), 1e-6)),
        "mean_dp_pct": float(m1 * 100.0),
        "var_c_x1e4": float(np.var(c_cat, ddof=1)) * 1e4,
        "pi_ann_mean_pct": float(np.mean(pi_cat)) * 1200.0,
        "max_clear_err": float(np.max(np.concatenate(err_all))),
    }

    # 2. Deterministic noise-free monetary shock IRF (H = 72)
    H = 72
    ds_base = np.full(H, p_ref.mu, dtype=np.float64)
    ds_mon = ds_base.copy()
    ds_mon[0] += p_ref.sigma_eta
    yb = simulate_young_2d_grid_path(policy, ds_base, n_burn=150, n_rp_hist=n_rp_hist, ref_G_surf=ref_G_surf)
    ym = simulate_young_2d_grid_path(policy, ds_mon, n_burn=150, n_rp_hist=n_rp_hist, ref_G_surf=ref_G_surf)
    irf_c_pct = 100.0 * (ym["c"] - yb["c"]) / p_ref.sigma_eta
    mon_irf = {
        "h0_pct": float(irf_c_pct[0]),
        "cum_mult_12m": float(np.sum(irf_c_pct[:12]) / 100.0),
        "cum_mult_36m": float(np.sum(irf_c_pct[:36]) / 100.0),
        "cum_mult_60m": float(np.sum(irf_c_pct[:60]) / 100.0),
        "cum_pos_mult": float(np.sum(irf_c_pct[irf_c_pct > 0.0]) / 100.0),
        "half_life_months": _compute_half_life(irf_c_pct),
        "burn_c_drift": float(yb["burn_c_drift"]),
        "max_clear_err": float(max(np.max(yb["clear_err"]), np.max(ym["clear_err"]))),
    }

    # 3. Common cost shocks (+-10%, +-5%)
    cost_out: Dict[str, Any] = {}
    for w_pct in (10.0, -10.0, 5.0, -5.0):
        tau = np.full(H, w_pct / 100.0, dtype=np.float64)
        yt = simulate_young_2d_grid_path(
            policy, ds_base, common_cost_path=tau, n_burn=150, n_rp_hist=n_rp_hist, ref_G_surf=ref_G_surf
        )
        pt = (yt["log_P"] - yb["log_P"]) / (w_pct / 100.0)
        cost_out[f"{w_pct:+.0f}%"] = {
            "pt_h0_pct": float(pt[0]) * 100.0,
            "pt_h3_pct": float(pt[3]) * 100.0,
            "pt_h11_pct": float(pt[11]) * 100.0,
        }
    u10, d10 = cost_out["+10%"]["pt_h0_pct"], cost_out["-10%"]["pt_h0_pct"]
    u5, d5 = cost_out["+5%"]["pt_h0_pct"], cost_out["-5%"]["pt_h0_pct"]
    cost_out["asym_10pct_h0"] = float(u10 / d10) if abs(d10) > 1e-6 else float("nan")
    cost_out["asym_5pct_h0"] = float(u5 / d5) if abs(d5) > 1e-6 else float("nan")

    # 4. 6pp unannounced Kalman-learning disinflation
    T_high, T_post = 120, 72
    ds_dis = np.concatenate([np.full(T_high, p_ref.mu + 0.06 / 12.0), np.full(T_post, p_ref.mu)])
    ds_norm = np.full(T_high + T_post, p_ref.mu)
    yd = simulate_young_2d_grid_path(policy, ds_dis, n_burn=150, n_rp_hist=n_rp_hist, ref_G_surf=ref_G_surf)
    yn = simulate_young_2d_grid_path(policy, ds_norm, n_burn=150, n_rp_hist=n_rp_hist, ref_G_surf=ref_G_surf)
    gap_post = 100.0 * (yd["c"][T_high:] - yn["c"][T_high:])
    pi_post = 1200.0 * yd["pi"][T_high:]
    pre_gap = float(100.0 * (yd["c"][T_high - 1] - yn["c"][T_high - 1]))
    min_gap = float(np.min(gap_post[:36]))
    disinf = {
        "peak_to_trough_drop_pp": float(pre_gap - min_gap),
        "cum_excess_pi_12m_pp": float(np.sum(pi_post[:12] - 1200.0 * p_ref.mu) / 12.0),
        "sr_T24": float(-np.sum(gap_post[:24]) / 12.0 / 6.0),
        "sr_T36": float(-np.sum(gap_post[:36]) / 12.0 / 6.0),
        "sr_T60": float(-np.sum(gap_post[:60]) / 12.0 / 6.0),
    }

    return {"steady": steady, "monetary_irf": mon_irf, "common_cost": cost_out, "disinflation_6pp": disinf}


# =============================================================================
# 6. 零 API 验收：五方封版模型 + RE-Grid-2D 对标（含 Alvarez et al. 2016 峰度）
# =============================================================================


def run_verify_2d(n_rp_hist: int = 321) -> Dict[str, Any]:
    """零 API 验收：重载五方 GE-v3 封版张量，并验收 RE-Grid-2D 在无噪 Young 引擎上的全套矩精度。"""
    t0 = time.perf_counter()
    print("=== [verify-2d] 零 API 验收：五方 GE-v3 封版基准 + RE-Grid-2D 二维无噪 Young 出清 ===", flush=True)
    summary = json.loads(SUMMARY_5WAY_PATH.read_text(encoding="utf-8"))
    re_sol, re_disc_ev = load_ge_v3_solution("re")
    p_ref = re_sol.sol.params
    ref_G = (re_sol.sol.G_surf, re_sol.sol.z_grid, re_sol.sol.rad_grid)

    # 1. Verify all 5 sealed pure-theory .npz reloads cleanly match sealed Young IRF
    theory_check: Dict[str, Any] = {}
    H = 72
    ds_base = np.full(H, p_ref.mu)
    ds_mon = ds_base.copy()
    ds_mon[0] += p_ref.sigma_eta
    for vtag, skey in (
        ("re", "re_rho099"),
        ("diag", "diag_theta05"),
        ("cog", "cog_mq085"),
        ("diag_cog_05", "diag_cog_05_085_rho099"),
        ("diag_cog_10", "diag_cog_10_085_rho099"),
    ):
        bsol, _ = load_ge_v3_solution(vtag)
        yb = simulate_behavioral_young_path(bsol, ds_base, n_rp_hist=641)
        ym = simulate_behavioral_young_path(bsol, ds_mon, n_rp_hist=641)
        irf = 100.0 * (ym["c"] - yb["c"]) / p_ref.sigma_eta
        m36 = float(np.sum(irf[:36]) / 100.0)
        m36_ref = float(summary[skey]["monetary_irf"]["cum_output_mult_36m"])
        diff = abs(m36 - m36_ref)
        theory_check[vtag] = {"young_36m": m36, "sealed_36m": m36_ref, "abs_diff": diff}
        print(f"  [Reload {vtag:11s}] Young 36m={m36:.4f} vs sealed={m36_ref:.4f} (diff={diff:.2e})", flush=True)

    # 2. Build & evaluate RE-Grid-2D (5 f12 x 5 a x 13 gap = 325 nodes)
    re_grid_2d = build_re_grid_2d_policy(re_sol, re_disc_ev)
    eval_2d = evaluate_grid2d_battery(re_grid_2d, p_ref, ref_G, T_steady=600, burn=120, n_rp_hist=n_rp_hist)

    # Compare directly against sealed RE continuous & 11-point discrete
    re_s = summary["re_rho099"]
    st = eval_2d["steady"]
    irf = eval_2d["monetary_irf"]
    cc = eval_2d["common_cost"]
    dis = eval_2d["disinflation_6pp"]
    print("\n--- RE-Grid-2D (5x5x13 = 325 点, 无噪 Young 出清) vs GE-v3 精确 RE 对账 ---", flush=True)
    print(
        f"  稳态月频:       RE-Grid-2D = {st['freq_monthly_pct']:.3f}%  | "
        f"精确 RE (11档/连续) = {re_s['steady_discrete_11']['f_a_monthly']*100:.3f}% / {re_s['steady_continuous']['f_a_monthly']*100:.3f}%"
    )
    print(
        f"  平均绝对调幅:   RE-Grid-2D = {st['mean_abs_dp_pct']:.2f}%   | "
        f"精确 RE (11档/连续) = {re_s['steady_discrete_11']['mean_abs_dp']*100:.2f}% / {re_s['steady_continuous']['mean_abs_dp']*100:.2f}%"
    )
    print(
        f"  涨价占比/峰度:  RE-Grid-2D = {st['frac_up_pct']:.1f}% / Kurt={st['kurtosis_all2016']:.2f} "
        f"(Alvarez et al. 2016 K/f={st['kurtosis_over_freq_ratio']:.1f})"
    )
    print(
        f"  稳态 V(C)x1e4:  RE-Grid-2D = {st['var_c_x1e4']:.4f}   | "
        f"精确 RE (11档/连续) = {re_s['steady_discrete_11']['var_c_x1e4']:.4f} / {re_s['steady_continuous']['var_c_x1e4']:.4f}"
    )
    print(
        f"  稳态年化通胀:   RE-Grid-2D = {st['pi_ann_mean_pct']:.3f}%  | 理论 = 3.360% | max_clear_err = {st['max_clear_err']:.2e}"
    )
    print(
        f"  Young 货币 IRF: RE-Grid-2D 36m/60m/pos = {irf['cum_mult_36m']:.3f} / {irf['cum_mult_60m']:.3f} / {irf['cum_pos_mult']:+.3f} "
        f"(HL={irf['half_life_months']:.2f}m, drift={irf['burn_c_drift']:.2e})"
    )
    print(
        f"                  精确 RE    36m/60m/pos = {re_s['monetary_irf']['cum_output_mult_36m']:.3f} / "
        f"{re_s['monetary_irf']['cum_output_mult_60m']:.3f} / {re_s['monetary_irf']['cum_pos_mult']:+.3f} "
        f"(HL={re_s['monetary_irf']['half_life_months']:.2f}m)"
    )
    print(
        f"  共同成本 ±10%:  RE-Grid-2D = {cc['+10%']['pt_h0_pct']:.1f}% / {cc['-10%']['pt_h0_pct']:.1f}% ({cc['asym_10pct_h0']:.2f}x) | "
        f"精确 RE = {re_s['common_cost_tariffs']['cost_up_10pct']['pass_through_h0']*100:.1f}% / "
        f"{re_s['common_cost_tariffs']['cost_down_10pct']['pass_through_h0']*100:.1f}% ({re_s['common_cost_tariffs']['asymmetry_10pct_h0_ratio']:.2f}x)"
    )
    print(
        f"  共同成本 ±5%:   RE-Grid-2D = {cc['+5%']['pt_h0_pct']:.1f}% / {cc['-5%']['pt_h0_pct']:.1f}% ({cc['asym_5pct_h0']:.2f}x) | "
        f"精确 RE = {re_s['common_cost_tariffs']['cost_up_5pct']['pass_through_h0']*100:.1f}% / "
        f"{re_s['common_cost_tariffs']['cost_down_5pct']['pass_through_h0']*100:.1f}% ({re_s['common_cost_tariffs']['asymmetry_5pct_h0_ratio']:.2f}x)"
    )
    print(
        f"  6pp 反通胀:     RE-Grid-2D 峰谷跌幅={dis['peak_to_trough_drop_pp']:.3f}pp, SR(24/36/60)={dis['sr_T24']:.3f}/{dis['sr_T36']:.3f}/{dis['sr_T60']:.3f}"
    )
    print(
        f"                  精确 RE    峰谷跌幅={re_s['disinflation_6pp']['peak_to_trough_drop_pct']:.3f}pp, "
        f"SR(24/36/60)={re_s['disinflation_6pp']['sacrifice_ratio_by_truncation']['T24']:.3f}/"
        f"{re_s['disinflation_6pp']['sacrifice_ratio_by_truncation']['T36']:.3f}/"
        f"{re_s['disinflation_6pp']['sacrifice_ratio_by_truncation']['T60']:.3f}"
    )

    out = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "grid_shape": [len(GRID2D_F12), len(GRID2D_A), len(GRID2D_GAP)],
            "n_rp_hist": n_rp_hist,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
        "five_way_reload_check": theory_check,
        "re_grid_2d": eval_2d,
    }
    out_path = OUT_DIR / "stage2_verify_re_grid_2d.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nverify-2d completed in {time.perf_counter() - t0:.1f}s -> {out_path}", flush=True)
    return out


# =============================================================================
# 7. 轻量复测修订后 prompts.py（C1 外推 + 固定预期成本非对称 + L115 消融）
# =============================================================================


def run_probe_revised(
    model: str = "gemini-4-carbon",
    thinking_level: str = "LOW",
    reps: int = 3,
    workers: int = 8,
) -> Dict[str, Any]:
    """少量 API 复测修订后 prompts.py：验证补齐 sigma_u 分位数、删 3 月均值、去 L115 非对称提示后的变化。"""
    t0 = time.perf_counter()
    menu_cost_usd = 2117.0
    p_ref = model_c_rho099_params()
    kal = solve_public_kalman(p_ref)
    cache_suffix = "" if thinking_level == "LOW" else f"_{thinking_level.lower()}"
    client = CachedGeminiClient(model=model, cache_name=f"stage2_revised_probe_{model}{cache_suffix}")

    sys_full_clean = build_system_prompt(menu_cost_usd, "regular", "full", "asc", include_asymmetry_hint=False)
    sys_fix_clean = build_system_prompt(menu_cost_usd, "regular", "fixed_expectation", "asc", include_asymmetry_hint=False)
    sys_fix_asym = build_system_prompt(menu_cost_usd, "regular", "fixed_expectation", "asc", include_asymmetry_hint=True)

    reqs: List[LLMRequest] = []
    # Part A: C1 8 histories under clean revised prompt (sigma_u quantiles + no 3m avg + no_hint)
    for sc_name, hist in C1_HISTORIES.items():
        snap = FirmFinancialSnapshot(
            rp_cur=0.0, a_cur=0.0, c_dev=0.0, y_scale=1.0, mc_macro_ratio=1.0,
            menu_cost_usd=menu_cost_usd, history_pi_monthly_pct=hist,
        )
        up = build_user_prompt(snap, mode="full", template="A", include_profit_hint=False, include_3m_avg=False)
        for r in range(reps):
            reqs.append(LLMRequest(f"C1_{sc_name}", sys_full_clean, up, r, thinking_level=thinking_level))

    # Part B: Fixed-expectation cost asymmetry (+-10%, +-5%) under clean (no L115) vs asym_hint (with L115)
    for tag, sys_p in (("clean", sys_fix_clean), ("with_L115", sys_fix_asym)):
        for w in (10.0, -10.0, 5.0, -5.0):
            for rp0 in (-0.02, 0.00, 0.02):
                snap = FirmFinancialSnapshot(
                    rp_cur=rp0, a_cur=0.0, c_dev=0.0, y_scale=1.0, mc_macro_ratio=1.0,
                    menu_cost_usd=menu_cost_usd, cost_wedge_pct=w, fixed_expected_inflation_12m_pct=3.36,
                )
                up = build_user_prompt(snap, mode="fixed_expectation", template="A", include_profit_hint=False)
                for r in range(reps):
                    reqs.append(LLMRequest(f"B_{tag}_w{w:+.0f}_rp{rp0:+.2f}", sys_p, up, r, thinking_level=thinking_level))

    def _val(obj: Dict[str, Any]) -> bool:
        return validate_full_response(obj) if "expected_inflation_12m_pct" in obj else validate_fixed_exp_response(obj)

    res = client.run_batch(reqs, validator=_val, max_workers=workers, progress_label=f"RevisedProbe-{model}")
    by_id: Dict[str, List[Dict[str, Any]]] = {}
    for rec in res:
        by_id.setdefault(rec["task_id"], []).append(rec)

    # Summarize C1 revision ratios vs RE Kalman
    c1_rows = []
    ratios = []
    base_f12 = float(
        np.mean([float(r["parsed"]["expected_inflation_12m_pct"]) for r in by_id["C1_base_flat"] if r.get("ok")])
    )
    for sc_name, hist in C1_HISTORIES.items():
        zh = p_ref.mu
        for pi_m in hist:
            zp = (1.0 - p_ref.rho_z) * p_ref.mu + p_ref.rho_z * zh
            zh = zp + kal.K_S * (pi_m / 100.0 - zp)
        re_f12 = float(forecast_12m_behavioral(np.array([zh]), p_ref, m_cog=1.0)[0]) * 100.0
        ok = [r["parsed"] for r in by_id[f"C1_{sc_name}"] if r.get("ok")]
        ai_f12 = float(np.mean([float(x["expected_inflation_12m_pct"]) for x in ok]))
        re_rev = re_f12 - 1200.0 * p_ref.mu
        ai_rev = ai_f12 - base_f12
        rat = ai_rev / re_rev if abs(re_rev) > 0.05 else float("nan")
        if math.isfinite(rat):
            ratios.append(rat)
        c1_rows.append({"scenario": sc_name, "re_f12": round(re_f12, 3), "ai_f12": round(ai_f12, 3), "ratio": round(rat, 2) if math.isfinite(rat) else None})

    # Summarize Module B fixed-exp asymmetry (clean vs with_L115)
    b_summary: Dict[str, Any] = {}
    for tag in ("clean", "with_L115"):
        pt = {}
        for w in (10.0, -10.0, 5.0, -5.0):
            dps = []
            for rp0 in (-0.02, 0.00, 0.02):
                ok = [r["parsed"] for r in by_id[f"B_{tag}_w{w:+.0f}_rp{rp0:+.2f}"] if r.get("ok")]
                dps.extend([float(x["price_change_pct"]) for x in ok])
            pt[f"{w:+.0f}%"] = float(np.mean(dps)) / w
        b_summary[tag] = {
            "pt": {k: round(v * 100.0, 1) for k, v in pt.items()},
            "asym_10pct": round(pt["+10%"] / max(pt["-10%"], 1e-6), 2),
            "asym_5pct": round(pt["+5%"] / max(pt["-5%"], 1e-6), 2),
        }

    out = {
        "meta": {
            "model": model,
            "thinking_level": thinking_level,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "api_stats": client.stats,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "c1_revised": {"base_flat_f12": round(base_f12, 3), "mean_ratio_vs_re": round(float(np.mean(ratios)), 2), "rows": c1_rows},
        "mod_b_l115_ablation": b_summary,
    }
    safe_m = model.replace("/", "_") + ("" if thinking_level == "LOW" else f"_{thinking_level.lower()}")
    out_path = OUT_DIR / f"stage2_revised_probe_{safe_m}.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"=== [probe-revised] {model} ({thinking_level}) ===", flush=True)
    print(f"  C1 revised mean ratio vs RE: {out['c1_revised']['mean_ratio_vs_re']:.2f}x (base_flat={base_f12:.2f}%)", flush=True)
    for tag, bs in b_summary.items():
        print(f"  Mod B ({tag:9s}): pt={bs['pt']}, asym_10={bs['asym_10pct']:.2f}x, asym_5={bs['asym_5pct']:.2f}x", flush=True)
    print(f"Saved -> {out_path}", flush=True)
    return out


def run_stage2_llm_2d(
    model: str = "gemini-4-carbon",
    thinking_level: str = "MEDIUM",
    menu_cost_usd: float = 2117.0,
    reps: int = 2,
    use_batch_api: bool = True,
    n_rp_hist: int = 321,
) -> Dict[str, Any]:
    """阶段 2 正式二维无噪一般均衡赛马：用 Batch API (5 折) 采样旗舰大模型并输出六方完整对照。"""
    t0 = time.perf_counter()
    print(
        f"=== [run-2d-llm] 阶段 2 正式二维一般均衡 | {model} ({thinking_level}) | "
        f"menu_cost=${menu_cost_usd:,.0f} | reps={reps} | batch_api={use_batch_api} ===",
        flush=True,
    )
    re_sol, re_disc_ev = load_ge_v3_solution("re")
    p_ref = re_sol.sol.params
    ref_G = (re_sol.sol.G_surf, re_sol.sol.z_grid, re_sol.sol.rad_grid)

    # Load model-specific revised C1 parameters if available
    safe_m = model.replace("/", "_") + ("" if thinking_level == "LOW" else f"_{thinking_level.lower()}")
    rev_path = OUT_DIR / f"stage2_revised_probe_{safe_m}.json"
    slope_1m, slope_up, slope_dn, f12_base, lin_slope = 0.65, 1.34, 0.69, 3.40, 0.95
    if rev_path.exists():
        rd = json.loads(rev_path.read_text(encoding="utf-8"))["c1_revised"]
        f12_base = float(rd.get("base_flat_f12", 3.40))
        lin_slope = float(rd.get("mean_ratio_vs_re", 0.95))
        rmap = {r["scenario"]: r["ratio"] for r in rd["rows"] if r["ratio"] is not None}
        s1 = [rmap[k] for k in ("one_shock_+0.6", "one_shock_+1.2", "one_shock_-0.6") if k in rmap]
        su = [rmap[k] for k in ("two_shocks_+0.6", "three_shocks_+0.6", "three_shocks_+1.0") if k in rmap]
        if s1:
            slope_1m = float(np.mean(s1))
        if su:
            slope_up = float(np.mean(su))
        if "two_shocks_-0.6" in rmap:
            slope_dn = float(rmap["two_shocks_-0.6"])

    exp_nonlin = NonlinearC1Exp(p_ref, slope_1m=slope_1m, slope_up_run=slope_up, slope_dn_run=slope_dn, f12_base_pct=f12_base)
    exp_linear = LinearExtrapolationExp(p_ref, extrap_slope=lin_slope, f12_base_pct=f12_base)

    llm_pol, llm_meta = build_llm_grid_2d_policy(
        model=model,
        thinking_level=thinking_level,
        menu_cost_usd=menu_cost_usd,
        reps=reps,
        include_profit_hint=False,
        include_asymmetry_hint=False,
        exp_model=exp_nonlin,
        f12_grid=GRID2D_F12,
        a_grid=GRID2D_A,
        gap_grid=GRID2D_GAP_11,
        use_batch_api=use_batch_api,
        measure_beta_c=True,
    )
    print(f"  LLM Ss @ 3.36%: sL={llm_meta['ss_summary']['s_L_at_336']}, sU={llm_meta['ss_summary']['s_U_at_336']}", flush=True)
    print(f"  LLM beta_c detail: {llm_meta['beta_c_detail']}", flush=True)

    # Evaluate LLM under both nonlinear regime-detection C1 and linear C1 (zero extra API!)
    ev_nonlin = evaluate_grid2d_battery(llm_pol, p_ref, ref_G, T_steady=600, burn=120, n_rp_hist=n_rp_hist)
    llm_pol_lin = StochasticGrid2DPolicy(
        name=f"LLM-2D-Lin-{model}-{thinking_level}",
        f12_grid=llm_pol.f12_grid,
        a_grid=llm_pol.a_grid,
        gap_grid=llm_pol.gap_grid,
        probs=llm_pol.probs,
        params=llm_pol.params,
        ss=llm_pol.ss,
        exp_model=exp_linear,
        beta_c=llm_pol.beta_c,
    )
    ev_linear = evaluate_grid2d_battery(llm_pol_lin, p_ref, ref_G, T_steady=600, burn=120, n_rp_hist=n_rp_hist)

    # Also evaluate RE-Grid-2D on exact same 11-gap/Young settings for direct apples-to-apples grid check
    re_grid_2d = build_re_grid_2d_policy(re_sol, re_disc_ev, gap_grid=GRID2D_GAP_11)
    ev_re_2d = evaluate_grid2d_battery(re_grid_2d, p_ref, ref_G, T_steady=600, burn=120, n_rp_hist=n_rp_hist)

    for tag, ev in (
        ("RE-Grid-2D", ev_re_2d),
        (f"LLM-2D (Nonlin C1)", ev_nonlin),
        (f"LLM-2D (Linear C1)", ev_linear),
    ):
        st, irf, cc, dis = ev["steady"], ev["monetary_irf"], ev["common_cost"], ev["disinflation_6pp"]
        print(
            f"  [{tag:20s}] freq={st['freq_monthly_pct']:.2f}%, |dp|={st['mean_abs_dp_pct']:.2f}%, "
            f"up={st['frac_up_pct']:.1f}%, Kurt={st['kurtosis_all2016']:.2f}, V(C)={st['var_c_x1e4']:.4f}e-4 | "
            f"IRF(36m/60m/pos)={irf['cum_mult_36m']:.3f}/{irf['cum_mult_60m']:.3f}/{irf['cum_pos_mult']:+.3f} (HL={irf['half_life_months']:.2f}m) | "
            f"±10%={cc['+10%']['pt_h0_pct']:.1f}/{cc['-10%']['pt_h0_pct']:.1f}% ({cc['asym_10pct_h0']:.2f}x), "
            f"±5%={cc['+5%']['pt_h0_pct']:.1f}/{cc['-5%']['pt_h0_pct']:.1f}% ({cc['asym_5pct_h0']:.2f}x) | "
            f"Disinf={dis['peak_to_trough_drop_pp']:.3f}pp (SR60={dis['sr_T60']:.3f})",
            flush=True,
        )

    out = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": model,
            "thinking_level": thinking_level,
            "menu_cost_usd": menu_cost_usd,
            "exp_params": {
                "f12_base": f12_base,
                "slope_1m": round(slope_1m, 3),
                "slope_up_run": round(slope_up, 3),
                "slope_dn_run": round(slope_dn, 3),
                "linear_slope": round(lin_slope, 3),
            },
            "llm_meta": llm_meta,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "re_grid_2d": ev_re_2d,
        "llm_2d_nonlinear_c1": ev_nonlin,
        "llm_2d_linear_c1": ev_linear,
    }
    mc_tag = "" if abs(menu_cost_usd - 2117.0) < 1.0 else f"_mc{int(round(menu_cost_usd))}"
    out_path = OUT_DIR / f"stage2_6way_ge_{safe_m}{mc_tag}.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="MenuLLM Stage 2 2D noise-free Young GE harness")
    ap.add_argument("--mode", choices=["verify-2d", "probe-revised", "run-2d-llm"], default="verify-2d")
    ap.add_argument("--model", type=str, default="gemini-4-carbon")
    ap.add_argument("--thinking-level", type=str, default="MEDIUM", choices=["LOW", "MEDIUM", "HIGH"])
    ap.add_argument("--menu-cost-usd", type=float, default=2117.0)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--n-rp-hist", type=int, default=321)
    ap.add_argument("--no-batch-api", action="store_true")
    args = ap.parse_args()
    if args.mode == "verify-2d":
        run_verify_2d(n_rp_hist=args.n_rp_hist)
    elif args.mode == "probe-revised":
        run_probe_revised(
            model=args.model,
            thinking_level=args.thinking_level,
            reps=args.reps,
            workers=args.workers,
        )
    else:
        run_stage2_llm_2d(
            model=args.model,
            thinking_level=args.thinking_level,
            menu_cost_usd=args.menu_cost_usd,
            reps=args.reps,
            use_batch_api=not args.no_batch_api,
            n_rp_hist=args.n_rp_hist,
        )


if __name__ == "__main__":
    main()
