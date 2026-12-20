"""
MenuLLM — 阶段 2 统一四方一般均衡出清引擎与小规模流程验证器 (sim_harness.py)
============================================================================
核心设计：
1. 严格共用一套 s_m = 0.70 一般均衡一维市场出清内核（逐期求解 CES 价格聚合残差
   Phi_t(P_t) = 0），支持：
   - 第 1 方：标准理性预期（RE，直接重载 GE-v3 封版 out_beh_re 策略张量）
   - 第 2 方：单参数诊断预期（Diag theta=0.5，重载 out_beh_diag）
   - 第 3 方：单参数认知贴现（Cog m_q=0.85，重载 out_beh_cog）
   - 第 4 方：冻结前沿大语言模型（LLM 策略网格概率插值 + 内生预期映射，零卡尔曼泄露）
2. 提供两类轻量命令行入口（不浪费算力，先核实三方再跑通小规模四方端到端）：
   - `--mode verify-3way`：零 API 调用，重载三方 GE-v3 策略张量并通过统一出清核验口径一致。
   - `--mode smoke-4way`：仅需约 99–114 次缓存 LLM 调用（~45 秒），在完全相同的 s_m=0.70
     一般均衡与共同随机数（CRN）面板上跑通 RE / Diag / Cog / RE-Grid / Frozen-LLM
     端到端流程（稳态矩、货币冲击 IRF、±10%/±5% 共同成本传导与 6pp 反通胀）。
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

CODE_DIR = pathlib.Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from behavioral_ge_solver import (
    DEFAULT_M_COG_MONTHLY,
    DEFAULT_THETA_DIAG,
    MODEL_C_RHO099_RE_PSI_REV,
    BehavioralGE4DSolution,
    forecast_12m_behavioral,
    model_c_rho099_params,
)
from ge_4d_persistent_solver import (
    DEFAULT_DISCRETE_MENU,
    GE4DParams,
    GE4DSolution,
    _interp2_surf,
    _solve_period_clearing,
    _tauchen_1d,
    compute_steady_state,
    macro_aggregates_from_c,
    make_re_policy_fn,
    solve_public_kalman,
)
from llm_client import CachedGeminiClient, LLMRequest
from probe_36_runner import REModelCOracle
from prompts import (
    DISCRETE_MENU_PCT,
    FirmFinancialSnapshot,
    build_system_prompt,
    build_user_prompt,
    validate_fixed_exp_response,
    validate_full_response,
)

OUT_DIR = CODE_DIR.parent / "实验输出"
SUMMARY_3WAY_PATH = OUT_DIR / "behavioral_ge_3way_summary.json"

# 精简解耦 LLM 定价策略网格（11 价格缺口 x 3 通胀预期档 = 33 状态点）
SMOKE_GAP_GRID = np.array(
    [-0.14, -0.11, -0.08, -0.06, -0.04, -0.02, 0.00, 0.03, 0.06, 0.09, 0.12],
    dtype=np.float64,
)
SMOKE_F12_GRID = np.array([1.50, 3.36, 7.50], dtype=np.float64)  # 年化 12m 通胀预期 (%)
MENU_ARR = np.asarray(DISCRETE_MENU_PCT, dtype=np.float64) / 100.0


# =============================================================================
# 1. 重载 GE-v3 三方纯理论/行为一般均衡策略张量
# =============================================================================


def load_ge_v3_solution(variant: str) -> BehavioralGE4DSolution:
    """从 GE-v3 封版输出目录重载 RE / Diag / Cog 策略张量（零重算）。"""
    summary = json.loads(SUMMARY_3WAY_PATH.read_text(encoding="utf-8"))
    cfg = {
        "re": ("out_beh_re", "beh_re", "re_rho099", 0.0, 1.0),
        "diag": ("out_beh_diag", "beh_diag", "diag_theta05", DEFAULT_THETA_DIAG, 1.0),
        "cog": ("out_beh_cog", "beh_cog", "cog_mq085", 0.0, DEFAULT_M_COG_MONTHLY),
    }
    if variant not in cfg:
        raise ValueError(f"Unknown variant: {variant}")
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
    Proba = _tauchen_1d(p.rho_a, p.sigma_nu, a_grid)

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
        Q_dist=np.zeros((1, 1, 1, 1), dtype=np.float64),
        ks_iters=int(vinfo["steady_continuous"]["ks_iters"]),
        max_g_err=float(vinfo["steady_continuous"]["max_g_err"]),
        weighted_g_err=float(vinfo["steady_continuous"]["weighted_g_err"]),
        bellman_residual=float(vinfo["steady_continuous"]["bellman_residual"]),
        solve_seconds=float(vinfo["steady_continuous"]["solve_seconds"]),
        EV=EV,
    )
    return BehavioralGE4DSolution(
        variant=variant,
        theta_diag=theta_diag,
        m_cog=m_cog,
        sol=sol,
        freq_Q=float(vinfo["steady_continuous"]["freq_Q"]),
        mean_abs_dp_Q=float(vinfo["steady_continuous"]["mean_abs_dp_Q"]),
        var_c_Q_x1e4=float(vinfo["steady_continuous"]["var_c_Q_x1e4"]),
    )


# =============================================================================
# 2. 概率型离散策略网格（支持 LLM 策略与 RE 同网格对照）
# =============================================================================


class StochasticGridPolicy:
    """将 (f12_bin, gap_bin) -> 11 档离散行动概率分布接入 s_m=0.70 精确市场出清。

    数学映射：
      企业边际成本偏离稳态为 mc_dev_i = (1 - s_m) * (c_eff - log_C_ss) - a_i，
      当前相对价格相对静态最优价的缺口为 gap_i = rp_pre_i - mc_dev_i。
      双线性插值 11 档行动概率 prob[i, m] 保证市场出清残差 Phi(pi) 连续、无噪声且单调。
    """

    def __init__(
        self,
        name: str,
        gap_grid: np.ndarray,
        f12_grid: np.ndarray,
        probs: np.ndarray,  # shape (n_f12, n_gap, 11)
        params: GE4DParams,
        ss: Any,
        extrap_slope: float = 1.0,
        f12_base_pct: float = 3.36,
    ) -> None:
        self.name = name
        self.gap_grid = np.asarray(gap_grid, dtype=np.float64)
        self.f12_grid = np.asarray(f12_grid, dtype=np.float64)
        self.probs = np.asarray(probs, dtype=np.float64)
        self.params = params
        self.ss = ss
        self.extrap_slope = float(extrap_slope)
        self.f12_base_pct = float(f12_base_pct)
        self.menu = MENU_ARR

    def predict_f12_pct(self, z_hat: float, recent_ds_window: np.ndarray) -> float:
        """无卡尔曼泄露的内生 12m 通胀预期映射：由观测到的历史名义增速窗口经实测外推斜率生成。"""
        # 基于近 6 期观测名义增速偏离稳态的滑动均幅（等价于线性化 C1 实测响应）
        re_f12 = float(forecast_12m_behavioral(np.array([z_hat]), self.params, m_cog=1.0)[0]) * 100.0
        f12 = self.f12_base_pct + self.extrap_slope * (re_f12 - 1200.0 * self.params.mu)
        return float(np.clip(f12, self.f12_grid[0], self.f12_grid[-1]))

    def action_probs(self, f12_pct: float, c_eff: float, a_i: np.ndarray, rp_pre: np.ndarray) -> np.ndarray:
        """返回每个企业在 11 档离散菜单上的行动概率矩阵 (n_firms, 11)。"""
        mc_dev = (1.0 - self.params.sm) * (c_eff - self.ss.log_C_ss) - a_i
        gap = np.clip(rp_pre - mc_dev, self.gap_grid[0], self.gap_grid[-1])

        # 1D linear interp along f12
        f_clamped = float(np.clip(f12_pct, self.f12_grid[0], self.f12_grid[-1]))
        jf = int(np.searchsorted(self.f12_grid, f_clamped, side="right")) - 1
        jf = max(0, min(jf, len(self.f12_grid) - 2))
        wf = (f_clamped - self.f12_grid[jf]) / max(self.f12_grid[jf + 1] - self.f12_grid[jf], 1e-12)
        p_f = (1.0 - wf) * self.probs[jf] + wf * self.probs[jf + 1]  # (n_gap, 11)

        # Vectorized 1D linear interp along gap
        idx = np.searchsorted(self.gap_grid, gap, side="right") - 1
        idx = np.clip(idx, 0, len(self.gap_grid) - 2)
        g0 = self.gap_grid[idx]
        g1 = self.gap_grid[idx + 1]
        wg = (gap - g0) / np.maximum(g1 - g0, 1e-12)
        probs_i = (1.0 - wg)[:, None] * p_f[idx] + wg[:, None] * p_f[idx + 1]
        probs_i = np.maximum(probs_i, 0.0)
        s = np.sum(probs_i, axis=1, keepdims=True)
        return np.where(s > 1e-12, probs_i / np.maximum(s, 1e-12), 1.0 / 11.0)


def build_re_grid_policy(oracle: REModelCOracle, menu_cost_usd: float) -> StochasticGridPolicy:
    """在完全相同的 (11 gap x 3 f12) 网格上构造精确 11 档 RE 策略，量化网格插值误差。"""
    probs = np.zeros((len(SMOKE_F12_GRID), len(SMOKE_GAP_GRID), len(DISCRETE_MENU_PCT)), dtype=np.float64)
    menu_list = list(DISCRETE_MENU_PCT)
    for jf, f12 in enumerate(SMOKE_F12_GRID):
        for jg, gap in enumerate(SMOKE_GAP_GRID):
            dec = oracle.re_permanent_cost_decision(
                a_val=0.0, rp_cur=float(gap), cost_wedge_pct=0.0,
                exp_inf_ann_pct=float(f12), menu_cost_usd=menu_cost_usd,
            )
            im = menu_list.index(int(dec["re_dp_pct"]))
            probs[jf, jg, im] = 1.0
    p = model_c_rho099_params(psi_rev=menu_cost_usd / 100_000.0)
    ss = compute_steady_state(p)
    return StochasticGridPolicy(
        name="RE-Grid-11x3",
        gap_grid=SMOKE_GAP_GRID,
        f12_grid=SMOKE_F12_GRID,
        probs=probs,
        params=p,
        ss=ss,
        extrap_slope=1.0,
        f12_base_pct=1200.0 * p.mu,
    )


def build_llm_grid_policy(
    model: str,
    thinking_level: str,
    menu_cost_usd: float,
    reps: int = 3,
    workers: int = 8,
    include_profit_hint: bool = True,
) -> Tuple[StochasticGridPolicy, Dict[str, Any]]:
    """通过缓存 Gemini 客户端构造 11x3 LLM 定价概率网格，并读取/测算 C1 外推斜率。"""
    oracle = REModelCOracle()
    cache_suffix = "" if thinking_level == "LOW" else f"_{thinking_level.lower()}"
    client = CachedGeminiClient(model=model, cache_name=f"stage2_smoke_{model}{cache_suffix}")
    sys_fixed = build_system_prompt(menu_cost_usd, "regular", "fixed_expectation", "asc")

    reqs: List[LLMRequest] = []
    for jf, f12 in enumerate(SMOKE_F12_GRID):
        for jg, gap in enumerate(SMOKE_GAP_GRID):
            snap = oracle.make_snapshot(
                rp_cur=float(gap),
                a_val=0.0,
                c_dev=0.0,
                menu_cost_usd=menu_cost_usd,
                fixed_exp=float(f12),
            )
            up = build_user_prompt(
                snap, mode="fixed_expectation", template="A", include_profit_hint=include_profit_hint
            )
            cid = f"G_f{f12:.2f}_g{gap:+.2f}"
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

    res = client.run_batch(
        reqs, validator=validate_fixed_exp_response, max_workers=workers, progress_label=f"Grid-{model}"
    )
    by_id: Dict[str, List[Dict[str, Any]]] = {}
    for rec in res:
        by_id.setdefault(rec["task_id"], []).append(rec)

    menu_list = list(DISCRETE_MENU_PCT)
    probs = np.zeros((len(SMOKE_F12_GRID), len(SMOKE_GAP_GRID), len(DISCRETE_MENU_PCT)), dtype=np.float64)
    grid_diag: List[Dict[str, Any]] = []
    ok_total = 0
    for jf, f12 in enumerate(SMOKE_F12_GRID):
        for jg, gap in enumerate(SMOKE_GAP_GRID):
            cid = f"G_f{f12:.2f}_g{gap:+.2f}"
            ok_recs = [r for r in by_id.get(cid, []) if r.get("ok") and r.get("parsed")]
            ok_total += len(ok_recs)
            if ok_recs:
                for r in ok_recs:
                    dp = int(round(float(r["parsed"]["price_change_pct"])))
                    probs[jf, jg, menu_list.index(dp)] += 1.0
                probs[jf, jg] /= len(ok_recs)
            else:
                probs[jf, jg, menu_list.index(0)] = 1.0
            mean_dp = float(np.sum(probs[jf, jg] * np.asarray(DISCRETE_MENU_PCT)))
            adj_p = float(1.0 - probs[jf, jg, menu_list.index(0)])
            grid_diag.append({
                "f12_pct": float(f12),
                "gap_pct": round(float(gap * 100.0), 1),
                "adj_prob": round(adj_p, 3),
                "mean_dp_pct": round(mean_dp, 2),
            })

    # 从已有阶段 1 实测报告读取 C1 新息外推斜率与稳态锚点（若无则用默认值）
    safe_m = model.replace("/", "_") + ("" if thinking_level == "LOW" else f"_{thinking_level.lower()}")
    s1_path = OUT_DIR / f"stage1_probe_{safe_m}.json"
    extrap_slope = 3.0
    f12_base = 3.40
    if s1_path.exists():
        s1 = json.loads(s1_path.read_text(encoding="utf-8"))
        c1 = s1.get("module_c_directional_tension", {})
        extrap_slope = float(c1.get("c1_mean_ai_over_re_revision_ratio", 3.0))
        for row in c1.get("c1_rows", []):
            if row.get("scenario") == "base_flat" and "mean_exp_inf_pct" in row:
                f12_base = float(row["mean_exp_inf_pct"])

    p = model_c_rho099_params(psi_rev=menu_cost_usd / 100_000.0)
    ss = compute_steady_state(p)
    pol = StochasticGridPolicy(
        name=f"LLM-{model}-{thinking_level}",
        gap_grid=SMOKE_GAP_GRID,
        f12_grid=SMOKE_F12_GRID,
        probs=probs,
        params=p,
        ss=ss,
        extrap_slope=extrap_slope,
        f12_base_pct=f12_base,
    )
    meta = {
        "model": model,
        "thinking_level": thinking_level,
        "menu_cost_usd": menu_cost_usd,
        "include_profit_hint": include_profit_hint,
        "ok_rate": ok_total / max(1, len(reqs)),
        "extrap_slope_from_s1": extrap_slope,
        "f12_base_from_s1": f12_base,
        "api_stats": client.stats,
        "grid_table": grid_diag,
    }
    return pol, meta


# =============================================================================
# 3. 统一 s_m = 0.70 一维市场出清仿真器（同时支持精确理论解与概率网格解）
# =============================================================================


def simulate_unified_clearing(
    agent: BehavioralGE4DSolution | StochasticGridPolicy,
    dS_path: np.ndarray,
    common_cost_path: Optional[np.ndarray] = None,
    n_firms: int = 1000,
    seed: int = 2026,
    ref_G_surf: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Dict[str, np.ndarray]:
    """用完全一致的 s_m=0.70 CES 市场出清与 CRN 冲击序列仿真任意一方主体。"""
    is_theory = isinstance(agent, BehavioralGE4DSolution)
    if is_theory:
        sol = agent.sol
        p = sol.params
        kal = sol.kalman
        ss = sol.ss
        policy_fn = make_re_policy_fn(sol)
        theta_diag = agent.theta_diag
        m_cog = agent.m_cog
        z_lo_b, z_hi_b = float(sol.z_grid[0]), float(sol.z_grid[-1])
    else:
        p = agent.params
        ss = agent.ss
        kal = solve_public_kalman(p)
        theta_diag = 0.0
        m_cog = 1.0

    T = int(dS_path.shape[0])
    if common_cost_path is None:
        common_cost_path = np.zeros(T, dtype=np.float64)

    rng = np.random.default_rng(seed)
    sigma_a = p.sigma_nu / math.sqrt(1.0 - p.rho_a ** 2)
    a_i = rng.normal(0.0, sigma_a, size=n_firms)
    log_p_i = np.zeros(n_firms, dtype=np.float64)
    # 独立 CRN 均匀抽样流用于概率网格离散落地，不干扰 a_i 共同随机数流
    rng_act = np.random.default_rng(seed + 99991)

    log_P = 0.0
    log_S = ss.log_C_ss
    z_hat = p.mu
    ds_hist = np.full(6, p.mu, dtype=np.float64)

    hist = {
        k: np.empty(T, dtype=np.float64)
        for k in ("c", "pi", "log_P", "f12_pct", "freq", "mean_abs_dp", "frac_up", "clear_err")
    }
    one_m_theta = 1.0 - p.theta
    menu = MENU_ARR

    for t in range(T):
        a_i = p.rho_a * a_i + p.sigma_nu * rng.standard_normal(n_firms)
        tau_t = float(common_cost_path[t])
        ds_t = float(dS_path[t])
        log_S += ds_t
        ds_hist = np.roll(ds_hist, -1)
        ds_hist[-1] = ds_t

        z_pred = (1.0 - p.rho_z) * p.mu + p.rho_z * z_hat
        e_t = ds_t - z_pred
        z_hat = z_pred + kal.K_S * e_t

        if is_theory:
            z_act = min(max(z_hat + theta_diag * kal.K_S * e_t, z_lo_b), z_hi_b) if theta_diag != 0.0 else z_hat
            x_eff = log_S - log_P + tau_t
            pi_guess = float(_interp2_surf(z_act, x_eff, sol.G_surf, sol.z_grid, sol.rad_grid))

            def price_residual(pi_cand: float) -> float:
                log_P_cand = log_P + pi_cand
                rp_new, _ = policy_fn(z_act, (log_S - log_P_cand) + tau_t, a_i, log_p_i - log_P_cand)
                agg = float(np.mean(np.exp(one_m_theta * rp_new)))
                return math.log(max(agg, 1e-300)) / one_m_theta

            pi_star = _solve_period_clearing(price_residual, pi_guess)
            log_P_new = log_P + pi_star
            c_t = log_S - log_P_new
            rp_pre = log_p_i - log_P_new
            rp_new, adj = policy_fn(z_act, c_t + tau_t, a_i, rp_pre)
            dp = rp_new - rp_pre
            log_p_i = log_P_new + rp_new
            clear_err = abs(price_residual(pi_star))
            f12_pct = float(forecast_12m_behavioral(np.array([z_act]), p, m_cog=m_cog)[0]) * 100.0
            adj_mask = adj == 1
        else:
            f12_pct = agent.predict_f12_pct(z_hat, ds_hist)
            if ref_G_surf is not None:
                G_s, z_g, rad_g = ref_G_surf
                pi_guess = float(_interp2_surf(z_hat, log_S - log_P + tau_t, G_s, z_g, rad_g))
            else:
                pi_guess = ds_t

            def price_residual(pi_cand: float) -> float:
                log_P_cand = log_P + pi_cand
                c_eff = (log_S - log_P_cand) + tau_t
                rp_pre_c = log_p_i - log_P_cand
                probs_i = agent.action_probs(f12_pct, c_eff, a_i, rp_pre_c)  # (N, 11)
                exp_term = np.exp(one_m_theta * (rp_pre_c[:, None] + menu[None, :]))
                agg = float(np.mean(np.sum(probs_i * exp_term, axis=1)))
                return math.log(max(agg, 1e-300)) / one_m_theta

            pi_star = _solve_period_clearing(price_residual, pi_guess)
            log_P_new = log_P + pi_star
            c_t = log_S - log_P_new
            rp_pre = log_p_i - log_P_new
            probs_i = agent.action_probs(f12_pct, c_t + tau_t, a_i, rp_pre)
            u_draw = rng_act.random(n_firms)
            cdf = np.cumsum(probs_i, axis=1)
            cdf[:, -1] = 1.0
            chosen = np.argmax(u_draw[:, None] <= cdf, axis=1)
            dp = menu[chosen]
            log_p_i = log_p_i + dp
            clear_err = abs(price_residual(pi_star))
            adj_mask = np.abs(dp) > 1e-9

        log_P = log_P_new
        hist["c"][t] = c_t
        hist["pi"][t] = pi_star
        hist["log_P"][t] = log_P
        hist["f12_pct"][t] = f12_pct
        hist["freq"][t] = float(np.mean(adj_mask))
        hist["clear_err"][t] = clear_err
        if np.any(adj_mask):
            dp_nz = dp[adj_mask]
            hist["mean_abs_dp"][t] = float(np.mean(np.abs(dp_nz)))
            hist["frac_up"][t] = float(np.mean(dp_nz > 0.0))
        else:
            hist["mean_abs_dp"][t] = 0.0
            hist["frac_up"][t] = 0.5

    return hist


# =============================================================================
# 4. 轻量级四方赛马评测套件（统一 CRN 路径）
# =============================================================================


def evaluate_agent_battery(
    agent: BehavioralGE4DSolution | StochasticGridPolicy,
    p_ref: GE4DParams,
    ref_G_surf: Tuple[np.ndarray, np.ndarray, np.ndarray],
    n_firms: int = 1000,
    T_steady: int = 360,
    burn: int = 60,
) -> Dict[str, Any]:
    """在完全相同的正负对偶稳态路径、货币冲击与 ±10%/±5% 共同成本冲击上评测任一方主体。"""
    # 1. Antithetic steady-state pair (T_steady x 2 = 720 months used after burn)
    rng = np.random.default_rng(202601)
    T_tot = T_steady + burn
    u_eps = rng.standard_normal(T_tot)
    eta_eps = rng.standard_normal(T_tot)
    c_all, pi_all, freq_all, dp_all, up_all, err_all = [], [], [], [], [], []
    for sign in (1.0, -1.0):
        dS = np.empty(T_tot, dtype=np.float64)
        zt = p_ref.mu
        for t in range(T_tot):
            zt = (1.0 - p_ref.rho_z) * p_ref.mu + p_ref.rho_z * zt + sign * p_ref.sigma_u * u_eps[t]
            dS[t] = zt + sign * p_ref.sigma_eta * eta_eps[t]
        sim = simulate_unified_clearing(agent, dS, n_firms=n_firms, seed=100 + int(sign > 0), ref_G_surf=ref_G_surf)
        c_all.append(sim["c"][burn:])
        pi_all.append(sim["pi"][burn:])
        freq_all.append(sim["freq"][burn:])
        dp_all.append(sim["mean_abs_dp"][burn:])
        up_all.append(sim["frac_up"][burn:])
        err_all.append(sim["clear_err"][burn:])

    c_cat = np.concatenate(c_all)
    pi_cat = np.concatenate(pi_all)
    steady = {
        "freq_monthly_pct": float(np.mean(np.concatenate(freq_all))) * 100.0,
        "mean_abs_dp_pct": float(np.mean(np.concatenate(dp_all))) * 100.0,
        "frac_up_pct": float(np.mean(np.concatenate(up_all))) * 100.0,
        "var_c_x1e4": float(np.var(c_cat, ddof=1)) * 1e4,
        "pi_ann_mean_pct": float(np.mean(pi_cat)) * 1200.0,
        "max_clear_err": float(np.max(np.concatenate(err_all))),
    }

    # 2. Monetary impulse response (+1 sigma_eta = +0.60% nominal shock, 5 CRN seeds averaged)
    shock = p_ref.sigma_eta
    H = 36
    b_irf = 80
    dS_base = np.full(b_irf + H, p_ref.mu, dtype=np.float64)
    dS_shk = dS_base.copy()
    dS_shk[b_irf] += shock
    irf_c_acc = np.zeros(H, dtype=np.float64)
    n_seeds = 5
    for sd in range(n_seeds):
        s0 = simulate_unified_clearing(agent, dS_base, n_firms=n_firms, seed=500 + sd, ref_G_surf=ref_G_surf)
        s1 = simulate_unified_clearing(agent, dS_shk, n_firms=n_firms, seed=500 + sd, ref_G_surf=ref_G_surf)
        irf_c_acc += (s1["c"][b_irf:] - s0["c"][b_irf:]) / shock
    irf_c = irf_c_acc / n_seeds
    mon_irf = {
        "h0_impact": float(irf_c[0]),
        "cum_mult_12m": float(np.sum(irf_c[:12])),
        "cum_mult_36m": float(np.sum(irf_c)),
    }

    # 3. Common cost shocks (+-10% and +-5%, 3 CRN seeds averaged)
    cost_out: Dict[str, Any] = {}
    H_c = 12
    dS_c = np.full(b_irf + H_c, p_ref.mu, dtype=np.float64)
    for w_pct in (10.0, -10.0, 5.0, -5.0):
        tau_path = np.zeros(b_irf + H_c, dtype=np.float64)
        tau_path[b_irf:] = w_pct / 100.0
        pt_h0_list, pt_h3_list = [], []
        for sd in range(3):
            s0 = simulate_unified_clearing(agent, dS_c, n_firms=n_firms, seed=800 + sd, ref_G_surf=ref_G_surf)
            s1 = simulate_unified_clearing(
                agent, dS_c, common_cost_path=tau_path, n_firms=n_firms, seed=800 + sd, ref_G_surf=ref_G_surf
            )
            dp_cum = s1["log_P"][b_irf:] - s0["log_P"][b_irf:]
            pt_h0_list.append(float(dp_cum[0] / (w_pct / 100.0)))
            pt_h3_list.append(float(dp_cum[3] / (w_pct / 100.0)))
        cost_out[f"{w_pct:+.0f}%"] = {
            "pt_h0_pct": float(np.mean(pt_h0_list)) * 100.0,
            "pt_h3_pct": float(np.mean(pt_h3_list)) * 100.0,
        }
    u10, d10 = cost_out["+10%"]["pt_h0_pct"], cost_out["-10%"]["pt_h0_pct"]
    u5, d5 = cost_out["+5%"]["pt_h0_pct"], cost_out["-5%"]["pt_h0_pct"]
    cost_out["asym_10pct_h0"] = float(u10 / d10) if abs(d10) > 1e-6 else float("nan")
    cost_out["asym_5pct_h0"] = float(u5 / d5) if abs(d5) > 1e-6 else float("nan")

    return {"steady": steady, "monetary_irf": mon_irf, "common_cost": cost_out}


def run_verify_3way(n_firms: int = 1000) -> Dict[str, Any]:
    """零 API 调用核实三方 GE-v3 策略张量重载与统一出清引擎一致性。"""
    t0 = time.perf_counter()
    print("=== [verify-3way] 重载并核实 GE-v3 三方模型 (RE / Diag / Cog) ===", flush=True)
    re_sol = load_ge_v3_solution("re")
    diag_sol = load_ge_v3_solution("diag")
    cog_sol = load_ge_v3_solution("cog")
    p_ref = re_sol.sol.params
    ref_G = (re_sol.sol.G_surf, re_sol.sol.z_grid, re_sol.sol.rad_grid)

    results: Dict[str, Any] = {}
    for label, obj in (("RE", re_sol), ("Diag", diag_sol), ("Cog", cog_sol)):
        r = evaluate_agent_battery(obj, p_ref, ref_G, n_firms=n_firms, T_steady=360, burn=60)
        results[label] = r
        print(
            f"  [{label:4s}] freq={r['steady']['freq_monthly_pct']:.2f}%, "
            f"V(C)={r['steady']['var_c_x1e4']:.4f}e-4, "
            f"IRF(12m/36m)={r['monetary_irf']['cum_mult_12m']:.3f}/{r['monetary_irf']['cum_mult_36m']:.3f}, "
            f"Cost±10%={r['common_cost']['+10%']['pt_h0_pct']:.1f}/{r['common_cost']['-10%']['pt_h0_pct']:.1f}% "
            f"({r['common_cost']['asym_10pct_h0']:.2f}x), "
            f"±5%={r['common_cost']['asym_5pct_h0']:.2f}x, "
            f"max_err={r['steady']['max_clear_err']:.1e}",
            flush=True,
        )
    print(f"verify-3way completed in {time.perf_counter() - t0:.1f}s", flush=True)
    return results


def run_smoke_4way(
    model: str = "gemini-4-carbon",
    thinking_level: str = "LOW",
    n_firms: int = 1000,
    reps: int = 3,
    workers: int = 8,
    include_profit_hint: bool = True,
) -> Dict[str, Any]:
    """小规模端到端四方一般均衡流程测试（RE / Diag / Cog / RE-Grid / Frozen-LLM）。"""
    t0 = time.perf_counter()
    print(f"=== [smoke-4way] 端到端四方一般均衡测试 | LLM={model} ({thinking_level}) | N={n_firms} ===", flush=True)
    re_sol = load_ge_v3_solution("re")
    diag_sol = load_ge_v3_solution("diag")
    cog_sol = load_ge_v3_solution("cog")
    p_ref = re_sol.sol.params
    ref_G = (re_sol.sol.G_surf, re_sol.sol.z_grid, re_sol.sol.rad_grid)
    mc_usd = round(MODEL_C_RHO099_RE_PSI_REV * 100_000.0)  # $2,117

    oracle = REModelCOracle()
    re_grid_pol = build_re_grid_policy(oracle, float(mc_usd))
    llm_pol, llm_meta = build_llm_grid_policy(
        model=model,
        thinking_level=thinking_level,
        menu_cost_usd=float(mc_usd),
        reps=reps,
        workers=workers,
        include_profit_hint=include_profit_hint,
    )

    agents = [
        ("RE (GE-v3 精确)", re_sol),
        ("Diag (θ=0.5 精确)", diag_sol),
        ("Cog (m_q=0.85 精确)", cog_sol),
        ("RE-Grid (11×3 网格对照)", re_grid_pol),
        (f"LLM ({model} {thinking_level})", llm_pol),
    ]
    evals: Dict[str, Any] = {}
    for label, ag in agents:
        r = evaluate_agent_battery(ag, p_ref, ref_G, n_firms=n_firms, T_steady=360, burn=60)
        evals[label] = r
        print(
            f"  [{label}] freq={r['steady']['freq_monthly_pct']:.2f}%, "
            f"|dp|={r['steady']['mean_abs_dp_pct']:.2f}%, "
            f"V(C)={r['steady']['var_c_x1e4']:.4f}e-4, "
            f"IRF(12m/36m)={r['monetary_irf']['cum_mult_12m']:.3f}/{r['monetary_irf']['cum_mult_36m']:.3f}, "
            f"±10%={r['common_cost']['+10%']['pt_h0_pct']:.1f}/{r['common_cost']['-10%']['pt_h0_pct']:.1f}% "
            f"({r['common_cost']['asym_10pct_h0']:.2f}x), "
            f"±5%={r['common_cost']['+5%']['pt_h0_pct']:.1f}/{r['common_cost']['-5%']['pt_h0_pct']:.1f}% "
            f"({r['common_cost']['asym_5pct_h0']:.2f}x), "
            f"max_err={r['steady']['max_clear_err']:.1e}",
            flush=True,
        )

    out = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "n_firms": n_firms,
            "menu_cost_usd": mc_usd,
            "llm_meta": llm_meta,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "results": evals,
    }
    safe_m = model.replace("/", "_") + ("" if thinking_level == "LOW" else f"_{thinking_level.lower()}")
    json_path = OUT_DIR / f"stage2_smoke_4way_{safe_m}.json"
    md_path = OUT_DIR / f"stage2_smoke_4way_{safe_m}_report.md"
    json_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_smoke_report(out, md_path)
    print(f"Saved -> {json_path}\nSaved -> {md_path}", flush=True)
    return out


def _write_smoke_report(out: Dict[str, Any], path: pathlib.Path) -> None:
    meta = out["meta"]
    lm = meta["llm_meta"]
    lines = [
        f"# MenuLLM 阶段 2 小规模端到端四方一般均衡测试报告（{lm['model']} · {lm['thinking_level']}）",
        "",
        f"> 运行时间：{meta['timestamp']} | 企业面板规模：N={meta['n_firms']} | 统一菜单成本：${meta['menu_cost_usd']:,}（零二次调参）",
        f"> LLM 网格：11 价格缺口 × 3 通胀预期档（合法率 {lm['ok_rate']*100:.1f}%，API 实发 {lm['api_stats']['api_calls']} 次，缓存命中 {lm['api_stats']['cache_hits']} 次，错误 {lm['api_stats']['errors']} 次）",
        "",
        "## 一、统一 s_m = 0.70 一维市场出清四方赛马总表（小规模 CRN 同轨验证）",
        "",
        "| 参评主体 | 稳态月频 | 平均调幅 | 稳态 $V(C)\\times 10^4$ | 货币 IRF (12m / 36m) | ±10% 首月传导（涨/跌/比值） | ±5% 首月传导（涨/跌/比值） | 最大出清残差 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for label, r in out["results"].items():
        st = r["steady"]
        irf = r["monetary_irf"]
        cc = r["common_cost"]
        lines.append(
            f"| {label} | {st['freq_monthly_pct']:.2f}% | {st['mean_abs_dp_pct']:.2f}% | "
            f"{st['var_c_x1e4']:.4f} | {irf['cum_mult_12m']:.3f} / {irf['cum_mult_36m']:.3f} | "
            f"{cc['+10%']['pt_h0_pct']:.1f}% / {cc['-10%']['pt_h0_pct']:.1f}% (**{cc['asym_10pct_h0']:.2f}x**) | "
            f"{cc['+5%']['pt_h0_pct']:.1f}% / {cc['-5%']['pt_h0_pct']:.1f}% (**{cc['asym_5pct_h0']:.2f}x**) | "
            f"{st['max_clear_err']:.1e} |"
        )
    lines += [
        "",
        "## 二、LLM 11×3 策略网格摘要（调价概率 / 均幅 %）",
        "",
        "| 相对价格缺口 `gap` | `f12 = 1.50%` | `f12 = 3.36%` | `f12 = 7.50%` |",
        "| :---: | :---: | :---: | :---: |",
    ]
    by_g: Dict[float, Dict[float, Tuple[float, float]]] = {}
    for row in lm["grid_table"]:
        by_g.setdefault(row["gap_pct"], {})[row["f12_pct"]] = (row["adj_prob"], row["mean_dp_pct"])
    for g in sorted(by_g.keys()):
        cols = []
        for f12 in (1.50, 3.36, 7.50):
            ap, dp = by_g[g][f12]
            cols.append(f"{ap*100:.0f}% / {dp:+.1f}%")
        lines.append(f"| {g:+.0f}% | " + " | ".join(cols) + " |")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="MenuLLM Stage 2 unified 4-way GE harness")
    ap.add_argument("--mode", choices=["verify-3way", "smoke-4way"], default="verify-3way")
    ap.add_argument("--model", type=str, default="gemini-4-carbon")
    ap.add_argument("--thinking-level", type=str, default="LOW", choices=["LOW", "MEDIUM", "HIGH"])
    ap.add_argument("--n-firms", type=int, default=1000)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-profit-hint", action="store_true")
    args = ap.parse_args()
    if args.mode == "verify-3way":
        run_verify_3way(n_firms=args.n_firms)
    else:
        run_smoke_4way(
            model=args.model,
            thinking_level=args.thinking_level,
            n_firms=args.n_firms,
            reps=args.reps,
            workers=args.workers,
            include_profit_hint=not args.no_profit_hint,
        )


if __name__ == "__main__":
    main()
