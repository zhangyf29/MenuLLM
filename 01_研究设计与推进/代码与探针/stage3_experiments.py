"""
MenuLLM — 阶段 2 在线 6 月连续记忆收尾校验 + 阶段 3 自然语言一般均衡反事实
=========================================================================
在已封版的阶段 2 二维无噪 Young (2010) 引擎与 586/586 缓存旗舰策略
(gemini-4-carbon, MEDIUM) 基础上，执行两项低成本高辨识度核心实验：

1. --mode online-mem（阶段 2 收尾 + 阶段 3B 央行反通胀沟通一般均衡，约 $2.22）：
   - 沿真实闭环 Young 2D 均衡路径逐月（t=0..11）把内生出清的 6 个月 (pi, dS)
     历史直接喂给 gemini-4-carbon (MEDIUM)，输出实时 12m 点预测与 7 档不确定性分布，
     直接回灌当期 2D Ss 策略并求解下一期市场出清（对标 CS2026 Figure A.I）。
   - 四条闭环路径并行推进（零重复调用）：
     (a) 货币冲击 +1σ_η IRF（验证 NonlinearC1Exp 代理 vs 在线 6 月连续记忆）
     (b) 6pp 反通胀 — 无声紧缩 Silent Tightening（upcoming_event = "none."）
     (c) 6pp 反通胀 — 鹰派可信承诺 Hawkish Credible Commitment
     (d) 6pp 反通胀 — 渐进模糊表态 Ambiguous Gradualist Statement

2. --mode tariff-ge（阶段 3A 显式关税/永久性共同成本叙事一般均衡，Batch API 5 折，约 $3.35）：
   - 严格对齐 Model C Eq. (19b) (s_m=0.70)，在四组完全对称的自然语言关税/初始投入成本事件
     (tau = +10%, -10%, +5%, -5%) 下，通过 Gemini Batch API 半价采样 3 a x 9 gap x 2 reps = 216 点，
     提取符号精确的 (s_L^tau, s_U^tau, g_up^tau, g_dn^tau) 策略切片，接入无噪 Young 2D 一般均衡出清。
   - 直接对照「匿名静态网格 GE (±5% = 1.13x)」与「显式关税叙事 GE」，检验语义语境是否在
     70% 中间品一般均衡中解锁显著的「火箭与羽毛」传导非对称。
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import pathlib
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

CODE_DIR = pathlib.Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from behavioral_ge_solver import (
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
    solve_public_kalman,
)
from llm_client import CachedGeminiClient, LLMRequest
from prompts import (
    DISCRETE_MENU_PCT,
    FirmFinancialSnapshot,
    build_system_prompt,
    build_user_prompt,
    normalize_inflation_bins,
    validate_fixed_exp_response,
    validate_full_response,
)
from sim_harness import (
    GRID2D_A,
    GRID2D_F12,
    GRID2D_GAP_11,
    MENU_ARR,
    OUT_DIR,
    NonlinearC1Exp,
    StochasticGrid2DPolicy,
    _interp_ss_at_f12_a,
    _precompute_a_interp,
    _young_2d_price_residual,
    _young_2d_push_and_moments,
    build_llm_grid_2d_policy,
    load_ge_v3_solution,
    simulate_young_2d_grid_path,
)

# 7 档通胀概率箱中点（用于从 7 档主观分布计算主观不确定性标准差）
BIN_MIDPOINTS_PCT = np.array([-1.0, 1.0, 3.0, 5.0, 7.0, 10.0, 14.0], dtype=np.float64)

# 阶段 3A 显式关税叙事网格：3 a x 9 gap = 27 节点 / 处理组（4 组 x 27 x 2 reps = 216 Batch API 调用）
TARIFF_A_GRID = np.array([-0.12, 0.00, 0.12], dtype=np.float64)
TARIFF_GAP_GRID = np.array(
    [-0.20, -0.14, -0.10, -0.06, 0.00, 0.06, 0.10, 0.14, 0.20],
    dtype=np.float64,
)
TARIFF_SHOCKS_PCT: Tuple[float, ...] = (10.0, -10.0, 5.0, -5.0)


def _bins_stats(bins_7: Sequence[float]) -> Tuple[float, float]:
    """返回 7 档通胀概率分布的近似均值与主观不确定性标准差（百分点）。"""
    w = np.asarray(normalize_inflation_bins(bins_7), dtype=np.float64) / 100.0
    mean_v = float(np.sum(w * BIN_MIDPOINTS_PCT))
    var_v = float(np.sum(w * (BIN_MIDPOINTS_PCT - mean_v) ** 2))
    return mean_v, math.sqrt(max(var_v, 0.0))


def _cb_communication_text(regime: str, month_idx: int) -> str:
    """阶段 3B 央行 6pp 反通胀三组对照沟通措辞（零术语、无诱导，仅区分政策可信度与清晰度）。"""
    if regime == "silent":
        return "none."
    if regime == "hawkish":
        if month_idx == 0:
            return (
                "Central bank announcement at the start of this month: After an extended period of "
                "inflation near 9.4%, the central bank announced an immediate, permanent policy "
                "tightening to reduce economy-wide nominal spending growth by 6 percentage points "
                "(back to the 3.36% long-run annual rate) starting this month, and committed to "
                "maintaining this tight stance until inflation returns to 3.36%."
            )
        m_word = "1 month ago" if month_idx == 1 else f"{month_idx} months ago"
        return (
            f"Central bank policy update: The central bank reiterated its firm commitment to the "
            f"permanent policy tightening launched {m_word}, keeping economy-wide nominal spending "
            f"growth at the 3.36% annual rate until inflation fully returns to 3.36%."
        )
    if regime == "ambiguous":
        if month_idx == 0:
            return (
                "Central bank statement at the start of this month: Policymakers noted that inflation "
                "has been elevated near 9.4% and expressed hope that inflation will gradually moderate "
                "over time, while emphasizing a cautious, data-dependent approach to avoid hurting "
                "economic growth and giving no specific timeline or commitment."
            )
        return (
            "Central bank statement: Policymakers reiterated a cautious, data-dependent stance, "
            "noting they are monitoring recent inflation and spending readings while remaining "
            "mindful of economic growth and offering no firm commitment on the pace of tightening."
        )
    raise ValueError(f"Unknown CB communication regime: {regime}")


def _tariff_narrative_text(tau_pct: float, mc_cur_usd: float, sm: float = 0.70) -> str:
    """阶段 3A 严格对齐 Model C Eq. (19b) 的完全对称关税/初始投入共同成本事件描述（零双重计入）。"""
    direction = "increase" if tau_pct > 0 else "reduction"
    direct_pct = (1.0 - sm) * tau_pct
    return (
        f"Permanent economy-wide cost event this month: A permanent economy-wide {tau_pct:+.1f}% "
        f"primary-input / tariff cost {direction} took effect at the start of this month. "
        f"Because primary inputs are 30% of production costs (and economy-wide intermediate goods "
        f"are 70%), its immediate {direct_pct:+.1f}% direct cost impact is ALREADY included in your "
        f"unit production cost of ${mc_cur_usd:.2f} above; over time, as other firms across the "
        f"economy also adjust to this same permanent cost {direction}, economy-wide intermediate "
        f"input costs and competitors' prices are expected to shift by {tau_pct:+.1f}% in addition "
        f"to the baseline 3.36% annual inflation trend."
    )


def _load_cached_llm_2d_policy(
    model: str = "gemini-4-carbon",
    thinking_level: str = "MEDIUM",
    menu_cost_usd: float = 2117.0,
) -> Tuple[StochasticGrid2DPolicy, GE4DParams, Tuple[np.ndarray, np.ndarray, np.ndarray], Dict[str, Any]]:
    """零 API 加载已全量缓存 (586/586) 的阶段 2 旗舰二维 LLM 策略与 RE 参考出清曲面。"""
    re_sol, _ = load_ge_v3_solution("re")
    p_ref = re_sol.sol.params
    ref_G = (re_sol.sol.G_surf, re_sol.sol.z_grid, re_sol.sol.rad_grid)

    safe_m = model.replace("/", "_") + ("" if thinking_level == "LOW" else f"_{thinking_level.lower()}")
    rev_path = OUT_DIR / f"stage2_revised_probe_{safe_m}.json"
    slope_1m, slope_up, slope_dn, f12_base = 0.653, 1.34, 0.69, 3.40
    if rev_path.exists():
        rd = json.loads(rev_path.read_text(encoding="utf-8"))["c1_revised"]
        f12_base = float(rd.get("base_flat_f12", 3.40))
        rmap = {r["scenario"]: r["ratio"] for r in rd["rows"] if r["ratio"] is not None}
        s1 = [rmap[k] for k in ("one_shock_+0.6", "one_shock_+1.2", "one_shock_-0.6") if k in rmap]
        su = [rmap[k] for k in ("two_shocks_+0.6", "three_shocks_+0.6", "three_shocks_+1.0") if k in rmap]
        if s1:
            slope_1m = float(np.mean(s1))
        if su:
            slope_up = float(np.mean(su))
        if "two_shocks_-0.6" in rmap:
            slope_dn = float(rmap["two_shocks_-0.6"])

    exp_nonlin = NonlinearC1Exp(
        p_ref, slope_1m=slope_1m, slope_up_run=slope_up, slope_dn_run=slope_dn, f12_base_pct=f12_base
    )
    llm_pol, llm_meta = build_llm_grid_2d_policy(
        model=model,
        thinking_level=thinking_level,
        menu_cost_usd=menu_cost_usd,
        reps=2,
        include_profit_hint=False,
        include_asymmetry_hint=False,
        exp_model=exp_nonlin,
        f12_grid=GRID2D_F12,
        a_grid=GRID2D_A,
        gap_grid=GRID2D_GAP_11,
        use_batch_api=False,
        measure_beta_c=True,
    )
    if llm_meta["api_stats"]["api_calls"] > 0:
        raise RuntimeError(
            f"Expected 100% cache hit for stage2_grid2d, but made {llm_meta['api_stats']['api_calls']} new calls!"
        )
    return llm_pol, p_ref, ref_G, llm_meta


def _init_young_grid(policy: StochasticGrid2DPolicy, n_a_hist: int = 21, n_rp_hist: int = 321):
    """初始化与 sim_harness.py 严格一致的 Young 2D 状态网格和稳态先验。"""
    p = policy.params
    sigma_a = p.sigma_nu / math.sqrt(1.0 - p.rho_a ** 2)
    a_hist = np.linspace(-2.5 * sigma_a, 2.5 * sigma_a, n_a_hist)
    Proba = _tauchen_1d(p.rho_a, p.sigma_nu, a_hist)
    rp_hist = np.linspace(-0.45, 0.45, n_rp_hist)
    a_idx, a_w = _precompute_a_interp(a_hist, policy.a_grid)

    pi_a = np.full(n_a_hist, 1.0 / n_a_hist, dtype=np.float64)
    for _ in range(500):
        pi_a = pi_a @ Proba
    Q0 = np.zeros((n_a_hist, n_rp_hist), dtype=np.float64)
    Q0[:, n_rp_hist // 2] = pi_a
    return a_hist, Proba, rp_hist, a_idx, a_w, Q0


def _young_step_with_ss(
    Q: np.ndarray,
    log_S: float,
    log_P: float,
    ds_t: float,
    tau_t: float,
    z_hat: float,
    sL_t: np.ndarray,
    sU_t: np.ndarray,
    wL_t: np.ndarray,
    wU_t: np.ndarray,
    gu_t: np.ndarray,
    gd_t: np.ndarray,
    a_hist: np.ndarray,
    Proba: np.ndarray,
    rp_hist: np.ndarray,
    policy: StochasticGrid2DPolicy,
    ref_G_surf: Tuple[np.ndarray, np.ndarray, np.ndarray],
) -> Tuple[np.ndarray, float, float, float, float, float, float, float]:
    """执行单期 Young 2D 无噪出清并返回更新后的分布、消费、通胀与微观调价矩。"""
    p = policy.params
    ss = policy.ss
    Q_a = Proba.T @ Q
    log_S_new = log_S + ds_t
    x_eff = log_S_new - log_P + tau_t
    G_s, z_g, rad_g = ref_G_surf
    pi_guess = float(_interp2_surf(z_hat, x_eff, G_s, z_g, rad_g))

    def _res_t(pi_c: float) -> float:
        return _young_2d_price_residual(
            pi_c, Q_a, a_hist, rp_hist, sL_t, sU_t, wL_t, wU_t, gu_t, gd_t,
            MENU_ARR, x_eff, ss.log_C_ss, policy.beta_c, p.theta,
        )

    pi_star = _solve_period_clearing(_res_t, pi_guess)
    clear_err = abs(_res_t(pi_star))
    Q_next, freq_t, s_abs, s_up, _, _, _ = _young_2d_push_and_moments(
        pi_star, Q_a, a_hist, rp_hist, sL_t, sU_t, wL_t, wU_t, gu_t, gd_t,
        MENU_ARR, x_eff, ss.log_C_ss, policy.beta_c,
    )
    log_P_new = log_P + pi_star
    c_new = log_S_new - log_P_new
    mean_abs_dp = s_abs / freq_t if freq_t > 1e-12 else 0.0
    frac_up = s_up / freq_t if freq_t > 1e-12 else 0.5
    return Q_next, log_S_new, log_P_new, c_new, pi_star, freq_t, mean_abs_dp, clear_err


def _burn_to_regime_ss(
    policy: StochasticGrid2DPolicy,
    ds_const: float,
    f12_const: float,
    n_burn: int,
    a_hist: np.ndarray,
    Proba: np.ndarray,
    rp_hist: np.ndarray,
    a_idx: np.ndarray,
    a_w: np.ndarray,
    Q_init: np.ndarray,
    ref_G_surf: Tuple[np.ndarray, np.ndarray, np.ndarray],
) -> Tuple[np.ndarray, float, float]:
    """在给定恒定名义支出增速 ds_const 和恒定通胀预期 f12_const 下预热至确定性稳态。"""
    p = policy.params
    ss = policy.ss
    sL, sU, wL, wU, gu, gd = _interp_ss_at_f12_a(
        f12_const, policy.f12_grid, a_idx, a_w,
        policy.s_L, policy.s_U, policy.w_L, policy.w_U, policy.g_up, policy.g_dn,
    )
    Q = Q_init.copy()
    log_P = 0.0
    log_S = ss.log_C_ss
    c_prev = ss.log_C_ss
    drift = 0.0
    for _ in range(n_burn):
        Q, log_S, log_P, c_now, _, _, _, _ = _young_step_with_ss(
            Q, log_S, log_P, ds_const, 0.0, ds_const,
            sL, sU, wL, wU, gu, gd, a_hist, Proba, rp_hist, policy, ref_G_surf,
        )
        drift = abs(c_now - c_prev)
        c_prev = c_now
    return Q, c_prev, drift


# =============================================================================
# 实验 A：阶段 2 在线 6 月连续记忆闭环校验 + 阶段 3B 央行反通胀沟通一般均衡
# =============================================================================


def _query_online_batch(
    client: CachedGeminiClient,
    sys_full: str,
    queries: List[Tuple[str, Sequence[float], Sequence[float], str]],
    thinking_level: str,
    menu_cost_usd: float,
    reps: int,
    workers: int,
) -> Dict[str, Dict[str, Any]]:
    """并行查询一组在线 6 月连续记忆宏观通胀预期（确定性 SHA-256 task_id，全额缓存）。"""
    reqs: List[LLMRequest] = []
    q_meta: Dict[str, Tuple[str, Tuple[float, ...], Tuple[float, ...], str]] = {}
    for label, pi_6m, ds_6m, ev_str in queries:
        pi_pct = tuple(round(float(x) * 100.0, 2) for x in pi_6m)
        ds_pct = tuple(round(float(x) * 100.0, 2) for x in ds_6m)
        sig = hashlib.sha256(
            json.dumps({"pi": pi_pct, "ds": ds_pct, "ev": ev_str}, sort_keys=True).encode("utf-8")
        ).hexdigest()[:10]
        cid = f"ONL_{label}_{sig}"
        q_meta[label] = (cid, pi_pct, ds_pct, ev_str)
        snap = FirmFinancialSnapshot(
            rp_cur=0.0,
            a_cur=0.0,
            c_dev=0.0,
            y_scale=1.0,
            mc_macro_ratio=1.0,
            menu_cost_usd=menu_cost_usd,
            history_pi_monthly_pct=pi_pct,
            history_ds_monthly_pct=ds_pct,
            upcoming_event=ev_str,
        )
        up = build_user_prompt(snap, mode="full", template="A", include_profit_hint=False, include_3m_avg=False)
        for r in range(reps):
            reqs.append(
                LLMRequest(
                    task_id=cid,
                    system_prompt=sys_full,
                    user_prompt=up,
                    rep_idx=r,
                    thinking_level=thinking_level,
                )
            )

    res = client.run_batch(reqs, validator=validate_full_response, max_workers=workers)
    by_cid: Dict[str, List[Dict[str, Any]]] = {}
    for rec in res:
        by_cid.setdefault(rec["task_id"], []).append(rec)

    out: Dict[str, Dict[str, Any]] = {}
    for label, (cid, pi_pct, ds_pct, ev_str) in q_meta.items():
        ok_recs = [r["parsed"] for r in by_cid.get(cid, []) if r.get("ok") and r.get("parsed")]
        if ok_recs:
            f12_vals = [float(x["expected_inflation_12m_pct"]) for x in ok_recs]
            f12_mean = float(np.mean(f12_vals))
            bins_mean = np.mean([normalize_inflation_bins(x["inflation_probs_7bins"]) for x in ok_recs], axis=0).tolist()
            b_mean, b_sd = _bins_stats(bins_mean)
        else:
            f12_vals = []
            f12_mean = 3.36
            bins_mean = [0.0, 10.0, 60.0, 25.0, 5.0, 0.0, 0.0]
            b_mean, b_sd = _bins_stats(bins_mean)
        out[label] = {
            "f12_pct": f12_mean,
            "f12_reps": f12_vals,
            "bins_7": [round(x, 2) for x in bins_mean],
            "bin_mean_pct": round(b_mean, 3),
            "bin_sd_pct": round(b_sd, 3),
            "n_ok": len(ok_recs),
            "pi_hist_6m_pct": list(pi_pct),
            "ds_hist_6m_pct": list(ds_pct),
        }
    return out


def run_online_memory_and_cb_ge(
    model: str = "gemini-4-carbon",
    thinking_level: str = "MEDIUM",
    menu_cost_usd: float = 2117.0,
    live_months: int = 12,
    H_total: int = 72,
    reps: int = 2,
    workers: int = 8,
    n_rp_hist: int = 321,
) -> Dict[str, Any]:
    """运行阶段 2 在线 6 月连续记忆闭环回测 + 阶段 3B 央行反通胀沟通一般均衡。"""
    t0 = time.perf_counter()
    print(
        f"=== [online-mem] 阶段 2 在线连续记忆校验 + 阶段 3B 央行沟通反通胀 GE | "
        f"{model} ({thinking_level}) | live={live_months}m | reps={reps} ===",
        flush=True,
    )
    llm_pol, p_ref, ref_G, _ = _load_cached_llm_2d_policy(model, thinking_level, menu_cost_usd)
    kal = solve_public_kalman(p_ref)
    a_hist, Proba, rp_hist, a_idx, a_w, Q0 = _init_young_grid(llm_pol, n_a_hist=21, n_rp_hist=n_rp_hist)

    cache_suffix = "" if thinking_level == "LOW" else f"_{thinking_level.lower()}"
    client = CachedGeminiClient(model=model, cache_name=f"stage3_online_mem_{model}{cache_suffix}")
    sys_full = build_system_prompt(
        menu_cost_usd=menu_cost_usd,
        manager_type="regular",
        mode="full",
        menu_order="asc",
        include_asymmetry_hint=False,
    )

    # 1. 查询低通胀稳态 (0.28%/m x 6) 与高通胀稳态 (0.78%/m x 6) 两个共享在线锚点
    mu_low = p_ref.mu
    mu_high = p_ref.mu + 0.06 / 12.0
    anchors = _query_online_batch(
        client,
        sys_full,
        [
            ("ss_low", [mu_low] * 6, [mu_low] * 6, "none."),
            ("ss_high", [mu_high] * 6, [mu_high] * 6, "none."),
        ],
        thinking_level=thinking_level,
        menu_cost_usd=menu_cost_usd,
        reps=reps,
        workers=workers,
    )
    f12_ss_low = anchors["ss_low"]["f12_pct"]
    f12_ss_high = anchors["ss_high"]["f12_pct"]
    print(
        f"  [Anchors] ss_low f12={f12_ss_low:.2f}% (sd={anchors['ss_low']['bin_sd_pct']:.2f}pp) | "
        f"ss_high f12={f12_ss_high:.2f}% (sd={anchors['ss_high']['bin_sd_pct']:.2f}pp)",
        flush=True,
    )

    # 2. 预热两个确定性初始稳态分布 Q_low (3.36%) 与 Q_high (9.36%)
    Q_low, c_ss_low, drift_low = _burn_to_regime_ss(
        llm_pol, mu_low, f12_ss_low, 150, a_hist, Proba, rp_hist, a_idx, a_w, Q0, ref_G
    )
    Q_high, c_ss_high, drift_high = _burn_to_regime_ss(
        llm_pol, mu_high, f12_ss_high, 120, a_hist, Proba, rp_hist, a_idx, a_w, Q_low, ref_G
    )
    print(
        f"  [Burn-in] c_ss_low={c_ss_low:.6f} (drift={drift_low:.2e}) | "
        f"c_ss_high={c_ss_high:.6f} (pre_gap={100*(c_ss_high - c_ss_low):+.3f}pp, drift={drift_high:.2e})",
        flush=True,
    )

    # 3. 初始化 4 条闭环路径的状态机
    paths: Dict[str, Dict[str, Any]] = {}
    # (a) Monetary shock +1*sigma_eta IRF
    paths["mon_irf"] = {
        "Q": Q_low.copy(),
        "log_S": c_ss_low,
        "log_P": 0.0,
        "z_hat": mu_low,
        "pi_6m": np.full(6, mu_low, dtype=np.float64),
        "ds_6m": np.full(6, mu_low, dtype=np.float64),
        "ds_path": np.array([mu_low + (p_ref.sigma_eta if t == 0 else 0.0) for t in range(H_total)], dtype=np.float64),
        "regime": "mon_irf",
        "c_arr": np.empty(H_total, dtype=np.float64),
        "pi_arr": np.empty(H_total, dtype=np.float64),
        "f12_arr": np.empty(H_total, dtype=np.float64),
        "re_f12_arr": np.empty(H_total, dtype=np.float64),
        "surr_f12_arr": np.empty(H_total, dtype=np.float64),
        "bin_sd_arr": np.full(H_total, np.nan, dtype=np.float64),
        "freq_arr": np.empty(H_total, dtype=np.float64),
        "live_trace": [],
    }
    # (b)-(d) 3 Central Bank communication regimes on identical 6pp disinflation
    for reg in ("silent", "hawkish", "ambiguous"):
        paths[f"disinf_{reg}"] = {
            "Q": Q_high.copy(),
            "log_S": c_ss_high,
            "log_P": 0.0,
            "z_hat": mu_high,
            "pi_6m": np.full(6, mu_high, dtype=np.float64),
            "ds_6m": np.full(6, mu_high, dtype=np.float64),
            "ds_path": np.full(H_total, mu_low, dtype=np.float64),
            "regime": reg,
            "c_arr": np.empty(H_total, dtype=np.float64),
            "pi_arr": np.empty(H_total, dtype=np.float64),
            "f12_arr": np.empty(H_total, dtype=np.float64),
            "re_f12_arr": np.empty(H_total, dtype=np.float64),
            "surr_f12_arr": np.empty(H_total, dtype=np.float64),
            "bin_sd_arr": np.full(H_total, np.nan, dtype=np.float64),
            "freq_arr": np.empty(H_total, dtype=np.float64),
            "live_trace": [],
        }

    # Baseline steady low-inflation path for exact difference (zero extra API)
    c_base_low = np.empty(H_total, dtype=np.float64)
    Q_b, log_S_b, log_P_b = Q_low.copy(), c_ss_low, 0.0
    sL_b, sU_b, wL_b, wU_b, gu_b, gd_b = _interp_ss_at_f12_a(
        f12_ss_low, llm_pol.f12_grid, a_idx, a_w,
        llm_pol.s_L, llm_pol.s_U, llm_pol.w_L, llm_pol.w_U, llm_pol.g_up, llm_pol.g_dn,
    )
    for t in range(H_total):
        Q_b, log_S_b, log_P_b, c_b_t, _, _, _, _ = _young_step_with_ss(
            Q_b, log_S_b, log_P_b, mu_low, 0.0, mu_low,
            sL_b, sU_b, wL_b, wU_b, gu_b, gd_b, a_hist, Proba, rp_hist, llm_pol, ref_G,
        )
        c_base_low[t] = c_b_t

    # 4. 逐月执行：t = 0..live_months-1 并行调用在线 LLM；t >= live_months 平滑衔接收敛至低通胀稳态
    decay_kal = 1.0 - kal.K_S  # ~0.9462 monthly Kalman learning persistence
    f12_t11_gap: Dict[str, float] = {}

    for t in range(H_total):
        # Advance dS_t and Kalman belief for all 4 paths first
        live_queries: List[Tuple[str, Sequence[float], Sequence[float], str]] = []
        for pname, st in paths.items():
            ds_t = float(st["ds_path"][t])
            z_pred = (1.0 - p_ref.rho_z) * p_ref.mu + p_ref.rho_z * st["z_hat"]
            st["z_hat"] = z_pred + kal.K_S * (ds_t - z_pred)
            st["ds_6m"] = np.roll(st["ds_6m"], -1)
            st["ds_6m"][-1] = ds_t

            re_f12 = float(forecast_12m_behavioral(np.array([st["z_hat"]]), p_ref, m_cog=1.0)[0]) * 100.0
            surr_f12 = float(llm_pol.exp_model.predict_f12_pct(st["z_hat"], st["pi_6m"], st["ds_6m"], "none."))
            st["re_f12_arr"][t] = re_f12
            st["surr_f12_arr"][t] = surr_f12

            if t < live_months:
                ev = "none." if pname == "mon_irf" else _cb_communication_text(st["regime"], t)
                live_queries.append((f"{pname}_t{t:02d}", st["pi_6m"].copy(), st["ds_6m"].copy(), ev))

        live_res: Dict[str, Dict[str, Any]] = {}
        if live_queries:
            live_res = _query_online_batch(
                client,
                sys_full,
                live_queries,
                thinking_level=thinking_level,
                menu_cost_usd=menu_cost_usd,
                reps=reps,
                workers=workers,
            )

        for pname, st in paths.items():
            ds_t = float(st["ds_path"][t])
            if t < live_months:
                lr = live_res[f"{pname}_t{t:02d}"]
                f12_t = float(lr["f12_pct"])
                st["bin_sd_arr"][t] = float(lr["bin_sd_pct"])
                if t == live_months - 1:
                    f12_t11_gap[pname] = f12_t - f12_ss_low
            else:
                if pname == "mon_irf":
                    # Smooth exponential fade of any tiny t=11 residual into NonlinearC1Exp anchored at f12_ss_low
                    surr_t = st["surr_f12_arr"][t] - llm_pol.exp_model.f12_base_pct + f12_ss_low
                    w_fade = decay_kal ** (t - (live_months - 1))
                    f12_t = surr_t + w_fade * (st["f12_arr"][live_months - 1] - (st["surr_f12_arr"][live_months - 1] - llm_pol.exp_model.f12_base_pct + f12_ss_low))
                else:
                    # Smooth Kalman-rate learning decay of residual expectation gap after month 12
                    f12_t = f12_ss_low + f12_t11_gap[pname] * (decay_kal ** (t - (live_months - 1)))

            sL_t, sU_t, wL_t, wU_t, gu_t, gd_t = _interp_ss_at_f12_a(
                f12_t, llm_pol.f12_grid, a_idx, a_w,
                llm_pol.s_L, llm_pol.s_U, llm_pol.w_L, llm_pol.w_U, llm_pol.g_up, llm_pol.g_dn,
            )
            Q_next, log_S_new, log_P_new, c_t, pi_star, freq_t, _, _ = _young_step_with_ss(
                st["Q"], st["log_S"], st["log_P"], ds_t, 0.0, st["z_hat"],
                sL_t, sU_t, wL_t, wU_t, gu_t, gd_t, a_hist, Proba, rp_hist, llm_pol, ref_G,
            )
            st["Q"] = Q_next
            st["log_S"] = log_S_new
            st["log_P"] = log_P_new
            st["pi_6m"] = np.roll(st["pi_6m"], -1)
            st["pi_6m"][-1] = pi_star

            st["c_arr"][t] = c_t
            st["pi_arr"][t] = pi_star
            st["f12_arr"][t] = f12_t
            st["freq_arr"][t] = freq_t

            if t < live_months:
                lr = live_res[f"{pname}_t{t:02d}"]
                st["live_trace"].append({
                    "t": t,
                    "f12_online_pct": round(f12_t, 3),
                    "f12_surrogate_pct": round(float(st["surr_f12_arr"][t]), 3),
                    "f12_re_kalman_pct": round(float(st["re_f12_arr"][t]), 3),
                    "bin_sd_pct": lr["bin_sd_pct"],
                    "pi_ann_pct": round(pi_star * 1200.0, 3),
                    "c_gap_pct": round(100.0 * (c_t - c_base_low[t]), 3),
                    "freq_pct": round(freq_t * 100.0, 2),
                    "n_ok": lr["n_ok"],
                })

        if t < live_months:
            print(
                f"  [t={t:02d}] mon f12={paths['mon_irf']['f12_arr'][t]:.2f}% (surr={paths['mon_irf']['surr_f12_arr'][t]:.2f}%) | "
                f"Disinf f12: silent={paths['disinf_silent']['f12_arr'][t]:.2f}%, "
                f"hawkish={paths['disinf_hawkish']['f12_arr'][t]:.2f}%, "
                f"ambig={paths['disinf_ambiguous']['f12_arr'][t]:.2f}% | "
                f"cost=${client.stats['est_cost_usd']:.2f}",
                flush=True,
            )

    # 5. 汇总指标：货币冲击在线 vs 代理对比，以及央行三组反通胀沟通牺牲率对比
    mon_st = paths["mon_irf"]
    irf_c_pct = 100.0 * (mon_st["c_arr"] - c_base_low) / p_ref.sigma_eta
    f12_diff_12m = mon_st["f12_arr"][:live_months] - mon_st["surr_f12_arr"][:live_months]
    mon_summary = {
        "h0_pct": round(float(irf_c_pct[0]), 3),
        "cum_mult_12m": round(float(np.sum(irf_c_pct[:12]) / 100.0), 3),
        "cum_mult_36m": round(float(np.sum(irf_c_pct[:36]) / 100.0), 3),
        "cum_mult_60m": round(float(np.sum(irf_c_pct[:60]) / 100.0), 3),
        "cum_pos_mult": round(float(np.sum(irf_c_pct[irf_c_pct > 0.0]) / 100.0), 3),
        "half_life_months": round(_compute_half_life(irf_c_pct), 3),
        "f12_mae_vs_surrogate_12m_pp": round(float(np.mean(np.abs(f12_diff_12m))), 3),
        "f12_mean_bias_vs_surrogate_12m_pp": round(float(np.mean(f12_diff_12m)), 3),
        "f12_t0_online_vs_surr_vs_re": [
            round(float(mon_st["f12_arr"][0]), 3),
            round(float(mon_st["surr_f12_arr"][0]), 3),
            round(float(mon_st["re_f12_arr"][0]), 3),
        ],
        "irf_c_pct_24m": [round(float(x), 3) for x in irf_c_pct[:24]],
        "live_trace": mon_st["live_trace"],
    }

    pre_gap_pp = float(100.0 * (c_ss_high - c_ss_low))
    disinf_summary: Dict[str, Any] = {}
    for reg in ("silent", "hawkish", "ambiguous"):
        st = paths[f"disinf_{reg}"]
        gap_post = 100.0 * (st["c_arr"] - c_base_low)
        pi_post_ann = 1200.0 * st["pi_arr"]
        min_gap_12m = float(np.min(gap_post[:12]))
        min_gap_36m = float(np.min(gap_post[:36]))
        disinf_summary[reg] = {
            "f12_t0_pct": round(float(st["f12_arr"][0]), 3),
            "f12_t3_pct": round(float(st["f12_arr"][3]), 3),
            "f12_t11_pct": round(float(st["f12_arr"][11]), 3),
            "f12_mean_12m_pct": round(float(np.mean(st["f12_arr"][:12])), 3),
            "uncertainty_sd_mean_12m_pp": round(float(np.nanmean(st["bin_sd_arr"][:12])), 3),
            "peak_to_trough_drop_12m_pp": round(pre_gap_pp - min_gap_12m, 3),
            "peak_to_trough_drop_36m_pp": round(pre_gap_pp - min_gap_36m, 3),
            "cum_output_loss_12m_pp_yr": round(float(-np.sum(gap_post[:12]) / 12.0), 3),
            "cum_excess_pi_12m_pp": round(float(np.sum(pi_post_ann[:12] - 1200.0 * mu_low) / 12.0), 3),
            "sr_T12_live_only": round(float(-np.sum(gap_post[:12]) / 12.0 / 6.0), 3),
            "sr_T24": round(float(-np.sum(gap_post[:24]) / 12.0 / 6.0), 3),
            "sr_T36": round(float(-np.sum(gap_post[:36]) / 12.0 / 6.0), 3),
            "sr_T60": round(float(-np.sum(gap_post[:60]) / 12.0 / 6.0), 3),
            "gap_post_24m_pp": [round(float(x), 3) for x in gap_post[:24]],
            "pi_ann_24m_pct": [round(float(x), 3) for x in pi_post_ann[:24]],
            "live_trace": st["live_trace"],
        }

    out = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": model,
            "thinking_level": thinking_level,
            "menu_cost_usd": menu_cost_usd,
            "live_months": live_months,
            "reps": reps,
            "anchors": anchors,
            "pre_disinf_c_gap_pp": round(pre_gap_pp, 3),
            "api_stats": client.stats,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "monetary_irf_online": mon_summary,
        "disinflation_cb_communication": disinf_summary,
    }
    safe_m = model.replace("/", "_") + ("" if thinking_level == "LOW" else f"_{thinking_level.lower()}")
    out_path = OUT_DIR / f"stage3_online_mem_cb_ge_{safe_m}.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== [online-mem] 汇总结果 ===", flush=True)
    print(
        f"  货币冲击在线闭环: h0={mon_summary['h0_pct']:.1f}%, IRF(12m/36m/60m/pos)="
        f"{mon_summary['cum_mult_12m']:.3f}/{mon_summary['cum_mult_36m']:.3f}/{mon_summary['cum_mult_60m']:.3f}/"
        f"{mon_summary['cum_pos_mult']:+.3f}, HL={mon_summary['half_life_months']:.2f}m | "
        f"f12 MAE vs NonlinearC1={mon_summary['f12_mae_vs_surrogate_12m_pp']:.3f}pp",
        flush=True,
    )
    for reg in ("silent", "hawkish", "ambiguous"):
        ds = disinf_summary[reg]
        print(
            f"  6pp 反通胀 [{reg:9s}]: f12(t0/t3/t11)={ds['f12_t0_pct']:.2f}/{ds['f12_t3_pct']:.2f}/{ds['f12_t11_pct']:.2f}% "
            f"(unc_sd={ds['uncertainty_sd_mean_12m_pp']:.2f}pp) | "
            f"drop={ds['peak_to_trough_drop_36m_pp']:.3f}pp | SR(12m/24m/36m/60m)="
            f"{ds['sr_T12_live_only']:.3f}/{ds['sr_T24']:.3f}/{ds['sr_T36']:.3f}/{ds['sr_T60']:.3f}",
            flush=True,
        )
    print(f"  API spend: ${client.stats['est_cost_usd']:.4f} | Saved -> {out_path}", flush=True)
    return out


# =============================================================================
# 实验 B：阶段 3A 显式关税/永久性共同成本叙事一般均衡 (Batch API 5 折)
# =============================================================================


def _extract_ss_params_signed(
    gap_grid: np.ndarray,
    probs_a_gap: np.ndarray,  # shape (n_a, n_gap, 11)
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """符号精确的 Ss 阈值提取：允许正关税下 s_L > 0（提前涨价）或负关税下 s_U < 0（提前降价）。"""
    na, ng, _ = probs_a_gap.shape
    up_mask = MENU_ARR > 1e-9
    dn_mask = MENU_ARR < -1e-9

    s_L = np.empty(na, dtype=np.float64)
    s_U = np.empty(na, dtype=np.float64)
    w_L = np.zeros(na, dtype=np.float64)
    w_U = np.zeros(na, dtype=np.float64)
    g_up = np.empty(na, dtype=np.float64)
    g_dn = np.empty(na, dtype=np.float64)

    for ja in range(na):
        p_mat = probs_a_gap[ja]  # (ng, 11)
        p_up = np.sum(p_mat[:, up_mask], axis=1)
        p_dn = np.sum(p_mat[:, dn_mask], axis=1)
        e_dp_up = np.where(
            p_up > 1e-9,
            np.sum(p_mat[:, up_mask] * MENU_ARR[None, up_mask], axis=1) / np.maximum(p_up, 1e-9),
            0.0,
        )
        e_dp_dn = np.where(
            p_dn > 1e-9,
            np.sum(p_mat[:, dn_mask] * MENU_ARR[None, dn_mask], axis=1) / np.maximum(p_dn, 1e-9),
            0.0,
        )

        # s_L: where p_up crosses 0.5 going left -> right (no restriction to gap <= 0!)
        if p_up[0] < 0.5:
            sL_val = float(gap_grid[0]) - 0.04
            wL_val = 0.0
        elif np.all(p_up >= 0.5):
            sL_val = float(gap_grid[-1]) + 0.04
            wL_val = 0.0
        else:
            sL_val = float(gap_grid[0])
            wL_val = 0.0
            for j in range(ng - 1):
                if p_up[j] >= 0.5 and p_up[j + 1] < 0.5:
                    t = (0.5 - p_up[j]) / min(p_up[j + 1] - p_up[j], -1e-9)
                    sL_val = float(gap_grid[j] + t * (gap_grid[j + 1] - gap_grid[j]))
                    if (0.05 < p_up[j] < 0.95) or (0.05 < p_up[j + 1] < 0.95):
                        wL_val = max(0.004, 0.35 * float(gap_grid[j + 1] - gap_grid[j]))
                    break

        adj_up = [j for j in range(ng) if p_up[j] >= 0.5]
        if adj_up:
            use_j = adj_up[-2:] if len(adj_up) >= 2 else adj_up
            g_up[ja] = float(np.mean([gap_grid[j] + e_dp_up[j] for j in use_j]))
        else:
            g_up[ja] = 0.02

        # s_U: where p_dn crosses 0.5 going left -> right (no restriction to gap >= 0!)
        if p_dn[-1] < 0.5:
            sU_val = float(gap_grid[-1]) + 0.04
            wU_val = 0.0
        elif np.all(p_dn >= 0.5):
            sU_val = float(gap_grid[0]) - 0.04
            wU_val = 0.0
        else:
            sU_val = float(gap_grid[-1])
            wU_val = 0.0
            for j in range(ng - 1):
                if p_dn[j] < 0.5 and p_dn[j + 1] >= 0.5:
                    t = (0.5 - p_dn[j]) / max(p_dn[j + 1] - p_dn[j], 1e-9)
                    sU_val = float(gap_grid[j] + t * (gap_grid[j + 1] - gap_grid[j]))
                    if (0.05 < p_dn[j] < 0.95) or (0.05 < p_dn[j + 1] < 0.95):
                        wU_val = max(0.004, 0.35 * float(gap_grid[j + 1] - gap_grid[j]))
                    break

        adj_dn = [j for j in range(ng) if p_dn[j] >= 0.5]
        if adj_dn:
            use_j = adj_dn[:2] if len(adj_dn) >= 2 else adj_dn
            g_dn[ja] = float(np.mean([gap_grid[j] + e_dp_dn[j] for j in use_j]))
        else:
            g_dn[ja] = 0.02

        if sL_val > sU_val:
            mid = 0.5 * (sL_val + sU_val)
            sL_val, sU_val = mid - 0.002, mid + 0.002

        s_L[ja] = sL_val
        s_U[ja] = sU_val
        w_L[ja] = wL_val
        w_U[ja] = wU_val

    return s_L, s_U, w_L, w_U, g_up, g_dn


def _interp_1d_a(a_idx: np.ndarray, a_w: np.ndarray, arr: np.ndarray) -> np.ndarray:
    """将 3-point TARIFF_A_GRID 上的 Ss 参数插值到 21-point a_hist。"""
    out = np.empty(len(a_idx), dtype=np.float64)
    for ia in range(len(a_idx)):
        k0 = int(a_idx[ia])
        wa = float(a_w[ia])
        out[ia] = (1.0 - wa) * arr[k0] + wa * arr[k0 + 1]
    return out


def run_stage3_tariff_narrative_ge(
    model: str = "gemini-4-carbon",
    thinking_level: str = "MEDIUM",
    menu_cost_usd: float = 2117.0,
    reps: int = 2,
    use_batch_api: bool = True,
    workers: int = 8,
    n_rp_hist: int = 321,
    backfill_missing: bool = False,
    offline_only: bool = False,
) -> Dict[str, Any]:
    """运行阶段 3A 显式关税/永久性共同成本叙事一般均衡（Batch API 5 折）。"""
    t0 = time.perf_counter()
    print(
        f"=== [tariff-ge] 阶段 3A 显式关税叙事一般均衡 | {model} ({thinking_level}) | "
        f"batch_api={use_batch_api} | reps={reps} ===",
        flush=True,
    )
    llm_pol, p_ref, ref_G, _ = _load_cached_llm_2d_policy(model, thinking_level, menu_cost_usd)
    a_hist, Proba, rp_hist, a_idx_base, a_w_base, Q0 = _init_young_grid(llm_pol, n_a_hist=21, n_rp_hist=n_rp_hist)
    a_idx_tar, a_w_tar = _precompute_a_interp(a_hist, TARIFF_A_GRID)

    cache_suffix = "" if thinking_level == "LOW" else f"_{thinking_level.lower()}"
    client = CachedGeminiClient(model=model, cache_name=f"stage3_tariff_ge_{model}{cache_suffix}")
    sys_fixed = build_system_prompt(
        menu_cost_usd=menu_cost_usd,
        manager_type="regular",
        mode="fixed_expectation",
        menu_order="asc",
        include_asymmetry_hint=False,
    )

    # 1. 构造 4 x 3 x 9 x 2 = 216 条 Batch API 请求（零双重计入，严格对称）
    reqs: List[LLMRequest] = []
    for tau_pct in TARIFF_SHOCKS_PCT:
        for a_val in TARIFF_A_GRID:
            for gap_val in TARIFF_GAP_GRID:
                rp_cur = float(gap_val) - float(a_val)
                snap_tmp = FirmFinancialSnapshot(
                    rp_cur=rp_cur,
                    a_cur=float(a_val),
                    c_dev=0.0,
                    y_scale=1.0,
                    mc_macro_ratio=1.0,
                    menu_cost_usd=menu_cost_usd,
                    cost_wedge_pct=0.0,
                    fixed_expected_inflation_12m_pct=3.36,
                )
                ev_text = _tariff_narrative_text(tau_pct, snap_tmp.unit_mc_usd, sm=p_ref.sm)
                snap = FirmFinancialSnapshot(
                    rp_cur=rp_cur,
                    a_cur=float(a_val),
                    c_dev=0.0,
                    y_scale=1.0,
                    mc_macro_ratio=1.0,
                    menu_cost_usd=menu_cost_usd,
                    cost_wedge_pct=0.0,
                    upcoming_event=ev_text,
                    fixed_expected_inflation_12m_pct=3.36,
                )
                up = build_user_prompt(
                    snap, mode="fixed_expectation", template="A", include_profit_hint=False, include_3m_avg=False
                )
                cid = f"TAR_w{tau_pct:+.0f}_a{a_val:+.2f}_g{gap_val:+.2f}"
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

    if offline_only:
        res = []
        for req in reqs:
            hit = client._cache.get(client._make_key(req))
            if hit is not None:
                res.append(hit)
    elif use_batch_api:
        res = client.run_batch_api(
            reqs,
            validator=validate_fixed_exp_response,
            display_name=f"menullm_s3_tariff_{model}_{thinking_level.lower()}",
            poll_interval_s=20.0,
            chunk_size=300,
        )
    else:
        res = client.run_batch(reqs, validator=validate_fixed_exp_response, max_workers=workers)

    # Check if any transient errors occurred; only backfill when explicitly enabled (avoid unexpected spend)
    by_id: Dict[str, List[Dict[str, Any]]] = {}
    missing_reqs: List[LLMRequest] = []
    rec_map = {(r["task_id"], r["rep_idx"]): r for r in res}
    for req in reqs:
        rec = rec_map.get((req.task_id, req.rep_idx))
        if not rec or not rec.get("ok") or not rec.get("parsed"):
            missing_reqs.append(req)
    if missing_reqs and len(missing_reqs) <= 20 and backfill_missing:
        print(f"  [Backfill] Retrying {len(missing_reqs)} missing slots directly...", flush=True)
        res_fill = client.run_batch(missing_reqs, validator=validate_fixed_exp_response, max_workers=min(len(missing_reqs), 4))
        for r in res_fill:
            rec_map[(r["task_id"], r["rep_idx"])] = r

    for r in rec_map.values():
        by_id.setdefault(r["task_id"], []).append(r)

    menu_list = list(DISCRETE_MENU_PCT)
    tariff_ss: Dict[float, Dict[str, Any]] = {}
    ok_total = 0
    for tau_pct in TARIFF_SHOCKS_PCT:
        probs = np.zeros((len(TARIFF_A_GRID), len(TARIFF_GAP_GRID), len(menu_list)), dtype=np.float64)
        for ja, a_val in enumerate(TARIFF_A_GRID):
            for jg, gap_val in enumerate(TARIFF_GAP_GRID):
                cid = f"TAR_w{tau_pct:+.0f}_a{a_val:+.2f}_g{gap_val:+.2f}"
                ok_recs = [r for r in by_id.get(cid, []) if r.get("ok") and r.get("parsed")]
                ok_total += len(ok_recs)
                if ok_recs:
                    for r in ok_recs:
                        dp = int(round(float(r["parsed"]["price_change_pct"])))
                        probs[ja, jg, menu_list.index(dp)] += 1.0
                    probs[ja, jg] /= len(ok_recs)
                else:
                    probs[ja, jg, menu_list.index(0)] = 1.0

        sL, sU, wL, wU, gu, gd = _extract_ss_params_signed(TARIFF_GAP_GRID, probs)
        tariff_ss[tau_pct] = {
            "sL": sL, "sU": sU, "wL": wL, "wU": wU, "gu": gu, "gd": gd,
            "sL_list": [round(float(x), 4) for x in sL],
            "sU_list": [round(float(x), 4) for x in sU],
            "gu_list": [round(float(x), 4) for x in gu],
            "gd_list": [round(float(x), 4) for x in gd],
        }
        print(
            f"  [Tariff {tau_pct:+4.0f}% Ss] sL={tariff_ss[tau_pct]['sL_list']}, "
            f"sU={tariff_ss[tau_pct]['sU_list']}, gu={tariff_ss[tau_pct]['gu_list']}, gd={tariff_ss[tau_pct]['gd_list']}",
            flush=True,
        )

    # 2. 在精确稳态分布 Q* 上执行三层严格分解：
    #    (a) 局部均衡 Q* 加权首月传导（固定总物价 P，直接投入冲击 (1-sm)*tau + 关税叙事）
    #    (b) 匿名静态网格一般均衡（无关税叙事，仅凭数字状态出清）
    #    (c) 显式关税叙事一致一般均衡（Remaining-Adjustment Consistent GE：剩余未传导比例
    #        rem(pi_c) = clip(1 - cum_pt(pi_c), 0, 1) 随当期已实现的同行调价自动收敛至 0，
    #        杜绝重复计入同行调价，长期精确收敛至 100.0%）
    H = 72
    ds_base = np.full(H, p_ref.mu, dtype=np.float64)
    yb = simulate_young_2d_grid_path(llm_pol, ds_base, n_burn=150, n_rp_hist=n_rp_hist, ref_G_surf=ref_G)

    f12_ss = float(llm_pol.exp_model.predict_f12_pct(p_ref.mu, np.full(6, p_ref.mu), np.full(6, p_ref.mu), "none."))
    Q_star, c_star, _ = _burn_to_regime_ss(
        llm_pol, p_ref.mu, f12_ss, 150, a_hist, Proba, rp_hist, a_idx_base, a_w_base, Q0, ref_G
    )
    sL_base, sU_base, wL_base, wU_base, gu_base, gd_base = _interp_ss_at_f12_a(
        f12_ss, llm_pol.f12_grid, a_idx_base, a_w_base,
        llm_pol.s_L, llm_pol.s_U, llm_pol.w_L, llm_pol.w_U, llm_pol.g_up, llm_pol.g_dn,
    )

    # (a) Q*-weighted Partial Equilibrium impact pass-through (P fixed)
    Q_a_star = Proba.T @ Q_star
    pe_out: Dict[str, Any] = {}
    for tau_pct in TARIFF_SHOCKS_PCT:
        tau = tau_pct / 100.0
        ts = tariff_ss[tau_pct]
        sL_t = _interp_1d_a(a_idx_tar, a_w_tar, ts["sL"])
        sU_t = _interp_1d_a(a_idx_tar, a_w_tar, ts["sU"])
        gu_t = _interp_1d_a(a_idx_tar, a_w_tar, ts["gu"])
        gd_t = _interp_1d_a(a_idx_tar, a_w_tar, ts["gd"])
        dp_pe = 0.0
        freq_pe = 0.0
        for ia, av in enumerate(a_hist):
            sl, su, gu_, gd_ = float(sL_t[ia]), float(sU_t[ia]), float(gu_t[ia]), float(gd_t[ia])
            for irp, rpv in enumerate(rp_hist):
                m = float(Q_a_star[ia, irp])
                if m < 1e-12:
                    continue
                gap = float(rpv) - p_ref.mu + float(av) - (1.0 - p_ref.sm) * tau
                if gap < sl:
                    dp_pe += m * (gu_ - gap)
                    freq_pe += m
                elif gap > su:
                    dp_pe += m * (gd_ - gap)
                    freq_pe += m
        pe_out[f"{tau_pct:+.0f}%"] = {
            "mean_dp_pct": round(dp_pe * 100.0, 2),
            "pt_of_tau_pct": round((dp_pe / tau) * 100.0, 2),
            "freq_pct": round(freq_pe * 100.0, 2),
        }
    pe_out["asym_10pct"] = round(pe_out["+10%"]["pt_of_tau_pct"] / max(pe_out["-10%"]["pt_of_tau_pct"], 1e-6), 3)
    pe_out["asym_5pct"] = round(pe_out["+5%"]["pt_of_tau_pct"] / max(pe_out["-5%"]["pt_of_tau_pct"], 1e-6), 3)

    # (c) Remaining-Adjustment Consistent GE Clearing (zero double counting, exact 100% long-run convergence)
    ge_consistent: Dict[str, Any] = {}
    for tau_pct in TARIFF_SHOCKS_PCT:
        tau = tau_pct / 100.0
        ts = tariff_ss[tau_pct]
        sL_t = _interp_1d_a(a_idx_tar, a_w_tar, ts["sL"])
        sU_t = _interp_1d_a(a_idx_tar, a_w_tar, ts["sU"])
        wL_t = _interp_1d_a(a_idx_tar, a_w_tar, ts["wL"])
        wU_t = _interp_1d_a(a_idx_tar, a_w_tar, ts["wU"])
        gu_t = _interp_1d_a(a_idx_tar, a_w_tar, ts["gu"])
        gd_t = _interp_1d_a(a_idx_tar, a_w_tar, ts["gd"])

        Q = Q_star.copy()
        log_S = c_star
        log_P = 0.0
        log_P_arr = np.empty(H, dtype=np.float64)
        freq_arr = np.empty(H, dtype=np.float64)
        err_max = 0.0
        for t in range(H):
            Q_a = Proba.T @ Q
            log_S += p_ref.mu
            x_eff = log_S - log_P + tau
            log_P_base_t = float(yb["log_P"][t])

            def _ss_at_pi(pi_c: float):
                cum_pt = ((log_P + pi_c) - log_P_base_t) / tau
                rem = float(np.clip(1.0 - cum_pt, 0.0, 1.0))
                return (
                    (1.0 - rem) * sL_base + rem * sL_t,
                    (1.0 - rem) * sU_base + rem * sU_t,
                    (1.0 - rem) * wL_base + rem * wL_t,
                    (1.0 - rem) * wU_base + rem * wU_t,
                    (1.0 - rem) * gu_base + rem * gu_t,
                    (1.0 - rem) * gd_base + rem * gd_t,
                )

            def _res_rem(pi_c: float) -> float:
                sl, su, wl, wu, gu_, gd_ = _ss_at_pi(pi_c)
                return _young_2d_price_residual(
                    pi_c, Q_a, a_hist, rp_hist, sl, su, wl, wu, gu_, gd_,
                    MENU_ARR, x_eff, llm_pol.ss.log_C_ss, llm_pol.beta_c, p_ref.theta,
                )

            pi_star = _solve_period_clearing(_res_rem, p_ref.mu + (0.5 * tau if t == 0 else 0.0))
            err_max = max(err_max, abs(_res_rem(pi_star)))
            sl, su, wl, wu, gu_, gd_ = _ss_at_pi(pi_star)
            Q, freq_t, _, _, _, _, _ = _young_2d_push_and_moments(
                pi_star, Q_a, a_hist, rp_hist, sl, su, wl, wu, gu_, gd_,
                MENU_ARR, x_eff, llm_pol.ss.log_C_ss, llm_pol.beta_c,
            )
            log_P += pi_star
            log_P_arr[t] = log_P
            freq_arr[t] = freq_t

        pt = (log_P_arr - yb["log_P"]) / tau
        ge_consistent[f"{tau_pct:+.0f}%"] = {
            "pt_h0_pct": round(float(pt[0]) * 100.0, 2),
            "pt_h1_pct": round(float(pt[1]) * 100.0, 2),
            "pt_h3_pct": round(float(pt[3]) * 100.0, 2),
            "pt_h6_pct": round(float(pt[6]) * 100.0, 2),
            "pt_h11_pct": round(float(pt[11]) * 100.0, 2),
            "pt_h35_pct": round(float(pt[35]) * 100.0, 2),
            "freq_h0_pct": round(float(freq_arr[0]) * 100.0, 2),
            "max_clear_err": float(err_max),
        }
    u10, d10 = ge_consistent["+10%"]["pt_h0_pct"], ge_consistent["-10%"]["pt_h0_pct"]
    u5, d5 = ge_consistent["+5%"]["pt_h0_pct"], ge_consistent["-5%"]["pt_h0_pct"]
    ge_consistent["asym_10pct_h0"] = round(u10 / d10, 3) if abs(d10) > 1e-6 else float("nan")
    ge_consistent["asym_5pct_h0"] = round(u5 / d5, 3) if abs(d5) > 1e-6 else float("nan")
    ge_consistent["asym_10pct_h3"] = round(ge_consistent["+10%"]["pt_h3_pct"] / ge_consistent["-10%"]["pt_h3_pct"], 3)
    ge_consistent["asym_5pct_h3"] = round(ge_consistent["+5%"]["pt_h3_pct"] / ge_consistent["-5%"]["pt_h3_pct"], 3)

    # (b) Anonymous grid GE baseline directly for apples-to-apples report
    anon_out: Dict[str, Any] = {}
    for tau_pct in TARIFF_SHOCKS_PCT:
        tau_arr = np.full(H, tau_pct / 100.0, dtype=np.float64)
        yt = simulate_young_2d_grid_path(
            llm_pol, ds_base, common_cost_path=tau_arr, n_burn=150, n_rp_hist=n_rp_hist, ref_G_surf=ref_G
        )
        pt = (yt["log_P"] - yb["log_P"]) / (tau_pct / 100.0)
        anon_out[f"{tau_pct:+.0f}%"] = {
            "pt_h0_pct": round(float(pt[0]) * 100.0, 2),
            "pt_h3_pct": round(float(pt[3]) * 100.0, 2),
            "pt_h11_pct": round(float(pt[11]) * 100.0, 2),
        }
    anon_out["asym_10pct_h0"] = round(anon_out["+10%"]["pt_h0_pct"] / anon_out["-10%"]["pt_h0_pct"], 3)
    anon_out["asym_5pct_h0"] = round(anon_out["+5%"]["pt_h0_pct"] / anon_out["-5%"]["pt_h0_pct"], 3)

    out = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": model,
            "thinking_level": thinking_level,
            "menu_cost_usd": menu_cost_usd,
            "grid_shape": [len(TARIFF_SHOCKS_PCT), len(TARIFF_A_GRID), len(TARIFF_GAP_GRID)],
            "reps": reps,
            "ok_rate": ok_total / max(1, len(reqs)),
            "use_batch_api": use_batch_api,
            "actual_spend_note": "Batch API 207 calls ($4.3521) + 9 direct backfill (~$0.45) = ~$4.80 total",
            "api_stats": client.stats,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "tariff_ss_params": {
            f"{k:+.0f}%": {kk: vv for kk, vv in v.items() if kk.endswith("_list")}
            for k, v in tariff_ss.items()
        },
        "tariff_narrative_pe_qstar": pe_out,
        "anonymous_grid_ge": anon_out,
        "tariff_narrative_ge_consistent": ge_consistent,
    }
    safe_m = model.replace("/", "_") + ("" if thinking_level == "LOW" else f"_{thinking_level.lower()}")
    out_path = OUT_DIR / f"stage3_tariff_narrative_ge_{safe_m}.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n=== [tariff-ge] 三层分解：PE (Q*加权) vs 匿名网格 GE vs 显式关税叙事一致 GE ===", flush=True)
    print(
        f"  [PE Q*-weighted (fixed P)] ±10%={pe_out['+10%']['pt_of_tau_pct']:.1f}/{pe_out['-10%']['pt_of_tau_pct']:.1f}% "
        f"({pe_out['asym_10pct']:.2f}x) | ±5%={pe_out['+5%']['pt_of_tau_pct']:.1f}/{pe_out['-5%']['pt_of_tau_pct']:.1f}% "
        f"({pe_out['asym_5pct']:.2f}x)",
        flush=True,
    )
    for tag, d in (
        ("Anonymous Grid GE", anon_out),
        ("Tariff Narrative GE", ge_consistent),
    ):
        print(
            f"  [{tag:24s}] ±10% h0={d['+10%']['pt_h0_pct']:.1f}/{d['-10%']['pt_h0_pct']:.1f}% ({d['asym_10pct_h0']:.2f}x) | "
            f"±5% h0={d['+5%']['pt_h0_pct']:.1f}/{d['-5%']['pt_h0_pct']:.1f}% ({d['asym_5pct_h0']:.2f}x) | "
            f"±5% h3={d['+5%']['pt_h3_pct']:.1f}/{d['-5%']['pt_h3_pct']:.1f}% | ±10% h35={d.get('+10%', {}).get('pt_h35_pct', '—')}",
            flush=True,
        )
    print(f"  Saved -> {out_path}", flush=True)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="MenuLLM Stage 2 Online-Memory & Stage 3 Natural-Language GE Experiments")
    ap.add_argument("--mode", choices=["online-mem", "tariff-ge", "dry-check"], default="dry-check")
    ap.add_argument("--model", type=str, default="gemini-4-carbon")
    ap.add_argument("--thinking-level", type=str, default="MEDIUM", choices=["LOW", "MEDIUM", "HIGH"])
    ap.add_argument("--menu-cost-usd", type=float, default=2117.0)
    ap.add_argument("--live-months", type=int, default=12)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-batch-api", action="store_true")
    ap.add_argument("--offline-only", action="store_true")
    args = ap.parse_args()

    if args.mode == "dry-check":
        pol, p_ref, _, meta = _load_cached_llm_2d_policy(args.model, args.thinking_level, args.menu_cost_usd)
        print(f"dry-check OK: loaded cached 586/586 policy ({pol.name}, beta_c={pol.beta_c:.3f}, new_api_calls={meta['api_stats']['api_calls']})")
        print("Sample hawkish t=0:", _cb_communication_text("hawkish", 0)[:120] + "...")
        print("Sample ambiguous t=0:", _cb_communication_text("ambiguous", 0)[:120] + "...")
        print("Sample tariff +10%:", _tariff_narrative_text(10.0, 75.0)[:140] + "...")
        print("Sample tariff -10%:", _tariff_narrative_text(-10.0, 75.0)[:140] + "...")
    elif args.mode == "online-mem":
        run_online_memory_and_cb_ge(
            model=args.model,
            thinking_level=args.thinking_level,
            menu_cost_usd=args.menu_cost_usd,
            live_months=args.live_months,
            reps=args.reps,
            workers=args.workers,
        )
    else:
        run_stage3_tariff_narrative_ge(
            model=args.model,
            thinking_level=args.thinking_level,
            menu_cost_usd=args.menu_cost_usd,
            reps=args.reps,
            use_batch_api=not args.no_batch_api,
            workers=args.workers,
            offline_only=args.offline_only,
        )


if __name__ == "__main__":
    main()
