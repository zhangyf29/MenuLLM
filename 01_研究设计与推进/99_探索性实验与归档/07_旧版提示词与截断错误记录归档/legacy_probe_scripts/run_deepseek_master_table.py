"""
MenuLLM — DeepSeek 全量主表补齐、CS2026 重校准与纯理论政策反事实统一执行器
===========================================================================
统一服务于 DeepSeek (`deepseek-v4-pro`, `MEDIUM`) 全量主表补齐与纯理论对齐计划，
包含 6 个互不冲突的独立模式（全部严格绑定清洗后的 prompts.py，JSONL 断点缓存）：

1. --mode pure-theory-policy (零 API):
   在五方 GE-v3 封版纯理论模型 (RE / Diag / Cog / D+C 0.5 / D+C 1.0) 上计算两套
   CS2026 风格模型内生政策反事实：
   (a) 6pp 反通胀节奏对比：Cold Turkey (一次性急刹) vs Gradualism (12 个月线性渐进)；
   (b) ±10% 共同成本冲击节奏对比：One-shot (一次性落地) vs Phased (4 季度分阶段 4x2.5%)。
   同步提取五方精确 C2 提前 3 月前置通胀汇总。

2. --mode calibrate:
   CS2026 零自由度稳态频率校准：一维二分搜索 `menu_cost_usd`，先用 3a x 11gap 快速定界，
   再用完整 5a x 11gap 精确验证（与 full-2d 100% 共享 `f12=3.36%` 切片缓存），
   目标将稳态月调价频率锚定在 8.70% ± 0.50% ([8.20%, 9.20%])。

3. --mode full-2d:
   冻结校准后的 `menu_cost_usd*`，在清洗后 prompts.py 下运行：
   - 干净版 C1 8 情景非线性预期探针 (reps=3)
   - 干净版 Mod B 固定预期成本传导非对称 (no_hint, no_L115, reps=3)
   - 完整 5 f12 x 5 a x 11 gap + 18 beta_c 二维策略网格 (reps=2，复用校准切片缓存)
   - 全套无噪 Young 2D 稳态/峰度/IRF/共同成本/6pp 反通胀与两套模型内生政策节奏反事实。

4. --mode model-d-cgk (不依赖 menu_cost_usd*，可与 calibrate 完全并行):
   - Model D `rho099` 同源双信号面板 (K_pi=0.0251, K_s=0.0626, 12 月历史窗, 32 季度 x 8 企业 = 256 次)，
     单次 JSON 同步输出 1-12 月与 4-15 月预期，零额外调用精确计算严格固定目标 CG/BGMS 斜率
     (同步报告滚动窗口对照)，并与同一样本抽样上的 RE / Diag(0.5) / Cog(0.85) / D+C(0.5,0.85) 严格配对；
   - 清洗后提示词的 CGK (2018) 公开信息干预 RCT (12 先验 x 3 组 x 2 reps = 72 次)。

5. --mode c2-preannounced:
   在 `menu_cost_usd*` 下采样提前 3/2/1 个月宣布永久 +10% 企业单位成本冲击的策略切片
   (3 leads x 3 a x 9 gap x reps=2 = 162 次)，在稳态 Young 分布 Q* 上前推 3 期，
   计算与 RE (+1.570 pp) / Diag (+1.569 pp) / Cog (+1.329 pp) 完全同口径的累计前置超额通胀 (pp)。

6. --mode disinf-24m:
   在 `menu_cost_usd*` 与重校准 2D 策略下，跑 24 月长记忆无声闭环 6pp 反通胀政策节奏对照
   (upcoming_event="none.", reps=5)：Cold Turkey 一次性急刹 vs 12 个月渐进紧缩。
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
    C1_HISTORIES,
    DEFAULT_M_COG_MONTHLY,
    DEFAULT_THETA_DIAG,
    MODEL_C_RHO099_RHO_Z,
    MODEL_C_RHO099_SIGMA_ETA,
    MODEL_C_RHO099_SIGMA_U,
    BehavioralGE4DParams,
    _compute_half_life,
    forecast_12m_behavioral,
    model_c_rho099_params,
    run_preannounced_cost_c2_test,
    simulate_behavioral_young_path,
    solve_behavioral_ge_4d,
)
from dataclasses import replace
from ge_4d_persistent_solver import (
    GE4DParams,
    _tauchen_1d,
    compute_steady_state,
    macro_aggregates_from_c,
    solve_public_kalman,
)
from info_micro_solver import (
    InfoMicroParams,
    _ols_slope,
    solve_dual_kalman,
)
from llm_client import CACHE_DIR, CachedGeminiClient, LLMRequest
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
    GRID2D_BETAC_GAP,
    GRID2D_F12,
    GRID2D_GAP,
    GRID2D_GAP_11,
    MENU_ARR,
    OUT_DIR,
    SUMMARY_5WAY_PATH,
    LinearExtrapolationExp,
    NonlinearC1Exp,
    StochasticGrid2DPolicy,
    _extract_ss_params_from_grid,
    _interp_ss_at_f12_a,
    _young_2d_push_and_moments,
    build_re_grid_2d_policy,
    evaluate_grid2d_battery,
    load_ge_v3_solution,
    simulate_young_2d_grid_path,
)
from stage3_experiments import (
    _bins_stats,
    _burn_to_regime_ss,
    _init_young_grid,
    _young_step_with_ss,
)

CALIB_A_3 = np.array([-0.12, 0.00, 0.12], dtype=np.float64)
MASTER_GAP_GRID = GRID2D_GAP  # Legacy 13-point [-0.18 .. +0.17] for high-menu-cost exploration
DEFAULT_MENU_COST_USD = 2117.0
C2_A_3 = np.array([-0.12, 0.00, 0.12], dtype=np.float64)
C2_GAP_9 = np.array([-0.18, -0.12, -0.08, -0.05, -0.02, 0.01, 0.05, 0.10, 0.16], dtype=np.float64)
C2_GAP_9_2117 = np.array([-0.14, -0.10, -0.07, -0.04, -0.015, 0.01, 0.04, 0.08, 0.13], dtype=np.float64)

PURE_THEORY_VARIANTS: Tuple[Tuple[str, str], ...] = (
    ("re", "re_rho099"),
    ("diag", "diag_theta05"),
    ("cog", "cog_mq085"),
    ("diag_cog_05", "diag_cog_05_085_rho099"),
    ("diag_cog_10", "diag_cog_10_085_rho099"),
)

CALIB_PATH = OUT_DIR / "deepseek_recal_calibration.json"
FULL_2D_PATH = OUT_DIR / "deepseek_recal_2d_ge.json"
MODEL_D_CGK_PATH = OUT_DIR / "deepseek_model_d_rho099_cgk.json"
C2_PATH = OUT_DIR / "deepseek_c2_preannounced.json"
DISINF_24M_PATH = OUT_DIR / "deepseek_disinf_24m_policy.json"
PURE_POLICY_PATH = OUT_DIR / "pure_theory_policy_counterfactuals.json"
MASTER_SUMMARY_PATH = OUT_DIR / "deepseek_master_table_summary.json"

# Unified $2,117 clean main-line output paths
FULL_2D_2117_PATH = OUT_DIR / "deepseek_2117_clean_2d_ge.json"
C2_2117_PATH = OUT_DIR / "deepseek_2117_clean_c2.json"
DISINF_24M_2117_PATH = OUT_DIR / "deepseek_2117_clean_disinf24m.json"
RE_FREQ_MATCHED_PATH = OUT_DIR / "re_freq_matched_benchmark.json"
MASTER_2117_SUMMARY_PATH = OUT_DIR / "deepseek_2117_master_summary.json"

# Unified $2,117 HIGH + neutral accounting output paths (isolated from previous low-effort run)
FULL_2D_2117_HIGH_PATH = OUT_DIR / "deepseek_2117_high_2d_ge.json"
C2_2117_HIGH_PATH = OUT_DIR / "deepseek_2117_high_c2.json"
DISINF_24M_2117_HIGH_PATH = OUT_DIR / "deepseek_2117_high_disinf24m.json"
RE_FREQ_MATCHED_HIGH_PATH = OUT_DIR / "re_freq_matched_high_benchmark.json"
ONLINE_IRF_12M_HIGH_PATH = OUT_DIR / "deepseek_2117_high_online_irf12m.json"
MASTER_2117_HIGH_SUMMARY_PATH = OUT_DIR / "deepseek_2117_high_master_summary.json"


def _assert_clean_prompts() -> None:
    s = build_system_prompt(2117.0, mode="full", include_asymmetry_hint=False)
    assert "18 to 19" not in s, "SNR ratio leak detected in prompts.py!"
    assert "mostly temporary noise" not in s, "Editorial coaching hint detected in prompts.py!"


def _model_tag(model: str, thinking_level: str) -> str:
    return f"{model.replace('/', '_')}_{thinking_level.lower()}"


def _is_2117_mode(menu_cost_usd: float) -> bool:
    return abs(float(menu_cost_usd) - DEFAULT_MENU_COST_USD) < 1.0


def _gap_grid_for_mc(menu_cost_usd: float) -> np.ndarray:
    return GRID2D_GAP_11 if _is_2117_mode(menu_cost_usd) else MASTER_GAP_GRID


def _betac_gaps_for_mc(menu_cost_usd: float) -> np.ndarray:
    if _is_2117_mode(menu_cost_usd):
        return GRID2D_BETAC_GAP
    return np.array([-0.14, -0.10, -0.08, -0.06, -0.04, 0.00, 0.06, 0.10, 0.14], dtype=np.float64)


def _c2_gap_grid_for_mc(menu_cost_usd: float) -> np.ndarray:
    return C2_GAP_9_2117 if _is_2117_mode(menu_cost_usd) else C2_GAP_9


def _grid_cache_name(model: str, thinking_level: str, menu_cost_usd: float, neutral_acct: bool = False) -> str:
    if _is_2117_mode(menu_cost_usd):
        mid = "acct_" if neutral_acct else ""
        return f"master2117_{mid}grid2d_{_model_tag(model, thinking_level)}"
    return f"master_grid2d_{_model_tag(model, thinking_level)}_mc{int(round(menu_cost_usd))}"


def _probe_cache_name(model: str, thinking_level: str, menu_cost_usd: float, neutral_acct: bool = False) -> str:
    if _is_2117_mode(menu_cost_usd):
        mid = "acct_" if neutral_acct else ""
        return f"master2117_{mid}probe_{_model_tag(model, thinking_level)}"
    return f"master_probe_{_model_tag(model, thinking_level)}_mc{int(round(menu_cost_usd))}"


def _c2_cache_name(model: str, thinking_level: str, menu_cost_usd: float, neutral_acct: bool = False) -> str:
    if _is_2117_mode(menu_cost_usd):
        mid = "acct_" if neutral_acct else ""
        return f"master2117_{mid}c2_{_model_tag(model, thinking_level)}"
    return f"master_c2_preann_{_model_tag(model, thinking_level)}_mc{int(round(menu_cost_usd))}"


def _disinf_cache_name(model: str, thinking_level: str, menu_cost_usd: float, neutral_acct: bool = False) -> str:
    if _is_2117_mode(menu_cost_usd):
        mid = "acct_" if neutral_acct else ""
        return f"master2117_{mid}disinf24m_{_model_tag(model, thinking_level)}"
    return f"master_disinf24m_{_model_tag(model, thinking_level)}_mc{int(round(menu_cost_usd))}"


def _full_2d_path_for_mc(menu_cost_usd: float, neutral_acct: bool = False) -> pathlib.Path:
    if _is_2117_mode(menu_cost_usd):
        return FULL_2D_2117_HIGH_PATH if neutral_acct else FULL_2D_2117_PATH
    return FULL_2D_PATH


def _c2_path_for_mc(menu_cost_usd: float, neutral_acct: bool = False) -> pathlib.Path:
    if _is_2117_mode(menu_cost_usd):
        return C2_2117_HIGH_PATH if neutral_acct else C2_2117_PATH
    return C2_PATH


def _disinf_path_for_mc(menu_cost_usd: float, neutral_acct: bool = False) -> pathlib.Path:
    if _is_2117_mode(menu_cost_usd):
        return DISINF_24M_2117_HIGH_PATH if neutral_acct else DISINF_24M_2117_PATH
    return DISINF_24M_PATH


def _audit_cache_jsonl(cache_name: str, model: str = "deepseek-v4-pro") -> Dict[str, Any]:
    """直接审计 JSONL 缓存文件，精确统计累计 API 调用次数、合法率与真实时段（高峰/5折非高峰）费用。"""
    import re
    safe_name = re.sub(r"[^a-zA-Z0-9._-]+", "_", cache_name)
    path = CACHE_DIR / f"{safe_name}.jsonl"
    if not path.exists():
        return {"cache_file": str(path), "exists": False, "n_lines": 0, "n_ok": 0, "n_err": 0, "est_cost_usd": 0.0}
    n_lines, n_ok, n_err = 0, 0, 0
    p_tot, c_tot, o_tot, th_tot = 0, 0, 0, 0
    cost_usd = 0.0
    m = model.lower()
    r_in, r_cache, r_out = (1.32, 0.044, 3.96) if ("pro" in m or "reasoner" in m) else (0.30, 0.006, 1.20)
    unique_ok_keys = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        n_lines += 1
        ok = bool(rec.get("ok"))
        if ok:
            n_ok += 1
            if "cache_key" in rec:
                unique_ok_keys.add(rec["cache_key"])
        else:
            n_err += 1
        pt = int(rec.get("prompt_tokens", 0))
        ct = int(rec.get("cached_tokens", 0))
        ot = int(rec.get("output_tokens", 0))
        tt = int(rec.get("thoughts_tokens", 0))
        p_tot += pt
        c_tot += ct
        o_tot += ot
        th_tot += tt
        mult = 1.0
        ts = rec.get("timestamp", "")
        if ts and "deepseek" in m:
            try:
                t_epoch = time.mktime(time.strptime(ts, "%Y-%m-%d %H:%M:%S"))
                tm_utc = time.gmtime(t_epoch)
                is_peak = (tm_utc.tm_wday < 5) and ((1 <= tm_utc.tm_hour < 4) or (6 <= tm_utc.tm_hour < 10))
                mult = 1.0 if is_peak else 0.5
            except Exception:
                mult = 0.5
        bill_in = max(0, pt - ct)
        cost_usd += mult * (bill_in * r_in + ct * r_cache + ot * r_out) / 1_000_000.0
    return {
        "cache_file": path.name,
        "exists": True,
        "n_lines": n_lines,
        "n_unique_ok": len(unique_ok_keys),
        "n_ok": n_ok,
        "n_err": n_err,
        "prompt_tokens": p_tot,
        "cached_tokens": c_tot,
        "output_tokens": o_tot,
        "thoughts_tokens": th_tot,
        "est_cost_usd": round(cost_usd, 4),
    }


def _build_disinf_paths(mu_low: float, T_high: int = 120, T_post: int = 72) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """构造同口径 6pp 反通胀基准路径：恒稳态、Cold Turkey 一步急刹、12 个月线性渐进紧缩。"""
    delta_m = 0.06 / 12.0
    mu_high = mu_low + delta_m
    ds_norm = np.full(T_high + T_post, mu_low, dtype=np.float64)
    ds_cold = np.concatenate([np.full(T_high, mu_high), np.full(T_post, mu_low)])
    ramp_12 = np.array([mu_high - ((k + 1) / 12.0) * delta_m for k in range(12)], dtype=np.float64)
    ds_grad = np.concatenate([np.full(T_high, mu_high), ramp_12, np.full(T_post - 12, mu_low)])
    return ds_norm, ds_cold, ds_grad


def _build_phased_cost_path(w_total: float, H: int = 72) -> np.ndarray:
    """构造 4 季度等额分阶段共同成本冲击路径（t=0..2: 25%, t=3..5: 50%, t=6..8: 75%, t>=9: 100%）。"""
    tau = np.full(H, w_total, dtype=np.float64)
    tau[0:3] = 0.25 * w_total
    tau[3:6] = 0.50 * w_total
    tau[6:9] = 0.75 * w_total
    return tau


def _summarize_disinf_pair(
    c_dis: np.ndarray,
    pi_dis: np.ndarray,
    c_norm: np.ndarray,
    mu_low: float,
    T_high: int,
) -> Dict[str, Any]:
    gap_post = 100.0 * (c_dis[T_high:] - c_norm[T_high:])
    pi_post_ann = 1200.0 * pi_dis[T_high:]
    pre_gap = float(100.0 * (c_dis[T_high - 1] - c_norm[T_high - 1]))
    min_gap = float(np.min(gap_post[:36]))
    return {
        "pre_gap_pp": round(pre_gap, 4),
        "peak_to_trough_drop_pp": round(pre_gap - min_gap, 4),
        "trough_month": int(np.argmin(gap_post[:36])),
        "cum_excess_pi_12m_pp": round(float(np.sum(pi_post_ann[:12] - 1200.0 * mu_low) / 12.0), 4),
        "sr_T24": round(float(-np.sum(gap_post[:24]) / 12.0 / 6.0), 4),
        "sr_T36": round(float(-np.sum(gap_post[:36]) / 12.0 / 6.0), 4),
        "sr_T60": round(float(-np.sum(gap_post[:60]) / 12.0 / 6.0), 4),
        "c_gap_path_24m": [round(float(x), 4) for x in gap_post[:24]],
        "pi_ann_path_24m": [round(float(x), 4) for x in pi_post_ann[:24]],
    }


def _summarize_cost_path(
    sim_shock: Dict[str, np.ndarray],
    sim_base: Dict[str, np.ndarray],
    w_total: float,
    tau_arr: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    pt = (sim_shock["log_P"] - sim_base["log_P"]) / w_total
    c_gap = 100.0 * (sim_shock["c"] - sim_base["c"])
    pi_ann = 1200.0 * sim_shock["pi"]
    out: Dict[str, Any] = {
        "pt_h0_pct": round(float(pt[0]) * 100.0, 2),
        "pt_h3_pct": round(float(pt[3]) * 100.0, 2),
        "pt_h6_pct": round(float(pt[6]) * 100.0, 2),
        "pt_h9_pct": round(float(pt[9]) * 100.0, 2),
        "pt_h11_pct": round(float(pt[11]) * 100.0, 2),
        "pt_h23_pct": round(float(pt[23]) * 100.0, 2),
        "pt_mean_12m_pct": round(float(np.mean(pt[:12])) * 100.0, 2),
        "cum_output_loss_12m_pct_yr": round(float(-np.sum(c_gap[:12]) / 12.0), 4),
        "cum_output_loss_24m_pct_yr": round(float(-np.sum(c_gap[:24]) / 12.0), 4),
        "peak_c_drop_pp": round(float(np.min(c_gap[:24])), 4),
        "peak_pi_ann_pct": round(float(np.max(pi_ann[:12])), 3),
    }
    if tau_arr is not None:
        nat_gap = c_gap + 100.0 * tau_arr
        flex_drop_24m = float(np.sum(tau_arr[:24]) * 100.0 / 12.0)
        cushion_24m = float(np.sum(nat_gap[:24]) / 12.0)
        out["flex_price_natural_drop_24m_pct_yr"] = round(flex_drop_24m, 4)
        out["nominal_rigidity_cushion_24m_pct_yr"] = round(cushion_24m, 4)
        out["cum_nat_gap_12m_pct_yr"] = round(float(np.sum(nat_gap[:12]) / 12.0), 4)
        out["cum_nat_gap_24m_pct_yr"] = round(cushion_24m, 4)
    return out


def _eval_policy_counterfactuals_on_2d(
    policy: StochasticGrid2DPolicy,
    p_ref: GE4DParams,
    ref_G: Tuple[np.ndarray, np.ndarray, np.ndarray],
    n_rp_hist: int = 321,
) -> Dict[str, Any]:
    """在任意 StochasticGrid2DPolicy 上运行两套模型内生政策节奏反事实（零 API）。"""
    T_high, T_post = 120, 72
    ds_norm, ds_cold, ds_grad = _build_disinf_paths(p_ref.mu, T_high, T_post)
    yn = simulate_young_2d_grid_path(policy, ds_norm, n_burn=150, n_rp_hist=n_rp_hist, ref_G_surf=ref_G)
    yc = simulate_young_2d_grid_path(policy, ds_cold, n_burn=150, n_rp_hist=n_rp_hist, ref_G_surf=ref_G)
    yg = simulate_young_2d_grid_path(policy, ds_grad, n_burn=150, n_rp_hist=n_rp_hist, ref_G_surf=ref_G)

    cold_s = _summarize_disinf_pair(yc["c"], yc["pi"], yn["c"], p_ref.mu, T_high)
    grad_s = _summarize_disinf_pair(yg["c"], yg["pi"], yn["c"], p_ref.mu, T_high)

    H = 72
    ds_base = np.full(H, p_ref.mu, dtype=np.float64)
    yb = simulate_young_2d_grid_path(policy, ds_base, n_burn=150, n_rp_hist=n_rp_hist, ref_G_surf=ref_G)

    cost_res: Dict[str, Any] = {}
    for label, tau in (
        ("oneshot_+10%", np.full(H, 0.10, dtype=np.float64)),
        ("oneshot_-10%", np.full(H, -0.10, dtype=np.float64)),
        ("phased_4x+2.5%", _build_phased_cost_path(0.10, H)),
        ("phased_4x-2.5%", _build_phased_cost_path(-0.10, H)),
    ):
        w_tot = 0.10 if "+" in label else -0.10
        ys = simulate_young_2d_grid_path(
            policy, ds_base, common_cost_path=tau, n_burn=150, n_rp_hist=n_rp_hist, ref_G_surf=ref_G
        )
        cost_res[label] = _summarize_cost_path(ys, yb, w_tot, tau_arr=tau)

    u10 = cost_res["oneshot_+10%"]["pt_h0_pct"]
    d10 = cost_res["oneshot_-10%"]["pt_h0_pct"]
    up_p = cost_res["phased_4x+2.5%"]["pt_mean_12m_pct"]
    dn_p = cost_res["phased_4x-2.5%"]["pt_mean_12m_pct"]
    cost_res["oneshot_asym_h0"] = round(u10 / d10, 3) if abs(d10) > 1e-6 else None
    cost_res["phased_asym_mean12m"] = round(up_p / dn_p, 3) if abs(dn_p) > 1e-6 else None
    cost_res["phased_vs_oneshot_output_loss_ratio_24m"] = (
        round(
            cost_res["phased_4x+2.5%"]["cum_output_loss_24m_pct_yr"]
            / cost_res["oneshot_+10%"]["cum_output_loss_24m_pct_yr"],
            3,
        )
        if abs(cost_res["oneshot_+10%"]["cum_output_loss_24m_pct_yr"]) > 1e-6
        else None
    )

    return {
        "disinflation_speed": {
            "cold_turkey": cold_s,
            "gradual_12m": grad_s,
            "gradual_minus_cold_drop_pp": round(
                grad_s["peak_to_trough_drop_pp"] - cold_s["peak_to_trough_drop_pp"], 4
            ),
            "gradual_over_cold_sr60": (
                round(grad_s["sr_T60"] / cold_s["sr_T60"], 3) if abs(cold_s["sr_T60"]) > 1e-6 else None
            ),
        },
        "common_cost_phasing": cost_res,
    }


# =============================================================================
# Mode 1: 纯理论五方模型内生政策反事实 (零 API)
# =============================================================================


def run_pure_theory_policy(n_rp_hist: int = 641) -> Dict[str, Any]:
    t0 = time.perf_counter()
    print("=== [pure-theory-policy] 五方 GE-v3 纯理论模型内生政策反事实（零 API） ===", flush=True)
    summary = json.loads(SUMMARY_5WAY_PATH.read_text(encoding="utf-8"))
    T_high, T_post, H = 120, 72, 72

    variants_out: Dict[str, Any] = {}
    for vtag, skey in PURE_THEORY_VARIANTS:
        bsol, _ = load_ge_v3_solution(vtag)
        p = bsol.sol.params
        ds_norm, ds_cold, ds_grad = _build_disinf_paths(p.mu, T_high, T_post)
        yn = simulate_behavioral_young_path(bsol, ds_norm, n_rp_hist=n_rp_hist)
        yc = simulate_behavioral_young_path(bsol, ds_cold, n_rp_hist=n_rp_hist)
        yg = simulate_behavioral_young_path(bsol, ds_grad, n_rp_hist=n_rp_hist)

        cold_s = _summarize_disinf_pair(yc["c"], yc["pi"], yn["c"], p.mu, T_high)
        grad_s = _summarize_disinf_pair(yg["c"], yg["pi"], yn["c"], p.mu, T_high)

        ds_base = np.full(H, p.mu, dtype=np.float64)
        yb = simulate_behavioral_young_path(bsol, ds_base, n_rp_hist=n_rp_hist)

        cost_res: Dict[str, Any] = {}
        for label, tau in (
            ("oneshot_+10%", np.full(H, 0.10, dtype=np.float64)),
            ("oneshot_-10%", np.full(H, -0.10, dtype=np.float64)),
            ("phased_4x+2.5%", _build_phased_cost_path(0.10, H)),
            ("phased_4x-2.5%", _build_phased_cost_path(-0.10, H)),
        ):
            w_tot = 0.10 if "+" in label else -0.10
            ys = simulate_behavioral_young_path(bsol, ds_base, common_cost_path=tau, n_rp_hist=n_rp_hist)
            cost_res[label] = _summarize_cost_path(ys, yb, w_tot, tau_arr=tau)

        u10 = cost_res["oneshot_+10%"]["pt_h0_pct"]
        d10 = cost_res["oneshot_-10%"]["pt_h0_pct"]
        up_p = cost_res["phased_4x+2.5%"]["pt_mean_12m_pct"]
        dn_p = cost_res["phased_4x-2.5%"]["pt_mean_12m_pct"]
        cost_res["oneshot_asym_h0"] = round(u10 / d10, 3) if abs(d10) > 1e-6 else None
        cost_res["phased_asym_mean12m"] = round(up_p / dn_p, 3) if abs(dn_p) > 1e-6 else None
        cost_res["phased_vs_oneshot_output_loss_ratio_24m"] = round(
            cost_res["phased_4x+2.5%"]["cum_output_loss_24m_pct_yr"]
            / cost_res["oneshot_+10%"]["cum_output_loss_24m_pct_yr"],
            3,
        )

        c2_sealed = summary[skey]["preannounced_c2_test"]["calibrated_psi_discrete_11"]["cross_section_pre_shock"]

        variants_out[skey] = {
            "variant": vtag,
            "c2_preannounced_cum_pp": round(float(c2_sealed["cum_excess_infl_pp"]), 4),
            "c2_preannounced_path_pp": [round(float(x), 4) for x in c2_sealed["excess_infl_path_pp"]],
            "disinflation_speed": {
                "cold_turkey": cold_s,
                "gradual_12m": grad_s,
                "gradual_minus_cold_drop_pp": round(
                    grad_s["peak_to_trough_drop_pp"] - cold_s["peak_to_trough_drop_pp"], 4
                ),
                "gradual_over_cold_sr60": round(grad_s["sr_T60"] / cold_s["sr_T60"], 3),
            },
            "common_cost_phasing": cost_res,
        }
        print(
            f"  [{vtag:11s}] C2={c2_sealed['cum_excess_infl_pp']:+.3f}pp | "
            f"Disinf Cold(drop/SR60)={cold_s['peak_to_trough_drop_pp']:.3f}/{cold_s['sr_T60']:.3f} vs "
            f"Grad12m={grad_s['peak_to_trough_drop_pp']:.3f}/{grad_s['sr_T60']:.3f} | "
            f"Cost +10% 1-shot(loss24/peakPi)={cost_res['oneshot_+10%']['cum_output_loss_24m_pct_yr']:.3f}/{cost_res['oneshot_+10%']['peak_pi_ann_pct']:.1f}% vs "
            f"Phased={cost_res['phased_4x+2.5%']['cum_output_loss_24m_pct_yr']:.3f}/{cost_res['phased_4x+2.5%']['peak_pi_ann_pct']:.1f}%",
            flush=True,
        )

    out = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "n_rp_hist": n_rp_hist,
            "elapsed_s": round(time.perf_counter() - t0, 2),
        },
        "variants": variants_out,
    }
    PURE_POLICY_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {PURE_POLICY_PATH} ({time.perf_counter() - t0:.1f}s)", flush=True)
    return out


# =============================================================================
# 共享工具：单切片稳态频率评估 & 完整 2D 网格采样（支持缓存 100% 复用）
# =============================================================================


def _query_f12_slice(
    client: CachedGeminiClient,
    menu_cost_usd: float,
    f12_val: float,
    a_grid: np.ndarray,
    gap_grid: np.ndarray,
    reps: int,
    thinking_level: str,
    workers: int,
    progress_label: str,
    neutral_acct: bool = False,
) -> Tuple[np.ndarray, int, int]:
    """查询单个 f12 切片的 (1, len(a_grid), len(gap_grid), 11) 概率张量（任务 ID 与 full-2d 完全同构，缓存 100% 共享）。"""
    sys_fixed = build_system_prompt(
        menu_cost_usd=menu_cost_usd,
        manager_type="regular",
        mode="fixed_expectation",
        menu_order="asc",
        include_asymmetry_hint=False,
    )
    reqs: List[LLMRequest] = []
    for a_val in a_grid:
        for gap_val in gap_grid:
            snap = FirmFinancialSnapshot(
                rp_cur=float(gap_val) - float(a_val),
                a_cur=float(a_val),
                c_dev=0.0,
                y_scale=1.0,
                mc_macro_ratio=1.0,
                menu_cost_usd=menu_cost_usd,
                fixed_expected_inflation_12m_pct=float(f12_val),
            )
            up = build_user_prompt(
                snap,
                mode="fixed_expectation",
                template="A",
                include_profit_hint=False,
                include_3m_avg=False,
                neutral_acct=neutral_acct,
            )
            cid = f"G2_f{f12_val:.2f}_a{a_val:+.3f}_g{gap_val:+.3f}"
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

    recs = client.run_batch(
        reqs,
        validator=validate_fixed_exp_response,
        max_workers=workers,
        progress_label=progress_label,
    )
    by_id: Dict[str, List[Dict[str, Any]]] = {}
    for rec in recs:
        by_id.setdefault(rec["task_id"], []).append(rec)

    menu_list = list(DISCRETE_MENU_PCT)
    probs = np.zeros((1, len(a_grid), len(gap_grid), len(menu_list)), dtype=np.float64)
    ok_total = 0
    for ja, a_val in enumerate(a_grid):
        for jg, gap_val in enumerate(gap_grid):
            cid = f"G2_f{f12_val:.2f}_a{a_val:+.3f}_g{gap_val:+.3f}"
            ok_recs = [r for r in by_id.get(cid, []) if r.get("ok") and r.get("parsed")]
            ok_total += len(ok_recs)
            if ok_recs:
                for r in ok_recs:
                    dp = int(round(float(r["parsed"]["price_change_pct"])))
                    probs[0, ja, jg, menu_list.index(dp)] += 1.0
                probs[0, ja, jg] /= len(ok_recs)
            else:
                probs[0, ja, jg, menu_list.index(0)] = 1.0
    return probs, ok_total, len(reqs)


def _pav_isotonic_nondecreasing(y: np.ndarray) -> np.ndarray:
    """标准 Pool-Adjacent-Violators (PAV) 单调非递减保序回归，消除 reps=2 单格毛刺。"""
    blocks: List[List[float]] = []  # [sum, count]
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


def _extract_ss_params_monotone(
    gap_grid: np.ndarray,
    probs: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """带 PAV 单调保序的 Ss 参数提取：按涨价分支 (dp>0) 与降价分支 (dp<0) 各自保序后提取阈值。"""
    nf, na, ng, _ = probs.shape
    pos_mask = MENU_ARR > 1e-9
    neg_mask = MENU_ARR < -1e-9
    s_L = np.empty((nf, na), dtype=np.float64)
    s_U = np.empty((nf, na), dtype=np.float64)
    w_L = np.empty((nf, na), dtype=np.float64)
    w_U = np.empty((nf, na), dtype=np.float64)
    g_up = np.empty((nf, na), dtype=np.float64)
    g_dn = np.empty((nf, na), dtype=np.float64)

    for jf in range(nf):
        for ja in range(na):
            p_up_raw = np.sum(probs[jf, ja, :, pos_mask], axis=0)
            p_dn_raw = np.sum(probs[jf, ja, :, neg_mask], axis=0)
            e_dp_up = np.where(
                p_up_raw > 1e-9,
                np.sum(probs[jf, ja, :, pos_mask] * MENU_ARR[pos_mask, None], axis=0) / np.maximum(p_up_raw, 1e-9),
                0.0,
            )
            e_dp_dn = np.where(
                p_dn_raw > 1e-9,
                np.sum(probs[jf, ja, :, neg_mask] * MENU_ARR[neg_mask, None], axis=0) / np.maximum(p_dn_raw, 1e-9),
                0.0,
            )

            # Upward branch (dp > 0): scan ENTIRE gap_grid; center any exact 0.50 plateau symmetrically
            p_up_all = _pav_isotonic_nondecreasing(p_up_raw[::-1])[::-1]
            if p_up_all[0] < 0.5:
                sL_val = float(gap_grid[0])
                wL_val = 0.0
            elif p_up_all[-1] >= 0.5:
                sL_val = float(gap_grid[-1])
                wL_val = 0.0
            else:
                eq_half = [k for k in range(ng) if abs(p_up_all[k] - 0.5) < 1e-9]
                if len(eq_half) >= 2:
                    sL_val = float(0.5 * (gap_grid[eq_half[0]] + gap_grid[eq_half[-1]]))
                    wL_val = max(0.004, 0.35 * float(gap_grid[eq_half[-1]] - gap_grid[eq_half[0]]))
                else:
                    sL_val = float(gap_grid[0])
                    wL_val = 0.0
                    for k in range(ng - 1):
                        if p_up_all[k] >= 0.5 and p_up_all[k + 1] < 0.5:
                            t = (0.5 - p_up_all[k]) / min(p_up_all[k + 1] - p_up_all[k], -1e-9)
                            sL_val = float(gap_grid[k] + t * (gap_grid[k + 1] - gap_grid[k]))
                            if (0.05 < p_up_all[k] < 0.95) or (0.05 < p_up_all[k + 1] < 0.95):
                                wL_val = max(0.004, 0.35 * float(gap_grid[k + 1] - gap_grid[k]))
                            break
            adj_left = [k for k in range(ng) if p_up_all[k] >= 0.5 and p_up_raw[k] > 0.0]
            if adj_left:
                use_j = adj_left[-2:] if len(adj_left) >= 2 else adj_left
                g_up[jf, ja] = float(np.mean([gap_grid[j] + e_dp_up[j] for j in use_j]))
            else:
                g_up[jf, ja] = 0.015

            # Downward branch (dp < 0): scan ENTIRE gap_grid; center any exact 0.50 plateau symmetrically
            p_dn_all = _pav_isotonic_nondecreasing(p_dn_raw)
            if p_dn_all[-1] < 0.5:
                sU_val = float(gap_grid[-1])
                wU_val = 0.0
            elif p_dn_all[0] >= 0.5:
                sU_val = float(gap_grid[0])
                wU_val = 0.0
            else:
                eq_half_dn = [k for k in range(ng) if abs(p_dn_all[k] - 0.5) < 1e-9]
                if len(eq_half_dn) >= 2:
                    sU_val = float(0.5 * (gap_grid[eq_half_dn[0]] + gap_grid[eq_half_dn[-1]]))
                    wU_val = max(0.004, 0.35 * float(gap_grid[eq_half_dn[-1]] - gap_grid[eq_half_dn[0]]))
                else:
                    sU_val = float(gap_grid[-1])
                    wU_val = 0.0
                    for k in range(ng - 1):
                        if p_dn_all[k] < 0.5 and p_dn_all[k + 1] >= 0.5:
                            t = (0.5 - p_dn_all[k]) / max(p_dn_all[k + 1] - p_dn_all[k], 1e-9)
                            sU_val = float(gap_grid[k] + t * (gap_grid[k + 1] - gap_grid[k]))
                            if (0.05 < p_dn_all[k] < 0.95) or (0.05 < p_dn_all[k + 1] < 0.95):
                                wU_val = max(0.004, 0.35 * float(gap_grid[k + 1] - gap_grid[k]))
                            break
            adj_right = [k for k in range(ng) if p_dn_all[k] >= 0.5 and p_dn_raw[k] > 0.0]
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


def _eval_steady_slice_moments(
    probs_slice: np.ndarray,
    a_grid: np.ndarray,
    gap_grid: np.ndarray,
    p_ref: GE4DParams,
    ref_G: Tuple[np.ndarray, np.ndarray, np.ndarray],
    beta_c: float = 0.40,
    n_rp_hist: int = 321,
) -> Dict[str, Any]:
    """用单个 f12=3.36% 切片在无噪 Young 稳态引擎上快速评测月频、平均调幅与峰度。"""
    ss = compute_steady_state(p_ref)
    sL0, sU0, wL0, wU0, gu0, gd0 = _extract_ss_params_monotone(gap_grid, probs_slice)
    pol = StochasticGrid2DPolicy(
        name="CalibSlice",
        f12_grid=np.array([0.50, 10.00], dtype=np.float64),
        a_grid=a_grid,
        gap_grid=gap_grid,
        probs=np.repeat(probs_slice, 2, axis=0),
        params=p_ref,
        ss=ss,
        exp_model=LinearExtrapolationExp(p_ref, extrap_slope=1.0),
        beta_c=beta_c,
        exact_ss_params=(
            np.repeat(sL0, 2, axis=0),
            np.repeat(sU0, 2, axis=0),
            np.repeat(wL0, 2, axis=0),
            np.repeat(wU0, 2, axis=0),
            np.repeat(gu0, 2, axis=0),
            np.repeat(gd0, 2, axis=0),
        ),
    )
    rng = np.random.default_rng(202601)
    T_steady, burn = 600, 120
    T_tot = T_steady + burn
    u_eps = rng.standard_normal(T_tot)
    eta_eps = rng.standard_normal(T_tot)

    freq_all, dp_all, up_all, c_all = [], [], [], []
    sum_f, sum_dp2, sum_dp4 = 0.0, 0.0, 0.0
    for sign in (1.0, -1.0):
        dS = np.empty(T_tot, dtype=np.float64)
        zt = p_ref.mu
        for t in range(T_tot):
            zt = (1.0 - p_ref.rho_z) * p_ref.mu + p_ref.rho_z * zt + sign * p_ref.sigma_u * u_eps[t]
            dS[t] = zt + sign * p_ref.sigma_eta * eta_eps[t]
        sim = simulate_young_2d_grid_path(pol, dS, n_burn=120, n_rp_hist=n_rp_hist, ref_G_surf=ref_G)
        freq_all.append(sim["freq"][burn:])
        dp_all.append(sim["mean_abs_dp"][burn:])
        up_all.append(sim["frac_up"][burn:])
        c_all.append(sim["c"][burn:])
        sum_f += float(np.sum(sim["freq"][burn:]))
        sum_dp2 += float(np.sum(sim["sum_dp2"][burn:]))
        sum_dp4 += float(np.sum(sim["sum_dp4"][burn:]))

    m2 = sum_dp2 / max(sum_f, 1e-12)
    m4 = sum_dp4 / max(sum_f, 1e-12)
    return {
        "freq_monthly_pct": round(float(np.mean(np.concatenate(freq_all))) * 100.0, 3),
        "mean_abs_dp_pct": round(float(np.mean(np.concatenate(dp_all))) * 100.0, 3),
        "frac_up_pct": round(float(np.mean(np.concatenate(up_all))) * 100.0, 2),
        "kurtosis_all2016": round(float(m4 / max(m2 * m2, 1e-18)), 3),
        "var_c_x1e4": round(float(np.var(np.concatenate(c_all), ddof=1)) * 1e4, 4),
        "sL": [round(float(x), 4) for x in sL0[0]],
        "sU": [round(float(x), 4) for x in sU0[0]],
    }


# =============================================================================
# Mode 2: CS2026 一维菜单成本二分校准 (--mode calibrate)
# =============================================================================


def run_calibrate(
    model: str = "deepseek-v4-pro",
    thinking_level: str = "MEDIUM",
    target_freq_pct: float = 8.70,
    tol_pct: float = 0.50,
    reps: int = 2,
    workers: int = 16,
) -> Dict[str, Any]:
    _assert_clean_prompts()
    t0 = time.perf_counter()
    print(
        f"=== [calibrate] CS2026 菜单成本一维二分校准 | {model} ({thinking_level}) | "
        f"target={target_freq_pct:.2f}% ± {tol_pct:.2f}% ===",
        flush=True,
    )
    re_sol, _ = load_ge_v3_solution("re")
    p_ref = re_sol.sol.params
    ref_G = (re_sol.sol.G_surf, re_sol.sol.z_grid, re_sol.sol.rad_grid)

    trials: List[Dict[str, Any]] = []
    total_api_calls = 0
    total_errors = 0
    total_cost_usd = 0.0

    def _eval_mc(mc_val: float, use_full_5a: bool) -> Dict[str, Any]:
        nonlocal total_api_calls, total_errors, total_cost_usd
        mc_round = float(round(mc_val / 50.0) * 50.0)
        a_grid = GRID2D_A if use_full_5a else CALIB_A_3
        client = CachedGeminiClient(
            model=model, cache_name=_grid_cache_name(model, thinking_level, mc_round)
        )
        probs, ok_n, tot_n = _query_f12_slice(
            client=client,
            menu_cost_usd=mc_round,
            f12_val=3.36,
            a_grid=a_grid,
            gap_grid=MASTER_GAP_GRID,
            reps=reps,
            thinking_level=thinking_level,
            workers=workers,
            progress_label=f"Calib-${int(mc_round)}-{'5a' if use_full_5a else '3a'}",
        )
        mom = _eval_steady_slice_moments(probs, a_grid, MASTER_GAP_GRID, p_ref, ref_G)
        total_api_calls += client.stats["api_calls"]
        total_errors += client.stats["errors"]
        total_cost_usd += client.stats["est_cost_usd"]
        rec = {
            "menu_cost_usd": mc_round,
            "grid_a_points": int(len(a_grid)),
            "ok_rate": round(ok_n / max(1, tot_n), 4),
            "moments": mom,
            "api_stats": dict(client.stats),
        }
        trials.append(rec)
        print(
            f"  [Trial ${mc_round:,.0f} ({len(a_grid)}a)] freq={mom['freq_monthly_pct']:.2f}%, "
            f"|dp|={mom['mean_abs_dp_pct']:.2f}%, Kurt={mom['kurtosis_all2016']:.2f}, "
            f"sL={mom['sL']}, sU={mom['sU']} | calls={client.stats['api_calls']}, "
            f"hits={client.stats['cache_hits']}, cost=${client.stats['est_cost_usd']:.3f}",
            flush=True,
        )
        return rec

    # Known lower anchor from PAV-verified $8,000 (9.32% > 8.70%)
    mc_lo, f_lo = 8000.0, 9.32

    # Step 1: Bracket upper bound right around [$8,000, $11,500] on 3a x 13gap grid
    mc_hi = 11500.0
    r_hi = _eval_mc(mc_hi, use_full_5a=False)
    f_hi = float(r_hi["moments"]["freq_monthly_pct"])
    if f_hi > target_freq_pct:
        mc_lo, f_lo = mc_hi, f_hi
        mc_hi = 14500.0
        r_hi = _eval_mc(mc_hi, use_full_5a=False)
        f_hi = float(r_hi["moments"]["freq_monthly_pct"])
    if f_hi > target_freq_pct:
        mc_lo, f_lo = mc_hi, f_hi
        mc_hi = 18000.0
        r_hi = _eval_mc(mc_hi, use_full_5a=False)
        f_hi = float(r_hi["moments"]["freq_monthly_pct"])

    if f_hi > target_freq_pct + 0.70:
        raise RuntimeError(
            f"Calibration trigger: freq at ${mc_hi:,.0f} is still {f_hi:.2f}% (> {target_freq_pct + 0.70:.2f}%). Re-plan required."
        )

    # Step 2: Up to 2 coarse bisection/secant steps on 3a until within ±0.45% of target
    best_mc = mc_hi
    best_f = f_hi
    if abs(f_hi - target_freq_pct) > 0.45:
        for _ in range(2):
            if abs(f_lo - f_hi) > 0.2:
                w = (f_lo - target_freq_pct) / (f_lo - f_hi)
                w = float(np.clip(w, 0.25, 0.75))
            else:
                w = 0.5
            mc_mid = float(round((mc_lo + w * (mc_hi - mc_lo)) / 100.0) * 100.0)
            if mc_mid <= mc_lo + 100.0 or mc_mid >= mc_hi - 100.0:
                mc_mid = float(round(0.5 * (mc_lo + mc_hi) / 100.0) * 100.0)
            if any(abs(t["menu_cost_usd"] - mc_mid) < 1.0 for t in trials):
                break
            r_mid = _eval_mc(mc_mid, use_full_5a=False)
            f_mid = float(r_mid["moments"]["freq_monthly_pct"])
            if abs(f_mid - target_freq_pct) < abs(best_f - target_freq_pct):
                best_mc, best_f = mc_mid, f_mid
            if f_mid > target_freq_pct:
                mc_lo, f_lo = mc_mid, f_mid
            else:
                mc_hi, f_hi = mc_mid, f_mid
            if abs(f_mid - target_freq_pct) <= 0.40 or (mc_hi - mc_lo) <= 400.0:
                break

    # Step 3: Exact full 5a verification on best candidate (3a points already cached -> only 52 new calls!)
    r_5a = _eval_mc(best_mc, use_full_5a=True)
    f_5a = float(r_5a["moments"]["freq_monthly_pct"])
    winner = r_5a

    # Step 4: If full 5a sits outside [target - tol, target + tol], do up to 2 full-5a refinements
    for _ in range(2):
        if abs(f_5a - target_freq_pct) <= tol_pct:
            break
        if f_5a > target_freq_pct:
            mc_lo, f_lo = winner["menu_cost_usd"], f_5a
            mc_next = float(round(0.5 * (mc_lo + max(mc_hi, mc_lo + 1500.0)) / 100.0) * 100.0)
        else:
            mc_hi, f_hi = winner["menu_cost_usd"], f_5a
            mc_next = float(round(0.5 * (min(mc_lo, mc_hi - 1500.0) + mc_hi) / 100.0) * 100.0)
        mc_next = float(np.clip(mc_next, 8000.0, 24000.0))
        if any(abs(t["menu_cost_usd"] - mc_next) < 1.0 and t["grid_a_points"] == 5 for t in trials):
            break
        r_ref = _eval_mc(mc_next, use_full_5a=True)
        f_ref = float(r_ref["moments"]["freq_monthly_pct"])
        if abs(f_ref - target_freq_pct) < abs(f_5a - target_freq_pct):
            winner = r_ref
            f_5a = f_ref

    in_band = abs(float(winner["moments"]["freq_monthly_pct"]) - target_freq_pct) <= tol_pct
    out = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": model,
            "thinking_level": thinking_level,
            "target_freq_pct": target_freq_pct,
            "tol_pct": tol_pct,
            "total_api_calls": total_api_calls,
            "total_errors": total_errors,
            "total_est_cost_usd": round(total_cost_usd, 4),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "menu_cost_usd_star": float(winner["menu_cost_usd"]),
        "psi_rev_star": round(float(winner["menu_cost_usd"]) / 100_000.0, 6),
        "verified_5a_moments": winner["moments"],
        "in_target_band": bool(in_band),
        "trials": trials,
    }
    CALIB_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n[calibrate DONE] menu_cost_usd* = ${out['menu_cost_usd_star']:,.0f} "
        f"(psi_rev*={out['psi_rev_star']:.5f}) | 5a freq={winner['moments']['freq_monthly_pct']:.2f}% "
        f"(in_band={in_band}) | total_calls={total_api_calls}, errors={total_errors}, "
        f"cost=${total_cost_usd:.4f} -> {CALIB_PATH}",
        flush=True,
    )
    return out


# =============================================================================
# Mode 3: 冻结 menu_cost_usd* 跑全量二维 GE + C1 + Mod B + 政策反事实 (--mode full-2d)
# =============================================================================


def _load_calibrated_mc(override_mc: Optional[float] = None) -> float:
    if override_mc is not None:
        return float(override_mc)
    return float(DEFAULT_MENU_COST_USD)


def run_full_2d(
    model: str = "deepseek-v4-pro",
    thinking_level: str = "MEDIUM",
    menu_cost_usd: Optional[float] = None,
    reps_grid: int = 2,
    reps_probe: int = 3,
    workers: int = 16,
    n_rp_hist: int = 321,
    neutral_acct: bool = False,
) -> Dict[str, Any]:
    _assert_clean_prompts()
    t0 = time.perf_counter()
    mc_star = _load_calibrated_mc(menu_cost_usd)
    gap_grid = _gap_grid_for_mc(mc_star)
    betac_gaps = _betac_gaps_for_mc(mc_star)
    out_path = _full_2d_path_for_mc(mc_star, neutral_acct=neutral_acct)
    probe_cache = _probe_cache_name(model, thinking_level, mc_star, neutral_acct=neutral_acct)
    grid_cache = _grid_cache_name(model, thinking_level, mc_star, neutral_acct=neutral_acct)
    print(
        f"=== [full-2d] 冻结 menu_cost=${mc_star:,.0f} ({len(gap_grid)}gap, tl={thinking_level}, neutral_acct={neutral_acct}) "
        f"运行全量清洗版 C1 / Mod B / 2D GE / 政策反事实 ===",
        flush=True,
    )

    re_sol, re_disc_ev = load_ge_v3_solution("re")
    p_ref = re_sol.sol.params
    ss = re_sol.sol.ss
    kal = solve_public_kalman(p_ref)
    ref_G = (re_sol.sol.G_surf, re_sol.sol.z_grid, re_sol.sol.rad_grid)

    # ---------- Part A: Clean C1 (8 scenarios x reps=3) & Clean Fixed-Exp Mod B (4 x 3 x reps=3) ----------
    probe_client = CachedGeminiClient(
        model=model,
        cache_name=probe_cache,
    )
    sys_full = build_system_prompt(mc_star, "regular", "full", "asc", include_asymmetry_hint=False)
    sys_fix = build_system_prompt(mc_star, "regular", "fixed_expectation", "asc", include_asymmetry_hint=False)

    probe_reqs: List[LLMRequest] = []
    for sc_name, hist in C1_HISTORIES.items():
        snap = FirmFinancialSnapshot(
            rp_cur=0.0, a_cur=0.0, c_dev=0.0, y_scale=1.0, mc_macro_ratio=1.0,
            menu_cost_usd=mc_star, history_pi_monthly_pct=hist,
        )
        up = build_user_prompt(
            snap, mode="full", template="A", include_profit_hint=False, include_3m_avg=False, neutral_acct=neutral_acct
        )
        for r in range(reps_probe):
            probe_reqs.append(LLMRequest(f"C1_{sc_name}", sys_full, up, rep_idx=r, thinking_level=thinking_level))

    for w in (10.0, -10.0, 5.0, -5.0):
        for rp0 in (-0.02, 0.00, 0.02):
            snap = FirmFinancialSnapshot(
                rp_cur=rp0, a_cur=0.0, c_dev=0.0, y_scale=1.0, mc_macro_ratio=1.0,
                menu_cost_usd=mc_star, cost_wedge_pct=w, fixed_expected_inflation_12m_pct=3.36,
            )
            up = build_user_prompt(
                snap, mode="fixed_expectation", template="A", include_profit_hint=False, neutral_acct=neutral_acct
            )
            for r in range(reps_probe):
                probe_reqs.append(LLMRequest(f"B_w{w:+.0f}_rp{rp0:+.2f}", sys_fix, up, rep_idx=r, thinking_level=thinking_level))

    def _val_probe(obj: Dict[str, Any]) -> bool:
        return validate_full_response(obj) if "expected_inflation_12m_pct" in obj else validate_fixed_exp_response(obj)

    probe_res = probe_client.run_batch(probe_reqs, validator=_val_probe, max_workers=workers, progress_label="CleanC1+ModB")
    p_by_id: Dict[str, List[Dict[str, Any]]] = {}
    for rec in probe_res:
        p_by_id.setdefault(rec["task_id"], []).append(rec)

    base_f12 = float(
        np.mean([float(r["parsed"]["expected_inflation_12m_pct"]) for r in p_by_id["C1_base_flat"] if r.get("ok")])
    )
    c1_rows = []
    ratios_all = []
    rmap: Dict[str, float] = {}
    for sc_name, hist in C1_HISTORIES.items():
        zh = p_ref.mu
        for pi_m in hist:
            zp = (1.0 - p_ref.rho_z) * p_ref.mu + p_ref.rho_z * zh
            zh = zp + kal.K_S * (pi_m / 100.0 - zp)
        re_f12 = float(forecast_12m_behavioral(np.array([zh]), p_ref, m_cog=1.0)[0]) * 100.0
        oks = [r["parsed"] for r in p_by_id[f"C1_{sc_name}"] if r.get("ok")]
        ai_f12 = float(np.mean([float(x["expected_inflation_12m_pct"]) for x in oks]))
        re_rev = re_f12 - 1200.0 * p_ref.mu
        ai_rev = ai_f12 - base_f12
        rat = ai_rev / re_rev if abs(re_rev) > 0.05 else float("nan")
        if math.isfinite(rat):
            ratios_all.append(rat)
            rmap[sc_name] = rat
        c1_rows.append({
            "scenario": sc_name,
            "re_f12": round(re_f12, 3),
            "ai_f12": round(ai_f12, 3),
            "ratio": round(rat, 3) if math.isfinite(rat) else None,
        })

    slope_1m = float(np.mean([rmap[k] for k in ("one_shock_+0.6", "one_shock_+1.2", "one_shock_-0.6") if k in rmap]))
    slope_up = float(np.mean([rmap[k] for k in ("two_shocks_+0.6", "three_shocks_+0.6", "three_shocks_+1.0") if k in rmap]))
    slope_dn = float(rmap.get("two_shocks_-0.6", slope_1m))
    lin_slope = float(np.mean(ratios_all))

    pt_b: Dict[str, float] = {}
    for w in (10.0, -10.0, 5.0, -5.0):
        dps = []
        for rp0 in (-0.02, 0.00, 0.02):
            oks = [r["parsed"] for r in p_by_id[f"B_w{w:+.0f}_rp{rp0:+.2f}"] if r.get("ok")]
            dps.extend([float(x["price_change_pct"]) for x in oks])
        pt_b[f"{w:+.0f}%"] = float(np.mean(dps)) / w
    mod_b_clean = {
        "pt_pct": {k: round(v * 100.0, 2) for k, v in pt_b.items()},
        "asym_10pct": round(pt_b["+10%"] / max(pt_b["-10%"], 1e-6), 3),
        "asym_5pct": round(pt_b["+5%"] / max(pt_b["-5%"], 1e-6), 3),
    }
    print(
        f"  [Clean C1] base={base_f12:.2f}% | 1m={slope_1m:.2f}x, up_run={slope_up:.2f}x, dn_run={slope_dn:.2f}x, "
        f"mean={lin_slope:.2f}x | Mod B PE clean ±5%={mod_b_clean['asym_5pct']:.2f}x, ±10%={mod_b_clean['asym_10pct']:.2f}x",
        flush=True,
    )

    # ---------- Part B: Full 5 f12 x 5 a x len(gap_grid) + 18 beta_c grid (single flat high-concurrency batch!) ----------
    grid_client = CachedGeminiClient(
        model=model, cache_name=grid_cache
    )
    menu_list = list(DISCRETE_MENU_PCT)
    all_grid_reqs: List[LLMRequest] = []
    for f12 in GRID2D_F12:
        for a_val in GRID2D_A:
            for gap_val in gap_grid:
                snap = FirmFinancialSnapshot(
                    rp_cur=float(gap_val) - float(a_val),
                    a_cur=float(a_val),
                    c_dev=0.0,
                    y_scale=1.0,
                    mc_macro_ratio=1.0,
                    menu_cost_usd=mc_star,
                    fixed_expected_inflation_12m_pct=float(f12),
                )
                up = build_user_prompt(
                    snap,
                    mode="fixed_expectation",
                    template="A",
                    include_profit_hint=False,
                    include_3m_avg=False,
                    neutral_acct=neutral_acct,
                )
                cid = f"G2_f{float(f12):.2f}_a{float(a_val):+.3f}_g{float(gap_val):+.3f}"
                for r in range(reps_grid):
                    all_grid_reqs.append(LLMRequest(cid, sys_fix, up, rep_idx=r, thinking_level=thinking_level))

    # Append 18 beta_c points (dc = -0.02, +0.02 x 9 gap x reps_grid) into the SAME flat batch (zero straggler barriers!)
    Y_ss_arr, mc_ss_arr, _ = macro_aggregates_from_c(np.array([ss.log_C_ss]), p_ref, ss)
    y_ss_val, mc_ss_val = float(Y_ss_arr[0]), float(mc_ss_arr[0])
    for dc in (-0.02, 0.02):
        Y_arr, mc_arr, _ = macro_aggregates_from_c(np.array([ss.log_C_ss + dc]), p_ref, ss)
        y_sc, mc_rat = float(Y_arr[0] / y_ss_val), float(mc_arr[0] / mc_ss_val)
        for gap_val in betac_gaps:
            snap = FirmFinancialSnapshot(
                rp_cur=float(gap_val), a_cur=0.0, c_dev=dc, y_scale=y_sc, mc_macro_ratio=mc_rat,
                menu_cost_usd=mc_star, fixed_expected_inflation_12m_pct=3.36,
            )
            up = build_user_prompt(
                snap, mode="fixed_expectation", template="A", include_profit_hint=False, neutral_acct=neutral_acct
            )
            cid = f"BC_dc{dc:+.2f}_g{gap_val:+.3f}"
            for r in range(reps_grid):
                all_grid_reqs.append(LLMRequest(cid, sys_fix, up, rep_idx=r, thinking_level=thinking_level))

    all_grid_recs = grid_client.run_batch(
        all_grid_reqs,
        validator=validate_fixed_exp_response,
        max_workers=workers,
        progress_label=f"Grid2D+BetaC-Flat(w={workers})",
    )
    g_by_id: Dict[str, List[Dict[str, Any]]] = {}
    for rec in all_grid_recs:
        g_by_id.setdefault(rec["task_id"], []).append(rec)

    probs = np.zeros((len(GRID2D_F12), len(GRID2D_A), len(gap_grid), len(menu_list)), dtype=np.float64)
    grid_ok = 0
    grid_tot = 0
    for jf, f12 in enumerate(GRID2D_F12):
        for ja, a_val in enumerate(GRID2D_A):
            for jg, gap_val in enumerate(gap_grid):
                cid = f"G2_f{float(f12):.2f}_a{float(a_val):+.3f}_g{float(gap_val):+.3f}"
                oks = [r for r in g_by_id.get(cid, []) if r.get("ok") and r.get("parsed")]
                grid_ok += len(oks)
                grid_tot += reps_grid
                if oks:
                    for r in oks:
                        dp = int(round(float(r["parsed"]["price_change_pct"])))
                        probs[jf, ja, jg, menu_list.index(dp)] += 1.0
                    probs[jf, ja, jg] /= len(oks)
                else:
                    probs[jf, ja, jg, menu_list.index(0)] = 1.0

    bc_probs = np.zeros((2, 1, len(betac_gaps), len(menu_list)), dtype=np.float64)
    for jdc, dc in enumerate((-0.02, 0.02)):
        for jg, gap_val in enumerate(betac_gaps):
            cid = f"BC_dc{dc:+.2f}_g{gap_val:+.3f}"
            oks = [r for r in g_by_id.get(cid, []) if r.get("ok") and r.get("parsed")]
            grid_ok += len(oks)
            grid_tot += reps_grid
            if oks:
                for r in oks:
                    dp = int(round(float(r["parsed"]["price_change_pct"])))
                    bc_probs[jdc, 0, jg, menu_list.index(dp)] += 1.0
                bc_probs[jdc, 0, jg] /= len(oks)
            else:
                bc_probs[jdc, 0, jg, menu_list.index(0)] = 1.0

    bc_sL, bc_sU, _, _, bc_gu, _ = _extract_ss_params_monotone(betac_gaps, bc_probs)
    raw_bc = float(np.mean([
        float(bc_sL[1, 0] - bc_sL[0, 0]) / 0.04,
        float(bc_sU[1, 0] - bc_sU[0, 0]) / 0.04,
        float(bc_gu[1, 0] - bc_gu[0, 0]) / 0.04,
    ]))
    floor_bc = 1.0 - p_ref.sm
    beta_c_used = float(np.clip(raw_bc, floor_bc, 0.70)) if math.isfinite(raw_bc) else floor_bc

    p_mc = model_c_rho099_params(psi_rev=mc_star / 100_000.0)
    ss_mc = compute_steady_state(p_mc)
    exp_nonlin = NonlinearC1Exp(p_ref, slope_1m=slope_1m, slope_up_run=slope_up, slope_dn_run=slope_dn, f12_base_pct=base_f12)
    exp_lin = LinearExtrapolationExp(p_ref, extrap_slope=lin_slope, f12_base_pct=base_f12)
    ss_mono = _extract_ss_params_monotone(gap_grid, probs)

    pol_nl = StochasticGrid2DPolicy(
        name=f"DeepSeek-Clean-{int(mc_star)}",
        f12_grid=GRID2D_F12, a_grid=GRID2D_A, gap_grid=gap_grid, probs=probs,
        params=p_mc, ss=ss_mc, exp_model=exp_nonlin, beta_c=beta_c_used,
        exact_ss_params=ss_mono,
    )
    pol_lin = StochasticGrid2DPolicy(
        name=f"DeepSeek-Clean-Lin-{int(mc_star)}",
        f12_grid=GRID2D_F12, a_grid=GRID2D_A, gap_grid=gap_grid, probs=probs,
        params=p_mc, ss=ss_mc, exp_model=exp_lin, beta_c=beta_c_used,
        exact_ss_params=ss_mono,
    )

    ev_nl = evaluate_grid2d_battery(pol_nl, p_ref, ref_G, T_steady=600, burn=120, n_rp_hist=n_rp_hist)
    ev_lin = evaluate_grid2d_battery(pol_lin, p_ref, ref_G, T_steady=600, burn=120, n_rp_hist=n_rp_hist)
    policy_cf_nl = _eval_policy_counterfactuals_on_2d(pol_nl, p_ref, ref_G, n_rp_hist=n_rp_hist)

    re_grid_2d = build_re_grid_2d_policy(re_sol, re_disc_ev, gap_grid=gap_grid)
    ev_re_2d = evaluate_grid2d_battery(re_grid_2d, p_ref, ref_G, T_steady=600, burn=120, n_rp_hist=n_rp_hist)

    st, irf, cc, dis = ev_nl["steady"], ev_nl["monetary_irf"], ev_nl["common_cost"], ev_nl["disinflation_6pp"]
    print(
        f"\n[full-2d DONE @ ${mc_star:,.0f}] freq={st['freq_monthly_pct']:.2f}%, |dp|={st['mean_abs_dp_pct']:.2f}%, "
        f"up={st['frac_up_pct']:.1f}%, Kurt={st['kurtosis_all2016']:.2f}, V(C)={st['var_c_x1e4']:.4f} | "
        f"IRF(36m/60m/HL)={irf['cum_mult_36m']:.3f}/{irf['cum_mult_60m']:.3f}/{irf['half_life_months']:.2f}m | "
        f"±5%={cc['asym_5pct_h0']:.2f}x, ±10%={cc['asym_10pct_h0']:.2f}x | "
        f"Disinf(drop/SR60)={dis['peak_to_trough_drop_pp']:.3f}/{dis['sr_T60']:.3f}",
        flush=True,
    )

    probe_cache_audit = _audit_cache_jsonl(probe_cache, model)
    grid_cache_audit = _audit_cache_jsonl(grid_cache, model)
    out = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": model,
            "thinking_level": thinking_level,
            "menu_cost_usd": mc_star,
            "psi_rev": round(mc_star / 100_000.0, 6),
            "gap_grid_len": int(len(gap_grid)),
            "grid_ok_rate": round(grid_ok / max(1, grid_tot), 4),
            "probe_api_stats": probe_client.stats,
            "grid_api_stats": grid_client.stats,
            "probe_cache_audit": probe_cache_audit,
            "grid_cache_audit": grid_cache_audit,
            "total_api_calls": probe_client.stats["api_calls"] + grid_client.stats["api_calls"],
            "total_errors": probe_client.stats["errors"] + grid_client.stats["errors"],
            "total_est_cost_usd": round(probe_client.stats["est_cost_usd"] + grid_client.stats["est_cost_usd"], 4),
            "cache_total_est_cost_usd": round(probe_cache_audit["est_cost_usd"] + grid_cache_audit["est_cost_usd"], 4),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "c1_clean": {
            "base_flat_f12": round(base_f12, 3),
            "slope_1m": round(slope_1m, 3),
            "slope_up_run": round(slope_up, 3),
            "slope_dn_run": round(slope_dn, 3),
            "linear_slope": round(lin_slope, 3),
            "rows": c1_rows,
        },
        "mod_b_pe_clean": mod_b_clean,
        "beta_c_detail": {
            "sL_lo": round(float(bc_sL[0, 0]), 4), "sL_hi": round(float(bc_sL[1, 0]), 4),
            "sU_lo": round(float(bc_sU[0, 0]), 4), "sU_hi": round(float(bc_sU[1, 0]), 4),
            "gu_lo": round(float(bc_gu[0, 0]), 4), "gu_hi": round(float(bc_gu[1, 0]), 4),
            "raw_slope": round(raw_bc, 4),
            "used_beta_c": round(beta_c_used, 4),
        },
        "ss_summary_at_336": {
            "s_L": [round(float(x), 4) for x in pol_nl.s_L[2]],
            "s_U": [round(float(x), 4) for x in pol_nl.s_U[2]],
            "g_up": [round(float(x), 4) for x in pol_nl.g_up[2]],
            "g_dn": [round(float(x), 4) for x in pol_nl.g_dn[2]],
        },
        "ss_summary_all_f12": {
            f"{float(f12):.2f}": {
                "s_L_a0": round(float(pol_nl.s_L[jf, 2]), 4),
                "s_U_a0": round(float(pol_nl.s_U[jf, 2]), 4),
                "g_up_a0": round(float(pol_nl.g_up[jf, 2]), 4),
                "g_dn_a0": round(float(pol_nl.g_dn[jf, 2]), 4),
            }
            for jf, f12 in enumerate(GRID2D_F12)
        },
        "re_grid_2d": ev_re_2d,
        "llm_2d_nonlinear_c1": ev_nl,
        "llm_2d_linear_c1": ev_lin,
        "policy_counterfactuals_2d": policy_cf_nl,
    }
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path}", flush=True)
    return out


# =============================================================================
# Mode 4: Model D (rho099 严格固定目标 + 滚动窗口对照) + 干净版 CGK (2018) RCT
# =============================================================================


def _validate_model_d_2h_response(obj: Dict[str, Any]) -> bool:
    try:
        f1 = float(obj["expected_inflation_12m_pct"])
        f2 = float(obj["expected_inflation_m4_to_m15_pct"])
        if not (-20.0 <= f1 <= 60.0 and -20.0 <= f2 <= 60.0):
            return False
        bins = obj["inflation_probs_7bins"]
        if not isinstance(bins, list) or len(bins) != 7:
            return False
        bvals = [float(x) for x in bins]
        if any(x < -1e-6 for x in bvals) or not (95.0 <= sum(bvals) <= 105.0):
            return False
        adj = int(obj["adjust_price"])
        dp = int(round(float(obj["price_change_pct"])))
        if adj not in (0, 1) or dp not in DISCRETE_MENU_PCT:
            return False
        if (adj == 0 and dp != 0) or (adj == 1 and dp == 0):
            return False
        return True
    except Exception:
        return False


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


def _eval_model_d_panel(
    f12_mat: np.ndarray,
    fm4_15_mat: np.ndarray,
    realized_q: np.ndarray,
) -> Dict[str, Any]:
    """同时计算严格固定目标 (CG 2015 / BGMS 2020) 与滚动窗口对照的群体与个体斜率及标准误。"""
    real_t = realized_q[1:]  # (n_q - 1,)
    f_cur = f12_mat[1:]      # (n_q - 1, n_firms)
    f_lag_fixed = fm4_15_mat[:-1]
    f_lag_roll = f12_mat[:-1]

    def _block(f_lag: np.ndarray) -> Dict[str, float]:
        f_bar_cur = np.mean(f_cur, axis=1)
        f_bar_lag = np.mean(f_lag, axis=1)
        b_cg, se_cg = _ols_slope_se(f_bar_cur - f_bar_lag, real_t - f_bar_cur)

        err_ind = real_t[:, None] - f_cur
        rev_ind = f_cur - f_lag
        b_pool, se_pool = _ols_slope_se(rev_ind.ravel(), err_ind.ravel())

        err_dm = err_ind - np.mean(err_ind, axis=0, keepdims=True)
        rev_dm = rev_ind - np.mean(rev_ind, axis=0, keepdims=True)
        b_fe, se_fe = _ols_slope_se(rev_dm.ravel(), err_dm.ravel())
        return {
            "beta_cg": round(b_cg, 4),
            "beta_cg_se": round(se_cg, 4),
            "beta_ind_pooled": round(b_pool, 4),
            "beta_ind_pooled_se": round(se_pool, 4),
            "beta_ind_fe": round(b_fe, 4),
            "beta_ind_fe_se": round(se_fe, 4),
        }

    f_bar = np.mean(f_cur, axis=1)
    return {
        "fixed_target": _block(f_lag_fixed),
        "rolling_window": _block(f_lag_roll),
        "cross_firm_sd_pp": round(float(np.mean(np.std(f12_mat, axis=1, ddof=1))), 4),
        "consensus_rmse_pp": round(float(math.sqrt(np.mean((real_t - f_bar) ** 2))), 4),
        "mean_f12_pct": round(float(np.mean(f12_mat)), 4),
        "mean_fm4_15_pct": round(float(np.mean(fm4_15_mat)), 4),
    }


def run_model_d_cgk(
    model: str = "deepseek-v4-pro",
    thinking_level: str = "MEDIUM",
    n_quarters: int = 32,
    n_firms: int = 8,
    hist_window: int = 12,
    workers: int = 16,
) -> Dict[str, Any]:
    _assert_clean_prompts()
    t0 = time.perf_counter()
    print(
        f"=== [model-d-cgk] Model D rho099 严格固定目标 ({n_quarters}q x {n_firms}f) + 干净版 CGK (2018) ===",
        flush=True,
    )

    # Exact Model D rho099 parameters matching behavioral_ge_solver.py::model_d_rho099_matched
    p_d = InfoMicroParams(
        pi_bar=0.0028,
        rho_z=MODEL_C_RHO099_RHO_Z,
        sigma_u=MODEL_C_RHO099_SIGMA_U,
        sigma_eta=MODEL_C_RHO099_SIGMA_ETA,
        sigma_eps=0.0038,
    )
    kal_d = solve_dual_kalman(p_d)
    assert abs(kal_d.K_pi - 0.0251) < 0.0005 and abs(kal_d.K_s - 0.0626) < 0.0005, (
        f"Unexpected Model D rho099 Kalman gains: K_pi={kal_d.K_pi}, K_s={kal_d.K_s}"
    )
    print(f"  [Model D rho099 Kalman] K_pi={kal_d.K_pi:.4f}, K_s={kal_d.K_s:.4f}", flush=True)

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

    # Exact paired pure-theory benchmarks on this IDENTICAL (z_d, pi_d, s_d) draw
    paired_theory: Dict[str, Any] = {}
    for pname, th_d, m_c in (
        ("re", 0.0, 1.0),
        ("diag_05", DEFAULT_THETA_DIAG, 1.0),
        ("cog_085", 0.0, DEFAULT_M_COG_MONTHLY),
        ("diag_cog_05_085", 0.5, DEFAULT_M_COG_MONTHLY),
        ("diag_cog_10_085", 1.0, DEFAULT_M_COG_MONTHLY),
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
        fm4_15_all = (12.0 * p_d.pi_bar + (rho_eff ** 3) * mult12 * (z_act - p_d.pi_bar)) * 100.0
        paired_theory[pname] = _eval_model_d_panel(f12_all[q_times], fm4_15_all[q_times], realized_q)
        ft = paired_theory[pname]["fixed_target"]
        print(
            f"  [Paired {pname:15s}] fixed: beta_CG={ft['beta_cg']:+.3f} (SE {ft['beta_cg_se']:.3f}), "
            f"beta_ind_FE={ft['beta_ind_fe']:+.3f} (SE {ft['beta_ind_fe_se']:.3f})",
            flush=True,
        )

    # Build clean rho099 dual-signal System Prompt (zero SNR ratio, zero editorial hint, 2-horizon JSON)
    sys_full_clean = build_system_prompt(2117.0, "regular", "full", "asc", include_asymmetry_hint=False)
    env_marker = "# Economy-wide inflation environment"
    act_marker = "# Available pricing actions"
    out_marker = "# Output format (JSON only, no other text)"
    pre_env = sys_full_clean.split(env_marker, 1)[0]
    mid_act = act_marker + sys_full_clean.split(act_marker, 1)[1].split(out_marker, 1)[0]
    model_d_env = (
        "# Economy-wide inflation environment and private industry signal\n\n"
        "Over the long run, economy-wide inflation averages 3.36% per year (0.28% per month). "
        "Actual monthly economy-wide inflation equals an unobserved persistent underlying trend plus an independent temporary monthly noise shock:\n"
        "- Underlying trend: The hidden trend is very persistent (about 99% of any deviation from 3.36% per year carries over from one month to the next), "
        "and moves gradually. In any single month, a new trend shock shifts the underlying monthly trend rate by about ±0.032 percentage points "
        "(roughly ±0.39 percentage points annualized); cumulated over a full 12-month year, the underlying annualized trend shifts by less than "
        "1.3 percentage points about two-thirds of the time and less than 2.5 percentage points about 19 times out of 20. "
        "Across decades, the underlying annualized trend stays within roughly 0.6% to 6.1% about two-thirds of the time.\n"
        "- Public inflation noise: On top of that slow-moving trend, each monthly economy-wide inflation reading adds an independent temporary fluctuation "
        "with a typical size of ±0.60 percentage points in that month (about two in three are within ±0.60 percentage points and 19 in 20 are within ±1.20 percentage points).\n"
        "- Private industry signal: In addition to economy-wide inflation, your firm observes a private monthly industry cost-pressure signal reflecting "
        "the same hidden underlying trend plus an independent firm-level temporary noise shock with a typical size of ±0.38 percentage points per month "
        "(about two in three are within ±0.38 percentage points and 19 in 20 are within ±0.76 percentage points).\n"
        "- You do not observe the hidden underlying trend directly; you only observe recent monthly public inflation readings and your firm's private monthly signals.\n\n"
    )
    out_spec_2h = (
        "# Output format (JSON only, no other text)\n\n"
        "Return ONLY a single JSON object with these exact five keys:\n"
        "{\n"
        '  "expected_inflation_12m_pct": <number, your point forecast of cumulative economy-wide inflation over the next 12 months (Months +1 through +12), in percentage points, e.g. 3.4>,\n'
        '  "expected_inflation_m4_to_m15_pct": <number, your point forecast of cumulative economy-wide inflation over the 12-month window starting 3 months from now (Months +4 through +15), in percentage points, e.g. 3.4>,\n'
        '  "inflation_probs_7bins": [<7 non-negative numbers summing to 100, giving your subjective percent probabilities that 12-month inflation (Months +1 through +12) falls in: <0%, 0% to 2%, 2% to 4%, 4% to 6%, 6% to 8%, 8% to 12%, >12%>],\n'
        '  "adjust_price": <0 or 1>,\n'
        '  "price_change_pct": <exact integer from the allowed 11-option menu above; must be 0 if adjust_price is 0 and non-zero if adjust_price is 1>\n'
        "}"
    )
    sys_model_d = pre_env + model_d_env + mid_act + out_spec_2h
    assert "90%" not in sys_model_d and "0.35" not in sys_model_d and "18 to 19" not in sys_model_d
    assert "mostly temporary noise" not in sys_model_d

    client = CachedGeminiClient(
        model=model,
        cache_name=f"master_model_d_cgk_{_model_tag(model, thinking_level)}",
    )

    # Part A requests: 32 quarters x 8 firms = 256
    md_reqs: List[LLMRequest] = []
    for iq, t_idx in enumerate(q_times):
        pi_win = [round(float(pi_d[t_idx - hist_window + 1 + j]) * 100.0, 2) for j in range(hist_window)]
        for fi in range(n_firms):
            s_win = [round(float(s_d[t_idx - hist_window + 1 + j, fi]) * 100.0, 2) for j in range(hist_window)]
            priv_lines = "\n".join(
                f"  - Month t-{hist_window - 1 - j:02d}" + (" (this month)" if j == hist_window - 1 else "")
                + f": economy-wide inflation {pi_win[j]:+.2f}% (ann. {pi_win[j]*12:+.1f}%), "
                f"your firm's private industry signal {s_win[j]:+.2f}% (ann. {s_win[j]*12:+.1f}%)"
                for j in range(hist_window)
            )
            up_d = (
                "This month's operating report for your firm:\n\n"
                "Your current posted price is $100.00 (economy average $100.00), unit cost $75.00, "
                "economy-wide real demand +0.0% vs normal, fixed repricing fee $2,117.\n\n"
                f"Recent monthly data observed by your firm (last {hist_window} months, ending this month t-00):\n"
                f"{priv_lines}\n\n"
                "Known upcoming events: none.\n\n"
                "What are your economy-wide inflation point forecasts for Months +1 through +12 and for Months +4 through +15, "
                "your 7-bin probabilities for Months +1 through +12, and your pricing decision this month? Respond with ONLY the JSON object."
            )
            md_reqs.append(LLMRequest(f"MD_q{iq:02d}_f{fi}", sys_model_d, up_d, rep_idx=0, thinking_level=thinking_level))

    # Part B requests: Clean CGK (2018) RCT (12 dispersed priors x 3 arms x 2 reps = 72)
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
        "ctrl": "none.",
        "T_cb_target": (
            "Public information release (Central Bank): The central bank's official inflation target is 3.36% "
            "per year, and its professional staff forecast released today projects economy-wide inflation over "
            "the next 12 months to be 3.4%."
        ),
        "T_recent_cpi": (
            "Public information release (Statistical Agency): According to the official national statistics "
            "bureau report released today, actual economy-wide CPI inflation over the past 12 months was 3.4%."
        ),
    }
    cgk_reqs: List[LLMRequest] = []
    for pname, hist in prior_profiles:
        for arm, ev_s in cgk_arms.items():
            snap = FirmFinancialSnapshot(
                rp_cur=0.0, a_cur=0.0, c_dev=0.0, y_scale=1.0, mc_macro_ratio=1.0,
                menu_cost_usd=2117.0, history_pi_monthly_pct=hist, upcoming_event=ev_s,
            )
            up = build_user_prompt(snap, mode="full", template="A", include_profit_hint=False, include_3m_avg=False)
            for r in range(2):
                cgk_reqs.append(LLMRequest(f"CGK_{pname}_{arm}", sys_full_clean, up, rep_idx=r, thinking_level=thinking_level))

    md_recs = client.run_batch(md_reqs, validator=_validate_model_d_2h_response, max_workers=workers, progress_label="ModelD-rho099")
    cgk_recs = client.run_batch(cgk_reqs, validator=validate_full_response, max_workers=workers, progress_label="CGK-Clean")

    md_by_id = {r["task_id"]: r for r in md_recs}
    f12_llm = np.full((n_quarters, n_firms), 3.36, dtype=np.float64)
    fm4_15_llm = np.full((n_quarters, n_firms), 3.36, dtype=np.float64)
    ok_md = 0
    for iq in range(n_quarters):
        for fi in range(n_firms):
            rec = md_by_id.get(f"MD_q{iq:02d}_f{fi}")
            if rec and rec.get("ok") and rec.get("parsed"):
                ok_md += 1
                f12_llm[iq, fi] = float(rec["parsed"]["expected_inflation_12m_pct"])
                fm4_15_llm[iq, fi] = float(rec["parsed"]["expected_inflation_m4_to_m15_pct"])

    llm_md = _eval_model_d_panel(f12_llm, fm4_15_llm, realized_q)
    llm_md["ok_rate"] = round(ok_md / (n_quarters * n_firms), 4)

    cgk_by_id: Dict[str, List[Dict[str, Any]]] = {}
    for rec in cgk_recs:
        cgk_by_id.setdefault(rec["task_id"], []).append(rec)
    cgk_rows = []
    ok_cgk = 0
    for pname, _ in prior_profiles:
        c_oks = [r["parsed"] for r in cgk_by_id.get(f"CGK_{pname}_ctrl", []) if r.get("ok")]
        ok_cgk += len(c_oks)
        p_f12 = float(np.mean([float(x["expected_inflation_12m_pct"]) for x in c_oks])) if c_oks else 3.4
        row = {"profile": pname, "prior_f12": round(p_f12, 3)}
        for arm in ("T_cb_target", "T_recent_cpi"):
            t_oks = [r["parsed"] for r in cgk_by_id.get(f"CGK_{pname}_{arm}", []) if r.get("ok")]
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

    ft = llm_md["fixed_target"]
    rw = llm_md["rolling_window"]
    print(
        f"\n[model-d-cgk DONE] Model D (rho099, fixed-target): beta_CG={ft['beta_cg']:+.3f} (SE {ft['beta_cg_se']:.3f}), "
        f"beta_ind_FE={ft['beta_ind_fe']:+.3f} (SE {ft['beta_ind_fe_se']:.3f}) | "
        f"rolling: CG={rw['beta_cg']:+.3f}, ind_FE={rw['beta_ind_fe']:+.3f} | "
        f"CGK clean: w(CB)={cgk_weights['T_cb_target']['update_weight_w']:.3f}, w(CPI)={cgk_weights['T_recent_cpi']['update_weight_w']:.3f} | "
        f"cost=${client.stats['est_cost_usd']:.4f}",
        flush=True,
    )

    out = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": model,
            "thinking_level": thinking_level,
            "n_quarters": n_quarters,
            "n_firms": n_firms,
            "hist_window": hist_window,
            "dgp_rho099": {
                "pi_bar": p_d.pi_bar,
                "rho_z": p_d.rho_z,
                "sigma_u": p_d.sigma_u,
                "sigma_eta": p_d.sigma_eta,
                "sigma_eps": p_d.sigma_eps,
                "K_pi": round(kal_d.K_pi, 6),
                "K_s": round(kal_d.K_s, 6),
            },
            "api_stats": client.stats,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "paired_theory_same_draw": paired_theory,
        "deepseek_model_d_rho099": llm_md,
        "deepseek_cgk_2018_clean": {
            "ok_rate": round(ok_cgk / len(cgk_reqs), 4),
            "empirical_cgk_range": "0.35-0.55",
            "weights": cgk_weights,
            "rows": cgk_rows,
        },
    }
    MODEL_D_CGK_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {MODEL_D_CGK_PATH}", flush=True)
    return out


def _eval_model_d_multi_draw(
    draws: Sequence[Tuple[np.ndarray, np.ndarray, np.ndarray]],
) -> Dict[str, Any]:
    """跨多条独立宏观抽样计算严格固定目标与滚动窗口回归（绝不跨抽样边界做差分，FE 按 (draw, firm) 去均值）。"""
    def _block(use_fixed: bool) -> Dict[str, float]:
        cg_x, cg_y = [], []
        pool_x, pool_y = [], []
        fe_x, fe_y = [], []
        for f12_mat, fm4_15_mat, realized_q in draws:
            real_t = realized_q[1:]
            f_cur = f12_mat[1:]
            f_lag = fm4_15_mat[:-1] if use_fixed else f12_mat[:-1]

            f_bar_cur = np.mean(f_cur, axis=1)
            f_bar_lag = np.mean(f_lag, axis=1)
            cg_x.append(f_bar_cur - f_bar_lag)
            cg_y.append(real_t - f_bar_cur)

            err_ind = real_t[:, None] - f_cur
            rev_ind = f_cur - f_lag
            pool_x.append(rev_ind.ravel())
            pool_y.append(err_ind.ravel())

            err_dm = err_ind - np.mean(err_ind, axis=0, keepdims=True)
            rev_dm = rev_ind - np.mean(rev_ind, axis=0, keepdims=True)
            fe_x.append(rev_dm.ravel())
            fe_y.append(err_dm.ravel())

        b_cg, se_cg = _ols_slope_se(np.concatenate(cg_x), np.concatenate(cg_y))
        b_pool, se_pool = _ols_slope_se(np.concatenate(pool_x), np.concatenate(pool_y))
        b_fe, se_fe = _ols_slope_se(np.concatenate(fe_x), np.concatenate(fe_y))
        return {
            "n_cg_obs": int(sum(a.size for a in cg_x)),
            "n_ind_obs": int(sum(a.size for a in pool_x)),
            "beta_cg": round(b_cg, 4),
            "beta_cg_se": round(se_cg, 4),
            "beta_ind_pooled": round(b_pool, 4),
            "beta_ind_pooled_se": round(se_pool, 4),
            "beta_ind_fe": round(b_fe, 4),
            "beta_ind_fe_se": round(se_fe, 4),
        }

    all_sd = [float(np.mean(np.std(f12, axis=1, ddof=1))) for f12, _, _ in draws]
    all_sq = [((rq[1:] - np.mean(f12[1:], axis=1)) ** 2) for f12, _, rq in draws]
    all_f12 = np.concatenate([f12.ravel() for f12, _, _ in draws])
    all_fm4 = np.concatenate([fm4.ravel() for _, fm4, _ in draws])
    return {
        "n_draws": len(draws),
        "fixed_target": _block(True),
        "rolling_window": _block(False),
        "cross_firm_sd_pp": round(float(np.mean(all_sd)), 4),
        "consensus_rmse_pp": round(float(math.sqrt(np.mean(np.concatenate(all_sq)))), 4),
        "mean_f12_pct": round(float(np.mean(all_f12)), 4),
        "mean_fm4_15_pct": round(float(np.mean(all_fm4)), 4),
    }


def _build_model_d_system_prompt() -> str:
    sys_full_clean = build_system_prompt(2117.0, "regular", "full", "asc", include_asymmetry_hint=False)
    env_marker = "# Economy-wide inflation environment"
    act_marker = "# Available pricing actions"
    out_marker = "# Output format (JSON only, no other text)"
    pre_env = sys_full_clean.split(env_marker, 1)[0]
    mid_act = act_marker + sys_full_clean.split(act_marker, 1)[1].split(out_marker, 1)[0]
    model_d_env = (
        "# Economy-wide inflation environment and private industry signal\n\n"
        "Over the long run, economy-wide inflation averages 3.36% per year (0.28% per month). "
        "Actual monthly economy-wide inflation equals an unobserved persistent underlying trend plus an independent temporary monthly noise shock:\n"
        "- Underlying trend: The hidden trend is very persistent (about 99% of any deviation from 3.36% per year carries over from one month to the next), "
        "and moves gradually. In any single month, a new trend shock shifts the underlying monthly trend rate by about ±0.032 percentage points "
        "(roughly ±0.39 percentage points annualized); cumulated over a full 12-month year, the underlying annualized trend shifts by less than "
        "1.3 percentage points about two-thirds of the time and less than 2.5 percentage points about 19 times out of 20. "
        "Across decades, the underlying annualized trend stays within roughly 0.6% to 6.1% about two-thirds of the time.\n"
        "- Public inflation noise: On top of that slow-moving trend, each monthly economy-wide inflation reading adds an independent temporary fluctuation "
        "with a typical size of ±0.60 percentage points in that month (about two in three are within ±0.60 percentage points and 19 in 20 are within ±1.20 percentage points).\n"
        "- Private industry signal: In addition to economy-wide inflation, your firm observes a private monthly industry cost-pressure signal reflecting "
        "the same hidden underlying trend plus an independent firm-level temporary noise shock with a typical size of ±0.38 percentage points per month "
        "(about two in three are within ±0.38 percentage points and 19 in 20 are within ±0.76 percentage points).\n"
        "- You do not observe the hidden underlying trend directly; you only observe recent monthly public inflation readings and your firm's private monthly signals.\n\n"
    )
    out_spec_2h = (
        "# Output format (JSON only, no other text)\n\n"
        "Return ONLY a single JSON object with these exact five keys:\n"
        "{\n"
        '  "expected_inflation_12m_pct": <number, your point forecast of cumulative economy-wide inflation over the next 12 months (Months +1 through +12), in percentage points, e.g. 3.4>,\n'
        '  "expected_inflation_m4_to_m15_pct": <number, your point forecast of cumulative economy-wide inflation over the 12-month window starting 3 months from now (Months +4 through +15), in percentage points, e.g. 3.4>,\n'
        '  "inflation_probs_7bins": [<7 non-negative numbers summing to 100, giving your subjective percent probabilities that 12-month inflation (Months +1 through +12) falls in: <0%, 0% to 2%, 2% to 4%, 4% to 6%, 6% to 8%, 8% to 12%, >12%>],\n'
        '  "adjust_price": <0 or 1>,\n'
        '  "price_change_pct": <exact integer from the allowed 11-option menu above; must be 0 if adjust_price is 0 and non-zero if adjust_price is 1>\n'
        "}"
    )
    sys_model_d = pre_env + model_d_env + mid_act + out_spec_2h
    assert "90%" not in sys_model_d and "0.35" not in sys_model_d and "18 to 19" not in sys_model_d
    assert "mostly temporary noise" not in sys_model_d
    return sys_model_d


def run_model_d_pooled(
    model: str = "deepseek-v4-pro",
    thinking_level: str = "MEDIUM",
    n_quarters: int = 32,
    n_firms: int = 8,
    hist_window: int = 12,
    workers: int = 16,
) -> Dict[str, Any]:
    """可选 A：复用 Draw 1 (seed=20261221, 0新调用) 并增补独立 Draw 2 (seed=20261222, 256新调用)，汇总 64 季度面板回归。"""
    _assert_clean_prompts()
    t0 = time.perf_counter()
    print(
        f"=== [model-d-pooled] Model D rho099 双抽样 64 季度汇总 (Draw 1 复用缓存 + Draw 2 新采 {n_quarters}q x {n_firms}f) ===",
        flush=True,
    )
    p_d = InfoMicroParams(
        pi_bar=0.0028,
        rho_z=MODEL_C_RHO099_RHO_Z,
        sigma_u=MODEL_C_RHO099_SIGMA_U,
        sigma_eta=MODEL_C_RHO099_SIGMA_ETA,
        sigma_eps=0.0038,
    )
    kal_d = solve_dual_kalman(p_d)
    sys_model_d = _build_model_d_system_prompt()
    burn_d = 60
    n_tot = burn_d + n_quarters * 3 + 20
    q_times = np.arange(burn_d, burn_d + n_quarters * 3, 3)

    draw_specs = [
        ("draw1", 20261221, f"master_model_d_cgk_{_model_tag(model, thinking_level)}", "MD", True),
        ("draw2", 20261222, f"master_model_d_draw2_{_model_tag(model, thinking_level)}", "MD2", False),
    ]
    theory_specs = (
        ("re", 0.0, 1.0),
        ("diag_05", DEFAULT_THETA_DIAG, 1.0),
        ("cog_085", 0.0, DEFAULT_M_COG_MONTHLY),
        ("diag_cog_05_085", 0.5, DEFAULT_M_COG_MONTHLY),
        ("diag_cog_10_085", 1.0, DEFAULT_M_COG_MONTHLY),
    )

    llm_draws: List[Tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    theory_draws: Dict[str, List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = {k: [] for k, _, _ in theory_specs}
    per_draw_llm: Dict[str, Any] = {}
    per_draw_theory: Dict[str, Any] = {}
    draw2_stats: Dict[str, Any] = {}
    draw2_cache_name = draw_specs[1][2]

    for dlabel, seed, cname, prefix, must_be_cached in draw_specs:
        rng = np.random.default_rng(seed)
        z_d = np.empty(n_tot, dtype=np.float64)
        pi_d = np.empty(n_tot, dtype=np.float64)
        z_cur = p_d.pi_bar
        for t in range(n_tot):
            z_cur = (1.0 - p_d.rho_z) * p_d.pi_bar + p_d.rho_z * z_cur + p_d.sigma_u * rng.standard_normal()
            z_d[t] = z_cur
            pi_d[t] = z_cur + p_d.sigma_eta * rng.standard_normal()
        s_d = z_d[:, None] + p_d.sigma_eps * rng.standard_normal((n_tot, n_firms))
        realized_12m = np.array([float(np.sum(pi_d[t + 1 : t + 13])) * 100.0 for t in range(n_tot - 12)], dtype=np.float64)
        realized_q = realized_12m[q_times]

        pt_d: Dict[str, Any] = {}
        for pname, th_d, m_c in theory_specs:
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
            fm4_15_all = (12.0 * p_d.pi_bar + (rho_eff ** 3) * mult12 * (z_act - p_d.pi_bar)) * 100.0
            theory_draws[pname].append((f12_all[q_times], fm4_15_all[q_times], realized_q))
            pt_d[pname] = _eval_model_d_panel(f12_all[q_times], fm4_15_all[q_times], realized_q)
        per_draw_theory[dlabel] = pt_d

        client = CachedGeminiClient(model=model, cache_name=cname)
        md_reqs: List[LLMRequest] = []
        for iq, t_idx in enumerate(q_times):
            pi_win = [round(float(pi_d[t_idx - hist_window + 1 + j]) * 100.0, 2) for j in range(hist_window)]
            for fi in range(n_firms):
                s_win = [round(float(s_d[t_idx - hist_window + 1 + j, fi]) * 100.0, 2) for j in range(hist_window)]
                priv_lines = "\n".join(
                    f"  - Month t-{hist_window - 1 - j:02d}" + (" (this month)" if j == hist_window - 1 else "")
                    + f": economy-wide inflation {pi_win[j]:+.2f}% (ann. {pi_win[j]*12:+.1f}%), "
                    f"your firm's private industry signal {s_win[j]:+.2f}% (ann. {s_win[j]*12:+.1f}%)"
                    for j in range(hist_window)
                )
                up_d = (
                    "This month's operating report for your firm:\n\n"
                    "Your current posted price is $100.00 (economy average $100.00), unit cost $75.00, "
                    "economy-wide real demand +0.0% vs normal, fixed repricing fee $2,117.\n\n"
                    f"Recent monthly data observed by your firm (last {hist_window} months, ending this month t-00):\n"
                    f"{priv_lines}\n\n"
                    "Known upcoming events: none.\n\n"
                    "What are your economy-wide inflation point forecasts for Months +1 through +12 and for Months +4 through +15, "
                    "your 7-bin probabilities for Months +1 through +12, and your pricing decision this month? Respond with ONLY the JSON object."
                )
                md_reqs.append(LLMRequest(f"{prefix}_q{iq:02d}_f{fi}", sys_model_d, up_d, rep_idx=0, thinking_level=thinking_level))

        recs = client.run_batch(
            md_reqs, validator=_validate_model_d_2h_response, max_workers=workers, progress_label=f"ModelD-{dlabel}"
        )
        if must_be_cached and client.stats["api_calls"] > 0:
            raise RuntimeError(f"Expected 0 API calls for cached {dlabel}, got {client.stats['api_calls']}!")
        if not must_be_cached:
            draw2_stats = dict(client.stats)

        by_id = {r["task_id"]: r for r in recs}
        f12_llm = np.full((n_quarters, n_firms), 3.36, dtype=np.float64)
        fm4_15_llm = np.full((n_quarters, n_firms), 3.36, dtype=np.float64)
        ok_n = 0
        for iq in range(n_quarters):
            for fi in range(n_firms):
                rec = by_id.get(f"{prefix}_q{iq:02d}_f{fi}")
                if rec and rec.get("ok") and rec.get("parsed"):
                    ok_n += 1
                    f12_llm[iq, fi] = float(rec["parsed"]["expected_inflation_12m_pct"])
                    fm4_15_llm[iq, fi] = float(rec["parsed"]["expected_inflation_m4_to_m15_pct"])
        llm_draws.append((f12_llm, fm4_15_llm, realized_q))
        ev_d = _eval_model_d_panel(f12_llm, fm4_15_llm, realized_q)
        ev_d["ok_rate"] = round(ok_n / (n_quarters * n_firms), 4)
        ev_d["seed"] = seed
        per_draw_llm[dlabel] = ev_d

    pooled_llm = _eval_model_d_multi_draw(llm_draws)
    pooled_llm["ok_rate"] = round(0.5 * (per_draw_llm["draw1"]["ok_rate"] + per_draw_llm["draw2"]["ok_rate"]), 4)
    pooled_theory = {pname: _eval_model_d_multi_draw(theory_draws[pname]) for pname, _, _ in theory_specs}

    ft_p = pooled_llm["fixed_target"]
    ft_re = pooled_theory["re"]["fixed_target"]
    print(
        f"\n[model-d-pooled DONE | 64Q N_cg={ft_p['n_cg_obs']}, N_ind={ft_p['n_ind_obs']}] "
        f"DeepSeek fixed: beta_CG={ft_p['beta_cg']:+.3f} (SE {ft_p['beta_cg_se']:.3f}), "
        f"beta_ind_FE={ft_p['beta_ind_fe']:+.3f} (SE {ft_p['beta_ind_fe_se']:.3f}) | "
        f"Paired RE: beta_CG={ft_re['beta_cg']:+.3f} (SE {ft_re['beta_cg_se']:.3f}), "
        f"beta_ind_FE={ft_re['beta_ind_fe']:+.3f} (SE {ft_re['beta_ind_fe_se']:.3f}) | "
        f"draw2 cost=${draw2_stats.get('est_cost_usd', 0.0):.4f}",
        flush=True,
    )

    # Preserve existing MODEL_D_CGK_PATH (Draw 1 + Clean CGK) and append Draw 2 + Pooled 64Q
    existing = json.loads(MODEL_D_CGK_PATH.read_text(encoding="utf-8")) if MODEL_D_CGK_PATH.exists() else {}
    existing["meta"] = existing.get("meta", {})
    existing["meta"]["pooled_64q_timestamp"] = time.strftime("%Y-%m-%d %H:%M:%S")
    existing["meta"]["pooled_n_draws"] = 2
    existing["meta"]["pooled_total_quarters"] = n_quarters * 2
    existing["meta"]["draw2_api_stats"] = draw2_stats
    existing["meta"]["draw2_cache_audit"] = _audit_cache_jsonl(draw2_cache_name, model)
    existing["meta"]["draw1_cgk_cache_audit"] = _audit_cache_jsonl(draw_specs[0][2], model)
    existing["meta"]["pooled_elapsed_s"] = round(time.perf_counter() - t0, 1)
    existing["deepseek_model_d_rho099_draw2"] = per_draw_llm["draw2"]
    existing["deepseek_model_d_rho099_pooled64q"] = pooled_llm
    existing["paired_theory_draw2"] = per_draw_theory["draw2"]
    existing["paired_theory_pooled64q"] = pooled_theory

    MODEL_D_CGK_PATH.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Updated -> {MODEL_D_CGK_PATH}", flush=True)
    return existing


# =============================================================================
# Mode 5: C2 提前 3 个月宣布永久 +10% 企业单位成本冲击前瞻通胀 (--mode c2-preannounced)
# =============================================================================


def _pe_direct_probs_push_one_step(
    Q_cur: np.ndarray,
    Proba: np.ndarray,
    a_hist: np.ndarray,
    rp_hist: np.ndarray,
    pi_erode: float,
    a_pol: np.ndarray,
    gap_pol: np.ndarray,
    probs_agm: np.ndarray,  # (len(a_pol), len(gap_pol), 11)
) -> Tuple[np.ndarray, float, float]:
    """在固定通胀侵蚀 pi_erode 下，用精确双线性插值的 11 档离散概率张量直接推进一步 PE 分布（无 gap<=0.01 截断）。"""
    Q_a = Proba.T @ Q_cur
    na_h, nrp_h = Q_a.shape
    rp_min = float(rp_hist[0])
    rp_step = float((rp_hist[-1] - rp_min) / (nrp_h - 1))
    Q_next = np.zeros_like(Q_cur)
    zero_idx = list(DISCRETE_MENU_PCT).index(0)

    mean_dp = 0.0
    freq = 0.0

    # Precompute bilinear weights in a
    a_i0 = np.empty(na_h, dtype=np.int32)
    a_wa = np.empty(na_h, dtype=np.float64)
    for ia in range(na_h):
        av = float(a_hist[ia])
        if av <= a_pol[0]:
            a_i0[ia], a_wa[ia] = 0, 0.0
        elif av >= a_pol[-1]:
            a_i0[ia], a_wa[ia] = len(a_pol) - 2, 1.0
        else:
            k = int(np.searchsorted(a_pol, av, side="right")) - 1
            k = max(0, min(k, len(a_pol) - 2))
            a_i0[ia] = k
            a_wa[ia] = (av - float(a_pol[k])) / max(float(a_pol[k + 1] - a_pol[k]), 1e-12)

    for ia in range(na_h):
        a_val = float(a_hist[ia])
        ka, wa = int(a_i0[ia]), float(a_wa[ia])
        p_a = (1.0 - wa) * probs_agm[ka] + wa * probs_agm[ka + 1]  # (n_gap, 11)
        for irp in range(nrp_h):
            mass = float(Q_a[ia, irp])
            if mass <= 1e-16:
                continue
            rp_pre = float(rp_hist[irp]) - pi_erode
            gap = rp_pre + a_val
            if gap <= gap_pol[0]:
                pm = p_a[0]
            elif gap >= gap_pol[-1]:
                pm = p_a[-1]
            else:
                kg = int(np.searchsorted(gap_pol, gap, side="right")) - 1
                kg = max(0, min(kg, len(gap_pol) - 2))
                wg = (gap - float(gap_pol[kg])) / max(float(gap_pol[kg + 1] - gap_pol[kg]), 1e-12)
                pm = (1.0 - wg) * p_a[kg] + wg * p_a[kg + 1]

            for m_idx in range(len(MENU_ARR)):
                w_m = float(pm[m_idx])
                if w_m <= 1e-15:
                    continue
                dm = mass * w_m
                dp = float(MENU_ARR[m_idx])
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
                if m_idx != zero_idx:
                    freq += dm
                    mean_dp += dm * dp

    return Q_next, mean_dp, freq


def run_c2_preannounced(
    model: str = "deepseek-v4-pro",
    thinking_level: str = "MEDIUM",
    menu_cost_usd: Optional[float] = None,
    reps: int = 2,
    workers: int = 16,
    n_rp_hist: int = 321,
    sample_only: bool = False,
    neutral_acct: bool = False,
) -> Dict[str, Any]:
    _assert_clean_prompts()
    t0 = time.perf_counter()
    mc_star = _load_calibrated_mc(menu_cost_usd)
    gap_grid = _gap_grid_for_mc(mc_star)
    c2_gap_grid = _c2_gap_grid_for_mc(mc_star)
    c2_cache = _c2_cache_name(model, thinking_level, mc_star, neutral_acct=neutral_acct)
    out_path = _c2_path_for_mc(mc_star, neutral_acct=neutral_acct)
    print(
        f"=== [c2-preannounced] 提前 3 个月永久 +10% 单位成本冲击前瞻通胀 | {model} ({thinking_level}) @ ${mc_star:,.0f} "
        f"(sample_only={sample_only}, neutral_acct={neutral_acct}) ===",
        flush=True,
    )

    # Query L=3, L=2, L=1 FIRST (162 calls in isolated c2 cache -> 100% safe to run in parallel with full-2d!)
    c2_client = CachedGeminiClient(model=model, cache_name=c2_cache)
    sys_fix = build_system_prompt(mc_star, "regular", "fixed_expectation", "asc", include_asymmetry_hint=False)

    lead_phrases = {
        3: "3 months from now (not this month, not next month, and not 2 months from now)",
        2: "2 months from now (not this month and not next month)",
        1: "next month (1 month from now)",
    }

    reqs: List[LLMRequest] = []
    for lead in (3, 2, 1):
        for a_val in C2_A_3:
            for gap_val in c2_gap_grid:
                snap0 = FirmFinancialSnapshot(
                    rp_cur=float(gap_val) - float(a_val),
                    a_cur=float(a_val),
                    c_dev=0.0,
                    y_scale=1.0,
                    mc_macro_ratio=1.0,
                    menu_cost_usd=mc_star,
                    fixed_expected_inflation_12m_pct=3.36,
                )
                mc_now = snap0.unit_mc_usd
                if neutral_acct:
                    ev_txt = (
                        f"Pre-announced permanent firm cost change: Starting {lead_phrases[lead]}, your firm's "
                        f"underlying unit production cost will permanently increase by +10.0% (at your current "
                        f"productivity, from ${mc_now:.2f} to ${mc_now * 1.10:.2f}, raising your frictionless "
                        f"single-month benchmark price by +10.0% as well). Your unit production cost this month "
                        f"is still ${mc_now:.2f} (unaffected this month)."
                    )
                else:
                    ev_txt = (
                        f"Pre-announced permanent firm cost change: Starting {lead_phrases[lead]}, your firm's "
                        f"unit production cost will permanently increase by +10.0% relative to normal "
                        f"(e.g., from $75.00 to $82.50 when productivity is normal). Your current unit production "
                        f"cost this month is still unaffected."
                    )
                snap = FirmFinancialSnapshot(
                    rp_cur=float(gap_val) - float(a_val),
                    a_cur=float(a_val),
                    c_dev=0.0,
                    y_scale=1.0,
                    mc_macro_ratio=1.0,
                    menu_cost_usd=mc_star,
                    upcoming_event=ev_txt,
                    fixed_expected_inflation_12m_pct=3.36,
                )
                up = build_user_prompt(
                    snap, mode="fixed_expectation", template="A", include_profit_hint=False, neutral_acct=neutral_acct
                )
                cid = f"C2_L{lead}_a{a_val:+.2f}_g{gap_val:+.3f}"
                for r in range(reps):
                    reqs.append(LLMRequest(cid, sys_fix, up, rep_idx=r, thinking_level=thinking_level))

    recs = c2_client.run_batch(reqs, validator=validate_fixed_exp_response, max_workers=workers, progress_label="C2-PreAnn")
    by_id: Dict[str, List[Dict[str, Any]]] = {}
    for rec in recs:
        by_id.setdefault(rec["task_id"], []).append(rec)

    menu_list = list(DISCRETE_MENU_PCT)
    probs_by_lead: Dict[int, np.ndarray] = {}
    ok_tot = 0
    lead_diag: Dict[str, Any] = {}
    for lead in (3, 2, 1):
        arr = np.zeros((len(C2_A_3), len(c2_gap_grid), len(menu_list)), dtype=np.float64)
        for ja, a_val in enumerate(C2_A_3):
            for jg, gap_val in enumerate(c2_gap_grid):
                cid = f"C2_L{lead}_a{a_val:+.2f}_g{gap_val:+.3f}"
                oks = [r for r in by_id.get(cid, []) if r.get("ok") and r.get("parsed")]
                ok_tot += len(oks)
                if oks:
                    for r in oks:
                        dp = int(round(float(r["parsed"]["price_change_pct"])))
                        arr[ja, jg, menu_list.index(dp)] += 1.0
                    arr[ja, jg] /= len(oks)
                else:
                    arr[ja, jg, menu_list.index(0)] = 1.0
        probs_by_lead[lead] = arr
        zero_idx = menu_list.index(0)
        p_adj_a0 = [round(float(1.0 - arr[1, jg, zero_idx]), 2) for jg in range(len(c2_gap_grid))]
        e_dp_a0 = [round(float(np.dot(arr[1, jg], MENU_ARR) * 100.0), 2) for jg in range(len(c2_gap_grid))]
        lead_diag[f"L{lead}"] = {
            "gap_grid": [round(float(g), 3) for g in c2_gap_grid],
            "p_adj_at_a0": p_adj_a0,
            "mean_dp_pct_at_a0": e_dp_a0,
        }

    if sample_only:
        c2_audit = _audit_cache_jsonl(c2_cache, model)
        print(
            f"[c2-preannounced sample_only DONE] ok={ok_tot}/{len(reqs)} ({ok_tot/max(1,len(reqs)):.4f}) | "
            f"calls={c2_client.stats['api_calls']}, errors={c2_client.stats['errors']}, "
            f"cost=${c2_client.stats['est_cost_usd']:.4f} (cache total ${c2_audit['est_cost_usd']:.4f})",
            flush=True,
        )
        return {"sample_only": True, "ok_rate": round(ok_tot / max(1, len(reqs)), 4), "api_stats": c2_client.stats}

    re_sol, _ = load_ge_v3_solution("re")
    p_ref = re_sol.sol.params

    # Load baseline f12=3.36% slice (100% cache hit after full-2d!)
    grid_client = CachedGeminiClient(
        model=model, cache_name=_grid_cache_name(model, thinking_level, mc_star, neutral_acct=neutral_acct)
    )
    base_probs_5a, _, _ = _query_f12_slice(
        client=grid_client,
        menu_cost_usd=mc_star,
        f12_val=3.36,
        a_grid=GRID2D_A,
        gap_grid=gap_grid,
        reps=reps,
        thinking_level=thinking_level,
        workers=workers,
        progress_label="C2-BaseSlice-Cache",
        neutral_acct=neutral_acct,
    )
    if grid_client.stats["api_calls"] > 0:
        print(f"  [Note] Base slice made {grid_client.stats['api_calls']} calls (expected 0 after full-2d).", flush=True)

    # Burn stationary PE distribution Q_ss under baseline policy
    sigma_a = p_ref.sigma_nu / math.sqrt(1.0 - p_ref.rho_a ** 2)
    a_hist = np.linspace(-2.5 * sigma_a, 2.5 * sigma_a, 21)
    Proba = _tauchen_1d(p_ref.rho_a, p_ref.sigma_nu, a_hist)
    rp_hist = np.linspace(-0.45, 0.45, n_rp_hist)
    pi_a = np.full(21, 1.0 / 21.0, dtype=np.float64)
    for _ in range(500):
        pi_a = pi_a @ Proba
    Q_ss = np.zeros((21, n_rp_hist), dtype=np.float64)
    Q_ss[:, n_rp_hist // 2] = pi_a

    base_probs_agm = base_probs_5a[0]
    for _ in range(200):
        Q_ss, dp_base_mean, freq_base = _pe_direct_probs_push_one_step(
            Q_ss, Proba, a_hist, rp_hist, p_ref.mu, GRID2D_A, gap_grid, base_probs_agm
        )
    print(
        f"  [PE Base Q* @ ${mc_star:,.0f}] dp_base={dp_base_mean*100:.3f}%/m (ann {dp_base_mean*1200:.2f}%), "
        f"freq_base={freq_base*100:.2f}%/m",
        flush=True,
    )

    # Push stationary Q_ss forward 3 periods (t=0: L=3, t=1: L=2, t=2: L=1)
    Q_cur = Q_ss.copy()
    excess_path_pp: List[float] = []
    raw_dp_path_pp: List[float] = []
    freq_path_pct: List[float] = []
    for lead in (3, 2, 1):
        Q_cur, dp_t, fr_t = _pe_direct_probs_push_one_step(
            Q_cur, Proba, a_hist, rp_hist, p_ref.mu, C2_A_3, c2_gap_grid, probs_by_lead[lead]
        )
        excess_path_pp.append(round((dp_t - dp_base_mean) * 100.0, 4))
        raw_dp_path_pp.append(round(dp_t * 100.0, 4))
        freq_path_pct.append(round(fr_t * 100.0, 2))

    cum_excess_3m = round(float(np.sum(excess_path_pp)), 4)

    summary = json.loads(SUMMARY_5WAY_PATH.read_text(encoding="utf-8"))
    ref_c2 = {
        k: round(float(summary[k]["preannounced_c2_test"]["calibrated_psi_discrete_11"]["cross_section_pre_shock"]["cum_excess_infl_pp"]), 3)
        for _, k in PURE_THEORY_VARIANTS
    }
    c2_audit = _audit_cache_jsonl(c2_cache, model)

    print(
        f"\n[c2-preannounced DONE @ ${mc_star:,.0f}] DeepSeek cum_excess_3m = {cum_excess_3m:+.3f} pp "
        f"(path L3/L2/L1 = {excess_path_pp}, freq = {freq_path_pct}%) | "
        f"Theory refs: RE={ref_c2['re_rho099']:+.3f}, Diag={ref_c2['diag_theta05']:+.3f}, Cog={ref_c2['cog_mq085']:+.3f} | "
        f"cache_cost=${c2_audit['est_cost_usd']:.4f}",
        flush=True,
    )

    out = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": model,
            "thinking_level": thinking_level,
            "menu_cost_usd": mc_star,
            "ok_rate": round(ok_tot / max(1, len(reqs)), 4),
            "api_stats": c2_client.stats,
            "cache_audit": c2_audit,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "base_pe_steady": {
            "dp_base_monthly_pct": round(dp_base_mean * 100.0, 4),
            "freq_base_monthly_pct": round(freq_base * 100.0, 2),
        },
        "cross_section_pre_shock": {
            "excess_infl_path_pp": excess_path_pp,
            "cum_excess_infl_3m_pp": cum_excess_3m,
            "raw_dp_path_pp": raw_dp_path_pp,
            "freq_path_pct": freq_path_pct,
        },
        "lead_policy_diagnostics": lead_diag,
        "pure_theory_refs_pp": ref_c2,
    }
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Saved -> {out_path}", flush=True)
    return out


# =============================================================================
# Mode 6: 24 月长记忆无声闭环 6pp 反通胀政策节奏对照 (--mode disinf-24m)
# =============================================================================


def _build_long24_user_prompt(
    pi_24m_pct: Sequence[float],
    ds_24m_pct: Sequence[float],
    bg_summary: str,
    menu_cost_usd: float,
) -> str:
    n = len(pi_24m_pct)
    hist_lines = [
        f"  - Month t-{n - idx:02d}: economy-wide inflation {pi_24m_pct[idx]:+.2f}% "
        f"(ann. {pi_24m_pct[idx]*12:+.1f}%), nominal spending growth {ds_24m_pct[idx]:+.2f}% "
        f"(ann. {ds_24m_pct[idx]*12:+.1f}%)"
        for idx in range(n)
    ]
    hist_block = "\n".join(hist_lines)
    return f"""This month's operating report for your firm:

Your current posted price is $100.00, compared with the economy-wide average price of $100.00 (your price is +0.0% relative to the economy average).
Economy-wide real demand is currently +0.0% relative to normal.
Your current unit production cost is $75.00 (normal is $75.00; your firm-specific cost component is currently +0.0% relative to normal).
Any price change from the 11-option menu incurs a one-time fixed repricing fee of ${menu_cost_usd:,.0f} this month, while keeping your price unchanged costs $0.

Longer-term historical context: {bg_summary}
Recent economy-wide monthly data (last {n} months):
{hist_block}

Known upcoming events: none.

What is your 12-month economy-wide inflation forecast (point estimate and 7-bin probabilities), and what pricing decision do you make this month? Respond with ONLY the JSON object."""


def _load_calibrated_2d_policy_from_cache(
    model: str,
    thinking_level: str,
    mc_star: float,
    neutral_acct: bool = False,
) -> Tuple[StochasticGrid2DPolicy, GE4DParams, Tuple[np.ndarray, np.ndarray, np.ndarray]]:
    """零 API 从已完成的 full-2d 缓存和 JSON 重建 StochasticGrid2DPolicy。"""
    f2d_path = _full_2d_path_for_mc(mc_star, neutral_acct=neutral_acct)
    gap_grid = _gap_grid_for_mc(mc_star)
    if not f2d_path.exists():
        raise FileNotFoundError(f"Missing {f2d_path}. Run --mode full-2d first.")
    f2d = json.loads(f2d_path.read_text(encoding="utf-8"))
    beta_c_used = float(f2d["beta_c_detail"]["used_beta_c"])
    c1 = f2d["c1_clean"]

    re_sol, _ = load_ge_v3_solution("re")
    p_ref = re_sol.sol.params
    ref_G = (re_sol.sol.G_surf, re_sol.sol.z_grid, re_sol.sol.rad_grid)

    grid_client = CachedGeminiClient(
        model=model, cache_name=_grid_cache_name(model, thinking_level, mc_star, neutral_acct=neutral_acct)
    )
    probs = np.zeros((len(GRID2D_F12), len(GRID2D_A), len(gap_grid), len(DISCRETE_MENU_PCT)), dtype=np.float64)
    for jf, f12 in enumerate(GRID2D_F12):
        sl_p, _, _ = _query_f12_slice(
            client=grid_client,
            menu_cost_usd=mc_star,
            f12_val=float(f12),
            a_grid=GRID2D_A,
            gap_grid=gap_grid,
            reps=2,
            thinking_level=thinking_level,
            workers=8,
            progress_label=f"LoadCache-f{f12:.2f}",
            neutral_acct=neutral_acct,
        )
        probs[jf] = sl_p[0]
    if grid_client.stats["api_calls"] > 0:
        raise RuntimeError(
            f"Expected 100% cache hit for 2D grid, but made {grid_client.stats['api_calls']} new calls!"
        )

    p_mc = model_c_rho099_params(psi_rev=mc_star / 100_000.0)
    ss_mc = compute_steady_state(p_mc)
    exp_nl = NonlinearC1Exp(
        p_ref,
        slope_1m=float(c1["slope_1m"]),
        slope_up_run=float(c1["slope_up_run"]),
        slope_dn_run=float(c1["slope_dn_run"]),
        f12_base_pct=float(c1["base_flat_f12"]),
    )
    ss_mono = _extract_ss_params_monotone(gap_grid, probs)
    pol = StochasticGrid2DPolicy(
        name=f"DeepSeek-Clean-{int(mc_star)}",
        f12_grid=GRID2D_F12, a_grid=GRID2D_A, gap_grid=gap_grid, probs=probs,
        params=p_mc, ss=ss_mc, exp_model=exp_nl, beta_c=beta_c_used,
        exact_ss_params=ss_mono,
    )
    return pol, p_ref, ref_G


def run_disinf_24m(
    model: str = "deepseek-v4-pro",
    thinking_level: str = "MEDIUM",
    menu_cost_usd: Optional[float] = None,
    live_months: int = 12,
    H_total: int = 72,
    reps: int = 5,
    workers: int = 10,
    n_rp_hist: int = 321,
    neutral_acct: bool = False,
) -> Dict[str, Any]:
    _assert_clean_prompts()
    t0 = time.perf_counter()
    mc_star = _load_calibrated_mc(menu_cost_usd)
    print(
        f"=== [disinf-24m] 24 月长记忆无声闭环 6pp 反通胀 (Cold Turkey vs Gradual 12m, reps={reps}, tl={thinking_level}, neutral_acct={neutral_acct}) @ ${mc_star:,.0f} ===",
        flush=True,
    )

    llm_pol, p_ref, ref_G = _load_calibrated_2d_policy_from_cache(
        model, thinking_level, mc_star, neutral_acct=neutral_acct
    )
    kal = solve_public_kalman(p_ref)
    a_hist, Proba, rp_hist, a_idx, a_w, Q0 = _init_young_grid(llm_pol, n_a_hist=21, n_rp_hist=n_rp_hist)

    disinf_cache = _disinf_cache_name(model, thinking_level, mc_star, neutral_acct=neutral_acct)
    out_path = _disinf_path_for_mc(mc_star, neutral_acct=neutral_acct)
    client = CachedGeminiClient(
        model=model,
        cache_name=disinf_cache,
    )
    sys_full = build_system_prompt(mc_star, "regular", "full", "asc", include_asymmetry_hint=False)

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

    bg_low = "Over the past 3 years, economy-wide annual inflation has remained stable near the long-run average of 3.4% per year."
    bg_high = (
        "Over the past 3 years (36 months) prior to this period, economy-wide inflation has been persistently "
        "elevated, averaging about 9.4% per year (roughly +0.78% per month) across multiple consecutive years."
    )

    def _query_long(items: List[Tuple[str, np.ndarray, np.ndarray, str]]) -> Dict[str, Dict[str, Any]]:
        reqs: List[LLMRequest] = []
        meta_map: Dict[str, str] = {}
        for label, pi_24, ds_24, bg_s in items:
            pi_p = tuple(round(float(x) * 100.0, 2) for x in pi_24)
            ds_p = tuple(round(float(x) * 100.0, 2) for x in ds_24)
            up = _build_long24_user_prompt(pi_p, ds_p, bg_s, mc_star)
            sig = hashlib.sha256(up.encode("utf-8")).hexdigest()[:10]
            cid = f"L24_{label}_{sig}"
            meta_map[label] = cid
            for r in range(reps):
                reqs.append(LLMRequest(cid, sys_full, up, rep_idx=r, thinking_level=thinking_level))
        recs = client.run_batch(reqs, validator=validate_full_response, max_workers=workers, progress_label="Disinf24m")
        by_cid: Dict[str, List[Dict[str, Any]]] = {}
        for rec in recs:
            by_cid.setdefault(rec["task_id"], []).append(rec)
        out_q: Dict[str, Dict[str, Any]] = {}
        for label, cid in meta_map.items():
            oks = [r["parsed"] for r in by_cid.get(cid, []) if r.get("ok") and r.get("parsed")]
            if oks:
                f12_vals = [float(x["expected_inflation_12m_pct"]) for x in oks]
                f12_m = float(np.mean(f12_vals))
                f12_sd = float(np.std(f12_vals, ddof=1)) if len(f12_vals) > 1 else 0.0
                bins_m = np.mean([normalize_inflation_bins(x["inflation_probs_7bins"]) for x in oks], axis=0).tolist()
                _, b_sd = _bins_stats(bins_m)
            else:
                f12_m, f12_sd, b_sd = 3.40, 0.0, 2.0
            out_q[label] = {
                "f12_pct": f12_m,
                "f12_rep_sd": round(f12_sd, 3),
                "bin_sd_pct": round(b_sd, 3),
                "n_ok": len(oks),
            }
        return out_q

    anchors = _query_long([
        ("ss_low", np.full(24, mu_low), np.full(24, mu_low), bg_low),
        ("ss_high", np.full(24, mu_high), np.full(24, mu_high), bg_high),
    ])
    f12_ss_low = anchors["ss_low"]["f12_pct"]
    f12_ss_high = anchors["ss_high"]["f12_pct"]
    print(f"  [Anchors reps={reps}] ss_low={f12_ss_low:.2f}% | ss_high={f12_ss_high:.2f}%", flush=True)

    Q_low, c_ss_low, _ = _burn_to_regime_ss(llm_pol, mu_low, f12_ss_low, 150, a_hist, Proba, rp_hist, a_idx, a_w, Q0, ref_G)
    Q_high, c_ss_high, _ = _burn_to_regime_ss(llm_pol, mu_high, f12_ss_high, 120, a_hist, Proba, rp_hist, a_idx, a_w, Q_low, ref_G)

    c_base_low = np.empty(H_total, dtype=np.float64)
    Q_b, log_S_b, log_P_b = Q_low.copy(), c_ss_low, 0.0
    sL_b, sU_b, wL_b, wU_b, gu_b, gd_b = _interp_ss_at_f12_a(
        f12_ss_low, llm_pol.f12_grid, a_idx, a_w,
        llm_pol.s_L, llm_pol.s_U, llm_pol.w_L, llm_pol.w_U, llm_pol.g_up, llm_pol.g_dn,
    )
    for t in range(H_total):
        Q_b, log_S_b, log_P_b, c_base_low[t], _, _, _, _ = _young_step_with_ss(
            Q_b, log_S_b, log_P_b, mu_low, 0.0, mu_low,
            sL_b, sU_b, wL_b, wU_b, gu_b, gd_b, a_hist, Proba, rp_hist, llm_pol, ref_G,
        )

    paths: Dict[str, Dict[str, Any]] = {}
    for reg in ("silent_cold_turkey", "silent_gradual_12m"):
        paths[reg] = {
            "Q": Q_high.copy(),
            "log_S": c_ss_high,
            "log_P": 0.0,
            "z_hat": mu_high,
            "pi_24m": np.full(24, mu_high, dtype=np.float64),
            "ds_24m": np.full(24, mu_high, dtype=np.float64),
            "c_arr": np.empty(H_total, dtype=np.float64),
            "pi_arr": np.empty(H_total, dtype=np.float64),
            "f12_arr": np.empty(H_total, dtype=np.float64),
            "bin_sd_arr": np.full(H_total, np.nan, dtype=np.float64),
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
            st["ds_24m"] = np.roll(st["ds_24m"], -1)
            st["ds_24m"][-1] = ds_t
            if t < live_months:
                bg_t = (
                    f"Prior to the recent 12 months, economy-wide inflation averaged about 9.4% per year "
                    f"across the preceding 3 years ({max(0, 24 - t)} of the last 24 months were in that ~9.4% regime)."
                )
                q_items.append((f"{reg}_t{t:02d}", st["pi_24m"].copy(), st["ds_24m"].copy(), bg_t))

        q_res = _query_long(q_items) if q_items else {}
        for reg, st in paths.items():
            ds_t = float(ds_sched[reg][t])
            if t < live_months:
                qr = q_res[f"{reg}_t{t:02d}"]
                f12_t = float(qr["f12_pct"])
                st["bin_sd_arr"][t] = float(qr["bin_sd_pct"])
                if t == live_months - 1:
                    f12_end_gap[reg] = f12_t - f12_ss_low
            else:
                f12_t = f12_ss_low + f12_end_gap[reg] * (decay_kal ** (t - (live_months - 1)))

            sL_t, sU_t, wL_t, wU_t, gu_t, gd_t = _interp_ss_at_f12_a(
                f12_t, llm_pol.f12_grid, a_idx, a_w,
                llm_pol.s_L, llm_pol.s_U, llm_pol.w_L, llm_pol.w_U, llm_pol.g_up, llm_pol.g_dn,
            )
            st["Q"], st["log_S"], st["log_P"], c_t, pi_t, _, _, _ = _young_step_with_ss(
                st["Q"], st["log_S"], st["log_P"], ds_t, 0.0, st["z_hat"],
                sL_t, sU_t, wL_t, wU_t, gu_t, gd_t, a_hist, Proba, rp_hist, llm_pol, ref_G,
            )
            st["pi_24m"] = np.roll(st["pi_24m"], -1)
            st["pi_24m"][-1] = pi_t
            st["c_arr"][t] = c_t
            st["pi_arr"][t] = pi_t
            st["f12_arr"][t] = f12_t
            if t < live_months:
                st["trace"].append({
                    "t": t,
                    "ds_ann_pct": round(ds_t * 1200.0, 2),
                    "f12_pct": round(f12_t, 3),
                    "f12_rep_sd": q_res[f"{reg}_t{t:02d}"]["f12_rep_sd"],
                    "bin_sd_pct": q_res[f"{reg}_t{t:02d}"]["bin_sd_pct"],
                    "pi_ann_pct": round(pi_t * 1200.0, 3),
                    "c_gap_pct": round(100.0 * (c_t - c_base_low[t]), 3),
                })
        if t < live_months:
            print(
                f"  [t={t:02d}] f12: cold={paths['silent_cold_turkey']['f12_arr'][t]:.2f}%, "
                f"grad12m={paths['silent_gradual_12m']['f12_arr'][t]:.2f}% | cost=${client.stats['est_cost_usd']:.3f}",
                flush=True,
            )

    pre_gap = float(100.0 * (c_ss_high - c_ss_low))
    summary: Dict[str, Any] = {}
    for reg in ("silent_cold_turkey", "silent_gradual_12m"):
        st = paths[reg]
        gap = 100.0 * (st["c_arr"] - c_base_low)
        pi_post_ann = 1200.0 * st["pi_arr"]
        summary[reg] = {
            "f12_t0_pct": round(float(st["f12_arr"][0]), 3),
            "f12_t3_pct": round(float(st["f12_arr"][3]), 3),
            "f12_t6_pct": round(float(st["f12_arr"][6]), 3),
            "f12_t11_pct": round(float(st["f12_arr"][11]), 3),
            "f12_mean_12m_pct": round(float(np.mean(st["f12_arr"][:12])), 3),
            "uncertainty_sd_12m_pp": round(float(np.nanmean(st["bin_sd_arr"][:12])), 3),
            "peak_to_trough_drop_36m_pp": round(pre_gap - float(np.min(gap[:36])), 4),
            "cum_excess_pi_12m_pp": round(float(np.sum(pi_post_ann[:12] - 1200.0 * mu_low) / 12.0), 4),
            "sr_T12_live": round(float(-np.sum(gap[:12]) / 12.0 / 6.0), 4),
            "sr_T24": round(float(-np.sum(gap[:24]) / 12.0 / 6.0), 4),
            "sr_T36": round(float(-np.sum(gap[:36]) / 12.0 / 6.0), 4),
            "sr_T60": round(float(-np.sum(gap[:60]) / 12.0 / 6.0), 4),
            "trace": st["trace"],
        }

    disinf_audit = _audit_cache_jsonl(disinf_cache, model)
    out = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": model,
            "thinking_level": thinking_level,
            "menu_cost_usd": mc_star,
            "reps": reps,
            "live_months": live_months,
            "pre_gap_pp": round(pre_gap, 4),
            "anchors": anchors,
            "api_stats": client.stats,
            "cache_audit": disinf_audit,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "online_24m_disinflation": summary,
        "comparison": {
            "gradual_minus_cold_drop_pp": round(
                summary["silent_gradual_12m"]["peak_to_trough_drop_36m_pp"]
                - summary["silent_cold_turkey"]["peak_to_trough_drop_36m_pp"],
                4,
            ),
            "gradual_over_cold_sr60": (
                round(summary["silent_gradual_12m"]["sr_T60"] / summary["silent_cold_turkey"]["sr_T60"], 3)
                if abs(summary["silent_cold_turkey"]["sr_T60"]) > 1e-6
                else None
            ),
        },
    }
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    ct, gr = summary["silent_cold_turkey"], summary["silent_gradual_12m"]
    print(
        f"\n[disinf-24m DONE] Cold Turkey: drop={ct['peak_to_trough_drop_36m_pp']:.3f}pp, "
        f"exc_pi12={ct['cum_excess_pi_12m_pp']:.3f}pp, SR60={ct['sr_T60']:.3f} | "
        f"Gradual 12m: drop={gr['peak_to_trough_drop_36m_pp']:.3f}pp, "
        f"exc_pi12={gr['cum_excess_pi_12m_pp']:.3f}pp, SR60={gr['sr_T60']:.3f} | "
        f"cost=${client.stats['est_cost_usd']:.4f} (cache ${disinf_audit['est_cost_usd']:.4f}) -> {out_path}",
        flush=True,
    )
    return out


def run_online_irf_12m(
    model: str = "deepseek-v4-pro",
    thinking_level: str = "HIGH",
    menu_cost_usd: Optional[float] = None,
    live_months: int = 12,
    H_total: int = 60,
    reps: int = 3,
    workers: int = 6,
    n_rp_hist: int = 321,
    neutral_acct: bool = True,
) -> Dict[str, Any]:
    """在线 12 个月连续 6 月记忆闭环 +1% 货币脉冲 IRF（无无限记忆卡尔曼代理，完整保存 raw_response 与 reasoning_text）。"""
    _assert_clean_prompts()
    t0 = time.perf_counter()
    mc_star = _load_calibrated_mc(menu_cost_usd)
    print(
        f"=== [online-irf-12m] 12 月在线连续记忆 +1% 货币冲击 IRF ({model}, tl={thinking_level}, "
        f"neutral_acct={neutral_acct}, reps={reps}) @ ${mc_star:,.0f} ===",
        flush=True,
    )

    llm_pol, p_ref, ref_G = _load_calibrated_2d_policy_from_cache(
        model, thinking_level, mc_star, neutral_acct=neutral_acct
    )
    kal = solve_public_kalman(p_ref)
    a_hist, Proba, rp_hist, a_idx, a_w, Q0 = _init_young_grid(llm_pol, n_a_hist=21, n_rp_hist=n_rp_hist)

    mid = "acct_" if neutral_acct else ""
    cache_name = f"master2117_{mid}onlineirf_{_model_tag(model, thinking_level)}"
    client = CachedGeminiClient(model=model, cache_name=cache_name)
    sys_full = build_system_prompt(mc_star, "regular", "full", "asc", include_asymmetry_hint=False)

    def _query_online_6m(label: str, pi_6: np.ndarray, ds_6: np.ndarray) -> Dict[str, Any]:
        pi_p = tuple(round(float(x) * 100.0, 2) for x in pi_6)
        ds_p = tuple(round(float(x) * 100.0, 2) for x in ds_6)
        snap = FirmFinancialSnapshot(
            rp_cur=0.0, a_cur=0.0, c_dev=0.0, y_scale=1.0, mc_macro_ratio=1.0,
            menu_cost_usd=mc_star, history_pi_monthly_pct=pi_p, history_ds_monthly_pct=ds_p,
            upcoming_event="none.",
        )
        up = build_user_prompt(
            snap, mode="full", template="A", include_profit_hint=False, include_3m_avg=False, neutral_acct=neutral_acct
        )
        sig = hashlib.sha256(up.encode("utf-8")).hexdigest()[:10]
        cid = f"OIRF_{label}_{sig}"
        reqs = [LLMRequest(cid, sys_full, up, rep_idx=r, thinking_level=thinking_level) for r in range(reps)]
        recs = client.run_batch(reqs, validator=validate_full_response, max_workers=min(workers, reps), progress_label=f"OnlineIRF-{label}")
        oks = [r["parsed"] for r in recs if r.get("ok") and r.get("parsed")]
        if oks:
            vals = [float(x["expected_inflation_12m_pct"]) for x in oks]
            f12_m = float(np.mean(vals))
            f12_sd = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        else:
            f12_m, f12_sd = 3.40, 0.0
        return {"f12_pct": f12_m, "f12_rep_sd": round(f12_sd, 3), "n_ok": len(oks), "pi_6m_pct": list(pi_p), "ds_6m_pct": list(ds_p)}

    mu = p_ref.mu
    base_q = _query_online_6m("base_ss", np.full(6, mu), np.full(6, mu))
    f12_base = float(base_q["f12_pct"])
    print(f"  [Base SS anchor] f12_base = {f12_base:.3f}% (sd={base_q['f12_rep_sd']:.3f}, ok={base_q['n_ok']}/{reps})", flush=True)

    Q_ss, c_ss, _ = _burn_to_regime_ss(llm_pol, mu, f12_base, 150, a_hist, Proba, rp_hist, a_idx, a_w, Q0, ref_G)

    # Baseline constant-mu path
    c_base = np.empty(H_total, dtype=np.float64)
    pi_base = np.empty(H_total, dtype=np.float64)
    Q_b, log_S_b, log_P_b = Q_ss.copy(), c_ss, 0.0
    sL_b, sU_b, wL_b, wU_b, gu_b, gd_b = _interp_ss_at_f12_a(
        f12_base, llm_pol.f12_grid, a_idx, a_w,
        llm_pol.s_L, llm_pol.s_U, llm_pol.w_L, llm_pol.w_U, llm_pol.g_up, llm_pol.g_dn,
    )
    for t in range(H_total):
        Q_b, log_S_b, log_P_b, c_base[t], pi_base[t], _, _, _ = _young_step_with_ss(
            Q_b, log_S_b, log_P_b, mu, 0.0, mu,
            sL_b, sU_b, wL_b, wU_b, gu_b, gd_b, a_hist, Proba, rp_hist, llm_pol, ref_G,
        )

    # +1% permanent nominal demand shock at t=0 with live 6m online memory for t=0..live_months-1
    c_shk = np.empty(H_total, dtype=np.float64)
    pi_shk = np.empty(H_total, dtype=np.float64)
    f12_shk = np.empty(H_total, dtype=np.float64)
    Q_s, log_S_s, log_P_s, z_hat = Q_ss.copy(), c_ss, 0.0, mu
    pi_6 = np.full(6, mu, dtype=np.float64)
    ds_6 = np.full(6, mu, dtype=np.float64)
    decay_kal = 1.0 - kal.K_S
    f12_end_gap = 0.0
    trace = []

    for t in range(H_total):
        ds_t = mu + (0.01 if t == 0 else 0.0)
        z_pred = (1.0 - p_ref.rho_z) * mu + p_ref.rho_z * z_hat
        z_hat = z_pred + kal.K_S * (ds_t - z_pred)
        ds_6 = np.roll(ds_6, -1)
        ds_6[-1] = ds_t

        if t < live_months:
            qr = _query_online_6m(f"t{t:02d}", pi_6, ds_6)
            f12_t = float(qr["f12_pct"])
            if t == live_months - 1:
                f12_end_gap = f12_t - f12_base
        else:
            f12_t = f12_base + f12_end_gap * (decay_kal ** (t - (live_months - 1)))

        sL_t, sU_t, wL_t, wU_t, gu_t, gd_t = _interp_ss_at_f12_a(
            f12_t, llm_pol.f12_grid, a_idx, a_w,
            llm_pol.s_L, llm_pol.s_U, llm_pol.w_L, llm_pol.w_U, llm_pol.g_up, llm_pol.g_dn,
        )
        Q_s, log_S_s, log_P_s, c_t, pi_t, _, _, _ = _young_step_with_ss(
            Q_s, log_S_s, log_P_s, ds_t, 0.0, z_hat,
            sL_t, sU_t, wL_t, wU_t, gu_t, gd_t, a_hist, Proba, rp_hist, llm_pol, ref_G,
        )
        pi_6 = np.roll(pi_6, -1)
        pi_6[-1] = pi_t
        c_shk[t] = c_t
        pi_shk[t] = pi_t
        f12_shk[t] = f12_t
        if t < live_months:
            c_irf_t = 100.0 * (c_t - c_base[t])
            trace.append({
                "t": t,
                "f12_pct": round(f12_t, 3),
                "df12_pp": round(f12_t - f12_base, 3),
                "f12_rep_sd": qr["f12_rep_sd"],
                "irf_c_pct": round(c_irf_t, 4),
                "dpi_ann_pp": round(1200.0 * (pi_t - pi_base[t]), 4),
            })
            print(
                f"  [t={t:02d}] f12={f12_t:.3f}% (df12={f12_t-f12_base:+.3f}pp) | "
                f"irf_c={c_irf_t:+.4f}% | dpi_ann={1200.0*(pi_t-pi_base[t]):+.2f}pp",
                flush=True,
            )

    irf_c = 100.0 * (c_shk - c_base)
    audit = _audit_cache_jsonl(cache_name, model)
    res_irf = {
        "h0_pct": round(float(irf_c[0]) * 100.0, 2),
        "cum_mult_12m": round(float(np.sum(irf_c[:12])), 4),
        "cum_mult_36m": round(float(np.sum(irf_c[:36])), 4),
        "cum_mult_60m": round(float(np.sum(irf_c[:60])), 4),
        "cum_pos_mult": round(float(np.sum(np.maximum(irf_c[:60], 0.0))), 4),
        "half_life_months": round(float(_compute_half_life(irf_c)), 3),
        "irf_c_path_24m": [round(float(x), 4) for x in irf_c[:24]],
    }
    out = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": model,
            "thinking_level": thinking_level,
            "menu_cost_usd": mc_star,
            "neutral_acct": neutral_acct,
            "reps": reps,
            "live_months": live_months,
            "base_anchor": base_q,
            "api_stats": client.stats,
            "cache_audit": audit,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "online_monetary_irf": res_irf,
        "trace_12m": trace,
    }
    ONLINE_IRF_12M_HIGH_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n[online-irf-12m DONE] h0={res_irf['h0_pct']:.1f}%, 12m={res_irf['cum_mult_12m']:+.3f}, "
        f"36m={res_irf['cum_mult_36m']:+.3f}, 60m={res_irf['cum_mult_60m']:+.3f}, "
        f"pos={res_irf['cum_pos_mult']:+.3f}, HL={res_irf['half_life_months']:.2f}m | "
        f"cost=${audit['est_cost_usd']:.4f} -> {ONLINE_IRF_12M_HIGH_PATH}",
        flush=True,
    )
    return out


# =============================================================================
# Mode 7: 零 API 同频纯理论 RE 对照 (--mode re-freq-matched)
# =============================================================================


def run_re_freq_matched(
    target_freq_pct: Optional[float] = None,
    tol_pct: float = 0.08,
    n_rp_hist: int = 641,
    neutral_acct: bool = False,
) -> Dict[str, Any]:
    """零 API 求解与 DeepSeek $2,117 实测月调价频率完全对齐的纯理论 RE 对照（剥离频率效应与行为效应）。"""
    t0 = time.perf_counter()
    src_2d = FULL_2D_2117_HIGH_PATH if neutral_acct else FULL_2D_2117_PATH
    out_re_path = RE_FREQ_MATCHED_HIGH_PATH if neutral_acct else RE_FREQ_MATCHED_PATH
    if target_freq_pct is None:
        if not src_2d.exists():
            raise FileNotFoundError(
                f"Missing {src_2d}. Run --mode full-2d --menu-cost-usd 2117 first or pass --target-freq."
            )
        f2d = json.loads(src_2d.read_text(encoding="utf-8"))
        target_freq_pct = float(f2d["llm_2d_nonlinear_c1"]["steady"]["freq_monthly_pct"])

    target_f = float(target_freq_pct) / 100.0
    print(
        f"=== [re-freq-matched] 零 API 求解同频纯理论 RE 对照 | 目标月频 = {target_freq_pct:.3f}% ± {tol_pct:.2f}pp ===",
        flush=True,
    )

    # Known verified anchor points on Model C (rho099, sm=0.70):
    #   psi_rev = 0.021168 -> freq_Q = 0.0870
    #   psi_rev = 0.010000 -> freq_Q = 0.1751
    pts: List[Tuple[float, float]] = [(0.021168, 0.0870), (0.010000, 0.1751)]
    alpha_init = math.log(pts[1][1] / pts[0][1]) / math.log(pts[1][0] / pts[0][0])
    psi_cur = float(np.clip(0.021168 * ((target_f / 0.0870) ** (1.0 / alpha_init)), 0.0030, 0.0450))

    cal_hist: List[Dict[str, Any]] = []
    best_sol = None
    best_err = 1e9
    best_psi = psi_cur

    def _young_steady_freq(bsol_in) -> Dict[str, Any]:
        p_in = bsol_in.sol.params
        rng = np.random.default_rng(202601)
        T_steady, burn = 600, 120
        T_tot = T_steady + burn
        u_eps = rng.standard_normal(T_tot)
        eta_eps = rng.standard_normal(T_tot)
        freq_all, dp_all, up_all, c_all = [], [], [], []
        for sign in (1.0, -1.0):
            dS = np.empty(T_tot, dtype=np.float64)
            zt = p_in.mu
            for t in range(T_tot):
                zt = (1.0 - p_in.rho_z) * p_in.mu + p_in.rho_z * zt + sign * p_in.sigma_u * u_eps[t]
                dS[t] = zt + sign * p_in.sigma_eta * eta_eps[t]
            sim = simulate_behavioral_young_path(bsol_in, dS, n_burn=120, n_rp_hist=n_rp_hist)
            freq_all.append(sim["freq"][burn:])
            dp_all.append(sim["mean_abs_dp"][burn:])
            up_all.append(sim["frac_up"][burn:])
            c_all.append(sim["c"][burn:])
        return {
            "freq_monthly_pct": round(float(np.mean(np.concatenate(freq_all))) * 100.0, 3),
            "mean_abs_dp_pct": round(float(np.mean(np.concatenate(dp_all))) * 100.0, 3),
            "frac_up_pct": round(float(np.mean(np.concatenate(up_all))) * 100.0, 2),
            "var_c_x1e4": round(float(np.var(np.concatenate(c_all), ddof=1)) * 1e4, 4),
        }

    # Log-log secant search in psi_rev (converges in 2-4 solves!)
    for it in range(5):
        bp = BehavioralGE4DParams(variant="re", ge=model_c_rho099_params(psi_rev=psi_cur), theta_diag=0.0, m_cog=1.0)
        bsol = solve_behavioral_ge_4d(bp, verbose=False)
        st_y = _young_steady_freq(bsol)
        f_obs = st_y["freq_monthly_pct"] / 100.0
        err_pct = abs(st_y["freq_monthly_pct"] - target_freq_pct)
        cal_hist.append({
            "iter": it + 1,
            "psi_rev": round(psi_cur, 6),
            "menu_cost_usd_equiv": round(psi_cur * 100_000.0, 1),
            "freq_Q_pct": round(bsol.freq_Q * 100.0, 3),
            "freq_young_pct": st_y["freq_monthly_pct"],
            "var_c_x1e4": st_y["var_c_x1e4"],
            "solve_s": round(bsol.sol.solve_seconds, 1),
        })
        print(
            f"  [iter {it+1}] psi_rev={psi_cur:.6f} (${psi_cur*1e5:,.0f}) -> "
            f"freq_young={st_y['freq_monthly_pct']:.3f}% (freq_Q={bsol.freq_Q*100:.3f}%), "
            f"|dp|={st_y['mean_abs_dp_pct']:.2f}%, VarC={st_y['var_c_x1e4']:.4f} ({bsol.sol.solve_seconds:.1f}s)",
            flush=True,
        )
        if err_pct < best_err:
            best_err = err_pct
            best_sol = (bsol, st_y)
            best_psi = psi_cur
        if err_pct <= tol_pct:
            break
        pts.append((psi_cur, f_obs))
        # Pick closest bracketing or last two points for log-log secant
        pts_sorted = sorted(pts, key=lambda x: abs(x[1] - target_f))
        p1, f1 = pts_sorted[0]
        p2, f2 = pts_sorted[1]
        if abs(math.log(max(f2, 1e-6) / max(f1, 1e-6))) > 1e-5:
            slope = math.log(p2 / p1) / math.log(f2 / f1)
            psi_next = p1 * ((target_f / f1) ** slope)
        else:
            psi_next = psi_cur * ((target_f / f_obs) ** (1.0 / alpha_init))
        psi_cur = float(np.clip(psi_next, 0.0025, 0.0450))

    assert best_sol is not None
    bsol_c, st_young = best_sol
    p_cal = bsol_c.sol.params

    # Solve 11-point discrete menu at best_psi for C2 & RE-Grid-2D apples-to-apples comparison
    bp_disc = BehavioralGE4DParams(
        variant="re", ge=replace(p_cal, action_mode="discrete_11"), theta_diag=0.0, m_cog=1.0
    )
    bsol_d = solve_behavioral_ge_4d(bp_disc, verbose=False)

    # 1. Monetary IRF (+1% permanent dlog S_0, H=72)
    H = 72
    ds_base = np.full(H, p_cal.mu, dtype=np.float64)
    ds_mon = ds_base.copy()
    ds_mon[0] += 0.01
    yb = simulate_behavioral_young_path(bsol_c, ds_base, n_rp_hist=n_rp_hist)
    ym = simulate_behavioral_young_path(bsol_c, ds_mon, n_rp_hist=n_rp_hist)
    irf_c = 100.0 * (ym["c"] - yb["c"])
    mon_irf = {
        "impact_pct": round(float(irf_c[0]), 4),
        "cum_mult_36m": round(float(np.sum(irf_c[:36])), 4),
        "cum_mult_60m": round(float(np.sum(irf_c[:60])), 4),
        "cum_pos_60m": round(float(np.sum(np.maximum(irf_c[:60], 0.0))), 4),
        "half_life_months": round(float(_compute_half_life(irf_c)), 3),
    }

    # 2. Common cost pass-through (+-5%, +-10%) & Policy B (Phased 4x2.5%)
    cost_res: Dict[str, Any] = {}
    for label, w_tot, tau in (
        ("+5%", 0.05, np.full(H, 0.05, dtype=np.float64)),
        ("-5%", -0.05, np.full(H, -0.05, dtype=np.float64)),
        ("oneshot_+10%", 0.10, np.full(H, 0.10, dtype=np.float64)),
        ("oneshot_-10%", -0.10, np.full(H, -0.10, dtype=np.float64)),
        ("phased_4x+2.5%", 0.10, _build_phased_cost_path(0.10, H)),
        ("phased_4x-2.5%", -0.10, _build_phased_cost_path(-0.10, H)),
    ):
        ys = simulate_behavioral_young_path(bsol_c, ds_base, common_cost_path=tau, n_rp_hist=n_rp_hist)
        cost_res[label] = _summarize_cost_path(ys, yb, w_tot)
    cost_res["asym_5pct_h0"] = round(cost_res["+5%"]["pt_h0_pct"] / max(cost_res["-5%"]["pt_h0_pct"], 1e-6), 3)
    cost_res["asym_10pct_h0"] = round(
        cost_res["oneshot_+10%"]["pt_h0_pct"] / max(cost_res["oneshot_-10%"]["pt_h0_pct"], 1e-6), 3
    )
    cost_res["phased_asym_mean12m"] = round(
        cost_res["phased_4x+2.5%"]["pt_mean_12m_pct"] / max(cost_res["phased_4x-2.5%"]["pt_mean_12m_pct"], 1e-6), 3
    )
    cost_res["phased_vs_oneshot_output_loss_ratio_24m"] = round(
        cost_res["phased_4x+2.5%"]["cum_output_loss_24m_pct_yr"]
        / max(cost_res["oneshot_+10%"]["cum_output_loss_24m_pct_yr"], 1e-6),
        3,
    )

    # 3. Policy A: 6pp Disinflation Cold Turkey vs 12m Gradualism
    T_high, T_post = 120, 72
    ds_norm, ds_cold, ds_grad = _build_disinf_paths(p_cal.mu, T_high, T_post)
    yn = simulate_behavioral_young_path(bsol_c, ds_norm, n_rp_hist=n_rp_hist)
    yc = simulate_behavioral_young_path(bsol_c, ds_cold, n_rp_hist=n_rp_hist)
    yg = simulate_behavioral_young_path(bsol_c, ds_grad, n_rp_hist=n_rp_hist)
    cold_s = _summarize_disinf_pair(yc["c"], yc["pi"], yn["c"], p_cal.mu, T_high)
    grad_s = _summarize_disinf_pair(yg["c"], yg["pi"], yn["c"], p_cal.mu, T_high)

    # 4. Pre-announced +10% cost shock C2 (discrete_11 apples-to-apples)
    c2_disc = run_preannounced_cost_c2_test(p_cal, theta_diag=0.0, m_cog=1.0, action_mode="discrete_11")
    c2_cum_pp = round(float(c2_disc["cross_section_pre_shock"]["cum_excess_infl_pp"]), 4)

    # 5. Cross-check on 11-gap RE-Grid-2D engine (gives exact kurtosis_all2016 too!)
    ref_G_cal = (bsol_c.sol.G_surf, bsol_c.sol.z_grid, bsol_c.sol.rad_grid)
    re_grid_2d = build_re_grid_2d_policy(bsol_c, bsol_d.sol.EV, gap_grid=GRID2D_GAP_11)
    ev_re_2d = evaluate_grid2d_battery(re_grid_2d, p_cal, ref_G_cal, T_steady=600, burn=120, n_rp_hist=321)

    out = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "target_freq_monthly_pct": round(target_freq_pct, 3),
            "achieved_freq_young_pct": st_young["freq_monthly_pct"],
            "psi_rev_matched": round(best_psi, 6),
            "menu_cost_usd_equiv": round(best_psi * 100_000.0, 1),
            "n_rp_hist": n_rp_hist,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "calibration_history": cal_hist,
        "steady_continuous_young": {
            **st_young,
            "freq_Q_pct": round(bsol_c.freq_Q * 100.0, 3),
            "kurtosis_all2016_grid2d": ev_re_2d["steady"]["kurtosis_all2016"],
        },
        "monetary_irf": mon_irf,
        "common_cost_and_policy_b": cost_res,
        "disinflation_policy_a": {
            "cold_turkey": cold_s,
            "gradual_12m": grad_s,
            "gradual_minus_cold_drop_pp": round(
                grad_s["peak_to_trough_drop_pp"] - cold_s["peak_to_trough_drop_pp"], 4
            ),
            "gradual_over_cold_sr60": round(grad_s["sr_T60"] / max(cold_s["sr_T60"], 1e-6), 3),
        },
        "c2_preannounced_discrete_11": {
            "cum_excess_infl_3m_pp": c2_cum_pp,
            "excess_infl_path_pp": [round(float(x), 4) for x in c2_disc["cross_section_pre_shock"]["excess_infl_path_pp"]],
        },
        "re_grid_2d_crosscheck": ev_re_2d,
    }
    out_re_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n[re-freq-matched DONE] psi_rev={best_psi:.5f} (${best_psi*1e5:,.0f}) | "
        f"freq={st_young['freq_monthly_pct']:.2f}% (target {target_freq_pct:.2f}%), "
        f"|dp|={st_young['mean_abs_dp_pct']:.2f}%, Kurt={ev_re_2d['steady']['kurtosis_all2016']:.2f}, "
        f"V(C)={st_young['var_c_x1e4']:.4f} | IRF 36m={mon_irf['cum_mult_36m']:.3f}, HL={mon_irf['half_life_months']:.2f}m | "
        f"±5%={cost_res['asym_5pct_h0']:.2f}x, ±10%={cost_res['asym_10pct_h0']:.2f}x | "
        f"C2={c2_cum_pp:+.3f}pp | Cold(drop/SR60)={cold_s['peak_to_trough_drop_pp']:.3f}/{cold_s['sr_T60']:.3f} vs "
        f"Grad12m={grad_s['peak_to_trough_drop_pp']:.3f}/{grad_s['sr_T60']:.3f} -> {out_re_path}",
        flush=True,
    )
    return out


# =============================================================================
# Mode 8: $2,117 清洗版主线汇总审计 (--mode compile-audit-2117)
# =============================================================================


def run_compile_audit_2117(
    model: str = "deepseek-v4-pro",
    thinking_level: str = "MEDIUM",
    neutral_acct: bool = False,
) -> Dict[str, Any]:
    _assert_clean_prompts()
    f2d_p = FULL_2D_2117_HIGH_PATH if neutral_acct else FULL_2D_2117_PATH
    c2_p = C2_2117_HIGH_PATH if neutral_acct else C2_2117_PATH
    dis_p = DISINF_24M_2117_HIGH_PATH if neutral_acct else DISINF_24M_2117_PATH
    re_p = RE_FREQ_MATCHED_HIGH_PATH if neutral_acct else RE_FREQ_MATCHED_PATH
    sum_p = MASTER_2117_HIGH_SUMMARY_PATH if neutral_acct else MASTER_2117_SUMMARY_PATH
    req_files = [PURE_POLICY_PATH, f2d_p, MODEL_D_CGK_PATH, c2_p, dis_p, re_p]
    missing = [str(p) for p in req_files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required $2,117 result files: {missing}")

    pure_p = json.loads(PURE_POLICY_PATH.read_text(encoding="utf-8"))
    full2d = json.loads(f2d_p.read_text(encoding="utf-8"))
    md_cgk = json.loads(MODEL_D_CGK_PATH.read_text(encoding="utf-8"))
    c2 = json.loads(c2_p.read_text(encoding="utf-8"))
    dis24 = json.loads(dis_p.read_text(encoding="utf-8"))
    re_fm = json.loads(re_p.read_text(encoding="utf-8"))
    ge5 = json.loads(SUMMARY_5WAY_PATH.read_text(encoding="utf-8"))

    # Ground-truth audit directly from raw JSONL caches (immune to cache-hit zeroing!)
    tag_md = _model_tag(model, "MEDIUM")
    cache_audits = {
        "model_d_draw1_cgk": _audit_cache_jsonl(f"master_model_d_cgk_{tag_md}", model),
        "model_d_draw2": _audit_cache_jsonl(f"master_model_d_draw2_{tag_md}", model),
        "probe_2117": _audit_cache_jsonl(_probe_cache_name(model, thinking_level, 2117.0, neutral_acct), model),
        "grid2d_2117": _audit_cache_jsonl(_grid_cache_name(model, thinking_level, 2117.0, neutral_acct), model),
        "c2_2117": _audit_cache_jsonl(_c2_cache_name(model, thinking_level, 2117.0, neutral_acct), model),
        "disinf24m_2117": _audit_cache_jsonl(_disinf_cache_name(model, thinking_level, 2117.0, neutral_acct), model),
    }
    total_calls_cache = sum(int(v["n_lines"]) for v in cache_audits.values() if v["exists"])
    total_ok_cache = sum(int(v["n_ok"]) for v in cache_audits.values() if v["exists"])
    total_err_cache = sum(int(v["n_err"]) for v in cache_audits.values() if v["exists"])
    total_cost_cache = round(sum(float(v["est_cost_usd"]) for v in cache_audits.values() if v["exists"]), 4)
    new_2117_calls = sum(
        int(cache_audits[k]["n_lines"])
        for k in ("model_d_draw2", "probe_2117", "grid2d_2117", "c2_2117", "disinf24m_2117")
        if cache_audits[k]["exists"]
    )
    new_2117_cost = round(
        sum(
            float(cache_audits[k]["est_cost_usd"])
            for k in ("model_d_draw2", "probe_2117", "grid2d_2117", "c2_2117", "disinf24m_2117")
            if cache_audits[k]["exists"]
        ),
        4,
    )

    ok_rates = {
        "full_2d_grid": float(full2d["meta"]["grid_ok_rate"]),
        "model_d_draw1": float(md_cgk["deepseek_model_d_rho099"]["ok_rate"]),
        "cgk_clean": float(md_cgk["deepseek_cgk_2018_clean"]["ok_rate"]),
        "c2_preannounced": float(c2["meta"]["ok_rate"]),
    }
    if "deepseek_model_d_rho099_draw2" in md_cgk:
        ok_rates["model_d_draw2"] = float(md_cgk["deepseek_model_d_rho099_draw2"]["ok_rate"])

    # Check for any NaN/Inf across core numbers
    def _has_bad_float(obj: Any) -> bool:
        if isinstance(obj, float):
            return not math.isfinite(obj)
        if isinstance(obj, dict):
            return any(_has_bad_float(v) for v in obj.values())
        if isinstance(obj, list):
            return any(_has_bad_float(v) for v in obj)
        return False

    has_nan = any(
        _has_bad_float(x)
        for x in (
            full2d["llm_2d_nonlinear_c1"],
            full2d["policy_counterfactuals_2d"],
            c2["cross_section_pre_shock"],
            dis24["online_24m_disinflation"],
            re_fm["steady_continuous_young"],
            re_fm["monetary_irf"],
        )
    )
    ds_freq = float(full2d["llm_2d_nonlinear_c1"]["steady"]["freq_monthly_pct"])
    re_fm_freq = float(re_fm["steady_continuous_young"]["freq_monthly_pct"])

    audit = {
        "prompts_clean_verified": True,
        "menu_cost_usd": 2117.0,
        "cache_audits": cache_audits,
        "total_calls_all_2117_caches": total_calls_cache,
        "total_ok_all_2117_caches": total_ok_cache,
        "total_errors_all_2117_caches": total_err_cache,
        "total_cost_all_2117_usd": total_cost_cache,
        "new_plan08_calls": new_2117_calls,
        "new_plan08_cost_usd": new_2117_cost,
        "ok_rates": ok_rates,
        "min_ok_rate": min(ok_rates.values()),
        "has_nan_or_inf": has_nan,
        "deepseek_freq_monthly_pct": round(ds_freq, 3),
        "re_freq_matched_pct": round(re_fm_freq, 3),
        "freq_match_gap_pp": round(abs(ds_freq - re_fm_freq), 3),
        "all_hard_gates_pass": bool(
            total_err_cache == 0
            and min(ok_rates.values()) >= 0.99
            and (not has_nan)
            and abs(ds_freq - re_fm_freq) <= 0.15
        ),
    }

    master = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "audit": audit,
        },
        "pure_theory_ge_v3": {
            skey: {
                "psi_rev": ge5[skey]["calibration"]["psi_rev"],
                "freq_pct": ge5[skey]["steady_continuous"]["f_a_monthly"] * 100.0,
                "var_c_x1e4": ge5[skey]["steady_continuous"]["var_c_x1e4"],
                "irf_36m": ge5[skey]["monetary_irf"]["cum_output_mult_36m"],
                "irf_60m": ge5[skey]["monetary_irf"]["cum_output_mult_60m"],
                "irf_hl": ge5[skey]["monetary_irf"]["half_life_months"],
                "disinf_drop_pp": ge5[skey]["disinflation_6pp"]["peak_to_trough_drop_pct"],
                "disinf_exc_pi12_pp": ge5[skey]["disinflation_6pp"]["cum_excess_pi_12m_pct"],
                "disinf_sr60": ge5[skey]["disinflation_6pp"]["sacrifice_ratio_by_truncation"]["T60"],
                "beta_cg_rho099": ge5[skey]["expectation_regressions"]["model_d_rho099_matched"]["k3_quarterly"]["beta_cg"]["mean"],
                "beta_ind_fe_rho099": ge5[skey]["expectation_regressions"]["model_d_rho099_matched"]["k3_quarterly"]["beta_ind_fe"]["mean"],
                "c1_ratio": ge5[skey]["c1_extrapolation"]["mean_beh_over_re_revision_ratio"],
                "c2_cum_pp": pure_p["variants"][skey]["c2_preannounced_cum_pp"],
                "asym_5pct": ge5[skey]["common_cost_tariffs"]["asymmetry_5pct_h0_ratio"],
                "asym_10pct": ge5[skey]["common_cost_tariffs"]["asymmetry_10pct_h0_ratio"],
                "policy_counterfactuals": pure_p["variants"][skey],
            }
            for _, skey in PURE_THEORY_VARIANTS
        },
        "re_freq_matched": re_fm,
        "deepseek_2117_clean": {
            "menu_cost_usd": 2117.0,
            "psi_rev": 0.02117,
            "steady_nl": full2d["llm_2d_nonlinear_c1"]["steady"],
            "monetary_irf_nl": full2d["llm_2d_nonlinear_c1"]["monetary_irf"],
            "common_cost_nl": full2d["llm_2d_nonlinear_c1"]["common_cost"],
            "disinf_surrogate_nl": full2d["llm_2d_nonlinear_c1"]["disinflation_6pp"],
            "steady_lin": full2d["llm_2d_linear_c1"]["steady"],
            "monetary_irf_lin": full2d["llm_2d_linear_c1"]["monetary_irf"],
            "c1_clean": full2d["c1_clean"],
            "mod_b_pe_clean": full2d["mod_b_pe_clean"],
            "ss_summary_at_336": full2d["ss_summary_at_336"],
            "ss_summary_all_f12": full2d.get("ss_summary_all_f12", {}),
            "model_d_draw1": md_cgk["deepseek_model_d_rho099"],
            "model_d_draw2": md_cgk.get("deepseek_model_d_rho099_draw2"),
            "model_d_pooled64q": md_cgk.get("deepseek_model_d_rho099_pooled64q"),
            "model_d_paired_pooled64q": md_cgk.get("paired_theory_pooled64q"),
            "cgk_2018_clean": md_cgk["deepseek_cgk_2018_clean"],
            "c2_preannounced": c2["cross_section_pre_shock"],
            "disinf_24m_online": dis24["online_24m_disinflation"],
            "disinf_24m_comparison": dis24["comparison"],
            "policy_counterfactuals_2d": full2d["policy_counterfactuals_2d"],
        },
    }
    sum_p.write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== [compile-audit-2117] ===", flush=True)
    print(json.dumps(audit, indent=2, ensure_ascii=False), flush=True)
    print(f"Saved -> {sum_p}", flush=True)
    return master


# =============================================================================
# Mode 7: 汇总审计全部 6 份产物并生成 master_table_summary.json (--mode compile-audit)
# =============================================================================


def run_compile_audit() -> Dict[str, Any]:
    _assert_clean_prompts()
    req_files = [PURE_POLICY_PATH, CALIB_PATH, FULL_2D_PATH, MODEL_D_CGK_PATH, C2_PATH, DISINF_24M_PATH]
    missing = [str(p) for p in req_files if not p.exists()]
    if missing:
        raise FileNotFoundError(f"Missing required result files: {missing}")

    pure_p = json.loads(PURE_POLICY_PATH.read_text(encoding="utf-8"))
    calib = json.loads(CALIB_PATH.read_text(encoding="utf-8"))
    full2d = json.loads(FULL_2D_PATH.read_text(encoding="utf-8"))
    md_cgk = json.loads(MODEL_D_CGK_PATH.read_text(encoding="utf-8"))
    c2 = json.loads(C2_PATH.read_text(encoding="utf-8"))
    dis24 = json.loads(DISINF_24M_PATH.read_text(encoding="utf-8"))
    ge5 = json.loads(SUMMARY_5WAY_PATH.read_text(encoding="utf-8"))

    # Optional legacy comparison files (read-only)
    ds_old = json.loads((OUT_DIR / "stage2_6way_ge_deepseek-v4-pro_medium.json").read_text(encoding="utf-8"))
    gem_old = json.loads((OUT_DIR / "stage2_6way_ge_gemini-4-carbon_medium.json").read_text(encoding="utf-8"))
    gem_rev = json.loads((OUT_DIR / "stage2_revised_probe_gemini-4-carbon_medium.json").read_text(encoding="utf-8"))

    total_errors = (
        int(calib["meta"]["total_errors"])
        + int(full2d["meta"]["total_errors"])
        + int(md_cgk["meta"]["api_stats"]["errors"])
        + int(c2["meta"]["api_stats"]["errors"])
        + int(dis24["meta"]["api_stats"]["errors"])
    )
    total_calls = (
        int(calib["meta"]["total_api_calls"])
        + int(full2d["meta"]["total_api_calls"])
        + int(md_cgk["meta"]["api_stats"]["api_calls"])
        + int(c2["meta"]["api_stats"]["api_calls"])
        + int(dis24["meta"]["api_stats"]["api_calls"])
    )
    total_cost = round(
        float(calib["meta"]["total_est_cost_usd"])
        + float(full2d["meta"]["total_est_cost_usd"])
        + float(md_cgk["meta"]["api_stats"]["est_cost_usd"])
        + float(c2["meta"]["api_stats"]["est_cost_usd"])
        + float(dis24["meta"]["api_stats"]["est_cost_usd"]),
        4,
    )
    ok_rates = {
        "full_2d_grid": float(full2d["meta"]["grid_ok_rate"]),
        "model_d_rho099": float(md_cgk["deepseek_model_d_rho099"]["ok_rate"]),
        "cgk_clean": float(md_cgk["deepseek_cgk_2018_clean"]["ok_rate"]),
        "c2_preannounced": float(c2["meta"]["ok_rate"]),
    }
    full_freq = float(full2d["llm_2d_nonlinear_c1"]["steady"]["freq_monthly_pct"])

    audit = {
        "prompts_clean_verified": True,
        "total_api_calls": total_calls,
        "total_errors": total_errors,
        "total_est_cost_usd": total_cost,
        "ok_rates": ok_rates,
        "min_ok_rate": min(ok_rates.values()),
        "menu_cost_usd_star": float(calib["menu_cost_usd_star"]),
        "full_2d_freq_monthly_pct": round(full_freq, 3),
        "freq_in_target_band_82_92": bool(8.20 <= full_freq <= 9.20),
        "all_hard_gates_pass": bool(
            total_errors == 0 and min(ok_rates.values()) >= 0.99 and (8.20 <= full_freq <= 9.20)
        ),
    }

    master = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "audit": audit,
        },
        "pure_theory_ge_v3": {
            skey: {
                "psi_rev": ge5[skey]["calibration"]["psi_rev"],
                "freq_pct": ge5[skey]["steady_continuous"]["f_a_monthly"] * 100.0,
                "var_c_x1e4": ge5[skey]["steady_continuous"]["var_c_x1e4"],
                "irf_36m": ge5[skey]["monetary_irf"]["cum_output_mult_36m"],
                "irf_60m": ge5[skey]["monetary_irf"]["cum_output_mult_60m"],
                "irf_hl": ge5[skey]["monetary_irf"]["half_life_months"],
                "disinf_drop_pp": ge5[skey]["disinflation_6pp"]["peak_to_trough_drop_pct"],
                "disinf_exc_pi12_pp": ge5[skey]["disinflation_6pp"]["cum_excess_pi_12m_pct"],
                "disinf_sr60": ge5[skey]["disinflation_6pp"]["sacrifice_ratio_by_truncation"]["T60"],
                "beta_cg_rho099": ge5[skey]["expectation_regressions"]["model_d_rho099_matched"]["k3_quarterly"]["beta_cg"]["mean"],
                "beta_ind_fe_rho099": ge5[skey]["expectation_regressions"]["model_d_rho099_matched"]["k3_quarterly"]["beta_ind_fe"]["mean"],
                "c1_ratio": ge5[skey]["c1_extrapolation"]["mean_beh_over_re_revision_ratio"],
                "c2_cum_pp": pure_p["variants"][skey]["c2_preannounced_cum_pp"],
                "asym_5pct": ge5[skey]["common_cost_tariffs"]["asymmetry_5pct_h0_ratio"],
                "asym_10pct": ge5[skey]["common_cost_tariffs"]["asymmetry_10pct_h0_ratio"],
                "policy_counterfactuals": pure_p["variants"][skey],
            }
            for _, skey in PURE_THEORY_VARIANTS
        },
        "deepseek_recalibrated": {
            "menu_cost_usd_star": calib["menu_cost_usd_star"],
            "psi_rev_star": calib["psi_rev_star"],
            "calibration": calib,
            "steady_nl": full2d["llm_2d_nonlinear_c1"]["steady"],
            "monetary_irf_nl": full2d["llm_2d_nonlinear_c1"]["monetary_irf"],
            "common_cost_nl": full2d["llm_2d_nonlinear_c1"]["common_cost"],
            "disinf_surrogate_nl": full2d["llm_2d_nonlinear_c1"]["disinflation_6pp"],
            "steady_lin": full2d["llm_2d_linear_c1"]["steady"],
            "monetary_irf_lin": full2d["llm_2d_linear_c1"]["monetary_irf"],
            "c1_clean": full2d["c1_clean"],
            "mod_b_pe_clean": full2d["mod_b_pe_clean"],
            "model_d_rho099": md_cgk["deepseek_model_d_rho099"],
            "model_d_paired_theory": md_cgk["paired_theory_same_draw"],
            "cgk_2018_clean": md_cgk["deepseek_cgk_2018_clean"],
            "c2_preannounced": c2["cross_section_pre_shock"],
            "disinf_24m_online": dis24["online_24m_disinflation"],
            "policy_counterfactuals_2d": full2d["policy_counterfactuals_2d"],
        },
        "legacy_uncalibrated_refs": {
            "deepseek_old_2117": ds_old["llm_2d_nonlinear_c1"],
            "gemini_old_2117": gem_old["llm_2d_nonlinear_c1"],
            "gemini_old_c1": gem_rev["c1_revised"],
        },
    }
    MASTER_SUMMARY_PATH.write_text(json.dumps(master, indent=2, ensure_ascii=False), encoding="utf-8")
    print("=== [compile-audit] ===", flush=True)
    print(json.dumps(audit, indent=2, ensure_ascii=False), flush=True)
    print(f"Saved -> {MASTER_SUMMARY_PATH}", flush=True)
    return master


def main() -> None:
    ap = argparse.ArgumentParser(description="MenuLLM DeepSeek Master Table Completion & Pure-Theory Alignment Runner")
    ap.add_argument(
        "--mode",
        choices=[
            "pure-theory-policy",
            "calibrate",
            "full-2d",
            "model-d-cgk",
            "model-d-pooled",
            "c2-preannounced",
            "disinf-24m",
            "online-irf-12m",
            "re-freq-matched",
            "compile-audit",
            "compile-audit-2117",
        ],
        required=True,
    )
    ap.add_argument("--model", type=str, default="deepseek-v4-pro")
    ap.add_argument("--thinking-level", type=str, default="MEDIUM", choices=["NONE", "LOW", "MEDIUM", "HIGH"])
    ap.add_argument("--menu-cost-usd", type=float, default=None)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--reps", type=int, default=None)
    ap.add_argument("--sample-only", action="store_true")
    ap.add_argument("--target-freq", type=float, default=None)
    ap.add_argument("--neutral-acct", action="store_true")
    args = ap.parse_args()

    if args.mode == "pure-theory-policy":
        run_pure_theory_policy()
    elif args.mode == "calibrate":
        run_calibrate(
            model=args.model,
            thinking_level=args.thinking_level,
            reps=args.reps or 2,
            workers=args.workers,
        )
    elif args.mode == "full-2d":
        run_full_2d(
            model=args.model,
            thinking_level=args.thinking_level,
            menu_cost_usd=args.menu_cost_usd,
            reps_grid=args.reps or 2,
            workers=args.workers,
            neutral_acct=args.neutral_acct,
        )
    elif args.mode == "model-d-cgk":
        run_model_d_cgk(
            model=args.model,
            thinking_level=args.thinking_level,
            workers=args.workers,
        )
    elif args.mode == "model-d-pooled":
        run_model_d_pooled(
            model=args.model,
            thinking_level=args.thinking_level,
            workers=args.workers,
        )
    elif args.mode == "c2-preannounced":
        run_c2_preannounced(
            model=args.model,
            thinking_level=args.thinking_level,
            menu_cost_usd=args.menu_cost_usd,
            reps=args.reps or 2,
            workers=args.workers,
            sample_only=args.sample_only,
            neutral_acct=args.neutral_acct,
        )
    elif args.mode == "disinf-24m":
        run_disinf_24m(
            model=args.model,
            thinking_level=args.thinking_level,
            menu_cost_usd=args.menu_cost_usd,
            reps=args.reps or 5,
            workers=min(args.workers, 10),
            neutral_acct=args.neutral_acct,
        )
    elif args.mode == "online-irf-12m":
        run_online_irf_12m(
            model=args.model,
            thinking_level=args.thinking_level,
            menu_cost_usd=args.menu_cost_usd,
            reps=args.reps or 3,
            workers=min(args.workers, 6),
            neutral_acct=args.neutral_acct,
        )
    elif args.mode == "re-freq-matched":
        run_re_freq_matched(target_freq_pct=args.target_freq, neutral_acct=args.neutral_acct)
    elif args.mode == "compile-audit-2117":
        run_compile_audit_2117(
            model=args.model, thinking_level=args.thinking_level, neutral_acct=args.neutral_acct
        )
    else:
        run_compile_audit()


if __name__ == "__main__":
    main()
