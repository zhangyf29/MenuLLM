"""
MenuLLM — 赛道一（SPP v4.1 版本 B）跨模型家族统一一般均衡评估器（Zero-API）
==========================================================================
严格加载：
  1. 封版纯理论四基准（ge_v4_master_summary.json + ge_v4_policies.npz + pure_theory_track1_extensions_v4.json）
  2. 步骤 6A 方案 A（版本 B：$2,133 + 9 档表 + 纯现状毛利行）DeepSeek & Gemini 无损缓存

全零 API 在 100% 同构的双群体异质 CES 一般均衡 Young 2D 引擎上，唯一校准人口权重
lam_pro in [0, 1] 对齐 NS (2010) 稳态月频 8.70%，输出全部 10 项赛道一宏观与动态指标
（含高通胀变陡、货币扩缩不对称、大小冲击非线性、Werning 预期传递、共同成本不对称、
C1 切换、C2 硬预告与央行自然语言沟通反事实）并与 RE / CD / DE / DE+CD 并列成表。
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

CODE_DIR = pathlib.Path(__file__).resolve().parent
OUT_DIR = CODE_DIR.parent / "实验输出"
CACHE_DIR = OUT_DIR / "llm_cache"
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from behavioral_ge_solver import (
    C1_HISTORIES,
    _compute_half_life,
    forecast_12m_behavioral,
    model_c_rho099_params,
)
from ge_4d_persistent_solver import (
    _interp2_surf,
    _solve_period_clearing,
    _tauchen_1d,
    compute_steady_state,
    solve_public_kalman,
)
from prompts_natural import FORMAL_MENU_COST_USD, audit_cot_mode
from run_deepseek_natural_explore import (
    CONT_MENU_ARR,
    ContinuousFreeGrid2DPolicy,
    _pav_isotonic_nondecreasing,
)
from run_track1_pilot_v41 import (
    C2_CORE_GAPS,
    C2_LEADS,
    CB_KEY_MONTHS,
    FORMAL_BETAC_DC_2,
    FORMAL_BETAC_F12_2,
    SKEL_A_3,
    SKEL_BETAC_GAP_4,
    SKEL_F12_3,
    SKEL_GAP_6,
    build_grid_cells_for_tier,
    get_grid_axes,
)
from sim_harness import (
    LinearExtrapolationExp,
    NonlinearC1Exp,
    _interp_ss_at_f12_a,
    _precompute_a_interp,
    _young_2d_price_residual,
    _young_2d_push_and_moments,
)
from eval_pure_theory_track1_extensions import load_ge_v4_variant
from ge_4d_persistent_solver import build_policy_tensors
from stage3_experiments import _bins_stats


def _load_jsonl_by_task(path: pathlib.Path) -> Tuple[Dict[str, List[Dict[str, Any]]], List[Dict[str, Any]]]:
    """加载 JSONL 缓存并按 (task_id, rep_idx) 去重（保留最新有效记录），防止补跑造成重复计权。"""
    dedup_ok: Dict[Tuple[str, int], Dict[str, Any]] = {}
    all_recs: List[Dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        all_recs.append(r)
        if r.get("ok") and r.get("parsed"):
            dedup_ok[(str(r["task_id"]), int(r.get("rep_idx", 0)))] = r
    by_id: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for (tid, _rep), rec in sorted(dedup_ok.items()):
        by_id[tid].append(rec)
    return by_id, all_recs


def _compute_pure_theory_kurtosis(variant: str, master_v4: Dict[str, Any], npz: Any) -> float:
    """从封版 ge_v4_policies.npz 的遍历稳态分布 M_erg_hist 精确计算纯理论调幅峰度（零硬编码）。"""
    bsol = load_ge_v4_variant(variant, master_v4, npz)
    sol = bsol.sol
    pol = build_policy_tensors(sol)
    M = sol.M_erg_hist
    na, nrp = M.shape
    rp_hist = np.linspace(sol.rp_grid[0], sol.rp_grid[-1], nrp)
    M_a = np.ascontiguousarray(sol.Proba.T @ M, dtype=np.float64)
    c_ss = sol.c_ss_det
    pi_ss = sol.params.mu

    iz = max(0, min(int(np.searchsorted(sol.z_grid, pi_ss)) - 1, len(sol.z_grid) - 2))
    wz = (pi_ss - sol.z_grid[iz]) / max(float(sol.z_grid[iz + 1] - sol.z_grid[iz]), 1e-12)
    ir = max(0, min(int(np.searchsorted(sol.rad_grid, c_ss)) - 1, len(sol.rad_grid) - 2))
    wr = (c_ss - sol.rad_grid[ir]) / max(float(sol.rad_grid[ir + 1] - sol.rad_grid[ir]), 1e-12)

    def _sl(arr: np.ndarray) -> np.ndarray:
        return (
            (1.0 - wz) * (1.0 - wr) * arr[iz, ir]
            + (1.0 - wz) * wr * arr[iz, ir + 1]
            + wz * (1.0 - wr) * arr[iz + 1, ir]
            + wz * wr * arr[iz + 1, ir + 1]
        )

    W_a_rp = _sl(pol["W4"])
    Vadj_a = _sl(pol["Vadj3"])
    RPst_a = _sl(pol["RPstar3"])
    sf, s2, s4 = 0.0, 0.0, 0.0
    for ia in range(na):
        rp_pre = rp_hist - pi_ss
        w_interp = np.interp(rp_pre, sol.rp_grid, W_a_rp[ia])
        adj = Vadj_a[ia] > w_interp
        dp = RPst_a[ia] - rp_pre
        m = M_a[ia] * adj
        sf += float(np.sum(m))
        s2 += float(np.sum(m * (dp ** 2)))
        s4 += float(np.sum(m * (dp ** 4)))
    m2 = s2 / max(sf, 1e-15)
    m4 = s4 / max(sf, 1e-15)
    return round(float(m4 / max(m2 ** 2, 1e-18)), 3)


def _audit_records(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    ths = [int(r.get("thoughts_tokens", 0)) for r in recs if r.get("ok")]
    bell = sum(int(audit_cot_mode(r.get("reasoning_text") or "")["mentions_bellman"]) for r in recs)
    e43 = sum(int(audit_cot_mode(r.get("reasoning_text") or "")["derives_4_3_or_elasticity"]) for r in recs)
    ok_cnt = sum(1 for r in recs if r.get("ok"))
    return {
        "n_records": len(recs),
        "n_ok": ok_cnt,
        "median_thoughts": round(float(np.median(ths)), 1) if ths else 0.0,
        "mean_thoughts": round(float(np.mean(ths)), 1) if ths else 0.0,
        "bellman_mentions": bell,
        "e43_mentions": e43,
    }


def _detect_covered_tier(by_id: Dict[str, List[Dict[str, Any]]]) -> str:
    """自动检测当前缓存完整覆盖的最高嵌套网格层级（full > mid > skel）。"""
    for tier in ("full", "mid", "skel"):
        cells = build_grid_cells_for_tier(tier)
        if all(len(by_id.get(c.cell_id, [])) > 0 for c in cells):
            return tier
    return "skel"


class MeanPreservingPiC1Exp:
    """Layer 3 耦合行为预期器：基于已实现月度通胀 pi_hist_6m 的连续 2-3 月趋势触发（匹配 C1 提示词），
    用平滑饱和函数防止高外推斜率在稳态下大面积撞墙与向上漂移，真实刻画“单月噪声过滤 + 连续趋势外推”。"""

    def __init__(
        self,
        params: Any,
        slope_1m: float,
        slope_up_run: float,
        slope_dn_run: float,
        f12_base_pct: Optional[float] = None,
        run_thresh_m: float = 0.0012,
        max_dev_pp: float = 6.5,
    ) -> None:
        self.params = params
        self.slope_1m = float(slope_1m)
        self.slope_up_run = float(slope_up_run)
        self.slope_dn_run = float(slope_dn_run)
        self.f12_base_pct = float(1200.0 * params.mu if f12_base_pct is None else f12_base_pct)
        self.run_thresh_m = float(run_thresh_m)
        self.max_dev_pp = float(max_dev_pp)

    def predict_f12_pct(
        self,
        z_hat: float,
        pi_hist_6m: np.ndarray,
        ds_hist_6m: np.ndarray,
        upcoming_event: str = "none.",
    ) -> float:
        re_f12 = float(forecast_12m_behavioral(np.array([z_hat]), self.params, m_cog=1.0)[0]) * 100.0
        re_dev = re_f12 - 1200.0 * self.params.mu
        dev_pi = pi_hist_6m - self.params.mu
        # Consecutive recent realized-inflation run (last 2-3 months all same sign exceeding run_thresh_m)
        if re_dev > 0.0:
            min2 = float(np.min(dev_pi[-2:]))
            min3 = float(np.min(dev_pi[-3:]))
            w2 = float(np.clip((min2 - self.run_thresh_m) / max(self.run_thresh_m, 1e-6), 0.0, 1.0))
            w3 = float(np.clip((min3 - self.run_thresh_m) / max(self.run_thresh_m, 1e-6), 0.0, 1.0))
            w = 0.5 * w2 + 0.5 * w3
            slope = (1.0 - w) * self.slope_1m + w * self.slope_up_run
        elif re_dev < 0.0:
            max2 = float(np.max(dev_pi[-2:]))
            max3 = float(np.max(dev_pi[-3:]))
            w2 = float(np.clip((-max2 - self.run_thresh_m) / max(self.run_thresh_m, 1e-6), 0.0, 1.0))
            w3 = float(np.clip((-max3 - self.run_thresh_m) / max(self.run_thresh_m, 1e-6), 0.0, 1.0))
            w = 0.5 * w2 + 0.5 * w3
            slope = (1.0 - w) * self.slope_1m + w * self.slope_dn_run
        else:
            slope = self.slope_1m
        raw_dev = slope * re_dev
        # Smooth tanh saturation keeps small/moderate deviations exact while preventing 26% grid clamping
        bounded_dev = self.max_dev_pp * math.tanh(raw_dev / self.max_dev_pp)
        return float(self.f12_base_pct + bounded_dev)


def _extract_ss_params_robust_pav(
    gap_grid: np.ndarray,
    dps_tensor: Any,
    smooth_f12: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """用中点-PAV 单调保序提取 (s_L, s_U, w_L, w_U)，可选沿 f12 轴单调保序消除 reps=3 局部反转，并用稳健中位数与非越界护栏提取 (g_up, g_dn)。"""
    nf = len(dps_tensor)
    na = len(dps_tensor[0])
    ng = len(gap_grid)
    s_L = np.empty((nf, na), dtype=np.float64)
    s_U = np.empty((nf, na), dtype=np.float64)
    w_L = np.empty((nf, na), dtype=np.float64)
    w_U = np.empty((nf, na), dtype=np.float64)
    g_up = np.empty((nf, na), dtype=np.float64)
    g_dn = np.empty((nf, na), dtype=np.float64)

    for jf in range(nf):
        for ja in range(na):
            p_up_raw = np.zeros(ng, dtype=np.float64)
            p_dn_raw = np.zeros(ng, dtype=np.float64)
            up_targets: List[List[float]] = [[] for _ in range(ng)]
            dn_targets: List[List[float]] = [[] for _ in range(ng)]
            for jg in range(ng):
                vals = dps_tensor[jf][ja][jg]
                if not vals:
                    continue
                ups = [v for v in vals if v > 1e-4]
                dns = [v for v in vals if v < -1e-4]
                p_up_raw[jg] = len(ups) / len(vals)
                p_dn_raw[jg] = len(dns) / len(vals)
                up_targets[jg] = [float(gap_grid[jg]) + float(v) for v in ups]
                dn_targets[jg] = [float(gap_grid[jg]) + float(v) for v in dns]

            # Upward branch (decreasing in gap); cap logistic width at 0.0105 so skel/mid share grid-invariant kernel
            p_up = _pav_isotonic_nondecreasing(p_up_raw[::-1])[::-1]
            if p_up[0] < 0.5:
                sL_val, wL_val = float(gap_grid[0]) - 0.01, 0.0
            elif p_up[-1] >= 0.5:
                sL_val, wL_val = float(gap_grid[-1]), 0.0
            else:
                eq_h = [k for k in range(ng) if abs(p_up[k] - 0.5) < 1e-9]
                if len(eq_h) >= 2:
                    sL_val = float(0.5 * (gap_grid[eq_h[0]] + gap_grid[eq_h[-1]]))
                    wL_val = min(0.0105, max(0.004, 0.35 * float(gap_grid[eq_h[-1]] - gap_grid[eq_h[0]])))
                else:
                    sL_val, wL_val = float(gap_grid[0]), 0.0
                    for k in range(ng - 1):
                        if p_up[k] >= 0.5 and p_up[k + 1] < 0.5:
                            t = (0.5 - p_up[k]) / min(p_up[k + 1] - p_up[k], -1e-9)
                            sL_val = float(gap_grid[k] + t * (gap_grid[k + 1] - gap_grid[k]))
                            if (0.05 < p_up[k] < 0.95) or (0.05 < p_up[k + 1] < 0.95):
                                wL_val = min(0.0105, max(0.004, 0.35 * float(gap_grid[k + 1] - gap_grid[k])))
                            break

            # Downward branch (increasing in gap)
            p_dn = _pav_isotonic_nondecreasing(p_dn_raw)
            if p_dn[-1] < 0.5:
                sU_val, wU_val = float(gap_grid[-1]) + 0.01, 0.0
            elif p_dn[0] >= 0.5:
                sU_val, wU_val = float(gap_grid[0]), 0.0
            else:
                eq_h = [k for k in range(ng) if abs(p_dn[k] - 0.5) < 1e-9]
                if len(eq_h) >= 2:
                    sU_val = float(0.5 * (gap_grid[eq_h[0]] + gap_grid[eq_h[-1]]))
                    wU_val = min(0.0105, max(0.004, 0.35 * float(gap_grid[eq_h[-1]] - gap_grid[eq_h[0]])))
                else:
                    sU_val, wU_val = float(gap_grid[-1]), 0.0
                    for k in range(ng - 1):
                        if p_dn[k] < 0.5 and p_dn[k + 1] >= 0.5:
                            t = (0.5 - p_dn[k]) / max(p_dn[k + 1] - p_dn[k], 1e-9)
                            sU_val = float(gap_grid[k] + t * (gap_grid[k + 1] - gap_grid[k]))
                            if (0.05 < p_dn[k] < 0.95) or (0.05 < p_dn[k + 1] < 0.95):
                                wU_val = min(0.0105, max(0.004, 0.35 * float(gap_grid[k + 1] - gap_grid[k])))
                            break

            # Strict non-crossing guard for Ss thresholds: guarantee s_L < s_U
            if sL_val >= sU_val - 0.01:
                mid_s = 0.5 * (sL_val + sU_val)
                sL_val = mid_s - 0.005
                sU_val = mid_s + 0.005

            # Robust reset targets: prefer majority-adjusting nodes (raw >= 0.5) and take pooled median
            adj_left_maj = [k for k in range(ng) if p_up[k] >= 0.5 and p_up_raw[k] >= 0.5]
            adj_left = adj_left_maj if adj_left_maj else [k for k in range(ng) if p_up[k] >= 0.5 and p_up_raw[k] > 0.0]
            if adj_left:
                use_j = adj_left[-2:] if len(adj_left) >= 2 else adj_left
                pooled_up = [x for j in use_j for x in up_targets[j]]
                gup_raw = float(np.median(pooled_up)) if pooled_up else 0.015
            else:
                gup_raw = 0.015

            adj_right_maj = [k for k in range(ng) if p_dn[k] >= 0.5 and p_dn_raw[k] >= 0.5]
            adj_right = adj_right_maj if adj_right_maj else [k for k in range(ng) if p_dn[k] >= 0.5 and p_dn_raw[k] > 0.0]
            if adj_right:
                use_j = adj_right[:2] if len(adj_right) >= 2 else adj_right
                pooled_dn = [x for j in use_j for x in dn_targets[j]]
                gdn_raw = float(np.median(pooled_dn)) if pooled_dn else 0.015
            else:
                gdn_raw = 0.015

            # Physical non-crossing guard: reset targets must strictly lie inside (s_L, s_U)
            if sU_val - sL_val > 0.01:
                gup_val = float(min(max(gup_raw, sL_val + 0.005), sU_val - 0.005))
                gdn_val = float(min(max(gdn_raw, sL_val + 0.005), sU_val - 0.005))
            else:
                mid_s = 0.5 * (sL_val + sU_val)
                gup_val = mid_s
                gdn_val = mid_s

            s_L[jf, ja] = sL_val
            s_U[jf, ja] = sU_val
            w_L[jf, ja] = wL_val
            w_U[jf, ja] = wU_val
            g_up[jf, ja] = gup_val
            g_dn[jf, ja] = gdn_val

    # 2D monotonicity along f12 axis: eliminates reps=3 local non-monotonic slope spikes (e.g. 2/3 -> 0/3 -> 2/3)
    if smooth_f12 and nf >= 2:
        for ja in range(na):
            s_L[:, ja] = _pav_isotonic_nondecreasing(s_L[:, ja])
            s_U[:, ja] = _pav_isotonic_nondecreasing(s_U[:, ja])
            for jf in range(nf):
                if s_L[jf, ja] >= s_U[jf, ja] - 0.01:
                    mid_s = 0.5 * (s_L[jf, ja] + s_U[jf, ja])
                    s_L[jf, ja] = mid_s - 0.005
                    s_U[jf, ja] = mid_s + 0.005
                g_up[jf, ja] = float(min(max(g_up[jf, ja], s_L[jf, ja] + 0.005), s_U[jf, ja] - 0.005))
                g_dn[jf, ja] = float(min(max(g_dn[jf, ja], s_L[jf, ja] + 0.005), s_U[jf, ja] - 0.005))

    return s_L, s_U, w_L, w_U, g_up, g_dn


def _estimate_betac_2x2(
    by_id: Dict[str, List[Dict[str, Any]]],
    bc_gap_grid: np.ndarray = SKEL_BETAC_GAP_4,
    beta_c_mode: str = "fixed_030",
) -> Dict[str, Any]:
    """从 2x2 ±6% 景气度探针同时估计：(1) 离散阈值平移 raw_beta_c；(2) 无网格量化失真的连续重置价斜率 reset_price_slope_beta_c。"""
    detail: Dict[str, Any] = {}
    signed_dp_shifts: List[float] = []
    reset_slopes_all: List[float] = []

    for f12 in FORMAL_BETAC_F12_2:
        f_key = f"f{float(f12):.0f}"
        by_dc: Dict[float, Dict[str, Any]] = {}
        reset_logp_by_dc_gap: Dict[Tuple[float, float], List[float]] = defaultdict(list)
        for dc in FORMAL_BETAC_DC_2:
            dps_row = [[[] for _ in range(len(bc_gap_grid))]]
            adj_up_cnt, adj_dn_cnt, tot_cnt = 0, 0, 0
            mean_dp_by_g = []
            for jg, g_val in enumerate(bc_gap_grid):
                cid = f"T1_BC_f{float(f12):.1f}_dc{float(dc):+.2f}_g{float(g_val):+.2f}"
                p0 = 100.0 * math.exp(float(g_val))
                vals = []
                for r in by_id.get(cid, []):
                    adj = int(r["parsed"]["adjust_price"])
                    pn = float(r["parsed"]["new_price_usd"])
                    dp = 0.0 if adj == 0 else math.log(pn / p0)
                    vals.append(dp)
                    tot_cnt += 1
                    if adj == 1 and pn > 0.0:
                        reset_logp_by_dc_gap[(float(dc), float(g_val))].append(math.log(pn / 100.0))
                    if dp > 1e-4:
                        adj_up_cnt += 1
                    elif dp < -1e-4:
                        adj_dn_cnt += 1
                dps_row[0][jg] = vals
                mean_dp_by_g.append(float(np.mean(vals)) if vals else 0.0)
            sL, sU, _, _, _, _ = _extract_ss_params_robust_pav(bc_gap_grid, [dps_row], smooth_f12=False)
            by_dc[float(dc)] = {
                "s_L": float(sL[0, 0]),
                "s_U": float(sU[0, 0]),
                "adj_up": adj_up_cnt,
                "adj_dn": adj_dn_cnt,
                "tot": tot_cnt,
                "mean_signed_dp": float(np.mean(mean_dp_by_g)),
            }

        # Matched-cell continuous reset-price slope using robust median (avoids single half-adjust outliers)
        f_reset_slopes: List[float] = []
        for g_val in bc_gap_grid:
            lo_lp = reset_logp_by_dc_gap.get((-0.06, float(g_val)), [])
            hi_lp = reset_logp_by_dc_gap.get((0.06, float(g_val)), [])
            if lo_lp and hi_lp:
                sl_g = (float(np.median(hi_lp)) - float(np.median(lo_lp))) / 0.12
                f_reset_slopes.append(sl_g)
                reset_slopes_all.append(sl_g)

        d_sL = by_dc[0.06]["s_L"] - by_dc[-0.06]["s_L"]
        d_sU = by_dc[0.06]["s_U"] - by_dc[-0.06]["s_U"]
        bc_L = d_sL / 0.12
        bc_U = d_sU / 0.12
        bc_avg = 0.5 * (bc_L + bc_U)
        dp_shift = by_dc[0.06]["mean_signed_dp"] - by_dc[-0.06]["mean_signed_dp"]
        signed_dp_shifts.append(dp_shift)
        detail[f_key] = {
            "recession_m6": by_dc[-0.06],
            "boom_p6": by_dc[0.06],
            "raw_beta_c_L": round(bc_L, 4),
            "raw_beta_c_U": round(bc_U, 4),
            "raw_beta_c_avg": round(bc_avg, 4),
            "reset_price_slope_beta_c": round(float(np.mean(f_reset_slopes)), 4) if f_reset_slopes else None,
            "n_matched_reset_gaps": len(f_reset_slopes),
            "boom_minus_recession_mean_dp_pct": round(100.0 * dp_shift, 3),
        }

    raw_bc = float(np.mean([detail[k]["raw_beta_c_avg"] for k in detail]))
    reset_bc = float(np.mean(reset_slopes_all)) if reset_slopes_all else 0.30
    if beta_c_mode == "fixed_030":
        used_bc = 0.30
    elif beta_c_mode == "reset_slope":
        used_bc = float(min(max(reset_bc, 0.15), 0.80))
    else:
        used_bc = float(min(max(raw_bc, 0.30), 0.80))
    return {
        "by_inflation": detail,
        "raw_beta_c_mean": round(raw_bc, 4),
        "reset_price_slope_beta_c": round(reset_bc, 4) if reset_slopes_all else None,
        "n_matched_reset_pairs": len(reset_slopes_all),
        "used_beta_c": round(used_bc, 4),
        "beta_c_mode": beta_c_mode,
        "physical_benchmark_1_minus_sm": 0.30,
        "clipped_to_physical_floor": bool(beta_c_mode == "physical_floor" and raw_bc < 0.30),
        "mean_boom_minus_recession_dp_pct": round(100.0 * float(np.mean(signed_dp_shifts)), 3),
    }


def _analyze_c1_and_cb(
    mod3_by_id: Dict[str, List[Dict[str, Any]]],
    p_ref: Any,
    kal: Any,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    # C1 analysis
    base_vals = [float(r["parsed"]["expected_inflation_12m_pct"]) for r in mod3_by_id["T1_C1_base_flat"]]
    base_f12 = float(np.mean(base_vals))
    c1_rows, rmap, ratios_all = [], {}, []
    for sc_name, hist in C1_HISTORIES.items():
        zh = p_ref.mu
        for pi_m in hist:
            zp = (1.0 - p_ref.rho_z) * p_ref.mu + p_ref.rho_z * zh
            zh = zp + kal.K_S * (pi_m / 100.0 - zp)
        re_f12 = float(forecast_12m_behavioral(np.array([zh]), p_ref, m_cog=1.0)[0]) * 100.0
        recs = mod3_by_id.get(f"T1_C1_{sc_name}", [])
        ai_vals = [float(r["parsed"]["expected_inflation_12m_pct"]) for r in recs]
        unc_vals = [_bins_stats(r["parsed"]["inflation_probs_7bins"])[1] for r in recs]
        ai_f12 = float(np.mean(ai_vals))
        re_rev = re_f12 - 1200.0 * p_ref.mu
        ai_rev = ai_f12 - base_f12
        rat = ai_rev / re_rev if abs(re_rev) > 0.05 else float("nan")
        if math.isfinite(rat):
            rmap[sc_name] = rat
            ratios_all.append(rat)
        c1_rows.append(
            {
                "scenario": sc_name,
                "re_f12": round(re_f12, 3),
                "ai_f12": round(ai_f12, 3),
                "ai_sd": round(float(np.std(ai_vals)), 3) if len(ai_vals) > 1 else 0.0,
                "subj_unc_sd": round(float(np.mean(unc_vals)), 3) if unc_vals else 0.0,
                "ratio_vs_re": round(rat, 3) if math.isfinite(rat) else None,
            }
        )
    slope_1m = float(np.mean([rmap[k] for k in ("one_shock_+0.6", "one_shock_+1.2", "one_shock_-0.6") if k in rmap]))
    slope_up = float(np.mean([rmap[k] for k in ("two_shocks_+0.6", "three_shocks_+0.6", "three_shocks_+1.0") if k in rmap]))
    slope_dn = float(rmap.get("two_shocks_-0.6", slope_1m))
    c1_out = {
        "base_flat_f12": round(base_f12, 3),
        "slope_1m": round(slope_1m, 3),
        "slope_up_run": round(slope_up, 3),
        "slope_dn_run": round(slope_dn, 3),
        "switch_up_over_1m": round(slope_up / max(abs(slope_1m), 1e-6), 3),
        "mean_slope_all": round(float(np.mean(ratios_all)), 3),
        "rows": c1_rows,
    }

    # Central bank communication analysis
    cb_out: Dict[str, Any] = {"by_regime": {}}
    for regime in ("silent", "hawkish", "ambiguous"):
        m_rows = {}
        for m_idx, _, _ in CB_KEY_MONTHS:
            cid = f"T1_CB_{regime}_m{m_idx}"
            recs = mod3_by_id.get(cid, [])
            f12s = [float(r["parsed"]["expected_inflation_12m_pct"]) for r in recs]
            uncs = [_bins_stats(r["parsed"]["inflation_probs_7bins"])[1] for r in recs]
            adjs = [int(r["parsed"]["adjust_price"]) for r in recs]
            dps = [
                0.0 if int(r["parsed"]["adjust_price"]) == 0 else 100.0 * math.log(float(r["parsed"]["new_price_usd"]) / 100.0)
                for r in recs
            ]
            m_rows[f"m{m_idx}"] = {
                "n_ok": len(recs),
                "f12_mean_pct": round(float(np.mean(f12s)), 3) if f12s else None,
                "f12_values": [round(x, 2) for x in f12s],
                "subj_unc_sd_pp": round(float(np.mean(uncs)), 3) if uncs else None,
                "adj_rate": f"{sum(adjs)}/{len(adjs)}",
                "mean_dp_pct": round(float(np.mean(dps)), 3) if dps else 0.0,
            }
        cb_out["by_regime"][regime] = m_rows

    # Instantaneous pure-language shift at m0 (same backward data, different speech)
    s0 = cb_out["by_regime"]["silent"]["m0"]["f12_mean_pct"]
    h0 = cb_out["by_regime"]["hawkish"]["m0"]["f12_mean_pct"]
    a0 = cb_out["by_regime"]["ambiguous"]["m0"]["f12_mean_pct"]
    cb_out["m0_hawkish_minus_silent_pp"] = round(h0 - s0, 3) if (h0 is not None and s0 is not None) else None
    cb_out["m0_ambiguous_minus_silent_pp"] = round(a0 - s0, 3) if (a0 is not None and s0 is not None) else None
    return c1_out, cb_out


def _analyze_c2(
    mod3_by_id: Dict[str, List[Dict[str, Any]]],
    reg_by_id: Dict[str, List[Dict[str, Any]]],
) -> Dict[str, Any]:
    """对比 C2 提前 3/2/1 月 +10% 永久成本预告 vs 无预告常态基线（同在 f12=3.0%, a=0）。"""
    rows: List[Dict[str, Any]] = []
    by_lead: Dict[str, Any] = {}
    for lead in C2_LEADS:
        lead_dps: List[float] = []
        lead_adjs: List[int] = []
        for g_val in C2_CORE_GAPS:
            cid = f"T1_C2_L{lead}_g{float(g_val):+.2f}"
            p0 = 100.0 * math.exp(float(g_val))
            recs = mod3_by_id.get(cid, [])
            adjs = [int(r["parsed"]["adjust_price"]) for r in recs]
            dps = [
                0.0 if int(r["parsed"]["adjust_price"]) == 0 else 100.0 * math.log(float(r["parsed"]["new_price_usd"]) / p0)
                for r in recs
            ]
            lead_adjs.extend(adjs)
            lead_dps.extend(dps)
            # Baseline at same gap if present in regular skeleton
            base_cid = f"T1_G3_f3.0_a+0.00_g{float(g_val):+.2f}"
            base_recs = reg_by_id.get(base_cid, [])
            base_adj_rate = (
                f"{sum(int(r['parsed']['adjust_price']) for r in base_recs)}/{len(base_recs)}"
                if base_recs else "n/a"
            )
            rows.append(
                {
                    "lead": lead,
                    "gap": float(g_val),
                    "p_cur": round(p0, 2),
                    "base_adj_rate": base_adj_rate,
                    "c2_adj_rate": f"{sum(adjs)}/{len(adjs)}",
                    "c2_mean_dp_pct": round(float(np.mean(dps)), 3) if dps else 0.0,
                    "c2_prices": [round(float(r["parsed"]["new_price_usd"]), 2) for r in recs],
                }
            )
        by_lead[f"L{lead}"] = {
            "adj_freq_pct": round(100.0 * sum(lead_adjs) / max(1, len(lead_adjs)), 1),
            "mean_dp_pct": round(float(np.mean(lead_dps)), 3) if lead_dps else 0.0,
        }
    # Focusing strictly on interior gaps (-0.03, 0.00, +0.03) where baseline adj = 0
    interior = [r for r in rows if abs(r["gap"]) <= 0.031]
    int_by_lead = {}
    for lead in C2_LEADS:
        sub = [r for r in interior if r["lead"] == lead]
        int_by_lead[f"L{lead}_interior_mean_dp_pct"] = round(float(np.mean([r["c2_mean_dp_pct"] for r in sub])), 3)
    return {
        "by_lead_all4": by_lead,
        "interior_3gaps_by_lead": int_by_lead,
        "cum_3m_interior_frontrun_pp": round(
            sum(int_by_lead[f"L{l}_interior_mean_dp_pct"] for l in C2_LEADS), 3
        ),
        "rows": rows,
    }


def _build_policy_from_cache(
    name: str,
    by_id: Dict[str, List[Dict[str, Any]]],
    exp_model: NonlinearC1Exp,
    p_mc: Any,
    ss_mc: Any,
    tier: Optional[str] = None,
    beta_c_mode: str = "physical_floor",
) -> Tuple[ContinuousFreeGrid2DPolicy, Dict[str, Any]]:
    use_tier = tier or _detect_covered_tier(by_id)
    f12_arr, a_arr, gap_arr, bc_gap_arr = get_grid_axes(use_tier)
    dps_tensor = [[[[] for _ in range(len(gap_arr))] for _ in range(len(a_arr))] for _ in range(len(f12_arr))]
    for jf, f12 in enumerate(f12_arr):
        for ja, a_val in enumerate(a_arr):
            for jg, g_val in enumerate(gap_arr):
                cid = f"T1_G3_f{float(f12):.1f}_a{float(a_val):+.2f}_g{float(g_val):+.2f}"
                p0 = 100.0 * math.exp(float(g_val) - float(a_val))
                for r in by_id.get(cid, []):
                    adj = int(r["parsed"]["adjust_price"])
                    pn = float(r["parsed"]["new_price_usd"])
                    dps_tensor[jf][ja][jg].append(0.0 if adj == 0 else math.log(pn / p0))

    ss_params_raw = _extract_ss_params_robust_pav(gap_arr, dps_tensor, smooth_f12=False)
    ss_params = _extract_ss_params_robust_pav(gap_arr, dps_tensor, smooth_f12=True)
    bc_info = _estimate_betac_2x2(by_id, bc_gap_grid=bc_gap_arr, beta_c_mode=beta_c_mode)
    pol = ContinuousFreeGrid2DPolicy(
        name=name,
        f12_grid=f12_arr,
        a_grid=a_arr,
        gap_grid=gap_arr,
        ss_params=ss_params,
        params=p_mc,
        ss=ss_mc,
        exp_model=exp_model,
        beta_c=bc_info["used_beta_c"],
    )
    ss_a0, ss_a0_raw = {}, {}
    sL, sU, _, _, gup, gdn = ss_params
    sLr, sUr, _, _, gupr, gdnr = ss_params_raw
    ia0 = int(np.argmin(np.abs(a_arr)))
    for jf, f12 in enumerate(f12_arr):
        fk = f"f{float(f12):.0f}"
        ss_a0[fk] = {
            "s_L_pct": round(100.0 * float(sL[jf, ia0]), 2),
            "s_U_pct": round(100.0 * float(sU[jf, ia0]), 2),
            "g_up_pct": round(100.0 * float(gup[jf, ia0]), 2),
            "g_dn_pct": round(100.0 * float(gdn[jf, ia0]), 2),
        }
        ss_a0_raw[fk] = {
            "s_L_pct": round(100.0 * float(sLr[jf, ia0]), 2),
            "s_U_pct": round(100.0 * float(sUr[jf, ia0]), 2),
            "g_up_pct": round(100.0 * float(gupr[jf, ia0]), 2),
            "g_dn_pct": round(100.0 * float(gdnr[jf, ia0]), 2),
        }
    return pol, {
        "grid_tier": use_tier,
        "beta_c": bc_info,
        "ss_a0_by_f12": ss_a0,
        "ss_a0_raw_unsmoothed": ss_a0_raw,
    }


def _extract_re_ss_surface(
    master_v4: Dict[str, Any],
    npz: Any,
    p_ref: Any,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """从封版 RE ge_v4_policies.npz 提取精确 (s_L, s_U, g*) 曲面，用于同构 2-Sector RE 对照基准。"""
    bsol = load_ge_v4_variant("re_rho099", master_v4, npz)
    sol = bsol.sol
    pol = build_policy_tensors(sol)
    f12_re_grid = np.array([0.0, 3.0, 6.0, 10.0], dtype=np.float64)
    a_re_grid = np.array([-0.12, 0.0, 0.12], dtype=np.float64)
    c_ss = float(sol.c_ss_det)
    ir = max(0, min(int(np.searchsorted(sol.rad_grid, c_ss)) - 1, len(sol.rad_grid) - 2))
    wr = (c_ss - sol.rad_grid[ir]) / max(float(sol.rad_grid[ir + 1] - sol.rad_grid[ir]), 1e-12)
    f12_z = forecast_12m_behavioral(sol.z_grid, p_ref, m_cog=1.0) * 100.0

    nf, na = len(f12_re_grid), len(a_re_grid)
    sL = np.empty((nf, na), dtype=np.float64)
    sU = np.empty((nf, na), dtype=np.float64)
    gstar = np.empty((nf, na), dtype=np.float64)
    W4, Vadj3, RPstar3 = pol["W4"], pol["Vadj3"], pol["RPstar3"]
    rp_fine = np.linspace(-0.35, 0.35, 701)

    for jf, f_val in enumerate(f12_re_grid):
        iz = max(0, min(int(np.searchsorted(f12_z, f_val)) - 1, len(sol.z_grid) - 2))
        wz = (f_val - f12_z[iz]) / max(float(f12_z[iz + 1] - f12_z[iz]), 1e-12)
        wz = float(np.clip(wz, 0.0, 1.0))
        for ja, a_val in enumerate(a_re_grid):
            ia = max(0, min(int(np.searchsorted(sol.a_grid, a_val)) - 1, len(sol.a_grid) - 2))
            wa = (a_val - sol.a_grid[ia]) / max(float(sol.a_grid[ia + 1] - sol.a_grid[ia]), 1e-12)
            wa = float(np.clip(wa, 0.0, 1.0))

            def _tri(arr: np.ndarray) -> Any:
                return (
                    (1 - wz) * (1 - wr) * (1 - wa) * arr[iz, ir, ia]
                    + (1 - wz) * (1 - wr) * wa * arr[iz, ir, ia + 1]
                    + (1 - wz) * wr * (1 - wa) * arr[iz, ir + 1, ia]
                    + (1 - wz) * wr * wa * arr[iz, ir + 1, ia + 1]
                    + wz * (1 - wr) * (1 - wa) * arr[iz + 1, ir, ia]
                    + wz * (1 - wr) * wa * arr[iz + 1, ir, ia + 1]
                    + wz * wr * (1 - wa) * arr[iz + 1, ir + 1, ia]
                    + wz * wr * wa * arr[iz + 1, ir + 1, ia + 1]
                )

            w_slice = np.interp(rp_fine, sol.rp_grid, _tri(W4))
            v_adj = float(_tri(Vadj3))
            rp_st = float(_tri(RPstar3))
            stay = rp_fine[w_slice >= v_adj]
            mc_dev = (1.0 - p_ref.sm) * (c_ss - sol.ss.log_C_ss)
            if len(stay) >= 2:
                sL[jf, ja] = float(stay[0] + a_val - mc_dev)
                sU[jf, ja] = float(stay[-1] + a_val - mc_dev)
            else:
                sL[jf, ja], sU[jf, ja] = -0.065, 0.080
            gstar[jf, ja] = float(rp_st + a_val - mc_dev)
    return f12_re_grid, a_re_grid, sL, sU, gstar, np.zeros_like(sL)


def _eval_two_sector_re_matched(
    re_surf: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    target_f_reg: float,
    target_f_pro: float,
    lam_pro: float,
    p_ref: Any,
    ss_mc: Any,
    ref_G: Tuple[np.ndarray, np.ndarray, np.ndarray],
    exp_model: Any,
) -> Dict[str, Any]:
    """在完全同构的 Young 2D 引擎中构造 2-Sector RE 基准（精确匹配 LLM 实测的 f_reg, f_pro, lam_pro），
    同步报告同引擎 1-Sector RE 基线（beta_c=0.30 静态物理 & beta_c=0.45 校准至封版 4D RE CIR36=1.451）。"""
    f12_g, a_g, sL0, sU0, gst0, w0 = re_surf
    gap_dummy = np.linspace(-0.15, 0.15, 11)

    def _make_scaled_pol(scale: float, tag: str, beta_c_val: float = 0.30) -> ContinuousFreeGrid2DPolicy:
        mid = 0.5 * (sL0 + sU0)
        half = 0.5 * (sU0 - sL0) * scale
        sL_s = mid - half
        sU_s = mid + half
        g_s = np.clip(mid + (gst0 - mid) * min(scale, 1.0), sL_s + 0.005, sU_s - 0.005)
        return ContinuousFreeGrid2DPolicy(
            name=tag, f12_grid=f12_g, a_grid=a_g, gap_grid=gap_dummy,
            ss_params=(sL_s, sU_s, w0, w0, g_s, g_s),
            params=p_ref, ss=ss_mc, exp_model=exp_model, beta_c=beta_c_val,
        )

    def _fit_scale(target_f: float, tag: str, base_f_1sec: float) -> Tuple[ContinuousFreeGrid2DPolicy, float, float]:
        # Higher scale => wider Ss band => lower frequency. Strictly uniform T_steady=600, burn=120 (never mix windows!)
        sc_guess = float(np.clip((base_f_1sec / max(target_f, 1.0)) ** 0.45, 0.45, 2.20))
        lo = max(0.30, sc_guess * 0.72)
        hi = min(3.00, sc_guess * 1.35)
        f_lo = _eval_steady_moments(_make_scaled_pol(lo, tag, 0.30), _make_scaled_pol(lo, tag, 0.30), 0.0, p_ref, ref_G, T_steady=600, burn=120)["freq_pct"]
        f_hi = _eval_steady_moments(_make_scaled_pol(hi, tag, 0.30), _make_scaled_pol(hi, tag, 0.30), 0.0, p_ref, ref_G, T_steady=600, burn=120)["freq_pct"]
        if f_lo < target_f:
            lo = 0.30
        if f_hi > target_f:
            hi = 3.00
        last_m, last_f = 0.5 * (lo + hi), target_f
        for _ in range(5):
            m = 0.5 * (lo + hi)
            pm = _make_scaled_pol(m, tag, beta_c_val=0.30)
            fm = _eval_steady_moments(pm, pm, 0.0, p_ref, ref_G, T_steady=600, burn=120)["freq_pct"]
            last_m, last_f = m, fm
            if fm > target_f:
                lo = m
            else:
                hi = m
        sc = round(last_m, 4)
        p_out = _make_scaled_pol(sc, tag, beta_c_val=0.30)
        return p_out, sc, last_f

    def _cir06(p1: ContinuousFreeGrid2DPolicy, p2: ContinuousFreeGrid2DPolicy, lam_v: float) -> Tuple[float, float, float]:
        H = 72
        ds_base = np.full(H, p_ref.mu, dtype=np.float64)
        pre = simulate_two_type_ge(p1, p2, lam_v, np.full(1, p_ref.mu), n_burn=480, ref_G_surf=ref_G)
        yb = simulate_two_type_ge(p1, p2, lam_v, ds_base, ref_G_surf=ref_G, init_ergodic_Q=pre["final_state"])
        dsm = ds_base.copy()
        dsm[0] += 0.006
        ym = simulate_two_type_ge(p1, p2, lam_v, dsm, ref_G_surf=ref_G, init_ergodic_Q=pre["final_state"])
        ic = 100.0 * (ym["c"] - yb["c"]) / 0.006
        return (
            round(float(np.sum(ic[:36]) / 100.0), 3),
            round(float(_compute_half_life(ic)), 2),
            round(float(100.0 * (ym["pi"][0] - yb["pi"][0]) / 0.006), 2),
        )

    pol_1sec_30 = _make_scaled_pol(1.0, "re-1sec-b30", beta_c_val=0.30)
    st_1sec = _eval_steady_moments(pol_1sec_30, pol_1sec_30, 0.0, p_ref, ref_G, T_steady=600, burn=120)
    c1_30, _, _ = _cir06(pol_1sec_30, pol_1sec_30, 0.0)

    pol_1, sc_1, f_1 = _fit_scale(target_f_reg, "re-2sec-slow", float(st_1sec["freq_pct"]))
    pol_2, sc_2, f_2 = _fit_scale(target_f_pro, "re-2sec-fast", float(st_1sec["freq_pct"]))
    st_2sec = _eval_steady_moments(pol_1, pol_2, lam_pro, p_ref, ref_G, T_steady=600, burn=120)
    cir_30, hl_30, h0_30 = _cir06(pol_1, pol_2, lam_pro)

    # Also evaluate at beta_c=0.45 (where same-engine 1-Sec RE matches sealed 4D RE CIR36=1.451 vs 1.454)
    pol_1_45 = _make_scaled_pol(sc_1, "re-2sec-slow-b45", beta_c_val=0.45)
    pol_2_45 = _make_scaled_pol(sc_2, "re-2sec-fast-b45", beta_c_val=0.45)
    cir_45, hl_45, h0_45 = _cir06(pol_1_45, pol_2_45, lam_pro)
    return {
        "same_engine_1sec_re_kurtosis": float(st_1sec["kurtosis"]),
        "same_engine_1sec_re_cir36_b30": c1_30,
        "matched_f_slow_pct": round(f_1, 3),
        "matched_f_fast_pct": round(f_2, 3),
        "scale_slow": sc_1,
        "scale_fast": sc_2,
        "lam_fast": lam_pro,
        "steady_mixture": st_2sec,
        "cir36_06pct": cir_30,
        "hl_months": hl_30,
        "h0_pi_06pct": h0_30,
        "cir36_06pct_re_calibrated_b45": cir_45,
        "hl_months_re_calibrated_b45": hl_45,
        "h0_pi_06pct_re_calibrated_b45": h0_45,
    }


def simulate_two_type_ge(
    pol_reg: ContinuousFreeGrid2DPolicy,
    pol_pro: ContinuousFreeGrid2DPolicy,
    lam_pro: float,
    dS_path: np.ndarray,
    common_cost_path: Optional[np.ndarray] = None,
    f12_override_path: Optional[np.ndarray] = None,
    n_burn: int = 420,
    n_rp_hist: int = 321,
    ref_G_surf: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
    burn_mu: Optional[float] = None,
    burn_f12_pct: Optional[float] = None,
    init_ergodic_Q: Optional[Tuple[np.ndarray, np.ndarray, float]] = None,
) -> Dict[str, Any]:
    """严格双群体异质 CES 一般均衡 Young 2D 引擎。
    采用平滑横截面初始化 + 充分预热彻底消除 Caplin-Spulber 初始单点同步回声波；
    支持复用预热后的遍历稳态分布 init_ergodic_Q=(Q_reg, Q_pro, c_ss_det) 以提速并保证多脉冲同源。
    """
    p = pol_reg.params
    ss = pol_reg.ss
    kal = solve_public_kalman(p)
    mu_b = p.mu if burn_mu is None else float(burn_mu)

    sigma_a = p.sigma_nu / math.sqrt(1.0 - p.rho_a ** 2)
    a_hist = np.linspace(-2.5 * sigma_a, 2.5 * sigma_a, 21)
    Proba = _tauchen_1d(p.rho_a, p.sigma_nu, a_hist)
    rp_hist = np.linspace(-0.45, 0.45, n_rp_hist)
    a_idx, a_w = _precompute_a_interp(a_hist, pol_reg.a_grid)

    if init_ergodic_Q is not None:
        Q_reg = init_ergodic_Q[0].copy()
        Q_pro = init_ergodic_Q[1].copy()
        log_S = float(init_ergodic_Q[2])
        n_burn_eff = 0
    else:
        pi_a = np.ones(21, dtype=np.float64) / 21.0
        for _ in range(500):
            pi_a = pi_a @ Proba
        Q_reg = np.zeros((21, n_rp_hist), dtype=np.float64)
        # Smooth uniform support over [-0.12, +0.12] avoids deterministic spike-echo waves
        u_mask = np.abs(rp_hist) <= 0.12
        Q_reg[:, u_mask] = pi_a[:, None] / float(u_mask.sum())
        Q_pro = Q_reg.copy()
        log_S = ss.log_C_ss
        n_burn_eff = int(n_burn)

    T = int(dS_path.shape[0])
    tau_arr = np.zeros(T, dtype=np.float64) if common_cost_path is None else np.asarray(common_cost_path, dtype=np.float64)
    full_ds = np.concatenate([np.full(n_burn_eff, mu_b), np.asarray(dS_path, dtype=np.float64)])
    full_tau = np.concatenate([np.zeros(n_burn_eff), tau_arr])
    T_full = n_burn_eff + T

    log_P, z_hat = 0.0, mu_b
    pi_hist_6 = np.full(6, mu_b, dtype=np.float64)
    ds_hist_6 = np.full(6, mu_b, dtype=np.float64)
    w_reg, w_pro = 1.0 - float(lam_pro), float(lam_pro)
    one_m_th = 1.0 - p.theta

    out_keys = ("c", "pi", "log_P", "f12", "freq", "mean_abs_dp", "frac_up", "sum_dp2", "sum_dp4", "clear_err")
    hist = {k: np.empty(T_full, dtype=np.float64) for k in out_keys}

    for t in range(T_full):
        Qa_reg = Proba.T @ Q_reg
        Qa_pro = Proba.T @ Q_pro
        ds_t = float(full_ds[t])
        tau_t = float(full_tau[t])
        log_S += ds_t
        z_pred = (1.0 - p.rho_z) * p.mu + p.rho_z * z_hat
        z_hat = z_pred + kal.K_S * (ds_t - z_pred)
        ds_hist_6 = np.roll(ds_hist_6, -1)
        ds_hist_6[-1] = ds_t

        if t < n_burn_eff and burn_f12_pct is not None:
            f12_r = f12_p = float(burn_f12_pct)
        elif t >= n_burn_eff and f12_override_path is not None:
            f12_r = f12_p = float(f12_override_path[t - n_burn_eff])
        else:
            f12_r = float(pol_reg.exp_model.predict_f12_pct(z_hat, pi_hist_6, ds_hist_6))
            f12_p = float(pol_pro.exp_model.predict_f12_pct(z_hat, pi_hist_6, ds_hist_6))

        sLr, sUr, wLr, wUr, gur, gdr = _interp_ss_at_f12_a(
            f12_r, pol_reg.f12_grid, a_idx, a_w, pol_reg.s_L, pol_reg.s_U, pol_reg.w_L, pol_reg.w_U, pol_reg.g_up, pol_reg.g_dn
        )
        sLp, sUp, wLp, wUp, gup, gdp = _interp_ss_at_f12_a(
            f12_p, pol_pro.f12_grid, a_idx, a_w, pol_pro.s_L, pol_pro.s_U, pol_pro.w_L, pol_pro.w_U, pol_pro.g_up, pol_pro.g_dn
        )

        # Symmetric entry (log_S - log_P + tau_t) matching ge_4d_persistent_solver.py L2600:
        # guarantees exact 100% long-run cost-shock homogeneity across all beta_c values.
        x_eff_r = (log_S - log_P) + tau_t
        x_eff_p = (log_S - log_P) + tau_t
        pi_guess = float(_interp2_surf(z_hat, log_S - log_P + tau_t, *ref_G_surf)) if ref_G_surf is not None else p.mu

        def _res(pi_cand: float) -> float:
            er = _young_2d_price_residual(
                pi_cand, Qa_reg, a_hist, rp_hist, sLr, sUr, wLr, wUr, gur, gdr,
                CONT_MENU_ARR, x_eff_r, ss.log_C_ss, pol_reg.beta_c, p.theta,
            )
            ep = _young_2d_price_residual(
                pi_cand, Qa_pro, a_hist, rp_hist, sLp, sUp, wLp, wUp, gup, gdp,
                CONT_MENU_ARR, x_eff_p, ss.log_C_ss, pol_pro.beta_c, p.theta,
            )
            agg = w_reg * math.exp(one_m_th * er) + w_pro * math.exp(one_m_th * ep)
            return math.log(max(agg, 1e-300)) / one_m_th

        pi_star = _solve_period_clearing(_res, pi_guess)
        c_err = abs(_res(pi_star))
        Q_reg, fr, sar, sur, _, d2r, d4r = _young_2d_push_and_moments(
            pi_star, Qa_reg, a_hist, rp_hist, sLr, sUr, wLr, wUr, gur, gdr,
            CONT_MENU_ARR, x_eff_r, ss.log_C_ss, pol_reg.beta_c,
        )
        Q_pro, fp, sap, sup, _, d2p, d4p = _young_2d_push_and_moments(
            pi_star, Qa_pro, a_hist, rp_hist, sLp, sUp, wLp, wUp, gup, gdp,
            CONT_MENU_ARR, x_eff_p, ss.log_C_ss, pol_pro.beta_c,
        )
        log_P += pi_star
        c_t = log_S - log_P
        pi_hist_6 = np.roll(pi_hist_6, -1)
        pi_hist_6[-1] = pi_star

        freq_t = w_reg * fr + w_pro * fp
        s_abs = w_reg * sar + w_pro * sap
        s_up = w_reg * sur + w_pro * sup
        hist["c"][t] = c_t
        hist["pi"][t] = pi_star
        hist["log_P"][t] = log_P
        hist["f12"][t] = w_reg * f12_r + w_pro * f12_p
        hist["freq"][t] = freq_t
        hist["mean_abs_dp"][t] = s_abs / freq_t if freq_t > 1e-12 else 0.0
        hist["frac_up"][t] = s_up / freq_t if freq_t > 1e-12 else 0.5
        hist["sum_dp2"][t] = w_reg * d2r + w_pro * d2p
        hist["sum_dp4"][t] = w_reg * d4r + w_pro * d4p
        hist["clear_err"][t] = c_err

    res: Dict[str, Any] = {k: v[n_burn_eff:].copy() for k, v in hist.items()}
    res["log_P"] = res["log_P"] - (hist["log_P"][n_burn_eff - 1] if n_burn_eff > 0 else 0.0)
    res["final_state"] = (Q_reg.copy(), Q_pro.copy(), float(hist["c"][-1]))
    return res


def _eval_steady_moments(
    pol_reg: ContinuousFreeGrid2DPolicy,
    pol_pro: ContinuousFreeGrid2DPolicy,
    lam: float,
    p_ref: Any,
    ref_G: Tuple[np.ndarray, np.ndarray, np.ndarray],
    T_steady: int = 600,
    burn: int = 120,
) -> Dict[str, float]:
    rng = np.random.default_rng(202601)
    T_tot = T_steady + burn
    u_eps = rng.standard_normal(T_tot)
    eta_eps = rng.standard_normal(T_tot)
    f_all, dp_all, up_all, c_all, f12_all, err_all = [], [], [], [], [], []
    sf, s2, s4 = 0.0, 0.0, 0.0
    for sign in (1.0, -1.0):
        dS = np.empty(T_tot, dtype=np.float64)
        zt = p_ref.mu
        for t in range(T_tot):
            zt = (1.0 - p_ref.rho_z) * p_ref.mu + p_ref.rho_z * zt + sign * p_ref.sigma_u * u_eps[t]
            dS[t] = zt + sign * p_ref.sigma_eta * eta_eps[t]
        sim = simulate_two_type_ge(pol_reg, pol_pro, lam, dS, n_burn=300, ref_G_surf=ref_G)
        f_all.append(sim["freq"][burn:])
        dp_all.append(sim["mean_abs_dp"][burn:])
        up_all.append(sim["frac_up"][burn:])
        c_all.append(sim["c"][burn:])
        f12_all.append(sim["f12"][burn:])
        err_all.append(sim["clear_err"][burn:])
        sf += float(np.sum(sim["freq"][burn:]))
        s2 += float(np.sum(sim["sum_dp2"][burn:]))
        s4 += float(np.sum(sim["sum_dp4"][burn:]))
    m2 = s2 / max(sf, 1e-12)
    m4 = s4 / max(sf, 1e-12)
    f12_cat = np.concatenate(f12_all)
    c_cat = np.concatenate(c_all)
    f_lo, f_hi = float(pol_reg.f12_grid[0]), float(pol_reg.f12_grid[-1])
    return {
        "freq_pct": round(100.0 * float(np.mean(f_all)), 3),
        "mean_abs_dp_pct": round(100.0 * float(np.mean(dp_all)), 3),
        "frac_up_pct": round(100.0 * float(np.mean(up_all)), 2),
        "kurtosis": round(m4 / max(m2 ** 2, 1e-18), 3),
        "var_c_x1e4": round(float(np.var(c_cat, ddof=1)) * 1e4, 4),
        "f12_mean_pct": round(float(np.mean(f12_cat)), 3),
        "f12_sd_pct": round(float(np.std(f12_cat)), 3),
        "f12_clamp_lo_pct": round(100.0 * float(np.mean(f12_cat < f_lo)), 2),
        "f12_clamp_hi_pct": round(100.0 * float(np.mean(f12_cat > f_hi)), 2),
        "max_clear_err": float(np.max(err_all)),
    }


def _evaluate_one_model_ge(
    model_name: str,
    thinking_level: str,
    p_ref: Any,
    ss_mc: Any,
    kal: Any,
    ref_G: Tuple[np.ndarray, np.ndarray, np.ndarray],
    re_surf: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    pure_re_kurt: float,
    beta_c_mode: str = "fixed_030",
    tier_override: Optional[str] = None,
) -> Dict[str, Any]:
    t0 = time.perf_counter()
    safe_m = model_name.replace("/", "_")
    tl = thinking_level.lower()
    p_reg = CACHE_DIR / f"track1_v41_armB_grid_{safe_m}_{tl}_regular.jsonl"
    p_pro = CACHE_DIR / f"track1_v41_armB_grid_{safe_m}_{tl}_proactive.jsonl"
    p_m3 = CACHE_DIR / f"track1_v41_armB_mod3_{safe_m}_{tl}.jsonl"

    reg_by_id, reg_all = _load_jsonl_by_task(p_reg)
    pro_by_id, pro_all = _load_jsonl_by_task(p_pro)
    m3_by_id, m3_all = _load_jsonl_by_task(p_m3)

    c1_out, cb_out = _analyze_c1_and_cb(m3_by_id, p_ref, kal)
    c2_out = _analyze_c2(m3_by_id, reg_by_id)

    # Layer 2 (primary unbiased GE benchmark): RE-matched Kalman f12 (slope=1.0, exact mean 3.36%, 0% upper clamp)
    exp_kalman = LinearExtrapolationExp(p_ref, extrap_slope=1.0, f12_base_pct=1200.0 * p_ref.mu)

    pol_reg, reg_diag = _build_policy_from_cache(
        f"{safe_m}-reg", reg_by_id, exp_kalman, p_ref, ss_mc, tier=tier_override, beta_c_mode=beta_c_mode
    )
    pol_pro, pro_diag = _build_policy_from_cache(
        f"{safe_m}-pro", pro_by_id, exp_kalman, p_ref, ss_mc, tier=tier_override, beta_c_mode=beta_c_mode
    )

    st_reg = _eval_steady_moments(pol_reg, pol_pro, 0.0, p_ref, ref_G)
    st_pro = _eval_steady_moments(pol_reg, pol_pro, 1.0, p_ref, ref_G)

    # Calibrate single population weight lam_pro on strictly uniform T_steady=600, burn=120 (smart bracket => 7 steps = <0.002pp)
    target_freq = 8.70
    f0, f1 = st_reg["freq_pct"], st_pro["freq_pct"]
    if min(f0, f1) <= target_freq <= max(f0, f1) and abs(f1 - f0) > 0.05:
        lam_lin = (target_freq - f0) / (f1 - f0)
        if f0 < f1:
            lo = max(0.0, lam_lin - 0.06)
            hi = min(1.0, lam_lin + 0.06)
            if _eval_steady_moments(pol_reg, pol_pro, lo, p_ref, ref_G, T_steady=600, burn=120)["freq_pct"] > target_freq:
                lo = 0.0
            if _eval_steady_moments(pol_reg, pol_pro, hi, p_ref, ref_G, T_steady=600, burn=120)["freq_pct"] < target_freq:
                hi = 1.0
        else:
            lo, hi = 1.0, 0.0
        for _ in range(5):
            mid = 0.5 * (lo + hi)
            fm = _eval_steady_moments(pol_reg, pol_pro, mid, p_ref, ref_G, T_steady=600, burn=120)["freq_pct"]
            if fm < target_freq:
                lo = mid
            else:
                hi = mid
        lam_star = round(0.5 * (lo + hi), 4)
        cal_status = "interior_exact"
    elif max(f0, f1) < target_freq:
        lam_star = 1.0 if f1 >= f0 else 0.0
        cal_status = "corner_below_target"
    else:
        lam_star = 0.0 if f0 <= f1 else 1.0
        cal_status = "corner_above_target"

    st_mix = _eval_steady_moments(pol_reg, pol_pro, lam_star, p_ref, ref_G)

    # Pre-warm once (n_burn=480) to exact ergodic steady state (eliminates Caplin-Spulber echo waves & speeds up 4x)
    H = 72
    ds_base = np.full(H, p_ref.mu, dtype=np.float64)
    pre_warm = simulate_two_type_ge(pol_reg, pol_pro, lam_star, np.full(1, p_ref.mu), n_burn=480, ref_G_surf=ref_G)
    erg_state_lo = pre_warm["final_state"]

    # 2 & 3 & 4. Monetary shocks: expansion vs contraction & small vs large nonlinearity
    yb = simulate_two_type_ge(pol_reg, pol_pro, lam_star, ds_base, ref_G_surf=ref_G, init_ergodic_Q=erg_state_lo)
    mon_shocks: Dict[str, Any] = {}
    for s_pct in (-5.0, -2.0, -1.0, -0.6, 0.5, 0.6, 1.0, 2.0, 5.0):
        s_log = s_pct / 100.0
        dsm = ds_base.copy()
        dsm[0] += s_log
        ym = simulate_two_type_ge(pol_reg, pol_pro, lam_star, dsm, ref_G_surf=ref_G, init_ergodic_Q=erg_state_lo)
        ic = 100.0 * (ym["c"] - yb["c"]) / s_log
        ip = 100.0 * (ym["pi"][0] - yb["pi"][0]) / s_log
        mon_shocks[f"{s_pct:+.1f}pct"] = {
            "h0_output_share_pct": round(float(ic[0]), 2),
            "h0_price_pass_through_pct": round(float(ip), 2),
            "cir12": round(float(np.sum(ic[:12]) / 100.0), 3),
            "cir36": round(float(np.sum(ic[:36]) / 100.0), 3),
            "cir60": round(float(np.sum(ic[:60]) / 100.0), 3),
            "pos_tail": round(float(np.sum(ic[ic > 0.0]) / 100.0), 3),
            "neg_tail": round(float(np.sum(ic[ic < 0.0]) / 100.0), 3),
            "hl_months": round(float(_compute_half_life(ic)), 2),
        }

    mon_asym = {}
    for mag in (0.6, 1.0, 2.0, 5.0):
        kp, km = f"+{mag:.1f}pct", f"-{mag:.1f}pct"
        pos_c = float(mon_shocks[kp]["cir36"])
        neg_c = float(mon_shocks[km]["cir36"])
        # Sign-safe ratio: only define contraction/expansion ratio when expansion CIR36 > 0.05 (else flag overshoot)
        if pos_c > 0.05:
            rat_val: Optional[float] = round(neg_c / pos_c, 3)
            rat_note = "valid"
        else:
            rat_val = None
            rat_note = "pos_cir36_nonpositive_overshoot"
        mon_asym[f"pm_{mag:.1f}pct"] = {
            "pos_cir36": pos_c,
            "neg_cir36": neg_c,
            "neg_over_pos_cir36": rat_val,
            "ratio_status": rat_note,
            "pos_h0_pi": mon_shocks[kp]["h0_price_pass_through_pct"],
            "neg_h0_pi": mon_shocks[km]["h0_price_pass_through_pct"],
        }

    # 5. High-inflation (10%/yr) regime frequency surge & Phillips-curve steepening
    # Report BOTH (a) endogenous-Kalman 180m drift (exact match to pure theory eval_pure_theory_track1_extensions.py)
    # and (b) fixed-f12 (3.36% frozen vs 10.0% frozen) for clean pricing-band comparison.
    mu_hi = 0.10 / 12.0
    n_pre_hi = 180
    ds_hi_endog_base = np.full(n_pre_hi + H, mu_hi, dtype=np.float64)
    ds_hi_endog_hit = ds_hi_endog_base.copy()
    ds_hi_endog_hit[n_pre_hi] += 0.01
    yb_he_full = simulate_two_type_ge(pol_reg, pol_pro, lam_star, ds_hi_endog_base, ref_G_surf=ref_G, init_ergodic_Q=erg_state_lo)
    yt_he_full = simulate_two_type_ge(pol_reg, pol_pro, lam_star, ds_hi_endog_hit, ref_G_surf=ref_G, init_ergodic_Q=erg_state_lo)
    hi_endog_f = float(yb_he_full["freq"][n_pre_hi] * 100.0)
    hi_endog_f12 = float(yb_he_full["f12"][n_pre_hi - 1])
    hi_endog_ic = 100.0 * (yt_he_full["c"][n_pre_hi : n_pre_hi + H] - yb_he_full["c"][n_pre_hi : n_pre_hi + H]) / 0.01
    hi_endog_h0_pi = float(100.0 * (yt_he_full["pi"][n_pre_hi] - yb_he_full["pi"][n_pre_hi]) / 0.01)

    # Fixed-f12 apples-to-apples (3.36% frozen vs 10.0% frozen; explicit f12_override_path prevents t=480 fallback)
    pre_hi = simulate_two_type_ge(
        pol_reg, pol_pro, lam_star, np.full(1, mu_hi),
        f12_override_path=np.full(1, 10.0), n_burn=480, ref_G_surf=ref_G, burn_mu=mu_hi, burn_f12_pct=10.0,
    )
    assert abs(float(pre_hi["f12"][-1]) - 10.0) < 1e-9
    erg_state_hi = pre_hi["final_state"]
    ds_hi_base = np.full(H, mu_hi, dtype=np.float64)
    ds_hi_hit10 = ds_hi_base.copy()
    ds_hi_hit10[0] += 0.01
    ds_lo_hit10 = ds_base.copy()
    ds_lo_hit10[0] += 0.01
    f12_lo_frz = np.full(H, 1200.0 * p_ref.mu, dtype=np.float64)
    f12_hi_frz = np.full(H, 10.0, dtype=np.float64)
    yb_lo_frz = simulate_two_type_ge(pol_reg, pol_pro, lam_star, ds_base, f12_override_path=f12_lo_frz, ref_G_surf=ref_G, init_ergodic_Q=erg_state_lo)
    yt_lo_frz = simulate_two_type_ge(pol_reg, pol_pro, lam_star, ds_lo_hit10, f12_override_path=f12_lo_frz, ref_G_surf=ref_G, init_ergodic_Q=erg_state_lo)
    yb_hi = simulate_two_type_ge(pol_reg, pol_pro, lam_star, ds_hi_base, f12_override_path=f12_hi_frz, ref_G_surf=ref_G, burn_mu=mu_hi, init_ergodic_Q=erg_state_hi)
    yt_hi = simulate_two_type_ge(pol_reg, pol_pro, lam_star, ds_hi_hit10, f12_override_path=f12_hi_frz, ref_G_surf=ref_G, burn_mu=mu_hi, init_ergodic_Q=erg_state_hi)

    lo_f_det = float(yb["freq"][0] * 100.0)
    hi_f_det = float(yb_hi["freq"][0] * 100.0)
    lo_frz_h0_pi = float(100.0 * (yt_lo_frz["pi"][0] - yb_lo_frz["pi"][0]) / 0.01)
    hi_frz_h0_pi = float(100.0 * (yt_hi["pi"][0] - yb_hi["pi"][0]) / 0.01)
    hi_frz_ic = 100.0 * (yt_hi["c"] - yb_hi["c"]) / 0.01
    lo_frz_ic = 100.0 * (yt_lo_frz["c"] - yb_lo_frz["c"]) / 0.01

    phillips_hi = {
        # Primary apples-to-apples endogenous Kalman protocol (matches pure-theory 180m drift protocol)
        "low_det_freq_pct": round(lo_f_det, 2),
        "high_10pct_freq_pct": round(hi_endog_f, 2),
        "high_10pct_endog_f12_pct": round(hi_endog_f12, 2),
        "freq_surge_ratio": round(hi_endog_f / max(lo_f_det, 1e-6), 3),
        "low_h0_pi_1pct": mon_shocks["+1.0pct"]["h0_price_pass_through_pct"],
        "high_h0_pi_1pct": round(hi_endog_h0_pi, 2),
        "h0_pi_steepening_ratio": round(hi_endog_h0_pi / max(mon_shocks["+1.0pct"]["h0_price_pass_through_pct"], 1e-6), 3),
        "low_cir36_1pct": mon_shocks["+1.0pct"]["cir36"],
        "high_cir36_1pct": round(float(np.sum(hi_endog_ic[:36]) / 100.0), 3),
        # Fixed-f12 pure pricing-band comparison (3.36% frozen vs 10.0% frozen)
        "fixed_f12_comparison": {
            "low_freq_pct": round(float(yb_lo_frz["freq"][0] * 100.0), 2),
            "high_freq_pct": round(hi_f_det, 2),
            "freq_surge_ratio": round(hi_f_det / max(float(yb_lo_frz["freq"][0] * 100.0), 1e-6), 3),
            "low_h0_pi_1pct": round(lo_frz_h0_pi, 2),
            "high_h0_pi_1pct": round(hi_frz_h0_pi, 2),
            "h0_pi_steepening_ratio": round(hi_frz_h0_pi / max(lo_frz_h0_pi, 1e-6), 3),
            "low_cir36_1pct": round(float(np.sum(lo_frz_ic[:36]) / 100.0), 3),
            "high_cir36_1pct": round(float(np.sum(hi_frz_ic[:36]) / 100.0), 3),
        },
        "baseline_c_sd_pct": round(float(np.std(yb["c"]) * 100.0), 5),
    }

    # 6. Werning expectation pass-through: exogenous +1pp shift in f12 from 3.36% steady baseline
    f12_base_w = np.full(12, 1200.0 * p_ref.mu, dtype=np.float64)
    f12_plus1_w = f12_base_w + 1.0
    yw0 = simulate_two_type_ge(pol_reg, pol_pro, lam_star, np.full(12, p_ref.mu), f12_override_path=f12_base_w, ref_G_surf=ref_G, init_ergodic_Q=erg_state_lo)
    yw1 = simulate_two_type_ge(pol_reg, pol_pro, lam_star, np.full(12, p_ref.mu), f12_override_path=f12_plus1_w, ref_G_surf=ref_G, init_ergodic_Q=erg_state_lo)
    werning_pt = round(float(1200.0 * (yw1["pi"][0] - yw0["pi"][0])), 4)  # ann pp pi per +1pp ann f12 (impact m0, fixed S)
    werning_cum_12m = round(float(100.0 * (yw1["log_P"][11] - yw0["log_P"][11])), 4)  # 12m cum d(log P) per +1pp ann f12

    # Pure Werning (2022) constant-real-activity (fixed c_t = c_ss) impact GE clearing pass-through
    sigma_a = p_ref.sigma_nu / math.sqrt(1.0 - p_ref.rho_a ** 2)
    a_hist_w = np.linspace(-2.5 * sigma_a, 2.5 * sigma_a, 21)
    Proba_w = _tauchen_1d(p_ref.rho_a, p_ref.sigma_nu, a_hist_w)
    rp_hist_w = np.linspace(-0.45, 0.45, 321)
    a_idx_w, a_w_w = _precompute_a_interp(a_hist_w, pol_reg.a_grid)
    Qa_reg_w = Proba_w.T @ erg_state_lo[0]
    Qa_pro_w = Proba_w.T @ erg_state_lo[1]
    c_ss_w = float(erg_state_lo[2])
    one_m_th = 1.0 - p_ref.theta
    w_reg_w, w_pro_w = 1.0 - float(lam_star), float(lam_star)

    def _clear_fixed_c(f12_val: float) -> float:
        sLr, sUr, wLr, wUr, gur, gdr = _interp_ss_at_f12_a(
            f12_val, pol_reg.f12_grid, a_idx_w, a_w_w, pol_reg.s_L, pol_reg.s_U, pol_reg.w_L, pol_reg.w_U, pol_reg.g_up, pol_reg.g_dn
        )
        sLp, sUp, wLp, wUp, gup, gdp = _interp_ss_at_f12_a(
            f12_val, pol_pro.f12_grid, a_idx_w, a_w_w, pol_pro.s_L, pol_pro.s_U, pol_pro.w_L, pol_pro.w_U, pol_pro.g_up, pol_pro.g_dn
        )
        def _res_fc(pi_cand: float) -> float:
            er = _young_2d_price_residual(
                pi_cand, Qa_reg_w, a_hist_w, rp_hist_w, sLr, sUr, wLr, wUr, gur, gdr,
                CONT_MENU_ARR, c_ss_w + pi_cand, ss_mc.log_C_ss, pol_reg.beta_c, p_ref.theta,
            )
            ep = _young_2d_price_residual(
                pi_cand, Qa_pro_w, a_hist_w, rp_hist_w, sLp, sUp, wLp, wUp, gup, gdp,
                CONT_MENU_ARR, c_ss_w + pi_cand, ss_mc.log_C_ss, pol_pro.beta_c, p_ref.theta,
            )
            agg = w_reg_w * math.exp(one_m_th * er) + w_pro_w * math.exp(one_m_th * ep)
            return math.log(max(agg, 1e-300)) / one_m_th
        return _solve_period_clearing(_res_fc, p_ref.mu)

    pi_fc_0 = _clear_fixed_c(1200.0 * p_ref.mu)
    pi_fc_1 = _clear_fixed_c(1200.0 * p_ref.mu + 1.0)
    werning_fixed_c_m0 = round(float(1200.0 * (pi_fc_1 - pi_fc_0)), 4)

    # 7. Common cost pass-through asymmetry (±5%, ±10%, phased monthly & quarterly 4x2.5%) — report h71 long-run neutrality
    cost_out: Dict[str, Any] = {}
    for sname, mag, kind in (
        ("up_5", 0.05, "one"), ("dn_5", -0.05, "one"),
        ("up_10", 0.10, "one"), ("dn_10", -0.10, "one"),
        ("phased_4x2.5_monthly", 0.10, "phased_m"),
        ("phased_4x2.5_quarterly", 0.10, "phased_q"),
    ):
        tau = np.full(H, mag, dtype=np.float64)
        if kind == "phased_m":
            tau[:] = 0.0
            for m_i in range(4):
                tau[m_i:] += 0.025
        elif kind == "phased_q":
            tau[:] = 0.0
            for q in range(4):
                tau[q * 3 :] += 0.025
        yt = simulate_two_type_ge(pol_reg, pol_pro, lam_star, ds_base, common_cost_path=tau, ref_G_surf=ref_G, init_ergodic_Q=erg_state_lo)
        pt = (yt["log_P"] - yb["log_P"]) / mag
        cost_out[sname] = {
            "h0_pt_pct": round(100.0 * float(pt[0]), 2),
            "h3_pt_pct": round(100.0 * float(pt[3]), 2),
            "h11_pt_pct": round(100.0 * float(pt[11]), 2),
            "h71_pt_pct": round(100.0 * float(pt[71]), 2),
        }
    cost_out["asym_5_h0"] = round(cost_out["up_5"]["h0_pt_pct"] / max(cost_out["dn_5"]["h0_pt_pct"], 0.1), 3)
    cost_out["asym_10_h0"] = round(cost_out["up_10"]["h0_pt_pct"] / max(cost_out["dn_10"]["h0_pt_pct"], 0.1), 3)

    # 8. Exact 2-Sector Matched Pure-Theory RE Benchmark (separates heterogeneity composition vs behavioral pricing)
    two_sec_re = _eval_two_sector_re_matched(
        re_surf, st_reg["freq_pct"], st_pro["freq_pct"], lam_star, p_ref, ss_mc, ref_G, exp_kalman
    )
    k_llm = float(st_mix["kurtosis"])
    k_2sec = float(two_sec_re["steady_mixture"]["kurtosis"])
    k_1sec_eng = float(two_sec_re["same_engine_1sec_re_kurtosis"])
    two_sec_re["alvarez_lippi_composition_kurtosis_share_pct"] = (
        round(100.0 * (k_2sec - k_1sec_eng) / max(k_llm - k_1sec_eng, 1e-6), 1)
        if k_llm > k_1sec_eng + 0.02 else None
    )
    two_sec_re["composition_share_vs_sealed_1sec_re_pct"] = (
        round(100.0 * (k_2sec - pure_re_kurt) / max(k_llm - pure_re_kurt, 1e-6), 1)
        if k_llm > pure_re_kurt + 0.02 else None
    )

    # 9. Three-Layer Expectation Decomposition (Layer 1 Frozen f12 | Layer 2 RE-Kalman | Layer 3 Coupled pi-C1)
    # Layer 1: Frozen f12 === 3.36% (pure Ss geometry, zero expectation feedback)
    f12_frz_path = np.full(H, 1200.0 * p_ref.mu, dtype=np.float64)
    l1_shocks: Dict[str, Any] = {}
    for s_pct in (-1.0, 0.5, 0.6, 1.0, 5.0):
        s_log = s_pct / 100.0
        dsm = ds_base.copy()
        dsm[0] += s_log
        ym = simulate_two_type_ge(
            pol_reg, pol_pro, lam_star, dsm, f12_override_path=f12_frz_path,
            ref_G_surf=ref_G, init_ergodic_Q=erg_state_lo,
        )
        ic = 100.0 * (ym["c"] - yb_lo_frz["c"]) / s_log
        l1_shocks[f"{s_pct:+.1f}pct"] = {
            "h0_pi_pct": round(float(100.0 * (ym["pi"][0] - yb_lo_frz["pi"][0]) / s_log), 2),
            "cir36": round(float(np.sum(ic[:36]) / 100.0), 3),
            "hl_months": round(float(_compute_half_life(ic)), 2),
        }
    layer1_frozen = {
        "shocks": l1_shocks,
        "pm1_asym_cir36": round(l1_shocks["-1.0pct"]["cir36"] / max(abs(l1_shocks["+1.0pct"]["cir36"]), 1e-6), 3),
        "nonlin_5_over_05_cir36": round(l1_shocks["+5.0pct"]["cir36"] / max(abs(l1_shocks["+0.5pct"]["cir36"]), 1e-6), 3),
    }

    # Layer 3: Mean-Preserving Realized-Inflation Consecutive-Run C1 Coupled GE
    exp_pi_c1 = MeanPreservingPiC1Exp(
        p_ref,
        slope_1m=float(c1_out["slope_1m"]),
        slope_up_run=float(c1_out["slope_up_run"]),
        slope_dn_run=float(c1_out["slope_dn_run"]),
        f12_base_pct=1200.0 * p_ref.mu,
    )
    pol_reg_l3 = ContinuousFreeGrid2DPolicy(
        pol_reg.name + "-l3", pol_reg.f12_grid, pol_reg.a_grid, pol_reg.gap_grid,
        (pol_reg.s_L, pol_reg.s_U, pol_reg.w_L, pol_reg.w_U, pol_reg.g_up, pol_reg.g_dn),
        p_ref, ss_mc, exp_pi_c1, pol_reg.beta_c,
    )
    pol_pro_l3 = ContinuousFreeGrid2DPolicy(
        pol_pro.name + "-l3", pol_pro.f12_grid, pol_pro.a_grid, pol_pro.gap_grid,
        (pol_pro.s_L, pol_pro.s_U, pol_pro.w_L, pol_pro.w_U, pol_pro.g_up, pol_pro.g_dn),
        p_ref, ss_mc, exp_pi_c1, pol_pro.beta_c,
    )
    st_l3 = _eval_steady_moments(pol_reg_l3, pol_pro_l3, lam_star, p_ref, ref_G, T_steady=600, burn=120)
    yb_l3 = simulate_two_type_ge(pol_reg_l3, pol_pro_l3, lam_star, ds_base, ref_G_surf=ref_G, init_ergodic_Q=erg_state_lo)
    l3_shocks: Dict[str, Any] = {}
    for s_pct in (-1.0, 0.6, 1.0, 5.0):
        s_log = s_pct / 100.0
        dsm = ds_base.copy()
        dsm[0] += s_log
        ym = simulate_two_type_ge(pol_reg_l3, pol_pro_l3, lam_star, dsm, ref_G_surf=ref_G, init_ergodic_Q=erg_state_lo)
        ic = 100.0 * (ym["c"] - yb_l3["c"]) / s_log
        l3_shocks[f"{s_pct:+.1f}pct"] = {
            "h0_pi_pct": round(float(100.0 * (ym["pi"][0] - yb_l3["pi"][0]) / s_log), 2),
            "cir36": round(float(np.sum(ic[:36]) / 100.0), 3),
            "hl_months": round(float(_compute_half_life(ic)), 2),
            "peak_f12_pct": round(float(np.max(ym["f12"][:12])), 3),
        }
    # Persistent multi-month trend shocks (verify genuine C1 regime switch activation w > 0)
    def _eval_persistent_shock(dur_m: int, step_m: float) -> Dict[str, Any]:
        ds_p = ds_base.copy()
        ds_p[:dur_m] += step_m
        ym_p = simulate_two_type_ge(pol_reg_l3, pol_pro_l3, lam_star, ds_p, ref_G_surf=ref_G, init_ergodic_Q=erg_state_lo)
        ic_p = 100.0 * (ym_p["c"] - yb_l3["c"]) / (dur_m * step_m)
        # Recompute max realized-inflation run weight w over t=0..11
        pi_pad = np.concatenate([np.full(6, p_ref.mu), ym_p["pi"][:12]])
        max_w = 0.0
        for ti in range(12):
            dev_pi = pi_pad[ti + 1 : ti + 7] - p_ref.mu
            w2 = float(np.clip((float(np.min(dev_pi[-2:])) - exp_pi_c1.run_thresh_m) / max(exp_pi_c1.run_thresh_m, 1e-6), 0.0, 1.0))
            w3 = float(np.clip((float(np.min(dev_pi[-3:])) - exp_pi_c1.run_thresh_m) / max(exp_pi_c1.run_thresh_m, 1e-6), 0.0, 1.0))
            max_w = max(max_w, 0.5 * w2 + 0.5 * w3)
        return {
            "peak_f12_pct": round(float(np.max(ym_p["f12"][:12])), 3),
            "max_run_weight_w": round(max_w, 3),
            "cir36_per_cum_shock": round(float(np.sum(ic_p[:36]) / 100.0), 3),
            "neg_tail_per_cum_shock": round(float(np.sum(ic_p[ic_p < 0.0]) / 100.0), 3),
        }

    layer3_coupled_c1 = {
        "steady_mixture": st_l3,
        "shocks": l3_shocks,
        "persistent_6m_p030_shock": _eval_persistent_shock(6, 0.0030),
        "persistent_3m_p060_shock": _eval_persistent_shock(3, 0.0060),
    }

    # 10. Central bank natural-language communication GE disinflation (6pp: 9.36% -> 3.36%)
    # Explicit f12_override_path=[9.36] prevents t=480 fallback; separate pre-gap from incremental drop & report DiD!
    mu_pre = p_ref.mu + 0.06 / 12.0
    f12_pre_target = 1200.0 * mu_pre
    pre_dis = simulate_two_type_ge(
        pol_reg, pol_pro, lam_star, np.full(1, mu_pre),
        f12_override_path=np.full(1, f12_pre_target),
        n_burn=480, ref_G_surf=ref_G, burn_mu=mu_pre, burn_f12_pct=f12_pre_target,
    )
    assert abs(float(pre_dis["f12"][-1]) - f12_pre_target) < 1e-9
    erg_state_dis = pre_dis["final_state"]
    c_ss_pre = float(erg_state_dis[2])
    c_ss_lo = float(yb["c"][-1])
    pre_gap_vs_lo_pct = round(100.0 * (c_ss_pre - c_ss_lo), 3)

    ds_dis = np.full(H, p_ref.mu, dtype=np.float64)
    cb_ge: Dict[str, Any] = {"pre_disinflation_c_gap_vs_lo_pct": pre_gap_vs_lo_pct}
    cb_paths: Dict[str, np.ndarray] = {}
    for regime in ("silent", "hawkish", "ambiguous"):
        rm = cb_out["by_regime"][regime]
        f_m0 = float(rm["m0"]["f12_mean_pct"])
        f_m3 = float(rm["m3"]["f12_mean_pct"])
        f_m6 = float(rm["m6"]["f12_mean_pct"])
        f_long = 1200.0 * p_ref.mu
        knots_t = np.array([0, 3, 6, 18, H - 1], dtype=np.float64)
        knots_f = np.array([f_m0, f_m3, f_m6, f_long, f_long], dtype=np.float64)
        f_path = np.interp(np.arange(H, dtype=np.float64), knots_t, knots_f)
        yd = simulate_two_type_ge(
            pol_reg, pol_pro, lam_star, ds_dis, f12_override_path=f_path,
            ref_G_surf=ref_G, burn_mu=mu_pre, init_ergodic_Q=erg_state_dis,
        )
        cb_paths[regime] = yd["c"]
        gap_vs_lo = 100.0 * (yd["c"] - c_ss_lo)
        gap_vs_pre = 100.0 * (yd["c"] - c_ss_pre)
        cb_ge[regime] = {
            "f12_m0_m3_m6": [round(f_m0, 2), round(f_m3, 2), round(f_m6, 2)],
            "trough_vs_pre_pct": round(float(np.min(gap_vs_pre[:24])), 3),
            "trough_vs_lo_pct": round(float(np.min(gap_vs_lo[:24])), 3),
            "sr60_vs_lo": round(float(-np.sum(gap_vs_lo[:60]) / 12.0 / 6.0) + 0.0, 4),
            "sr60_below_pre": round(float(-np.sum(np.minimum(gap_vs_pre[:60], 0.0)) / 12.0 / 6.0) + 0.0, 4),
            "cum_excess_pi_12m_pp": round(float(np.sum(1200.0 * yd["pi"][:12] - 1200.0 * p_ref.mu) / 12.0), 3),
        }
    # Invariant DiD treatment effect (cancels c_ss_pre & c_ss_lo identically)
    cb_ge["hawkish_minus_silent_diff"] = {
        "cum_output_gain_60m_pp_yrs": round(float(np.sum(100.0 * (cb_paths["hawkish"][:60] - cb_paths["silent"][:60])) / 12.0), 4),
        "peak_output_advantage_pct": round(float(np.max(100.0 * (cb_paths["hawkish"][:24] - cb_paths["silent"][:24]))), 3),
        "delta_sr60_hawk_minus_silent": round(cb_ge["hawkish"]["sr60_vs_lo"] - cb_ge["silent"]["sr60_vs_lo"], 4),
        "cum_excess_pi_12m_diff_pp": round(cb_ge["hawkish"]["cum_excess_pi_12m_pp"] - cb_ge["silent"]["cum_excess_pi_12m_pp"], 3),
    }

    exp_reg_n = len(build_grid_cells_for_tier(reg_diag["grid_tier"])) * 3
    exp_pro_n = len(build_grid_cells_for_tier(pro_diag["grid_tier"])) * 3
    reg_dedup = [r for lst in reg_by_id.values() for r in lst]
    pro_dedup = [r for lst in pro_by_id.values() for r in lst]
    m3_dedup = [r for lst in m3_by_id.values() for r in lst]
    aud_reg = _audit_records(reg_dedup)
    aud_pro = _audit_records(pro_dedup)
    aud_reg["expected_records"] = exp_reg_n
    aud_reg["missing_reps"] = max(0, exp_reg_n - aud_reg["n_ok"])
    aud_pro["expected_records"] = exp_pro_n
    aud_pro["missing_reps"] = max(0, exp_pro_n - aud_pro["n_ok"])

    return {
        "model": model_name,
        "thinking_level": thinking_level,
        "audit": {
            "regular": aud_reg,
            "proactive": aud_pro,
            "mod3": _audit_records(m3_dedup),
        },
        "regular_diagnostics": reg_diag,
        "proactive_diagnostics": pro_diag,
        "steady_regular_only": st_reg,
        "steady_proactive_only": st_pro,
        "calibration": {
            "target_freq_pct": target_freq,
            "lam_proactive": lam_star,
            "status": cal_status,
        },
        "steady_mixture": st_mix,
        "two_sector_re_matched": two_sec_re,
        "expectation_layers": {
            "layer1_frozen_f12": layer1_frozen,
            "layer2_re_kalman_summary": {
                "cir36_06pct": mon_shocks["+0.6pct"]["cir36"],
                "hl_months": mon_shocks["+0.6pct"]["hl_months"],
                "pm1_asym_cir36": mon_asym["pm_1.0pct"]["neg_over_pos_cir36"],
                "var_c_x1e4": st_mix["var_c_x1e4"],
            },
            "layer3_coupled_pi_c1": layer3_coupled_c1,
        },
        "monetary_shocks": mon_shocks,
        "monetary_expansion_vs_contraction": mon_asym,
        "high_inflation_phillips_steepening": phillips_hi,
        "werning_expectation_passthrough_fixedS": werning_pt,
        "werning_expectation_passthrough_cum12m_fixedS": werning_cum_12m,
        "werning_expectation_passthrough_fixedC": werning_fixed_c_m0,
        "common_cost_passthrough": cost_out,
        "c1_extrapolation": c1_out,
        "c2_preannounced": c2_out,
        "cb_communication_micro": cb_out,
        "cb_communication_ge_disinflation": cb_ge,
        "elapsed_seconds": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Track 1 Step 6A/6B Cross-Family GE Comparison")
    parser.add_argument("--models", nargs="+", default=["deepseek-v4-pro", "gemini-4-carbon"])
    parser.add_argument("--out-name", default="track1_v41_clean_comparison.json")
    parser.add_argument("--beta-c-mode", choices=("fixed_030", "physical_floor", "reset_slope"), default="fixed_030")
    parser.add_argument("--tier-override", choices=("auto", "skel", "mid", "full"), default="auto")
    args = parser.parse_args()

    master_v4 = json.loads((OUT_DIR / "ge_v4_master_summary.json").read_text(encoding="utf-8"))
    ext_v4 = json.loads((OUT_DIR / "pure_theory_track1_extensions_v4.json").read_text(encoding="utf-8"))
    npz = np.load(OUT_DIR / "ge_v4_policies.npz")
    ref_G = (
        np.asarray(npz["beh_re_rho099_G_surf"], dtype=np.float64),
        np.asarray(npz["beh_re_rho099_z_grid"], dtype=np.float64),
        np.asarray(npz["beh_re_rho099_rad_grid"], dtype=np.float64),
    )

    p_ref = model_c_rho099_params(psi_rev=FORMAL_MENU_COST_USD / 100_000.0)
    ss_mc = compute_steady_state(p_ref)
    kal = solve_public_kalman(p_ref)
    re_surf = _extract_re_ss_surface(master_v4, npz, p_ref)

    model_tl = {"deepseek-v4-pro": "LOW", "gemini-4-carbon": "MEDIUM"}

    pure_benchmarks = {}
    for vkey, label in (
        ("re_rho099", "RE"),
        ("cog_mq085", "CD"),
        ("diag_theta05", "DE"),
        ("diag_cog_05_085", "DE+CD"),
    ):
        mv = master_v4["variants"][vkey]
        ev = ext_v4["variants"][vkey]
        c1_rows_v = {r["scenario"]: r.get("beh_over_re_revision_ratio") for r in mv["c1_extrapolation"]["rows"]}
        c2_cont = mv["preannounced_c2_test"]["calibrated_psi_continuous"]
        steady_sL = float(c2_cont["steady_inaction_band"][0])
        l1_band = c2_cont["band_by_lead"]["L1"]
        pure_benchmarks[label] = {
            "freq_pct": round(float(mv["steady_continuous"]["f_a_monthly"]) * 100.0, 2),
            "kurtosis": _compute_pure_theory_kurtosis(vkey, master_v4, npz),
            "var_c_x1e4": round(float(mv["steady_continuous"]["act_var_c_x1e4"]), 3),
            "cir36_06pct": round(float(mv["monetary_irf"]["cum_output_mult_36m"]), 3),
            "hl_months": round(float(mv["monetary_irf"]["half_life_months"]), 2),
            "asym_pm1_cir36": ev["expansion_vs_contraction"]["pm_1.0pct"]["neg_over_pos_cir36"],
            "nonlin_5_over_05": ev["small_vs_large_nonlinearity"]["large5_over_small05_cir36"],
            "hi_10pct_freq_ratio": ev["high_inflation_phillips_steepening"]["freq_surge_ratio_10pct_over_336"],
            "hi_10pct_h0_steepen": ev["high_inflation_phillips_steepening"]["shock_10pct_low_vs_high"]["h0_pi_steepening_ratio"],
            "werning_fixedS": round(float(mv["werning_passthrough"]["werning_fixed_s_ge_passthrough_ann"]), 3),
            "werning_fixedC": round(float(mv["werning_passthrough"]["werning_fixed_c_ge_passthrough_ann"]), 3),
            "cost_asym_5_nonmit": round(float(mv["common_cost_tariffs"]["asymmetry_5pct_h0_ratio"]), 2),
            "cost_asym_10_nonmit": round(float(mv["common_cost_tariffs"]["asymmetry_10pct_h0_ratio"]), 2),
            "cost_asym_5_mit": round(float(mv["mit_exact_cost_tariffs"]["asymmetry_5pct_h0_ratio"]), 2),
            "cost_asym_10_mit": round(float(mv["mit_exact_cost_tariffs"]["asymmetry_10pct_h0_ratio"]), 2),
            "c1_ratio_1m_vs_3m": [
                round(float(c1_rows_v["one_shock_+0.6"]), 2),
                round(float(c1_rows_v["three_shocks_+0.6"]), 2),
            ],
            "c2_probe_interior_adj_pct": round(float(c2_cont["probe_6pt_preannounced_t0"]["adj_rate"]) * 100.0, 2),
            "c2_L1_sL_shift_pp": round(100.0 * (float(l1_band["lower_band"]) - steady_sL), 2),
            "c2_L1_sU_shift_pp": round(float(l1_band["upper_band_shift_pp"]), 2),
            "c2_L1_rp_star_shift_pp": round(float(l1_band["rp_star_shift_pp"]), 2),
            "c2_cross_section_cum_pp": round(float(c2_cont["cross_section_pre_shock"]["cum_excess_infl_pp"]), 3),
        }

    tier_ovr = None if args.tier_override == "auto" else args.tier_override
    pure_re_kurt = float(pure_benchmarks["RE"]["kurtosis"])
    llm_out: Dict[str, Any] = {}
    detected_tiers: Dict[str, str] = {}
    for m in args.models:
        print(
            f"\n>>> Evaluating Track 1 GE for {m} ({model_tl[m]}, beta_c_mode={args.beta_c_mode}, tier={args.tier_override}) ...",
            flush=True,
        )
        res = _evaluate_one_model_ge(
            m, model_tl[m], p_ref, ss_mc, kal, ref_G, re_surf, pure_re_kurt,
            beta_c_mode=args.beta_c_mode, tier_override=tier_ovr,
        )
        llm_out[m] = res
        detected_tiers[m] = f"{res['regular_diagnostics']['grid_tier']}/{res['proactive_diagnostics']['grid_tier']}"
        st = res["steady_mixture"]
        t2 = res["two_sector_re_matched"]
        l1 = res["expectation_layers"]["layer1_frozen_f12"]
        l3 = res["expectation_layers"]["layer3_coupled_pi_c1"]
        m06 = res["monetary_shocks"]["+0.6pct"]
        print(
            f"  [{m}] tier={detected_tiers[m]} | lam_pro={res['calibration']['lam_proactive']} | "
            f"mix={st['freq_pct']}% |dp|={st['mean_abs_dp_pct']}% Kurt={st['kurtosis']} (2SecRE={t2['steady_mixture']['kurtosis']}, comp={t2['alvarez_lippi_composition_kurtosis_share_pct']}%) | "
            f"CIR36(+0.6%) [L1_frz={l1['shocks']['+0.6pct']['cir36']} | L2_RE={m06['cir36']} | L3_C1={l3['shocks']['+0.6pct']['cir36']} | 2SecRE={t2['cir36_06pct']}] | "
            f"reset_beta_c={res['regular_diagnostics']['beta_c']['reset_price_slope_beta_c']}/{res['proactive_diagnostics']['beta_c']['reset_price_slope_beta_c']} | "
            f"Werning(S_m0/12m/C_m0)={res['werning_expectation_passthrough_fixedS']}/{res['werning_expectation_passthrough_cum12m_fixedS']}/{res['werning_expectation_passthrough_fixedC']} | "
            f"Cost5/10={res['common_cost_passthrough']['asym_5_h0']}x/{res['common_cost_passthrough']['asym_10_h0']}x (h71={res['common_cost_passthrough']['up_10']['h71_pt_pct']}%) | "
            f"L3_steady_f12={l3['steady_mixture']['f12_mean_pct']}% (clamp_hi={l3['steady_mixture']['f12_clamp_hi_pct']}%)",
            flush=True,
        )

    final = {
        "meta": {
            "experiment": "Track 1 Unified GE Evaluation — Pure Theory (1-Sec & Matched 2-Sec) vs Cross-Family LLMs (SPP v4.1 Version B)",
            "evaluator_version": "v4.5-plan2-final",
            "expectation_layers": "Layer 1 Frozen f12 | Layer 2 RE-Kalman (primary) | Layer 3 Mean-Preserving Realized-Pi Consecutive-Run C1 (run_thresh_m=0.12pp/mo)",
            "beta_c_mode": args.beta_c_mode,
            "tier_override": args.tier_override,
            "detected_tiers": detected_tiers,
            "grid_cells_mid": 172,
            "mod3_reps": 5,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        },
        "pure_theory_benchmarks": pure_benchmarks,
        "llm_models": llm_out,
    }
    out_path = OUT_DIR / args.out_name
    # Preserve separately computed cross-family ensemble, reset_slope robustness, and audit summary blocks
    if out_path.exists():
        prev_doc = json.loads(out_path.read_text(encoding="utf-8"))
        for keep_key in ("cross_family_ensemble", "robustness_reset_slope", "audit_verification_summary"):
            if keep_key in prev_doc:
                final[keep_key] = prev_doc[keep_key]
    out_path.write_text(json.dumps(final, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved full Track 1 GE comparison -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
