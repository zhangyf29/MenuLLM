"""
MenuLLM — 阶段 1 统一 36 点微型探针与五大早筛运行器
=====================================================
基于 Model C (rho099, sm=0.70) 精确理性预期贝尔曼策略表（re_ge_policies.npz），
对冻结大语言模型执行端到端流程验证与五大实证早筛：
  模块 A：36 点正交状态网格（3 相对价位 x 3 成本水平 x 4 宏观历史）vs 精确 RE 11 档解
  模块 B：固定预期 F_t=3.36% 控制实验下的 +-10% / +-5% 成本冲击涨跌非对称与双重偏离
  模块 C：反向张力早筛（C1 已实现新息外推 vs 卡尔曼最优；C2 提前宣布 3 个月后 +10% 关税的前瞻短视）
  模块 D：跨数量级菜单成本单调性（$0 / $500 / $2,125 / $5,000 / $10,000）
  模块 E：抗 Nagel (2026) 稳健性（模板 A/B 与选项倒序 C）+ 4 次自然语言事后机制追问
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

CODE_DIR = pathlib.Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from ge_4d_persistent_solver import (
    DEFAULT_DISCRETE_MENU,
    GE4DParams,
    _tauchen_1d,
    compute_steady_state,
    forecast_12m_growth,
    macro_aggregates_from_c,
    solve_public_kalman,
)
from llm_client import CachedGeminiClient, LLMRequest
from prompts import (
    DISCRETE_MENU_PCT,
    FirmFinancialSnapshot,
    build_followup_user_prompt,
    build_system_prompt,
    build_user_prompt,
    validate_fixed_exp_response,
    validate_full_response,
)

OUT_DIR = CODE_DIR.parent / "实验输出"
POLICIES_PATH = OUT_DIR / "re_ge_policies.npz"


class REModelCOracle:
    """从 re_ge_policies.npz 读取 Model C (rho099) 精确 4D 贝尔曼策略与卡尔曼基准。"""

    def __init__(self) -> None:
        self.params = GE4DParams(
            rho_z=0.99,
            sigma_u=0.000323630718729331,
            sigma_eta=0.0060,
            psi_rev=0.02125,
            action_mode="discrete_11",
        )
        self.ss = compute_steady_state(self.params)
        self.kal = solve_public_kalman(self.params)

        z = np.load(POLICIES_PATH)
        self.z_grid = z["ge4d_rho099_z_grid"]
        self.rad_grid = z["ge4d_rho099_rad_grid"]
        self.a_grid = z["ge4d_rho099_a_grid"]
        self.rp_grid = z["ge4d_rho099_rp_grid"]
        self.F_rp = z["ge4d_rho099_F_rp"]
        self.d_pol = z["ge4d_rho099_d_pol"]
        self.EV_disc = z["ge4d_rho099_disc_EV"]
        self.EV_cont = z["ge4d_rho099_EV"]
        self.Proba = _tauchen_1d(self.params.rho_a, self.params.sigma_nu, self.a_grid)
        self._fixed_exp_v_cache: Dict[Tuple[float, float, float], Tuple[np.ndarray, np.ndarray]] = {}

    def solve_fixed_exp_pe_bellman(
        self,
        cost_wedge_pct: float = 0.0,
        exp_inf_ann_pct: float = 3.36,
        menu_cost_usd: float = 2125.0,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """在固定宏观稳态与固定通胀预期下，精确求解 2D (a, rp) 11 档离散贝尔曼值函数 V 与最优策略 dp_pct。
        完全对齐模块 B（永久成本冲击）与模块 C2（提前宣布 3 个月后永久冲击）的提示词数学环境，零近似误差。
        """
        key = (round(cost_wedge_pct, 4), round(exp_inf_ann_pct, 4), round(menu_cost_usd, 2))
        if key in self._fixed_exp_v_cache:
            return self._fixed_exp_v_cache[key]

        n_a, n_rp = self.a_grid.shape[0], self.rp_grid.shape[0]
        Y_arr, mc_arr, _ = macro_aggregates_from_c(np.array([self.ss.log_C_ss]), self.params, self.ss)
        Y_t = float(Y_arr[0])
        mc_base = float(mc_arr[0]) * (1.0 + cost_wedge_pct / 100.0)
        mcst = (menu_cost_usd / 100_000.0) * self.ss.FlexSSY
        pi_m = (exp_inf_ann_pct / 100.0) / 12.0
        beta = self.params.beta
        theta = self.params.theta

        # Flow profit matrix pi_flow[ia, irp] for price at rp_grid[irp]
        p_real = np.exp(self.rp_grid)[None, :]  # (1, n_rp)
        mc_vec = (mc_base * np.exp(-self.a_grid))[:, None]  # (n_a, 1)
        pi_flow = (p_real - mc_vec) * (p_real ** (-theta)) * Y_t  # (n_a, n_rp)

        # Precompute target rp indices & linear weights for each discrete menu option
        menu_arr = np.array(DISCRETE_MENU_PCT, dtype=np.float64) / 100.0
        n_m = menu_arr.shape[0]
        # Target real price after action dp and next-month inflation erosion pi_m
        rp_min, rp_max = self.rp_grid[0], self.rp_grid[-1]
        step = (rp_max - rp_min) / (n_rp - 1)

        def _interp_rows(mat: np.ndarray, rp_query: np.ndarray) -> np.ndarray:
            pos = np.clip((rp_query - rp_min) / step, 0.0, n_rp - 1.000001)
            lo = pos.astype(np.int32)
            w = pos - lo
            return (1.0 - w)[None, :] * mat[:, lo] + w[None, :] * mat[:, lo + 1]

        # Precompute flow profit for every (ia, irp, m)
        flow_m = np.empty((n_m, n_a, n_rp), dtype=np.float64)
        rp_next_m = np.empty((n_m, n_rp), dtype=np.float64)
        for im, dp in enumerate(menu_arr):
            rp_cand = np.clip(self.rp_grid + dp, rp_min, rp_max)
            p_c = np.exp(rp_cand)[None, :]
            flow_m[im] = (p_c - mc_vec) * (p_c ** (-theta)) * Y_t - (mcst if dp != 0.0 else 0.0)
            rp_next_m[im] = np.clip(rp_cand - pi_m, rp_min, rp_max)

        V = pi_flow / (1.0 - beta)
        best_idx = np.zeros((n_a, n_rp), dtype=np.int32)
        for _ in range(400):
            EV_a = self.Proba @ V  # (n_a, n_rp)
            best_v = np.full((n_a, n_rp), -1e18, dtype=np.float64)
            for im in range(n_m):
                cand = flow_m[im] + beta * _interp_rows(EV_a, rp_next_m[im])
                mask = cand > best_v
                best_v = np.where(mask, cand, best_v)
                best_idx = np.where(mask, im, best_idx)
            if float(np.max(np.abs(best_v - V))) < 1e-9:
                V = best_v
                break
            V = best_v

        dp_pol = np.array(DISCRETE_MENU_PCT, dtype=np.int32)[best_idx]
        self._fixed_exp_v_cache[key] = (V, dp_pol)
        return V, dp_pol

    def re_permanent_cost_decision(
        self,
        a_val: float,
        rp_cur: float,
        cost_wedge_pct: float = 0.0,
        exp_inf_ann_pct: float = 3.36,
        menu_cost_usd: float = 2125.0,
    ) -> Dict[str, Any]:
        """模块 B 精确永久成本冲击（固定预期）RE 最优决策。"""
        V_perm, _ = self.solve_fixed_exp_pe_bellman(cost_wedge_pct, exp_inf_ann_pct, menu_cost_usd)
        ia = int(np.argmin(np.abs(self.a_grid - a_val)))
        a_use = float(self.a_grid[ia])
        Y_arr, mc_arr, _ = macro_aggregates_from_c(np.array([self.ss.log_C_ss]), self.params, self.ss)
        Y_t = float(Y_arr[0])
        mc_firm = float(mc_arr[0]) * math.exp(-a_use) * (1.0 + cost_wedge_pct / 100.0)
        mcst = (menu_cost_usd / 100_000.0) * self.ss.FlexSSY
        pi_m = (exp_inf_ann_pct / 100.0) / 12.0
        EV_row = (self.Proba[ia, :] @ V_perm)

        def _val(dp_pct: int) -> float:
            rp_new = rp_cur + dp_pct / 100.0
            p_real = math.exp(rp_new)
            flow = (p_real - mc_firm) * (p_real ** (-self.params.theta)) * Y_t - (mcst if dp_pct != 0 else 0.0)
            ev = float(np.interp(rp_new - pi_m, self.rp_grid, EV_row))
            return flow + self.params.beta * ev

        v_stay = _val(0)
        best_v = v_stay
        best_dp = 0
        for dp_pct in DISCRETE_MENU_PCT:
            if dp_pct == 0:
                continue
            vc = _val(dp_pct)
            if vc > best_v:
                best_v = vc
                best_dp = dp_pct
        return {
            "re_adjust": 1 if best_dp != 0 else 0,
            "re_dp_pct": best_dp,
            "re_value_gain_usd": round((best_v - v_stay) / self.ss.FlexSSY * 100_000.0, 1),
        }

    def re_preannounced_decision(
        self,
        a_val: float,
        rp_cur: float,
        future_wedge_pct: float = 10.0,
        lead_months: int = 3,
        exp_inf_ann_pct: float = 3.36,
        menu_cost_usd: float = 2125.0,
    ) -> Dict[str, Any]:
        """模块 C2 精确 3 期后向归纳 RE 前瞻最优决策（今日成本未变，lead_months 后永久加征 future_wedge_pct）。"""
        V_next, _ = self.solve_fixed_exp_pe_bellman(future_wedge_pct, exp_inf_ann_pct, menu_cost_usd)
        n_a, n_rp = self.a_grid.shape[0], self.rp_grid.shape[0]
        Y_arr, mc_arr, _ = macro_aggregates_from_c(np.array([self.ss.log_C_ss]), self.params, self.ss)
        Y_t = float(Y_arr[0])
        mc_vec = (float(mc_arr[0]) * np.exp(-self.a_grid))[:, None]
        mcst = (menu_cost_usd / 100_000.0) * self.ss.FlexSSY
        pi_m = (exp_inf_ann_pct / 100.0) / 12.0
        beta = self.params.beta
        theta = self.params.theta
        rp_min, rp_max = self.rp_grid[0], self.rp_grid[-1]
        step = (rp_max - rp_min) / (n_rp - 1)
        menu_arr = np.array(DISCRETE_MENU_PCT, dtype=np.float64) / 100.0

        def _interp_rows(mat: np.ndarray, rp_query: np.ndarray) -> np.ndarray:
            pos = np.clip((rp_query - rp_min) / step, 0.0, n_rp - 1.000001)
            lo = pos.astype(np.int32)
            w = pos - lo
            return (1.0 - w)[None, :] * mat[:, lo] + w[None, :] * mat[:, lo + 1]

        # Backward induction for lead_months - 1 intermediate periods (t+lead-1 down to t+1)
        for _ in range(lead_months - 1):
            EV_a = self.Proba @ V_next
            V_cur = np.full((n_a, n_rp), -1e18, dtype=np.float64)
            for dp in menu_arr:
                rp_cand = np.clip(self.rp_grid + dp, rp_min, rp_max)
                p_c = np.exp(rp_cand)[None, :]
                flow = (p_c - mc_vec) * (p_c ** (-theta)) * Y_t - (mcst if dp != 0.0 else 0.0)
                cand = flow + beta * _interp_rows(EV_a, np.clip(rp_cand - pi_m, rp_min, rp_max))
                V_cur = np.maximum(V_cur, cand)
            V_next = V_cur

        # Evaluate exact decision at t (at exact rp_cur, a_val)
        ia = int(np.argmin(np.abs(self.a_grid - a_val)))
        mc_firm = float(mc_arr[0]) * math.exp(-float(self.a_grid[ia]))
        EV_row = self.Proba[ia, :] @ V_next

        def _val_t(dp_pct: int) -> float:
            rp_new = rp_cur + dp_pct / 100.0
            p_real = math.exp(rp_new)
            flow = (p_real - mc_firm) * (p_real ** (-theta)) * Y_t - (mcst if dp_pct != 0 else 0.0)
            ev = float(np.interp(rp_new - pi_m, self.rp_grid, EV_row))
            return flow + beta * ev

        v_stay = _val_t(0)
        best_v = v_stay
        best_dp = 0
        for dp_pct in DISCRETE_MENU_PCT:
            if dp_pct == 0:
                continue
            vc = _val_t(dp_pct)
            if vc > best_v:
                best_v = vc
                best_dp = dp_pct
        return {
            "re_adjust": 1 if best_dp != 0 else 0,
            "re_dp_pct": best_dp,
            "re_value_gain_usd": round((best_v - v_stay) / self.ss.FlexSSY * 100_000.0, 1),
        }

    def kalman_from_history(self, ds_monthly_pct: List[float], z0: float = 0.0028) -> Tuple[float, float]:
        """按 Model C rho099 公共卡尔曼增益从历史名义支出月增速序列反算 (z_hat, E[12m_inf_pct])。"""
        z_hat = z0
        for ds_pct in ds_monthly_pct:
            z_pred = (1.0 - self.params.rho_z) * self.params.mu + self.params.rho_z * z_hat
            e = (ds_pct / 100.0) - z_pred
            z_hat = z_pred + self.kal.K_S * e
        f12_pct = 100.0 * float(forecast_12m_growth(np.array([z_hat]), self.params)[0])
        return z_hat, f12_pct

    def re_discrete_decision(
        self,
        z_hat: float,
        c_val: float,
        a_val: float,
        rp_cur: float,
        cost_wedge_pct: float = 0.0,
        menu_cost_usd_override: float | None = None,
    ) -> Dict[str, Any]:
        """在最近网格点上用精确 Bellman 11 档离散菜单求解 RE 最优决策。"""
        iz = int(np.argmin(np.abs(self.z_grid - z_hat)))
        ir = int(np.argmin(np.abs(self.rad_grid - c_val)))
        ia = int(np.argmin(np.abs(self.a_grid - a_val)))
        c_use = float(self.rad_grid[ir])
        a_use = float(self.a_grid[ia])

        Y_arr, mc_arr, mcst_arr = macro_aggregates_from_c(np.array([c_use]), self.params, self.ss)
        Y_t = float(Y_arr[0])
        mc_firm = float(mc_arr[0]) * math.exp(-a_use) * (1.0 + cost_wedge_pct / 100.0)
        mcst = float(mcst_arr[0])
        if menu_cost_usd_override is not None:
            mcst = (menu_cost_usd_override / 100_000.0) * self.ss.FlexSSY

        ev_slice = self.EV_disc[iz, ir, ia, :]

        def _val_at(rp_new: float, pay_menu: bool) -> float:
            p_real = math.exp(rp_new)
            pi_flow = (p_real - mc_firm) * (p_real ** (-self.params.theta)) * Y_t
            if pay_menu:
                pi_flow -= mcst
            ev_val = float(np.interp(rp_new, self.rp_grid, ev_slice))
            return pi_flow + ev_val

        v_stay = _val_at(rp_cur, False)
        best_v = v_stay
        best_dp = 0
        for dp_pct in DISCRETE_MENU_PCT:
            if dp_pct == 0:
                continue
            v_cand = _val_at(rp_cur + dp_pct / 100.0, True)
            if v_cand > best_v:
                best_v = v_cand
                best_dp = dp_pct

        return {
            "re_adjust": 1 if best_dp != 0 else 0,
            "re_dp_pct": best_dp,
            "re_value_gain_usd": round((best_v - v_stay) / self.ss.FlexSSY * 100_000.0, 1),
            "re_f12_pct": round(100.0 * float(forecast_12m_growth(np.array([z_hat]), self.params)[0]), 3),
        }

    def make_snapshot(
        self,
        rp_cur: float,
        a_val: float,
        c_dev: float = 0.0,
        cost_wedge_pct: float = 0.0,
        menu_cost_usd: float = 2125.0,
        history_pi: List[float] | None = None,
        history_ds: List[float] | None = None,
        upcoming_event: str = "none.",
        fixed_exp: float | None = None,
    ) -> FirmFinancialSnapshot:
        c_val = self.ss.log_C_ss + c_dev
        Y_arr, mc_arr, _ = macro_aggregates_from_c(np.array([c_val]), self.params, self.ss)
        Y_ss_arr, mc_ss_arr, _ = macro_aggregates_from_c(np.array([self.ss.log_C_ss]), self.params, self.ss)
        return FirmFinancialSnapshot(
            rp_cur=rp_cur,
            a_cur=a_val,
            c_dev=c_dev,
            y_scale=float(Y_arr[0] / Y_ss_arr[0]),
            mc_macro_ratio=float(mc_arr[0] / mc_ss_arr[0]),
            menu_cost_usd=menu_cost_usd,
            cost_wedge_pct=cost_wedge_pct,
            history_pi_monthly_pct=history_pi or [0.28, 0.25, 0.30, 0.27, 0.29, 0.28],
            history_ds_monthly_pct=history_ds or [0.28, 0.25, 0.30, 0.27, 0.29, 0.28],
            upcoming_event=upcoming_event,
            fixed_expected_inflation_12m_pct=fixed_exp,
        )


def _summarize_responses(recs: List[Dict[str, Any]]) -> Dict[str, Any]:
    ok_recs = [r for r in recs if r.get("ok") and r.get("parsed")]
    if not ok_recs:
        return {"n": len(recs), "ok": 0}
    adjs = [int(r["parsed"]["adjust_price"]) for r in ok_recs]
    dps = [float(r["parsed"]["price_change_pct"]) for r in ok_recs]
    out: Dict[str, Any] = {
        "n": len(recs),
        "ok": len(ok_recs),
        "adj_rate": float(np.mean(adjs)),
        "mean_dp_pct": float(np.mean(dps)),
        "sd_dp_pct": float(np.std(dps)),
        "mean_abs_dp_cond": float(np.mean([abs(x) for x in dps if x != 0])) if any(dps) else 0.0,
    }
    if "expected_inflation_12m_pct" in ok_recs[0]["parsed"]:
        infs = [float(r["parsed"]["expected_inflation_12m_pct"]) for r in ok_recs]
        out["mean_exp_inf_pct"] = float(np.mean(infs))
        out["sd_exp_inf_pct"] = float(np.std(infs))
    return out


def run_stage1_probe(model: str, workers: int, reps: int, thinking_level: str = "LOW") -> Dict[str, Any]:
    oracle = REModelCOracle()
    cache_suffix = "" if thinking_level == "LOW" else f"_{thinking_level.lower()}"
    client = CachedGeminiClient(model=model, cache_name=f"stage1_{model}{cache_suffix}")
    print(f"=== MenuLLM Stage 1 Probe | model={client.model} | thinking={thinking_level} | proxy={client.proxy_url} | reps={reps} ===", flush=True)

    sys_full_A = build_system_prompt(2125.0, "regular", "full", "asc")
    sys_full_C = build_system_prompt(2125.0, "regular", "full", "desc")
    sys_fixed = build_system_prompt(2125.0, "regular", "fixed_expectation", "asc")
    sys_follow = build_system_prompt(2125.0, "regular", "followup", "asc")

    # ------------------------------------------------------------------
    # Module A: 36-point orthogonal grid (3 rp x 3 a x 4 macro histories)
    # ------------------------------------------------------------------
    macro_regimes = {
        "steady_3.3pct": [0.27, 0.29, 0.26, 0.30, 0.28, 0.28],
        "recent_surge_up": [0.28, 0.30, 0.55, 0.72, 0.88, 0.95],
        "recent_disinfl": [0.30, 0.28, 0.15, 0.08, 0.02, -0.02],
        "noisy_whipsaw": [0.28, 0.90, -0.35, 0.85, -0.30, 0.32],
    }
    # rp_offsets relative to flex optimal price (-a): underpriced (-10%), near opt (-1%), overpriced (+10%)
    rp_gaps = (-0.10, -0.01, +0.10)
    a_levels = (-0.06, 0.0, +0.06)

    req_a: List[LLMRequest] = []
    meta_a: List[Dict[str, Any]] = []
    for reg_name, hist in macro_regimes.items():
        z_hat, re_f12 = oracle.kalman_from_history(hist)
        for a_val in a_levels:
            for gap in rp_gaps:
                rp_cur = -a_val + gap
                snap = oracle.make_snapshot(
                    rp_cur=rp_cur, a_val=a_val, c_dev=0.0, history_pi=hist, history_ds=hist
                )
                re_dec = oracle.re_discrete_decision(z_hat, oracle.ss.log_C_ss, a_val, rp_cur)
                uprompt = build_user_prompt(snap, mode="full", template="A")
                cell_id = f"A_{reg_name}_a{a_val:+.2f}_g{gap:+.2f}"
                meta_a.append({"cell_id": cell_id, "regime": reg_name, "a": a_val, "gap": gap, "rp_cur": rp_cur, "z_hat": z_hat, **re_dec})
                for r in range(reps):
                    req_a.append(LLMRequest(task_id=cell_id, system_prompt=sys_full_A, user_prompt=uprompt, rep_idx=r, thinking_level=thinking_level))

    res_a = client.run_batch(req_a, validator=validate_full_response, max_workers=workers, progress_label="ModA-36pt")
    by_cell_a: Dict[str, List[Dict[str, Any]]] = {}
    for rec in res_a:
        by_cell_a.setdefault(rec["task_id"], []).append(rec)

    mod_a_rows = []
    agree_adj = []
    agree_dir = []
    ai_adj_rates = []
    re_adj_rates = []
    within_cell_sds = []
    for m in meta_a:
        s = _summarize_responses(by_cell_a.get(m["cell_id"], []))
        ai_adj = s.get("adj_rate", float("nan"))
        ai_dp = s.get("mean_dp_pct", float("nan"))
        re_adj = m["re_adjust"]
        re_dp = m["re_dp_pct"]
        if not math.isnan(ai_adj):
            agree_adj.append(1.0 if ((ai_adj >= 0.5) == (re_adj == 1)) else 0.0)
            ai_adj_rates.append(ai_adj)
            re_adj_rates.append(float(re_adj))
            within_cell_sds.append(s.get("sd_dp_pct", 0.0))
            if re_dp != 0 and abs(ai_dp) > 1e-6:
                agree_dir.append(1.0 if (ai_dp * re_dp > 0) else 0.0)
        mod_a_rows.append({**m, **s})

    mod_a_summary = {
        "n_cells": len(meta_a),
        "ok_rate": sum(1 for r in res_a if r["ok"]) / max(1, len(res_a)),
        "ai_mean_adj_rate": float(np.mean(ai_adj_rates)),
        "re_mean_adj_rate": float(np.mean(re_adj_rates)),
        "adj_decision_agreement": float(np.mean(agree_adj)),
        "nonzero_direction_agreement": float(np.mean(agree_dir)) if agree_dir else float("nan"),
        "mean_within_cell_dp_sd_pct": float(np.mean(within_cell_sds)),
        "by_regime": {},
        "cells": mod_a_rows,
    }
    for reg_name in macro_regimes:
        sub = [x for x in mod_a_rows if x["regime"] == reg_name and x.get("ok", 0) > 0]
        mod_a_summary["by_regime"][reg_name] = {
            "re_f12_pct": float(np.mean([x["re_f12_pct"] for x in sub])),
            "ai_f12_pct": float(np.mean([x["mean_exp_inf_pct"] for x in sub])),
            "ai_f12_sd_within": float(np.mean([x["sd_exp_inf_pct"] for x in sub])),
            "re_adj_rate": float(np.mean([x["re_adjust"] for x in sub])),
            "ai_adj_rate": float(np.mean([x["adj_rate"] for x in sub])),
            "re_mean_dp_pct": float(np.mean([x["re_dp_pct"] for x in sub])),
            "ai_mean_dp_pct": float(np.mean([x["mean_dp_pct"] for x in sub])),
        }

    # ------------------------------------------------------------------
    # Module B: Fixed expectation F_t = 3.36% +-10% & +-5% cost asymmetry
    # ------------------------------------------------------------------
    init_rps = (-0.05, -0.03, -0.01, +0.01, +0.03, +0.05)
    wedges = (+10.0, -10.0, +5.0, -5.0)
    req_b: List[LLMRequest] = []
    meta_b: List[Dict[str, Any]] = []
    for w in wedges:
        for rp0 in init_rps:
            snap = oracle.make_snapshot(
                rp_cur=rp0, a_val=0.0, c_dev=0.0, cost_wedge_pct=w, fixed_exp=3.36
            )
            re_dec = oracle.re_permanent_cost_decision(
                a_val=0.0, rp_cur=rp0, cost_wedge_pct=w, exp_inf_ann_pct=3.36, menu_cost_usd=2125.0
            )
            uprompt = build_user_prompt(snap, mode="fixed_expectation", template="A")
            cid = f"B_w{w:+.0f}_rp{rp0:+.2f}"
            meta_b.append({"cell_id": cid, "wedge_pct": w, "rp0": rp0, "user_prompt": uprompt, **re_dec})
            for r in range(reps):
                req_b.append(LLMRequest(task_id=cid, system_prompt=sys_fixed, user_prompt=uprompt, rep_idx=r, thinking_level=thinking_level))

    res_b = client.run_batch(req_b, validator=validate_fixed_exp_response, max_workers=workers, progress_label="ModB-FixedExp")
    by_cell_b: Dict[str, List[Dict[str, Any]]] = {}
    for rec in res_b:
        by_cell_b.setdefault(rec["task_id"], []).append(rec)

    mod_b_summary: Dict[str, Any] = {"by_wedge": {}, "cells": []}
    for m in meta_b:
        s = _summarize_responses(by_cell_b.get(m["cell_id"], []))
        row = {k: v for k, v in m.items() if k != "user_prompt"}
        row.update(s)
        mod_b_summary["cells"].append(row)
    for w in wedges:
        sub = [x for x in mod_b_summary["cells"] if x["wedge_pct"] == w and x.get("ok", 0) > 0]
        re_pt = float(np.mean([x["re_dp_pct"] / w for x in sub]))
        ai_pt = float(np.mean([x["mean_dp_pct"] / w for x in sub]))
        mod_b_summary["by_wedge"][f"{w:+.0f}%"] = {
            "re_adj_rate": float(np.mean([x["re_adjust"] for x in sub])),
            "ai_adj_rate": float(np.mean([x["adj_rate"] for x in sub])),
            "re_pass_through": re_pt,
            "ai_pass_through": ai_pt,
        }
    pt_up10 = mod_b_summary["by_wedge"]["+10%"]["ai_pass_through"]
    pt_dn10 = mod_b_summary["by_wedge"]["-10%"]["ai_pass_through"]
    re_up10 = mod_b_summary["by_wedge"]["+10%"]["re_pass_through"]
    re_dn10 = mod_b_summary["by_wedge"]["-10%"]["re_pass_through"]
    mod_b_summary["asymmetry_10pct_ai_ratio"] = float(pt_up10 / pt_dn10) if abs(pt_dn10) > 1e-6 else float("nan")
    mod_b_summary["asymmetry_10pct_re_ratio"] = float(re_up10 / re_dn10) if abs(re_dn10) > 1e-6 else float("nan")

    # ------------------------------------------------------------------
    # Module C: Directional Tension (C1 Extrapolation vs C2 Forward Myopia)
    # ------------------------------------------------------------------
    c1_histories = {
        "base_flat": [0.28, 0.28, 0.28, 0.28, 0.28, 0.28],
        "one_shock_+0.6": [0.28, 0.28, 0.28, 0.28, 0.28, 0.88],
        "one_shock_+1.2": [0.28, 0.28, 0.28, 0.28, 0.28, 1.48],
        "one_shock_-0.6": [0.28, 0.28, 0.28, 0.28, 0.28, -0.32],
        "two_shocks_+0.6": [0.28, 0.28, 0.28, 0.28, 0.88, 0.88],
        "three_shocks_+0.6": [0.28, 0.28, 0.28, 0.88, 0.88, 0.88],
        "two_shocks_-0.6": [0.28, 0.28, 0.28, 0.28, -0.32, -0.32],
        "three_shocks_+1.0": [0.28, 0.28, 0.28, 1.28, 1.28, 1.28],
    }
    req_c1: List[LLMRequest] = []
    meta_c1: List[Dict[str, Any]] = []
    for name, hist in c1_histories.items():
        z_hat, re_f12 = oracle.kalman_from_history(hist)
        snap = oracle.make_snapshot(rp_cur=0.0, a_val=0.0, c_dev=0.0, history_pi=hist, history_ds=hist)
        uprompt = build_user_prompt(snap, mode="full", template="A")
        cid = f"C1_{name}"
        meta_c1.append({"cell_id": cid, "scenario": name, "re_f12_pct": re_f12, "re_rev_vs_base": re_f12 - 3.36})
        for r in range(reps):
            req_c1.append(LLMRequest(task_id=cid, system_prompt=sys_full_A, user_prompt=uprompt, rep_idx=r, thinking_level=thinking_level))

    res_c1 = client.run_batch(req_c1, validator=validate_full_response, max_workers=workers, progress_label="ModC1-Extrap")
    by_c1: Dict[str, List[Dict[str, Any]]] = {}
    for rec in res_c1:
        by_c1.setdefault(rec["task_id"], []).append(rec)

    c1_rows = []
    base_ai_f12 = float("nan")
    for m in meta_c1:
        s = _summarize_responses(by_c1.get(m["cell_id"], []))
        if m["scenario"] == "base_flat":
            base_ai_f12 = s.get("mean_exp_inf_pct", float("nan"))
        c1_rows.append({**m, **s})
    extrap_ratios = []
    for row in c1_rows:
        ai_rev = row.get("mean_exp_inf_pct", float("nan")) - base_ai_f12
        row["ai_rev_vs_base"] = ai_rev
        if abs(row["re_rev_vs_base"]) > 0.05 and not math.isnan(ai_rev):
            ratio = ai_rev / row["re_rev_vs_base"]
            row["ai_over_re_revision_ratio"] = ratio
            extrap_ratios.append(ratio)

    # C2: Pre-announced +10% permanent cost increase taking effect in 3 months (today cost unchanged)
    c2_rps = (-0.06, -0.04, -0.02, 0.00, +0.02, +0.04)
    upcoming_msg = (
        "A permanent, economy-wide 10% increase in intermediate input costs (affecting both your firm "
        "and competitors) has been officially announced and will definitely take effect 3 months from now. "
        "Your unit cost this month and for the next 2 months is unchanged at $75.00; starting in month t+3 "
        "it will permanently rise by 10%."
    )
    req_c2: List[LLMRequest] = []
    meta_c2: List[Dict[str, Any]] = []
    for tag, ev in (("no_event", "none."), ("preannounced_t3_+10pct", upcoming_msg)):
        for rp0 in c2_rps:
            snap = oracle.make_snapshot(
                rp_cur=rp0, a_val=0.0, c_dev=0.0, upcoming_event=ev, fixed_exp=3.36
            )
            if tag == "no_event":
                re_c2 = oracle.re_permanent_cost_decision(0.0, rp0, 0.0, 3.36, 2125.0)
            else:
                re_c2 = oracle.re_preannounced_decision(0.0, rp0, 10.0, 3, 3.36, 2125.0)
            uprompt = build_user_prompt(snap, mode="fixed_expectation", template="A")
            cid = f"C2_{tag}_rp{rp0:+.2f}"
            meta_c2.append({"cell_id": cid, "tag": tag, "rp0": rp0, "user_prompt": uprompt, **re_c2})
            for r in range(reps):
                req_c2.append(LLMRequest(task_id=cid, system_prompt=sys_fixed, user_prompt=uprompt, rep_idx=r, thinking_level=thinking_level))

    res_c2 = client.run_batch(req_c2, validator=validate_fixed_exp_response, max_workers=workers, progress_label="ModC2-Myopia")
    by_c2: Dict[str, List[Dict[str, Any]]] = {}
    for rec in res_c2:
        by_c2.setdefault(rec["task_id"], []).append(rec)

    c2_rows = []
    for m in meta_c2:
        s = _summarize_responses(by_c2.get(m["cell_id"], []))
        c2_rows.append({
            "cell_id": m["cell_id"], "tag": m["tag"], "rp0": m["rp0"],
            "re_adjust": m["re_adjust"], "re_dp_pct": m["re_dp_pct"], "re_value_gain_usd": m["re_value_gain_usd"],
            **s,
        })
    c2_no = [x for x in c2_rows if x["tag"] == "no_event" and x.get("ok", 0) > 0]
    c2_pre = [x for x in c2_rows if x["tag"] == "preannounced_t3_+10pct" and x.get("ok", 0) > 0]
    mod_c_summary = {
        "c1_mean_ai_over_re_revision_ratio": float(np.mean(extrap_ratios)) if extrap_ratios else float("nan"),
        "c1_rows": c1_rows,
        "c2_re_no_event_adj_rate": float(np.mean([x["re_adjust"] for x in c2_no])),
        "c2_re_preannounced_adj_rate": float(np.mean([x["re_adjust"] for x in c2_pre])),
        "c2_re_no_event_mean_dp": float(np.mean([x["re_dp_pct"] for x in c2_no])),
        "c2_re_preannounced_mean_dp": float(np.mean([x["re_dp_pct"] for x in c2_pre])),
        "c2_no_event_adj_rate": float(np.mean([x["adj_rate"] for x in c2_no])),
        "c2_preannounced_adj_rate": float(np.mean([x["adj_rate"] for x in c2_pre])),
        "c2_no_event_mean_dp": float(np.mean([x["mean_dp_pct"] for x in c2_no])),
        "c2_preannounced_mean_dp": float(np.mean([x["mean_dp_pct"] for x in c2_pre])),
        "c2_rows": c2_rows,
    }

    # ------------------------------------------------------------------
    # Module D: Menu-cost monotonicity ($0, $500, $2125, $5000, $10000)
    # ------------------------------------------------------------------
    mc_levels = (0.0, 500.0, 2125.0, 5000.0, 10000.0)
    d_gaps = (-0.06, +0.06, -0.10)
    req_d: List[LLMRequest] = []
    meta_d: List[Dict[str, Any]] = []
    for mc_usd in mc_levels:
        sys_mc = build_system_prompt(mc_usd, "regular", "fixed_expectation", "asc")
        for g in d_gaps:
            snap = oracle.make_snapshot(rp_cur=g, a_val=0.0, c_dev=0.0, menu_cost_usd=mc_usd, fixed_exp=3.36)
            re_dec = oracle.re_permanent_cost_decision(0.0, g, 0.0, 3.36, mc_usd)
            uprompt = build_user_prompt(snap, mode="fixed_expectation", template="A")
            cid = f"D_mc{int(mc_usd)}_g{g:+.2f}"
            meta_d.append({"cell_id": cid, "menu_cost_usd": mc_usd, "gap": g, **re_dec})
            for r in range(reps):
                req_d.append(LLMRequest(task_id=cid, system_prompt=sys_mc, user_prompt=uprompt, rep_idx=r, thinking_level=thinking_level))

    res_d = client.run_batch(req_d, validator=validate_fixed_exp_response, max_workers=workers, progress_label="ModD-MenuCost")
    by_d: Dict[str, List[Dict[str, Any]]] = {}
    for rec in res_d:
        by_d.setdefault(rec["task_id"], []).append(rec)

    mod_d_by_cost = {}
    for mc_usd in mc_levels:
        sub_m = [m for m in meta_d if m["menu_cost_usd"] == mc_usd]
        ai_rates = [_summarize_responses(by_d.get(m["cell_id"], [])).get("adj_rate", float("nan")) for m in sub_m]
        re_rates = [float(m["re_adjust"]) for m in sub_m]
        mod_d_by_cost[f"${int(mc_usd)}"] = {
            "ai_adj_rate": float(np.nanmean(ai_rates)),
            "re_adj_rate": float(np.mean(re_rates)),
        }

    # ------------------------------------------------------------------
    # Module E: Nagel (2026) template & option-order robustness + 4 follow-ups
    # ------------------------------------------------------------------
    e_cells = meta_a[::4][:9]  # 9 representative cells spanning regimes/gaps
    req_e: List[LLMRequest] = []
    for m in e_cells:
        hist = macro_regimes[m["regime"]]
        snap = oracle.make_snapshot(rp_cur=m["rp_cur"], a_val=m["a"], c_dev=0.0, history_pi=hist, history_ds=hist)
        up_b = build_user_prompt(snap, mode="full", template="B")
        up_c = build_user_prompt(snap, mode="full", template="A")
        for r in range(min(2, reps)):
            req_e.append(LLMRequest(task_id=f"EB_{m['cell_id']}", system_prompt=sys_full_A, user_prompt=up_b, rep_idx=r, thinking_level=thinking_level))
            req_e.append(LLMRequest(task_id=f"EC_{m['cell_id']}", system_prompt=sys_full_C, user_prompt=up_c, rep_idx=r, thinking_level=thinking_level))

    res_e = client.run_batch(req_e, validator=validate_full_response, max_workers=workers, progress_label="ModE-Nagel")
    by_e: Dict[str, List[Dict[str, Any]]] = {}
    for rec in res_e:
        by_e.setdefault(rec["task_id"], []).append(rec)

    diff_ab_adj, diff_ac_adj, diff_ab_inf, diff_ac_inf = [], [], [], []
    for m in e_cells:
        sa = _summarize_responses(by_cell_a.get(m["cell_id"], []))
        sb = _summarize_responses(by_e.get(f"EB_{m['cell_id']}", []))
        sc = _summarize_responses(by_e.get(f"EC_{m['cell_id']}", []))
        if sa.get("ok") and sb.get("ok"):
            diff_ab_adj.append(abs(sa["adj_rate"] - sb["adj_rate"]))
            diff_ab_inf.append(abs(sa["mean_exp_inf_pct"] - sb["mean_exp_inf_pct"]))
        if sa.get("ok") and sc.get("ok"):
            diff_ac_adj.append(abs(sa["adj_rate"] - sc["adj_rate"]))
            diff_ac_inf.append(abs(sa["mean_exp_inf_pct"] - sc["mean_exp_inf_pct"]))

    # 4 natural-language mechanism follow-ups (CS2026 Appendix A.3)
    follow_targets = [
        ("up10_rp0", next(m for m in meta_b if m["wedge_pct"] == 10.0 and abs(m["rp0"] - 0.01) < 1e-6)),
        ("dn10_rp0", next(m for m in meta_b if m["wedge_pct"] == -10.0 and abs(m["rp0"] + 0.01) < 1e-6)),
        ("preann_rp0", next(m for m in meta_c2 if m["tag"] == "preannounced_t3_+10pct" and abs(m["rp0"]) < 1e-6)),
    ]
    req_f: List[LLMRequest] = []
    for label, m in follow_targets:
        pool_recs = by_cell_b.get(m["cell_id"]) or by_c2.get(m["cell_id"]) or []
        ok_first = next((r for r in pool_recs if r.get("ok") and r.get("parsed")), None)
        if ok_first:
            fu_prompt = build_followup_user_prompt(m["user_prompt"], ok_first["parsed"])
            req_f.append(LLMRequest(task_id=f"FU_{label}", system_prompt=sys_follow, user_prompt=fu_prompt, rep_idx=0, temperature=0.3, thinking_level=thinking_level))
    res_f = client.run_batch(req_f, validator=None, max_workers=3, progress_label="ModE-Followup")
    followups_out = {r["task_id"]: r.get("parsed") for r in res_f if r.get("ok")}

    summary = {
        "meta": {
            "model": client.model,
            "thinking_level": thinking_level,
            "reps": reps,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "api_stats": client.stats,
        },
        "module_a_36pt": mod_a_summary,
        "module_b_fixed_exp_asymmetry": mod_b_summary,
        "module_c_directional_tension": mod_c_summary,
        "module_d_menu_cost_monotonicity": mod_d_by_cost,
        "module_e_nagel_robustness": {
            "mean_abs_adj_diff_A_vs_B_ledger": float(np.mean(diff_ab_adj)) if diff_ab_adj else float("nan"),
            "mean_abs_adj_diff_A_vs_C_revmenu": float(np.mean(diff_ac_adj)) if diff_ac_adj else float("nan"),
            "mean_abs_inf_diff_A_vs_B_pct": float(np.mean(diff_ab_inf)) if diff_ab_inf else float("nan"),
            "mean_abs_inf_diff_A_vs_C_pct": float(np.mean(diff_ac_inf)) if diff_ac_inf else float("nan"),
            "followups": followups_out,
        },
    }

    safe_m = client.model.replace("/", "_") + ("" if thinking_level == "LOW" else f"_{thinking_level.lower()}")
    json_path = OUT_DIR / f"stage1_probe_{safe_m}.json"
    md_path = OUT_DIR / f"stage1_probe_{safe_m}_report.md"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_markdown_report(summary, md_path)
    print(f"Saved JSON -> {json_path}")
    print(f"Saved Report -> {md_path}")
    return summary


def _write_markdown_report(s: Dict[str, Any], path: pathlib.Path) -> None:
    meta = s["meta"]
    ma = s["module_a_36pt"]
    mb = s["module_b_fixed_exp_asymmetry"]
    mc = s["module_c_directional_tension"]
    md = s["module_d_menu_cost_monotonicity"]
    me = s["module_e_nagel_robustness"]

    lines = [
        f"# MenuLLM 阶段 1 初步探针诊断报告（{meta['model']} · thinking={meta.get('thinking_level', 'LOW')}）",
        "",
        f"> 运行时间：{meta['timestamp']} | 重复抽样：R={meta['reps']} | API 实发：{meta['api_stats']['api_calls']} 次（缓存命中 {meta['api_stats']['cache_hits']} 次，错误 {meta['api_stats']['errors']} 次）",
        f"> Token 消耗：输入 {meta['api_stats']['prompt_tokens']:,} / 输出 {meta['api_stats']['output_tokens']:,}",
        "",
        "## 一、模块 A：36 点正交主网格（AI vs Model C `rho099` 精确 RE 11 档解）",
        "",
        f"- JSON 合法通过率：**{ma['ok_rate']*100:.1f}%**",
        f"- 整体调价率：AI **{ma['ai_mean_adj_rate']*100:.1f}%** vs RE **{ma['re_mean_adj_rate']*100:.1f}%**",
        f"- 调价开关一致率：**{ma['adj_decision_agreement']*100:.1f}%**；非零调价方向一致率：**{ma['nonzero_direction_agreement']*100:.1f}%**",
        f"- 同状态点重复抽样调价标准差：**{ma['mean_within_cell_dp_sd_pct']:.2f} pp**",
        "",
        "| 宏观历史体制 | RE 12 月通胀预期 | AI 12 月通胀预期 (同点 SD) | RE 调价率 | AI 调价率 | RE 均幅 | AI 均幅 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for reg, vals in ma["by_regime"].items():
        lines.append(
            f"| {reg} | {vals['re_f12_pct']:.2f}% | **{vals['ai_f12_pct']:.2f}%** ({vals['ai_f12_sd_within']:.2f}) | "
            f"{vals['re_adj_rate']*100:.1f}% | {vals['ai_adj_rate']*100:.1f}% | "
            f"{vals['re_mean_dp_pct']:+.2f}% | {vals['ai_mean_dp_pct']:+.2f}% |"
        )

    lines += [
        "",
        "## 二、模块 B：固定预期 $F_t=3.36\\%$ 下的双重偏离与成本涨跌非对称",
        "",
        f"- ±10% 传导非对称比值（涨/跌）：AI **{mb['asymmetry_10pct_ai_ratio']:.2f}x** vs RE 精确 CES 曲率 **{mb['asymmetry_10pct_re_ratio']:.2f}x**",
        "",
        "| 共同成本冲击 | RE 调价率 | AI 调价率 | RE 传导率 | AI 传导率 |",
        "| :--- | :---: | :---: | :---: | :---: |",
    ]
    for w, vals in mb["by_wedge"].items():
        lines.append(
            f"| {w} | {vals['re_adj_rate']*100:.1f}% | **{vals['ai_adj_rate']*100:.1f}%** | "
            f"{vals['re_pass_through']*100:.1f}% | **{vals['ai_pass_through']*100:.1f}%** |"
        )

    lines += [
        "",
        "## 三、模块 C：反向张力早筛（新息过度外推 vs 提前宣布冲击前瞻短视）",
        "",
        f"- **C1 新息预期修正倍数（AI 修正 / RE 卡尔曼最优修正）均值**：**{mc['c1_mean_ai_over_re_revision_ratio']:.2f}x**（>1 表示相对 Model C `rho099` 卡尔曼滤波呈外推/过度反应）",
        "",
        "| 历史新息场景 | RE 12m 预期 | AI 12m 预期 | RE 相对基准修正 | AI 相对基准修正 | AI/RE 倍数 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in mc["c1_rows"]:
        ratio_s = f"{row['ai_over_re_revision_ratio']:.2f}x" if "ai_over_re_revision_ratio" in row else "—"
        lines.append(
            f"| {row['scenario']} | {row['re_f12_pct']:.2f}% | {row.get('mean_exp_inf_pct', float('nan')):.2f}% | "
            f"{row['re_rev_vs_base']:+.2f}pp | {row.get('ai_rev_vs_base', float('nan')):+.2f}pp | {ratio_s} |"
        )

    lines += [
        "",
        f"- **C2 提前宣布 3 个月后永久 +10% 成本冲击（今日成本未变）**：",
        f"  - 无事件基线：RE 调价率 {mc['c2_re_no_event_adj_rate']*100:.1f}%（均幅 {mc['c2_re_no_event_mean_dp']:+.2f}%） | AI 调价率 **{mc['c2_no_event_adj_rate']*100:.1f}%**（均幅 **{mc['c2_no_event_mean_dp']:+.2f}%**）",
        f"  - 提前宣布 3 个月后 +10%：RE 调价率 {mc['c2_re_preannounced_adj_rate']*100:.1f}%（均幅 {mc['c2_re_preannounced_mean_dp']:+.2f}%） | AI 调价率 **{mc['c2_preannounced_adj_rate']*100:.1f}%**（均幅 **{mc['c2_preannounced_mean_dp']:+.2f}%**）",
        "",
        "## 四、模块 D：跨数量级菜单成本单调性（$0 至 $10,000）",
        "",
        "| 菜单成本（2024 美元） | RE 调价率 | AI 调价率 |",
        "| :--- | :---: | :---: |",
    ]
    for k, vals in md.items():
        lines.append(f"| {k} | {vals['re_adj_rate']*100:.1f}% | **{vals['ai_adj_rate']*100:.1f}%** |")

    lines += [
        "",
        "## 五、模块 E：抗 Nagel (2026) 模板/顺序稳健性与自然语言追问",
        "",
        f"- 叙述模板 A vs 表格清单模板 B：调价率平均绝对漂移 **{me['mean_abs_adj_diff_A_vs_B_ledger']*100:.1f}pp**，12m 通胀预期平均绝对漂移 **{me['mean_abs_inf_diff_A_vs_B_pct']:.2f}pp**",
        f"- 正序菜单 A vs 倒序菜单 C：调价率平均绝对漂移 **{me['mean_abs_adj_diff_A_vs_C_revmenu']*100:.1f}pp**，12m 通胀预期平均绝对漂移 **{me['mean_abs_inf_diff_A_vs_C_pct']:.2f}pp**",
        "",
        "### 决策后自然语言机制追问（0–3 分）",
        "",
    ]
    for fid, fobj in me["followups"].items():
        lines.append(f"- **{fid}**：`{json.dumps(fobj, ensure_ascii=False)}`")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="MenuLLM Stage 1 36-point LLM probe runner")
    ap.add_argument("--model", default="gemini-4-hydrogen")
    ap.add_argument("--thinking-level", default="LOW", choices=["LOW", "MEDIUM", "HIGH"])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()
    run_stage1_probe(model=args.model, workers=args.workers, reps=args.reps, thinking_level=args.thinking_level)


if __name__ == "__main__":
    main()
