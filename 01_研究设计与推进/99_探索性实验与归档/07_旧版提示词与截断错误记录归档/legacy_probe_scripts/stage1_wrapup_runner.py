"""
MenuLLM — 阶段 1 收尾消融运行器（C2 边界前瞻检验 + 去静态利润参考表消融）
==========================================================================
在保持已有阶段 1 324 次基础探针缓存零失效的前提下，补齐两项核心收尾诊断：
1. 模块 C2-Boundary（提前宣布 +10% 永久成本冲击的三重边界检验）：
   在精确 GE-v3 校准菜单成本（$2,117，psi_rev=0.021168）下，跨 4 种提前期
   （no_event / L=3 / L=2 / L=1）与 5 个理论临界价位（-10%, -8%, +8%, +10%, +12%），
   直面对比精确 11 档离散 RE (m=1.0)、Cog (m_q=0.85)、Myopic (m=0.0) 与冻结 LLM：
     - 集约边际前置调价（rp=-10%：RE 在 L=2 提至 +15%、L=1 提至 +20%，Cog 仅在 L=1 提至 +15%，Myopic 始终 +10%）
     - 下界观望延迟（rp=-8%：RE 在 L=2/L=1 均转为 0% 观望，Cog 在 L=1 才观望，Myopic 始终 +10%）
     - 上界取消降价（rp=+8%/+10%/+12%：RE 与 Cog 在 L=3/L=2/L=1 依次取消降价，Myopic 始终降价）
   并附带 2 次自然语言事后机制追问（L=1 rp=-10% 与 L=3 rp=+10%）。
2. 模块 F（去静态利润参考表消融：include_profit_hint=True vs False）：
   彻底移除 User Prompt 中预先计算的静态最优目标价、当月销量/营收/利润与最近档位单月毛利差，
   检验模型在纯原始财务参数下，于模块 A 子集（12 点）、模块 B 固定预期成本非对称（24 点）与
   模块 D 跨数量级菜单成本单调性（15 点）上的稳健性。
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

from behavioral_ge_solver import (
    DEFAULT_M_COG_MONTHLY,
    MODEL_C_RHO099_RE_PSI_REV,
    model_c_rho099_params,
    run_preannounced_cost_c2_test,
)
from llm_client import CachedGeminiClient, LLMRequest
from probe_36_runner import REModelCOracle, _summarize_responses
from prompts import (
    build_followup_user_prompt,
    build_system_prompt,
    build_user_prompt,
    validate_fixed_exp_response,
    validate_full_response,
)

OUT_DIR = CODE_DIR.parent / "实验输出"

C2_BOUNDARY_RPS: Tuple[float, ...] = (-0.10, -0.08, +0.08, +0.10, +0.12)
C2_LEADS: Tuple[Tuple[str, int], ...] = (
    ("no_event", 0),
    ("L3_t3_+10pct", 3),
    ("L2_t2_+10pct", 2),
    ("L1_t1_+10pct", 1),
)


def _c2_event_text(lead: int) -> str:
    if lead == 0:
        return "none."
    if lead == 1:
        return (
            "A permanent, economy-wide 10% increase in intermediate input costs (affecting both your firm "
            "and competitors) has been officially announced and will definitely take effect NEXT MONTH (month t+1). "
            "Your unit cost this month is unchanged at $75.00; starting next month (t+1) it will permanently rise by 10%."
        )
    return (
        f"A permanent, economy-wide 10% increase in intermediate input costs (affecting both your firm "
        f"and competitors) has been officially announced and will definitely take effect {lead} months from now (month t+{lead}). "
        f"Your unit cost this month and for the next {lead - 1} month(s) is unchanged at $75.00; "
        f"starting in month t+{lead} it will permanently rise by 10%."
    )


def _build_c2_theory_lookup() -> Dict[str, Dict[Tuple[str, float], Dict[str, Any]]]:
    p = model_c_rho099_params(psi_rev=MODEL_C_RHO099_RE_PSI_REV)
    out: Dict[str, Dict[Tuple[str, float], Dict[str, Any]]] = {}
    for label, mc in (
        ("re", 1.0),
        ("cog", DEFAULT_M_COG_MONTHLY),
        ("myopic", 0.0),
    ):
        tbl: Dict[Tuple[str, float], Dict[str, Any]] = {}
        r3 = run_preannounced_cost_c2_test(
            p, m_cog=mc, lead_months=3, init_rps=C2_BOUNDARY_RPS, action_mode="discrete_11"
        )
        r2 = run_preannounced_cost_c2_test(
            p, m_cog=mc, lead_months=2, init_rps=C2_BOUNDARY_RPS, action_mode="discrete_11"
        )
        r1 = run_preannounced_cost_c2_test(
            p, m_cog=mc, lead_months=1, init_rps=C2_BOUNDARY_RPS, action_mode="discrete_11"
        )
        for i, rp in enumerate(C2_BOUNDARY_RPS):
            tbl[("no_event", rp)] = r3["probe_6pt_no_event"]["rows"][i]
            tbl[("L3_t3_+10pct", rp)] = r3["probe_6pt_preannounced_t0"]["rows"][i]
            tbl[("L2_t2_+10pct", rp)] = r2["probe_6pt_preannounced_t0"]["rows"][i]
            tbl[("L1_t1_+10pct", rp)] = r1["probe_6pt_preannounced_t0"]["rows"][i]
        out[label] = tbl
    return out


def run_stage1_wrapup(
    model: str,
    workers: int = 8,
    reps: int = 3,
    thinking_level: str = "LOW",
) -> Dict[str, Any]:
    oracle = REModelCOracle()
    cache_suffix = "" if thinking_level == "LOW" else f"_{thinking_level.lower()}"
    # Reuse the exact stage1 cache so hint=True cells hit cache with 0 API calls
    client = CachedGeminiClient(model=model, cache_name=f"stage1_{model}{cache_suffix}")
    print(
        f"=== MenuLLM Stage 1 Wrap-Up | model={client.model} | thinking={thinking_level} | reps={reps} ===",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Part 1: C2 Boundary & Lead-Time Forward-Looking Diagnostic ($2,117 GE-v3)
    # ------------------------------------------------------------------
    theory = _build_c2_theory_lookup()
    mc_c2_usd = round(MODEL_C_RHO099_RE_PSI_REV * 100_000.0)  # $2,117
    sys_fixed_c2 = build_system_prompt(mc_c2_usd, "regular", "fixed_expectation", "asc")
    sys_follow_c2 = build_system_prompt(mc_c2_usd, "regular", "followup", "asc")

    req_c2: List[LLMRequest] = []
    meta_c2: List[Dict[str, Any]] = []
    for tag, lead in C2_LEADS:
        ev = _c2_event_text(lead)
        for rp0 in C2_BOUNDARY_RPS:
            snap = oracle.make_snapshot(
                rp_cur=rp0,
                a_val=0.0,
                c_dev=0.0,
                menu_cost_usd=float(mc_c2_usd),
                upcoming_event=ev,
                fixed_exp=3.36,
            )
            uprompt = build_user_prompt(snap, mode="fixed_expectation", template="A", include_profit_hint=True)
            cid = f"C2B_{tag}_rp{rp0:+.2f}"
            meta_c2.append({
                "cell_id": cid,
                "tag": tag,
                "lead": lead,
                "rp0": rp0,
                "user_prompt": uprompt,
                "re_dp_pct": theory["re"][(tag, rp0)]["dp_pct"],
                "cog_dp_pct": theory["cog"][(tag, rp0)]["dp_pct"],
                "myopic_dp_pct": theory["myopic"][(tag, rp0)]["dp_pct"],
                "re_net_usd": round(theory["re"][(tag, rp0)]["net_value_gain_usd"], 1),
            })
            for r in range(reps):
                req_c2.append(
                    LLMRequest(
                        task_id=cid,
                        system_prompt=sys_fixed_c2,
                        user_prompt=uprompt,
                        rep_idx=r,
                        thinking_level=thinking_level,
                    )
                )

    res_c2 = client.run_batch(
        req_c2, validator=validate_fixed_exp_response, max_workers=workers, progress_label="C2-Boundary"
    )
    by_c2: Dict[str, List[Dict[str, Any]]] = {}
    for rec in res_c2:
        by_c2.setdefault(rec["task_id"], []).append(rec)

    c2_rows: List[Dict[str, Any]] = []
    for m in meta_c2:
        s = _summarize_responses(by_c2.get(m["cell_id"], []))
        row = {k: v for k, v in m.items() if k != "user_prompt"}
        row.update(s)
        c2_rows.append(row)

    # Diagnostic mechanism summaries for C2-Boundary
    def _row_dp(tag: str, rp0: float) -> float:
        for r in c2_rows:
            if r["tag"] == tag and abs(r["rp0"] - rp0) < 1e-9:
                return float(r.get("mean_dp_pct", float("nan")))
        return float("nan")

    def _row_adj(tag: str, rp0: float) -> float:
        for r in c2_rows:
            if r["tag"] == tag and abs(r["rp0"] - rp0) < 1e-9:
                return float(r.get("adj_rate", float("nan")))
        return float("nan")

    # 2 targeted mechanism follow-ups
    fu_targets = [
        ("C2B_frontload_L1_m10", next(m for m in meta_c2 if m["tag"] == "L1_t1_+10pct" and abs(m["rp0"] + 0.10) < 1e-9)),
        ("C2B_cancelcut_L3_p10", next(m for m in meta_c2 if m["tag"] == "L3_t3_+10pct" and abs(m["rp0"] - 0.10) < 1e-9)),
        ("C2B_wait_L1_m08", next(m for m in meta_c2 if m["tag"] == "L1_t1_+10pct" and abs(m["rp0"] + 0.08) < 1e-9)),
    ]
    req_fu: List[LLMRequest] = []
    for label, m in fu_targets:
        recs = by_c2.get(m["cell_id"], [])
        ok_first = next((r for r in recs if r.get("ok") and r.get("parsed")), None)
        if ok_first:
            fu_prompt = build_followup_user_prompt(m["user_prompt"], ok_first["parsed"])
            req_fu.append(
                LLMRequest(
                    task_id=label,
                    system_prompt=sys_follow_c2,
                    user_prompt=fu_prompt,
                    rep_idx=0,
                    temperature=0.3,
                    thinking_level=thinking_level,
                )
            )
    res_fu = client.run_batch(req_fu, validator=None, max_workers=3, progress_label="C2-Followup")
    c2_followups = {r["task_id"]: r.get("parsed") for r in res_fu if r.get("ok")}

    c2_boundary_summary = {
        "menu_cost_usd": mc_c2_usd,
        "mechanisms": {
            "m1_frontload_rp_m10_dp": {
                "no_event": _row_dp("no_event", -0.10),
                "L3": _row_dp("L3_t3_+10pct", -0.10),
                "L2": _row_dp("L2_t2_+10pct", -0.10),
                "L1": _row_dp("L1_t1_+10pct", -0.10),
                "re_L2_L1": [15.0, 20.0],
                "cog_L2_L1": [10.0, 15.0],
                "myopic_L2_L1": [10.0, 10.0],
            },
            "m2_wait_rp_m08_adj_rate": {
                "no_event": _row_adj("no_event", -0.08),
                "L3": _row_adj("L3_t3_+10pct", -0.08),
                "L2": _row_adj("L2_t2_+10pct", -0.08),
                "L1": _row_adj("L1_t1_+10pct", -0.08),
                "re_L3_L2_L1": [1.0, 0.0, 0.0],
                "cog_L3_L2_L1": [1.0, 1.0, 0.0],
                "myopic_L3_L2_L1": [1.0, 1.0, 1.0],
            },
            "m3_cancel_cut_mean_adj_p08_p10_p12": {
                "no_event": float(np.mean([_row_adj("no_event", rp) for rp in (0.08, 0.10, 0.12)])),
                "L3": float(np.mean([_row_adj("L3_t3_+10pct", rp) for rp in (0.08, 0.10, 0.12)])),
                "L2": float(np.mean([_row_adj("L2_t2_+10pct", rp) for rp in (0.08, 0.10, 0.12)])),
                "L1": float(np.mean([_row_adj("L1_t1_+10pct", rp) for rp in (0.08, 0.10, 0.12)])),
                "re_no_L3_L2_L1": [1.0, 1.0 / 3.0, 0.0, 0.0],
                "cog_no_L3_L2_L1": [1.0, 1.0 / 3.0, 0.0, 0.0],
                "myopic_no_L3_L2_L1": [1.0, 1.0, 1.0, 1.0],
            },
        },
        "rows": c2_rows,
        "followups": c2_followups,
    }

    # ------------------------------------------------------------------
    # Part 2: No-Profit-Hint Ablation (hint=True vs hint=False, $2,125 aligned to Stage 1 cache)
    # ------------------------------------------------------------------
    sys_full_A = build_system_prompt(2125.0, "regular", "full", "asc")
    sys_fixed = build_system_prompt(2125.0, "regular", "fixed_expectation", "asc")

    # 2A: 12-cell subset of Module A (steady_3.3pct & recent_surge_up x a in {-0.06, +0.06} x gap in {-0.10, -0.01, +0.10})
    macro_sub = {
        "steady_3.3pct": [0.27, 0.29, 0.26, 0.30, 0.28, 0.28],
        "recent_surge_up": [0.28, 0.30, 0.55, 0.72, 0.88, 0.95],
    }
    ablation_a: Dict[str, Any] = {}
    for hint_flag, tag in ((True, "with_hint"), (False, "no_hint")):
        req_a: List[LLMRequest] = []
        meta_a: List[Dict[str, Any]] = []
        for reg_name, hist in macro_sub.items():
            z_hat, _ = oracle.kalman_from_history(hist)
            for a_val in (-0.06, +0.06):
                for gap in (-0.10, -0.01, +0.10):
                    rp_cur = -a_val + gap
                    snap = oracle.make_snapshot(rp_cur=rp_cur, a_val=a_val, c_dev=0.0, history_pi=hist, history_ds=hist)
                    re_dec = oracle.re_discrete_decision(z_hat, oracle.ss.log_C_ss, a_val, rp_cur)
                    uprompt = build_user_prompt(snap, mode="full", template="A", include_profit_hint=hint_flag)
                    cid = f"FA_{tag}_{reg_name}_a{a_val:+.2f}_g{gap:+.2f}"
                    meta_a.append({"cell_id": cid, "regime": reg_name, "a": a_val, "gap": gap, **re_dec})
                    for r in range(reps):
                        req_a.append(
                            LLMRequest(
                                task_id=cid,
                                system_prompt=sys_full_A,
                                user_prompt=uprompt,
                                rep_idx=r,
                                thinking_level=thinking_level,
                            )
                        )
        res_a = client.run_batch(req_a, validator=validate_full_response, max_workers=workers, progress_label=f"AblA-{tag}")
        by_a: Dict[str, List[Dict[str, Any]]] = {}
        for rec in res_a:
            by_a.setdefault(rec["task_id"], []).append(rec)
        agree_adj, agree_dir, ai_adj_list, inf_steady, inf_surge = [], [], [], [], []
        for m in meta_a:
            s = _summarize_responses(by_a.get(m["cell_id"], []))
            if s.get("ok", 0) > 0:
                ai_adj = s["adj_rate"]
                ai_dp = s["mean_dp_pct"]
                ai_adj_list.append(ai_adj)
                agree_adj.append(1.0 if ((ai_adj >= 0.5) == (m["re_adjust"] == 1)) else 0.0)
                if m["re_dp_pct"] != 0 and abs(ai_dp) > 1e-6:
                    agree_dir.append(1.0 if (ai_dp * m["re_dp_pct"] > 0) else 0.0)
                if m["regime"] == "steady_3.3pct":
                    inf_steady.append(s["mean_exp_inf_pct"])
                else:
                    inf_surge.append(s["mean_exp_inf_pct"])
        ablation_a[tag] = {
            "ok_rate": sum(1 for r in res_a if r["ok"]) / max(1, len(res_a)),
            "ai_adj_rate": float(np.mean(ai_adj_list)),
            "re_adj_rate": float(np.mean([m["re_adjust"] for m in meta_a])),
            "adj_agreement": float(np.mean(agree_adj)),
            "dir_agreement": float(np.mean(agree_dir)) if agree_dir else float("nan"),
            "steady_f12_pct": float(np.mean(inf_steady)),
            "surge_f12_pct": float(np.mean(inf_surge)),
        }

    # 2B: Module B Fixed-Exp Cost Asymmetry (24 cells: +-10% & +-5% x 6 init_rps)
    init_rps = (-0.05, -0.03, -0.01, +0.01, +0.03, +0.05)
    wedges = (+10.0, -10.0, +5.0, -5.0)
    ablation_b: Dict[str, Any] = {}
    for hint_flag, tag in ((True, "with_hint"), (False, "no_hint")):
        req_b: List[LLMRequest] = []
        meta_b: List[Dict[str, Any]] = []
        for w in wedges:
            for rp0 in init_rps:
                snap = oracle.make_snapshot(rp_cur=rp0, a_val=0.0, c_dev=0.0, cost_wedge_pct=w, fixed_exp=3.36)
                re_dec = oracle.re_permanent_cost_decision(0.0, rp0, w, 3.36, 2125.0)
                uprompt = build_user_prompt(snap, mode="fixed_expectation", template="A", include_profit_hint=hint_flag)
                cid = f"FB_{tag}_w{w:+.0f}_rp{rp0:+.2f}"
                meta_b.append({"cell_id": cid, "wedge_pct": w, "rp0": rp0, **re_dec})
                for r in range(reps):
                    req_b.append(
                        LLMRequest(
                            task_id=cid,
                            system_prompt=sys_fixed,
                            user_prompt=uprompt,
                            rep_idx=r,
                            thinking_level=thinking_level,
                        )
                    )
        res_b = client.run_batch(req_b, validator=validate_fixed_exp_response, max_workers=workers, progress_label=f"AblB-{tag}")
        by_b: Dict[str, List[Dict[str, Any]]] = {}
        for rec in res_b:
            by_b.setdefault(rec["task_id"], []).append(rec)
        by_w: Dict[str, Any] = {}
        for w in wedges:
            sub_m = [m for m in meta_b if m["wedge_pct"] == w]
            pts, adjs = [], []
            for m in sub_m:
                s = _summarize_responses(by_b.get(m["cell_id"], []))
                if s.get("ok", 0) > 0:
                    pts.append(s["mean_dp_pct"] / w)
                    adjs.append(s["adj_rate"])
            by_w[f"{w:+.0f}%"] = {
                "ai_adj_rate": float(np.mean(adjs)),
                "ai_pass_through": float(np.mean(pts)),
                "re_pass_through": float(np.mean([m["re_dp_pct"] / w for m in sub_m])),
            }
        pt_u10, pt_d10 = by_w["+10%"]["ai_pass_through"], by_w["-10%"]["ai_pass_through"]
        pt_u5, pt_d5 = by_w["+5%"]["ai_pass_through"], by_w["-5%"]["ai_pass_through"]
        ablation_b[tag] = {
            "ok_rate": sum(1 for r in res_b if r["ok"]) / max(1, len(res_b)),
            "by_wedge": by_w,
            "asym_10pct": float(pt_u10 / pt_d10) if abs(pt_d10) > 1e-6 else float("nan"),
            "asym_5pct": float(pt_u5 / pt_d5) if abs(pt_d5) > 1e-6 else float("nan"),
        }

    # 2D: Module D Menu-Cost Monotonicity (15 cells)
    mc_levels = (0.0, 500.0, 2125.0, 5000.0, 10000.0)
    d_gaps = (-0.06, +0.06, -0.10)
    ablation_d: Dict[str, Any] = {}
    for hint_flag, tag in ((True, "with_hint"), (False, "no_hint")):
        req_d: List[LLMRequest] = []
        meta_d: List[Dict[str, Any]] = []
        for mc_usd in mc_levels:
            sys_mc = build_system_prompt(mc_usd, "regular", "fixed_expectation", "asc")
            for g in d_gaps:
                snap = oracle.make_snapshot(rp_cur=g, a_val=0.0, c_dev=0.0, menu_cost_usd=mc_usd, fixed_exp=3.36)
                uprompt = build_user_prompt(snap, mode="fixed_expectation", template="A", include_profit_hint=hint_flag)
                cid = f"FD_{tag}_mc{int(mc_usd)}_g{g:+.2f}"
                meta_d.append({"cell_id": cid, "menu_cost_usd": mc_usd, "gap": g})
                for r in range(reps):
                    req_d.append(
                        LLMRequest(
                            task_id=cid,
                            system_prompt=sys_mc,
                            user_prompt=uprompt,
                            rep_idx=r,
                            thinking_level=thinking_level,
                        )
                    )
        res_d = client.run_batch(req_d, validator=validate_fixed_exp_response, max_workers=workers, progress_label=f"AblD-{tag}")
        by_d: Dict[str, List[Dict[str, Any]]] = {}
        for rec in res_d:
            by_d.setdefault(rec["task_id"], []).append(rec)
        by_cost = {}
        for mc_usd in mc_levels:
            sub_m = [m for m in meta_d if m["menu_cost_usd"] == mc_usd]
            rates = [_summarize_responses(by_d.get(m["cell_id"], [])).get("adj_rate", float("nan")) for m in sub_m]
            by_cost[f"${int(mc_usd)}"] = float(np.nanmean(rates))
        ablation_d[tag] = {
            "ok_rate": sum(1 for r in res_d if r["ok"]) / max(1, len(res_d)),
            "by_cost": by_cost,
        }

    summary = {
        "meta": {
            "model": client.model,
            "thinking_level": thinking_level,
            "reps": reps,
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "api_stats": client.stats,
        },
        "c2_boundary": c2_boundary_summary,
        "no_profit_hint_ablation": {
            "mod_a_12pt": ablation_a,
            "mod_b_24pt": ablation_b,
            "mod_d_15pt": ablation_d,
        },
    }

    safe_m = client.model.replace("/", "_") + ("" if thinking_level == "LOW" else f"_{thinking_level.lower()}")
    json_path = OUT_DIR / f"stage1_wrapup_{safe_m}.json"
    md_path = OUT_DIR / f"stage1_wrapup_{safe_m}_report.md"
    json_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_wrapup_report(summary, md_path)
    print(f"Saved Wrap-Up JSON -> {json_path}", flush=True)
    print(f"Saved Wrap-Up Report -> {md_path}", flush=True)
    return summary


def _write_wrapup_report(s: Dict[str, Any], path: pathlib.Path) -> None:
    meta = s["meta"]
    c2 = s["c2_boundary"]
    abl = s["no_profit_hint_ablation"]
    lines = [
        f"# MenuLLM 阶段 1 收尾消融报告（{meta['model']} · thinking={meta['thinking_level']}）",
        "",
        f"> 运行时间：{meta['timestamp']} | 重复抽样：R={meta['reps']} | API 实发：{meta['api_stats']['api_calls']} 次（缓存命中 {meta['api_stats']['cache_hits']} 次，错误 {meta['api_stats']['errors']} 次）",
        f"> Token 消耗：输入 {meta['api_stats']['prompt_tokens']:,} / 输出 {meta['api_stats']['output_tokens']:,}",
        "",
        f"## 一、模块 C2-Boundary：提前宣布永久 +10% 成本冲击的三重边界前瞻检验（菜单成本 ${c2['menu_cost_usd']:,}）",
        "",
        "| 提前期 | 初始价位 $rp_0$ | RE (m=1.0) | Cog ($m_q=0.85$) | Myopic (m=0) | AI 调价率 | AI 均幅 (SD) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in c2["rows"]:
        lines.append(
            f"| {r['tag']} | {r['rp0']*100:+.0f}% | {r['re_dp_pct']:+.0f}% | {r['cog_dp_pct']:+.0f}% | "
            f"{r['myopic_dp_pct']:+.0f}% | **{r.get('adj_rate', float('nan'))*100:.1f}%** | "
            f"**{r.get('mean_dp_pct', float('nan')):+.2f}%** ({r.get('sd_dp_pct', float('nan')):.2f}) |"
        )

    m1 = c2["mechanisms"]["m1_frontload_rp_m10_dp"]
    m2 = c2["mechanisms"]["m2_wait_rp_m08_adj_rate"]
    m3 = c2["mechanisms"]["m3_cancel_cut_mean_adj_p08_p10_p12"]
    lines += [
        "",
        "### 三重前瞻机制汇总",
        f"- **机制 1（集约边际前置涨价，rp=-10%）**：AI 均幅 `no_ev={m1['no_event']:+.2f}% → L3={m1['L3']:+.2f}% → L2={m1['L2']:+.2f}% → L1={m1['L1']:+.2f}%`（对照：RE L2/L1=`+15%/+20%`，Cog=`+10%/+15%`，Myopic=`+10%/+10%`）。",
        f"- **机制 2（下界观望延迟，rp=-8%）**：AI 调价率 `no_ev={m2['no_event']*100:.0f}% → L3={m2['L3']*100:.0f}% → L2={m2['L2']*100:.0f}% → L1={m2['L1']*100:.0f}%`（对照：RE L3/L2/L1=`100%/0%/0%`，Cog=`100%/100%/0%`，Myopic=`100%/100%/100%`）。",
        f"- **机制 3（上界取消降价，rp=+8%/+10%/+12% 均值）**：AI 调价率 `no_ev={m3['no_event']*100:.1f}% → L3={m3['L3']*100:.1f}% → L2={m3['L2']*100:.1f}% → L1={m3['L1']*100:.1f}%`（对照：RE & Cog=`100%→33.3%→0%→0%`，Myopic=`100%→100%→100%→100%`）。",
        "",
        "### C2 边界自然语言机制追问（0–3 分）",
        "",
    ]
    for k, v in c2.get("followups", {}).items():
        lines.append(f"- **{k}**：`{json.dumps(v, ensure_ascii=False)}`")

    a_w, a_n = abl["mod_a_12pt"]["with_hint"], abl["mod_a_12pt"]["no_hint"]
    b_w, b_n = abl["mod_b_24pt"]["with_hint"], abl["mod_b_24pt"]["no_hint"]
    d_w, d_n = abl["mod_d_15pt"]["with_hint"], abl["mod_d_15pt"]["no_hint"]
    lines += [
        "",
        "## 二、模块 F：去静态利润参考表消融（`with_hint` vs `no_hint`）",
        "",
        "| 消融指标 | 附带静态利润提示 (`with_hint`) | 彻底去除利润提示 (`no_hint`) |",
        "| :--- | :---: | :---: |",
        f"| Mod A (12 点) 合法率 / 开关一致率 / 方向一致率 | {a_w['ok_rate']*100:.0f}% / {a_w['adj_agreement']*100:.1f}% / {a_w['dir_agreement']*100:.1f}% | **{a_n['ok_rate']*100:.0f}% / {a_n['adj_agreement']*100:.1f}% / {a_n['dir_agreement']*100:.1f}%** |",
        f"| Mod A (12 点) 稳态 vs 飙升 12m 预期 | {a_w['steady_f12_pct']:.2f}% / {a_w['surge_f12_pct']:.2f}% | **{a_n['steady_f12_pct']:.2f}% / {a_n['surge_f12_pct']:.2f}%** |",
        f"| Mod B (24 点) ±10% 传导（涨 / 跌 / 比值） | {b_w['by_wedge']['+10%']['ai_pass_through']*100:.1f}% / {b_w['by_wedge']['-10%']['ai_pass_through']*100:.1f}% ({b_w['asym_10pct']:.2f}x) | **{b_n['by_wedge']['+10%']['ai_pass_through']*100:.1f}% / {b_n['by_wedge']['-10%']['ai_pass_through']*100:.1f}% ({b_n['asym_10pct']:.2f}x)** |",
        f"| Mod B (24 点) ±5% 传导（涨 / 跌 / 比值） | {b_w['by_wedge']['+5%']['ai_pass_through']*100:.1f}% / {b_w['by_wedge']['-5%']['ai_pass_through']*100:.1f}% ({b_w['asym_5pct']:.2f}x) | **{b_n['by_wedge']['+5%']['ai_pass_through']*100:.1f}% / {b_n['by_wedge']['-5%']['ai_pass_through']*100:.1f}% ({b_n['asym_5pct']:.2f}x)** |",
        f"| Mod D 菜单成本 `$0→$500→$2125→$5k→$10k` 调价率 | "
        + "→".join(f"{d_w['by_cost'][k]*100:.0f}%" for k in ("$0", "$500", "$2125", "$5000", "$10000"))
        + " | **"
        + "→".join(f"{d_n['by_cost'][k]*100:.0f}%" for k in ("$0", "$500", "$2125", "$5000", "$10000"))
        + "** |",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description="MenuLLM Stage 1 wrap-up (C2 boundary + no-profit-hint ablation)")
    ap.add_argument("--model", type=str, default="gemini-4-hydrogen")
    ap.add_argument("--thinking-level", type=str, default="MEDIUM", choices=["LOW", "MEDIUM", "HIGH"])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()
    run_stage1_wrapup(args.model, args.workers, args.reps, args.thinking_level)


if __name__ == "__main__":
    main()
