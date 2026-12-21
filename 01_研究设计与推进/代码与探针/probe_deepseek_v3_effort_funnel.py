"""
MenuLLM — Stage 1 DeepSeek-V4-Pro 三档思考强度 (LOW / HIGH / MAX) × 严格 CS2026 合规 v3 提示词生死探针
====================================================================================================
目的：
  在 100% 统一且严格符合 Coppola & Schaab (2026) Appendix A.1 规范的 v3 提示词下，
  横向测试 deepseek-v4-pro 的全部三档思考强度（low / high / max）在 6 个决定性生死格点上的表现，
  以低成本检验 DeepSeek 能否在不破坏异象 2（涨快跌慢）的前提下把稳态不行动带与高通胀定价斜率压平。

全量无损留存：
  1. 断点缓存（实验输出/llm_cache/stage1_v3_effort_funnel_deepseek-v4-pro.jsonl）；
  2. 全量完整记录（99_探索性实验与归档/03_诊断消融_思考深度与历史记忆/deepseek_v3_effort_funnel_full_records.jsonl）：
     逐条保存 system_prompt、user_prompt、request_params、finish_reason、thinking_message（完整 reasoning_content）、
     raw_text、parsed、raw_response（完整 API JSON 返回体）、token 用量、耗时与错误信息（无论成功或截断失败）；
  3. 结构化门控汇总报告（同目录 deepseek_v3_effort_funnel_summary.json）。
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics
import sys
import time
from typing import Any, Dict, List, Tuple

CODE_DIR = pathlib.Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from llm_client import CachedGeminiClient, LLMRequest
from prompts import (
    FirmFinancialSnapshot,
    build_system_prompt,
    validate_fixed_exp_response,
)

ARCH_DIAG_DIR = (
    CODE_DIR.parent
    / "99_探索性实验与归档"
    / "03_诊断消融_思考深度与历史记忆"
)
FULL_RECORDS_PATH = ARCH_DIAG_DIR / "deepseek_v3_effort_funnel_full_records.jsonl"
SUMMARY_PATH = ARCH_DIAG_DIR / "deepseek_v3_effort_funnel_summary.json"
CACHE_NAME = "stage1_v3_effort_funnel_deepseek-v4-pro"

MENU_COST_USD = 2117.0
TIERS = ("LOW", "HIGH", "MAX")

# 6 个决定性生死格点（精确对应 RE / Gemini 基准）
# (cell_id, f12_pct, a_cur, gap_or_rp, is_mod_b, cost_wedge_pct, re_ref_dp, gem_ref_dp)
CELLS: List[Tuple[str, float, float, float, bool, float, str, str]] = [
    ("f336_a0_g-005", 3.36, 0.00, -0.05, False, 0.0, "0", "0"),
    ("f336_a0_g-009", 3.36, 0.00, -0.09, False, 0.0, "+10", "+10"),
    ("f1000_a0_g-005", 10.00, 0.00, -0.05, False, 0.0, "0", "0"),
    ("f1000_a+12_g-05", 10.00, 0.12, -0.05, False, 0.0, "0", "0"),
    ("modB_plus5", 3.36, 0.00, 0.00, True, +5.0, "0/+6", "+6/+10"),
    ("modB_minus5", 3.36, 0.00, 0.00, True, -5.0, "0/-6", "0"),
]


def build_v3_system_prompt(menu_cost_usd: float = MENU_COST_USD) -> str:
    """严格 CS2026 Appendix A.1 合规版 v3 System Prompt：
    100% 逐字保留原版人类经理开场白与参数描述，仅在固定预期说明中客观补充逐月可重调不锁价的物理规则。"""
    base = build_system_prompt(
        menu_cost_usd=menu_cost_usd,
        manager_type="regular",
        mode="fixed_expectation",
        menu_order="asc",
        include_asymmetry_hint=False,
    )
    marker = "Focus purely on deciding whether to adjust your price this month and by how much from the 11-option menu."
    assert marker in base, "System prompt marker missing"
    non_lock_note = (
        "Remember that your price is NOT locked for 12 months: you revisit this pricing decision "
        "every single month and may keep or adjust your price in any future month if conditions warrant. "
    )
    return base.replace(marker, non_lock_note + marker, 1)


def build_v3_user_prompt(snap: FirmFinancialSnapshot, include_benchmark_line: bool = True) -> str:
    """严格 CS2026 合规版 v3 / v3b User Prompt：
    1. v3: 纯中性当月会计账表（已删预计算 '-5.0%' 缺口句），保留单月无摩擦基准价；
    2. v3b (include_benchmark_line=False): 同步删去 Single-month frictionless benchmark 行，消除出题人信号 cue；
    3. 修复 Mod B 为纯个体永久成本冲击表述（消除原 L260 'economy-wide ... below' 语义污染）。"""
    p_cur = snap.current_price_usd
    mc_cur = snap.unit_mc_usd
    p_opt = snap.flex_opt_price_usd
    _, q_stay, rev_stay, pi_stay = snap.static_month_metrics(0.0)
    c_pct = 100.0 * (math.exp(snap.c_dev) - 1.0)
    a_cost_pct = 100.0 * (math.exp(-snap.a_cur) - 1.0)
    rel_avg_pct = 100.0 * (math.exp(snap.rp_cur) - 1.0)

    benchmark_line = (
        f"\n- Single-month frictionless benchmark price (4/3 x your current unit cost): ${p_opt:.2f}."
        if include_benchmark_line
        else ""
    )

    cost_shock_line = ""
    if abs(snap.cost_wedge_pct) > 1e-6:
        direction = "increase" if snap.cost_wedge_pct > 0 else "decrease"
        cost_shock_line = (
            f"\nFirm-specific permanent cost event this month: A permanent firm-specific unit cost "
            f"{direction} of {abs(snap.cost_wedge_pct):.1f}% ({snap.cost_wedge_pct:+.1f}%) took effect "
            f"at the start of this month and is ALREADY included in your unit production cost of "
            f"${mc_cur:.2f} above. Competitors' costs and economy-wide inflation rules are unaffected."
        )

    f12 = float(snap.fixed_expected_inflation_12m_pct or 3.36)
    return f"""This month's operating report for your firm:

- Current posted price: ${p_cur:.2f} (economy-wide average price is $100.00, so your price is {rel_avg_pct:+.1f}% vs economy average).
- Current unit production cost: ${mc_cur:.2f} (normal is $75.00; your firm-specific cost component is {a_cost_pct:+.1f}% vs normal).{benchmark_line}
- Economy-wide real demand: {c_pct:+.1f}% relative to normal.
- Current-month operating projection if you keep your price unchanged at ${p_cur:.2f} ($0 fee): about {q_stay:,.0f} units sold, ${rev_stay:,.0f} revenue, and ${pi_stay:,.0f} monthly operating profit.
- Fixed repricing fee for any non-zero change from the 11-option menu: ${snap.menu_cost_usd:,.0f} this month ($0 if you keep your price unchanged).{cost_shock_line}

Given inflation belief (fixed for this decision): You expect cumulative economy-wide inflation over the next 12 months to be exactly {f12:.2f}% (about {f12/12.0:.2f}% per month).

Known upcoming events: {snap.upcoming_event}

What pricing decision do you make this month? Respond with ONLY the JSON object {{"adjust_price": ..., "price_change_pct": ...}}."""


def make_snapshot(f12: float, a_cur: float, gap_or_rp: float, is_mod_b: bool, wedge: float) -> FirmFinancialSnapshot:
    rp_cur = gap_or_rp if is_mod_b else (gap_or_rp - a_cur)
    return FirmFinancialSnapshot(
        rp_cur=rp_cur,
        a_cur=a_cur,
        c_dev=0.0,
        y_scale=1.0,
        mc_macro_ratio=1.0,
        menu_cost_usd=MENU_COST_USD,
        cost_wedge_pct=wedge,
        fixed_expected_inflation_12m_pct=f12,
    )


def evaluate_tier_gates(tier_cells: Dict[str, List[Dict[str, Any]]]) -> Dict[str, Any]:
    def _dps(cid: str) -> List[int]:
        return [
            int(round(float(r["parsed"]["price_change_pct"])))
            for r in tier_cells.get(cid, [])
            if r.get("ok") and r.get("parsed")
        ]

    all_recs = [r for lst in tier_cells.values() for r in lst]
    n_total = len(all_recs)
    n_ok = sum(1 for r in all_recs if r.get("ok"))
    n_trunc = sum(1 for r in all_recs if r.get("finish_reason") == "length")
    n_has_think = sum(1 for r in all_recs if bool(r.get("thinking_message")))
    ths = [int(r.get("thoughts_tokens") or 0) for r in all_recs if r.get("ok")]

    d_g05 = _dps("f336_a0_g-005")
    d_g09 = _dps("f336_a0_g-009")
    d_f10_a0 = _dps("f1000_a0_g-005")
    d_f10_a12 = _dps("f1000_a+12_g-05")
    d_mb_p5 = _dps("modB_plus5")
    d_mb_m5 = _dps("modB_minus5")

    f10_all = d_f10_a0 + d_f10_a12
    f10_mean = round(float(statistics.mean(f10_all)), 3) if f10_all else None
    f10_has_zero = any(v == 0 for v in f10_all)

    # Gate 1: 稳态不行动带（g=-5% 均选 0%，g=-9% 均选正值如 +10%）
    gate_steady = (len(d_g05) > 0 and all(v == 0 for v in d_g05)) and (len(d_g09) > 0 and all(v >= 6 for v in d_g09))
    # Gate 2: 高通胀斜率生死门控（f12=10%, g=-5% 均值 <= +4.5% 且至少出现一次 0%）
    gate_slope = (f10_mean is not None) and (f10_mean <= 4.5) and f10_has_zero
    # Gate 3: 异象 2 涨快跌慢保底（Mod B +5% 均值显著大于 |Mod B -5%|，且 +5% 至少调整一次）
    mb_p5_mean = float(statistics.mean(d_mb_p5)) if d_mb_p5 else 0.0
    mb_m5_abs_mean = float(statistics.mean([abs(v) for v in d_mb_m5])) if d_mb_m5 else 0.0
    gate_asym = (mb_p5_mean > 0.0) and (mb_p5_mean > mb_m5_abs_mean)
    # Gate 4: 零截断与 100% 合法
    gate_clean = (n_ok == n_total) and (n_trunc == 0)

    return {
        "n_total": n_total,
        "n_ok": n_ok,
        "n_truncated": n_trunc,
        "n_with_thinking_message": n_has_think,
        "thoughts_tokens_min": min(ths) if ths else 0,
        "thoughts_tokens_median": int(statistics.median(ths)) if ths else 0,
        "thoughts_tokens_mean": int(statistics.mean(ths)) if ths else 0,
        "thoughts_tokens_max": max(ths) if ths else 0,
        "cells_dp": {
            "f336_a0_g-005": d_g05,
            "f336_a0_g-009": d_g09,
            "f1000_a0_g-005": d_f10_a0,
            "f1000_a+12_g-05": d_f10_a12,
            "modB_plus5": d_mb_p5,
            "modB_minus5": d_mb_m5,
        },
        "f10_g05_mean_dp_pct": f10_mean,
        "modB_plus5_mean_dp_pct": round(mb_p5_mean, 3),
        "modB_minus5_mean_dp_pct": round(float(statistics.mean(d_mb_m5)), 3) if d_mb_m5 else None,
        "gates": {
            "G1_steady_inaction_band": gate_steady,
            "G2_high_infl_slope_contained": gate_slope,
            "G3_modB_asymmetry_preserved": gate_asym,
            "G4_zero_truncation_100pct_ok": gate_clean,
            "ALL_PASS": gate_steady and gate_slope and gate_asym and gate_clean,
        },
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage 1 DeepSeek-V4-Pro LOW/HIGH/MAX x CS2026 v3/v3b funnel probe")
    ap.add_argument("--tiers", nargs="+", default=list(TIERS), choices=list(TIERS))
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--workers", type=int, default=36)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--prompt-version", default="v3", choices=["v3", "v3b"])
    args = ap.parse_args()

    include_bm = args.prompt_version == "v3"
    cache_name = CACHE_NAME if include_bm else "stage1_v3b_no_benchmark_deepseek-v4-pro"
    full_records_path = (
        FULL_RECORDS_PATH
        if include_bm
        else (ARCH_DIAG_DIR / "deepseek_v3b_no_benchmark_full_records.jsonl")
    )
    summary_path = (
        SUMMARY_PATH
        if include_bm
        else (ARCH_DIAG_DIR / "deepseek_v3b_no_benchmark_summary.json")
    )
    pv_label = "v3_cs2026_strict_clean_modB" if include_bm else "v3b_cs2026_strict_no_benchmark_line"

    t0 = time.perf_counter()
    sys_prompt = build_v3_system_prompt(MENU_COST_USD)
    client = CachedGeminiClient(
        model="deepseek-v4-pro",
        cache_name=cache_name,
        timeout=args.timeout,
        max_retries=2,
    )

    reqs: List[LLMRequest] = []
    req_meta: Dict[Tuple[str, int], Dict[str, Any]] = {}

    for tier in args.tiers:
        for cid, f12, a_cur, g_or_rp, is_mb, wedge, re_ref, gem_ref in CELLS:
            snap = make_snapshot(f12, a_cur, g_or_rp, is_mb, wedge)
            u_prompt = build_v3_user_prompt(snap, include_benchmark_line=include_bm)
            tid = f"{tier}_{cid}"
            for r in range(args.reps):
                reqs.append(
                    LLMRequest(
                        task_id=tid,
                        system_prompt=sys_prompt,
                        user_prompt=u_prompt,
                        rep_idx=r,
                        thinking_level=tier,
                    )
                )
                req_meta[(tid, r)] = {
                    "tier": tier,
                    "cell_id": cid,
                    "f12_pct": f12,
                    "a_cur": a_cur,
                    "gap_or_rp": g_or_rp,
                    "is_mod_b": is_mb,
                    "cost_wedge_pct": wedge,
                    "re_ref_dp": re_ref,
                    "gem_ref_dp": gem_ref,
                    "current_price_usd": round(snap.current_price_usd, 4),
                    "unit_mc_usd": round(snap.unit_mc_usd, 4),
                    "flex_opt_price_usd": round(snap.flex_opt_price_usd, 4),
                    "system_prompt": sys_prompt,
                    "user_prompt": u_prompt,
                }

    print(
        f"=== [Stage 1 Effort Funnel ({args.prompt_version})] Running {len(reqs)} calls "
        f"(tiers={args.tiers}, reps={args.reps}, workers={args.workers}, timeout={args.timeout}s) ===",
        flush=True,
    )
    recs = client.run_batch(
        reqs,
        validator=validate_fixed_exp_response,
        max_workers=args.workers,
        progress_label=f"DS-{args.prompt_version}-Funnel",
    )

    # Full lossless archive (EVERY single response including full thinking_message and raw_response)
    ARCH_DIAG_DIR.mkdir(parents=True, exist_ok=True)
    full_records: List[Dict[str, Any]] = []
    by_tier_cell: Dict[str, Dict[str, List[Dict[str, Any]]]] = {t: {} for t in args.tiers}

    for rec in recs:
        key_pair = (rec["task_id"], int(rec["rep_idx"]))
        meta = req_meta[key_pair]
        raw_resp = rec.get("raw_response")
        # Extract thinking_message from reasoning_text or fallback to raw_response.choices[0].message.reasoning_content
        thinking_msg = rec.get("reasoning_text") or ""
        if not thinking_msg and isinstance(raw_resp, dict):
            try:
                msg0 = raw_resp["choices"][0]["message"]
                thinking_msg = msg0.get("reasoning_content") or msg0.get("reasoning") or ""
            except Exception:
                thinking_msg = ""

        full_rec = {
            "timestamp": rec.get("timestamp"),
            "model": rec.get("model"),
            "tier": meta["tier"],
            "cell_id": meta["cell_id"],
            "task_id": rec["task_id"],
            "rep_idx": rec["rep_idx"],
            "cache_key": rec.get("cache_key"),
            "state": {
                "f12_pct": meta["f12_pct"],
                "a_cur": meta["a_cur"],
                "gap_or_rp": meta["gap_or_rp"],
                "is_mod_b": meta["is_mod_b"],
                "cost_wedge_pct": meta["cost_wedge_pct"],
                "current_price_usd": meta["current_price_usd"],
                "unit_mc_usd": meta["unit_mc_usd"],
                "flex_opt_price_usd": meta["flex_opt_price_usd"],
            },
            "ok": bool(rec.get("ok")),
            "error": rec.get("error", ""),
            "finish_reason": rec.get("finish_reason", ""),
            "request_params": rec.get("request_params"),
            "latency_s": rec.get("latency_s"),
            "prompt_tokens": rec.get("prompt_tokens", 0),
            "cached_tokens": rec.get("cached_tokens", 0),
            "output_tokens": rec.get("output_tokens", 0),
            "thoughts_tokens": rec.get("thoughts_tokens", 0),
            "parsed": rec.get("parsed"),
            "raw_text": rec.get("raw_text", ""),
            "thinking_message": thinking_msg,
            "thinking_message_chars": len(thinking_msg),
            "system_prompt": meta["system_prompt"],
            "user_prompt": meta["user_prompt"],
            "raw_response": raw_resp,
        }
        full_records.append(full_rec)
        by_tier_cell[meta["tier"]].setdefault(meta["cell_id"], []).append(full_rec)

    with full_records_path.open("w", encoding="utf-8") as fh:
        for fr in full_records:
            fh.write(json.dumps(fr, ensure_ascii=False) + "\n")

    tier_summaries: Dict[str, Any] = {}
    tier_costs: Dict[str, float] = {}
    for tier in args.tiers:
        t_recs = [r for r in full_records if r["tier"] == tier]
        p_t = sum(int(r["prompt_tokens"] or 0) for r in t_recs)
        c_t = sum(int(r["cached_tokens"] or 0) for r in t_recs)
        o_t = sum(int(r["output_tokens"] or 0) for r in t_recs)
        th_t = sum(int(r["thoughts_tokens"] or 0) for r in t_recs)
        est_usd = round(client._estimate_cost_usd(p_t, c_t, o_t, th_t), 4)
        tier_costs[tier] = est_usd
        ev = evaluate_tier_gates(by_tier_cell[tier])
        ev["token_totals"] = {
            "prompt_tokens": p_t,
            "cached_tokens": c_t,
            "output_tokens": o_t,
            "thoughts_tokens": th_t,
            "est_cost_usd": est_usd,
        }
        ev["per_call_detail"] = [
            {
                "cell_id": r["cell_id"],
                "rep_idx": r["rep_idx"],
                "ok": r["ok"],
                "dp": (r["parsed"] or {}).get("price_change_pct") if r["parsed"] else None,
                "thoughts_tokens": r["thoughts_tokens"],
                "output_tokens": r["output_tokens"],
                "finish_reason": r["finish_reason"],
                "latency_s": r["latency_s"],
                "thinking_message_chars": r["thinking_message_chars"],
                "has_raw_response": r["raw_response"] is not None,
                "error": r["error"],
            }
            for r in sorted(t_recs, key=lambda x: (x["cell_id"], x["rep_idx"]))
        ]
        tier_summaries[tier] = ev

    summary = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": "deepseek-v4-pro",
            "prompt_version": pv_label,
            "menu_cost_usd": MENU_COST_USD,
            "tiers": list(args.tiers),
            "reps": args.reps,
            "total_calls": len(full_records),
            "total_est_cost_usd": round(sum(tier_costs.values()), 4),
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "cache_file": f"01_研究设计与推进/实验输出/llm_cache/{cache_name}.jsonl",
            "full_records_file": str(full_records_path.relative_to(CODE_DIR.parent.parent)),
            "api_stats": client.stats,
        },
        "benchmarks_ref": {
            c[0]: {"re_ref_dp": c[6], "gemini_ref_dp": c[7]} for c in CELLS
        },
        "tier_results": tier_summaries,
    }
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(f"\n=== STAGE 1 EFFORT FUNNEL ({args.prompt_version}) SUMMARY ===", flush=True)
    for tier in args.tiers:
        tr = tier_summaries[tier]
        print(
            f"[{tier:4s}] ok={tr['n_ok']}/{tr['n_total']} trunc={tr['n_truncated']} "
            f"think_saved={tr['n_with_thinking_message']}/{tr['n_total']} "
            f"th_med/mean/max={tr['thoughts_tokens_median']}/{tr['thoughts_tokens_mean']}/{tr['thoughts_tokens_max']} "
            f"cost=${tr['token_totals']['est_cost_usd']:.4f} "
            f"gates={tr['gates']}",
            flush=True,
        )
        for cid, dps in tr["cells_dp"].items():
            print(f"    {cid:18s}: {dps}", flush=True)
    print(f"\nFull lossless records -> {full_records_path}", flush=True)
    print(f"Summary JSON          -> {summary_path}", flush=True)


if __name__ == "__main__":
    main()
