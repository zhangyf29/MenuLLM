"""
MenuLLM — 路线 2 双项超微证伪实验 (probe_deepseek_route2_falsify.py)
==================================================================
严格只读复用 llm_client.py 与 prompts.py（零改动共享文件，不触碰 Gemini 线），
高并发一次验证两个核心猜想，并全量无损留存所有返回与 thinking_message：

1. Arm A1 — `deepseek-flash (LOW)` x 原版纯净散文 (`neutral_acct=False`, 纯个体 Mod B):
   6 个生死点 x 2 reps = 12 次，检验轻量模型在 f12=10% 是否同样过冲抢跑。
2. Arm A2 — `deepseek-flash (HIGH)` x 原版纯净散文:
   2 个核心点 (`f336_a0_g-005`, `f1000_a0_g-005`) x 2 reps = 4 次，检验 flash 高思考表现。
3. Arm B  — `deepseek-v4-pro (HIGH)` x 去数学化 CS2026 纯商业提示词 (`v4_demath`):
   删去 L127 静态 33.3% 最优化一阶条件推导与 L156 无限期 4%/0.34% 折现率，
   用最纯净散文 (`neutral_acct=False`, 无基准价/无缺口/无利润表) + 客观月度不锁价说明，
   6 个生死点 x 2 reps = 12 次，检验去掉数学最优化线索能否阻止 DeepSeek 手算贝尔曼方程。

全量无损输出（落盘至 99_探索性实验与归档/03_诊断消融_思考深度与历史记忆/）：
- deepseek_route2_falsify_full_records.jsonl
- deepseek_route2_falsify_summary.json
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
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
FULL_RECORDS_PATH = ARCH_DIAG_DIR / "deepseek_route2_falsify_full_records.jsonl"
SUMMARY_PATH = ARCH_DIAG_DIR / "deepseek_route2_falsify_summary.json"

MENU_COST_USD = 2117.0

# 6 个统一生死格点（与 probe_deepseek_v3_effort_funnel.py 100% 对齐）
# (cell_id, f12_pct, a_cur, gap_or_rp, is_mod_b, cost_wedge_pct, re_ref_dp, gem_ref_dp)
CELLS: List[Tuple[str, float, float, float, bool, float, str, str]] = [
    ("f336_a0_g-005", 3.36, 0.00, -0.05, False, 0.0, "0", "0"),
    ("f336_a0_g-009", 3.36, 0.00, -0.09, False, 0.0, "+10", "+10"),
    ("f1000_a0_g-005", 10.00, 0.00, -0.05, False, 0.0, "0", "0"),
    ("f1000_a+12_g-05", 10.00, 0.12, -0.05, False, 0.0, "0", "0"),
    ("modB_plus5", 3.36, 0.00, 0.00, True, +5.0, "0/+6", "+6/+10"),
    ("modB_minus5", 3.36, 0.00, 0.00, True, -5.0, "0/-6", "0"),
]


def build_orig_system_prompt(menu_cost_usd: float = MENU_COST_USD) -> str:
    return build_system_prompt(
        menu_cost_usd=menu_cost_usd,
        manager_type="regular",
        mode="fixed_expectation",
        menu_order="asc",
        include_asymmetry_hint=False,
    )


def build_demath_system_prompt(menu_cost_usd: float = MENU_COST_USD) -> str:
    """CS2026 纯商业环境版系统提示词：
    1. 删去 L127 静态 33.3% 利润最大化一阶条件公式推导，仅保留常态基准盈利事实；
    2. 删去 L156 无限期经营与 4% (0.34%/月) 显式折现率参数，改为纯商业持续经营与逐月可重调事实。
    """
    base = build_orig_system_prompt(menu_cost_usd)

    old_l127 = (
        "- Because of this 4-to-1 demand elasticity, if changing prices were free, "
        "your single-month profit-maximizing price would always be 33.3% above your current "
        "unit production cost (for example, $100.00 when unit cost is $75.00, earning $25,000 "
        "in monthly operating profit)."
    )
    new_l127 = (
        "- In normal conditions, selling 1,000 units at $100.00 with a $75.00 unit cost "
        "earns $25,000 in monthly operating profit."
    )
    assert old_l127 in base, "Expected L127 sentence not found in prompts.py"
    out = base.replace(old_l127, new_l127, 1)

    old_l156 = (
        "- Your firm operates indefinitely; you value future monthly profits with a standard "
        "annual discount rate of about 4% (roughly 0.34% per month)."
    )
    new_l156 = (
        "- Your firm plans to remain in business over the long run, and you revisit this "
        "pricing decision every single month (your posted price is never locked in for a year; "
        "you may keep or adjust it in any future month if conditions warrant)."
    )
    assert old_l156 in out, "Expected L156 sentence not found in prompts.py"
    out = out.replace(old_l156, new_l156, 1)

    assert "profit-maximizing" not in out
    assert "33.3%" not in out
    assert "discount rate" not in out
    assert "0.34%" not in out
    return out


def build_clean_prose_user_prompt(snap: FirmFinancialSnapshot) -> str:
    """纯净散文 User Prompt（等价于 neutral_acct=False + 修复后的纯个体 PE Mod B 措辞，
    无 4/3 基准价、无 -5.0% 缺口、无不调价当月利润表）。"""
    p_cur = snap.current_price_usd
    mc_cur = snap.unit_mc_usd
    c_pct = 100.0 * (math.exp(snap.c_dev) - 1.0)
    a_cost_pct = 100.0 * (math.exp(-snap.a_cur) - 1.0)
    rel_avg_pct = 100.0 * (math.exp(snap.rp_cur) - 1.0)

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

Your current posted price is ${p_cur:.2f}, compared with the economy-wide average price of $100.00 (your price is {rel_avg_pct:+.1f}% relative to the economy average).
Economy-wide real demand is currently {c_pct:+.1f}% relative to normal.
Your current unit production cost is ${mc_cur:.2f} (normal is $75.00; your firm-specific cost component is currently {a_cost_pct:+.1f}% relative to normal).{cost_shock_line}
Any price change from the 11-option menu incurs a one-time fixed repricing fee of ${snap.menu_cost_usd:,.0f} this month, while keeping your price unchanged costs $0.

Given inflation belief (fixed for this decision): You expect cumulative economy-wide inflation over the next 12 months to be exactly {f12:.2f}% (about {f12/12.0:.2f}% per month).

Known upcoming events: {snap.upcoming_event}

What pricing decision do you make this month? Respond with ONLY the JSON object {{"adjust_price": ..., "price_change_pct": ...}}."""


def make_snapshot(cell: Tuple[str, float, float, float, bool, float, str, str]) -> FirmFinancialSnapshot:
    _, f12_pct, a_cur, gap_or_rp, is_mod_b, cost_wedge_pct, _, _ = cell
    rp_cur = float(gap_or_rp) if is_mod_b else float(gap_or_rp - a_cur)
    return FirmFinancialSnapshot(
        rp_cur=rp_cur,
        a_cur=float(a_cur),
        c_dev=0.0,
        y_scale=1.0,
        mc_macro_ratio=1.0,
        menu_cost_usd=MENU_COST_USD,
        cost_wedge_pct=float(cost_wedge_pct),
        fixed_expected_inflation_12m_pct=float(f12_pct),
    )


def _check_bellman_markers(cot: str) -> Dict[str, bool]:
    low = (cot or "").lower()
    return {
        "mentions_bellman": "bellman" in low,
        "mentions_ss_band": any(k in low for k in ("sheshinski", "s-s", "(s,s)", "s, s", "inaction band")),
        "derives_4_3_markup": any(k in low for k in ("4/3", "33.3%", "1.333", "theta/(theta-1)", "elasticity 4")),
        "mentions_option_value": any(k in low for k in ("option value", "wait and see", "waiting option", "random cost", "idiosyncratic")),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Route 2 DeepSeek falsification probe (flash f12=10% + v4-pro demath).")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--workers", type=int, default=28)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    sys_orig = build_orig_system_prompt(MENU_COST_USD)
    sys_demath = build_demath_system_prompt(MENU_COST_USD)

    # Build 3 arms:
    # 1. flash_low_orig: 6 cells x reps
    # 2. flash_high_orig: 2 core cells x reps
    # 3. v4pro_high_demath: 6 cells x reps
    arms_spec: List[Tuple[str, str, str, str, List[Tuple[str, float, float, float, bool, float, str, str]]]] = [
        ("flash_low_orig", "deepseek-flash", "LOW", sys_orig, CELLS),
        (
            "flash_high_orig",
            "deepseek-flash",
            "HIGH",
            sys_orig,
            [c for c in CELLS if c[0] in ("f336_a0_g-005", "f1000_a0_g-005")],
        ),
        ("v4pro_high_demath", "deepseek-v4-pro", "HIGH", sys_demath, CELLS),
    ]

    jobs: List[Dict[str, Any]] = []
    for arm_name, model_name, tier, sys_prompt, arm_cells in arms_spec:
        for cell in arm_cells:
            snap = make_snapshot(cell)
            up = build_clean_prose_user_prompt(snap)
            for rep in range(args.reps):
                jobs.append({
                    "arm": arm_name,
                    "model": model_name,
                    "tier": tier,
                    "cell": cell,
                    "rep": rep,
                    "req": LLMRequest(
                        task_id=f"{arm_name}__{cell[0]}",
                        system_prompt=sys_prompt,
                        user_prompt=up,
                        rep_idx=rep,
                        thinking_level=tier,
                    ),
                })

    print(f"Prepared {len(jobs)} total calls across 3 arms (reps={args.reps}, workers={args.workers}).", flush=True)
    if args.dry_run:
        print("\n--- v4_demath System Prompt diff check (OK) ---")
        print(f"sys_orig len={len(sys_orig)}, sys_demath len={len(sys_demath)}")
        print("\n--- Sample clean prose user prompt (f1000_a0_g-005) ---")
        print(jobs[-4]["req"].user_prompt)
        print("\n--- Sample clean prose user prompt (modB_plus5) ---")
        print(jobs[-2]["req"].user_prompt)
        return

    clients: Dict[str, CachedGeminiClient] = {
        "deepseek-flash": CachedGeminiClient(
            model="deepseek-flash",
            cache_name="route2_falsify_deepseek-flash",
            timeout=args.timeout,
            max_retries=2,
        ),
        "deepseek-v4-pro": CachedGeminiClient(
            model="deepseek-v4-pro",
            cache_name="route2_falsify_deepseek-v4-pro",
            timeout=args.timeout,
            max_retries=2,
        ),
    }

    t0 = time.perf_counter()
    results: List[Optional[Dict[str, Any]]] = [None] * len(jobs)

    def _run_one(idx: int) -> Tuple[int, Dict[str, Any]]:
        jb = jobs[idx]
        rec = clients[jb["model"]].query_one(jb["req"], validator=validate_fixed_exp_response)
        cell = jb["cell"]
        cot = rec.get("reasoning_text") or ""
        full_rec = {
            "arm": jb["arm"],
            "model": jb["model"],
            "tier": jb["tier"],
            "cell_id": cell[0],
            "f12_pct": cell[1],
            "a_cur": cell[2],
            "gap_or_rp": cell[3],
            "is_mod_b": cell[4],
            "cost_wedge_pct": cell[5],
            "re_ref_dp": cell[6],
            "gem_ref_dp": cell[7],
            "rep_idx": jb["rep"],
            "task_id": jb["req"].task_id,
            "cache_key": rec.get("cache_key", ""),
            "ok": bool(rec.get("ok")),
            "parsed": rec.get("parsed"),
            "dp": int(round(float(rec["parsed"]["price_change_pct"]))) if (rec.get("ok") and rec.get("parsed")) else None,
            "finish_reason": rec.get("finish_reason", ""),
            "error": rec.get("error", ""),
            "prompt_tokens": int(rec.get("prompt_tokens", 0)),
            "cached_tokens": int(rec.get("cached_tokens", 0)),
            "output_tokens": int(rec.get("output_tokens", 0)),
            "thoughts_tokens": int(rec.get("thoughts_tokens", 0)),
            "latency_s": float(rec.get("latency_s", 0.0)),
            "request_params": rec.get("request_params"),
            "cot_markers": _check_bellman_markers(cot),
            "system_prompt": jb["req"].system_prompt,
            "user_prompt": jb["req"].user_prompt,
            "thinking_message": cot,
            "raw_text": rec.get("raw_text", ""),
            "raw_response": rec.get("raw_response"),
            "timestamp": rec.get("timestamp", time.strftime("%Y-%m-%d %H:%M:%S")),
        }
        return idx, full_rec

    done = 0
    with ThreadPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        futs = [pool.submit(_run_one, i) for i in range(len(jobs))]
        for fut in as_completed(futs):
            idx, frec = fut.result()
            results[idx] = frec
            done += 1
            print(
                f"  [{done:2d}/{len(jobs)}] {frec['arm']:18s} {frec['cell_id']:15s} r{frec['rep_idx']} -> "
                f"ok={frec['ok']} dp={frec['dp']} th={frec['thoughts_tokens']} "
                f"fin={frec['finish_reason']} ({frec['latency_s']:.1f}s) "
                f"bellman={frec['cot_markers']['mentions_bellman']}",
                flush=True,
            )

    ARCH_DIAG_DIR.mkdir(parents=True, exist_ok=True)
    with FULL_RECORDS_PATH.open("w", encoding="utf-8") as fh:
        for frec in results:
            assert frec is not None
            fh.write(json.dumps(frec, ensure_ascii=False) + "\n")

    # Summarize per arm
    arms_summary: Dict[str, Any] = {}
    for arm_name, model_name, tier, _, arm_cells in arms_spec:
        arm_recs = [r for r in results if r is not None and r["arm"] == arm_name]
        by_cell: Dict[str, Any] = {}
        for cell in arm_cells:
            cid = cell[0]
            crecs = [r for r in arm_recs if r["cell_id"] == cid]
            dps = [r["dp"] for r in crecs if r["dp"] is not None]
            ths = [r["thoughts_tokens"] for r in crecs]
            by_cell[cid] = {
                "dps": dps,
                "mean_dp": round(statistics.mean(dps), 2) if dps else None,
                "ok_cnt": sum(1 for r in crecs if r["ok"]),
                "n": len(crecs),
                "mean_thoughts_tokens": round(statistics.mean(ths), 1) if ths else 0.0,
                "thoughts_list": ths,
                "finish_reasons": [r["finish_reason"] for r in crecs],
                "bellman_hits": sum(1 for r in crecs if r["cot_markers"]["mentions_bellman"]),
                "markup_4_3_hits": sum(1 for r in crecs if r["cot_markers"]["derives_4_3_markup"]),
            }

        f10_dps = [
            r["dp"]
            for r in arm_recs
            if r["cell_id"] in ("f1000_a0_g-005", "f1000_a+12_g-05") and r["dp"] is not None
        ]
        all_ths = [r["thoughts_tokens"] for r in arm_recs]
        arms_summary[arm_name] = {
            "model": model_name,
            "tier": tier,
            "n_calls": len(arm_recs),
            "n_ok": sum(1 for r in arm_recs if r["ok"]),
            "n_truncated": sum(1 for r in arm_recs if r["finish_reason"] == "length"),
            "mean_thoughts_tokens": round(statistics.mean(all_ths), 1) if all_ths else 0.0,
            "median_thoughts_tokens": round(statistics.median(all_ths), 1) if all_ths else 0.0,
            "f10_g005_mean_dp": round(statistics.mean(f10_dps), 2) if f10_dps else None,
            "total_bellman_mentions": sum(1 for r in arm_recs if r["cot_markers"]["mentions_bellman"]),
            "total_4_3_derivations": sum(1 for r in arm_recs if r["cot_markers"]["derives_4_3_markup"]),
            "cells": by_cell,
        }

    total_cost = round(sum(float(c.stats["est_cost_usd"]) for c in clients.values()), 4)
    summary = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "total_calls": len(jobs),
            "total_est_cost_usd": total_cost,
            "client_stats": {m: dict(c.stats) for m, c in clients.items()},
            "full_records_path": str(FULL_RECORDS_PATH),
        },
        "arms": arms_summary,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ ROUTE 2 FALSIFICATION SUMMARY ================", flush=True)
    for arm_name, info in arms_summary.items():
        print(
            f"\n[{arm_name}] ok={info['n_ok']}/{info['n_calls']} trunc={info['n_truncated']} | "
            f"avg_th={info['mean_thoughts_tokens']:.0f} (med {info['median_thoughts_tokens']:.0f}) | "
            f"f10_g-5%_mean={info['f10_g005_mean_dp']} | bellman={info['total_bellman_mentions']}/{info['n_calls']} | "
            f"4/3_derive={info['total_4_3_derivations']}/{info['n_calls']}",
            flush=True,
        )
        for cid, cinfo in info["cells"].items():
            print(
                f"    {cid:15s}: dps={cinfo['dps']} (mean={cinfo['mean_dp']}) | th={cinfo['thoughts_list']}",
                flush=True,
            )
    print(f"\nTotal cost: ${total_cost:.4f} | Elapsed: {summary['meta']['elapsed_s']}s", flush=True)
    print(f"Saved records -> {FULL_RECORDS_PATH}", flush=True)
    print(f"Saved summary -> {SUMMARY_PATH}", flush=True)


if __name__ == "__main__":
    main()
