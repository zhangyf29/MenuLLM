"""
MenuLLM — 口语化汇报体 x deepseek-v4-pro (LOW) x 双动作空间对照探针
====================================================================
严格不修改任何共享文件（不触碰 Gemini 线），并行对比两组 12 次独立调用（共 24 次）：
1. Arm 1 (`natural_free_low`):
   完全沿用 `probe_deepseek_natural_freeprice.py` 的口语化汇报体 + 自由美元报价，
   仅把思考强度从 HIGH 降为 LOW，检验能否消除 HIGH 档 2k vs 30k 双峰思考分裂与非单调倒挂。
2. Arm 2 (`natural_cat11_low`):
   完全同一套口语化汇报体底座，仅把动作空间改为商业自然步长 11 档分类选择
   `[-20, -15, -10, -5, -2, 0, +2, +5, +10, +15, +20]`，正面对比自由报价 vs 分类选择
   在单调性、不行动带、高通胀控制和涨跌非对称上的差异。

全量无损保存（含完整 thinking_message 与 raw_response）：
- 99_探索性实验与归档/03_诊断消融_思考深度与历史记忆/deepseek_natural_low_actionspace_full_records.jsonl
- 99_探索性实验与归档/03_诊断消融_思考深度与历史记忆/deepseek_natural_low_actionspace_summary.json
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
from typing import Any, Callable, Dict, List, Optional, Tuple

CODE_DIR = pathlib.Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from llm_client import CachedGeminiClient, LLMRequest
from probe_deepseek_natural_freeprice import (
    CELLS,
    MENU_COST_USD,
    _audit_cot_mode,
    build_natural_system_prompt,
    build_natural_user_prompt,
    make_freeprice_validator,
    make_snapshot,
)

ARCH_DIAG_DIR = (
    CODE_DIR.parent
    / "99_探索性实验与归档"
    / "03_诊断消融_思考深度与历史记忆"
)
FULL_RECORDS_PATH = ARCH_DIAG_DIR / "deepseek_natural_low_actionspace_full_records.jsonl"
SUMMARY_PATH = ARCH_DIAG_DIR / "deepseek_natural_low_actionspace_summary.json"
CACHE_NAME = "probe_natural_low_actionspace_deepseek-v4-pro"

NATURAL_CAT11_MENU: Tuple[int, ...] = (-20, -15, -10, -5, -2, 0, 2, 5, 10, 15, 20)


def build_natural_cat11_system_prompt(menu_cost_usd: float = MENU_COST_USD) -> str:
    """复用完全相同的口语化汇报体底座，仅将动作空间替换为商业自然 11 档分类选择。"""
    base_free = build_natural_system_prompt(menu_cost_usd)
    marker = "# Your monthly pricing call"
    prefix = base_free.split(marker, 1)[0]
    menu_str = ", ".join(f"{v:+d}" if v != 0 else "0" for v in NATURAL_CAT11_MENU)
    tail = f"""# Your monthly pricing call

We plan to run this business for the long haul, and you review our pricing every single month. Nothing locks our price in for a year, so you can always hold steady now and adjust in any future month if conditions call for it.

Each month, you pick one price adjustment from our 11 standard menu steps (in percent, relative to our current price):
[{menu_str}]
- Picking 0 keeps our current price unchanged ("adjust_price": 0) with no fee.
- Picking any non-zero percentage changes our price ("adjust_price": 1) and incurs the one-time ${menu_cost_usd:,.0f} rollout cost this month.

# Special condition for this month's call

For this decision, plan using the exact 12-month inflation outlook stated in your team's brief. Focus purely on whether to hold our current price or change it this month, and by how much from the 11 options.

# Output format (JSON only, no other text)

Return ONLY a single JSON object with these exact two keys:
{{
  "adjust_price": <0 or 1>,
  "price_change_pct": <exact integer from the 11 options above; must be 0 if adjust_price is 0 and non-zero if adjust_price is 1>
}}"""
    return prefix + tail


def build_natural_cat11_user_prompt(snap) -> str:
    up_free = build_natural_user_prompt(snap)
    p_cur = snap.current_price_usd
    old_fee = f"- Holding our price at ${p_cur:.2f} costs $0. Changing to any new price costs the usual ${snap.menu_cost_usd:,.0f} to roll out this month."
    new_fee = f"- Holding our price at ${p_cur:.2f} costs $0. Rolling out any change from the 11 standard options costs the usual ${snap.menu_cost_usd:,.0f} this month."
    assert old_fee in up_free
    out = up_free.replace(old_fee, new_fee, 1)

    old_q = f'What is your call for this month? Do we hold at ${p_cur:.2f} or set a new dollar price? Reply with ONLY the JSON object {{"adjust_price": ..., "new_price_usd": ...}}.'
    new_q = 'What is your call for this month? Do we hold our price or change it, and by how much from the 11 options? Reply with ONLY the JSON object {"adjust_price": ..., "price_change_pct": ...}.'
    assert old_q in out
    return out.replace(old_q, new_q, 1)


def validate_cat11_response(obj: Dict[str, Any]) -> bool:
    try:
        adj = int(obj["adjust_price"])
        dp = int(round(float(obj["price_change_pct"])))
        if adj not in (0, 1) or dp not in NATURAL_CAT11_MENU:
            return False
        if (adj == 0 and dp != 0) or (adj == 1 and dp == 0):
            return False
        return True
    except Exception:
        return False


def main() -> None:
    ap = argparse.ArgumentParser(description="DeepSeek natural briefing LOW-tier free vs cat11 comparison.")
    ap.add_argument("--model", type=str, default="deepseek-v4-pro")
    ap.add_argument("--tier", type=str, default="LOW", choices=["LOW", "MEDIUM", "HIGH"])
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    sys_free = build_natural_system_prompt(MENU_COST_USD)
    sys_cat11 = build_natural_cat11_system_prompt(MENU_COST_USD)

    jobs: List[Dict[str, Any]] = []
    for arm_name, action_mode, sys_p in (
        ("natural_free_low", "free_usd", sys_free),
        ("natural_cat11_low", "cat11_natural", sys_cat11),
    ):
        for cell in CELLS:
            snap = make_snapshot(cell)
            up = build_natural_user_prompt(snap) if action_mode == "free_usd" else build_natural_cat11_user_prompt(snap)
            for rep in range(args.reps):
                jobs.append({
                    "arm": arm_name,
                    "action_mode": action_mode,
                    "cell": cell,
                    "snap": snap,
                    "rep": rep,
                    "req": LLMRequest(
                        task_id=f"{arm_name}__{cell[0]}",
                        system_prompt=sys_p,
                        user_prompt=up,
                        rep_idx=rep,
                        thinking_level=args.tier,
                    ),
                })

    print(f"Prepared {len(jobs)} calls ({args.model}, {args.tier}, 2 arms x 6 cells x {args.reps} reps).", flush=True)
    if args.dry_run:
        print(f"sys_free len={len(sys_free)}, sys_cat11 len={len(sys_cat11)}")
        print("\n--- Sample cat11 user prompt (f1000_a0_g-005) ---")
        jb = next(j for j in jobs if j["arm"] == "natural_cat11_low" and j["cell"][0] == "f1000_a0_g-005")
        print(jb["req"].user_prompt)
        return

    client = CachedGeminiClient(
        model=args.model,
        cache_name=f"{CACHE_NAME}_{args.tier.lower()}",
        timeout=args.timeout,
        max_retries=2,
    )

    t0 = time.perf_counter()
    results: List[Optional[Dict[str, Any]]] = [None] * len(jobs)

    def _run_one(idx: int) -> Tuple[int, Dict[str, Any]]:
        jb = jobs[idx]
        snap = jb["snap"]
        p_cur = snap.current_price_usd
        amode = jb["action_mode"]
        val: Callable[[Dict[str, Any]], bool] = (
            make_freeprice_validator(p_cur) if amode == "free_usd" else validate_cat11_response
        )
        rec = client.query_one(jb["req"], validator=val)
        cell = jb["cell"]
        cot = rec.get("reasoning_text") or ""

        adj: Optional[int] = None
        p_new: Optional[float] = None
        dp_log_pct: Optional[float] = None
        dp_arith_pct: Optional[float] = None
        if rec.get("ok") and rec.get("parsed"):
            adj = int(rec["parsed"]["adjust_price"])
            if amode == "free_usd":
                p_new = float(rec["parsed"]["new_price_usd"])
                dp_log_pct = 0.0 if adj == 0 else round(100.0 * math.log(p_new / p_cur), 2)
                dp_arith_pct = 0.0 if adj == 0 else round(100.0 * (p_new / p_cur - 1.0), 2)
            else:
                dp_val = float(rec["parsed"]["price_change_pct"])
                dp_log_pct = round(dp_val, 2)
                p_new = round(p_cur * math.exp(dp_val / 100.0), 2)
                dp_arith_pct = 0.0 if adj == 0 else round(100.0 * (math.exp(dp_val / 100.0) - 1.0), 2)

        frec = {
            "arm": jb["arm"],
            "action_mode": amode,
            "model": args.model,
            "tier": args.tier,
            "cell_id": cell[0],
            "f12_pct": cell[1],
            "a_cur": cell[2],
            "gap_or_rp": cell[3],
            "is_mod_b": cell[4],
            "cost_wedge_pct": cell[5],
            "current_price_usd": round(p_cur, 2),
            "unit_cost_usd": round(snap.unit_mc_usd, 2),
            "re_ref_dp": cell[6],
            "gem_ref_dp": cell[7],
            "rep_idx": jb["rep"],
            "task_id": jb["req"].task_id,
            "cache_key": rec.get("cache_key", ""),
            "ok": bool(rec.get("ok")),
            "parsed": rec.get("parsed"),
            "adjust_price": adj,
            "new_price_usd": round(p_new, 2) if p_new is not None else None,
            "dp_log_pct": dp_log_pct,
            "dp_arith_pct": dp_arith_pct,
            "finish_reason": rec.get("finish_reason", ""),
            "error": rec.get("error", ""),
            "prompt_tokens": int(rec.get("prompt_tokens", 0)),
            "cached_tokens": int(rec.get("cached_tokens", 0)),
            "output_tokens": int(rec.get("output_tokens", 0)),
            "thoughts_tokens": int(rec.get("thoughts_tokens", 0)),
            "latency_s": float(rec.get("latency_s", 0.0)),
            "request_params": rec.get("request_params"),
            "cot_audit": _audit_cot_mode(cot),
            "system_prompt": jb["req"].system_prompt,
            "user_prompt": jb["req"].user_prompt,
            "thinking_message": cot,
            "raw_text": rec.get("raw_text", ""),
            "raw_response": rec.get("raw_response"),
            "timestamp": rec.get("timestamp", time.strftime("%Y-%m-%d %H:%M:%S")),
        }
        return idx, frec

    done = 0
    with ThreadPoolExecutor(max_workers=min(args.workers, len(jobs))) as pool:
        futs = [pool.submit(_run_one, i) for i in range(len(jobs))]
        for fut in as_completed(futs):
            idx, frec = fut.result()
            results[idx] = frec
            done += 1
            print(
                f"  [{done:2d}/{len(jobs)}] {frec['arm']:17s} {frec['cell_id']:15s} r{frec['rep_idx']} -> "
                f"ok={frec['ok']} dp={frec['dp_log_pct']}% (P=${frec['new_price_usd']}) "
                f"th={frec['thoughts_tokens']} fin={frec['finish_reason']} ({frec['latency_s']:.1f}s) "
                f"bell={frec['cot_audit']['mentions_bellman']} 4/3={frec['cot_audit']['derives_4_3_or_elasticity']}",
                flush=True,
            )

    ARCH_DIAG_DIR.mkdir(parents=True, exist_ok=True)
    with FULL_RECORDS_PATH.open("w", encoding="utf-8") as fh:
        for frec in results:
            assert frec is not None
            fh.write(json.dumps(frec, ensure_ascii=False) + "\n")

    arms_summary: Dict[str, Any] = {}
    for arm_name in ("natural_free_low", "natural_cat11_low"):
        arm_recs = [r for r in results if r is not None and r["arm"] == arm_name]
        by_cell: Dict[str, Any] = {}
        for cell in CELLS:
            cid = cell[0]
            crecs = [r for r in arm_recs if r["cell_id"] == cid]
            dps = [r["dp_log_pct"] for r in crecs if r["dp_log_pct"] is not None]
            pnews = [r["new_price_usd"] for r in crecs if r["new_price_usd"] is not None]
            ths = [r["thoughts_tokens"] for r in crecs]
            by_cell[cid] = {
                "current_price_usd": crecs[0]["current_price_usd"],
                "new_prices_usd": pnews,
                "dp_log_pcts": dps,
                "mean_dp_log_pct": round(statistics.mean(dps), 2) if dps else None,
                "ok_cnt": sum(1 for r in crecs if r["ok"]),
                "n": len(crecs),
                "thoughts_list": ths,
                "mean_thoughts_tokens": round(statistics.mean(ths), 1) if ths else 0.0,
            }
        all_ths = [r["thoughts_tokens"] for r in arm_recs]
        f10_dps = [
            r["dp_log_pct"]
            for r in arm_recs
            if r["cell_id"] in ("f1000_a0_g-005", "f1000_a+12_g-05") and r["dp_log_pct"] is not None
        ]
        arms_summary[arm_name] = {
            "n_calls": len(arm_recs),
            "n_ok": sum(1 for r in arm_recs if r["ok"]),
            "n_truncated": sum(1 for r in arm_recs if r["finish_reason"] == "length"),
            "mean_thoughts_tokens": round(statistics.mean(all_ths), 1) if all_ths else 0.0,
            "median_thoughts_tokens": round(statistics.median(all_ths), 1) if all_ths else 0.0,
            "max_thoughts_tokens": max(all_ths) if all_ths else 0,
            "f10_g005_mean_dp_log_pct": round(statistics.mean(f10_dps), 2) if f10_dps else None,
            "bellman_mentions": sum(1 for r in arm_recs if r["cot_audit"]["mentions_bellman"]),
            "derives_4_3_or_elasticity": sum(1 for r in arm_recs if r["cot_audit"]["derives_4_3_or_elasticity"]),
            "power_or_integral": sum(1 for r in arm_recs if r["cot_audit"]["uses_power_law_or_integral"]),
            "cells": by_cell,
        }

    summary = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": args.model,
            "tier": args.tier,
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "total_calls": len(jobs),
            "api_stats": dict(client.stats),
            "full_records_path": str(FULL_RECORDS_PATH),
        },
        "arms": arms_summary,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ LOW-TIER ACTION SPACE SUMMARY ================", flush=True)
    for arm_name, info in arms_summary.items():
        print(
            f"\n[{arm_name}] ok={info['n_ok']}/{info['n_calls']} trunc={info['n_truncated']} | "
            f"avg_th={info['mean_thoughts_tokens']:.0f} (med {info['median_thoughts_tokens']:.0f}, max {info['max_thoughts_tokens']}) | "
            f"f10_g-5%_mean={info['f10_g005_mean_dp_log_pct']}% | bell={info['bellman_mentions']}/{info['n_calls']} | "
            f"4/3={info['derives_4_3_or_elasticity']}/{info['n_calls']} | pow_int={info['power_or_integral']}/{info['n_calls']}",
            flush=True,
        )
        for cid, cinfo in info["cells"].items():
            print(
                f"    {cid:15s}: dp={cinfo['dp_log_pcts']} (mean={cinfo['mean_dp_log_pct']}%) | "
                f"P={cinfo['new_prices_usd']} | th={cinfo['thoughts_list']}",
                flush=True,
            )
    print(f"\nCost: ${client.stats['est_cost_usd']:.4f} | Elapsed: {summary['meta']['elapsed_s']}s", flush=True)
    print(f"Saved -> {FULL_RECORDS_PATH}", flush=True)
    print(f"Saved -> {SUMMARY_PATH}", flush=True)


if __name__ == "__main__":
    main()
