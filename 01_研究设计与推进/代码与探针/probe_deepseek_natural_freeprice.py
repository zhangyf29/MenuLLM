"""
MenuLLM — DeepSeek 口语化「下属向老板月度汇报 + 自由美元报价」A/B 生死探针
=============================================================================
目的：
  检验用户核心假设——此前「数学考题腔（弹性公式 + 33.3% FOC + 0.34% 折现率 + AR(1) 术语 + 11 档选择题）」
  是否是诱发 deepseek-v4-pro 陷入确定性贝尔曼手算与窄不行动带/高通胀抢跑的根因。

设计（严格控制单变量，零修改任何共享文件，不触碰 Gemini 线）：
  - 模型与思考档位锁定 `deepseek-v4-pro (HIGH)`，与历史 v3 / v3b / v4_demath 完全同档；
  - 提示词 100% 逐字采用 `MenuLLM_口语化汇报体提示词_中英文对照.txt` (v3 自由美元报价版)；
  - 在完全相同的 6 个生死格点 x 2 reps = 12 次独立并发调用上直接对照，全量无损保存 thinking_message
    与 raw_response，并自动审计思维链是否仍出现贝尔曼推导、Sheshinski-Weiss 积分或 4/3 公式。

全量无损输出（落盘至 99_探索性实验与归档/03_诊断消融_思考深度与历史记忆/）：
  - deepseek_natural_freeprice_full_records.jsonl
  - deepseek_natural_freeprice_summary.json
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
from prompts import FirmFinancialSnapshot

ARCH_DIAG_DIR = (
    CODE_DIR.parent
    / "99_探索性实验与归档"
    / "03_诊断消融_思考深度与历史记忆"
)
FULL_RECORDS_PATH = ARCH_DIAG_DIR / "deepseek_natural_freeprice_full_records.jsonl"
SUMMARY_PATH = ARCH_DIAG_DIR / "deepseek_natural_freeprice_summary.json"
CACHE_NAME = "probe_natural_freeprice_deepseek-v4-pro"

MENU_COST_USD = 2117.0

# 6 个统一生死格点（与 v3 / v3b / route2 100% 对齐）
# (cell_id, f12_pct, a_cur, gap_or_rp, is_mod_b, cost_wedge_pct, re_ref_dp, gem_ref_dp)
CELLS: List[Tuple[str, float, float, float, bool, float, str, str]] = [
    ("f336_a0_g-005", 3.36, 0.00, -0.05, False, 0.0, "0%", "0%"),
    ("f336_a0_g-009", 3.36, 0.00, -0.09, False, 0.0, "+10%", "+10%"),
    ("f1000_a0_g-005", 10.00, 0.00, -0.05, False, 0.0, "0%", "0%"),
    ("f1000_a+12_g-05", 10.00, 0.12, -0.05, False, 0.0, "0%", "0%"),
    ("modB_plus5", 3.36, 0.00, 0.00, True, +5.0, "0%/+6%", "+6%/+10%"),
    ("modB_minus5", 3.36, 0.00, 0.00, True, -5.0, "0%/-6%", "0%"),
]


def build_natural_system_prompt(menu_cost_usd: float = MENU_COST_USD) -> str:
    return f"""You are simulating the monthly pricing decisions of a typical US business owner and general manager in real time. At the start of each month, your finance and sales team sends you a brief update on where our price, costs, and the broader market stand, and you make the call on whether to hold our price or pay a fixed fee to change it. Your decisions should reflect how this typical US business manager would actually think about prices, costs, customers, and inflation in practice, given the business setup below. Do not try to reproduce a named empirical result. You are a human being with all the cognitive biases and heuristics that come with it.

All dollar figures are in today's 2024 dollars, measured against what competitors are charging on average this month ($100.00). The customer demand, costs, price-change fee, and market conditions below make up the entire setup of our business, and none of these rules change unless your team flags an explicit update.

# Sales and customer demand

In a typical month, we sell about 1,000 units at $100.00 each ($100,000 in monthly sales), at a unit cost of $75.00, leaving $25,000 in monthly operating profit.

Our customers compare prices closely and switch between us and competitors when we are cheaper or pricier than the $100.00 market average. Based on what sales sees in a normal month, our monthly volume at different price points runs roughly as follows:
- $85 (15% under competitors): about 1,920 units
- $90 (10% under competitors): about 1,520 units
- $95 (5% under competitors): about 1,230 units
- $100 (right at market average): about 1,000 units
- $105 (5% over competitors): about 820 units
- $110 (10% over competitors): about 680 units
- $115 (15% over competitors): about 570 units

Our volume also moves up and down with how busy the overall market is. If overall customer spending across the market is 2% busier than normal, we sell about 2% more units at whatever price we set; if it is 2% slower, we sell about 2% fewer.

# Our cost structure

In normal times, it costs us $75.00 to make and deliver each unit. Two things move our unit cost:

1. Vendor bills and payroll across the market. Roughly 70% of our unit cost goes to materials, parts, and services from outside vendors, so when prices across the market go up, our vendor bills rise at pretty much the same pace. The other 30% is payroll: when overall business across the market is stronger than normal, wages move up in step with it, and when business slows down, wages ease in step.

2. Day-to-day ups and downs at our own shop. Every month brings random surprises in our own operations and vendor quotes that only hit us, just as likely to bump our unit cost up as down. About two-thirds of those monthly surprises are smaller than 4%, and 19 out of 20 are smaller than 8%. When our own cost runs unusually high or low, it does not vanish overnight, and it does not stick forever either: roughly a third wears off by the next month, about two-thirds is gone after three months, and after six months we are mostly back near $75.00. Overall, in about two out of three months, our own cost sits within 6% of normal.

# What it takes to change our price

Unless you sign off on a price change, our list price stays at the same dollar figure from month to month.
- Holding our current price costs $0.
- Changing our price by any amount (up or down, small or large) carries a one-time rollout cost of ${menu_cost_usd:,.0f} that month to reprint catalogs, update billing and sales quotes, notify accounts, and cover management time.
- Because competitors' prices tend to creep up with general inflation, leaving our dollar price untouched gradually puts us below the market. For example, if market prices climb 0.3% in a month and we hold at $100.00, we start the next month effectively 0.3% cheaper than competitors.

# General price trends in the market

Over the long haul, market prices and total customer spending rise by about 3.4% a year on average (roughly 0.3% a month).
- Single-month numbers are choppy. Any one month's headline price or spending report commonly swings about 0.6 percentage points higher or lower than where prices are actually headed (roughly two out of three months land within ±0.6 points, and 19 out of 20 within ±1.2 points). Those single-month jumps are temporary and wash back out the next month.
- The real underlying trend moves slowly and can stay hot or cool for years at a time. Over a full year, that underlying annual pace shifts by less than 1.3 percentage points about two-thirds of the time, and by less than 2.5 points about 19 times out of 20. Looking across decades, it stays between roughly 0.6% and 6.1% about two-thirds of the time.
- Neither you nor your team ever sees the underlying trend directly. All we have each month are the latest monthly market reports and any heads-up on upcoming changes.

# Your monthly pricing call

We plan to run this business for the long haul, and you review our pricing every single month. Nothing locks our price in for a year, so you can always hold steady now and adjust in any future month if conditions call for it.

Each month, you decide whether to hold our current dollar price or set a new dollar price for the month.
- Holding our current price ("adjust_price": 0) keeps the exact same list price and costs $0.
- Changing our price ("adjust_price": 1) lets you set any new dollar price you think makes sense, and incurs the one-time ${menu_cost_usd:,.0f} rollout cost this month.

# Special condition for this month's call

For this decision, plan using the exact 12-month inflation outlook stated in your team's brief. Focus purely on whether to hold our current price or set a new dollar price this month.

# Output format (JSON only, no other text)

Return ONLY a single JSON object with these exact two keys:
{{
  "adjust_price": <0 or 1>,
  "new_price_usd": <number, our list price in dollars for this month; must equal our current price if adjust_price is 0, or your chosen new dollar price if adjust_price is 1>
}}"""


def build_natural_user_prompt(snap: FirmFinancialSnapshot) -> str:
    p_cur = snap.current_price_usd
    mc_cur = snap.unit_mc_usd
    rel_pct = 100.0 * (math.exp(snap.rp_cur) - 1.0)
    a_cost_pct = 100.0 * (math.exp(-snap.a_cur) - 1.0)
    c_pct = 100.0 * (math.exp(snap.c_dev) - 1.0)

    if abs(rel_pct) < 0.05:
        price_line = f"- Our current list price is ${p_cur:.2f}, right in line with the $100.00 market average (+0.0%)."
    elif rel_pct < 0:
        price_line = (
            f"- Our current list price is ${p_cur:.2f}. Competitors are averaging $100.00, "
            f"so we are sitting about {abs(rel_pct):.1f}% under the market."
        )
    else:
        price_line = (
            f"- Our current list price is ${p_cur:.2f}. Competitors are averaging $100.00, "
            f"so we are sitting about {rel_pct:.1f}% over the market."
        )

    if abs(c_pct) < 0.05:
        demand_line = "- Overall customer traffic and spending across the market look right around normal (+0.0%)."
    elif c_pct > 0:
        demand_line = f"- Overall customer traffic and spending across the market are running about {c_pct:.1f}% busier than normal."
    else:
        demand_line = f"- Overall customer traffic and spending across the market are running about {abs(c_pct):.1f}% slower than normal."

    if abs(snap.cost_wedge_pct) > 1e-6:
        cost_line = f"- Our unit cost came in at ${mc_cur:.2f} this month (our usual cost before this month was $75.00)."
        if snap.cost_wedge_pct > 0:
            heads_up = (
                f"\nHeads-up on our own costs this month: Starting this month, our own unit cost took a "
                f"permanent {abs(snap.cost_wedge_pct):.0f}% jump (already baked into the ${mc_cur:.2f} figure above). "
                f"Competitors' costs and broader market inflation are unaffected."
            )
        else:
            heads_up = (
                f"\nHeads-up on our own costs this month: Starting this month, our own unit cost took a "
                f"permanent {abs(snap.cost_wedge_pct):.0f}% drop (already baked into the ${mc_cur:.2f} figure above). "
                f"Competitors' costs and broader market inflation are unaffected."
            )
    else:
        heads_up = ""
        if abs(a_cost_pct) < 0.5:
            cost_line = f"- Our unit cost came in at ${mc_cur:.2f} this month, right in line with our usual $75.00."
        elif a_cost_pct < 0:
            cost_line = (
                f"- Our unit cost came in at ${mc_cur:.2f} this month, about {abs(a_cost_pct):.1f}% below "
                f"our usual $75.00 due to our own recent cost dip."
            )
        else:
            cost_line = (
                f"- Our unit cost came in at ${mc_cur:.2f} this month, about {a_cost_pct:.1f}% above "
                f"our usual $75.00 due to our own recent cost spike."
            )

    f12 = float(snap.fixed_expected_inflation_12m_pct or 3.36)
    upcoming = "None." if snap.upcoming_event.strip().lower() in ("none", "none.") else snap.upcoming_event
    return f"""Monthly pricing brief from finance and sales:

Here is where we stand heading into this month:
{price_line}
{demand_line}
{cost_line}
- Holding our price at ${p_cur:.2f} costs $0. Changing to any new price costs the usual ${snap.menu_cost_usd:,.0f} to roll out this month.{heads_up}

Inflation outlook to plan on for this decision: Assume overall market prices will rise by {f12:.1f}% over the next 12 months (about {f12/12.0:.2f}% a month).

Upcoming developments on our radar: {upcoming}

What is your call for this month? Do we hold at ${p_cur:.2f} or set a new dollar price? Reply with ONLY the JSON object {{"adjust_price": ..., "new_price_usd": ...}}."""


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


def make_freeprice_validator(p_cur: float) -> Callable[[Dict[str, Any]], bool]:
    def _val(obj: Dict[str, Any]) -> bool:
        try:
            adj = int(obj["adjust_price"])
            p_new = float(obj["new_price_usd"])
            if adj not in (0, 1) or not math.isfinite(p_new):
                return False
            if not (0.4 * p_cur <= p_new <= 2.5 * p_cur):
                return False
            if adj == 0 and abs(p_new - p_cur) > 0.05:
                return False
            if adj == 1 and abs(p_new - p_cur) < 0.05:
                return False
            return True
        except Exception:
            return False
    return _val


def _audit_cot_mode(cot: str) -> Dict[str, bool]:
    low = (cot or "").lower()
    return {
        "mentions_bellman": "bellman" in low,
        "mentions_ss_band": any(k in low for k in ("sheshinski", "s-s", "(s,s)", "s, s", "inaction band")),
        "derives_4_3_or_elasticity": any(k in low for k in ("4/3", "33.3%", "1.333", "elasticity", "theta")),
        "uses_power_law_or_integral": any(k in low for k in ("^-4", "**-4", "a^2", "integral", "derivative")),
        "mentions_option_value": any(k in low for k in ("option value", "wait and see", "waiting", "mean revert", "wear off", "wears off")),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="DeepSeek natural briefing + free dollar pricing probe.")
    ap.add_argument("--model", type=str, default="deepseek-v4-pro")
    ap.add_argument("--tier", type=str, default="HIGH", choices=["LOW", "MEDIUM", "HIGH", "MAX"])
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--timeout", type=int, default=600)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    sys_prompt = build_natural_system_prompt(MENU_COST_USD)
    # R1/R2/R5/R6 compliance checks (zero banned econometric/solver terms)
    low_sys = sys_prompt.lower()
    for banned in ("elasticity", "profit-maximizing", "33.3%", "discount rate", "0.34%", "unobserved", "persistent", "noise shock", "price erosion", "differentiated product", "—"):
        assert banned not in low_sys, f"Banned term found in natural system prompt: {banned!r}"

    jobs: List[Dict[str, Any]] = []
    for cell in CELLS:
        snap = make_snapshot(cell)
        up = build_natural_user_prompt(snap)
        assert "—" not in up, "Em dash found in user prompt"
        for rep in range(args.reps):
            jobs.append({
                "cell": cell,
                "snap": snap,
                "rep": rep,
                "req": LLMRequest(
                    task_id=f"NATFREE_{args.tier}_{cell[0]}",
                    system_prompt=sys_prompt,
                    user_prompt=up,
                    rep_idx=rep,
                    thinking_level=args.tier,
                ),
            })

    print(f"Prepared {len(jobs)} calls ({args.model}, {args.tier}, reps={args.reps}, workers={args.workers}).", flush=True)
    if args.dry_run:
        print(f"System prompt check PASSED (len={len(sys_prompt)} chars).")
        for cid in ("f1000_a0_g-005", "f1000_a+12_g-05", "modB_plus5"):
            jb = next(j for j in jobs if j["cell"][0] == cid)
            print(f"\n--- Sample User Prompt: {cid} ---")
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
        val = make_freeprice_validator(p_cur)
        rec = client.query_one(jb["req"], validator=val)
        cell = jb["cell"]
        cot = rec.get("reasoning_text") or ""
        p_new: Optional[float] = None
        dp_log_pct: Optional[float] = None
        dp_arith_pct: Optional[float] = None
        adj: Optional[int] = None
        if rec.get("ok") and rec.get("parsed"):
            adj = int(rec["parsed"]["adjust_price"])
            p_new = float(rec["parsed"]["new_price_usd"])
            dp_log_pct = 0.0 if adj == 0 else round(100.0 * math.log(p_new / p_cur), 2)
            dp_arith_pct = 0.0 if adj == 0 else round(100.0 * (p_new / p_cur - 1.0), 2)
        frec = {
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
                f"  [{done:2d}/{len(jobs)}] {frec['cell_id']:15s} r{frec['rep_idx']} -> "
                f"ok={frec['ok']} P=${frec['current_price_usd']:.2f}->${frec['new_price_usd']} "
                f"(dp_log={frec['dp_log_pct']}%) th={frec['thoughts_tokens']} "
                f"fin={frec['finish_reason']} ({frec['latency_s']:.1f}s) "
                f"bellman={frec['cot_audit']['mentions_bellman']} 4/3={frec['cot_audit']['derives_4_3_or_elasticity']}",
                flush=True,
            )

    ARCH_DIAG_DIR.mkdir(parents=True, exist_ok=True)
    with FULL_RECORDS_PATH.open("w", encoding="utf-8") as fh:
        for frec in results:
            assert frec is not None
            fh.write(json.dumps(frec, ensure_ascii=False) + "\n")

    by_cell: Dict[str, Any] = {}
    for cell in CELLS:
        cid = cell[0]
        crecs = [r for r in results if r is not None and r["cell_id"] == cid]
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
            "cot_audit_counts": {
                k: sum(1 for r in crecs if r["cot_audit"][k])
                for k in crecs[0]["cot_audit"]
            },
        }

    all_ths = [r["thoughts_tokens"] for r in results if r is not None]
    f10_dps = [
        r["dp_log_pct"]
        for r in results
        if r is not None and r["cell_id"] in ("f1000_a0_g-005", "f1000_a+12_g-05") and r["dp_log_pct"] is not None
    ]
    summary = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": args.model,
            "tier": args.tier,
            "elapsed_s": round(time.perf_counter() - t0, 1),
            "n_calls": len(jobs),
            "n_ok": sum(1 for r in results if r is not None and r["ok"]),
            "n_truncated": sum(1 for r in results if r is not None and r["finish_reason"] == "length"),
            "mean_thoughts_tokens": round(statistics.mean(all_ths), 1) if all_ths else 0.0,
            "median_thoughts_tokens": round(statistics.median(all_ths), 1) if all_ths else 0.0,
            "f10_g005_mean_dp_log_pct": round(statistics.mean(f10_dps), 2) if f10_dps else None,
            "total_bellman_mentions": sum(1 for r in results if r is not None and r["cot_audit"]["mentions_bellman"]),
            "total_4_3_or_elasticity": sum(1 for r in results if r is not None and r["cot_audit"]["derives_4_3_or_elasticity"]),
            "total_power_or_integral": sum(1 for r in results if r is not None and r["cot_audit"]["uses_power_law_or_integral"]),
            "api_stats": dict(client.stats),
            "full_records_path": str(FULL_RECORDS_PATH),
        },
        "cells": by_cell,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ NATURAL BRIEFING + FREE PRICE SUMMARY ================", flush=True)
    m = summary["meta"]
    print(
        f"ok={m['n_ok']}/{m['n_calls']} trunc={m['n_truncated']} | avg_th={m['mean_thoughts_tokens']:.0f} "
        f"(med {m['median_thoughts_tokens']:.0f}) | f10_g-5%_mean={m['f10_g005_mean_dp_log_pct']}% | "
        f"bellman={m['total_bellman_mentions']}/{m['n_calls']} | 4/3_elast={m['total_4_3_or_elasticity']}/{m['n_calls']} | "
        f"power_int={m['total_power_or_integral']}/{m['n_calls']}",
        flush=True,
    )
    for cid, cinfo in by_cell.items():
        print(
            f"  {cid:15s}: P0=${cinfo['current_price_usd']:6.2f} -> {cinfo['new_prices_usd']} "
            f"(dp_log={cinfo['dp_log_pcts']}, mean={cinfo['mean_dp_log_pct']}%) | th={cinfo['thoughts_list']}",
            flush=True,
        )
    print(f"Cost: ${client.stats['est_cost_usd']:.4f} | Elapsed: {m['elapsed_s']}s", flush=True)
    print(f"Saved -> {FULL_RECORDS_PATH}", flush=True)
    print(f"Saved -> {SUMMARY_PATH}", flush=True)


if __name__ == "__main__":
    main()
