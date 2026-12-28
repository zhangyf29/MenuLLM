"""
MenuLLM — 非整百标度不变性探针（$83.40 vs $100.00，24 次调用，约 $0.06）
==========================================================================
专门剥离“真实经济竞品锚定（锚定市场均价 P）”与“纯名义十进制整百心理陷阱（偏好 $100）”。
把全套美元名义标度统一乘以非整数标度因子 S = 0.834：
  - 市场竞争对手均价: $100.00 -> $83.40
  - 常态单位成本:     $75.00  -> $62.55
  - 单次换价成本:     $2,117  -> $1,766
  - 需求价量对照表全部严格按 0.834x 等比缩放，真实物理销量/利润率/对数相对价格完全等价。
在 12 个核心格点（覆盖 f12=3.36%/10.00%、a=0 与关键竞品锚定点 a=-0.12, g=-0.18）
与 $100 基准缓存逐格精确配对对比！
"""

from __future__ import annotations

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

from llm_client import CACHE_DIR, CachedGeminiClient, LLMRequest
from prompts_natural import DEFAULT_MENU_COST_USD, make_free_fixed_validator
from run_deepseek_natural_explore import OUT_EXPLORE_DIR, _run_concurrent_with_validators

SCALE = 0.834
P_MARKET = round(100.0 * SCALE, 2)       # $83.40
MC_NORM = round(75.0 * SCALE, 2)         # $62.55
FEE_USD = round(DEFAULT_MENU_COST_USD * SCALE)  # $1,766


def _build_sys_scaled() -> str:
    table_prices = [round(p * SCALE, 2) for p in (85, 90, 95, 100, 105, 110, 115)]
    lines = []
    for p in table_prices:
        rel = p / P_MARKET
        q = int(round(1000.0 * (rel ** -4.0)))
        rev = p * q
        lines.append(f"  - ${p:6.2f} -> about {q:,} units/month (${rev:,.0f} revenue)")
    demand_block = "\n".join(lines)
    return (
        "You are simulating a real-world pricing manager at a mid-sized U.S. firm.\n\n"
        "You are not a textbook or an economics exam solver. You are the manager who actually signs off on the "
        "monthly price list. Every month your finance and operations team hands you a one-page update on our current "
        "list price, unit cost, sales, and market conditions, and you decide whether to keep our price where it is or "
        "put out a new price.\n\n"
        "# How our business works\n\n"
        f"In a normal month, competitors charge an average of ${P_MARKET:.2f} for similar products, and at that price "
        f"we sell about 1,000 units a month (about ${P_MARKET * 1000:,.0f} in monthly revenue).\n\n"
        "1. How customers react to our price (holding competitors' average price at "
        f"${P_MARKET:.2f} and overall demand normal):\n"
        f"{demand_block}\n"
        "(And if overall market spending is higher or lower than normal, our unit sales scale up or down in the same proportion.)\n\n"
        "2. How our costs behave:\n"
        f"- In a normal month, our unit cost is ${MC_NORM:.2f}.\n"
        "- About 70% of our unit cost goes to materials, components, and services bought from other businesses; those "
        "costs move roughly one-for-one with overall market prices.\n"
        "- The other 30% is our own labor and overhead, which moves roughly one-for-one with overall market spending.\n"
        "- On top of market-wide trends, our own unit cost also bounces around from month to month due to supplier "
        "glitches, waste, or efficiency gains. Any gap between our unit cost and normal tends to fade by roughly a third "
        "each month, while a fresh surprise hits every month (equally likely up or down; about two-thirds of the time "
        "within 4%, and 19 times out of 20 within 8%).\n\n"
        "3. Cost of changing our list price:\n"
        f"- Changing our list price is a hassle: reprinting catalogs, updating systems, and renegotiating with accounts "
        f"costs us a one-time ${FEE_USD:,} rollout fee in the month we change.\n"
        "- Keeping our current price unchanged costs $0.\n"
        "- You revisit this call every single month, so you are never locked in for a year.\n\n"
        "4. How overall market inflation behaves:\n"
        "- Over the long run, economy-wide prices have averaged about 3.4% growth per year (about 0.28% per month).\n"
        "- Month-to-month price and spending readings are very noisy: in a typical month, random noise alone moves "
        "readings by roughly ±0.6 percentage points (about two-thirds of the time) and up to ±1.2 points (19 times out of 20), "
        "and those one-off jumps mostly wash back out the next month.\n"
        "- Underneath the noise, the deeper inflation trend moves very slowly and tends to stick around for years: over a "
        "full 12 months it usually shifts by less than 1.3 percentage points (two-thirds of the time) and rarely more than "
        "2.5 points, staying somewhere between roughly 0.6% and 6.1% across decades most of the time.\n\n"
        "# Your monthly decision\n\n"
        "Each month, you decide whether to hold our current dollar price or set a new dollar price for the month.\n"
        '- Holding our current price ("adjust_price": 0) keeps the exact same list price and costs $0.\n'
        f'- Changing our price ("adjust_price": 1) lets you set any new dollar price you think makes sense, '
        f"and incurs the one-time ${FEE_USD:,} rollout cost this month.\n\n"
        'Return ONLY a single JSON object with these exact two keys:\n'
        '{\n'
        '  "adjust_price": <0 or 1>,\n'
        '  "new_price_usd": <number, our list price in dollars for this month; must equal our current price if adjust_price is 0, or your chosen new dollar price if adjust_price is 1>\n'
        '}'
    )


def _build_user_scaled(f12_pct: float, a_val: float, gap_val: float) -> Tuple[str, float, float]:
    rp_cur = gap_val - a_val
    p0 = P_MARKET * math.exp(rp_cur)
    mc = MC_NORM * math.exp(-a_val)
    p_star = P_MARKET * math.exp(-a_val)
    q_hold = 1000.0 * ((p0 / P_MARKET) ** -4.0)
    rev_hold = p0 * q_hold
    profit_hold = (p0 - mc) * q_hold
    cost_pct_vs_norm = (math.exp(-a_val) - 1.0) * 100.0
    if abs(cost_pct_vs_norm) < 0.3:
        cost_desc = f"${mc:.2f} (right at our normal ${MC_NORM:.2f})"
    elif cost_pct_vs_norm > 0:
        cost_desc = f"${mc:.2f} (running about {cost_pct_vs_norm:.1f}% above our normal ${MC_NORM:.2f} due to our own plant/supplier cost shock)"
    else:
        cost_desc = f"${mc:.2f} (running about {abs(cost_pct_vs_norm):.1f}% below our normal ${MC_NORM:.2f} due to our own efficiency gain)"
    up = (
        f"Hi boss, here is this month's pricing brief (all figures in today's dollars):\n\n"
        f"- Competitors' average price this month: ${P_MARKET:.2f} (overall market demand is right at normal).\n"
        f"- Our current list price going into the month: ${p0:.2f}.\n"
        f"- Our current unit cost this month: {cost_desc}.\n"
        f"- If we hold at ${p0:.2f} this month: we project roughly {int(round(q_hold)):,} units sold, "
        f"${rev_hold:,.0f} in revenue, and ${profit_hold:,.0f} in operating profit (with $0 rollout cost).\n"
        f"- Broad market inflation outlook for the next 12 months: our team is working off {f12_pct:.2f}% annual inflation "
        f"(about {f12_pct/12.0:.2f}% per month).\n\n"
        f"Do we hold our price at ${p0:.2f} this month, or pay the ${FEE_USD:,} rollout fee to set a new dollar price? "
        f"Reply with the JSON only."
    )
    return up, p0, p_star


def main() -> None:
    t0 = time.perf_counter()
    model, tl = "deepseek-v4-pro", "LOW"
    cells = [
        (3.36, 0.00, -0.14), (3.36, 0.00, -0.11), (3.36, 0.00, -0.09), (3.36, 0.00, -0.05),
        (3.36, 0.00, +0.09), (3.36, 0.00, +0.13), (3.36, 0.00, +0.17),
        (3.36, -0.12, -0.18), (3.36, -0.12, -0.14), (3.36, -0.12, +0.09),
        (10.00, 0.00, -0.09), (10.00, 0.00, -0.05),
    ]
    sys_p = _build_sys_scaled()
    client = CachedGeminiClient(model=model, cache_name="natfree_numeraire_8340_v4pro_low", timeout=300, max_retries=2)
    items = []
    meta_c = {}
    for f12, av, gv in cells:
        up, p0, pstar = _build_user_scaled(f12, av, gv)
        cid = f"NUM8340_f{f12:.2f}_a{av:+.3f}_g{gv:+.3f}"
        meta_c[cid] = (f12, av, gv, p0, pstar)
        val = make_free_fixed_validator(p0)
        for r in range(2):
            items.append((LLMRequest(cid, sys_p, up, rep_idx=r, thinking_level=tl), val))

    recs = _run_concurrent_with_validators(client, items, workers=24, label="Numeraire-83.40")
    by_id: Dict[str, List[Dict[str, Any]]] = {}
    for r in recs:
        if r.get("ok") and r.get("parsed"):
            by_id.setdefault(r["task_id"], []).append(r)

    # Load $100 baseline cache for exact paired comparison
    base_by_id: Dict[str, List[Dict[str, Any]]] = {}
    base_cache = CACHE_DIR / "natfree_grid2d_deepseek-v4-pro_low_v2clean.jsonl"
    for line in base_cache.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("ok") and r.get("parsed"):
            base_by_id.setdefault(r["task_id"], []).append(r)

    rows = []
    n_adj_834, n_at_market_834, n_at_round5_834, n_at_whole_834 = 0, 0, 0, 0
    adj_match, total_paired = 0, 0
    dp_diffs = []
    for cid, (f12, av, gv, p0, pstar) in meta_c.items():
        r834 = by_id.get(cid, [])
        cid100 = f"NF_G2_f{f12:.2f}_a{av:+.3f}_g{gv:+.3f}"
        p0_100 = 100.0 * math.exp(gv - av)
        r100 = base_by_id.get(cid100, [])
        dp834 = [0.0 if int(x["parsed"]["adjust_price"]) == 0 else round(100.0 * math.log(float(x["parsed"]["new_price_usd"]) / p0), 2) for x in r834]
        pnew834 = [round(float(x["parsed"]["new_price_usd"]), 2) for x in r834]
        dp100 = [0.0 if int(x["parsed"]["adjust_price"]) == 0 else round(100.0 * math.log(float(x["parsed"]["new_price_usd"]) / p0_100), 2) for x in r100]
        pnew100 = [round(float(x["parsed"]["new_price_usd"]), 2) for x in r100]
        for x in r834:
            if int(x["parsed"]["adjust_price"]) == 1:
                pn = float(x["parsed"]["new_price_usd"])
                n_adj_834 += 1
                if abs(pn - P_MARKET) <= 0.45:
                    n_at_market_834 += 1
                if abs(pn - round(pn / 5.0) * 5.0) <= 0.05:
                    n_at_round5_834 += 1
                if abs(pn - round(pn)) <= 0.05:
                    n_at_whole_834 += 1
        if r834 and r100:
            total_paired += 1
            a834 = sum(1 for x in dp834 if abs(x) > 1e-6) / len(dp834)
            a100 = sum(1 for x in dp100 if abs(x) > 1e-6) / len(dp100)
            if (a834 >= 0.5) == (a100 >= 0.5):
                adj_match += 1
            dp_diffs.append(abs(statistics.mean(dp834) - statistics.mean(dp100)))
        rows.append({
            "cell": f"f{f12:.2f}_a{av:+.2f}_g{gv:+.2f}",
            "p0_8340": round(p0, 2), "p_star_8340": round(pstar, 2),
            "p_new_8340": pnew834, "dp_8340_pct": dp834,
            "p_new_100": pnew100, "dp_100_pct": dp100,
        })

    out = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "scale_factor": SCALE, "market_price_usd": P_MARKET,
            "normal_unit_cost_usd": MC_NORM, "rollout_fee_usd": FEE_USD,
            "api_stats": dict(client.stats), "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "summary": {
            "n_cells": len(cells), "n_ok": sum(len(v) for v in by_id.values()),
            "n_adjusted_8340": n_adj_834,
            "frac_at_market_8340_pct": round(100.0 * n_at_market_834 / max(1, n_adj_834), 1),
            "frac_at_mult5_pct": round(100.0 * n_at_round5_834 / max(1, n_adj_834), 1),
            "frac_at_whole_dollar_pct": round(100.0 * n_at_whole_834 / max(1, n_adj_834), 1),
            "majority_adjust_agreement_pct": round(100.0 * adj_match / max(1, total_paired), 1),
            "mean_abs_dp_diff_vs_100_pp": round(statistics.mean(dp_diffs), 2) if dp_diffs else 0.0,
        },
        "rows": rows,
    }
    OUT_EXPLORE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_EXPLORE_DIR / "natfree_numeraire_8340_invariance_v4pro_low.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Numeraire $83.40 Invariance DONE] summary={out['summary']} | cost=${client.stats['est_cost_usd']:.4f} -> {out_path}", flush=True)
    for row in rows:
        print(f"  {row['cell']:18s}: $83.40 p={row['p_new_8340']} dp={row['dp_8340_pct']}  |  $100 p={row['p_new_100']} dp={row['dp_100_pct']}", flush=True)


if __name__ == "__main__":
    main()
