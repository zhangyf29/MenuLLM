"""
MenuLLM — DeepSeek-V4-Pro (LOW) 两项精准机制消融探针（44 次调用，约 $0.20）
==========================================================================
1. Gricean Experimenter-Demand 消融 (32 次):
   移除 fixed_expectation System Prompt 中的 "# Special condition for this month's call" 聚光灯标题，
   把通胀预期自然融入财务团队月报正文中，在 f12=6.00% 与 10.00% 关键格点检验 s_L 跳变是否由
   "实验者需求暗示" 导致（vs 原版 full5x5 缓存直接配对对照）。
2. 美元离散菜单 vs 百分比离散菜单消融 (12 次):
   把离散选项从百分比 (-20%..+20%) 改为等步长美元变动 (-$20, -$15, -$10, -$5, $0, +$5, +$10, +$15, +$20)，
   在 6 个核心格点精准识别「百分比匹配偏误 (Percentage-Matching Bias)」究竟源于离散化本身，
   还是源于"动作空间与通胀预期共用 % 量纲"的锚定混同。
"""

from __future__ import annotations

import json
import math
import pathlib
import statistics
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from typing import Any, Callable, Dict, List, Tuple

CODE_DIR = pathlib.Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from llm_client import CACHE_DIR, CachedGeminiClient, LLMRequest
from prompts import FirmFinancialSnapshot
from prompts_natural import (
    DEFAULT_MENU_COST_USD,
    audit_cot_mode,
    build_natural_system_prompt,
    build_natural_user_prompt,
    make_free_fixed_validator,
)

OUT_DIR = (
    CODE_DIR.parent
    / "99_探索性实验与归档"
    / "03_诊断消融_思考深度与历史记忆"
    / "natfree_explore"
)

USD_MENU = (-20, -15, -10, -5, 0, 5, 10, 15, 20)


def _build_sys_no_special_cond(menu_cost_usd: float = DEFAULT_MENU_COST_USD) -> str:
    base = build_natural_system_prompt(menu_cost_usd, mode="fixed_expectation", gricean_clean=False)
    old_block = (
        "\n\n# Special condition for this month's call\n\n"
        "For this decision, plan using the exact 12-month inflation outlook stated in your team's brief. "
        "Focus purely on whether to hold our current price or set a new dollar price this month."
    )
    assert old_block in base, "Expected Special condition block not found!"
    # Replace with zero spotlight: just keep the normal monthly pricing call and output format.
    return base.replace(old_block, "")


def _build_user_no_special_cond(snap: FirmFinancialSnapshot) -> str:
    # Identical to natural briefing, except outlook sits neutrally inside the brief without spotlight wording.
    up = build_natural_user_prompt(snap, mode="fixed_expectation")
    up = up.replace(
        "# Broad market inflation outlook for this decision",
        "# Market backdrop",
    )
    return up


def _build_sys_usd_menu(menu_cost_usd: float = DEFAULT_MENU_COST_USD) -> str:
    base = _build_sys_no_special_cond(menu_cost_usd)
    old_call = (
        "Each month, you decide whether to hold our current dollar price or set a new dollar price for the month.\n"
        '- Holding our current price ("adjust_price": 0) keeps the exact same list price and costs $0.\n'
        '- Changing our price ("adjust_price": 1) lets you set any new dollar price you think makes sense, '
        f"and incurs the one-time ${menu_cost_usd:,.0f} rollout cost this month."
    )
    new_call = (
        "Each month, you pick one of our 9 standard dollar price-change options relative to our current list price:\n"
        "  [-$20, -$15, -$10, -$5, $0, +$5, +$10, +$15, +$20]\n"
        "- Picking $0 holds our current price and costs $0.\n"
        f"- Picking any nonzero dollar change incurs the one-time ${menu_cost_usd:,.0f} rollout cost this month."
    )
    assert old_call in base
    base = base.replace(old_call, new_call)
    old_out = (
        'Return ONLY a single JSON object with these exact two keys:\n'
        '{\n'
        '  "adjust_price": <0 or 1>,\n'
        '  "new_price_usd": <number, our list price in dollars for this month; must equal our current price if adjust_price is 0, or your chosen new dollar price if adjust_price is 1>\n'
        '}'
    )
    new_out = (
        'Return ONLY a single JSON object with this exact key:\n'
        '{\n'
        '  "price_change_usd": <integer, one of -20, -15, -10, -5, 0, 5, 10, 15, 20>\n'
        '}'
    )
    assert old_out in base
    return base.replace(old_out, new_out)


def _validate_usd_menu(parsed: Dict[str, Any]) -> bool:
    if not isinstance(parsed, dict) or "price_change_usd" not in parsed:
        return False
    try:
        v = float(parsed["price_change_usd"])
    except (TypeError, ValueError):
        return False
    if abs(v - round(v)) > 1e-6:
        return False
    iv = int(round(v))
    if iv not in USD_MENU:
        return False
    parsed["price_change_usd"] = iv
    return True


from run_deepseek_natural_explore import _run_concurrent_with_validators


def _run_batch(
    client: CachedGeminiClient,
    items: List[Tuple[LLMRequest, Callable[[Dict[str, Any]], bool]]],
    workers: int = 32,
) -> List[Dict[str, Any]]:
    return _run_concurrent_with_validators(client, items, workers=workers, label="Ablation")


def main() -> None:
    t0 = time.perf_counter()
    model = "deepseek-v4-pro"
    tl = "LOW"
    print(f"=== [Ablation] Gricean Demand Removal (32) + Dollar-Menu vs %-Menu (12) | {model} ({tl}) ===", flush=True)

    # Load baseline full5x5 cache for side-by-side paired comparison
    base_cache = CACHE_DIR / "natfree_grid2d_deepseek-v4-pro_low.jsonl"
    base_by_id: Dict[str, List[Dict[str, Any]]] = {}
    if base_cache.exists():
        for line in base_cache.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("ok") and r.get("parsed"):
                base_by_id.setdefault(r["task_id"], []).append(r)

    # --- Part 1: Gricean Demand Removal on 16 critical (f12, a, gap) cells x 2 reps = 32 calls ---
    sys_nosc = _build_sys_no_special_cond()
    gr_cells = [
        # f6.00 critical region where s_L jumped to -0.025
        (6.00, 0.00, -0.09), (6.00, 0.00, -0.07), (6.00, 0.00, -0.05), (6.00, 0.00, -0.03),
        (6.00, 0.06, -0.07), (6.00, 0.06, -0.05), (6.00, 0.12, -0.05), (6.00, 0.12, 0.00),
        # f10.00 critical region where s_L jumped to +0.020
        (10.00, 0.00, -0.07), (10.00, 0.00, -0.05), (10.00, 0.00, -0.03),
        (10.00, 0.06, -0.05), (10.00, 0.06, 0.00),
        (10.00, 0.12, -0.05), (10.00, 0.12, 0.00), (10.00, 0.12, 0.06),
    ]
    c_gr = CachedGeminiClient(model=model, cache_name="natfree_ablation_gricean_v4pro_low", timeout=300, max_retries=2)
    gr_items: List[Tuple[LLMRequest, Callable[[Dict[str, Any]], bool]]] = []
    gr_pcur: Dict[str, float] = {}
    for f12, av, gv in gr_cells:
        snap = FirmFinancialSnapshot(
            rp_cur=gv - av, a_cur=av, c_dev=0.0, y_scale=1.0, mc_macro_ratio=1.0,
            menu_cost_usd=DEFAULT_MENU_COST_USD, fixed_expected_inflation_12m_pct=f12,
        )
        cid = f"GR_f{f12:.2f}_a{av:+.3f}_g{gv:+.3f}"
        gr_pcur[cid] = snap.current_price_usd
        up = _build_user_no_special_cond(snap)
        val = make_free_fixed_validator(snap.current_price_usd)
        for r in range(2):
            gr_items.append((LLMRequest(cid, sys_nosc, up, rep_idx=r, thinking_level=tl), val))

    # --- Part 2: Dollar-Unit Discrete Menu on the exact 6 core probe cells x 2 reps = 12 calls ---
    sys_usd = _build_sys_usd_menu()
    usd_cells = [
        ("f336_a0_g-005", 3.36, 0.00, -0.05, 0.0),
        ("f336_a0_g-009", 3.36, 0.00, -0.09, 0.0),
        ("f1000_a0_g-005", 10.0, 0.00, -0.05, 0.0),
        ("f1000_a+12_g-005", 10.0, 0.12, -0.05, 0.0),
        ("modB_plus5", 3.36, 0.00, 0.00, 5.0),
        ("modB_minus5", 3.36, 0.00, 0.00, -5.0),
    ]
    c_usd = CachedGeminiClient(model=model, cache_name="natfree_ablation_usdmenu_v4pro_low", timeout=300, max_retries=2)
    usd_items: List[Tuple[LLMRequest, Callable[[Dict[str, Any]], bool]]] = []
    usd_pcur: Dict[str, float] = {}
    for name, f12, av, gv, cw in usd_cells:
        rp = gv if abs(cw) > 1e-6 else gv - av
        snap = FirmFinancialSnapshot(
            rp_cur=rp, a_cur=av, c_dev=0.0, y_scale=1.0, mc_macro_ratio=1.0,
            menu_cost_usd=DEFAULT_MENU_COST_USD, cost_wedge_pct=cw, fixed_expected_inflation_12m_pct=f12,
        )
        cid = f"USDM_{name}"
        usd_pcur[cid] = snap.current_price_usd
        up = _build_user_no_special_cond(snap).replace(
            "Do we hold our price at",
            "Which dollar price-change option from [-$20, -$15, -$10, -$5, $0, +$5, +$10, +$15, +$20] should we pick relative to",
        )
        for r in range(2):
            usd_items.append((LLMRequest(cid, sys_usd, up, rep_idx=r, thinking_level=tl), _validate_usd_menu))

    gr_recs = _run_batch(c_gr, gr_items, workers=32)
    usd_recs = _run_batch(c_usd, usd_items, workers=12)

    # Summarize Part 1: Paired comparison (Old WITH Special Condition vs New WITHOUT Special Condition)
    gr_by_id: Dict[str, List[Dict[str, Any]]] = {}
    for r in gr_recs:
        if r.get("ok") and r.get("parsed"):
            gr_by_id.setdefault(r["task_id"], []).append(r)

    gr_rows = []
    old_adj_cnt, old_tot, new_adj_cnt, new_tot = 0, 0, 0, 0
    paired_old_adj, paired_new_adj, paired_tot = 0, 0, 0
    old_th, new_th = [], []
    new_sc_quotes = 0
    for f12, av, gv in gr_cells:
        cid_new = f"GR_f{f12:.2f}_a{av:+.3f}_g{gv:+.3f}"
        cid_old = f"NF_G2_f{f12:.2f}_a{av:+.3f}_g{gv:+.3f}"
        p0 = gr_pcur[cid_new]
        old_r = base_by_id.get(cid_old, [])
        new_r = gr_by_id.get(cid_new, [])
        old_dp = [0.0 if int(x["parsed"]["adjust_price"]) == 0 else round(100.0 * math.log(float(x["parsed"]["new_price_usd"]) / p0), 2) for x in old_r]
        new_dp = [0.0 if int(x["parsed"]["adjust_price"]) == 0 else round(100.0 * math.log(float(x["parsed"]["new_price_usd"]) / p0), 2) for x in new_r]
        old_adj_cnt += sum(1 for x in old_r if int(x["parsed"]["adjust_price"]) == 1)
        old_tot += len(old_r)
        new_adj_cnt += sum(1 for x in new_r if int(x["parsed"]["adjust_price"]) == 1)
        new_tot += len(new_r)
        if old_r and new_r:
            n_pair = min(len(old_r), len(new_r))
            paired_old_adj += sum(1 for x in old_r[:n_pair] if int(x["parsed"]["adjust_price"]) == 1)
            paired_new_adj += sum(1 for x in new_r[:n_pair] if int(x["parsed"]["adjust_price"]) == 1)
            paired_tot += n_pair
        old_th.extend(x.get("thoughts_tokens") or 0 for x in old_r)
        new_th.extend(x.get("thoughts_tokens") or 0 for x in new_r)
        for x in new_r:
            rt = (x.get("reasoning_text") or "").lower()
            if "special condition" in rt or "ignore inflation" in rt or "incorporate the inflation" in rt:
                new_sc_quotes += 1
        gr_rows.append({
            "cell": f"f{f12:.2f}_a{av:+.2f}_g{gv:+.2f}",
            "p0": round(p0, 2),
            "old_with_special_dp_pct": old_dp,
            "new_no_special_dp_pct": new_dp,
            "new_p_new": [round(float(x["parsed"]["new_price_usd"]), 2) for x in new_r],
        })

    # Summarize Part 2: Dollar-Unit Menu
    usd_by_id: Dict[str, List[Dict[str, Any]]] = {}
    for r in usd_recs:
        if r.get("ok") and r.get("parsed"):
            usd_by_id.setdefault(r["task_id"], []).append(r)
    usd_summary = {}
    usd_th = []
    for name, _, _, _, _ in usd_cells:
        cid = f"USDM_{name}"
        p0 = usd_pcur[cid]
        rs = usd_by_id.get(cid, [])
        usd_th.extend(x.get("thoughts_tokens") or 0 for x in rs)
        d_usd = [int(x["parsed"]["price_change_usd"]) for x in rs]
        dp_log = [0.0 if d == 0 else round(100.0 * math.log((p0 + d) / p0), 2) for d in d_usd]
        usd_summary[name] = {"p0": round(p0, 2), "d_usd": d_usd, "dp_log_pct": dp_log}

    tot_cost = round(c_gr.stats["est_cost_usd"] + c_usd.stats["est_cost_usd"], 4)
    out = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": model, "thinking_level": tl,
            "gricean_api_stats": dict(c_gr.stats),
            "usd_menu_api_stats": dict(c_usd.stats),
            "total_cost_usd": tot_cost,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "gricean_demand_ablation": {
            "strict_paired_n": paired_tot,
            "strict_paired_old_adj_rate_pct": round(100.0 * paired_old_adj / max(1, paired_tot), 1),
            "strict_paired_new_adj_rate_pct": round(100.0 * paired_new_adj / max(1, paired_tot), 1),
            "all_cells_old_adj_rate_pct": round(100.0 * old_adj_cnt / max(1, old_tot), 1),
            "all_cells_new_adj_rate_pct": round(100.0 * new_adj_cnt / max(1, new_tot), 1),
            "old_median_th": round(statistics.median(old_th), 0) if old_th else 0,
            "new_median_th": round(statistics.median(new_th), 0) if new_th else 0,
            "new_special_cond_quotes": new_sc_quotes,
            "rows": gr_rows,
        },
        "usd_discrete_menu_ablation": {
            "median_th": round(statistics.median(usd_th), 0) if usd_th else 0,
            "cells": usd_summary,
        },
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "natfree_ablation_gricean_and_usdmenu_v4pro_low.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    g = out["gricean_demand_ablation"]
    print(
        f"\n[Gricean Ablation] strict_paired (n={g['strict_paired_n']}): "
        f"{g['strict_paired_old_adj_rate_pct']}% (with Special) -> {g['strict_paired_new_adj_rate_pct']}% (no Special) | "
        f"med_th: {g['old_median_th']:.0f} -> {g['new_median_th']:.0f} | new_sc_quotes={g['new_special_cond_quotes']}/{new_tot}",
        flush=True,
    )
    for row in gr_rows:
        print(f"  {row['cell']:20s}: OLD={row['old_with_special_dp_pct']}  -->  NEW={row['new_no_special_dp_pct']} (p={row['new_p_new']})", flush=True)
    print(f"\n[USD-Menu Ablation] med_th={out['usd_discrete_menu_ablation']['median_th']:.0f} | cells={usd_summary}", flush=True)
    print(f"Total cost=${tot_cost:.4f} -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
