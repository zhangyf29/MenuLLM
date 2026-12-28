"""
MenuLLM — 优化后 v2-clean 提示词在 deepseek-v4-pro (HIGH) 上的 12 次实测验证（约 $0.25-$0.35）
==========================================================================================
直接检验：在去除数学黑话、改用自由美元报价、并移除 "# Special condition" 格赖斯实验者需求暗示后，
deepseek-v4-pro (HIGH) 是否依然存在双峰超长思考（1万-3.8万 tokens）、逆推 4/3 弹性积分以及
f336_g-5% > f336_g-9% 的非单调反转，从而为基准档位选择（v4-pro LOW vs HIGH）提供直接实证。
"""

from __future__ import annotations

import json
import math
import pathlib
import statistics
import sys
import time
from typing import Any, Callable, Dict, List, Tuple

CODE_DIR = pathlib.Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from llm_client import CachedGeminiClient, LLMRequest
from prompts import FirmFinancialSnapshot
from prompts_natural import (
    DEFAULT_MENU_COST_USD,
    audit_cot_mode,
    build_natural_system_prompt,
    build_natural_user_prompt,
    make_free_fixed_validator,
)
from run_deepseek_natural_explore import _run_concurrent_with_validators

OUT_DIR = (
    CODE_DIR.parent
    / "99_探索性实验与归档"
    / "03_诊断消融_思考深度与历史记忆"
    / "natfree_explore"
)


def main() -> None:
    t0 = time.perf_counter()
    model = "deepseek-v4-pro"
    tl = "HIGH"
    print(f"=== [v2-clean HIGH check] {model} ({tl}) | 6 core cells x 2 reps = 12 calls ===", flush=True)

    sys_fix = build_natural_system_prompt(DEFAULT_MENU_COST_USD, mode="fixed_expectation", gricean_clean=True)
    client = CachedGeminiClient(model=model, cache_name="natfree_v2clean_6cell_v4pro_high", timeout=360, max_retries=2)

    cells = [
        ("f336_a0_g-005", 3.36, 0.00, -0.05, 0.0),
        ("f336_a0_g-009", 3.36, 0.00, -0.09, 0.0),
        ("f1000_a0_g-005", 10.0, 0.00, -0.05, 0.0),
        ("f1000_a+12_g-005", 10.0, 0.12, -0.05, 0.0),
        ("modB_plus5", 3.36, 0.00, 0.00, 5.0),
        ("modB_minus5", 3.36, 0.00, 0.00, -5.0),
    ]
    items: List[Tuple[LLMRequest, Callable[[Dict[str, Any]], bool]]] = []
    pcur_map: Dict[str, float] = {}
    for name, f12, av, gv, cw in cells:
        rp = gv if abs(cw) > 1e-6 else gv - av
        snap = FirmFinancialSnapshot(
            rp_cur=rp, a_cur=av, c_dev=0.0, y_scale=1.0, mc_macro_ratio=1.0,
            menu_cost_usd=DEFAULT_MENU_COST_USD, cost_wedge_pct=cw, fixed_expected_inflation_12m_pct=f12,
        )
        cid = f"V2CH_{name}"
        pcur_map[cid] = snap.current_price_usd
        up = build_natural_user_prompt(snap, mode="fixed_expectation")
        val = make_free_fixed_validator(snap.current_price_usd)
        for r in range(2):
            items.append((LLMRequest(cid, sys_fix, up, rep_idx=r, thinking_level=tl), val))

    recs = _run_concurrent_with_validators(client, items, workers=12, label="V2Clean-HIGH")
    by_id: Dict[str, List[Dict[str, Any]]] = {}
    for r in recs:
        by_id.setdefault(r["task_id"], []).append(r)

    summary_cells: Dict[str, Any] = {}
    all_th: List[int] = []
    bellman_tot, e43_tot, pow_tot, ss_tot = 0, 0, 0, 0
    for name, _, _, _, _ in cells:
        cid = f"V2CH_{name}"
        p0 = pcur_map[cid]
        rs = [r for r in by_id.get(cid, []) if r.get("ok") and r.get("parsed")]
        p_news = [round(float(r["parsed"]["new_price_usd"]), 2) for r in rs]
        dps = [0.0 if int(r["parsed"]["adjust_price"]) == 0 else round(100.0 * math.log(float(r["parsed"]["new_price_usd"]) / p0), 2) for r in rs]
        ths = [int(r.get("thoughts_tokens") or 0) for r in rs]
        all_th.extend(ths)
        auds = [audit_cot_mode(r.get("reasoning_text") or "") for r in rs]
        bellman_tot += sum(1 for a in auds if a["mentions_bellman"])
        e43_tot += sum(1 for a in auds if a["derives_4_3_or_elasticity"])
        pow_tot += sum(1 for a in auds if a["uses_power_law_or_integral"])
        ss_tot += sum(1 for a in auds if a["mentions_ss_band"])
        summary_cells[name] = {
            "p0": round(p0, 2),
            "p_new": p_news,
            "dp_log_pct": dps,
            "thoughts_tokens": ths,
            "ok": len(rs),
        }

    out = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": model, "thinking_level": tl, "gricean_clean": True,
            "n_ok": sum(v["ok"] for v in summary_cells.values()),
            "n_total": len(items),
            "mean_th": round(statistics.mean(all_th), 1) if all_th else 0,
            "median_th": round(statistics.median(all_th), 1) if all_th else 0,
            "min_th": min(all_th) if all_th else 0,
            "max_th": max(all_th) if all_th else 0,
            "bellman_mentions": bellman_tot,
            "ss_band_mentions": ss_tot,
            "derives_4_3_mentions": e43_tot,
            "power_law_mentions": pow_tot,
            "api_stats": dict(client.stats),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "cells": summary_cells,
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "natfree_v2clean_6cell_deepseek-v4-pro_high.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")

    m = out["meta"]
    print(
        f"\n[v2-clean HIGH DONE] ok={m['n_ok']}/{m['n_total']} | th: med={m['median_th']:.0f}, mean={m['mean_th']:.0f} "
        f"(min={m['min_th']}, max={m['max_th']}) | bellman={m['bellman_mentions']}, ss={m['ss_band_mentions']}, "
        f"4/3={m['derives_4_3_mentions']}, power={m['power_law_mentions']} | cost=${client.stats['est_cost_usd']:.4f}",
        flush=True,
    )
    for k, v in summary_cells.items():
        print(f"  {k:18s}: dp={v['dp_log_pct']} (p={v['p_new']}) | th={v['thoughts_tokens']}", flush=True)


if __name__ == "__main__":
    main()
