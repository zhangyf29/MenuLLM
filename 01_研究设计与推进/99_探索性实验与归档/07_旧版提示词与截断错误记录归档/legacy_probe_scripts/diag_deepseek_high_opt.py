"""
MenuLLM — DeepSeek HIGH 思考深度 + 中性静态会计账表 + C2 文案修复微创诊断探针 (88 calls)
========================================================================================
用于低成本验证三处定位到的工程/提示词病灶是否由 low 思考深度与均价 $100 锚定幻觉所致：
1. Block 1 (12 calls): 纯 HIGH 思考深度 (无静态账表) 在 a=+0.12, f12∈{3.36%, 10%} 关键格点对照；
2. Block 2 (48 calls): HIGH + 中性静态会计行 (只列当前静态参考价 4/3*MC、当前缺口与保持现价本月利润，绝不给推荐动作)
   在 f12=3.36% (3a x 6gap) 与 f12=10.0% (2a x 3gap) 测量稳态频率、Ss 阈值与高通胀斜率；
3. Block 3 (16 calls): HIGH + 中性静态会计行 + 修复 C2 文案 (去掉误导的 $75->$82.50，按当前真实单位成本表述 +10%)；
4. Block 4 (12 calls): HIGH + 中性静态会计行下 Mod B ±5% 固定预期涨跌传导非对称体检（确认不破坏异象 2）。
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import time
from typing import Any, Dict, List

import numpy as np

CODE_DIR = pathlib.Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from llm_client import CachedGeminiClient, LLMRequest
from prompts import (
    DISCRETE_MENU_PCT,
    FirmFinancialSnapshot,
    build_system_prompt,
    build_user_prompt,
    validate_fixed_exp_response,
)
from run_deepseek_master_table import (
    _assert_clean_prompts,
    _audit_cache_jsonl,
    _eval_steady_slice_moments,
    _extract_ss_params_monotone,
)
from sim_harness import load_ge_v3_solution

DIAG_OUT_PATH = (
    CODE_DIR.parent
    / "99_探索性实验与归档"
    / "03_诊断消融_思考深度与历史记忆"
    / "diag_deepseek_high_opt.json"
)


def build_neutral_acct_user_prompt(snap: FirmFinancialSnapshot) -> str:
    """严格中性 ERP 当月静态会计报表：仅列客观会计事实，不推荐任何动作、不泄露任何动态最优值。"""
    p_cur = snap.current_price_usd
    mc_cur = snap.unit_mc_usd
    p_opt = snap.flex_opt_price_usd
    gap_pct = 100.0 * math.log(p_cur / p_opt)
    _, q_stay, rev_stay, pi_stay = snap.static_month_metrics(0.0)
    c_pct = 100.0 * (math.exp(snap.c_dev) - 1.0)
    a_cost_pct = 100.0 * (math.exp(-snap.a_cur) - 1.0)

    cost_shock_line = ""
    if abs(snap.cost_wedge_pct) > 1e-6:
        direction = "increase" if snap.cost_wedge_pct > 0 else "decrease"
        cost_shock_line = (
            f"\nCommon input cost event this month: A permanent economy-wide unit cost {direction} "
            f"of {snap.cost_wedge_pct:+.1f}% took effect at the start of this month and is ALREADY "
            f"included in your current unit production cost of ${mc_cur:.2f}."
        )

    f12 = float(snap.fixed_expected_inflation_12m_pct or 3.36)
    return f"""This month's operating report for your firm:

- Current posted price: ${p_cur:.2f} (economy-wide average price is $100.00, so your price is {100.0*(math.exp(snap.rp_cur)-1.0):+.1f}% vs economy average).
- Current unit production cost: ${mc_cur:.2f} (normal is $75.00; your firm-specific cost component is {a_cost_pct:+.1f}% vs normal).
- Single-month frictionless benchmark price (4/3 x your current unit cost): ${p_opt:.2f}. Your current posted price of ${p_cur:.2f} is {gap_pct:+.1f}% relative to this single-month benchmark.
- Economy-wide real demand: {c_pct:+.1f}% relative to normal.
- Current-month operating projection if you keep your price unchanged at ${p_cur:.2f} ($0 fee): about {q_stay:,.0f} units sold, ${rev_stay:,.0f} revenue, and ${pi_stay:,.0f} monthly operating profit.
- Fixed repricing fee for any non-zero change from the 11-option menu: ${snap.menu_cost_usd:,.0f} this month ($0 if you keep your price unchanged).{cost_shock_line}

Given inflation belief (fixed for this decision): You expect cumulative economy-wide inflation over the next 12 months to be exactly {f12:.2f}% (about {f12/12.0:.2f}% per month).

Known upcoming events: {snap.upcoming_event}

What pricing decision do you make this month? Respond with ONLY the JSON object {{"adjust_price": ..., "price_change_pct": ...}}."""


def main() -> None:
    _assert_clean_prompts()
    t0 = time.perf_counter()
    model = "deepseek-v4-pro"
    tl = "HIGH"
    mc_usd = 2117.0
    reps = 2
    cache_name = "diag_high_opt_deepseek-v4-pro_high"

    client = CachedGeminiClient(model=model, cache_name=cache_name)
    sys_fix = build_system_prompt(mc_usd, "regular", "fixed_expectation", "asc", include_asymmetry_hint=False)

    reqs: List[LLMRequest] = []

    # Block 1 (12 calls): Pure HIGH (no neutral accounting) on a=+0.12 smoking-gun cells
    b1_gaps = [-0.05, -0.025, 0.00]
    for f12 in (3.36, 10.00):
        for g in b1_gaps:
            snap = FirmFinancialSnapshot(
                rp_cur=g - 0.12, a_cur=0.12, c_dev=0.0, y_scale=1.0, mc_macro_ratio=1.0,
                menu_cost_usd=mc_usd, fixed_expected_inflation_12m_pct=f12,
            )
            up = build_user_prompt(snap, mode="fixed_expectation", template="A", include_profit_hint=False)
            for r in range(reps):
                reqs.append(LLMRequest(f"B1_noacct_f{f12:.2f}_a+0.12_g{g:+.3f}", sys_fix, up, rep_idx=r, thinking_level=tl))

    # Block 2a (36 calls): HIGH + neutral_acct on f12=3.36%, 3a x 6gap
    b2_a = np.array([-0.12, 0.00, 0.12], dtype=np.float64)
    b2_gaps = np.array([-0.11, -0.07, -0.05, -0.025, 0.00, 0.07], dtype=np.float64)
    for a_val in b2_a:
        for g in b2_gaps:
            snap = FirmFinancialSnapshot(
                rp_cur=float(g) - float(a_val), a_cur=float(a_val), c_dev=0.0, y_scale=1.0, mc_macro_ratio=1.0,
                menu_cost_usd=mc_usd, fixed_expected_inflation_12m_pct=3.36,
            )
            up = build_neutral_acct_user_prompt(snap)
            for r in range(reps):
                reqs.append(LLMRequest(f"B2_f3.36_a{a_val:+.2f}_g{g:+.3f}", sys_fix, up, rep_idx=r, thinking_level=tl))

    # Block 2b (12 calls): HIGH + neutral_acct on f12=10.00%, a in {0.00, +0.12}, g in {-0.05, -0.025, 0.00}
    for a_val in (0.00, 0.12):
        for g in (-0.05, -0.025, 0.00):
            snap = FirmFinancialSnapshot(
                rp_cur=float(g) - float(a_val), a_cur=float(a_val), c_dev=0.0, y_scale=1.0, mc_macro_ratio=1.0,
                menu_cost_usd=mc_usd, fixed_expected_inflation_12m_pct=10.00,
            )
            up = build_neutral_acct_user_prompt(snap)
            for r in range(reps):
                reqs.append(LLMRequest(f"B2_f10.00_a{a_val:+.2f}_g{g:+.3f}", sys_fix, up, rep_idx=r, thinking_level=tl))

    # Block 3 (16 calls): HIGH + neutral_acct + fixed C2 wording (firm's own true cost +10%)
    lead_phrase = {
        3: "3 months from now (not this month, not next month, and not 2 months from now)",
        1: "next month (1 month from now)",
    }
    for lead in (3, 1):
        for a_val in (0.00, 0.12):
            for g in (-0.04, 0.01):
                snap0 = FirmFinancialSnapshot(
                    rp_cur=float(g) - float(a_val), a_cur=float(a_val), c_dev=0.0, y_scale=1.0, mc_macro_ratio=1.0,
                    menu_cost_usd=mc_usd, fixed_expected_inflation_12m_pct=3.36,
                )
                mc_now = snap0.unit_mc_usd
                ev = (
                    f"Pre-announced permanent firm cost change: Starting {lead_phrase[lead]}, your firm's "
                    f"underlying unit production cost will permanently increase by +10.0% (at your current "
                    f"productivity, from ${mc_now:.2f} to ${mc_now * 1.10:.2f}, raising your frictionless "
                    f"single-month benchmark price by +10.0% as well). Your unit production cost this month "
                    f"is still ${mc_now:.2f} (unaffected this month)."
                )
                snap = FirmFinancialSnapshot(
                    rp_cur=float(g) - float(a_val), a_cur=float(a_val), c_dev=0.0, y_scale=1.0, mc_macro_ratio=1.0,
                    menu_cost_usd=mc_usd, upcoming_event=ev, fixed_expected_inflation_12m_pct=3.36,
                )
                up = build_neutral_acct_user_prompt(snap)
                for r in range(reps):
                    reqs.append(LLMRequest(f"B3_C2_L{lead}_a{a_val:+.2f}_g{g:+.3f}", sys_fix, up, rep_idx=r, thinking_level=tl))

    # Block 4 (12 calls): HIGH + neutral_acct Mod B +-5% asymmetry check
    for w in (5.0, -5.0):
        for rp0 in (-0.02, 0.00, 0.02):
            snap = FirmFinancialSnapshot(
                rp_cur=rp0, a_cur=0.0, c_dev=0.0, y_scale=1.0, mc_macro_ratio=1.0,
                menu_cost_usd=mc_usd, cost_wedge_pct=w, fixed_expected_inflation_12m_pct=3.36,
            )
            up = build_neutral_acct_user_prompt(snap)
            for r in range(reps):
                reqs.append(LLMRequest(f"B4_ModB_w{w:+.0f}_rp{rp0:+.2f}", sys_fix, up, rep_idx=r, thinking_level=tl))

    print(f"=== [diag_deepseek_high_opt] Running {len(reqs)} calls with {model} thinking_level={tl} ===", flush=True)
    recs = client.run_batch(reqs, validator=validate_fixed_exp_response, max_workers=12, progress_label="Diag-HIGH")
    by_id: Dict[str, List[Dict[str, Any]]] = {}
    for rec in recs:
        by_id.setdefault(rec["task_id"], []).append(rec)

    def _vals(tid: str) -> List[int]:
        return [int(round(float(r["parsed"]["price_change_pct"]))) for r in by_id.get(tid, []) if r.get("ok") and r.get("parsed")]

    # Summarize Block 1 vs Block 2 at smoking-gun cells
    b1_out = {f"f{f12:.2f}_g{g:+.3f}": _vals(f"B1_noacct_f{f12:.2f}_a+0.12_g{g:+.3f}") for f12 in (3.36, 10.00) for g in b1_gaps}
    b2_336_raw = {f"a{a:+.2f}": {f"{g:+.3f}": _vals(f"B2_f3.36_a{a:+.2f}_g{g:+.3f}") for g in b2_gaps} for a in b2_a}
    b2_10_raw = {f"a{a:+.2f}": {f"{g:+.3f}": _vals(f"B2_f10.00_a{a:+.2f}_g{g:+.3f}") for g in (-0.05, -0.025, 0.00)} for a in (0.00, 0.12)}

    # Evaluate steady-state frequency on Block 2a (3a x 6gap)
    menu_list = list(DISCRETE_MENU_PCT)
    probs_336 = np.zeros((1, len(b2_a), len(b2_gaps), len(menu_list)), dtype=np.float64)
    for ja, a_val in enumerate(b2_a):
        for jg, g in enumerate(b2_gaps):
            vs = _vals(f"B2_f3.36_a{a_val:+.2f}_g{g:+.3f}")
            if vs:
                for v in vs:
                    probs_336[0, ja, jg, menu_list.index(v)] += 1.0 / len(vs)
            else:
                probs_336[0, ja, jg, menu_list.index(0)] = 1.0

    re_sol, _ = load_ge_v3_solution("re")
    p_ref = re_sol.sol.params
    ref_G = (re_sol.sol.G_surf, re_sol.sol.z_grid, re_sol.sol.rad_grid)
    ss_336_mom = _eval_steady_slice_moments(probs_336, b2_a, b2_gaps, p_ref, ref_G)

    b3_c2 = {
        f"L{L}_a{a:+.2f}_g{g:+.3f}": _vals(f"B3_C2_L{L}_a{a:+.2f}_g{g:+.3f}")
        for L in (3, 1) for a in (0.00, 0.12) for g in (-0.04, 0.01)
    }

    pt_b4: Dict[str, float] = {}
    b4_raw: Dict[str, List[int]] = {}
    for w in (5.0, -5.0):
        dps = []
        for rp0 in (-0.02, 0.00, 0.02):
            tid = f"B4_ModB_w{w:+.0f}_rp{rp0:+.2f}"
            vs = _vals(tid)
            b4_raw[tid] = vs
            dps.extend(vs)
        pt_b4[f"{w:+.0f}%"] = float(np.mean(dps)) / w if dps else 0.0
    asym_5 = round(pt_b4["+5%"] / max(pt_b4["-5%"], 1e-6), 3)

    audit = _audit_cache_jsonl(cache_name, model)
    out = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": model,
            "thinking_level": tl,
            "menu_cost_usd": mc_usd,
            "n_reqs": len(reqs),
            "api_stats": client.stats,
            "cache_audit": audit,
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "block1_pure_high_noacct_a012": b1_out,
        "block2_high_neutral_acct_f336_raw": b2_336_raw,
        "block2_high_neutral_acct_f336_steady_moments": ss_336_mom,
        "block2_high_neutral_acct_f10_raw": b2_10_raw,
        "block3_c2_fixed_wording": b3_c2,
        "block4_mod_b_5pct": {
            "pt_pct": {k: round(v * 100.0, 2) for k, v in pt_b4.items()},
            "asym_5pct": asym_5,
            "raw": b4_raw,
        },
    }
    DIAG_OUT_PATH.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(json.dumps(out, indent=2, ensure_ascii=False), flush=True)
    print(f"\nSaved -> {DIAG_OUT_PATH}", flush=True)


if __name__ == "__main__":
    main()
