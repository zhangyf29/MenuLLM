"""
MenuLLM — Gemini 4 Carbon ($2,117 清洗版 + 官方默认温度 + 全量思考留存 + Batch 5 折) 极小单位端到端测试
====================================================================================================
设计原则：
1. 严格控费：仅跑 2 条直连冒烟 (~$0.06) + 34 条单包 Batch 5 折小测 (~$0.58)，合计上限 ~$0.65。
2. 零浪费可复用：全部 36 条均取自正式主线 (Plan 09) 的精确格点与完全一致的 prompt/参数，
   测试完成后自动按 cache_key 去重同步至各模块正式缓存文件，后续扩跑 100% 命中缓存。
3. 全量无损留存：强制开启 includeThoughts=True，每条完整保存 system_prompt、user_prompt、
   request_params、finish_reason、reasoning_text (thinking message)、raw_text、parsed、
   raw_response (完整 API JSON 返回体)、token 用量与精确费用；Batch 原始 op 亦归档于 batch_raw/。

用法：
  python probe_gemini_2117_mini_test.py --stage smoke   # 先跑 2 条直连冒烟，验收 thinking 与 5 键 JSON
  python probe_gemini_2117_mini_test.py --stage batch   # 再跑剩余 34 条单包 Batch 5 折并生成完整报告
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import re
import statistics
import sys
import time
from typing import Any, Dict, List, Tuple

import numpy as np

CODE_DIR = pathlib.Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from behavioral_ge_solver import (
    C1_HISTORIES,
    MODEL_C_RHO099_RHO_Z,
    MODEL_C_RHO099_SIGMA_ETA,
    MODEL_C_RHO099_SIGMA_U,
    forecast_12m_behavioral,
)
from ge_4d_persistent_solver import solve_public_kalman
from info_micro_solver import InfoMicroParams, solve_dual_kalman
from llm_client import CACHE_DIR, CachedGeminiClient, LLMRequest
from prompts import (
    FirmFinancialSnapshot,
    build_system_prompt,
    build_user_prompt,
    validate_fixed_exp_response,
    validate_full_response,
)
from run_deepseek_master_table import (
    _assert_clean_prompts,
    _build_model_d_system_prompt,
    _validate_model_d_2h_response,
)
from sim_harness import OUT_DIR, load_ge_v3_solution


MODEL = "gemini-4-carbon"
THINKING_LEVEL = "MEDIUM"
MENU_COST_USD = 2117.0
MINI_CACHE_NAME = "clean2117_mini_test_gemini-4-carbon_medium"

MODULE_CACHE_MAP = {
    "C1_": "clean2117_probe_gemini-4-carbon_medium",
    "B_": "clean2117_probe_gemini-4-carbon_medium",
    "MD_": "clean2117_model_d_cgk_gemini-4-carbon_medium",
    "C2_": "clean2117_c2_gemini-4-carbon_medium",
}

FULL_RECORDS_PATH = OUT_DIR / "gemini_carbon_2117_mini_test_full_records.jsonl"
SUMMARY_PATH = OUT_DIR / "gemini_carbon_2117_mini_test_summary.json"


def _compute_re_12m_window_forecasts(
    p_d: InfoMicroParams,
    pi_win_dec: np.ndarray,
    s_win_dec: np.ndarray,
) -> Tuple[float, float]:
    """给定与 LLM 完全相同的 12 期有限观测窗 (pi, s_i)，从稳态先验出发执行精确有限样本卡尔曼滤波。"""
    kal = solve_dual_kalman(p_d)
    z_hat = p_d.pi_bar
    for j in range(len(pi_win_dec)):
        zp = (1.0 - p_d.rho_z) * p_d.pi_bar + p_d.rho_z * z_hat
        z_hat = zp + kal.K_pi * (float(pi_win_dec[j]) - zp) + kal.K_s * (float(s_win_dec[j]) - zp)
    mult12 = p_d.rho_z * (1.0 - p_d.rho_z ** 12) / (1.0 - p_d.rho_z)
    f12 = (12.0 * p_d.pi_bar + mult12 * (z_hat - p_d.pi_bar)) * 100.0
    fm4_15 = (12.0 * p_d.pi_bar + (p_d.rho_z ** 3) * mult12 * (z_hat - p_d.pi_bar)) * 100.0
    return f12, fm4_15


def _build_all_requests() -> Tuple[List[LLMRequest], Dict[str, Any]]:
    """构造与正式 Plan 09 逐字符同构的 36 条小测请求（全部 temperature=None, neutral_acct=False, include_thoughts=True）。"""
    _assert_clean_prompts()
    sys_full = build_system_prompt(MENU_COST_USD, "regular", "full", "asc", include_asymmetry_hint=False)
    sys_fix = build_system_prompt(MENU_COST_USD, "regular", "fixed_expectation", "asc", include_asymmetry_hint=False)
    sys_md = _build_model_d_system_prompt()

    reqs: List[LLMRequest] = []
    meta_info: Dict[str, Any] = {}

    # 1. Model D rho099 (seed=20261221, exact Draw 1 first 2 quarters x 8 firms = 16 calls)
    p_d = InfoMicroParams(
        pi_bar=0.0028,
        rho_z=MODEL_C_RHO099_RHO_Z,
        sigma_u=MODEL_C_RHO099_SIGMA_U,
        sigma_eta=MODEL_C_RHO099_SIGMA_ETA,
        sigma_eps=0.0038,
    )
    kal_d = solve_dual_kalman(p_d)
    rng = np.random.default_rng(20261221)
    burn_d, n_quarters_full, n_firms, hist_window = 60, 32, 8, 12
    n_tot = burn_d + n_quarters_full * 3 + 20
    z_d = np.empty(n_tot, dtype=np.float64)
    pi_d = np.empty(n_tot, dtype=np.float64)
    z_cur = p_d.pi_bar
    for t in range(n_tot):
        z_cur = (1.0 - p_d.rho_z) * p_d.pi_bar + p_d.rho_z * z_cur + p_d.sigma_u * rng.standard_normal()
        z_d[t] = z_cur
        pi_d[t] = z_cur + p_d.sigma_eta * rng.standard_normal()
    s_d = z_d[:, None] + p_d.sigma_eps * rng.standard_normal((n_tot, n_firms))
    q_times = np.arange(burn_d, burn_d + n_quarters_full * 3, 3)

    # Compute exact full-history RE and 12m-window RE for the first 2 quarters
    z_hat_full = np.full((n_tot, n_firms), p_d.pi_bar, dtype=np.float64)
    for t in range(1, n_tot):
        zp = (1.0 - p_d.rho_z) * p_d.pi_bar + p_d.rho_z * z_hat_full[t - 1]
        z_hat_full[t] = zp + kal_d.K_pi * (pi_d[t] - zp) + kal_d.K_s * (s_d[t] - zp)
    mult12 = p_d.rho_z * (1.0 - p_d.rho_z ** 12) / (1.0 - p_d.rho_z)
    f12_re_full = (12.0 * p_d.pi_bar + mult12 * (z_hat_full - p_d.pi_bar)) * 100.0
    fm4_re_full = (12.0 * p_d.pi_bar + (p_d.rho_z ** 3) * mult12 * (z_hat_full - p_d.pi_bar)) * 100.0

    md_ref: Dict[str, Dict[str, float]] = {}
    for iq in range(2):
        t_idx = int(q_times[iq])
        pi_win = [round(float(pi_d[t_idx - hist_window + 1 + j]) * 100.0, 2) for j in range(hist_window)]
        pi_win_dec = np.array([v / 100.0 for v in pi_win], dtype=np.float64)
        realized_12m_q = float(np.sum(pi_d[t_idx + 1 : t_idx + 13])) * 100.0
        for fi in range(n_firms):
            s_win = [round(float(s_d[t_idx - hist_window + 1 + j, fi]) * 100.0, 2) for j in range(hist_window)]
            s_win_dec = np.array([v / 100.0 for v in s_win], dtype=np.float64)
            f12_12m, fm4_12m = _compute_re_12m_window_forecasts(p_d, pi_win_dec, s_win_dec)
            priv_lines = "\n".join(
                f"  - Month t-{hist_window - 1 - j:02d}" + (" (this month)" if j == hist_window - 1 else "")
                + f": economy-wide inflation {pi_win[j]:+.2f}% (ann. {pi_win[j]*12:+.1f}%), "
                f"your firm's private industry signal {s_win[j]:+.2f}% (ann. {s_win[j]*12:+.1f}%)"
                for j in range(hist_window)
            )
            up_d = (
                "This month's operating report for your firm:\n\n"
                "Your current posted price is $100.00 (economy average $100.00), unit cost $75.00, "
                "economy-wide real demand +0.0% vs normal, fixed repricing fee $2,117.\n\n"
                f"Recent monthly data observed by your firm (last {hist_window} months, ending this month t-00):\n"
                f"{priv_lines}\n\n"
                "Known upcoming events: none.\n\n"
                "What are your economy-wide inflation point forecasts for Months +1 through +12 and for Months +4 through +15, "
                "your 7-bin probabilities for Months +1 through +12, and your pricing decision this month? Respond with ONLY the JSON object."
            )
            tid = f"MD_q{iq:02d}_f{fi}"
            md_ref[tid] = {
                "realized_12m": round(realized_12m_q, 3),
                "re_full_f12": round(float(f12_re_full[t_idx, fi]), 3),
                "re_full_fm4_15": round(float(fm4_re_full[t_idx, fi]), 3),
                "re_12m_f12": round(f12_12m, 3),
                "re_12m_fm4_15": round(fm4_12m, 3),
            }
            reqs.append(
                LLMRequest(
                    task_id=tid,
                    system_prompt=sys_md,
                    user_prompt=up_d,
                    rep_idx=0,
                    temperature=None,
                    thinking_level=THINKING_LEVEL,
                    include_thoughts=True,
                )
            )
    meta_info["md_ref"] = md_ref

    # 2. Clean Mod B pure firm-specific PE (4 shocks x rp0=0.00 x reps=2 = 8 calls)
    for w in (5.0, -5.0, 10.0, -10.0):
        snap = FirmFinancialSnapshot(
            rp_cur=0.0,
            a_cur=0.0,
            c_dev=0.0,
            y_scale=1.0,
            mc_macro_ratio=1.0,
            menu_cost_usd=MENU_COST_USD,
            cost_wedge_pct=w,
            fixed_expected_inflation_12m_pct=3.36,
        )
        up = build_user_prompt(
            snap, mode="fixed_expectation", template="A", include_profit_hint=False, neutral_acct=False
        )
        assert "Firm-specific permanent cost event" in up and "economy-wide unit cost" not in up
        assert "above." in up and "below." not in up
        for r in range(2):
            reqs.append(
                LLMRequest(
                    task_id=f"B_w{w:+.0f}_rp+0.00",
                    system_prompt=sys_fix,
                    user_prompt=up,
                    rep_idx=r,
                    temperature=None,
                    thinking_level=THINKING_LEVEL,
                    include_thoughts=True,
                )
            )

    # 3. Clean C1 (all 8 scenarios x rep=0 = 8 calls)
    for sc_name, hist in C1_HISTORIES.items():
        snap = FirmFinancialSnapshot(
            rp_cur=0.0,
            a_cur=0.0,
            c_dev=0.0,
            y_scale=1.0,
            mc_macro_ratio=1.0,
            menu_cost_usd=MENU_COST_USD,
            history_pi_monthly_pct=hist,
        )
        up = build_user_prompt(
            snap, mode="full", template="A", include_profit_hint=False, include_3m_avg=False, neutral_acct=False
        )
        reqs.append(
            LLMRequest(
                task_id=f"C1_{sc_name}",
                system_prompt=sys_full,
                user_prompt=up,
                rep_idx=0,
                temperature=None,
                thinking_level=THINKING_LEVEL,
                include_thoughts=True,
            )
        )

    # 4. C2 pre-announced +10% cost shock (2 leads x a=0 x 2 key gaps in GRID2D_GAP_11 x rep=0 = 4 calls)
    lead_phrases = {
        3: "3 months from now (not this month, not next month, and not 2 months from now)",
        1: "next month (1 month from now)",
    }
    for lead in (3, 1):
        for gap_val in (-0.05, 0.00):
            ev_txt = (
                f"Pre-announced permanent firm cost change: Starting {lead_phrases[lead]}, your firm's "
                f"unit production cost will permanently increase by +10.0% relative to normal "
                f"(e.g., from $75.00 to $82.50 when productivity is normal). Your current unit production "
                f"cost this month is still unaffected."
            )
            snap = FirmFinancialSnapshot(
                rp_cur=float(gap_val),
                a_cur=0.0,
                c_dev=0.0,
                y_scale=1.0,
                mc_macro_ratio=1.0,
                menu_cost_usd=MENU_COST_USD,
                upcoming_event=ev_txt,
                fixed_expected_inflation_12m_pct=3.36,
            )
            up = build_user_prompt(
                snap, mode="fixed_expectation", template="A", include_profit_hint=False, neutral_acct=False
            )
            reqs.append(
                LLMRequest(
                    task_id=f"C2_L{lead}_a+0.00_g{gap_val:+.3f}",
                    system_prompt=sys_fix,
                    user_prompt=up,
                    rep_idx=0,
                    temperature=None,
                    thinking_level=THINKING_LEVEL,
                    include_thoughts=True,
                )
            )

    return reqs, meta_info


def _validate_by_task_id(task_id: str, obj: Dict[str, Any]) -> bool:
    if task_id.startswith("MD_"):
        return _validate_model_d_2h_response(obj)
    if task_id.startswith("C1_"):
        return validate_full_response(obj)
    return validate_fixed_exp_response(obj)


def _validate_any_mini_schema(obj: Dict[str, Any]) -> bool:
    if "expected_inflation_m4_to_m15_pct" in obj:
        return _validate_model_d_2h_response(obj)
    if "expected_inflation_12m_pct" in obj:
        return validate_full_response(obj)
    return validate_fixed_exp_response(obj)


def _sync_to_formal_caches(records: List[Dict[str, Any]]) -> Dict[str, int]:
    """将小测通过强校验的记录按 cache_key 去重同步至各模块正式缓存文件，保证后续扩跑 100% 命中。"""
    by_target: Dict[str, List[Dict[str, Any]]] = {}
    for rec in records:
        if not rec.get("ok"):
            continue
        tid = str(rec.get("task_id", ""))
        target = None
        for prefix, cname in MODULE_CACHE_MAP.items():
            if tid.startswith(prefix):
                target = cname
                break
        if target:
            by_target.setdefault(target, []).append(rec)

    added_counts: Dict[str, int] = {}
    for cname, recs in by_target.items():
        path = CACHE_DIR / f"{cname}.jsonl"
        existing_keys = set()
        if path.exists():
            for line in path.read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                try:
                    existing_keys.add(json.loads(line).get("cache_key"))
                except json.JSONDecodeError:
                    continue
        added = 0
        with path.open("a", encoding="utf-8") as fh:
            for r in recs:
                ck = r.get("cache_key")
                if ck and ck not in existing_keys:
                    # Save canonical client cache record (without duplicating system/user prompt bloat)
                    slim = {k: v for k, v in r.items() if k not in ("system_prompt", "user_prompt")}
                    fh.write(json.dumps(slim, ensure_ascii=False) + "\n")
                    existing_keys.add(ck)
                    added += 1
        added_counts[f"{cname}.jsonl"] = added
    return added_counts


def run_smoke(client: CachedGeminiClient, all_reqs: List[LLMRequest]) -> int:
    smoke_targets = [("MD_q00_f0", 0), ("B_w+5_rp+0.00", 0)]
    req_map = {(r.task_id, r.rep_idx): r for r in all_reqs}
    smoke_reqs = [req_map[k] for k in smoke_targets]
    print(f"=== [Stage 1: Direct Smoke] {len(smoke_reqs)} calls on {MODEL} ({THINKING_LEVEL}, temp=default, includeThoughts=True) ===", flush=True)
    all_ok = True
    for req in smoke_reqs:
        val_fn = (lambda obj, tid=req.task_id: _validate_by_task_id(tid, obj))
        rec = client.query_one(req, validator=val_fn)
        th_txt = rec.get("reasoning_text") or ""
        raw_resp = rec.get("raw_response") or {}
        parts = (raw_resp.get("candidates") or [{}])[0].get("content", {}).get("parts", [])
        n_thought_parts = sum(1 for pt in parts if pt.get("thought"))
        n_text_parts = sum(1 for pt in parts if not pt.get("thought") and "text" in pt)
        strict_ok = bool(rec.get("ok")) and _validate_by_task_id(req.task_id, rec.get("parsed") or {})
        inc_cost = client._estimate_cost_usd(
            rec.get("prompt_tokens", 0),
            rec.get("cached_tokens", 0),
            rec.get("output_tokens", 0),
            rec.get("thoughts_tokens", 0),
            batch_discount=1.0,
        )
        print(
            f"\n  [{req.task_id} r={req.rep_idx}] ok={strict_ok} finish={rec.get('finish_reason')} "
            f"latency={rec.get('latency_s')}s | tok(in={rec.get('prompt_tokens')}, cached={rec.get('cached_tokens')}, "
            f"out={rec.get('output_tokens')}, th={rec.get('thoughts_tokens')}) | cost=${inc_cost:.4f}",
            flush=True,
        )
        print(
            f"    parts: thought={n_thought_parts}, text={n_text_parts} | "
            f"reasoning_chars={len(th_txt)} | raw_keys={sorted(raw_resp.keys())}",
            flush=True,
        )
        print(f"    parsed: {json.dumps(rec.get('parsed'), ensure_ascii=False)}", flush=True)
        if th_txt:
            preview = th_txt[:360].replace("\n", " ")
            print(f"    thinking_preview: {preview}...", flush=True)
        else:
            print("    [WARNING] Empty reasoning_text!", flush=True)
        if not strict_ok or not th_txt or not raw_resp:
            all_ok = False
            print(f"    [FAIL] error={rec.get('error')}", flush=True)

    print(
        f"\n[Stage 1 Summary] all_ok={all_ok} | calls={client.stats['api_calls']}, "
        f"hits={client.stats['cache_hits']}, errors={client.stats['errors']}, "
        f"est_cost=${client.stats['est_cost_usd']:.4f}",
        flush=True,
    )
    return 0 if all_ok else 2


def run_batch_stage(client: CachedGeminiClient, all_reqs: List[LLMRequest], meta_info: Dict[str, Any]) -> int:
    print(f"=== [Stage 2: 1-Batch 50%-Off Mini Test] {len(all_reqs)} total items ({MODEL}, {THINKING_LEVEL}, temp=default) ===", flush=True)
    recs = client.run_batch_api(
        all_reqs,
        validator=_validate_any_mini_schema,
        display_name="menullm_gemini_2117_mini36",
        poll_interval_s=10.0,
        max_wait_s=3600.0,
        chunk_size=100,
        max_backfill_direct=0,
    )

    # Strict per-task schema check & lossless full archive (including system/user prompt)
    full_records: List[Dict[str, Any]] = []
    strict_ok_cnt = 0
    thought_nonempty_cnt = 0
    raw_present_cnt = 0
    bellman_mentions = 0
    th_tokens_list: List[int] = []
    direct_cost = 0.0
    batch_cost = 0.0
    n_direct = 0
    n_batch = 0

    for req, rec in zip(all_reqs, recs):
        parsed = rec.get("parsed")
        strict_ok = bool(rec.get("ok")) and isinstance(parsed, dict) and _validate_by_task_id(req.task_id, parsed)
        if strict_ok:
            strict_ok_cnt += 1
        th_txt = rec.get("reasoning_text") or ""
        if th_txt.strip():
            thought_nonempty_cnt += 1
        if rec.get("raw_response"):
            raw_present_cnt += 1
        if re.search(r"\b(bellman|value function|s_L|s_U|Sheshinski|Dixit|Pindyck)\b", th_txt, flags=re.I):
            bellman_mentions += 1
        th_tokens_list.append(int(rec.get("thoughts_tokens", 0)))

        is_b = bool(rec.get("batch_api"))
        c_item = client._estimate_cost_usd(
            int(rec.get("prompt_tokens", 0)),
            int(rec.get("cached_tokens", 0)),
            int(rec.get("output_tokens", 0)),
            int(rec.get("thoughts_tokens", 0)),
            batch_discount=0.5 if is_b else 1.0,
        )
        if is_b:
            batch_cost += c_item
            n_batch += 1
        else:
            direct_cost += c_item
            n_direct += 1

        full_rec = {
            **rec,
            "strict_ok": strict_ok,
            "est_item_cost_usd": round(c_item, 6),
            "system_prompt": req.system_prompt,
            "user_prompt": req.user_prompt,
        }
        full_records.append(full_rec)

    with FULL_RECORDS_PATH.open("w", encoding="utf-8") as fh:
        for fr in full_records:
            fh.write(json.dumps(fr, ensure_ascii=False) + "\n")

    sync_stats = _sync_to_formal_caches(full_records)

    # ---------- Analyze 4 modules ----------
    by_key = {(r["task_id"], r["rep_idx"]): r for r in full_records}

    # 1. C1
    re_sol, _ = load_ge_v3_solution("re")
    p_ref = re_sol.sol.params
    kal = solve_public_kalman(p_ref)
    base_rec = by_key.get(("C1_base_flat", 0))
    base_f12 = float(base_rec["parsed"]["expected_inflation_12m_pct"]) if (base_rec and base_rec["strict_ok"]) else 3.36
    c1_rows = []
    rmap: Dict[str, float] = {}
    for sc_name, hist in C1_HISTORIES.items():
        zh = p_ref.mu
        for pi_m in hist:
            zp = (1.0 - p_ref.rho_z) * p_ref.mu + p_ref.rho_z * zh
            zh = zp + kal.K_S * (pi_m / 100.0 - zp)
        re_f12 = float(forecast_12m_behavioral(np.array([zh]), p_ref, m_cog=1.0)[0]) * 100.0
        rec = by_key.get((f"C1_{sc_name}", 0))
        ai_f12 = float(rec["parsed"]["expected_inflation_12m_pct"]) if (rec and rec["strict_ok"]) else float("nan")
        re_rev = re_f12 - 1200.0 * p_ref.mu
        ai_rev = ai_f12 - base_f12
        rat = ai_rev / re_rev if (abs(re_rev) > 0.05 and math.isfinite(ai_rev)) else float("nan")
        if math.isfinite(rat):
            rmap[sc_name] = rat
        c1_rows.append({
            "scenario": sc_name,
            "re_f12": round(re_f12, 3),
            "ai_f12": round(ai_f12, 3) if math.isfinite(ai_f12) else None,
            "ratio": round(rat, 3) if math.isfinite(rat) else None,
            "dp_pct": rec["parsed"]["price_change_pct"] if (rec and rec["strict_ok"]) else None,
            "thoughts_tokens": rec.get("thoughts_tokens", 0) if rec else 0,
        })
    s1_vals = [rmap[k] for k in ("one_shock_+0.6", "one_shock_+1.2", "one_shock_-0.6") if k in rmap]
    su_vals = [rmap[k] for k in ("two_shocks_+0.6", "three_shocks_+0.6", "three_shocks_+1.0") if k in rmap]
    slope_1m = float(np.mean(s1_vals)) if s1_vals else float("nan")
    slope_up = float(np.mean(su_vals)) if su_vals else float("nan")
    slope_dn = float(rmap["two_shocks_-0.6"]) if "two_shocks_-0.6" in rmap else float("nan")

    # 2. Mod B pure firm-specific PE
    mod_b_detail: Dict[str, Any] = {}
    pt_b: Dict[str, float] = {}
    for w in (5.0, -5.0, 10.0, -10.0):
        dps = []
        th_ws = []
        for r in range(2):
            rec = by_key.get((f"B_w{w:+.0f}_rp+0.00", r))
            if rec and rec["strict_ok"]:
                dps.append(int(rec["parsed"]["price_change_pct"]))
                th_ws.append(int(rec.get("thoughts_tokens", 0)))
        mean_dp = float(np.mean(dps)) if dps else 0.0
        pt_b[f"{w:+.0f}%"] = mean_dp / w
        mod_b_detail[f"{w:+.0f}%"] = {
            "dps": dps,
            "mean_dp_pct": round(mean_dp, 2),
            "pt_pct": round(100.0 * mean_dp / w, 1),
            "thoughts_tokens": th_ws,
        }
    asym_5 = round(pt_b["+5%"] / max(pt_b["-5%"], 1e-6), 3) if pt_b["-5%"] > 1e-6 else ("inf" if pt_b["+5%"] > 0 else 0.0)
    asym_10 = round(pt_b["+10%"] / max(pt_b["-10%"], 1e-6), 3) if pt_b["-10%"] > 1e-6 else ("inf" if pt_b["+10%"] > 0 else 0.0)

    # 3. Model D (2 quarters x 8 firms)
    md_ref = meta_info["md_ref"]
    md_quarters = []
    for iq in range(2):
        ai_f12, ai_fm4, re12_f12, re12_fm4, refull_f12 = [], [], [], [], []
        for fi in range(8):
            tid = f"MD_q{iq:02d}_f{fi}"
            rec = by_key.get((tid, 0))
            ref = md_ref[tid]
            re12_f12.append(ref["re_12m_f12"])
            re12_fm4.append(ref["re_12m_fm4_15"])
            refull_f12.append(ref["re_full_f12"])
            if rec and rec["strict_ok"]:
                ai_f12.append(float(rec["parsed"]["expected_inflation_12m_pct"]))
                ai_fm4.append(float(rec["parsed"]["expected_inflation_m4_to_m15_pct"]))
        md_quarters.append({
            "quarter": iq,
            "n_ok": len(ai_f12),
            "realized_12m": md_ref[f"MD_q{iq:02d}_f0"]["realized_12m"],
            "ai_f12_mean": round(float(np.mean(ai_f12)), 3) if ai_f12 else None,
            "ai_f12_sd": round(float(np.std(ai_f12, ddof=1)), 3) if len(ai_f12) > 1 else None,
            "ai_fm4_15_mean": round(float(np.mean(ai_fm4)), 3) if ai_fm4 else None,
            "re_12m_f12_mean": round(float(np.mean(re12_f12)), 3),
            "re_12m_f12_sd": round(float(np.std(re12_f12, ddof=1)), 3),
            "re_full_f12_mean": round(float(np.mean(refull_f12)), 3),
            "ai_f12_values": [round(x, 2) for x in ai_f12],
        })

    # 4. C2 4 cells
    c2_rows = []
    for lead in (3, 1):
        for gap_val in (-0.05, 0.00):
            tid = f"C2_L{lead}_a+0.00_g{gap_val:+.3f}"
            rec = by_key.get((tid, 0))
            c2_rows.append({
                "task_id": tid,
                "lead": lead,
                "gap": gap_val,
                "ok": bool(rec and rec["strict_ok"]),
                "dp_pct": rec["parsed"]["price_change_pct"] if (rec and rec["strict_ok"]) else None,
                "thoughts_tokens": rec.get("thoughts_tokens", 0) if rec else 0,
                "thinking_preview": (rec.get("reasoning_text") or "")[:400] if rec else "",
            })

    # Representative thinking excerpts across all 4 modules
    excerpt_ids = [
        ("C1_three_shocks_+1.0", 0),
        ("B_w+5_rp+0.00", 0),
        ("B_w-5_rp+0.00", 0),
        ("MD_q00_f0", 0),
        ("C2_L3_a+0.00_g-0.050", 0),
        ("C2_L1_a+0.00_g+0.000", 0),
    ]
    thinking_excerpts = {}
    for k in excerpt_ids:
        r = by_key.get(k)
        if r:
            thinking_excerpts[f"{k[0]}_r{k[1]}"] = {
                "parsed": r.get("parsed"),
                "thoughts_tokens": r.get("thoughts_tokens"),
                "reasoning_chars": len(r.get("reasoning_text") or ""),
                "reasoning_text": r.get("reasoning_text") or "",
            }

    summary = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": MODEL,
            "thinking_level": THINKING_LEVEL,
            "temperature": "provider_default (omitted)",
            "neutral_acct": False,
            "include_thoughts": True,
            "n_total": len(all_reqs),
            "n_strict_ok": strict_ok_cnt,
            "n_thought_nonempty": thought_nonempty_cnt,
            "n_raw_response_present": raw_present_cnt,
            "n_direct_items": n_direct,
            "n_batch_items": n_batch,
            "direct_cost_usd": round(direct_cost, 4),
            "batch_cost_usd": round(batch_cost, 4),
            "total_cost_usd": round(direct_cost + batch_cost, 4),
            "thoughts_tokens_mean": round(statistics.mean(th_tokens_list), 1) if th_tokens_list else 0.0,
            "thoughts_tokens_median": round(statistics.median(th_tokens_list), 1) if th_tokens_list else 0.0,
            "thoughts_tokens_max": max(th_tokens_list) if th_tokens_list else 0,
            "bellman_jargon_hits": bellman_mentions,
            "formal_cache_sync_added": sync_stats,
            "full_records_path": str(FULL_RECORDS_PATH),
            "batch_raw_dir": str(client.batch_raw_dir),
        },
        "c1_clean_rep0": {
            "base_flat_f12": round(base_f12, 3),
            "slope_1m": round(slope_1m, 3) if math.isfinite(slope_1m) else None,
            "slope_up_run": round(slope_up, 3) if math.isfinite(slope_up) else None,
            "slope_dn_run": round(slope_dn, 3) if math.isfinite(slope_dn) else None,
            "switch_ratio_up_over_1m": round(slope_up / slope_1m, 3) if (math.isfinite(slope_1m) and abs(slope_1m) > 1e-6 and math.isfinite(slope_up)) else None,
            "rows": c1_rows,
        },
        "mod_b_pure_firm_rp0": {
            "detail": mod_b_detail,
            "asym_5pct": asym_5,
            "asym_10pct": asym_10,
        },
        "model_d_2q_preview": md_quarters,
        "c2_4cells_preview": c2_rows,
        "thinking_excerpts": thinking_excerpts,
    }
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(
        f"\n[Mini Test DONE] ok={strict_ok_cnt}/{len(all_reqs)}, thoughts={thought_nonempty_cnt}/{len(all_reqs)}, "
        f"raw={raw_present_cnt}/{len(all_reqs)} | cost=${direct_cost + batch_cost:.4f} "
        f"(direct {n_direct}: ${direct_cost:.4f}, batch50% {n_batch}: ${batch_cost:.4f})",
        flush=True,
    )
    print(
        f"  Thoughts tokens: mean={summary['meta']['thoughts_tokens_mean']}, "
        f"median={summary['meta']['thoughts_tokens_median']}, max={summary['meta']['thoughts_tokens_max']} | "
        f"Bellman jargon hits={bellman_mentions}/{len(all_reqs)}",
        flush=True,
    )
    print(
        f"  C1 clean (rep=0): base={base_f12:.2f}%, 1m={slope_1m:.2f}x, up_run={slope_up:.2f}x, "
        f"dn_run={slope_dn:.2f}x, switch={summary['c1_clean_rep0']['switch_ratio_up_over_1m']}x",
        flush=True,
    )
    print(
        f"  Mod B pure firm (rp0=0, reps=2): +5%={mod_b_detail['+5%']['dps']} ({mod_b_detail['+5%']['pt_pct']}%), "
        f"-5%={mod_b_detail['-5%']['dps']} ({mod_b_detail['-5%']['pt_pct']}%), asym5={asym_5} | "
        f"+10%={mod_b_detail['+10%']['dps']} ({mod_b_detail['+10%']['pt_pct']}%), "
        f"-10%={mod_b_detail['-10%']['dps']} ({mod_b_detail['-10%']['pt_pct']}%), asym10={asym_10}",
        flush=True,
    )
    for q in md_quarters:
        print(
            f"  Model D Q{q['quarter']}: ok={q['n_ok']}/8, AI f12={q['ai_f12_mean']}±{q['ai_f12_sd']}%, "
            f"fm4_15={q['ai_fm4_15_mean']}% | RE_12m={q['re_12m_f12_mean']}±{q['re_12m_f12_sd']}%, "
            f"realized={q['realized_12m']}%",
            flush=True,
        )
    print(
        "  C2 4 cells: " + ", ".join(f"{r['task_id']}->dp={r['dp_pct']}" for r in c2_rows),
        flush=True,
    )
    print(f"  Synced formal caches: {sync_stats}", flush=True)
    print(f"  Saved summary -> {SUMMARY_PATH}", flush=True)
    print(f"  Saved full records -> {FULL_RECORDS_PATH}", flush=True)
    return 0 if strict_ok_cnt == len(all_reqs) else 1


def main() -> None:
    ap = argparse.ArgumentParser(description="Gemini 4 Carbon $2,117 Mini Test (Smoke + 1-Batch 50%-Off)")
    ap.add_argument("--stage", choices=["smoke", "batch", "dryrun"], required=True)
    args = ap.parse_args()

    all_reqs, meta_info = _build_all_requests()
    if args.stage == "dryrun":
        print(f"[DRYRUN] Built {len(all_reqs)} requests successfully (0 API calls).", flush=True)
        for pfx in ("MD_", "B_", "C1_", "C2_"):
            cnt = sum(1 for r in all_reqs if r.task_id.startswith(pfx))
            print(f"  {pfx}: {cnt}", flush=True)
        return

    client = CachedGeminiClient(model=MODEL, cache_name=MINI_CACHE_NAME)
    if args.stage == "smoke":
        sys.exit(run_smoke(client, all_reqs))
    else:
        sys.exit(run_batch_stage(client, all_reqs, meta_info))


if __name__ == "__main__":
    main()
