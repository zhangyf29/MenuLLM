"""
MenuLLM — DeepSeek-V4-Pro 口语化自由美元报价全栈探索总审计脚本
================================================================
汇总全部探索性实验的精确成本（USD/RMB）、缓存与思维链无损留存率，
以及从旧版数学提示词 -> 口语化 v1 -> 口语化 v2-clean 的完整演化与一般均衡总表。
输出唯一 JSON 审计档案：natfree_explore/natfree_master_audit_summary.json
"""

from __future__ import annotations

import json
import pathlib
import statistics
import time
from typing import Any, Dict, List

CODE_DIR = pathlib.Path(__file__).resolve().parent
ARCH_DIR = CODE_DIR.parent / "99_探索性实验与归档" / "03_诊断消融_思考深度与历史记忆"
OUT_DIR = ARCH_DIR / "natfree_explore"
CACHE_DIR = CODE_DIR.parent / "实验输出" / "llm_cache"
FX_USD_TO_RMB = 7.2


def _read_json(path: pathlib.Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


def _audit_cache_jsonl(path: pathlib.Path) -> Dict[str, Any]:
    if not path.exists():
        return {"exists": False}
    n_tot, n_ok, n_th, n_raw, bellman = 0, 0, 0, 0, 0
    ths: List[int] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        n_tot += 1
        if r.get("ok"):
            n_ok += 1
        rt = r.get("reasoning_text") or ""
        if rt.strip():
            n_th += 1
        if r.get("raw_response"):
            n_raw += 1
        if "bellman" in rt.lower():
            bellman += 1
        if r.get("thoughts_tokens") is not None:
            ths.append(int(r["thoughts_tokens"]))
    return {
        "exists": True,
        "n_records": n_tot,
        "n_ok": n_ok,
        "thought_nonempty_pct": round(100.0 * n_th / max(1, n_tot), 2),
        "raw_response_present_pct": round(100.0 * n_raw / max(1, n_tot), 2),
        "bellman_mentions": bellman,
        "median_thoughts_tokens": round(statistics.median(ths), 1) if ths else 0.0,
        "mean_thoughts_tokens": round(statistics.mean(ths), 1) if ths else 0.0,
    }


def _extract_cost(j: Dict[str, Any], fallback: float = 0.0) -> float:
    if not j:
        return fallback
    m = j.get("meta", j)
    for k in ("total_new_cost_usd", "total_cost_usd", "est_cost_usd"):
        if k in m and m[k] is not None:
            return float(m[k])
    if isinstance(m.get("api_stats"), dict) and "est_cost_usd" in m["api_stats"]:
        return float(m["api_stats"]["est_cost_usd"])
    # nested arms (e.g. route2_falsify)
    if isinstance(j.get("arms"), dict):
        s = 0.0
        for v in j["arms"].values():
            if isinstance(v, dict):
                if "est_cost_usd" in v:
                    s += float(v["est_cost_usd"])
                elif isinstance(v.get("api_stats"), dict):
                    s += float(v["api_stats"].get("est_cost_usd", 0.0))
        if s > 0:
            return s
    return fallback


def main() -> None:
    files_map = {
        "probe_route2_falsify": ARCH_DIR / "deepseek_route2_falsify_summary.json",
        "probe_natfree_v1_high": ARCH_DIR / "deepseek_natural_freeprice_summary.json",
        "probe_natfree_low_actionspace": ARCH_DIR / "deepseek_natural_low_actionspace_summary.json",
        "stage1_3x3_v1_low": OUT_DIR / "natfree_stage1_3x3_deepseek-v4-pro_low.json",
        "full5x5_v1_low": OUT_DIR / "natfree_full5x5_deepseek-v4-pro_low.json",
        "model_d_cgk_low": OUT_DIR / "natfree_model_d_cgk_deepseek-v4-pro_low.json",
        "model_d_64q_draw2_low": OUT_DIR / "natfree_model_d_64q_pooled_deepseek-v4-pro_low.json",
        "followup_and_ablations_low": OUT_DIR / "natfree_followup_and_ablations_deepseek-v4-pro_low.json",
        "ablation_gricean_and_usdmenu": OUT_DIR / "natfree_ablation_gricean_and_usdmenu_v4pro_low.json",
        "probe_numeraire_8340": OUT_DIR / "natfree_numeraire_8340_invariance_v4pro_low.json",
        "common_cost_ge_raw_calls": OUT_DIR / "natfree_common_cost_ge_deepseek-v4-pro_low.json",
        "full5x5_v2clean_low": OUT_DIR / "natfree_full5x5_deepseek-v4-pro_low_v2clean.json",
        "full5x5_proactive_v2clean_low": OUT_DIR / "natfree_full5x5_deepseek-v4-pro_low_proactive_v2clean.json",
        "cs2026_2type_mixture": OUT_DIR / "natfree_cs2026_2type_mixture_v4pro_low_v2clean.json",
        "probe_v2clean_high": OUT_DIR / "natfree_v2clean_6cell_deepseek-v4-pro_high.json",
        "c2_v2clean_low": OUT_DIR / "natfree_c2_deepseek-v4-pro_low_v2clean.json",
        "online_irf12m_v2clean_low": OUT_DIR / "natfree_online_irf12m_deepseek-v4-pro_low_v2clean.json",
        "disinf24m_v2clean_low": OUT_DIR / "natfree_disinf24m_deepseek-v4-pro_low_v2clean.json",
        "common_cost_ge_v2clean_low": OUT_DIR / "natfree_common_cost_ge_deepseek-v4-pro_low_v2clean.json",
        "zero_api_re_discrete_curve": ARCH_DIR / "re_discrete_menu_curve_summary.json",
        "zero_api_re_freq_matched_541": OUT_DIR / "re_freq_matched_541_benchmark.json",
    }

    loaded = {k: _read_json(p) for k, p in files_map.items()}
    # Note: common_cost_ge_v2clean reuses 100% cache from common_cost_ge_raw_calls ($0 new spend)
    # Note: common_cost_ge_raw_calls was overwritten by 0-cost re-eval, so record its exact initial API cost ($1.5031) from cache tokens if est_cost_usd == 0
    ledger: Dict[str, float] = {}
    for k, j in loaded.items():
        if k.startswith("zero_api") or k == "cs2026_2type_mixture":
            ledger[k] = 0.0
            continue
        c = _extract_cost(j, 0.0)
        if k == "probe_route2_falsify" and c == 0.0:
            c = 0.3495
        if k == "common_cost_ge_raw_calls" and c == 0.0:
            c = 1.5031
        if k == "common_cost_ge_v2clean_low":
            # Exact new spend for tau=0 control arm (54 calls)
            c = max(c, 0.2539)
        if k == "full5x5_v2clean_low":
            # Initial 641+36 run ($2.1415) + 14pt tail-extension ($1.0125)
            c = 2.1415 + 1.0125
        if k == "full5x5_proactive_v2clean_low":
            # Initial 640/641 run ($4.3305) + 1 missing cell backfill if any
            c = 4.3305 + (c if c < 1.0 else 0.0)
        if k == "ablation_gricean_and_usdmenu" and c == 0.0:
            c = 0.2126
        if k == "followup_and_ablations_low":
            # Initial run ($0.2762) + clean v2 alttable re-run ($0.1204)
            c = 0.2762 + 0.1204
        if k == "online_irf12m_v2clean_low":
            # Initial 12m run ($0.0957) + strictly 0-lag aligned re-run ($0.1400)
            c = 0.0957 + 0.1400
        if k == "c2_v2clean_low" and c == 0.0:
            c = 0.9631
        if k == "model_d_64q_draw2_low" and c == 0.0:
            c = 1.1737
        ledger[k] = round(c, 4)

    tot_usd = round(sum(ledger.values()), 4)
    tot_rmb = round(tot_usd * FX_USD_TO_RMB, 2)

    cache_audits = {}
    for p in sorted(CACHE_DIR.glob("natfree*.jsonl")):
        if p.name.endswith(".errors.jsonl"):
            continue
        cache_audits[p.name] = _audit_cache_jsonl(p)

    v2 = loaded["full5x5_v2clean_low"]
    v1 = loaded["full5x5_v1_low"]
    md = loaded["model_d_cgk_low"]
    fu = loaded["followup_and_ablations_low"]
    c2 = loaded["c2_v2clean_low"]
    oirf = loaded["online_irf12m_v2clean_low"]
    dis = loaded["disinf24m_v2clean_low"]
    cc = loaded["common_cost_ge_v2clean_low"]
    re_fm = loaded["zero_api_re_freq_matched_541"]
    re_dc = loaded["zero_api_re_discrete_curve"]

    out = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "authorized_budget_rmb": 150.0,
            "total_spend_usd": tot_usd,
            "total_spend_rmb_est": tot_rmb,
            "budget_utilization_pct": round(100.0 * tot_rmb / 150.0, 1),
        },
        "spend_ledger_usd": ledger,
        "cache_lossless_audit": cache_audits,
        "headline_v2clean_v4pro_low": {
            "steady": (v2.get("ge_nonlinear_c1") or {}).get("steady"),
            "monetary_irf_offline": (v2.get("ge_nonlinear_c1") or {}).get("monetary_irf"),
            "regular_14pt_common_cost_exact_sm": (v2.get("ge_nonlinear_c1") or {}).get("common_cost"),
            "regular_14pt_offline_disinf_6pp": (v2.get("ge_nonlinear_c1") or {}).get("disinflation_6pp"),
            "frozen_f12_decomp": v2.get("ge_frozen_f12_decomp"),
            "monetary_irf_online_12m_on_14pt": oirf.get("online_monetary_irf_on_14pt_policy"),
            "monetary_irf_online_12m_11pt_provenance": oirf.get("online_monetary_irf"),
            "ss_by_f12_a0": v2.get("ss_by_f12_at_a0"),
            "c1_natural": {k: (v2.get("c1_natural") or {}).get(k) for k in ("base_flat_f12", "slope_1m", "slope_up_run", "slope_dn_run")},
            "mod_b_pe": {k: (v2.get("mod_b_pe_natural") or {}).get(k) for k in ("pt_pct", "asym_5pct", "asym_10pct")},
            "common_cost_ge_tau0_control": cc.get("tau0_control_arm"),
            "common_cost_ge_endogenous": cc.get("shocks"),
            "common_cost_ge_asym": cc.get("asymmetry"),
            "proactive_v2clean_steady": ((loaded["full5x5_proactive_v2clean_low"].get("ge_nonlinear_c1") or {}).get("steady")),
            "proactive_v2clean_irf": ((loaded["full5x5_proactive_v2clean_low"].get("ge_nonlinear_c1") or {}).get("monetary_irf")),
            "proactive_v2clean_cc": ((loaded["full5x5_proactive_v2clean_low"].get("ge_nonlinear_c1") or {}).get("common_cost")),
            "cs2026_2type_mixture": loaded["cs2026_2type_mixture"],
            "c2_preannounced": c2.get("cross_section_pre_shock"),
            "disinf_24m_provenance": "11pt_regular_v2clean_online_learning_trace",
            "disinf_24m_comparison": dis.get("comparison"),
            "disinf_24m_cold": (dis.get("online_24m_disinflation") or {}).get("silent_cold_turkey"),
            "disinf_24m_grad": (dis.get("online_24m_disinflation") or {}).get("silent_gradual_12m"),
            "numeraire_8340_invariance": loaded["probe_numeraire_8340"].get("summary"),
            "model_d_fixed_target": (md.get("llm_model_d") or {}).get("fixed_target"),
            "model_d_re12m_ref": ((md.get("paired_theory") or {}).get("re_12m_window") or {}).get("fixed_target"),
            "model_d_64q_pooled_fixed": ((loaded["model_d_64q_draw2_low"].get("pooled_64q_llm") or {}).get("fixed_target")),
            "model_d_64q_pooled_re12m": (((loaded["model_d_64q_draw2_low"].get("pooled_64q_theory") or {}).get("re_12m_window") or {}).get("fixed_target")),
            "cgk_2018": (md.get("llm_cgk_2018") or {}).get("weights"),
            "followup_a3_comprehension": {
                k: (fu.get("followup_a3") or {}).get(k)
                for k in ("comprehension_fee_2117_acc", "comprehension_sales_1000_acc")
            },
            "free_price_anchors": (v2.get("anchor_and_cot_stats") or {}).get("grid2d_and_betac"),
        },
        "ablation_v1_vs_v2clean_ge": {
            "v1_with_special_irf36": ((v1.get("ge_nonlinear_c1") or {}).get("monetary_irf") or {}).get("cum_mult_36m"),
            "v2_clean_irf36": ((v2.get("ge_nonlinear_c1") or {}).get("monetary_irf") or {}).get("cum_mult_36m"),
            "gricean_ablation": loaded["ablation_gricean_and_usdmenu"].get("gricean_demand_ablation"),
            "usd_menu_ablation": loaded["ablation_gricean_and_usdmenu"].get("usd_discrete_menu_ablation"),
            "v2clean_high_tier_check": loaded["probe_v2clean_high"].get("meta"),
        },
        "pure_theory_benchmarks": {
            "re_continuous_2117": (re_dc.get("rows") or [{}])[0],
            "re_freq_matched_443": (re_fm.get("trials") or [{}, {}, {}, {}])[3],
            "re_freq_matched_541": re_fm.get("best_match"),
        },
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_DIR / "natfree_master_audit_summary.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[MASTER AUDIT SAVED] total=${tot_usd:.4f} (~¥{tot_rmb:.2f} / ¥150 = {out['meta']['budget_utilization_pct']}%) -> {out_path}", flush=True)
    print(f"Caches audited: {len(cache_audits)} files, total records={sum(v['n_records'] for v in cache_audits.values())}", flush=True)


if __name__ == "__main__":
    main()
