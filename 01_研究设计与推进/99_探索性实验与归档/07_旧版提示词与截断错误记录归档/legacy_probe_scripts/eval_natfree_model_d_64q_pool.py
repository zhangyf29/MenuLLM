"""
MenuLLM — 口语化 Model D rho099 扩展至 64 季度 (2x32Q 独立样本池化, 512 企业-季度)
===================================================================================
完全复用 Draw 1 (seed=20261221, 256 次已缓存, $0.00)，仅新增 Draw 2 (seed=20261222, 256 次, ~$1.15)，
在 64 季度大样本下检验 BGMS (2020) 共识 β_CG vs 个体 β_ind_FE 与精确有限窗 re_12m_window 的差异。
"""

from __future__ import annotations

import json
import pathlib
import sys
import time
from typing import Any, Callable, Dict, List, Tuple

import numpy as np

CODE_DIR = pathlib.Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from behavioral_ge_solver import (
    DEFAULT_M_COG_MONTHLY,
    DEFAULT_THETA_DIAG,
    MODEL_C_RHO099_RHO_Z,
    MODEL_C_RHO099_SIGMA_ETA,
    MODEL_C_RHO099_SIGMA_U,
)
from info_micro_solver import InfoMicroParams, solve_dual_kalman
from llm_client import CachedGeminiClient, LLMRequest
from prompts_natural import (
    DEFAULT_MENU_COST_USD,
    build_natural_model_d_user_prompt,
    build_natural_system_prompt,
    make_free_model_d_validator,
)
from run_deepseek_natural_explore import OUT_EXPLORE_DIR, _run_concurrent_with_validators
from run_deepseek_natural_stage2_anomalies import (
    _eval_model_d_panel_robust,
    _re_exact_12m_window_forecasts,
)


def _gen_draw(seed: int, n_quarters: int = 32, n_firms: int = 8, hist_window: int = 12):
    p_d = InfoMicroParams(
        pi_bar=0.0028, rho_z=MODEL_C_RHO099_RHO_Z,
        sigma_u=MODEL_C_RHO099_SIGMA_U, sigma_eta=MODEL_C_RHO099_SIGMA_ETA, sigma_eps=0.0038,
    )
    kal_d = solve_dual_kalman(p_d)
    rng = np.random.default_rng(seed)
    burn_d = 60
    n_tot = burn_d + n_quarters * 3 + 20
    z_d = np.empty(n_tot, dtype=np.float64)
    pi_d = np.empty(n_tot, dtype=np.float64)
    z_cur = p_d.pi_bar
    for t in range(n_tot):
        z_cur = (1.0 - p_d.rho_z) * p_d.pi_bar + p_d.rho_z * z_cur + p_d.sigma_u * rng.standard_normal()
        z_d[t] = z_cur
        pi_d[t] = z_cur + p_d.sigma_eta * rng.standard_normal()
    s_d = z_d[:, None] + p_d.sigma_eps * rng.standard_normal((n_tot, n_firms))
    realized_12m = np.array([float(np.sum(pi_d[t + 1 : t + 13])) * 100.0 for t in range(n_tot - 12)], dtype=np.float64)
    q_times = np.arange(burn_d, burn_d + n_quarters * 3, 3)
    realized_q = realized_12m[q_times]

    f12_w12, fm4_w12 = _re_exact_12m_window_forecasts(pi_d, s_d, q_times, p_d, hist_window=hist_window)
    theory = {"re_12m_window": (f12_w12, fm4_w12)}
    for pname, th_d, m_c in (
        ("re_full", 0.0, 1.0),
        ("diag_05", DEFAULT_THETA_DIAG, 1.0),
        ("cog_085", 0.0, DEFAULT_M_COG_MONTHLY),
        ("diag_cog_05_085", 0.5, DEFAULT_M_COG_MONTHLY),
    ):
        z_hat = np.full((n_tot, n_firms), p_d.pi_bar, dtype=np.float64)
        z_act = np.full((n_tot, n_firms), p_d.pi_bar, dtype=np.float64)
        for t in range(1, n_tot):
            zp = (1.0 - p_d.rho_z) * p_d.pi_bar + p_d.rho_z * z_hat[t - 1]
            inn = kal_d.K_pi * (pi_d[t] - zp) + kal_d.K_s * (s_d[t] - zp)
            z_hat[t] = zp + inn
            z_act[t] = z_hat[t] + th_d * inn
        rho_eff = m_c * p_d.rho_z
        mult12 = rho_eff * (1.0 - rho_eff ** 12) / (1.0 - rho_eff)
        f12_all = (12.0 * p_d.pi_bar + mult12 * (z_act - p_d.pi_bar)) * 100.0
        fm4_all = (12.0 * p_d.pi_bar + (rho_eff ** 3) * mult12 * (z_act - p_d.pi_bar)) * 100.0
        theory[pname] = (f12_all[q_times], fm4_all[q_times])
    return pi_d, s_d, q_times, realized_q, theory


def _block_nw_slope_se(x_blocks: List[np.ndarray], y_blocks: List[np.ndarray], demean_draw: bool = False, max_lag: int = 4) -> Tuple[float, float, float]:
    """分块 Newey-West（绝不跨独立抽样接缝计算自协方差），可选组内去均值（draw FE 消除辛普森悖论）。"""
    xs, ys = [], []
    if demean_draw:
        for xb, yb in zip(x_blocks, y_blocks):
            xs.append(xb - np.mean(xb))
            ys.append(yb - np.mean(yb))
    else:
        mx = float(np.mean(np.concatenate(x_blocks)))
        my = float(np.mean(np.concatenate(y_blocks)))
        for xb, yb in zip(x_blocks, y_blocks):
            xs.append(xb - mx)
            ys.append(yb - my)
    x_all = np.concatenate(xs)
    y_all = np.concatenate(ys)
    n = x_all.size
    sxx = float(np.dot(x_all, x_all))
    if sxx <= 1e-18:
        return 0.0, float("nan"), float("nan")
    b = float(np.dot(x_all, y_all) / sxx)
    e_all = y_all - b * x_all
    dof = max(n - (len(x_blocks) + 1 if demean_draw else 2), 1)
    se_ols = float(np.sqrt(max(float(np.dot(e_all, e_all)) / dof / sxx, 0.0)))
    # Block-diagonal Bartlett kernel strictly within each independent draw
    s_hat = 0.0
    for xb, yb in zip(xs, ys):
        eb = yb - b * xb
        sc = xb * eb
        s_hat += float(np.dot(sc, sc))
        L = min(max_lag, xb.size - 2)
        for lag in range(1, L + 1):
            w = 1.0 - lag / (L + 1.0)
            s_hat += 2.0 * w * float(np.dot(sc[lag:], sc[:-lag]))
    dof_adj = n / dof
    se_nw = float(np.sqrt(max(dof_adj * s_hat / (sxx * sxx), 0.0)))
    return b, se_ols, se_nw


def _block_panel_cluster_dk(rev_blocks: List[np.ndarray], err_blocks: List[np.ndarray], draw_firm_fe: bool = True, dk_lag: int = 4) -> Dict[str, float]:
    """严格 16 企业 draw-firm FE + 分块季度聚类与分块 Driscoll-Kraay SE（零跨抽样接缝桥接）。"""
    Xs, Ys = [], []
    if draw_firm_fe:
        # Each draw's 8 firms are distinct independent firms -> 16 draw-firm FEs!
        for rb, eb in zip(rev_blocks, err_blocks):
            Xs.append(rb - np.mean(rb, axis=0, keepdims=True))
            Ys.append(eb - np.mean(eb, axis=0, keepdims=True))
    else:
        mr = float(np.mean(np.vstack(rev_blocks)))
        me = float(np.mean(np.vstack(err_blocks)))
        for rb, eb in zip(rev_blocks, err_blocks):
            Xs.append(rb - mr)
            Ys.append(eb - me)
    X_all = np.vstack(Xs)
    Y_all = np.vstack(Ys)
    T_tot, N = X_all.shape
    n_firms_tot = len(rev_blocks) * N
    sxx = float(np.sum(X_all * X_all))
    if sxx <= 1e-18:
        return {"beta": 0.0, "se_ols": float("nan"), "se_cluster_q": float("nan"), "se_dk": float("nan")}
    b = float(np.sum(X_all * Y_all) / sxx)
    E_all = Y_all - b * X_all
    dof = max(T_tot * N - (n_firms_tot + 1 if draw_firm_fe else 2), 1)
    se_ols = float(np.sqrt(max(float(np.sum(E_all * E_all)) / dof / sxx, 0.0)))

    # Quarter-clustered & block-diagonal Driscoll-Kraay strictly within each independent draw
    s_cl, s_dk = 0.0, 0.0
    for Xb, Yb in zip(Xs, Ys):
        Eb = Yb - b * Xb
        S_t = np.sum(Xb * Eb, axis=1)
        s_cl += float(np.dot(S_t, S_t))
        s_dk += float(np.dot(S_t, S_t))
        L = min(dk_lag, S_t.size - 2)
        for lag in range(1, L + 1):
            w = 1.0 - lag / (L + 1.0)
            s_dk += 2.0 * w * float(np.dot(S_t[lag:], S_t[:-lag]))
    c_adj = T_tot / max(T_tot - 1, 1)
    se_cl = float(np.sqrt(max(c_adj * s_cl / (sxx * sxx), 0.0)))
    se_dk = float(np.sqrt(max(c_adj * s_dk / (sxx * sxx), 0.0)))
    return {
        "beta": round(b, 4),
        "se_ols": round(se_ols, 4),
        "se_cluster_q": round(se_cl, 4),
        "se_dk": round(se_dk, 4),
    }


def _pool_panel_eval(draws: List[Tuple[np.ndarray, np.ndarray, np.ndarray]]) -> Dict[str, Any]:
    """严格跨独立抽样池化：16 个独立 draw-firm FE + 分块 NW4/DK4 + 同报含/不含 draw FE 的 beta_CG 杜绝辛普森悖论。"""
    def _block(use_fixed: bool) -> Dict[str, Any]:
        cg_rev_b, cg_fe_b = [], []
        ind_rev_b, ind_fe_b = [], []
        for f12_m, fm4_m, real_q in draws:
            f_cur = f12_m[1:]
            f_prev = fm4_m[:-1] if use_fixed else f12_m[:-1]
            r_t = real_q[1:]
            rev_i = f_cur - f_prev
            fe_i = r_t[:, None] - f_cur
            cg_rev_b.append(np.mean(rev_i, axis=1))
            cg_fe_b.append(r_t - np.mean(f_cur, axis=1))
            ind_rev_b.append(rev_i)
            ind_fe_b.append(fe_i)
        cg_b_raw, cg_ols_raw, cg_nw_raw = _block_nw_slope_se(cg_rev_b, cg_fe_b, demean_draw=False, max_lag=4)
        cg_b_fe, cg_ols_fe, cg_nw_fe = _block_nw_slope_se(cg_rev_b, cg_fe_b, demean_draw=True, max_lag=4)
        pool = _block_panel_cluster_dk(ind_rev_b, ind_fe_b, draw_firm_fe=False, dk_lag=4)
        fe16 = _block_panel_cluster_dk(ind_rev_b, ind_fe_b, draw_firm_fe=True, dk_lag=4)
        return {
            "n_transitions_q": int(sum(x.size for x in cg_rev_b)),
            "n_firm_q": int(sum(x.size for x in ind_rev_b)),
            "n_firm_fe": int(len(draws) * ind_rev_b[0].shape[1]),
            "beta_cg_within_draw_fe": round(cg_b_fe, 4),
            "beta_cg_within_draw_se_nw4": round(cg_nw_fe, 4),
            "beta_cg_pooled_no_fe": round(cg_b_raw, 4),
            "beta_cg_pooled_se_nw4": round(cg_nw_raw, 4),
            "beta_cg": round(cg_b_fe, 4),
            "beta_cg_se_ols": round(cg_ols_fe, 4),
            "beta_cg_se_nw4": round(cg_nw_fe, 4),
            "beta_ind_pooled": pool["beta"],
            "beta_ind_pooled_se_cluster_q": pool["se_cluster_q"],
            "beta_ind_pooled_se_dk4": pool["se_dk"],
            "beta_ind_fe": fe16["beta"],
            "beta_ind_fe_se_ols": fe16["se_ols"],
            "beta_ind_fe_se_cluster_q": fe16["se_cluster_q"],
            "beta_ind_fe_se_dk4": fe16["se_dk"],
        }

    return {
        "fixed_target": _block(True),
        "rolling_window": _block(False),
    }


def main() -> None:
    t0 = time.perf_counter()
    model, tl = "deepseek-v4-pro", "LOW"
    tag = f"{model.replace('/', '_')}_{tl.lower()}"
    print(f"=== [natfree-model-d-64q] {model} ({tl}) | Reuse Draw 1 (32Q) + Run Draw 2 (32Q, 256 calls) ===", flush=True)

    sys_md = build_natural_system_prompt(DEFAULT_MENU_COST_USD, mode="model_d")
    val_md = make_free_model_d_validator(100.0)
    c1 = CachedGeminiClient(model=model, cache_name=f"natfree_model_d_cgk_{tag}", timeout=300, max_retries=2)
    c2 = CachedGeminiClient(model=model, cache_name=f"natfree_model_d_draw2_{tag}", timeout=300, max_retries=2)

    llm_draws = []
    theory_draws: Dict[str, List[Tuple[np.ndarray, np.ndarray, np.ndarray]]] = {}
    draw_summaries = {}
    for d_idx, (seed, client, prefix) in enumerate([(20261221, c1, "NFMD"), (20261222, c2, "NFMD2")]):
        pi_d, s_d, q_times, realized_q, theory = _gen_draw(seed)
        items: List[Tuple[LLMRequest, Callable[[Dict[str, Any]], bool]]] = []
        for iq, t_idx in enumerate(q_times):
            pi_win = [round(float(pi_d[t_idx - 11 + j]) * 100.0, 2) for j in range(12)]
            for fi in range(8):
                s_win = [round(float(s_d[t_idx - 11 + j, fi]) * 100.0, 2) for j in range(12)]
                up_d = build_natural_model_d_user_prompt(pi_win, s_win, DEFAULT_MENU_COST_USD)
                items.append((LLMRequest(f"{prefix}_q{iq:02d}_f{fi}", sys_md, up_d, rep_idx=0, thinking_level=tl), val_md))
        recs = _run_concurrent_with_validators(client, items, workers=80, label=f"ModelD-Draw{d_idx+1}")
        by_id = {r["task_id"]: r for r in recs}
        f12_m = np.full((32, 8), 3.36, dtype=np.float64)
        fm4_m = np.full((32, 8), 3.36, dtype=np.float64)
        ok = 0
        for iq in range(32):
            for fi in range(8):
                r = by_id.get(f"{prefix}_q{iq:02d}_f{fi}")
                if r and r.get("ok") and r.get("parsed"):
                    ok += 1
                    f12_m[iq, fi] = float(r["parsed"]["expected_inflation_12m_pct"])
                    fm4_m[iq, fi] = float(r["parsed"]["expected_inflation_m4_to_m15_pct"])
        llm_draws.append((f12_m, fm4_m, realized_q))
        draw_summaries[f"draw{d_idx+1}_seed{seed}"] = {
            "ok_rate": round(ok / 256.0, 4),
            "llm": _eval_model_d_panel_robust(f12_m, fm4_m, realized_q)["fixed_target"],
            "re_12m_window": _eval_model_d_panel_robust(theory["re_12m_window"][0], theory["re_12m_window"][1], realized_q)["fixed_target"],
        }
        for tn, (tf12, tfm4) in theory.items():
            theory_draws.setdefault(tn, []).append((tf12, tfm4, realized_q))

    pooled_llm = _pool_panel_eval(llm_draws)
    pooled_theory = {tn: _pool_panel_eval(dlist) for tn, dlist in theory_draws.items()}
    out = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "model": model, "thinking_level": tl,
            "n_quarters_total": 64, "n_firms": 8,
            "draw1_api_stats": dict(c1.stats),
            "draw2_api_stats": dict(c2.stats),
            "total_new_cost_usd": round(c1.stats["est_cost_usd"] + c2.stats["est_cost_usd"], 4),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "by_draw": draw_summaries,
        "pooled_64q_llm": pooled_llm,
        "pooled_64q_theory": pooled_theory,
    }
    OUT_EXPLORE_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUT_EXPLORE_DIR / f"natfree_model_d_64q_pooled_{tag}.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    ft = pooled_llm["fixed_target"]
    ft_re = pooled_theory["re_12m_window"]["fixed_target"]
    print(
        f"\n[Model D 64Q Pooled DONE] LLM fixed: beta_CG={ft['beta_cg']:+.3f} (NW4 {ft['beta_cg_se_nw4']:.3f}), "
        f"beta_ind_FE={ft['beta_ind_fe']:+.3f} (clQ {ft['beta_ind_fe_se_cluster_q']:.3f}, DK4 {ft['beta_ind_fe_se_dk4']:.3f}) | "
        f"re_12m_window: beta_CG={ft_re['beta_cg']:+.3f} (NW4 {ft_re['beta_cg_se_nw4']:.3f}), "
        f"beta_ind_FE={ft_re['beta_ind_fe']:+.3f} (DK4 {ft_re['beta_ind_fe_se_dk4']:.3f}) | "
        f"new_cost=${out['meta']['total_new_cost_usd']:.4f} -> {out_path}",
        flush=True,
    )


if __name__ == "__main__":
    main()
