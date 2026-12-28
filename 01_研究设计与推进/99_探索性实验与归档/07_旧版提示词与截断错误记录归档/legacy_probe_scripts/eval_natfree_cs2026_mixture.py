"""
MenuLLM — Coppola & Schaab (2026) 双类型异质企业一般均衡混合校准 (Zero-API)
===========================================================================
将同一模型 deepseek-v4-pro (LOW, v2-clean) 下的两类企业经理人：
  - Type 1: regular   (典型普通经理)
  - Type 2: proactive (高敏感前瞻经理，对齐 CS 2026 top quartile responsiveness)
放入严格精确的两群体异质 CES 一般均衡 Young 2D 引擎：
  [(1 - lam) * int p_reg^(1-theta) + lam * int p_pro^(1-theta)]^(1/(1-theta)) = 1
仅校准唯一人口权重 lam in [0, 1] 匹配 NS (2010) 经验稳态月频 8.70%，
随后在全套非目标样本外矩（|dp|、上调占比、峰度 Kurt、V(C)、货币 IRF 36m/60m/HL、
共同成本不对称 ±5%/±10%）上检验双类型混合的表现。
"""

from __future__ import annotations

import json
import math
import pathlib
import sys
import time
from typing import Any, Dict, Optional, Tuple

import numpy as np

CODE_DIR = pathlib.Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from behavioral_ge_solver import _compute_half_life, model_c_rho099_params
from ge_4d_persistent_solver import (
    _interp2_surf,
    _solve_period_clearing,
    _tauchen_1d,
    compute_steady_state,
    solve_public_kalman,
)
from llm_client import CACHE_DIR
from prompts_natural import DEFAULT_MENU_COST_USD
from run_deepseek_natural_explore import (
    CONT_MENU_ARR,
    OUT_EXPLORE_DIR,
    ContinuousFreeGrid2DPolicy,
    _extract_ss_params_continuous_pav,
)
from sim_harness import (
    GRID2D_A,
    GRID2D_F12,
    GRID2D_GAP_11,
    NonlinearC1Exp,
    _interp_ss_at_f12_a,
    _precompute_a_interp,
    _young_2d_price_residual,
    _young_2d_push_and_moments,
    load_ge_v3_solution,
)


def _load_v2clean_policy(manager_type: str = "regular") -> Tuple[ContinuousFreeGrid2DPolicy, Any, Tuple[np.ndarray, np.ndarray, np.ndarray], Dict[str, Any]]:
    mgr_tag = f"_{manager_type}" if manager_type != "regular" else ""
    tag = f"deepseek-v4-pro_low{mgr_tag}_v2clean"
    f2d_path = OUT_EXPLORE_DIR / f"natfree_full5x5_{tag}.json"
    if not f2d_path.exists():
        raise FileNotFoundError(f"Missing {f2d_path}")
    f2d = json.loads(f2d_path.read_text(encoding="utf-8"))
    beta_c_used = float(f2d["beta_c_detail"]["used_beta_c"])
    c1 = f2d["c1_natural"]

    re_sol, _ = load_ge_v3_solution("re")
    p_ref = re_sol.sol.params
    ref_G = (re_sol.sol.G_surf, re_sol.sol.z_grid, re_sol.sol.rad_grid)

    cache_path = CACHE_DIR / f"natfree_grid2d_{tag}.jsonl"
    by_id: Dict[str, list] = {}
    for line in cache_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r.get("ok") and r.get("parsed"):
            by_id.setdefault(r["task_id"], []).append(r)

    from run_deepseek_natural_explore import GRID2D_GAP_14_EXT
    use_ext = "NF_G2_f3.36_a+0.000_g+0.170" in by_id
    gap_use = GRID2D_GAP_14_EXT if use_ext else GRID2D_GAP_11
    dps_tensor = [[[[] for _ in range(len(gap_use))] for _ in range(len(GRID2D_A))] for _ in range(len(GRID2D_F12))]
    for jf, f12 in enumerate(GRID2D_F12):
        for ja, a_val in enumerate(GRID2D_A):
            for jg, gap_val in enumerate(gap_use):
                cid = f"NF_G2_f{float(f12):.2f}_a{float(a_val):+.3f}_g{float(gap_val):+.3f}"
                p0 = 100.0 * math.exp(float(gap_val) - float(a_val))
                for r in by_id.get(cid, []):
                    adj = int(r["parsed"]["adjust_price"])
                    pn = float(r["parsed"]["new_price_usd"])
                    dps_tensor[jf][ja][jg].append(0.0 if adj == 0 else math.log(pn / p0))

    ss_params = _extract_ss_params_continuous_pav(gap_use, dps_tensor)
    p_mc = model_c_rho099_params(psi_rev=DEFAULT_MENU_COST_USD / 100_000.0)
    ss_mc = compute_steady_state(p_mc)
    exp_nl = NonlinearC1Exp(
        p_ref,
        slope_1m=float(c1["slope_1m"]),
        slope_up_run=float(c1["slope_up_run"]),
        slope_dn_run=float(c1["slope_dn_run"]),
        f12_base_pct=float(c1["base_flat_f12"]),
    )
    pol = ContinuousFreeGrid2DPolicy(
        name=f"DS-v2clean-{manager_type}",
        f12_grid=GRID2D_F12, a_grid=GRID2D_A, gap_grid=gap_use,
        ss_params=ss_params, params=p_mc, ss=ss_mc, exp_model=exp_nl, beta_c=beta_c_used,
    )
    return pol, p_ref, ref_G, f2d


def simulate_two_type_mixture_path(
    pol_reg: ContinuousFreeGrid2DPolicy,
    pol_pro: ContinuousFreeGrid2DPolicy,
    lam_pro: float,
    dS_path: np.ndarray,
    common_cost_path: Optional[np.ndarray] = None,
    n_burn: int = 150,
    n_rp_hist: int = 321,
    ref_G_surf: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None,
) -> Dict[str, np.ndarray]:
    """严格精确双群体异质 CES 一般均衡 Young 2D 模拟。"""
    p = pol_reg.params
    ss = pol_reg.ss
    kal = solve_public_kalman(p)
    sigma_a = p.sigma_nu / math.sqrt(1.0 - p.rho_a ** 2)
    a_hist = np.linspace(-2.5 * sigma_a, 2.5 * sigma_a, 21)
    Proba = _tauchen_1d(p.rho_a, p.sigma_nu, a_hist)
    rp_hist = np.linspace(-0.45, 0.45, n_rp_hist)
    a_idx, a_w = _precompute_a_interp(a_hist, pol_reg.a_grid)

    pi_a = np.ones(21, dtype=np.float64) / 21.0
    for _ in range(500):
        pi_a = pi_a @ Proba
    Q_reg = np.zeros((21, n_rp_hist), dtype=np.float64)
    Q_reg[:, n_rp_hist // 2] = pi_a
    Q_pro = Q_reg.copy()

    T = int(dS_path.shape[0])
    tau_arr = np.zeros(T, dtype=np.float64) if common_cost_path is None else np.asarray(common_cost_path, dtype=np.float64)
    full_ds = np.concatenate([np.full(n_burn, p.mu), np.asarray(dS_path, dtype=np.float64)])
    full_tau = np.concatenate([np.zeros(n_burn), tau_arr])
    T_full = n_burn + T

    log_S, log_P, z_hat = ss.log_C_ss, 0.0, p.mu
    pi_hist_6 = np.full(6, p.mu, dtype=np.float64)
    ds_hist_6 = np.full(6, p.mu, dtype=np.float64)
    w_reg, w_pro = 1.0 - float(lam_pro), float(lam_pro)
    one_m_th = 1.0 - p.theta

    out_keys = ("c", "pi", "log_P", "freq", "mean_abs_dp", "frac_up", "sum_dp2", "sum_dp4", "clear_err")
    hist = {k: np.empty(T_full, dtype=np.float64) for k in out_keys}

    for t in range(T_full):
        Qa_reg = Proba.T @ Q_reg
        Qa_pro = Proba.T @ Q_pro
        ds_t = float(full_ds[t])
        tau_t = float(full_tau[t])
        log_S += ds_t
        z_pred = (1.0 - p.rho_z) * p.mu + p.rho_z * z_hat
        z_hat = z_pred + kal.K_S * (ds_t - z_pred)
        ds_hist_6 = np.roll(ds_hist_6, -1)
        ds_hist_6[-1] = ds_t

        f12_r = float(pol_reg.exp_model.predict_f12_pct(z_hat, pi_hist_6, ds_hist_6))
        f12_p = float(pol_pro.exp_model.predict_f12_pct(z_hat, pi_hist_6, ds_hist_6))

        sLr, sUr, wLr, wUr, gur, gdr = _interp_ss_at_f12_a(
            f12_r, pol_reg.f12_grid, a_idx, a_w, pol_reg.s_L, pol_reg.s_U, pol_reg.w_L, pol_reg.w_U, pol_reg.g_up, pol_reg.g_dn
        )
        sLp, sUp, wLp, wUp, gup, gdp = _interp_ss_at_f12_a(
            f12_p, pol_pro.f12_grid, a_idx, a_w, pol_pro.s_L, pol_pro.s_U, pol_pro.w_L, pol_pro.w_U, pol_pro.g_up, pol_pro.g_dn
        )

        # Exact physical primary-input weight (1-s_m) on exogenous common-cost tau_t
        x_eff_r = (log_S - log_P) + tau_t * ((1.0 - p.sm) / max(pol_reg.beta_c, 1e-6))
        x_eff_p = (log_S - log_P) + tau_t * ((1.0 - p.sm) / max(pol_pro.beta_c, 1e-6))
        pi_guess = float(_interp2_surf(z_hat, log_S - log_P + tau_t, *ref_G_surf)) if ref_G_surf is not None else p.mu

        def _res_mix(pi_c: float) -> float:
            r_r = _young_2d_price_residual(
                pi_c, Qa_reg, a_hist, rp_hist, sLr, sUr, wLr, wUr, gur, gdr,
                CONT_MENU_ARR, x_eff_r, ss.log_C_ss, pol_reg.beta_c, p.theta,
            )
            r_p = _young_2d_price_residual(
                pi_c, Qa_pro, a_hist, rp_hist, sLp, sUp, wLp, wUp, gup, gdp,
                CONT_MENU_ARR, x_eff_p, ss.log_C_ss, pol_pro.beta_c, p.theta,
            )
            agg = w_reg * math.exp(one_m_th * r_r) + w_pro * math.exp(one_m_th * r_p)
            return math.log(max(agg, 1e-300)) / one_m_th

        pi_star = _solve_period_clearing(_res_mix, pi_guess)
        c_err = abs(_res_mix(pi_star))
        Q_reg, fr_r, sa_r, su_r, _, s2_r, s4_r = _young_2d_push_and_moments(
            pi_star, Qa_reg, a_hist, rp_hist, sLr, sUr, wLr, wUr, gur, gdr,
            CONT_MENU_ARR, x_eff_r, ss.log_C_ss, pol_reg.beta_c,
        )
        Q_pro, fr_p, sa_p, su_p, _, s2_p, s4_p = _young_2d_push_and_moments(
            pi_star, Qa_pro, a_hist, rp_hist, sLp, sUp, wLp, wUp, gup, gdp,
            CONT_MENU_ARR, x_eff_p, ss.log_C_ss, pol_pro.beta_c,
        )
        freq_t = w_reg * fr_r + w_pro * fr_p
        s_abs = w_reg * sa_r + w_pro * sa_p
        s_up = w_reg * su_r + w_pro * su_p
        s_dp2 = w_reg * s2_r + w_pro * s2_p
        s_dp4 = w_reg * s4_r + w_pro * s4_p

        log_P += pi_star
        c_t = log_S - log_P
        pi_hist_6 = np.roll(pi_hist_6, -1)
        pi_hist_6[-1] = pi_star

        hist["c"][t] = c_t
        hist["pi"][t] = pi_star
        hist["log_P"][t] = log_P
        hist["freq"][t] = freq_t
        hist["mean_abs_dp"][t] = s_abs / freq_t if freq_t > 1e-12 else 0.0
        hist["frac_up"][t] = s_up / freq_t if freq_t > 1e-12 else 0.5
        hist["sum_dp2"][t] = s_dp2
        hist["sum_dp4"][t] = s_dp4
        hist["clear_err"][t] = c_err

    res = {k: v[n_burn:].copy() for k, v in hist.items()}
    res["log_P"] = res["log_P"] - hist["log_P"][n_burn - 1]
    return res


def eval_mixture(pol_reg, pol_pro, p_ref, ref_G, lam_pro: float, T_steady: int = 600, burn: int = 120) -> Dict[str, Any]:
    rng = np.random.default_rng(202601)
    T_tot = T_steady + burn
    u_eps = rng.standard_normal(T_tot)
    eta_eps = rng.standard_normal(T_tot)
    freq_all, dp_all, up_all, c_all, err_all = [], [], [], [], []
    sum_f, sum_dp2, sum_dp4 = 0.0, 0.0, 0.0
    for sign in (1.0, -1.0):
        dS = np.empty(T_tot, dtype=np.float64)
        zt = p_ref.mu
        for t in range(T_tot):
            zt = (1.0 - p_ref.rho_z) * p_ref.mu + p_ref.rho_z * zt + sign * p_ref.sigma_u * u_eps[t]
            dS[t] = zt + sign * p_ref.sigma_eta * eta_eps[t]
        sim = simulate_two_type_mixture_path(pol_reg, pol_pro, lam_pro, dS, n_burn=150, ref_G_surf=ref_G)
        freq_all.append(sim["freq"][burn:])
        dp_all.append(sim["mean_abs_dp"][burn:])
        up_all.append(sim["frac_up"][burn:])
        c_all.append(sim["c"][burn:])
        err_all.append(sim["clear_err"][burn:])
        sum_f += float(np.sum(sim["freq"][burn:]))
        sum_dp2 += float(np.sum(sim["sum_dp2"][burn:]))
        sum_dp4 += float(np.sum(sim["sum_dp4"][burn:]))

    m2 = sum_dp2 / max(sum_f, 1e-12)
    m4 = sum_dp4 / max(sum_f, 1e-12)
    steady = {
        "freq_monthly_pct": round(float(np.mean(np.concatenate(freq_all))) * 100.0, 3),
        "mean_abs_dp_pct": round(float(np.mean(np.concatenate(dp_all))) * 100.0, 3),
        "frac_up_pct": round(float(np.mean(np.concatenate(up_all))) * 100.0, 2),
        "kurtosis_all2016": round(float(m4 / max(m2 * m2, 1e-18)), 3),
        "var_c_x1e4": round(float(np.var(np.concatenate(c_all), ddof=1)) * 1e4, 4),
        "max_clear_err": float(np.max(np.concatenate(err_all))),
    }

    H = 72
    ds_base = np.full(H, p_ref.mu, dtype=np.float64)
    ds_mon = ds_base.copy()
    ds_mon[0] += 0.01
    yb = simulate_two_type_mixture_path(pol_reg, pol_pro, lam_pro, ds_base, n_burn=150, ref_G_surf=ref_G)
    ym = simulate_two_type_mixture_path(pol_reg, pol_pro, lam_pro, ds_mon, n_burn=150, ref_G_surf=ref_G)
    irf_c = 100.0 * (ym["c"] - yb["c"])
    mon_irf = {
        "impact_pct": round(float(irf_c[0]), 4),
        "cum_mult_12m": round(float(np.sum(irf_c[:12])), 4),
        "cum_mult_36m": round(float(np.sum(irf_c[:36])), 4),
        "cum_mult_60m": round(float(np.sum(irf_c[:60])), 4),
        "cum_pos_60m": round(float(np.sum(np.maximum(irf_c[:60], 0.0))), 4),
        "half_life_months": round(float(_compute_half_life(irf_c)), 3),
        "irf_c_path_24m": [round(float(x), 4) for x in irf_c[:24]],
    }

    pt_h0 = {}
    for lbl, tau in (("+5%", 0.05), ("-5%", -0.05), ("+10%", 0.10), ("-10%", -0.10)):
        ys = simulate_two_type_mixture_path(pol_reg, pol_pro, lam_pro, ds_base, common_cost_path=np.full(H, tau), n_burn=150, ref_G_surf=ref_G)
        pt_h0[lbl] = round(float((ys["log_P"][0] - yb["log_P"][0]) / tau) * 100.0, 2)
    cc = {
        "pt_h0_pct": pt_h0,
        "asym_5pct_h0": round(pt_h0["+5%"] / max(pt_h0["-5%"], 1e-6), 3),
        "asym_10pct_h0": round(pt_h0["+10%"] / max(pt_h0["-10%"], 1e-6), 3),
    }

    # 6pp Disinflation (9.36% -> 3.36%, cold turkey vs 12m gradual)
    mu_lo = p_ref.mu
    mu_hi = mu_lo + 0.06 / 12.0
    n_pre, H_dis = 120, 60
    ds_low_ref = np.full(H_dis, mu_lo, dtype=np.float64)
    y_low_ss = simulate_two_type_mixture_path(pol_reg, pol_pro, lam_pro, ds_low_ref, n_burn=150, ref_G_surf=ref_G)
    c_ss_low = float(y_low_ss["c"][-1])

    dis_out = {}
    for mode_name in ("cold_turkey", "gradual_12m"):
        ds_post = np.full(H_dis, mu_lo, dtype=np.float64)
        if mode_name == "gradual_12m":
            for m in range(12):
                ds_post[m] = mu_hi - (mu_hi - mu_lo) * ((m + 1) / 12.0)
        ds_full = np.concatenate([np.full(n_pre, mu_hi), ds_post])
        ys_d = simulate_two_type_mixture_path(pol_reg, pol_pro, lam_pro, ds_full, n_burn=150, ref_G_surf=ref_G)
        c_pre = float(ys_d["c"][n_pre - 1])
        c_post = ys_d["c"][n_pre:]
        pi_post = ys_d["pi"][n_pre:]
        pre_gap_pp = 100.0 * (c_pre - c_ss_low)
        drop_pp = 100.0 * (c_pre - float(np.min(c_post)))
        # Signed standard SR60 (consistent with run_deepseek_natural_explore.py & stage2)
        cum_loss_signed_ann_pp = float(-np.sum(c_post - c_ss_low)) * 100.0 / 12.0
        sr60 = cum_loss_signed_ann_pp / 6.0
        cum_loss_vs_pre_ann = float(np.sum(np.maximum(c_pre - c_post, 0.0))) * 100.0 / 12.0
        sr60_vs_pre = cum_loss_vs_pre_ann / 6.0
        cum_ex_pi_12m = float(np.sum(pi_post[:12] - mu_lo)) * 100.0
        dis_out[mode_name] = {
            "pre_gap_pp": round(pre_gap_pp, 4),
            "peak_to_trough_drop_pp": round(drop_pp, 4),
            "cum_excess_pi_12m_pp": round(cum_ex_pi_12m, 4),
            "sr_T60": round(sr60, 4),
            "sr_vs_pre_T60": round(sr60_vs_pre, 4),
        }
    dis_out["gradual_over_cold_sr60"] = round(
        dis_out["gradual_12m"]["sr_T60"] / max(dis_out["cold_turkey"]["sr_T60"], 1e-9), 3
    )
    return {
        "lam_proactive": round(lam_pro, 4),
        "steady": steady,
        "monetary_irf": mon_irf,
        "common_cost": cc,
        "disinflation_6pp": dis_out,
    }


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--fixed-lam", type=float, default=None)
    args = ap.parse_args()

    t0 = time.perf_counter()
    pol_reg, p_ref, ref_G, j_reg = _load_v2clean_policy("regular")
    pol_pro, _, _, j_pro = _load_v2clean_policy("proactive")

    f_reg = float(j_reg["ge_nonlinear_c1"]["steady"]["freq_monthly_pct"])
    f_pro = float(j_pro["ge_nonlinear_c1"]["steady"]["freq_monthly_pct"])
    target_freq = 8.70
    print(f"=== [CS 2026 2-Type Mixture] regular freq={f_reg:.2f}%, proactive freq={f_pro:.2f}% | target={target_freq:.2f}% ===", flush=True)

    # Calibrate single scalar lam_pro in [0, 1] on the EXACT STOCHASTIC steady-state path (T=600 antithetic) to match target_freq = 8.70%!
    lam_star = 0.30
    if args.fixed_lam is not None:
        lam_star = float(args.fixed_lam)
    elif (f_reg - target_freq) * (f_pro - target_freq) <= 0 and abs(f_pro - f_reg) > 1e-3:
        rng_c = np.random.default_rng(202601)
        T_c, burn_c = 600, 120
        u_c = rng_c.standard_normal(T_c + burn_c)
        e_c = rng_c.standard_normal(T_c + burn_c)
        ds_pair = []
        for sgn in (1.0, -1.0):
            ds_a = np.empty(T_c + burn_c, dtype=np.float64)
            zt = p_ref.mu
            for t in range(T_c + burn_c):
                zt = (1.0 - p_ref.rho_z) * p_ref.mu + p_ref.rho_z * zt + sgn * p_ref.sigma_u * u_c[t]
                ds_a[t] = zt + sgn * p_ref.sigma_eta * e_c[t]
            ds_pair.append(ds_a)

        def _quick_stoch_freq(lm: float) -> float:
            fs = []
            for ds_a in ds_pair:
                sim = simulate_two_type_mixture_path(pol_reg, pol_pro, lm, ds_a, n_burn=150, ref_G_surf=ref_G)
                fs.append(sim["freq"][burn_c:])
            return float(np.mean(np.concatenate(fs))) * 100.0

        l_lo, l_hi = 0.0, 1.0
        inc = f_pro > f_reg
        for _ in range(9):
            mid = 0.5 * (l_lo + l_hi)
            fm = _quick_stoch_freq(mid)
            print(f"    bisect lam={mid:.4f} -> stoch_freq={fm:.3f}%", flush=True)
            if (fm < target_freq) == inc:
                l_lo = mid
            else:
                l_hi = mid
        lam_star = 0.5 * (l_lo + l_hi)
    else:
        lam_star = 1.0 if abs(f_pro - target_freq) < abs(f_reg - target_freq) else 0.0

    print(f"  Calibrated stochastic lam_proactive = {lam_star:.4f} (evaluating full GE for lam_star, 75/25 top-quartile, and 50/50)...", flush=True)
    res_cal = eval_mixture(pol_reg, pol_pro, p_ref, ref_G, lam_star)
    res_25 = eval_mixture(pol_reg, pol_pro, p_ref, ref_G, 0.25)
    res_50 = eval_mixture(pol_reg, pol_pro, p_ref, ref_G, 0.50)

    out = {
        "meta": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "target_freq_pct": target_freq,
            "regular_freq_pct": f_reg,
            "proactive_freq_pct": f_pro,
            "calibrated_lam_proactive": round(lam_star, 4),
            "elapsed_s": round(time.perf_counter() - t0, 1),
        },
        "calibrated_mixture": res_cal,
        "top_quartile_75_25_mixture": res_25,
        "equal_50_50_mixture": res_50,
    }
    out_path = OUT_EXPLORE_DIR / "natfree_cs2026_2type_mixture_v4pro_low_v2clean.json"
    out_path.write_text(json.dumps(out, indent=2, ensure_ascii=False), encoding="utf-8")
    for lbl, r in [("Calibrated", res_cal), ("75/25", res_25), ("50/50", res_50)]:
        s, m, c, d = r["steady"], r["monetary_irf"], r["common_cost"], r["disinflation_6pp"]
        print(
            f"  [{lbl:10s} lam={r['lam_proactive']:.3f}] freq={s['freq_monthly_pct']:.2f}%, |dp|={s['mean_abs_dp_pct']:.2f}%, "
            f"up={s['frac_up_pct']:.1f}%, Kurt={s['kurtosis_all2016']:.2f}, V(C)={s['var_c_x1e4']:.3f} | "
            f"IRF h0={m['impact_pct']:.3f}%, 12m={m['cum_mult_12m']:+.3f}, 36m={m['cum_mult_36m']:+.3f}, "
            f"60m={m['cum_mult_60m']:+.3f}, HL={m['half_life_months']:.2f}m | ±5%={c['asym_5pct_h0']}x, ±10%={c['asym_10pct_h0']}x | "
            f"Disinf pre_gap={d['cold_turkey']['pre_gap_pp']:+.2f}pp, SR60={d['cold_turkey']['sr_T60']:.3f}/{d['gradual_12m']['sr_T60']:.3f}",
            flush=True,
        )
    print(f"Saved -> {out_path}", flush=True)


if __name__ == "__main__":
    main()
