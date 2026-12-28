"""
MenuLLM — 全套一般均衡与微观信息 RE 基准主控脚本
================================================
统一运行并导出：
- Model A: NS (2010) 2021 勘误单部门一般均衡（均值/中位数 x sm in {0, 0.70}）
- Model B: NS (2010) 2021 勘误多部门一般均衡（6 部门 & 14 部门 x sm in {0, 0.70}）
  主结果为 Track B（修正三处官方代码隐患），同时输出 Track A（官方代码逐字复现）对照。
- Model C: 单部门 4 维持久趋势一般均衡（sm=0.70），base（rho_z=0.90）与 rho099（rho_z=0.99）两种持久成分设定
- Model D: 微观私人信号信息对照（CG 2015 / BGMS 2020 固定目标修正回归 / CGK 2018 RCT）

用法示例：
  python run_all_ge_benchmarks.py --mode dry-run
  python run_all_ge_benchmarks.py --mode model_ab --out-dir E:/_offload_jobs/x/out
  python run_all_ge_benchmarks.py --mode model_c --model-c-variant base
  python run_all_ge_benchmarks.py --mode model_c --model-c-variant rho099
  python run_all_ge_benchmarks.py --mode model_d
  python run_all_ge_benchmarks.py --mode all --model-c-variant both
多台机器分别运行时，各自写入独立 --out-dir，再用 merge 模式合并：
  python run_all_ge_benchmarks.py --mode merge --merge-from dirA dirB ...
"""

from __future__ import annotations

import argparse
import json
import math
import pathlib
import time
from dataclasses import replace

import numpy as np

from ge_4d_persistent_solver import (
    GE4DParams,
    GE4DSolution,
    compute_werning_passthrough,
    forecast_12m_growth,
    forecast_12m_inflation_ge,
    run_dry_unit_tests as dry_test_4d,
    simulate_ge_4d_clearing,
    simulate_ge_4d_young_path,
    solve_ge_4d,
    solve_mit_cost_transition,
    solve_mit_phased_unanticipated_cost,
)
from info_micro_solver import (
    InfoMicroParams,
    run_cg_bgms_experiment,
    run_cgk_rct_experiment,
    run_dry_unit_tests as dry_test_info,
    solve_dual_kalman,
)
from ns2010_ge_solver import (
    build_steady_state_and_grids,
    get_official_specs,
    make_track_a_spec,
    make_track_b_spec,
    solve_ns2010_ge,
)


ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "实验输出"
SUMMARY_PATH = OUT_DIR / "ge_benchmark_summary.json"
POLICIES_PATH = OUT_DIR / "re_ge_policies.npz"
REPORT_PATH = OUT_DIR / "ge_benchmark_report.md"

ONE_SECTOR_KEYS = ("one_sector_mean_sm0", "one_sector_mean_sm07", "one_sector_median_sm0", "one_sector_median_sm07")
MULTI_SECTOR_KEYS = ("six_sector_sm0", "six_sector_sm07", "fourteen_sector_sm0", "fourteen_sector_sm07")
TABLE_VI_2021 = {
    "one_sector_mean_sm0": 0.0597, "one_sector_mean_sm07": 0.1714,
    "one_sector_median_sm0": 0.2648, "one_sector_median_sm07": 0.6532,
    "six_sector_sm0": 0.1362, "six_sector_sm07": 0.4571,
    "fourteen_sector_sm0": 0.1850, "fourteen_sector_sm07": 0.6854,
}
MODEL_C_KEYS = {"base": "model_c_ge_4d_persistent", "rho099": "model_c_ge_4d_persistent_rho099"}


def _configure_out_dir(out_dir_arg: str | None) -> None:
    global OUT_DIR, SUMMARY_PATH, POLICIES_PATH, REPORT_PATH
    OUT_DIR = pathlib.Path(out_dir_arg).resolve() if out_dir_arg else (ROOT_DIR / "实验输出")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    SUMMARY_PATH = OUT_DIR / "ge_benchmark_summary.json"
    POLICIES_PATH = OUT_DIR / "re_ge_policies.npz"
    REPORT_PATH = OUT_DIR / "ge_benchmark_report.md"


def _load_existing_summary() -> dict:
    if SUMMARY_PATH.exists():
        return json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    return {"meta": {"project": "MenuLLM", "version": "GE-v2"}}


def _save_summary(data: dict) -> None:
    data.setdefault("meta", {})["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    data["meta"]["version"] = "GE-v4"
    SUMMARY_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def _jsonable(x):
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, (np.floating, np.integer)):
        return x.item()
    return x


def run_dry_checks() -> None:
    print("=== [DRY-RUN] 轻量语法、稳态恒等式与网格校验 (不求解一般均衡) ===")
    for key in ("one_sector_median_sm07", "fourteen_sector_sm07"):
        for spec in (make_track_a_spec(key), make_track_b_spec(key)):
            env = build_steady_state_and_grids(spec)
            assert abs(float(env["ProbNgr"].sum(axis=1).min()) - 1.0) < 1e-12
            print(f"  Model A/B [{spec.name}]: grid={env['rPi'].shape}, scale={spec.scale_mode}, "
                  f"sdf={spec.sdf_mode}, extra_beta={spec.policy_extra_beta}, strict={spec.strict_matlab} -> OK")
    print(f"  Model C [GE-4D]: {dry_test_4d()} -> OK")
    print(f"  Model D [Info-Micro]: {dry_test_info()} -> OK")
    print("=== 全部轻量校验通过 ===")


# =============================================================================
# Model A & B
# =============================================================================

def _ns_entry(sol: dict) -> dict:
    entry = dict(sol["summary"])
    entry["sector_stats"] = sol["sector_stats"]
    entry["table_vi_2021"] = TABLE_VI_2021.get(entry["name"].split("__")[0])
    return entry


def run_model_ab(summary: dict, policies_buf: dict, keys: tuple) -> None:
    print("\n================ Model A/B: NS (2010) 一般均衡（Track B 主结果 + Track A 逐字复现） ================")
    a_main = summary.setdefault("model_a_one_sector_ge", {})
    b_main = summary.setdefault("model_b_multisector_ge", {})
    a_verb = summary.setdefault("model_a_one_sector_ge_verbatim", {})
    b_verb = summary.setdefault("model_b_multisector_ge_verbatim", {})
    for k in keys:
        is_one = k in ONE_SECTOR_KEYS
        sol_b = solve_ns2010_ge(make_track_b_spec(k), verbose=True)
        (a_main if is_one else b_main)[k] = _ns_entry(sol_b)
        _save_summary(summary)
        sol_a = solve_ns2010_ge(make_track_a_spec(k), verbose=True)
        (a_verb if is_one else b_verb)[k] = _ns_entry(sol_a)
        _save_summary(summary)
        if k == "one_sector_median_sm07":
            pre = k
        elif k == "fourteen_sector_sm07":
            pre = "fourteen_sm07"
        else:
            pre = None
        if pre is not None:
            policies_buf[f"{pre}_G"] = sol_b["G"]
            policies_buf[f"{pre}_G_err"] = sol_b["G_error"]
            policies_buf[f"{pre}_rad"] = sol_b["rad"]
            policies_buf[f"{pre}_q_rad"] = sol_b["q_rad"]
            if is_one:
                policies_buf[f"{pre}_rp"] = sol_b["rp"]
                policies_buf[f"{pre}_a"] = sol_b["a"]
                policies_buf[f"{pre}_F_idx"] = sol_b["F_idxs"][0]
    summary["meta"]["model_ab_note"] = (
        "Main entries = Track B (econ_exact Y=C+M, SDF uses next-period G(j), no extra beta, "
        "menu cost converted at equal steady-state revenue share). *_verbatim = Track A "
        "(official 2021-erratum MATLAB code incl. outer-loop details, strict_matlab=True)."
    )
    _save_summary(summary)


def run_model_ab_strict_b(summary: dict, keys: tuple) -> None:
    """Track B 的 MATLAB 对齐口径（strict_matlab=True），与深圳 PC MATLAB R2024a 三处修正版逐位可比。"""
    print("\n================ Model A/B: Track B strict (MATLAB-aligned outer loop) ================", flush=True)
    a_s = summary.setdefault("model_a_one_sector_ge_trackb_strict", {})
    b_s = summary.setdefault("model_b_multisector_ge_trackb_strict", {})
    for k in keys:
        sol = solve_ns2010_ge(replace(make_track_b_spec(k), strict_matlab=True), verbose=True)
        (a_s if k in ONE_SECTOR_KEYS else b_s)[k] = _ns_entry(sol)
        _save_summary(summary)


# =============================================================================
# Model C
# =============================================================================

def model_c_params(variant: str) -> GE4DParams:
    base = GE4DParams()
    if variant == "base":
        return base
    if variant == "rho099":
        # 持久成分近随机游走；sigma_u 重标定使趋势无条件标准差与 base 相同
        su = base.sigma_u * math.sqrt((1.0 - 0.99 ** 2) / (1.0 - base.rho_z ** 2))
        return replace(base, rho_z=0.99, sigma_u=su)
    raise ValueError(f"Unknown Model C variant: {variant}")


def _draw_macro_path(p: GE4DParams, T: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    dS = np.empty(T, dtype=np.float64)
    zt = p.mu
    for t in range(T):
        zt = (1.0 - p.rho_z) * p.mu + p.rho_z * zt + p.sigma_u * rng.standard_normal()
        dS[t] = zt + p.sigma_eta * rng.standard_normal()
    return dS


def _q_stats(sol: GE4DSolution) -> dict:
    if math.isfinite(sol.sim_freq) and math.isfinite(sol.act_var_c_x1e4):
        return {
            "freq_Q": float(sol.sim_freq),
            "mean_abs_dp_Q": float(sol.sim_abs_dp),
            "var_c_Q_x1e4": float(sol.act_var_c_x1e4),
            "ks_var_c_x1e4": float(sol.ks_var_c_x1e4),
            "den_haan_pi_r2": float(sol.den_haan_pi_r2),
            "den_haan_c_r2": float(sol.den_haan_c_r2),
            "c_ss_det": float(sol.c_ss_det),
            "z_hat_sd_ann_pct": float(sol.z_hat_sd_ann_pct),
        }
    Q = sol.Q_dist
    q_c = Q.sum(axis=(0, 2, 3))
    e_c = float(np.sum(q_c * sol.rad_grid))
    dp = np.abs(sol.F_rp - sol.rp_grid[None, None, None, :])
    freq = float(np.sum(Q * sol.d_pol))
    return {
        "freq_Q": freq,
        "mean_abs_dp_Q": float(np.sum(Q * sol.d_pol * dp)) / max(freq, 1e-12),
        "var_c_Q_x1e4": float(np.sum(q_c * (sol.rad_grid - e_c) ** 2)) * 1e4,
    }


def _draw_antithetic_macro_paths(p: GE4DParams, T_each: int, n_pairs: int, seed: int) -> list:
    rng = np.random.default_rng(seed)
    paths = []
    for _ in range(n_pairs):
        u_eps = rng.standard_normal(T_each)
        eta_eps = rng.standard_normal(T_each)
        for sign in (1.0, -1.0):
            dS = np.empty(T_each, dtype=np.float64)
            zt = p.mu
            for t in range(T_each):
                zt = (1.0 - p.rho_z) * p.mu + p.rho_z * zt + sign * p.sigma_u * u_eps[t]
                dS[t] = zt + sign * p.sigma_eta * eta_eps[t]
            paths.append(dS)
    return paths


def _compute_half_life(irf_c_pct: np.ndarray) -> float:
    if irf_c_pct.size == 0 or irf_c_pct[0] <= 0.0:
        return float("nan")
    half_target = 0.5 * irf_c_pct[0]
    for h in range(1, irf_c_pct.size):
        if irf_c_pct[h] <= half_target:
            y0, y1 = float(irf_c_pct[h - 1]), float(irf_c_pct[h])
            if abs(y0 - y1) < 1e-12:
                return float(h)
            return float((h - 1) + (y0 - half_target) / (y0 - y1))
    return float(irf_c_pct.size)


def _calibrate_ge4d_psi_rev(p0: GE4DParams, cal_paths: list, burn: int, n_firms: int,
                            target_freq: float = 0.087) -> tuple:
    """按正负对偶无漂移长样本面板的月调价频率高精度二分校准 psi_rev（目标 8.700% ± 0.005pp）。"""
    lo, hi = 0.0195, 0.0230
    hist = []
    best = None
    for it in range(11):
        mid = 0.5 * (lo + hi)
        sol = solve_ge_4d(replace(p0, psi_rev=mid), verbose=False)
        f_vals = []
        for k, dS in enumerate(cal_paths):
            sim = simulate_ge_4d_clearing(sol, dS, n_firms=n_firms, seed=42 + k)
            f_vals.append(float(np.mean(sim["freq"][burn:])))
        f_sim = float(np.mean(f_vals))
        qs = _q_stats(sol)
        hist.append({"psi_rev": mid, "freq_sim": f_sim, "freq_Q": qs["freq_Q"],
                     "ks_iters": sol.ks_iters, "weighted_g_err": sol.weighted_g_err})
        print(f"  [GE-4D cal {it+1:2d}] psi_rev={mid:.6f} -> freq_sim={f_sim*100:.4f}%, freq_Q={qs['freq_Q']*100:.3f}%, "
              f"KS iters={sol.ks_iters}, w|G_err|={sol.weighted_g_err:.2e} ({sol.solve_seconds:.0f}s)", flush=True)
        if best is None or abs(f_sim - target_freq) < abs(best[2] - target_freq):
            best = (mid, sol, f_sim)
        if abs(f_sim - target_freq) < 5e-5:
            break
        if f_sim > target_freq:
            lo = mid
        else:
            hi = mid
    return best[0], best[1], hist


def _panel_stats_antithetic(sol: GE4DSolution, paths: list, burn: int, n_firms: int, base_seed: int) -> dict:
    c_chunks, pi_chunks, f12_pi_chunks, f12_dS_chunks = [], [], [], []
    freq_chunks, abs_dp_chunks, up_chunks, off_chunks = [], [], [], []
    for k, dS in enumerate(paths):
        sim = simulate_ge_4d_clearing(sol, dS, n_firms=n_firms, seed=base_seed + k)
        c_chunks.append(sim["c"][burn:])
        pi_chunks.append(sim["pi"][burn:])
        f12_pi_chunks.append(100.0 * forecast_12m_inflation_ge(sim["z_hat"][burn:], sim["c"][burn:], sol))
        f12_dS_chunks.append(100.0 * forecast_12m_growth(sim["z_hat"][burn:], sol.params))
        freq_chunks.append(sim["freq"][burn:])
        abs_dp_chunks.append(sim["mean_abs_dp"][burn:])
        up_chunks.append(sim["frac_up"][burn:])
        off_chunks.append(sim["off_menu_frac"][burn:])
    c_p = np.concatenate(c_chunks)
    pi_p = np.concatenate(pi_chunks)
    f12_pi = np.concatenate(f12_pi_chunks)
    f12_dS = np.concatenate(f12_dS_chunks)
    freq_p = np.concatenate(freq_chunks)
    out = {
        "psi_rev": sol.params.psi_rev,
        "action_mode": sol.params.action_mode,
        "grid": [len(sol.z_grid), len(sol.rad_grid), len(sol.a_grid), len(sol.rp_grid)],
        "ks_solver": sol.params.ks_solver,
        "ks_iters": sol.ks_iters,
        "weighted_g_err": sol.weighted_g_err,
        "max_g_err": sol.max_g_err,
        "bellman_residual": sol.bellman_residual,
        "solve_seconds": sol.solve_seconds,
        "n_antithetic_paths": len(paths),
        "T_used": int(c_p.shape[0]),
        "f_a_monthly": float(np.mean(freq_p)),
        "n_a_annual": float(12.0 * np.mean(freq_p)),
        "mean_abs_dp": float(np.mean(np.concatenate(abs_dp_chunks))),
        "frac_increases": float(np.mean(np.concatenate(up_chunks))),
        "off_menu_frac": float(np.mean(np.concatenate(off_chunks))),
        "var_c_x1e4": float(np.var(c_p, ddof=1)) * 1e4,
        "sd_c": float(np.std(c_p, ddof=1)),
        "pi_ann_mean_pct": float(np.mean(pi_p)) * 1200.0,
        "pi_monthly_sd_pct": float(np.std(pi_p, ddof=1)) * 100.0,
        "exp_12m_mean_pct": float(np.mean(f12_pi)),
        "exp_12m_sd_pct": float(np.std(f12_pi, ddof=1)),
        "exp_12m_dS_mean_pct": float(np.mean(f12_dS)),
        "exp_12m_dS_sd_pct": float(np.std(f12_dS, ddof=1)),
    }
    out.update(_q_stats(sol))
    return out


def _panel_stats(sol: GE4DSolution, sim: dict, burn: int) -> dict:
    c_p = sim["c"][burn:]
    pi_p = sim["pi"][burn:]
    f12 = 100.0 * forecast_12m_growth(sim["z_hat"][burn:], sol.params)
    out = {
        "psi_rev": sol.params.psi_rev,
        "action_mode": sol.params.action_mode,
        "grid": [len(sol.z_grid), len(sol.rad_grid), len(sol.a_grid), len(sol.rp_grid)],
        "ks_iters": sol.ks_iters,
        "weighted_g_err": sol.weighted_g_err,
        "max_g_err": sol.max_g_err,
        "bellman_residual": sol.bellman_residual,
        "solve_seconds": sol.solve_seconds,
        "T_used": int(c_p.shape[0]),
        "f_a_monthly": float(np.mean(sim["freq"][burn:])),
        "n_a_annual": float(12.0 * np.mean(sim["freq"][burn:])),
        "mean_abs_dp": float(np.mean(sim["mean_abs_dp"][burn:])),
        "frac_increases": float(np.mean(sim["frac_up"][burn:])),
        "off_menu_frac": float(np.mean(sim["off_menu_frac"][burn:])),
        "var_c_x1e4": float(np.var(c_p, ddof=1)) * 1e4,
        "sd_c": float(np.std(c_p, ddof=1)),
        "pi_ann_mean_pct": float(np.mean(pi_p)) * 1200.0,
        "pi_monthly_sd_pct": float(np.std(pi_p, ddof=1)) * 100.0,
        "exp_12m_mean_pct": float(np.mean(f12)),
        "exp_12m_sd_pct": float(np.std(f12, ddof=1)),
    }
    out.update(_q_stats(sol))
    return out


def run_model_c(summary: dict, policies_buf: dict, variant: str) -> None:
    key = MODEL_C_KEYS[variant]
    print(f"\n================ Model C [{variant}]: 单部门 4 维持久趋势一般均衡 (sm=0.70) ================", flush=True)
    t0 = time.perf_counter()
    p0 = model_c_params(variant)
    res: dict = {"variant": variant}

    # 0. 嵌套退化检验：rho_z = sigma_u = 0、sigma_eta=0.0065、psi_rev 取 Track B 单部门中位 sm=0.7 等价值
    psi_nest = float(make_track_b_spec("one_sector_median_sm07").psi_rev_override[0])
    sol_nest = solve_ge_4d(replace(p0, rho_z=0.0, sigma_u=0.0, sigma_eta=0.0065, psi_rev=psi_nest, n_z=1), verbose=False)
    ds_nb = np.full(72, p0.mu)
    ds_nm = ds_nb.copy()
    ds_nm[0] += 0.0065
    ynb = simulate_ge_4d_young_path(sol_nest, ds_nb, n_rp_hist=641)
    ynm = simulate_ge_4d_young_path(sol_nest, ds_nm, n_rp_hist=641)
    irf_nest = 100.0 * (ynm["c"] - ynb["c"]) / 0.0065
    res["nesting_check_vs_model_a_track_b"] = {
        "psi_rev": psi_nest,
        **_q_stats(sol_nest),
        "cum_output_mult_36m": float(np.sum(irf_nest[:36]) / 100.0),
        "half_life_months": _compute_half_life(irf_nest),
        "model_a_track_b_reference": {
            "freq": 0.0874878,
            "var_c_Q_x1e4": 0.6032240,
            "note": "MATLAB R2024a / Python strict",
        },
    }
    print(f"  nesting check: {res['nesting_check_vs_model_a_track_b']}", flush=True)

    # 1. 高精度对偶校准与主求解
    cal_paths = _draw_antithetic_macro_paths(p0, T_each=900, n_pairs=2, seed=123)
    psi_star, sol_c, cal_hist = _calibrate_ge4d_psi_rev(p0, cal_paths, burn=150, n_firms=3000)
    p_cal = sol_c.params
    res["calibration"] = {"target_freq": 0.087, "tol": 5e-5, "psi_rev": psi_star, "history": cal_hist}
    sol_d = solve_ge_4d(replace(p_cal, action_mode="discrete_11"), verbose=False)

    res["kalman_public"] = {
        "K_S": sol_c.kalman.K_S, "sd_e": sol_c.kalman.sd_e,
        "rho_z": p_cal.rho_z, "sigma_u": p_cal.sigma_u, "sigma_eta": p_cal.sigma_eta,
        "trend_uncond_sd_ann_pct": p_cal.sigma_u / math.sqrt(1.0 - p_cal.rho_z ** 2) * 1200.0,
    }

    # 2. 长样本正负对偶稳态面板（4 对 = 8 条路径 x 750 有效期 = 6000 期，年化均值严格 3.36%）
    ss_paths = _draw_antithetic_macro_paths(p_cal, T_each=900, n_pairs=4, seed=321)
    res["steady_continuous"] = _panel_stats_antithetic(sol_c, ss_paths, burn=150, n_firms=4000, base_seed=7)
    res["steady_discrete_11"] = _panel_stats_antithetic(sol_d, ss_paths, burn=150, n_firms=4000, base_seed=7)
    print(f"  steady cont: freq={res['steady_continuous']['f_a_monthly']*100:.3f}%, "
          f"|dp|={res['steady_continuous']['mean_abs_dp']*100:.2f}%, pi={res['steady_continuous']['pi_ann_mean_pct']:.3f}%, "
          f"Var={res['steady_continuous']['var_c_x1e4']:.4f}", flush=True)
    print(f"  steady disc: freq={res['steady_discrete_11']['f_a_monthly']*100:.3f}%, "
          f"|dp|={res['steady_discrete_11']['mean_abs_dp']*100:.2f}%, Var={res['steady_discrete_11']['var_c_x1e4']:.4f}, "
          f"off-menu={res['steady_discrete_11']['off_menu_frac']*100:.3f}%", flush=True)

    # 3. 货币冲击脉冲响应：细网格平滑 Young (n_rp_hist=641, H=72) + 20 种子 CRN 面板 (H=72)
    H = 72
    ds_base = np.full(H, p_cal.mu)
    ds_mon = ds_base.copy()
    ds_mon[0] += p_cal.sigma_eta
    yb = simulate_ge_4d_young_path(sol_c, ds_base, n_rp_hist=641)
    ym = simulate_ge_4d_young_path(sol_c, ds_mon, n_rp_hist=641)
    irf_c = 100.0 * (ym["c"] - yb["c"]) / p_cal.sigma_eta
    irf_p = 100.0 * (ym["log_P"] - yb["log_P"]) / p_cal.sigma_eta
    pre, Hp, n_seeds = 150, 72, 20
    panel_irfs = []
    for s in range(n_seeds):
        dsb = np.full(pre + Hp, p_cal.mu)
        dsm = dsb.copy()
        dsm[pre] += p_cal.sigma_eta
        eb = simulate_ge_4d_clearing(sol_c, dsb, n_firms=4000, seed=1000 + s)
        em = simulate_ge_4d_clearing(sol_c, dsm, n_firms=4000, seed=1000 + s)
        panel_irfs.append(100.0 * (em["c"][pre:] - eb["c"][pre:]) / p_cal.sigma_eta)
    panel_irfs = np.asarray(panel_irfs)
    panel_mean = panel_irfs.mean(axis=0)
    res["monetary_irf"] = {
        "method": "Fine-grid smooth Young (n_rp_hist=641, sub-cell boundary split) + 20-seed CRN panel (H=72)",
        "shock_size": p_cal.sigma_eta,
        "n_rp_hist": 641,
        "irf_c_pct": irf_c.tolist(),
        "irf_p_pct": irf_p.tolist(),
        "cum_output_mult": float(np.sum(irf_c[:36]) / 100.0),
        "cum_output_mult_36m": float(np.sum(irf_c[:36]) / 100.0),
        "cum_output_mult_60m": float(np.sum(irf_c[:60]) / 100.0),
        "cum_output_mult_72m": float(np.sum(irf_c) / 100.0),
        "cum_pos_mult": float(np.sum(irf_c[irf_c > 0.0]) / 100.0),
        "cum_neg_mult": float(np.sum(irf_c[irf_c < 0.0]) / 100.0),
        "half_life_months": _compute_half_life(irf_c),
        "burn_c_drift": yb["burn_c_drift"],
        "panel_check": {
            "n_seeds": n_seeds, "n_firms": 4000, "prewarm": pre,
            "irf_c_mean_pct": panel_mean.tolist(),
            "irf_c_sd_pct": panel_irfs.std(axis=0, ddof=1).tolist(),
            "cum_output_mult_mean": float(panel_irfs[:, :36].sum(axis=1).mean() / 100.0),
            "cum_output_mult_36m_mean": float(panel_irfs[:, :36].sum(axis=1).mean() / 100.0),
            "cum_output_mult_60m_mean": float(panel_irfs[:, :60].sum(axis=1).mean() / 100.0),
            "cum_output_mult_72m_mean": float(panel_irfs.sum(axis=1).mean() / 100.0),
            "cum_pos_mult_mean": float(np.sum(panel_mean[panel_mean > 0.0]) / 100.0),
            "cum_neg_mult_mean": float(np.sum(panel_mean[panel_mean < 0.0]) / 100.0),
            "half_life_months": _compute_half_life(panel_mean),
        },
    }
    print(f"  monetary IRF: Young 36m/60m/pos={res['monetary_irf']['cum_output_mult_36m']:.3f}/"
          f"{res['monetary_irf']['cum_output_mult_60m']:.3f}/{res['monetary_irf']['cum_pos_mult']:.3f} "
          f"(HL={res['monetary_irf']['half_life_months']:.2f}m, drift={yb['burn_c_drift']:.2e}), "
          f"panel 36m/60m={res['monetary_irf']['panel_check']['cum_output_mult_36m_mean']:.3f}/"
          f"{res['monetary_irf']['panel_check']['cum_output_mult_60m_mean']:.3f}", flush=True)

    # 4. +8% 持久飙升（无噪口径）与两项诊断上限
    ds_surge = np.full(H, p_cal.mu + 0.08 / 12.0)
    ys = simulate_ge_4d_young_path(sol_c, ds_surge)
    K = sol_c.kalman.K_S
    frac_lim = K / (K + (1.0 - p_cal.rho_z) * (1.0 - K)) if p_cal.rho_z < 1.0 else 1.0
    sol_hi = solve_ge_4d(replace(p_cal, mu=p_cal.mu + 0.08 / 12.0, rho_z=0.0, sigma_u=0.0, n_z=1), verbose=False)
    res["realtime_8pct_surge"] = [
        {
            "h": h,
            "true_z_ann_pct": (p_cal.mu + 0.08 / 12.0) * 1200.0,
            "re_z_hat_ann_pct": float(ys["z_hat"][h]) * 1200.0,
            "re_pi_ann_pct": float(ys["pi"][h]) * 1200.0,
            "re_freq_pct": float(ys["freq"][h]) * 100.0,
            "re_output_gap_pct": float(ys["c"][h] - yb["c"][h]) * 100.0,
        }
        for h in range(24)
    ]
    res["surge_diagnostics"] = {
        "belief_asymptote_ann_pct": (p_cal.mu + frac_lim * 0.08 / 12.0) * 1200.0,
        "belief_asymptote_share_of_shock": frac_lim,
        "known_high_trend_steady_freq_Q": _q_stats(sol_hi)["freq_Q"],
        "baseline_freq_det": float(yb["freq"][0]),
        "z_hat_h47_ann_pct": float(ys["z_hat"][-1]) * 1200.0,
    }

    # 5. 共同成本 / 关税冲击（无噪口径）
    shock_specs = {
        "cost_up_10pct": (0.10, "oneshot"),
        "cost_down_10pct": (-0.10, "oneshot"),
        "cost_up_5pct": (0.05, "oneshot"),
        "cost_down_5pct": (-0.05, "oneshot"),
        "tariff_phased_4x2.5pct": (0.10, "phased4"),
    }
    cost_results = {}
    for sname, (mag, kind) in shock_specs.items():
        tau = np.zeros(H)
        if kind == "oneshot":
            tau[:] = mag
        else:
            for q in range(4):
                tau[q:] += mag / 4.0
        yt = simulate_ge_4d_young_path(sol_c, ds_base, common_cost_path=tau)
        dP = yt["log_P"] - yb["log_P"]
        dc = yt["c"] - yb["c"]
        pt = dP / mag
        cost_results[sname] = {
            "magnitude": mag,
            "design": "unanticipated one-time permanent wedge (KS G_surf approximation)" if kind == "oneshot"
            else "four sequential monthly unanticipated +2.5% wedges at t=0,1,2,3 (KS approximation; see GE-v4 MIT quarterly phased solver)",
            "impact_freq_pct": float(yt["freq"][0]) * 100.0,
            "pass_through_h0": float(pt[0]), "pass_through_h1": float(pt[1]),
            "pass_through_h3": float(pt[3]), "pass_through_h6": float(pt[6]),
            "pass_through_h11": float(pt[11]),
            "pass_through_path": pt[:12].tolist(),
            "pass_through_path_long": pt.tolist(),
            "output_vs_old_ss_pct": (100.0 * dc[:24]).tolist(),
            "output_gap_vs_new_natural_pct": (100.0 * (dc + tau)[:24]).tolist(),
        }
    for m in ("10", "5"):
        up, dn = cost_results[f"cost_up_{m}pct"], cost_results[f"cost_down_{m}pct"]
        cost_results[f"asymmetry_{m}pct_h0_ratio"] = up["pass_through_h0"] / max(dn["pass_through_h0"], 1e-9)
    res["common_cost_tariffs"] = cost_results

    # 6. 6pp 非宣布学习反通胀：高通胀阶段 120 个月后永久回落至 mu；同步报告牺牲率与峰谷跌幅
    T_high, T_post = 120, 72
    ds_dis = np.concatenate([np.full(T_high, p_cal.mu + 0.06 / 12.0), np.full(T_post, p_cal.mu)])
    ds_norm = np.full(T_high + T_post, p_cal.mu)
    yd = simulate_ge_4d_young_path(sol_c, ds_dis, n_rp_hist=641)
    yn = simulate_ge_4d_young_path(sol_c, ds_norm, n_rp_hist=641)
    gap = 100.0 * (yd["c"][T_high:] - yn["c"][T_high:])
    pi_post_ann = 1200.0 * yd["pi"][T_high:]
    pre_gap = float(100.0 * (yd["c"][T_high - 1] - yn["c"][T_high - 1]))
    min_gap = float(np.min(gap[:36]))
    sr = {f"T{n}": float(-np.sum(gap[:n]) / 12.0 / 6.0) for n in (24, 36, 60, 72)}
    sr_rec = {f"T{n}": float(-np.sum(np.minimum(gap[:n], 0.0)) / 12.0 / 6.0) for n in (24, 36, 60, 72)}
    res["disinflation_6pp"] = {
        "design": "Unannounced Kalman-learning disinflation: 120m at mu+6pp, then permanent return to mu; gap vs deterministic low-inflation steady state",
        "sacrifice_ratio_ann": sr["T60"],
        "sacrifice_ratio_by_truncation": sr,
        "recession_only_sr": sr_rec,
        "pre_switch_output_gap_pct": pre_gap,
        "min_gap_pct": min_gap,
        "peak_to_trough_drop_pct": pre_gap - min_gap,
        "cum_excess_pi_12m_pct": float(np.sum(pi_post_ann[:12] - 1200.0 * p_cal.mu) / 12.0),
        "pre_switch_z_hat_ann_pct": float(yd["z_hat"][T_high - 1]) * 1200.0,
        "pre_switch_true_trend_ann_pct": (p_cal.mu + 0.06 / 12.0) * 1200.0,
        "output_gap_path_pct": gap[:36].tolist(),
        "pi_ann_path_pct": (1200.0 * yd["pi"][T_high:T_high + 36]).tolist(),
        "end_gap_pct": float(gap[-1]),
    }
    print(f"  disinflation: SR(T24/36/60)={sr['T24']:.3f}/{sr['T36']:.3f}/{sr['T60']:.3f}, "
          f"pre-switch gap={res['disinflation_6pp']['pre_switch_output_gap_pct']:.3f}%", flush=True)

    res["total_seconds"] = time.perf_counter() - t0
    summary[key] = _jsonable(res)
    _save_summary(summary)

    pre = "ge4d" if variant == "base" else "ge4d_rho099"
    policies_buf[f"{pre}_z_grid"] = sol_c.z_grid
    policies_buf[f"{pre}_rad_grid"] = sol_c.rad_grid
    policies_buf[f"{pre}_a_grid"] = sol_c.a_grid
    policies_buf[f"{pre}_rp_grid"] = sol_c.rp_grid
    policies_buf[f"{pre}_G_surf"] = sol_c.G_surf
    policies_buf[f"{pre}_F_rp"] = sol_c.F_rp
    policies_buf[f"{pre}_d_pol"] = sol_c.d_pol
    policies_buf[f"{pre}_EV"] = sol_c.EV
    policies_buf[f"{pre}_disc_EV"] = sol_d.EV


# =============================================================================
# Model D
# =============================================================================

def run_model_d(summary: dict) -> None:
    print("\n================ Model D: 微观私人信号信息对照 (CG / BGMS / CGK) ================", flush=True)
    p_info = InfoMicroParams()
    finite = run_cg_bgms_experiment(p_info, n_histories=400, n_firms=200, T=240, burn=60, seed=2026)
    large = run_cg_bgms_experiment(p_info, n_histories=24, n_firms=200, T=4800, burn=60, seed=2027)
    rct_exact = run_cgk_rct_experiment(p_info, n_firms=60000, seed=2026, sigma_xi_mult=0.0)
    rct_noisy = {f"xi_{m:g}": run_cgk_rct_experiment(p_info, n_firms=60000, seed=2026, sigma_xi_mult=m)
                 for m in (0.5, 1.0, 2.0)}
    kal = solve_dual_kalman(p_info)
    print(f"  CG k=3 finite={finite['k3_quarterly']['beta_cg']['mean']:.3f}, large={large['k3_quarterly']['beta_cg']['mean']:.3f}; "
          f"BGMS k=3 finite={finite['k3_quarterly']['beta_ind_pooled']['mean']:.3f}, large={large['k3_quarterly']['beta_ind_pooled']['mean']:.3f}", flush=True)
    summary["model_d_info_micro"] = _jsonable({
        "regression_definition": "fixed-target revision: F_t(pi_{t+1..t+12}) - F_{t-k}(pi_{t+1..t+12})",
        "cg_bgms": finite,
        "cg_bgms_large_sample_T4800": large,
        "cgk_rct": rct_exact,
        "cgk_rct_noisy_public_signal": rct_noisy,
        "kalman": {"K_pi": kal.K_pi, "K_s": kal.K_s, "total_gain": kal.total_gain},
    })
    _save_summary(summary)


# =============================================================================
# Report & merge
# =============================================================================

def write_markdown_report(summary: dict) -> None:
    lines = [
        "# MenuLLM 一般均衡与微观信息 RE 基准定量报告（GE-v4）",
        "",
        f"> 更新时间：{summary.get('meta', {}).get('updated_at', '')}",
        "> 数据源：[ge_benchmark_summary.json](ge_benchmark_summary.json)",
        "",
    ]
    a_main = {**summary.get("model_a_one_sector_ge", {}), **summary.get("model_b_multisector_ge", {})}
    a_verb = {**summary.get("model_a_one_sector_ge_verbatim", {}), **summary.get("model_b_multisector_ge_verbatim", {})}
    if a_main:
        lines += [
            "## 一、Model A & B：NS (2010) Table VI 复现（Track A 逐字复现 vs Track B 三处修正）",
            "",
            "| 规格 | 官方 2021 记录 | Track A $V_Q$ | Track A $V_{Sim}$ / 50 万期 | Track B $V_Q$ | Track B $V_{Sim}$ / 50 万期 | Track B 月频 / 幅度 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for k in ONE_SECTOR_KEYS + MULTI_SECTOR_KEYS:
            if k not in a_main:
                continue
            b = a_main[k]
            a = a_verb.get(k, {})
            lines.append(
                f"| {k} | {TABLE_VI_2021[k]:.4f} | {a.get('var_c_q_x1e4', float('nan')):.4f} | "
                f"{a.get('var_c_sim_x1e4', float('nan')):.4f} / {a.get('var_c_sim_long_x1e4', float('nan')):.4f} | "
                f"{b['var_c_q_x1e4']:.4f} | {b['var_c_sim_x1e4']:.4f} / {b.get('var_c_sim_long_x1e4', float('nan')):.4f} | "
                f"{b['av_freq']*100:.2f}% / {b['av_size_pc']*100:.2f}% |"
            )
        lines += ["", "> 单部门按官方口径看 $V_{Sim}$（SimboG1S），多部门看 $V_Q$（VarFromQ）。", ""]
    for variant, key in MODEL_C_KEYS.items():
        if key not in summary:
            continue
        mc = summary[key]
        sc, sd = mc["steady_continuous"], mc["steady_discrete_11"]
        ct = mc.get("mit_exact_cost_tariffs") or mc["common_cost_tariffs"]
        ct_tag = "精确 MIT" if "mit_exact_cost_tariffs" in mc else "KS 近似"
        dis = mc["disinflation_6pp"]
        lines += [
            f"## 二、Model C [{variant}]：4 维持久趋势单部门一般均衡（$\\rho_z={mc['kalman_public']['rho_z']}$）",
            "",
            f"- 公共卡尔曼增益 $K_S={mc['kalman_public']['K_S']:.4f}$；校准 $\\psi_{{rev}}={mc['calibration']['psi_rev']:.5f}$。",
            f"- 稳态（面板 {sc['T_used']} 期）：连续 月频 {sc['f_a_monthly']*100:.2f}%、幅度 {sc['mean_abs_dp']*100:.2f}%、$V(C)$ {sc['var_c_x1e4']:.3f}；"
            f"11 档离散 月频 {sd['f_a_monthly']*100:.2f}%、幅度 {sd['mean_abs_dp']*100:.2f}%、$V(C)$ {sd['var_c_x1e4']:.3f}、非法价位 {sd['off_menu_frac']*100:.3f}%。",
            f"- 货币冲击累计产出乘数（无噪口径）{mc['monetary_irf']['cum_output_mult']:.3f}（20 种子面板均值 {mc['monetary_irf']['panel_check']['cum_output_mult_mean']:.3f}）。",
            f"- 首月成本传导（{ct_tag}）：+10% {ct['cost_up_10pct']['pass_through_h0']*100:.1f}%，-10% {ct['cost_down_10pct']['pass_through_h0']*100:.1f}%（比值 {ct['asymmetry_10pct_h0_ratio']:.2f}）；"
            f"+5% {ct['cost_up_5pct']['pass_through_h0']*100:.1f}%，-5% {ct['cost_down_5pct']['pass_through_h0']*100:.1f}%（比值 {ct['asymmetry_5pct_h0_ratio']:.2f}）。",
            f"- 6pp 反通胀牺牲率（T=24/36/60）：{dis['sacrifice_ratio_by_truncation']['T24']:.3f} / {dis['sacrifice_ratio_by_truncation']['T36']:.3f} / {dis['sacrifice_ratio_by_truncation']['T60']:.3f}；"
            f"回落前产出缺口 {dis['pre_switch_output_gap_pct']:.3f}%，信念 {dis['pre_switch_z_hat_ann_pct']:.2f}% vs 真实 {dis['pre_switch_true_trend_ann_pct']:.2f}%。",
            "",
        ]
    if "model_d_info_micro" in summary:
        md = summary["model_d_info_micro"]
        q, ql = md["cg_bgms"]["k3_quarterly"], md["cg_bgms_large_sample_T4800"]["k3_quarterly"]
        r = md["cgk_rct"]["horizons"]
        lines += [
            "## 三、Model D：私人信号微观信息对照（固定目标修正）",
            "",
            f"- 季度 $\\beta_{{CG}}$：有限样本 {q['beta_cg']['mean']:+.3f}（SE {q['beta_cg']['se']:.3f}），大样本 {ql['beta_cg']['mean']:+.3f}。",
            f"- 季度 $\\beta_{{ind}}$：有限样本 {q['beta_ind_pooled']['mean']:+.3f}（SE {q['beta_ind_pooled']['se']:.3f}），大样本 {ql['beta_ind_pooled']['mean']:+.3f}。",
            f"- CGK 精确揭示：处理组 h=0 {r['h0']['treat_weight']:.3f}，h=6 {r['h6']['treat_weight']:.3f}；对照组 h=6 {r['h6']['ctrl_weight']:.3f}，h=12 {r['h12']['ctrl_weight']:.3f}。",
        ]
        for lab, rr in md.get("cgk_rct_noisy_public_signal", {}).items():
            lines.append(f"- CGK 含噪公开信号 {lab}：处理组 h=0 权重 {rr['horizons']['h0']['treat_weight']:.3f}。")
        lines.append("")
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def merge_summaries(dirs: list) -> None:
    summary = _load_existing_summary()
    policies_buf: dict = {}
    if POLICIES_PATH.exists():
        with np.load(POLICIES_PATH) as ex:
            policies_buf.update({k: ex[k] for k in ex.files})
    for d in dirs:
        d = pathlib.Path(d)
        s = json.loads((d / "ge_benchmark_summary.json").read_text(encoding="utf-8"))
        for k, v in s.items():
            if k == "meta":
                summary.setdefault("meta", {}).setdefault("merged_from", []).append(str(d))
                continue
            if isinstance(v, dict) and isinstance(summary.get(k), dict) and k.startswith("model_") and "variant" not in v:
                summary[k].update(v)
            else:
                summary[k] = v
        pp = d / "re_ge_policies.npz"
        if pp.exists():
            with np.load(pp) as ex:
                policies_buf.update({k: ex[k] for k in ex.files})
    if policies_buf:
        np.savez_compressed(POLICIES_PATH, **policies_buf)
    _save_summary(summary)
    write_markdown_report(summary)
    print(f"Merged {len(dirs)} dirs -> {SUMMARY_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser(description="MenuLLM General Equilibrium RE Benchmark Runner (GE-v2)")
    parser.add_argument("--mode", choices=["dry-run", "model_ab", "model_a", "model_b", "model_ab_strict_b",
                                           "model_c", "model_d", "all", "merge"],
                        default="dry-run")
    parser.add_argument("--model-c-variant", choices=["base", "rho099", "both"], default="base")
    parser.add_argument("--ab-keys", default=None, help="逗号分隔的 Model A/B 规格子集")
    parser.add_argument("--out-dir", default=None)
    parser.add_argument("--merge-from", nargs="*", default=[])
    args = parser.parse_args()
    _configure_out_dir(args.out_dir)

    if args.mode == "dry-run":
        run_dry_checks()
        return
    if args.mode == "merge":
        merge_summaries(args.merge_from)
        return

    t_all = time.perf_counter()
    summary = _load_existing_summary()
    policies_buf: dict = {}
    if POLICIES_PATH.exists():
        with np.load(POLICIES_PATH) as existing:
            policies_buf.update({k: existing[k] for k in existing.files})

    if args.mode in ("model_ab", "model_a", "model_b", "all"):
        if args.ab_keys:
            keys = tuple(args.ab_keys.split(","))
        elif args.mode == "model_a":
            keys = ONE_SECTOR_KEYS
        elif args.mode == "model_b":
            keys = MULTI_SECTOR_KEYS
        else:
            keys = ONE_SECTOR_KEYS + MULTI_SECTOR_KEYS
        run_model_ab(summary, policies_buf, keys)
    if args.mode == "model_ab_strict_b":
        keys = tuple(args.ab_keys.split(",")) if args.ab_keys else ONE_SECTOR_KEYS + MULTI_SECTOR_KEYS
        run_model_ab_strict_b(summary, keys)
    if args.mode in ("model_c", "all"):
        variants = ("base", "rho099") if args.model_c_variant == "both" else (args.model_c_variant,)
        for v in variants:
            run_model_c(summary, policies_buf, v)
            np.savez_compressed(POLICIES_PATH, **policies_buf)
    if args.mode in ("model_d", "all"):
        run_model_d(summary)

    if policies_buf:
        np.savez_compressed(POLICIES_PATH, **policies_buf)
    summary["meta"]["last_run_seconds"] = time.perf_counter() - t_all
    _save_summary(summary)
    write_markdown_report(summary)
    print(f"\nDone in {time.perf_counter() - t_all:.1f}s. Output saved to {OUT_DIR}")


if __name__ == "__main__":
    main()
