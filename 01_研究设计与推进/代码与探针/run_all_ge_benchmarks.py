"""
MenuLLM — 全套一般均衡与微观信息 RE 基准主控脚本
================================================
统一运行并导出：
- Model A: NS (2010) 2021 勘误单部门一般均衡 (均值/中位数 x sm in {0, 0.70} + econ_exact 校准)
- Model B: NS (2010) 2021 勘误多部门一般均衡 (6 部门 & 14 部门 x sm in {0, 0.70})
- Model C: 单部门 4 维持久趋势一般均衡 (sm=0.70，连续 vs 11 档离散、货币脉冲、+8% 飙升、
           永久 +-10% / +-5% & 分阶段 4x2.5% 关税冲击、高通胀反通胀)
- Model D: 微观私人信号信息对照 (CG 2015 / BGMS 2020 / CGK 2018 RCT)

用法示例：
  python run_all_ge_benchmarks.py --mode dry-run   # 仅执行秒级公式/代码自检，不计算均衡
  python run_all_ge_benchmarks.py --mode model_a   # 仅运行单部门原版 GE
  python run_all_ge_benchmarks.py --mode model_b   # 仅运行 6/14 部门原版 GE
  python run_all_ge_benchmarks.py --mode model_c   # 仅运行 4 维持久趋势单部门 GE 及全部反事实
  python run_all_ge_benchmarks.py --mode model_d   # 仅运行微观私人信号信息对照
  python run_all_ge_benchmarks.py --mode all       # 完整运行全部四个模块并生成报告与策略归档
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
    forecast_12m_growth,
    run_dry_unit_tests as dry_test_4d,
    simulate_ge_4d_clearing,
    solve_ge_4d,
)
from info_micro_solver import (
    InfoMicroParams,
    run_cg_bgms_experiment,
    run_cgk_rct_experiment,
    run_dry_unit_tests as dry_test_info,
)
from ns2010_ge_solver import (
    NS2010Spec,
    build_steady_state_and_grids,
    calibrate_econ_exact_one_sector,
    get_official_specs,
    solve_ns2010_ge,
)


ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "实验输出"
SUMMARY_PATH = OUT_DIR / "ge_benchmark_summary.json"
POLICIES_PATH = OUT_DIR / "re_ge_policies.npz"
REPORT_PATH = OUT_DIR / "ge_benchmark_report.md"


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
    return {"meta": {"project": "MenuLLM", "version": "GE-v1"}}


def _save_summary(data: dict) -> None:
    data.setdefault("meta", {})["updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    SUMMARY_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def run_dry_checks() -> None:
    print("=== [DRY-RUN] 轻量语法、稳态恒等式与网格校验 (不求解一般均衡) ===")
    specs = get_official_specs()
    for key in ("one_sector_median_sm0", "one_sector_median_sm07", "fourteen_sector_sm07"):
        env = build_steady_state_and_grids(specs[key])
        assert abs(float(env["ProbNgr"].sum(axis=1).min()) - 1.0) < 1e-12
        assert abs(float(env["Probas"][0].sum(axis=1).min()) - 1.0) < 1e-12
        print(f"  Model A/B [{key}]: grid={env['rPi'].shape}, FlexSSC={env['FlexSSC']:.5f}, "
              f"FlexSSY={env['FlexSSY']:.5f}, rpinc={env['rpinc']:.5f} -> OK")
    res_4d = dry_test_4d()
    print(f"  Model C [GE-4D]: {res_4d} -> OK")
    res_d = dry_test_info()
    print(f"  Model D [Info-Micro]: {res_d} -> OK")
    print("=== 全部轻量校验通过 ===")


def run_model_a(summary: dict, policies_buf: dict) -> None:
    print("\n================ Model A: NS (2010) 单部门一般均衡 (2021 勘误) ================")
    specs = get_official_specs()
    keys = (
        "one_sector_mean_sm0",
        "one_sector_mean_sm07",
        "one_sector_median_sm0",
        "one_sector_median_sm07",
    )
    res_a = {}
    for k in keys:
        sol = solve_ns2010_ge(specs[k], seed=0, verbose=True)
        res_a[k] = sol["summary"]
        if k in ("one_sector_median_sm0", "one_sector_median_sm07"):
            policies_buf[f"{k}_G"] = sol["G"]
            policies_buf[f"{k}_G_err"] = sol["G_error"]
            policies_buf[f"{k}_rad"] = sol["rad"]
            policies_buf[f"{k}_rp"] = sol["rp"]
            policies_buf[f"{k}_a"] = sol["a"]
            policies_buf[f"{k}_F_idx"] = sol["F_idxs"][0]
            policies_buf[f"{k}_q_rad"] = sol["q_rad"]

    # SDF index audit on median sm=0.7
    spec_lit = replace(specs["one_sector_median_sm07"], sdf_mode="matlab_literal", name="one_sector_median_sm07_matlab_lit")
    sol_lit = solve_ns2010_ge(spec_lit, seed=0, verbose=True)
    res_a["sdf_audit_matlab_literal"] = sol_lit["summary"]

    # Econ-exact Y_t = C_t + M_t calibration (sm=0.70) to anchor Model C
    sol_ex = calibrate_econ_exact_one_sector(sm=0.70, target_freq=0.087, verbose=True)
    res_a["one_sector_median_sm07_econ_exact"] = sol_ex["summary"]
    policies_buf["model_a_econ_exact_G"] = sol_ex["G"]
    policies_buf["model_a_econ_exact_rad"] = sol_ex["rad"]

    summary["model_a_one_sector_ge"] = res_a
    _save_summary(summary)


def run_model_b(summary: dict, policies_buf: dict) -> None:
    print("\n================ Model B: NS (2010) 多部门一般均衡 (6 / 14 部门) ================")
    specs = get_official_specs()
    keys = (
        "six_sector_sm0",
        "six_sector_sm07",
        "fourteen_sector_sm0",
        "fourteen_sector_sm07",
    )
    res_b = {}
    for k in keys:
        sol = solve_ns2010_ge(specs[k], seed=0, verbose=True)
        entry = dict(sol["summary"])
        entry["sector_stats"] = sol["sector_stats"]
        res_b[k] = entry
        if k == "fourteen_sector_sm07":
            policies_buf["fourteen_sm07_G"] = sol["G"]
            policies_buf["fourteen_sm07_G_err"] = sol["G_error"]
            policies_buf["fourteen_sm07_rad"] = sol["rad"]
            policies_buf["fourteen_sm07_q_rad"] = sol["q_rad"]
    summary["model_b_multisector_ge"] = res_b
    _save_summary(summary)


def _calibrate_ge4d_psi_rev(base_params: GE4DParams, target_freq: float = 0.087) -> GE4DParams:
    """在 4D GE 下用粗迭代校准 psi_rev 以匹配 8.7% 低通胀稳态月调价频率。"""
    lo, hi = 0.015, 0.026
    best_p = base_params
    for it in range(5):
        mid = 0.5 * (lo + hi)
        cand = replace(base_params, psi_rev=mid, max_ks_iters=18)
        sol = solve_ge_4d(cand, verbose=False)
        fa = float(np.sum(sol.Q_dist * sol.d_pol))
        best_p = replace(base_params, psi_rev=mid)
        print(f"  [GE-4D cal iter {it+1}] psi_rev={mid:.5f} -> freq={fa*100:.2f}%")
        if abs(fa - target_freq) < 0.0025:
            break
        if fa > target_freq:
            lo = mid
        else:
            hi = mid
    return best_p


def run_model_c(summary: dict, policies_buf: dict) -> None:
    print("\n================ Model C: 单部门 4 维持久趋势一般均衡 (sm=0.70) ================")
    # Anchor psi_rev from Model A econ_exact if already computed
    psi_init = (
        summary.get("model_a_one_sector_ge", {})
        .get("one_sector_median_sm07_econ_exact", {})
        .get("psi_rev_calibrated", 0.02025)
    )
    p_base = GE4DParams(psi_rev=float(psi_init), action_mode="continuous")
    p_cal = _calibrate_ge4d_psi_rev(p_base, target_freq=0.087)

    # 1. Main 4D continuous GE
    sol_c = solve_ge_4d(p_cal, verbose=True)
    # 2. 11-bin discrete menu GE (lossless check for LLM)
    sol_d = solve_ge_4d(replace(p_cal, action_mode="discrete_11"), verbose=True)

    # Export policy tensors for future LLM comparison
    policies_buf["ge4d_z_grid"] = sol_c.z_grid
    policies_buf["ge4d_rad_grid"] = sol_c.rad_grid
    policies_buf["ge4d_a_grid"] = sol_c.a_grid
    policies_buf["ge4d_rp_grid"] = sol_c.rp_grid
    policies_buf["ge4d_G_surf"] = sol_c.G_surf
    policies_buf["ge4d_F_rp"] = sol_c.F_rp
    policies_buf["ge4d_d_pol"] = sol_c.d_pol
    policies_buf["ge4d_disc_F_rp"] = sol_d.F_rp
    policies_buf["ge4d_disc_d_pol"] = sol_d.d_pol

    # 3. Long steady-state market-clearing simulation (both continuous & discrete_11)
    rng = np.random.default_rng(123)
    T_sim, burn = 300, 60
    z_true = np.empty(T_sim, dtype=np.float64)
    dS_sim = np.empty(T_sim, dtype=np.float64)
    zt = p_cal.mu
    for t in range(T_sim):
        zt = (1.0 - p_cal.rho_z) * p_cal.mu + p_cal.rho_z * zt + p_cal.sigma_u * rng.standard_normal()
        z_true[t] = zt
        dS_sim[t] = zt + p_cal.sigma_eta * rng.standard_normal()

    sim_cont = simulate_ge_4d_clearing(sol_c, dS_sim, n_firms=2500, seed=42)
    sim_disc = simulate_ge_4d_clearing(sol_d, dS_sim, n_firms=2500, seed=42)

    def _sim_stats(sol_obj: GE4DSolution, sim_obj: dict) -> dict:
        c_p = sim_obj["c"][burn:]
        pi_p = sim_obj["pi"][burn:]
        fr_p = sim_obj["freq"][burn:]
        f12 = 100.0 * forecast_12m_growth(sim_obj["z_hat"][burn:], sol_obj.params)
        return {
            "psi_rev": sol_obj.params.psi_rev,
            "action_mode": sol_obj.params.action_mode,
            "ks_iters": sol_obj.ks_iters,
            "weighted_g_err": sol_obj.weighted_g_err,
            "max_g_err": sol_obj.max_g_err,
            "bellman_residual": sol_obj.bellman_residual,
            "solve_seconds": sol_obj.solve_seconds,
            "f_a_monthly": float(np.mean(fr_p)),
            "n_a_annual": float(12.0 * np.mean(fr_p)),
            "mean_abs_dp": float(np.mean(sim_obj["mean_abs_dp"][burn:])),
            "frac_increases": float(np.mean(sim_obj["frac_up"][burn:])),
            "var_c_x1e4": float(np.var(c_p, ddof=1)) * 1e4,
            "sd_c": float(np.std(c_p, ddof=1)),
            "pi_ann_mean_pct": float(np.mean(pi_p)) * 1200.0,
            "pi_monthly_sd_pct": float(np.std(pi_p, ddof=1)) * 100.0,
            "exp_12m_mean_pct": float(np.mean(f12)),
            "exp_12m_sd_pct": float(np.std(f12, ddof=1)),
        }

    # 4. Event 1: +1 sigma_eta permanent nominal demand shock IRF (exact GE clearing)
    T_ev, t0_ev = 48, 24
    dS_base = np.full(T_ev, p_cal.mu, dtype=np.float64)
    dS_mon = dS_base.copy()
    dS_mon[t0_ev] += p_cal.sigma_eta
    ev_base = simulate_ge_4d_clearing(sol_c, dS_base, n_firms=3000, seed=77)
    ev_mon = simulate_ge_4d_clearing(sol_c, dS_mon, n_firms=3000, seed=77)
    irf_c_mon = (100.0 * (ev_mon["c"][t0_ev:] - ev_base["c"][t0_ev:]) / p_cal.sigma_eta).tolist()
    irf_p_mon = (100.0 * (ev_mon["log_P"][t0_ev:] - ev_base["log_P"][t0_ev:]) / p_cal.sigma_eta).tolist()

    # 5. Event 2: Real-time +8% annualized persistent inflation/demand surge (z jumps by +0.08/12)
    dS_surge = dS_base.copy()
    dS_surge[t0_ev:] = p_cal.mu + 0.08 / 12.0
    ev_surge = simulate_ge_4d_clearing(sol_c, dS_surge, n_firms=3000, seed=77)
    surge_rows = []
    for h in range(12):
        idx = t0_ev + h
        surge_rows.append({
            "h": h,
            "true_z_ann_pct": (p_cal.mu + 0.08 / 12.0) * 1200.0,
            "re_z_hat_ann_pct": float(ev_surge["z_hat"][idx]) * 1200.0,
            "re_pi_ann_pct": float(ev_surge["pi"][idx]) * 1200.0,
            "re_freq_pct": float(ev_surge["freq"][idx]) * 100.0,
            "re_output_gap_pct": float(ev_surge["c"][idx] - ev_base["c"][idx]) * 100.0,
        })

    # 6. Event 3: Common cost / tariff shocks in GE (sm=0.70 strategic complementarity!)
    # Compare +10%, -10%, +5%, -5%, and phased 4 x +2.5%
    cost_results = {}
    shock_specs = {
        "cost_up_10pct": (0.10, "oneshot"),
        "cost_down_10pct": (-0.10, "oneshot"),
        "cost_up_5pct": (0.05, "oneshot"),
        "cost_down_5pct": (-0.05, "oneshot"),
        "tariff_phased_4x2.5pct": (0.10, "phased4"),
    }
    for sname, (mag, kind) in shock_specs.items():
        tau = np.zeros(T_ev, dtype=np.float64)
        if kind == "oneshot":
            tau[t0_ev:] = mag
        else:
            for q in range(4):
                tau[t0_ev + q :] += mag / 4.0
        ev_tau = simulate_ge_4d_clearing(sol_c, dS_base, common_cost_path=tau, n_firms=3000, seed=77)
        dP = ev_tau["log_P"][t0_ev:] - ev_base["log_P"][t0_ev:]
        dc = ev_tau["c"][t0_ev:] - ev_base["c"][t0_ev:]
        # In NS2010 GE, steady-state long-run P pass-through of permanent cost shock is +mag (since S_t fixed, P rises & C falls)
        pt = (dP / mag).tolist()
        cost_results[sname] = {
            "magnitude": mag,
            "impact_freq_pct": float(ev_tau["freq"][t0_ev]) * 100.0,
            "pass_through_h0": float(pt[0]),
            "pass_through_h1": float(pt[1]),
            "pass_through_h3": float(pt[3]),
            "pass_through_h6": float(pt[6]),
            "pass_through_h11": float(pt[11]),
            "pass_through_path": pt[:12],
            "output_gap_path_pct": (100.0 * dc[:12]).tolist(),
        }

    # 7. Event 4: Disinflation from high inflation (+8% -> 0% excess) sacrifice ratio
    T_dis = 60
    dS_high = np.full(T_dis, p_cal.mu + 0.06 / 12.0, dtype=np.float64)
    dS_dis = dS_high.copy()
    dS_dis[30:] = p_cal.mu  # sudden permanent disinflation of 6pp annualized
    ev_high = simulate_ge_4d_clearing(sol_c, dS_high, n_firms=3000, seed=77)
    ev_dis = simulate_ge_4d_clearing(sol_c, dS_dis, n_firms=3000, seed=77)
    c_loss_path = (100.0 * (ev_dis["c"][30:] - ev_high["c"][30:])).tolist()
    pi_dis_path = (1200.0 * ev_dis["pi"][30:]).tolist()
    # Cumulative annual output loss (%) per 1pp annualized inflation reduction
    cum_output_loss_yr = -float(np.sum(ev_dis["c"][30:54] - ev_high["c"][30:54])) / 12.0 * 100.0
    sacrifice_ratio = cum_output_loss_yr / 6.0

    summary["model_c_ge_4d_persistent"] = {
        "kalman_public": {
            "K_S": sol_c.kalman.K_S,
            "sd_e": sol_c.kalman.sd_e,
            "rho_z": p_cal.rho_z,
            "sigma_u": p_cal.sigma_u,
            "sigma_eta": p_cal.sigma_eta,
        },
        "steady_continuous": _sim_stats(sol_c, sim_cont),
        "steady_discrete_11": _sim_stats(sol_d, sim_disc),
        "monetary_irf": {
            "shock_size": p_cal.sigma_eta,
            "irf_c_pct": irf_c_mon,
            "irf_p_pct": irf_p_mon,
            "cum_output_mult": float(sum(irf_c_mon) / 100.0),
        },
        "realtime_8pct_surge": surge_rows,
        "common_cost_tariffs": cost_results,
        "disinflation_6pp": {
            "sacrifice_ratio_ann": sacrifice_ratio,
            "output_gap_path_pct": c_loss_path[:18],
            "pi_ann_path_pct": pi_dis_path[:18],
        },
    }
    _save_summary(summary)


def run_model_d(summary: dict) -> None:
    print("\n================ Model D: 微观私人信号信息对照 (CG / BGMS / CGK) ================")
    p_info = InfoMicroParams()
    cg_bgms = run_cg_bgms_experiment(p_info, n_histories=40, n_firms=200, T=240, burn=60, seed=2026)
    rct = run_cgk_rct_experiment(p_info, n_firms=4000, seed=2026)
    print(f"  CG (k=3): beta_CG={cg_bgms['k3_quarterly']['beta_cg']['mean']:.3f}, "
          f"BGMS ind_pooled={cg_bgms['k3_quarterly']['beta_ind_pooled']['mean']:.3f}")
    print(f"  CGK RCT: h0 treat={rct['horizons']['h0']['treat_weight']:.3f}, "
          f"h6 treat={rct['horizons']['h6']['treat_weight']:.3f}, ctrl={rct['horizons']['h6']['ctrl_weight']:.3f}")
    summary["model_d_info_micro"] = {
        "cg_bgms": cg_bgms,
        "cgk_rct": rct,
    }
    _save_summary(summary)


def write_markdown_report(summary: dict) -> None:
    lines = [
        "# MenuLLM 一般均衡与微观信息 RE 基准定量报告",
        "",
        f"> 更新时间：{summary.get('meta', {}).get('updated_at', '')}",
        f"> 数据源：[ge_benchmark_summary.json](file:///{SUMMARY_PATH.as_posix()})",
        "",
    ]
    if "model_a_one_sector_ge" in summary or "model_b_multisector_ge" in summary:
        lines += [
            "## 一、Model A & B：NS (2010, QJE) 2021 勘误 Table VI 复现对照",
            "",
            "| 模型规格 | $s_m$ | 官方 2021 勘误 $V(C_t)\\times 10^4$ | 本文复现 $V_{\\text{Sim}}$ | 本文平稳 $V_Q$ | 月调价频率 | 中位/平均幅度 | 耗时 |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        targets = {
            "one_sector_mean_sm0": ("单部门（均值）", "0.060"),
            "one_sector_mean_sm07": ("单部门（均值）", "0.171"),
            "one_sector_median_sm0": ("单部门（中位）", "0.265"),
            "one_sector_median_sm07": ("单部门（中位）", "0.653"),
            "six_sector_sm0": ("6 部门模型", "0.136"),
            "six_sector_sm07": ("6 部门模型", "0.457"),
            "fourteen_sector_sm0": ("14 部门模型", "0.185"),
            "fourteen_sector_sm07": ("14 部门模型", "0.685"),
        }
        merged = {}
        merged.update(summary.get("model_a_one_sector_ge", {}))
        merged.update(summary.get("model_b_multisector_ge", {}))
        for k, (label, tgt) in targets.items():
            if k in merged:
                r = merged[k]
                lines.append(
                    f"| {label} | {r['sm']:.1f} | {tgt} | **{r['var_c_sim_x1e4']:.3f}** | "
                    f"{r['var_c_q_x1e4']:.3f} | {r['av_freq']*100:.2f}% | {r['av_size_pc']*100:.2f}% | {r['solve_seconds']:.1f}s |"
                )
        lines.append("")

    if "model_c_ge_4d_persistent" in summary:
        mc = summary["model_c_ge_4d_persistent"]
        sc = mc["steady_continuous"]
        sd = mc["steady_discrete_11"]
        ct = mc["common_cost_tariffs"]
        lines += [
            "## 二、Model C：4 维持久趋势单部门一般均衡（$s_m=0.70$）",
            "",
            f"- 稳态公共卡尔曼增益：$K_S = {mc['kalman_public']['K_S']:.4f}$，$\\sigma_e = {mc['kalman_public']['sd_e']*100:.2f}\\%$。",
            f"- 连续调价 vs 11 档离散菜单：月频 {sc['f_a_monthly']*100:.2f}% vs {sd['f_a_monthly']*100:.2f}%，产出方差 {sc['var_c_x1e4']:.3f} vs {sd['var_c_x1e4']:.3f}（$\\times 10^{-4}$）。",
            f"- 战略互补（$s_m=0.70$）下的共同成本首月传导：+10% 为 {ct['cost_up_10pct']['pass_through_h0']*100:.1f}%，-10% 为 {ct['cost_down_10pct']['pass_through_h0']*100:.1f}%，分阶段 $4\\times 2.5\\%$ 为 {ct['tariff_phased_4x2.5pct']['pass_through_h0']*100:.1f}%。",
            f"- 6pp 永久反通胀产出牺牲率：{mc['disinflation_6pp']['sacrifice_ratio_ann']:.3f}。",
            "",
        ]

    if "model_d_info_micro" in summary:
        md = summary["model_d_info_micro"]
        q = md["cg_bgms"]["k3_quarterly"]
        r = md["cgk_rct"]["horizons"]
        lines += [
            "## 三、Model D：私人信号微观信息对照基线",
            "",
            f"- CG 季度群体斜率 $\\beta_{{\\text{{CG}}}} = {q['beta_cg']['mean']:+.3f}$（SE {q['beta_cg']['se']:.3f}）；BGMS 个体斜率 $\\beta_{{\\text{{ind}}}} = {q['beta_ind_pooled']['mean']:+.3f}$（95% CI [{q['beta_ind_pooled']['ci95'][0]:+.3f}, {q['beta_ind_pooled']['ci95'][1]:+.3f}]）。",
            f"- CGK RCT 干预组权重：$h=0$ 为 {r['h0']['treat_weight']:.3f}，$h=6$ 为 {r['h6']['treat_weight']:.3f}（无遗忘）；对照组 $h=6$ 追至 {r['h6']['ctrl_weight']:.3f}。",
            "",
        ]

    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="MenuLLM General Equilibrium RE Benchmark Runner")
    parser.add_argument(
        "--mode",
        choices=["dry-run", "model_a", "model_b", "model_c", "model_d", "all"],
        default="dry-run",
        help="选择运行模式（默认 dry-run 仅执行快速单元测试，不跑重均衡计算）",
    )
    parser.add_argument(
        "--out-dir",
        default=None,
        help="可选自定义输出目录（用于 offload 远端先写入非同步盘，跑完再拷回同步目录）",
    )
    args = parser.parse_args()
    _configure_out_dir(args.out_dir)

    if args.mode == "dry-run":
        run_dry_checks()
        return

    t_all = time.perf_counter()
    summary = _load_existing_summary()
    policies_buf: dict = {}
    if POLICIES_PATH.exists():
        with np.load(POLICIES_PATH) as existing:
            for k in existing.files:
                policies_buf[k] = existing[k]

    if args.mode in ("model_a", "all"):
        run_model_a(summary, policies_buf)
    if args.mode in ("model_b", "all"):
        run_model_b(summary, policies_buf)
    if args.mode in ("model_c", "all"):
        run_model_c(summary, policies_buf)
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
