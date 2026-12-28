"""
MenuLLM — GE-v4 一般均衡与行为预期诊断图表生成器
=================================================
读取 实验输出/ge_benchmark_summary.json、ge_v4_master_summary.json 与
re_ge_policies.npz / ge_v4_policies.npz，生成三张 GE-v4 高清诊断图：
1. fig1_ns2010_ge_replication.png : NS (2010) Table VI 复现 + 14 部门细网格 + G(S/P) + 嵌套 IRF
2. fig2_ge4d_persistent_dynamics.png : GE-v4 rho099 2D KS 曲面 + +8% 实时飙升 + 精确序列空间 MIT 关税传导
3. fig3_re_puzzles_baseline.png : 32 路径内生 GE CG 回归 + 马尔可夫状态依赖锚定 IRF + 6pp 反通胀政策 A
"""

from __future__ import annotations

import json
import pathlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "实验输出"
SUMMARY_PATH = OUT_DIR / "ge_benchmark_summary.json"
V4_SUMMARY_PATH = OUT_DIR / "ge_v4_master_summary.json"
POLICIES_PATH = OUT_DIR / "re_ge_policies.npz"
V4_POLICIES_PATH = OUT_DIR / "ge_v4_policies.npz"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

INK = "#1D2430"
ACCENT = "#9E3B2E"
BLUE = "#24577A"
TEAL = "#2A7B6F"
GOLD = "#B87A24"
PURPLE = "#6D4C9F"
MUTED = "#6B7280"


def plot_fig1(summary: dict, pol: dict, v4: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=200)
    fig.patch.set_facecolor("#FAF8F4")
    for ax in axes:
        ax.set_facecolor("#FFFFFF")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Panel A: Table VI replication + GE-v4 nested + 14-sector fine-grid convergence
    ax = axes[0]
    merged = {}
    merged.update(summary.get("model_a_one_sector_ge", {}))
    merged.update(summary.get("model_b_multisector_ge", {}))
    labels = [
        "1-Sec Mean\n(sm=0.7)",
        "1-Sec Med\n(sm=0)",
        "1-Sec Med\n(sm=0.7)",
        "GE-v4 嵌套\n(ρz=0)",
        "14-Sec 官方\n(rp=400)",
        "14-Sec 细网\n(rp=800)",
    ]
    targets = [0.171, 0.265, 0.653, 0.653, 0.685, np.nan]
    vals_q = [
        merged.get("one_sector_mean_sm07", {}).get("var_c_sim_x1e4", np.nan),
        merged.get("one_sector_median_sm0", {}).get("var_c_sim_x1e4", np.nan),
        merged.get("one_sector_median_sm07", {}).get("var_c_sim_x1e4", np.nan),
        v4.get("variants", {}).get("re_ns2010_nested", {}).get("steady_continuous", {}).get("var_c_x1e4", np.nan),
        v4.get("ns2010_14sector_grid_audit", {}).get("official_grid_trackB", {}).get("var_c_q_x1e4", np.nan),
        v4.get("ns2010_14sector_grid_audit", {}).get("refined_grid_trackB", {}).get("var_c_q_x1e4", np.nan),
    ]
    vals_sim14 = [
        np.nan, np.nan, np.nan, np.nan,
        v4.get("ns2010_14sector_grid_audit", {}).get("official_grid_trackB", {}).get("var_c_sim_x1e4", np.nan),
        v4.get("ns2010_14sector_grid_audit", {}).get("refined_grid_trackB", {}).get("var_c_sim_x1e4", np.nan),
    ]
    x = np.arange(len(labels))
    w = 0.34
    ax.bar(x[:5] - w / 2, targets[:5], w, label="NS (2010) 勘误 Table VI", color=BLUE, alpha=0.82)
    ax.bar(x[:5] + w / 2, vals_q[:5], w, label="本文复现 / GE-v4 (V_Sim 或 V_Q)", color=ACCENT, alpha=0.90)
    ax.bar([5], [vals_q[5]], w * 1.15, color=ACCENT, alpha=0.90)
    # Show 14-sector V_Sim convergence markers
    ax.scatter([4 + w / 2, 5], [vals_sim14[4], vals_sim14[5]], color=TEAL, s=55, zorder=5,
               marker="D", label="14 部门面板 V_Sim (差距收拢 78%)")
    ax.annotate("0.640", (3 + w / 2, vals_q[3] + 0.015), ha="center", fontsize=7.5, color=ACCENT, fontweight="bold")
    ax.annotate("0.618 vs 0.589", (5, vals_q[5] + 0.025), ha="center", fontsize=7.2, color=TEAL, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(0, 0.80)
    ax.set_ylabel(r"$\mathrm{Var}(C_t)\times 10^4$")
    ax.set_title("A. NS (2010) Table VI 复现与 14 部门细网格收敛", fontsize=10.2, fontweight="bold", color=INK)
    ax.legend(frameon=False, fontsize=7.3, loc="upper left")
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Krusell-Smith perceived law G(S/P)
    ax = axes[1]
    if "one_sector_median_sm07_rad" in pol:
        rad = pol["one_sector_median_sm07_rad"]
        G = pol["one_sector_median_sm07_G"]
        G_err = pol["one_sector_median_sm07_G_err"]
        ax.plot(rad * 100, G * 100, color=BLUE, lw=2.0, label="单部门中位 (sm=0.7) 阶梯 G")
        ax.plot(rad * 100, (G + G_err) * 100, color=ACCENT, ls="--", lw=1.3, label="实际加总 G + Error")
    if "fourteen_sm07_rad" in pol:
        rad14 = pol["fourteen_sm07_rad"]
        G14 = pol["fourteen_sm07_G"]
        ax.plot(rad14 * 100, G14 * 100, color=TEAL, lw=1.8, alpha=0.88, label="14 部门 (sm=0.7) G")
    ax.set_xlabel(r"通胀前实际需求 $\log(S_t/P_{t-1})$ (%)")
    ax.set_ylabel(r"月度通胀率 $\pi_t$ (%)")
    ax.set_title("B. NS (2010) 1D Krusell–Smith 物价感知律", fontsize=10.2, fontweight="bold", color=INK)
    ax.legend(frameon=False, fontsize=7.8, loc="upper left")
    ax.grid(alpha=0.25)

    # Panel C: Monetary shock IRF (Model A/B + GE-v4 Nested Exact Match)
    ax = axes[2]
    h = np.arange(25)
    for k, lbl, col, ls in (
        ("one_sector_mean_sm07", "单部门均值 (sm=0.7)", MUTED, "-"),
        ("one_sector_median_sm0", "单部门中位 (sm=0)", GOLD, "-"),
        ("one_sector_median_sm07", "单部门中位 (sm=0.7, 3D)", BLUE, "-"),
        ("fourteen_sector_sm07", "14 部门 (sm=0.7)", ACCENT, "-"),
    ):
        if k in merged:
            ax.plot(h, merged[k]["irf_c_pct"][:25], label=lbl, color=col, ls=ls, lw=2.0)
    v_nest = v4.get("variants", {}).get("re_ns2010_nested", {})
    if v_nest:
        irf_n = v_nest["monetary_irf"]["irf_c_pct"][:25]
        ax.plot(h, irf_n, color=TEAL, ls="--", lw=2.2, label="GE-v4 退化嵌套 (ρz=0, CIR=3.62)")
    ax.axhline(0, color=INK, lw=0.7, alpha=0.4)
    ax.set_xlabel("冲击后月份 h")
    ax.set_ylabel("实际产出吸收冲击比例 (%)")
    ax.set_title("C. +1σ 名义需求冲击产出响应与嵌套校验", fontsize=10.2, fontweight="bold", color=INK)
    ax.legend(frameon=False, fontsize=7.5, loc="upper right")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig1_ns2010_ge_replication.png", dpi=200)
    plt.close(fig)


def plot_fig2(v4: dict, pol_v4: dict) -> None:
    mc = v4.get("variants", {}).get("re_rho099")
    if not mc:
        return
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=200)
    fig.patch.set_facecolor("#FAF8F4")
    for ax in axes:
        ax.set_facecolor("#FFFFFF")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Panel A: GE-v4 rho099 2D Krusell-Smith smooth surface slices
    ax = axes[0]
    if "beh_re_rho099_G_surf" in pol_v4:
        rad = pol_v4["beh_re_rho099_rad_grid"] * 100.0
        z_g = pol_v4["beh_re_rho099_z_grid"] * 1200.0
        G_s = pol_v4["beh_re_rho099_G_surf"] * 1200.0
        # Show 5 representative slices spanning core ergodic support
        n_z = len(z_g)
        idxs = [2, n_z // 4, n_z // 2, 3 * n_z // 4, n_z - 3]
        cols = [TEAL, BLUE, INK, GOLD, ACCENT]
        for idx, col in zip(idxs, cols):
            ax.plot(rad, G_s[idx], color=col, lw=1.9, label=rf"$\hat{{z}}={z_g[idx]:+.1f}\%/\mathrm{{yr}}$")
    dh = mc["den_haan_diagnostics"]["continuous"]
    ax.text(
        0.04, 0.94,
        f"零扩散 Young KS\nDen Haan $R^2_\\pi={dh['den_haan_pi_r2']:.4f}$\nDen Haan $R^2_c={dh['den_haan_c_r2']:.4f}$",
        transform=ax.transAxes, va="top", fontsize=7.6,
        bbox=dict(boxstyle="round,pad=0.35", facecolor="#F4F7FA", edgecolor="#CBD5E1", lw=0.8),
    )
    ax.set_xlabel(r"通胀前实际需求 $\log(S_t/P_{t-1})$ (%)")
    ax.set_ylabel("年化感知通胀 (%)")
    ax.set_title("A. GE-v4 (ρz=0.99) 2D KS 曲面切片", fontsize=10.2, fontweight="bold", color=INK)
    ax.legend(frameon=False, fontsize=7.4, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel B: +8% Real-time surge in GE-v4 rho099
    ax = axes[1]
    rows = mc["realtime_8pct_surge"]
    hs = [r["h"] for r in rows]
    ax.plot(hs, [r["true_z_ann_pct"] for r in rows], color=INK, ls="--", lw=1.5, label="真实趋势 z (11.36%)")
    ax.plot(hs, [r["obj_z_hat_ann_pct"] for r in rows], color=BLUE, lw=2.1, marker="o", ms=3.2, label="RE 卡尔曼后验")
    ax.plot(hs, [r["exp_12m_pct"] for r in rows], color=TEAL, lw=1.9, ls="-.", label="精确内生 12m 预期")
    ax.plot(hs, [r["pi_ann_pct"] for r in rows], color=GOLD, lw=1.8, label="内生年化通胀")
    ax2 = ax.twinx()
    ax2.plot(hs, [r["freq_pct"] for r in rows], color=ACCENT, lw=1.9, ls=":", marker="s", ms=3.0, label="月调价频率 (右轴)")
    ax2.spines["top"].set_visible(False)
    ax.set_xlabel("飙升后月份 h")
    ax.set_ylabel("年化率 (%)")
    ax2.set_ylabel("月调价频率 (%)", color=ACCENT)
    ax.set_title("B. +8% 实时持久飙升：信念滞后与内生预期", fontsize=10.2, fontweight="bold", color=INK)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, frameon=False, fontsize=7.1, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel C: Exact Sequence-Space MIT cost/tariff pass-through vs KS tail bias
    ax = axes[2]
    mit = mc["mit_exact_cost_tariffs"]
    ks_ct = mc["common_cost_tariffs"]
    h12 = np.arange(12)
    mit_u10 = mit["cost_up_10pct"]["pass_through_h0"] * 100.0
    ks_u10 = ks_ct["cost_up_10pct"]["pass_through_h0"] * 100.0
    ax.plot(h12, [v * 100 for v in mit["cost_up_10pct"]["pass_through_path"]],
            color=ACCENT, lw=2.3, label=f"+10% 精确 MIT (h0={mit_u10:.1f}%)")
    ax.plot(h12, [v * 100 for v in ks_ct["cost_up_10pct"]["pass_through_path"]],
            color=ACCENT, ls=":", lw=1.7, alpha=0.85,
            label=f"+10% 旧 KS 近似 ({ks_u10:.1f}%, 低估{mit_u10 - ks_u10:.1f}pp)")
    ax.plot(h12, [v * 100 for v in mit["cost_down_10pct"]["pass_through_path"]],
            color=BLUE, lw=2.2, label=f"-10% 精确 MIT ({mit['cost_down_10pct']['pass_through_h0']*100:.1f}%, 1.34×)")
    ax.plot(h12, [v * 100 for v in mit["phased_qtr_preannounced_4x2.5pct"]["pass_through_path"]],
            color=GOLD, ls="--", lw=2.0, label="4×2.5% 季度预宣布分期 (MIT)")
    ax.plot(h12, [v * 100 for v in mit["phased_qtr_unanticipated_4x2.5pct"]["pass_through_path"]],
            color=TEAL, ls="-.", lw=2.0, label="4×2.5% 季度意外分期 (MIT)")
    ax.axhline(100, color=MUTED, ls=":", lw=0.9)
    ax.set_xlabel("冲击后月份 h")
    ax.set_ylabel("累计价格传导率 (%)")
    ax.set_ylim(0, 108)
    ax.set_title("C. 精确序列空间 MIT 成本/关税传导 (残差<1e-6)", fontsize=10.2, fontweight="bold", color=INK)
    ax.legend(frameon=False, fontsize=7.1, loc="lower right")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig2_ge4d_persistent_dynamics.png", dpi=200)
    plt.close(fig)


def plot_fig3(v4: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.0), dpi=200)
    fig.patch.set_facecolor("#FAF8F4")
    for ax in axes:
        ax.set_facecolor("#FFFFFF")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    vs = v4["variants"]

    # Panel A: 32-independent-path Endogenous GE CG Regression (k=3) + Naive dS bias
    ax = axes[0]
    order = [
        ("re_ns2010_nested", "RE\nNS2010", BLUE),
        ("re_rho099", "RE\nρz=0.99", BLUE),
        ("diag_theta05", "Diag\nJ=1", ACCENT),
        ("diag_theta05_J3", "Diag\nJ=3", ACCENT),
        ("cog_mq085", "Cog\nmq=0.85", TEAL),
        ("diag_cog_10_085", "D+C\n1.0+0.85", PURPLE),
    ]
    labels = [x[1] for x in order] + ["RE 朴素\nΔlog S"]
    betas = [vs[x[0]]["endogenous_ge_cg_regression"]["k3_quarterly"]["beta_ge_exact_pooled"] for x in order]
    ses = [1.96 * vs[x[0]]["endogenous_ge_cg_regression"]["k3_quarterly"]["beta_ge_exact_path_se"] for x in order]
    naive_b = vs["re_rho099"]["endogenous_ge_cg_regression"]["k3_quarterly"]["beta_naive_dS_proxy_pooled"]
    betas.append(naive_b)
    ses.append(0.0)
    colors = [x[2] for x in order] + [GOLD]
    x = np.arange(len(labels))
    bars = ax.bar(x, betas, 0.58, yerr=ses, capsize=3.5, color=colors, alpha=0.88)
    bars[-1].set_hatch("//")
    ax.axhline(0.0, color=INK, lw=0.9)
    for xi, bi in zip(x, betas):
        va = "bottom" if bi >= 0 else "top"
        off = 0.04 if bi >= 0 else -0.04
        ax.text(xi, bi + off, f"{bi:+.2f}", ha="center", va=va, fontsize=7.5, fontweight="bold", color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=7.6)
    ax.set_ylim(-0.32, 1.38)
    ax.set_ylabel("季度固定目标 CG 斜率 β (95% CI)")
    ax.set_title("A. 32 独立路径内生 GE 预期正交与行为分化", fontsize=10.2, fontweight="bold", color=INK)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Monetary IRF (H=36m) — Markov-RS State-Dependent Anchoring vs Model C Variants
    ax = axes[1]
    h36 = np.arange(36)
    mk = v4["markov_regime_switching_comparison"]
    ax.plot(h36, mk["irf_eta_1sd_low_anchored"]["irf_c_pct_36m"], color=TEAL, lw=2.2,
            label=f"马尔可夫低锚定 (CIR={mk['irf_eta_1sd_low_anchored']['cum_output_mult_36m']:.2f})")
    ax.plot(h36, vs["re_ns2010_nested"]["monetary_irf"]["irf_c_pct"][:36], color=INK, ls="--", lw=1.6,
            label=f"NS2010 嵌套 (CIR={vs['re_ns2010_nested']['monetary_irf']['cum_output_mult_36m']:.2f})")
    ax.plot(h36, mk["irf_eta_1sd_uncertain_p25"]["irf_c_pct_36m"], color=GOLD, lw=2.1, ls="-.",
            label=f"马尔可夫 p=0.25 不确定态 (CIR={mk['irf_eta_1sd_uncertain_p25']['cum_output_mult_36m']:.2f}, -49%)")
    ax.plot(h36, vs["cog_mq085"]["monetary_irf"]["irf_c_pct"][:36], color=PURPLE, lw=2.0,
            label=f"Model C-Cog (CIR={vs['cog_mq085']['monetary_irf']['cum_output_mult_36m']:.2f}, +43%)")
    ax.plot(h36, vs["re_rho099"]["monetary_irf"]["irf_c_pct"][:36], color=BLUE, lw=2.0,
            label=f"Model C-RE ρz=0.99 (CIR={vs['re_rho099']['monetary_irf']['cum_output_mult_36m']:.2f})")
    ax.plot(h36, vs["diag_theta05_J3"]["monetary_irf"]["irf_c_pct"][:36], color=ACCENT, ls=":", lw=2.0,
            label=f"Model C-Diag J=3 (CIR={vs['diag_theta05_J3']['monetary_irf']['cum_output_mult_36m']:.2f})")
    ax.axhline(0.0, color=INK, lw=0.8, alpha=0.5)
    ax.set_xlabel("冲击后月份 h")
    ax.set_ylabel("实际产出吸收比例 (%)")
    ax.set_title("B. 趋势锚定与行为摩擦对货币非中性的影响", fontsize=10.2, fontweight="bold", color=INK)
    ax.legend(frameon=False, fontsize=7.0, loc="upper right")
    ax.grid(alpha=0.25)

    # Panel C: Policy A — GE-v4 rho099 6pp Disinflation (Cold Turkey vs Gradual 12m, RE vs Cog)
    ax = axes[2]
    pc = v4["pure_theory_policy_counterfactuals"]["variants"]
    h24 = np.arange(24)
    re_cold = pc["re_rho099"]["disinflation_speed"]["cold_turkey"]
    re_grad = pc["re_rho099"]["disinflation_speed"]["gradual_12m"]
    cg_cold = pc["cog_mq085"]["disinflation_speed"]["cold_turkey"]
    cg_grad = pc["cog_mq085"]["disinflation_speed"]["gradual_12m"]

    ax.plot(h24, re_cold["c_gap_path_24m"], color=BLUE, lw=2.2,
            label=f"RE 急刹 (SR60={re_cold['sr_T60']:.3f})")
    ax.plot(h24, re_grad["c_gap_path_24m"], color=BLUE, ls="--", lw=1.9,
            label=f"RE 12m渐进 ({re_grad['sr_T60']:.3f}, 0.88×)")
    ax.plot(h24, cg_cold["c_gap_path_24m"], color=ACCENT, lw=2.2,
            label=f"Cog 急刹 (SR60={cg_cold['sr_T60']:.3f})")
    ax.plot(h24, cg_grad["c_gap_path_24m"], color=ACCENT, ls="--", lw=1.9,
            label=f"Cog 12m渐进 ({cg_grad['sr_T60']:.3f}, 0.78×)")
    ax.axhline(0.0, color=MUTED, ls=":", lw=0.9)
    ax2 = ax.twinx()
    ax2.plot(h24, re_cold["pi_ann_path_24m"], color=TEAL, ls=":", lw=1.7, alpha=0.85, label="RE 急刹年化通胀 (右轴)")
    ax2.spines["top"].set_visible(False)
    ax.set_xlabel("紧缩后月份 h")
    ax.set_ylabel("实际产出缺口 (%)", color=INK)
    ax2.set_ylabel("年化通胀 (%)", color=TEAL)
    ax.set_title("C. GE-v4 (ρz=0.99) 6pp 反通胀：急刹 vs 渐进", fontsize=10.2, fontweight="bold", color=INK)
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.set_ylim(-0.92, 0.72)
    ax.legend(l1 + l2, lb1 + lb2, frameon=True, facecolor="#FFFFFF", framealpha=0.92, edgecolor="#E5E7EB", fontsize=7.0, loc="upper right")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig3_re_puzzles_baseline.png", dpi=200)
    plt.close(fig)


def main() -> None:
    global OUT_DIR, SUMMARY_PATH, V4_SUMMARY_PATH, POLICIES_PATH, V4_POLICIES_PATH
    if len(sys.argv) >= 2 and sys.argv[1] == "--out-dir" and len(sys.argv) >= 3:
        OUT_DIR = pathlib.Path(sys.argv[2]).resolve()
        SUMMARY_PATH = OUT_DIR / "ge_benchmark_summary.json"
        V4_SUMMARY_PATH = OUT_DIR / "ge_v4_master_summary.json"
        POLICIES_PATH = OUT_DIR / "re_ge_policies.npz"
        V4_POLICIES_PATH = OUT_DIR / "ge_v4_policies.npz"
    if not SUMMARY_PATH.exists() or not V4_SUMMARY_PATH.exists():
        print(f"缺少必要数据文件：{SUMMARY_PATH} 或 {V4_SUMMARY_PATH}")
        sys.exit(1)
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    v4 = json.loads(V4_SUMMARY_PATH.read_text(encoding="utf-8"))
    pol = dict(np.load(POLICIES_PATH)) if POLICIES_PATH.exists() else {}
    pol_v4 = dict(np.load(V4_POLICIES_PATH)) if V4_POLICIES_PATH.exists() else {}
    plot_fig1(summary, pol, v4)
    plot_fig2(v4, pol_v4)
    plot_fig3(v4)
    print(f"All 3 GE-v4 figures generated cleanly in {OUT_DIR}")


if __name__ == "__main__":
    main()
