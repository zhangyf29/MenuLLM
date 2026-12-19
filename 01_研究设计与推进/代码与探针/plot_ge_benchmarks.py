"""
MenuLLM — 一般均衡与微观信息 RE 基准诊断图表生成器
==================================================
读取 实验输出/ge_benchmark_summary.json 与 re_ge_policies.npz，生成三张高清诊断图：
1. fig1_ns2010_ge_replication.png : NS2010 Table VI 复现对照 + G(S/P) 感知律 + 货币非中性脉冲响应
2. fig2_ge4d_persistent_dynamics.png : 4D GE 2D 感知律曲面 + +8% 实时飙升 + 战略互补关税传导
3. fig3_re_puzzles_baseline.png : 四大经验谜题 RE 基准（CG/BGMS、CGK RCT、涨跌非对称、反通胀）

运行前提：先执行 run_all_ge_benchmarks.py --mode all 生成结果数据。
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
POLICIES_PATH = OUT_DIR / "re_ge_policies.npz"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

INK = "#1D2430"
ACCENT = "#9E3B2E"
BLUE = "#24577A"
TEAL = "#2A7B6F"
GOLD = "#B87A24"
MUTED = "#6B7280"


def plot_fig1(summary: dict, pol: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=180)
    fig.patch.set_facecolor("#FAF8F4")
    for ax in axes:
        ax.set_facecolor("#FFFFFF")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Panel A: Table VI replication bar chart
    ax = axes[0]
    merged = {}
    merged.update(summary.get("model_a_one_sector_ge", {}))
    merged.update(summary.get("model_b_multisector_ge", {}))
    labels = ["1-Sec Mean\n(sm=0.7)", "1-Sec Med\n(sm=0)", "1-Sec Med\n(sm=0.7)", "14-Sec\n(sm=0)", "14-Sec\n(sm=0.7)"]
    keys = ["one_sector_mean_sm07", "one_sector_median_sm0", "one_sector_median_sm07", "fourteen_sector_sm0", "fourteen_sector_sm07"]
    targets = [0.171, 0.265, 0.653, 0.185, 0.685]
    vals = []
    for k in keys:
        if k not in merged:
            vals.append(np.nan)
        elif k.startswith("one_sector"):
            vals.append(merged[k]["var_c_sim_x1e4"])
        else:
            vals.append(merged[k]["var_c_q_x1e4"])
    x = np.arange(len(labels))
    w = 0.36
    ax.bar(x - w / 2, targets, w, label="NS (2010) 2021 勘误目标", color=BLUE, alpha=0.85)
    ax.bar(x + w / 2, vals, w, label="本文 Python-GE 复现", color=ACCENT, alpha=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel(r"$\mathrm{Var}(C_t)\times 10^4$")
    ax.set_title("A. NS (2010) Table VI 复现对照", fontsize=10.5, fontweight="bold", color=INK)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: Krusell-Smith perceived law G(S/P)
    ax = axes[1]
    if "one_sector_median_sm07_rad" in pol:
        rad = pol["one_sector_median_sm07_rad"]
        G = pol["one_sector_median_sm07_G"]
        G_err = pol["one_sector_median_sm07_G_err"]
        ax.plot(rad * 100, G * 100, color=BLUE, lw=2, label="单部门中位 (sm=0.7) 阶梯 G")
        ax.plot(rad * 100, (G + G_err) * 100, color=ACCENT, ls="--", lw=1.4, label="实际加总 G + Error")
    if "fourteen_sm07_rad" in pol:
        rad14 = pol["fourteen_sm07_rad"]
        G14 = pol["fourteen_sm07_G"]
        ax.plot(rad14 * 100, G14 * 100, color=TEAL, lw=1.8, alpha=0.85, label="14 部门 (sm=0.7) G")
    ax.set_xlabel(r"通胀前实际需求 $\log(S_t/P_{t-1})$ (%)")
    ax.set_ylabel(r"月度通胀率 $\pi_t$ (%)")
    ax.set_title("B. Krusell–Smith 物价感知律", fontsize=10.5, fontweight="bold", color=INK)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)

    # Panel C: Monetary shock IRF (real output share)
    ax = axes[2]
    h = np.arange(25)
    for k, lbl, col in (
        ("one_sector_mean_sm07", "单部门均值 (sm=0.7)", MUTED),
        ("one_sector_median_sm0", "单部门中位 (sm=0)", GOLD),
        ("one_sector_median_sm07", "单部门中位 (sm=0.7)", BLUE),
        ("fourteen_sector_sm07", "14 部门 (sm=0.7)", ACCENT),
    ):
        if k in merged:
            ax.plot(h, merged[k]["irf_c_pct"], label=lbl, color=col, lw=2)
    ax.set_xlabel("冲击后月份 h")
    ax.set_ylabel("实际产出吸收冲击比例 (%)")
    ax.set_title("C. +1σ 名义需求冲击的实际产出脉冲响应", fontsize=10.5, fontweight="bold", color=INK)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig1_ns2010_ge_replication.png", dpi=180)
    plt.close(fig)


def plot_fig2(summary: dict, pol: dict) -> None:
    mc = summary.get("model_c_ge_4d_persistent")
    if not mc:
        return
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=180)
    fig.patch.set_facecolor("#FAF8F4")
    for ax in axes:
        ax.set_facecolor("#FFFFFF")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    # Panel A: 2D Krusell-Smith slices G(x, z_hat)
    ax = axes[0]
    if "ge4d_G_surf" in pol:
        rad = pol["ge4d_rad_grid"] * 100
        z_g = pol["ge4d_z_grid"] * 1200
        G_s = pol["ge4d_G_surf"] * 1200
        idxs = [0, len(z_g) // 4, len(z_g) // 2, 3 * len(z_g) // 4, len(z_g) - 1]
        cols = [TEAL, BLUE, INK, GOLD, ACCENT]
        for idx, col in zip(idxs, cols):
            ax.plot(rad, G_s[idx], color=col, lw=1.8, label=rf"$\hat{{z}}={z_g[idx]:.1f}\%$")
    ax.set_xlabel(r"$\log(S_t/P_{t-1})$ (%)")
    ax.set_ylabel("年化感知通胀 (%)")
    ax.set_title("A. 4D GE 二维 Krusell–Smith 曲面切片", fontsize=10.5, fontweight="bold", color=INK)
    ax.legend(frameon=False, fontsize=7.8)
    ax.grid(alpha=0.25)

    # Panel B: +8% Real-time surge belief & frequency
    ax = axes[1]
    rows = mc["realtime_8pct_surge"]
    hs = [r["h"] for r in rows]
    ax.plot(hs, [r["true_z_ann_pct"] for r in rows], color=INK, ls="--", lw=1.6, label="真实趋势 z (11.36%)")
    ax.plot(hs, [r["re_z_hat_ann_pct"] for r in rows], color=BLUE, lw=2.2, marker="o", ms=4, label="RE 后验趋势信念")
    ax.plot(hs, [r["re_pi_ann_pct"] for r in rows], color=GOLD, lw=1.8, label="内生年化通胀")
    ax2 = ax.twinx()
    ax2.plot(hs, [r["re_freq_pct"] for r in rows], color=ACCENT, lw=2.0, ls=":", marker="s", ms=3.5, label="月调价频率 (右轴)")
    ax.set_xlabel("飙升后月份 h")
    ax.set_ylabel("年化率 (%)")
    ax2.set_ylabel("月调价频率 (%)", color=ACCENT)
    ax.set_title("B. +8% 实时持久飙升：RE 信念滞后与频率", fontsize=10.5, fontweight="bold", color=INK)
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, frameon=False, fontsize=7.5, loc="lower right")
    ax.grid(alpha=0.25)

    # Panel C: Common cost / tariff pass-through under sm=0.70 GE
    ax = axes[2]
    ct = mc["common_cost_tariffs"]
    h12 = np.arange(12)
    for key, lbl, col, ls in (
        ("cost_up_10pct", "+10% 一次性成本冲击", ACCENT, "-"),
        ("cost_down_10pct", "-10% 一次性成本冲击", BLUE, "-"),
        ("cost_up_5pct", "+5% 一次性成本冲击", GOLD, "--"),
        ("tariff_phased_4x2.5pct", "分阶段 4×2.5% 关税", TEAL, "-."),
    ):
        if key in ct:
            ax.plot(h12, [v * 100 for v in ct[key]["pass_through_path"]], label=lbl, color=col, ls=ls, lw=2)
    ax.axhline(100, color=MUTED, ls=":", lw=1)
    ax.set_xlabel("冲击后月份 h")
    ax.set_ylabel("累计价格传导率 (%)")
    ax.set_title("C. sm=0.70 战略互补下的关税/成本传导", fontsize=10.5, fontweight="bold", color=INK)
    ax.legend(frameon=False, fontsize=7.8)
    ax.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig2_ge4d_persistent_dynamics.png", dpi=180)
    plt.close(fig)


def plot_fig3(summary: dict) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), dpi=180)
    fig.patch.set_facecolor("#FAF8F4")
    for ax in axes:
        ax.set_facecolor("#FFFFFF")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    md = summary.get("model_d_info_micro")
    # Panel A: CG vs BGMS slopes
    ax = axes[0]
    if md:
        q = md["cg_bgms"]["k3_quarterly"]
        cats = ["CG 群体\n(季度)", "BGMS 个体\n(Pooled)", "BGMS 个体\n(FE)"]
        re_vals = [q["beta_cg"]["mean"], q["beta_ind_pooled"]["mean"], q["beta_ind_fe"]["mean"]]
        re_err = [1.96 * q["beta_cg"]["se"], 1.96 * q["beta_ind_pooled"]["se"], 1.96 * q["beta_ind_fe"]["se"]]
        emp_vals = [0.616, -0.19, -0.19]
        x = np.arange(3)
        ax.bar(x - 0.18, emp_vals, 0.34, color=BLUE, alpha=0.85, label="实证靶子 (CG/BGMS)")
        ax.bar(x + 0.18, re_vals, 0.34, yerr=re_err, capsize=4, color=ACCENT, alpha=0.9, label="RE 基准 (95% CI)")
        ax.axhline(0, color=INK, lw=0.9)
        ax.set_xticks(x)
        ax.set_xticklabels(cats, fontsize=8.5)
    ax.set_ylabel("回归斜率 β")
    ax.set_title("A. 谜题 1：个体过度反应 vs 群体粘性", fontsize=10.5, fontweight="bold", color=INK)
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.25)

    # Panel B: CGK RCT weights
    ax = axes[1]
    if md:
        hz = md["cgk_rct"]["horizons"]
        hs = [0, 1, 2, 3, 6, 12]
        tr = [hz[f"h{h}"]["treat_weight"] for h in hs]
        ct = [hz[f"h{h}"]["ctrl_weight"] for h in hs]
        ax.plot(hs, tr, color=ACCENT, marker="o", lw=2.2, label="RE 处理组 (恒为 1，无遗忘)")
        ax.plot(hs, ct, color=BLUE, marker="s", lw=2.0, label="RE 对照组 (自然追赶)")
        ax.axhspan(0.66, 0.77, color=TEAL, alpha=0.15, label="CGK 实证即时权重 0.66–0.77")
    ax.set_xlabel("干预后月份 h")
    ax.set_ylabel("对新信号权重")
    ax.set_ylim(-0.05, 1.15)
    ax.set_title("B. 谜题 4：CGK 信息干预无遗忘缺口", fontsize=10.5, fontweight="bold", color=INK)
    ax.legend(frameon=False, fontsize=7.8)
    ax.grid(alpha=0.25)

    # Panel C: 6pp Disinflation path in 4D GE
    ax = axes[2]
    mc = summary.get("model_c_ge_4d_persistent")
    if mc:
        dis = mc["disinflation_6pp"]
        h = np.arange(len(dis["output_gap_path_pct"]))
        ax.plot(h, dis["output_gap_path_pct"], color=ACCENT, lw=2.2, label="实际产出缺口 (%)")
        ax.axhline(0, color=MUTED, ls=":", lw=1)
        ax2 = ax.twinx()
        ax2.plot(h, dis["pi_ann_path_pct"], color=BLUE, ls="--", lw=1.8, label="年化内生通胀 (右轴)")
        ax.set_xlabel("紧缩后月份 h")
        ax.set_ylabel("实际产出缺口 (%)", color=ACCENT)
        ax2.set_ylabel("年化通胀 (%)", color=BLUE)
        ax.set_title(f"C. 6pp 永久反通胀 (牺牲率={dis['sacrifice_ratio_ann']:.2f})", fontsize=10.5, fontweight="bold", color=INK)
        l1, lb1 = ax.get_legend_handles_labels()
        l2, lb2 = ax2.get_legend_handles_labels()
        ax.legend(l1 + l2, lb1 + lb2, frameon=False, fontsize=7.8, loc="lower right")
    ax.grid(alpha=0.25)

    plt.tight_layout()
    fig.savefig(OUT_DIR / "fig3_re_puzzles_baseline.png", dpi=180)
    plt.close(fig)


def main() -> None:
    global OUT_DIR, SUMMARY_PATH, POLICIES_PATH
    if len(sys.argv) >= 2 and sys.argv[1] == "--out-dir" and len(sys.argv) >= 3:
        OUT_DIR = pathlib.Path(sys.argv[2]).resolve()
        SUMMARY_PATH = OUT_DIR / "ge_benchmark_summary.json"
        POLICIES_PATH = OUT_DIR / "re_ge_policies.npz"
    if not SUMMARY_PATH.exists():
        print(f"尚未生成求解数据 {SUMMARY_PATH}，请先运行 run_all_ge_benchmarks.py --mode all。")
        sys.exit(0)
    summary = json.loads(SUMMARY_PATH.read_text(encoding="utf-8"))
    pol = dict(np.load(POLICIES_PATH)) if POLICIES_PATH.exists() else {}
    plot_fig1(summary, pol)
    plot_fig2(summary, pol)
    plot_fig3(summary)
    print(f"All figures generated in {OUT_DIR}")


if __name__ == "__main__":
    main()
