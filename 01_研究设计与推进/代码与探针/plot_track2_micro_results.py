"""
MenuLLM — 赛道二（微观私人信号考场：Model D + CGK 2018 RCT）高清三联图生成器
=============================================================================
读取 01_研究设计与推进/实验输出/track2_v41_micro_comparison.json，生成与 fig1–fig5
配色与排版一致的正文/附录三联图 fig6_track2_micro_expectations.png：
  A. Model D 个体固定效应过度反应 beta_ind_FE（配 Driscoll–Kraay L=4 标准误，对标 BGMS 2020）
  B. 共识回归 beta_CG 与跨企业预期离散度 / RMSE（含 20.2% 跨家族方差拆解与诚实边界注记）
  C. CGK (2018) 公开信息干预 RCT 更新权重（对标实证区间 0.35–0.55）
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import json
import pathlib

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def _r2(val: float) -> float:
    return float(Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "实验输出"
T2_PATH = OUT_DIR / "track2_v41_micro_comparison.json"

plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

BG = "#FAF8F4"
INK = "#1D2430"
ACCENT = "#9E3B2E"
BLUE = "#24577A"
TEAL = "#2A7B6F"
GOLD = "#B87A24"
PURPLE = "#6D4C9F"
MUTED = "#6B7280"


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors=INK, labelsize=8.8)


def plot_fig6(data: dict) -> None:
    th = data["paired_theory_benchmarks"]
    ds = data["llm_models"]["deepseek-v4-pro"]
    gm = data["llm_models"]["gemini-4-carbon"]
    cf = data["cross_family_panel"]
    p16 = cf["pooled_16f_50_50"]
    d8 = cf["disjoint_8f_mean_fixed_target"]

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.5), dpi=220)
    fig.patch.set_facecolor(BG)
    for ax in axes:
        _style_ax(ax)

    # ---------------- Panel A: Individual FE Overreaction (BGMS 2020) ----------------
    ax = axes[0]
    entries = [
        ("RE 全历史", th["RE_full"]["fixed_target"]["beta_ind_fe"], th["RE_full"]["fixed_target"]["beta_ind_fe_se_dk4"], MUTED),
        ("RE 12月窗", th["RE_12m_window"]["fixed_target"]["beta_ind_fe"], th["RE_12m_window"]["fixed_target"]["beta_ind_fe_se_dk4"], "#94A3B8"),
        ("DE (θ=0.5)", th["DE_theta05"]["fixed_target"]["beta_ind_fe"], th["DE_theta05"]["fixed_target"]["beta_ind_fe_se_dk4"], GOLD),
        ("DE+CD", th["DE_CD_05_085"]["fixed_target"]["beta_ind_fe"], th["DE_CD_05_085"]["fixed_target"]["beta_ind_fe_se_dk4"], "#D97706"),
        ("DeepSeek\n(8企业)", ds["model_d"]["fixed_target"]["beta_ind_fe"], ds["model_d"]["fixed_target"]["beta_ind_fe_se_dk4"], TEAL),
        ("Gemini\n(8企业)", gm["model_d"]["fixed_target"]["beta_ind_fe"], gm["model_d"]["fixed_target"]["beta_ind_fe_se_dk4"], BLUE),
        ("50/50 跨家族\n(16企业)", p16["fixed_target"]["beta_ind_fe"], p16["fixed_target"]["beta_ind_fe_se_dk4"], PURPLE),
    ]
    y = np.arange(len(entries))[::-1]
    vals = [e[1] for e in entries]
    ses = [e[2] for e in entries]
    cols = [e[3] for e in entries]
    lbls = [e[0] for e in entries]

    ax.axvline(0.0, color=INK, lw=1.0, ls="-", alpha=0.75)
    ax.axvline(th["RE_12m_window"]["fixed_target"]["beta_ind_fe"], color="#64748B", lw=1.1, ls="--", alpha=0.8)
    ax.axvspan(-0.85, -0.15, color="#FEF2F2", alpha=0.55, zorder=0)
    ax.text(-0.83, 6.45, "BGMS 个体过度反应区 (β < 0)", fontsize=7.6, color=ACCENT, fontweight="bold", va="top")

    for idx_e, (yi, v, se, c) in enumerate(zip(y, vals, ses, cols)):
        ax.errorbar(v, yi, xerr=1.96 * se, fmt="none", ecolor=c, elinewidth=1.4, alpha=0.45, capsize=3, zorder=3)
        ax.errorbar(v, yi, xerr=se, fmt="o", color=c, ecolor=c, elinewidth=2.6, ms=6.8, capsize=4, zorder=5)
        if idx_e <= 2:
            tx, ha = max(v, 0.05), "left"
        else:
            tx, ha = v, "center"
        ax.text(
            tx, yi + 0.21, f"{_r2(v):+.2f} (±{_r2(se):.2f})",
            ha=ha, va="bottom", fontsize=7.8, color=c, fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.12", facecolor="#FFFFFF", edgecolor="none", alpha=0.82),
            zorder=8,
        )

    # Disjoint 8-firm split reference marker on bottom row
    ax.scatter([d8["beta_ind_fe"]], [0], marker="D", s=44, color="#FFFFFF", edgecolor=ACCENT, lw=1.6, zorder=7, label=f"无重复信号 8 企业均值 ({_r2(d8['beta_ind_fe']):+.2f})")

    ax.set_yticks(y)
    ax.set_yticklabels(lbls, fontsize=8.4)
    ax.set_xlim(-1.12, 0.85)
    ax.set_ylim(-0.65, 6.75)
    ax.set_xlabel("个体固定效应回归斜率 β_ind,FE（粗线=±1 SE，细线=95% CI，DK4）", fontsize=8.6, color=INK)
    ax.set_title("A. 个体层面过度反应：两大家族显著一致 (p < 0.001)", fontsize=10.2, fontweight="bold", color=INK, pad=10)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=7.3, loc="lower right")
    ax.grid(axis="x", alpha=0.22)

    # ---------------- Panel B: Consensus beta_CG vs Cross-Firm SD & RMSE ----------------
    ax = axes[1]
    cg_items = [
        ("RE\n全历史", th["RE_full"]["fixed_target"]["beta_cg"], th["RE_full"]["fixed_target"]["beta_cg_se_nw4"], th["RE_full"]["cross_firm_sd_pp"], th["RE_full"]["consensus_rmse_pp"], MUTED),
        ("RE\n12月窗", th["RE_12m_window"]["fixed_target"]["beta_cg"], th["RE_12m_window"]["fixed_target"]["beta_cg_se_nw4"], th["RE_12m_window"]["cross_firm_sd_pp"], th["RE_12m_window"]["consensus_rmse_pp"], "#94A3B8"),
        ("DE+CD", th["DE_CD_05_085"]["fixed_target"]["beta_cg"], th["DE_CD_05_085"]["fixed_target"]["beta_cg_se_nw4"], th["DE_CD_05_085"]["cross_firm_sd_pp"], th["DE_CD_05_085"]["consensus_rmse_pp"], GOLD),
        ("DeepSeek\n(8企业)", ds["model_d"]["fixed_target"]["beta_cg"], ds["model_d"]["fixed_target"]["beta_cg_se_nw4"], ds["model_d"]["cross_firm_sd_pp"], ds["model_d"]["consensus_rmse_pp"], TEAL),
        ("Gemini\n(8企业)", gm["model_d"]["fixed_target"]["beta_cg"], gm["model_d"]["fixed_target"]["beta_cg_se_nw4"], gm["model_d"]["cross_firm_sd_pp"], gm["model_d"]["consensus_rmse_pp"], BLUE),
        ("50/50\n16企业", p16["fixed_target"]["beta_cg"], p16["fixed_target"]["beta_cg_se_nw4"], p16["cross_firm_sd_pp"], p16["consensus_rmse_pp"], PURPLE),
    ]
    x = np.arange(len(cg_items))
    w = 0.48
    cg_vals = [c[1] for c in cg_items]
    cg_ses = [c[2] for c in cg_items]
    cg_cols = [c[5] for c in cg_items]

    ax.axhspan(0.40, 0.80, color="#ECFDF5", alpha=0.75, zorder=0)
    ax.annotate(
        "CG (2015) 实证粘性带 (+0.40 至 +0.80)",
        xy=(4.6, 0.78),
        xytext=(5.42, 1.38),
        ha="right",
        va="bottom",
        fontsize=7.4,
        color=TEAL,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=TEAL, lw=1.0, alpha=0.8),
    )
    ax.axhline(0.0, color=INK, lw=0.95)

    bars = ax.bar(x, cg_vals, w, color=cg_cols, alpha=0.88, zorder=3)
    ax.errorbar(x, cg_vals, yerr=cg_ses, fmt="none", ecolor=INK, elinewidth=1.2, capsize=3.5, alpha=0.72, zorder=4)

    for i, (v, se) in enumerate(zip(cg_vals, cg_ses)):
        if v >= 0:
            ax.text(i, v + se + 0.08, f"{_r2(v):+.2f}", ha="center", va="bottom", fontsize=7.8, color=INK, fontweight="bold")
        else:
            ax.text(i, v - se - 0.08, f"{_r2(v):+.2f}", ha="center", va="top", fontsize=7.8, color=INK, fontweight="bold")

    decomp = p16["dispersion_variance_decomp"]
    box_b = (
        f"跨家族混合面板 (16企业 × 31季 = 496观测):\n"
        f"• 横截面分歧 SD = {p16['cross_firm_sd_pp']:.2f} pp (家族间占比 {decomp['between_family_share_pct']:.1f}%)\n"
        f"• 共识预测 RMSE = {p16['consensus_rmse_pp']:.2f} pp (优于 RE 12m {th['RE_12m_window']['consensus_rmse_pp']:.2f} / 全RE {th['RE_full']['consensus_rmse_pp']:.2f})\n"
        f"• 全注意力零滞后设定下 β_CG ≈ 0：缺口在信息交错更新"
    )
    ax.text(
        0.02, 0.03, box_b, transform=ax.transAxes,
        ha="left", va="bottom", fontsize=7.1, color=INK,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.85),
    )

    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cg_items], fontsize=8.2)
    ax.set_ylim(-1.95, 2.35)
    ax.set_ylabel("共识回归斜率 β_CG (±1 NW4 SE)", fontsize=8.8, color=INK)
    ax.set_title("B. 共识粘性边界：跨家族降误差但全注意力难现强正 β_CG", fontsize=10.1, fontweight="bold", color=INK, pad=10)
    ax.grid(axis="y", alpha=0.22)

    # ---------------- Panel C: CGK (2018) Public Information RCT ----------------
    ax = axes[2]
    cgk_groups = ["DeepSeek\n(12先验)", "Gemini\n(12先验)", "50/50 跨家族\n混合 (24观测)"]
    w_cb = [
        ds["cgk_2018"]["weights"]["T_cb_target"]["update_weight_w"],
        gm["cgk_2018"]["weights"]["T_cb_target"]["update_weight_w"],
        cf["cgk_2018_pooled_24obs"]["T_cb_target"]["update_weight_w"],
    ]
    se_cb = [
        ds["cgk_2018"]["weights"]["T_cb_target"]["se_ols"],
        gm["cgk_2018"]["weights"]["T_cb_target"]["se_ols"],
        cf["cgk_2018_pooled_24obs"]["T_cb_target"]["se_ols"],
    ]
    w_cpi = [
        ds["cgk_2018"]["weights"]["T_recent_cpi"]["update_weight_w"],
        gm["cgk_2018"]["weights"]["T_recent_cpi"]["update_weight_w"],
        cf["cgk_2018_pooled_24obs"]["T_recent_cpi"]["update_weight_w"],
    ]
    se_cpi = [
        ds["cgk_2018"]["weights"]["T_recent_cpi"]["se_ols"],
        gm["cgk_2018"]["weights"]["T_recent_cpi"]["se_ols"],
        cf["cgk_2018_pooled_24obs"]["T_recent_cpi"]["se_ols"],
    ]

    ax.axhspan(0.35, 0.55, color="#ECFDF5", alpha=0.85, zorder=0)
    ax.axhline(0.35, color=TEAL, ls="--", lw=1.0, alpha=0.75)
    ax.axhline(0.55, color=TEAL, ls="--", lw=1.0, alpha=0.75)
    ax.text(
        1.0, 0.568, "CGK (2018, AER) 实证区间 [0.35, 0.55]",
        ha="center", va="bottom", fontsize=7.6, color=TEAL, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.14", facecolor="#FFFFFF", edgecolor="none", alpha=0.85),
    )

    xc = np.arange(len(cgk_groups))
    wc = 0.34
    b_cb = ax.bar(xc - wc / 2, w_cb, wc, yerr=se_cb, capsize=3.5, color=BLUE, alpha=0.90, error_kw=dict(ecolor=INK, lw=1.1), label="央行 3.4% 目标与预测干预")
    b_cpi = ax.bar(xc + wc / 2, w_cpi, wc, yerr=se_cpi, capsize=3.5, color=GOLD, alpha=0.88, error_kw=dict(ecolor=INK, lw=1.1), label="统计局过去 12 月 3.4% 通胀干预")

    for bars, ses_i in ((b_cb, se_cb), (b_cpi, se_cpi)):
        for bar, sei in zip(bars, ses_i):
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + sei + 0.018, f"{_r2(v):.2f}", ha="center", va="bottom", fontsize=8.4, color=INK, fontweight="bold")

    ax.set_xticks(xc)
    ax.set_xticklabels(cgk_groups, fontsize=8.8, fontweight="bold")
    ax.set_ylim(0.0, 0.86)
    ax.set_ylabel("公开信息贝叶斯更新权重 w (±1 SE)", fontsize=8.8, color=INK)
    ax.set_title("C. CGK (2018) 公开信息 RCT：跨家族命中实证中枢", fontsize=10.2, fontweight="bold", color=INK, pad=10)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", fontsize=7.5, loc="upper right")
    ax.grid(axis="y", alpha=0.22)

    plt.tight_layout(w_pad=2.0)
    out = OUT_DIR / "fig6_track2_micro_expectations.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    data = json.loads(T2_PATH.read_text(encoding="utf-8"))
    plot_fig6(data)


if __name__ == "__main__":
    main()
