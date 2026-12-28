"""
MenuLLM — 赛道一跨模型家族对称中密度（mid/mid）高清正文图表生成器
====================================================================
读取 01_研究设计与推进/实验输出/track1_v41_clean_comparison.json 与
ge_v4_master_summary.json，生成两张与 fig1–fig3 风格统一的正文三联图：
1. fig4_track1_llm_mechanism_and_macro.png (图 7-1)：
   A. 核心机制定位（C1 注意力切换向量 × Werning 预期传导）
   B. 三层预期分解 L1→L2→L3 货币非中性 CIR36（含 +5% 大冲击去锚注记）
   C. 10% 持久高通胀非线性（频率跃升倍数与菲利普斯曲线变陡）
2. fig5_track1_llm_kurtosis_cost_cb.png (图 7-2)：
   A. 微观调价峰度构成拆解（1 部门 RE + 2 部门结构混合 + 类内行为平滑）
   B. ±10% 共同成本“火箭与羽毛”传导路径（h=0, 3, 11 月，附 h239 长期中性注记）
   C. 央行自然语言三情景反通胀（m0→m3→m6 预期路径与 60 月 DiD 产出红利）
"""

from __future__ import annotations

from decimal import Decimal, ROUND_HALF_UP
import json
import pathlib


def _r2(val: float) -> float:
    return float(Decimal(str(val)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

ROOT_DIR = pathlib.Path(__file__).resolve().parent.parent
OUT_DIR = ROOT_DIR / "实验输出"
CLEAN_PATH = OUT_DIR / "track1_v41_clean_comparison.json"
V4_PATH = OUT_DIR / "ge_v4_master_summary.json"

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
LIGHT_GRAY = "#E5E7EB"


def _style_ax(ax: plt.Axes) -> None:
    ax.set_facecolor("#FFFFFF")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_color("#CBD5E1")
    ax.spines["bottom"].set_color("#CBD5E1")
    ax.tick_params(colors=INK, labelsize=9.2)


def plot_fig4(data: dict) -> None:
    pt = data["pure_theory_benchmarks"]
    ds = data["llm_models"]["deepseek-v4-pro"]
    gm = data["llm_models"]["gemini-4-carbon"]
    e50 = data["cross_family_ensemble"]["ensemble_50_50_primary"]

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.5), dpi=220)
    fig.patch.set_facecolor(BG)
    for ax in axes:
        _style_ax(ax)

    # ---------------- Panel A: C1 Switching Vector x Werning Pass-Through ----------------
    ax = axes[0]
    ax.axvspan(0.0, 1.65, ymin=0.0, ymax=0.28, color="#F1F5F9", alpha=0.88, zorder=0)
    ax.axhline(1.0, color=ACCENT, ls="--", lw=1.1, alpha=0.65, zorder=1)
    ax.axvline(1.0, color=MUTED, ls=":", lw=1.0, alpha=0.65, zorder=1)
    ax.text(0.08, 0.96, "纯理论线性低敏区 (W ≤ 0.81)", fontsize=7.8, color=MUTED, va="top", fontweight="bold")
    ax.text(4.52, 1.04, "Werning = 1.0 单位传导界", fontsize=7.8, color=ACCENT, ha="right", va="bottom")

    # Pure theory points / backward arrow for DE
    re_w, cd_w, de_w, decd_w = (
        pt["RE"]["werning_fixedS"],
        pt["CD"]["werning_fixedS"],
        pt["DE"]["werning_fixedS"],
        pt["DE+CD"]["werning_fixedS"],
    )
    ax.scatter([1.0], [re_w], color=INK, s=55, zorder=5, marker="s")
    ax.annotate("RE (1.00)", (1.0, re_w), xytext=(0.45, re_w - 0.13), fontsize=8.0, color=INK, fontweight="bold")
    ax.scatter([0.72], [cd_w], color=MUTED, s=55, zorder=5, marker="s")
    ax.annotate("CD (0.72)", (0.72, cd_w), xytext=(0.10, cd_w - 0.02), fontsize=8.0, color=MUTED)
    # DE backward arrow: 1.50 -> 1.16
    ax.annotate(
        "",
        xy=(1.16, de_w + 0.03),
        xytext=(1.50, de_w + 0.03),
        arrowprops=dict(arrowstyle="->", color=GOLD, lw=1.9),
        zorder=5,
    )
    ax.scatter([1.50], [de_w + 0.03], color=GOLD, s=36, zorder=5)
    ax.annotate("DE (1.50→1.16 反向衰减)", (1.50, de_w + 0.03), xytext=(1.72, de_w - 0.02), fontsize=7.9, color=GOLD, fontweight="bold")

    # LLM forward-switching vectors: 1m -> 3m up-run at Werning fixedS
    vecs = [
        ("DeepSeek mid", ds["c1_extrapolation"]["slope_1m"], ds["c1_extrapolation"]["slope_up_run"],
         ds["werning_expectation_passthrough_fixedS"], TEAL, (0.12, 0.09)),
        ("50/50 跨家族集成", e50["c1_extrapolation_avg"]["slope_1m"], e50["c1_extrapolation_avg"]["slope_up_run"],
         e50["werning_expectation_passthrough_fixedS"], PURPLE, (0.10, 0.08)),
        ("Gemini mid", gm["c1_extrapolation"]["slope_1m"], gm["c1_extrapolation"]["slope_up_run"],
         gm["werning_expectation_passthrough_fixedS"], BLUE, (-0.15, -0.22)),
    ]
    for lbl, x1, x3, yw, col, offs in vecs:
        ax.annotate(
            "",
            xy=(x3, yw),
            xytext=(x1, yw),
            arrowprops=dict(arrowstyle="-|>", color=col, lw=2.4, mutation_scale=13),
            zorder=6,
        )
        ax.scatter([x1], [yw], color="#FFFFFF", edgecolor=col, lw=2.0, s=58, zorder=7)
        ax.scatter([x3], [yw], color=col, s=72, zorder=7)
        ax.text(
            0.5 * (x1 + x3) + offs[0],
            yw + offs[1],
            f"{lbl}\n({_r2(x1):.2f}→{_r2(x3):.2f}, W={_r2(yw):.2f})",
            fontsize=8.2,
            color=col,
            fontweight="bold",
            ha="center",
        )

    ax.set_xlim(0.0, 4.65)
    ax.set_ylim(0.38, 2.75)
    ax.set_xlabel("C1 预期修正斜率相对 RE（空心=单月冲击 → 实心=连涨 3 月）", fontsize=9.2, color=INK)
    ax.set_ylabel("Werning 预期当期通胀传导（固定名义需求 S）", fontsize=9.2, color=INK)
    ax.set_title("A. 跨家族核心机制：超单位预期传导 × 阈值切换", fontsize=10.6, fontweight="bold", color=INK, pad=10)
    ax.grid(alpha=0.22)

    # ---------------- Panel B: 3-Layer Expectation Decomposition CIR36 ----------------
    ax = axes[1]
    groups = ["DeepSeek\nmid/mid", "Gemini\nmid/mid", "50/50 跨家族\n4群体集成"]
    l1_vals = [
        ds["expectation_layers"]["layer1_frozen_f12"]["shocks"]["+0.6pct"]["cir36"],
        gm["expectation_layers"]["layer1_frozen_f12"]["shocks"]["+0.6pct"]["cir36"],
        e50["expectation_layers"]["layer1_frozen_f12"]["shocks"]["+0.6pct"]["cir36"],
    ]
    l2_vals = [
        ds["monetary_shocks"]["+0.6pct"]["cir36"],
        gm["monetary_shocks"]["+0.6pct"]["cir36"],
        e50["monetary_shocks"]["+0.6pct"]["cir36"],
    ]
    l3_vals = [
        ds["expectation_layers"]["layer3_coupled_pi_c1"]["shocks"]["+0.6pct"]["cir36"],
        gm["expectation_layers"]["layer3_coupled_pi_c1"]["shocks"]["+0.6pct"]["cir36"],
        e50["expectation_layers"]["layer3_coupled_pi_c1_heterogeneous_vendor"]["shocks"]["+0.6pct"]["cir36"],
    ]
    l3_big = [
        ds["expectation_layers"]["layer3_coupled_pi_c1"]["shocks"]["+5.0pct"]["cir36"],
        gm["expectation_layers"]["layer3_coupled_pi_c1"]["shocks"]["+5.0pct"]["cir36"],
        e50["expectation_layers"]["layer3_coupled_pi_c1_heterogeneous_vendor"]["shocks"]["+5.0pct"]["cir36"],
    ]

    x = np.arange(len(groups))
    w = 0.24
    b1 = ax.bar(x - w, l1_vals, w, color="#94A3B8", alpha=0.88, label="L1 冻结预期（纯静态 Ss）")
    b2 = ax.bar(x, l2_vals, w, color=ACCENT, alpha=0.85, label="L2 嫁接 RE-Kalman（预期过冲）")
    b3 = ax.bar(x + w, l3_vals, w, color=TEAL, alpha=0.92, label="L3 自身 C1 阈值预期（+0.6%）")

    ax.axhline(0.0, color=INK, lw=0.9)
    ax.axhline(pt["RE"]["cir36_06pct"], color=BLUE, ls="--", lw=1.2, alpha=0.85, label=f"1 部门 RE 基准 ({pt['RE']['cir36_06pct']:.2f})")
    ax.axhline(pt["CD"]["cir36_06pct"], color=GOLD, ls=":", lw=1.2, alpha=0.9, label=f"1 部门 CD 基准 ({pt['CD']['cir36_06pct']:.2f})")

    # Matched 2-Sector RE markers (b30) for DS and GM
    ds_2s = ds["two_sector_re_matched"]["cir36_06pct"]
    gm_2s = gm["two_sector_re_matched"]["cir36_06pct"]
    ax.scatter([0, 1], [ds_2s, gm_2s], marker="D", s=48, color=INK, zorder=6, label="匹配 2 部门 RE (b=0.30)")

    for bars, col in ((b1, "#475569"), (b2, ACCENT), (b3, TEAL)):
        for bar in bars:
            val = bar.get_height()
            va = "bottom" if val >= 0 else "top"
            dy = 0.16 if val >= 0 else -0.18
            ax.text(bar.get_x() + bar.get_width() / 2, val + dy, f"{_r2(val):+.2f}", ha="center", va=va, fontsize=7.9, color=col, fontweight="bold")

    # Compact callout showing +5% large-shock de-anchoring under L3
    for i, big_v in enumerate(l3_big):
        ax.text(
            i,
            -4.35,
            f"L3 (+5%大冲击): {_r2(big_v):+.2f}",
            ha="center",
            va="center",
            fontsize=7.6,
            color=ACCENT,
            bbox=dict(boxstyle="round,pad=0.22", facecolor="#FDF2F2", edgecolor="#F3C6C2", lw=0.8),
        )

    ax.set_xticks(x)
    ax.set_xticklabels(groups, fontsize=9.0, fontweight="bold")
    ax.set_ylim(-5.2, 11.4)
    ax.set_ylabel("36 个月累计真实产出乘数 CIR36", fontsize=9.2, color=INK)
    ax.set_title("B. 三层预期分解：L1 刚性 → L2 过冲 → L3 过滤恢复", fontsize=10.6, fontweight="bold", color=INK, pad=10)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", framealpha=0.92, fontsize=7.2, loc="upper center", ncol=2, columnspacing=0.9)
    ax.grid(axis="y", alpha=0.22)

    # ---------------- Panel C: High-Inflation 10% Nonlinearity ----------------
    ax = axes[2]
    cats = ["纯理论上限\n(RE–CD)", "DeepSeek\nmid/mid", "Gemini\nmid/mid", "50/50 跨家族\n4群体集成"]
    freq_r = [
        max(pt[k]["hi_10pct_freq_ratio"] for k in pt),
        ds["high_inflation_phillips_steepening"]["freq_surge_ratio"],
        gm["high_inflation_phillips_steepening"]["freq_surge_ratio"],
        e50["high_inflation_phillips_steepening"]["freq_surge_ratio"],
    ]
    steep_r = [
        max(pt[k]["hi_10pct_h0_steepen"] for k in pt),
        ds["high_inflation_phillips_steepening"]["h0_pi_steepening_ratio"],
        gm["high_inflation_phillips_steepening"]["h0_pi_steepening_ratio"],
        e50["high_inflation_phillips_steepening"]["h0_pi_steepening_ratio"],
    ]
    x = np.arange(len(cats))
    w = 0.34
    bf = ax.bar(x - w / 2, freq_r, w, color=[MUTED, TEAL, BLUE, PURPLE], alpha=0.90, label="月调价频率跃升 (10% / 3.36%)")
    bs = ax.bar(x + w / 2, steep_r, w, color=[LIGHT_GRAY, "#68B0A3", "#6B9AC4", "#A48AC8"], edgecolor=INK, lw=0.6, label="菲利普斯曲线首月变陡倍数")

    ax.axhline(freq_r[0], color=MUTED, ls="--", lw=1.1, alpha=0.80, label=f"纯理论频率硬顶 ({freq_r[0]:.2f}×)")
    ax.axhline(steep_r[0], color=GOLD, ls=":", lw=1.2, alpha=0.90, label=f"纯理论变陡硬顶 ({steep_r[0]:.2f}×)")

    for bars in (bf, bs):
        for bar in bars:
            v = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.03, f"{_r2(v):.2f}×", ha="center", va="bottom", fontsize=8.1, color=INK, fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=8.8)
    ax.set_ylim(0.0, 2.48)
    ax.set_ylabel("高通胀 (10%/年) 相对常态 (3.36%/年) 倍数", fontsize=9.2, color=INK)
    ax.set_title("C. 10% 高通胀非线性：双指标齐破纯理论硬顶", fontsize=10.6, fontweight="bold", color=INK, pad=10)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", framealpha=0.92, fontsize=7.3, loc="upper left", ncol=2, columnspacing=0.8)
    ax.grid(axis="y", alpha=0.22)

    plt.tight_layout(w_pad=2.0)
    out = OUT_DIR / "fig4_track1_llm_mechanism_and_macro.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved {out}")


def plot_fig5(data: dict, v4: dict) -> None:
    ds = data["llm_models"]["deepseek-v4-pro"]
    gm = data["llm_models"]["gemini-4-carbon"]
    e50 = data["cross_family_ensemble"]["ensemble_50_50_primary"]

    fig, axes = plt.subplots(1, 3, figsize=(17.2, 5.5), dpi=220)
    fig.patch.set_facecolor(BG)
    for ax in axes:
        _style_ax(ax)

    # ---------------- Panel A: Micro Kurtosis Decomposition ----------------
    ax = axes[0]
    k_base = ds["two_sector_re_matched"]["same_engine_1sec_re_kurtosis"]  # 1.151
    k_ds_2s = ds["two_sector_re_matched"]["steady_mixture"]["kurtosis"]    # 1.376
    k_gm_2s = gm["two_sector_re_matched"]["steady_mixture"]["kurtosis"]    # 1.305
    k_e50_2s = 0.5 * (k_ds_2s + k_gm_2s)                                   # 1.3405 reference

    k_ds = ds["steady_mixture"]["kurtosis"]   # 2.078
    k_gm = gm["steady_mixture"]["kurtosis"]   # 1.360
    k_e50 = e50["steady_mixture"]["kurtosis"] # 1.799

    labels = ["1 部门 RE\n(同引擎基座)", "DeepSeek\nmid/mid", "Gemini\nmid/mid", "50/50 跨家族\n4群体集成"]
    base_arr = np.array([k_base, k_base, k_base, k_base])
    comp_arr = np.array([0.0, k_ds_2s - k_base, k_gm_2s - k_base, k_e50_2s - k_base])
    beh_arr = np.array([0.0, k_ds - k_ds_2s, k_gm - k_gm_2s, k_e50 - k_e50_2s])
    x = np.arange(len(labels))
    w = 0.52

    ax.bar(x, base_arr, w, color="#CBD5E1", label=f"1 部门 RE 基座 ({k_base:.2f})")
    ax.bar(x, comp_arr, w, bottom=base_arr, color=GOLD, alpha=0.85, label="匹配 2 部门结构混合增量")
    ax.bar(x, beh_arr, w, bottom=base_arr + comp_arr, color=TEAL, alpha=0.90, label="类内行为风险平滑增量")

    ax.axhline(2.3, color=ACCENT, ls="--", lw=1.2, alpha=0.85)
    ax.text(3.42, 2.34, "Cavallo et al. (2024) 实证 2.30", ha="right", fontsize=8.0, color=ACCENT, fontweight="bold")

    totals = [k_base, k_ds, k_gm, k_e50]
    for i, tot in enumerate(totals):
        ax.text(i, tot + 0.04, f"{tot:.3f}", ha="center", va="bottom", fontsize=8.8, color=INK, fontweight="bold")

    ds_comp_pct = float(ds["two_sector_re_matched"]["alvarez_lippi_composition_kurtosis_share_pct"])
    gm_comp_pct = float(gm["two_sector_re_matched"]["alvarez_lippi_composition_kurtosis_share_pct"])
    ds_beh_pct = 100.0 - ds_comp_pct
    gm_beh_pct = 100.0 - gm_comp_pct

    # Crisp non-overlapping interior/callout attributions
    ax.text(1, k_ds_2s + 0.5 * (k_ds - k_ds_2s), f"{ds_beh_pct:.1f}%\n行为平滑", ha="center", va="center", fontsize=7.8, color="#FFFFFF", fontweight="bold")
    ax.text(2, k_gm + 0.17, f"{gm_comp_pct:.1f}% 结构混合\n{gm_beh_pct:.1f}% 行为平滑", ha="center", va="bottom", fontsize=7.5, color=GOLD, fontweight="bold")
    ax.text(3, k_e50_2s + 0.5 * (k_e50 - k_e50_2s), "跨家族\n平滑", ha="center", va="center", fontsize=7.7, color="#FFFFFF", fontweight="bold")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8.8)
    ax.set_ylim(0.0, 2.88)
    ax.set_ylabel("微观价格变动峰度 (Kurtosis)", fontsize=9.2, color=INK)
    ax.set_title("A. 微观峰度构成拆解：真实跨家族分化", fontsize=10.6, fontweight="bold", color=INK, pad=10)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", framealpha=0.92, fontsize=7.4, loc="upper left")
    ax.grid(axis="y", alpha=0.22)

    # ---------------- Panel B: +-10% Common Cost Pass-Through Paths ----------------
    ax = axes[1]
    re_cc = v4["variants"]["re_rho099"]["common_cost_tariffs"]
    re_up = [100.0 * re_cc["cost_up_10pct"][k] for k in ("pass_through_h0", "pass_through_h3", "pass_through_h11")]
    re_dn = [100.0 * re_cc["cost_down_10pct"][k] for k in ("pass_through_h0", "pass_through_h3", "pass_through_h11")]
    ds_up = [ds["common_cost_passthrough"]["up_10"][k] for k in ("h0_pt_pct", "h3_pt_pct", "h11_pt_pct")]
    ds_dn = [ds["common_cost_passthrough"]["dn_10"][k] for k in ("h0_pt_pct", "h3_pt_pct", "h11_pt_pct")]
    gm_up = [gm["common_cost_passthrough"]["up_10"][k] for k in ("h0_pt_pct", "h3_pt_pct", "h11_pt_pct")]
    gm_dn = [gm["common_cost_passthrough"]["dn_10"][k] for k in ("h0_pt_pct", "h3_pt_pct", "h11_pt_pct")]
    e_up = [e50["common_cost_passthrough"]["up_10"][k] for k in ("h0_pt_pct", "h3_pt_pct", "h11_pt_pct")]
    e_dn = [e50["common_cost_passthrough"]["dn_10"][k] for k in ("h0_pt_pct", "h3_pt_pct", "h11_pt_pct")]

    re_r10 = float(data["pure_theory_benchmarks"]["RE"]["cost_asym_10_nonmit"])
    ds_r10 = float(ds["common_cost_passthrough"]["asym_10_h0"])
    gm_r10 = float(gm["common_cost_passthrough"]["asym_10_h0"])
    e_r10 = float(e50["common_cost_passthrough"]["asym_10_h0"])

    xh = np.array([0, 1, 2])
    ax.fill_between(xh, re_dn, re_up, color="#E2E8F0", alpha=0.65, label=f"RE ±10% 传导带 (h0={_r2(re_r10):.2f}×)")
    ax.plot(xh, re_up, color=MUTED, lw=1.4, ls="-")
    ax.plot(xh, re_dn, color=MUTED, lw=1.4, ls="--")

    ax.plot(xh, ds_up, color=TEAL, lw=2.3, marker="o", ms=5.5, label=f"DeepSeek +10% / -10% (h0={_r2(ds_r10):.2f}×)")
    ax.plot(xh, ds_dn, color=TEAL, lw=1.9, ls="--", marker="o", ms=4.5, mfc="#FFFFFF")
    ax.plot(xh, gm_up, color=BLUE, lw=2.2, marker="s", ms=5.2, label=f"Gemini +10% / -10% (h0={_r2(gm_r10):.2f}×)")
    ax.plot(xh, gm_dn, color=BLUE, lw=1.8, ls="--", marker="s", ms=4.3, mfc="#FFFFFF")
    ax.plot(xh, e_up, color=PURPLE, lw=2.0, marker="^", ms=5.5, label=f"50/50 集成 +10% / -10% (h0={_r2(e_r10):.2f}×)")
    ax.plot(xh, e_dn, color=PURPLE, lw=1.7, ls="--", marker="^", ms=4.5, mfc="#FFFFFF")

    ax.axhline(100.0, color=INK, ls=":", lw=0.9, alpha=0.55)
    ax.text(
        1.98,
        12.0,
        "实线=+10%涨价 · 虚线=-10%降价\n长期渐近中性：h239 全系列 99.8%–100.1%",
        ha="right",
        va="bottom",
        fontsize=7.6,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.25", facecolor="#F8FAFC", edgecolor="#CBD5E1", lw=0.8),
    )

    ax.set_xticks(xh)
    ax.set_xticklabels(["当月 (h=0)", "第 4 月 (h=3)", "第 12 月 (h=11)"], fontsize=9.0)
    ax.set_ylim(5, 108)
    ax.set_ylabel("累计消费物价传导比例 (%)", fontsize=9.2, color=INK)
    ax.set_title("B. ±10% 共同成本传导：涨快跌慢与家族差异", fontsize=10.6, fontweight="bold", color=INK, pad=10)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    ax.grid(alpha=0.22)

    # ---------------- Panel C: Central Bank Natural-Language Communication ----------------
    ax = axes[2]
    xm = np.array([0, 3, 6])
    ds_cb = ds["cb_communication_ge_disinflation"]
    gm_cb = gm["cb_communication_ge_disinflation"]

    gm_m0_d = float(gm["cb_communication_micro"]["m0_hawkish_minus_silent_pp"])
    ds_m0_d = float(ds["cb_communication_micro"]["m0_hawkish_minus_silent_pp"])

    ax.plot(xm, gm_cb["silent"]["f12_m0_m3_m6"], color=BLUE, lw=1.9, ls="-", marker="s", ms=5, alpha=0.55, label="Gemini 无声紧缩")
    ax.plot(xm, gm_cb["ambiguous"]["f12_m0_m3_m6"], color=GOLD, lw=1.9, ls=":", marker="d", ms=5, label="Gemini 模糊渐进（近似无声）")
    ax.plot(xm, gm_cb["hawkish"]["f12_m0_m3_m6"], color=BLUE, lw=2.6, ls="-", marker="o", ms=6, label=f"Gemini 鹰派明确承诺 (m0 {gm_m0_d:+.2f}pp)")

    ax.plot(xm, ds_cb["silent"]["f12_m0_m3_m6"], color=TEAL, lw=1.7, ls="-", marker="s", ms=4.5, alpha=0.50, label="DeepSeek 无声紧缩")
    ax.plot(xm, ds_cb["ambiguous"]["f12_m0_m3_m6"], color=ACCENT, lw=1.7, ls=":", marker="d", ms=4.5, alpha=0.85, label="DeepSeek 模糊渐进")
    ax.plot(xm, ds_cb["hawkish"]["f12_m0_m3_m6"], color=TEAL, lw=2.5, ls="-", marker="o", ms=6, label=f"DeepSeek 鹰派明确承诺 (m0 {ds_m0_d:+.2f}pp)")

    ax.axhline(3.36, color=INK, ls="--", lw=1.0, alpha=0.55)
    ax.text(6.15, 3.24, "稳态目标 3.36%", fontsize=7.6, color=MUTED, ha="right", va="top")

    # Summary callout box for invariant 60m GE DiD output gain & SR60 drop
    ds_sr_drop = 100.0 * ds_cb["hawkish_minus_silent_diff"]["delta_sr60_hawk_minus_silent"] / ds_cb["silent"]["sr60_vs_lo"]
    gm_sr_drop = 100.0 * gm_cb["hawkish_minus_silent_diff"]["delta_sr60_hawk_minus_silent"] / gm_cb["silent"]["sr60_vs_lo"]
    e_cb = e50["cb_communication_ge_disinflation_avg_path"]
    e_did = e_cb["hawkish_minus_silent_diff"]
    e_sr_drop = 100.0 * e_did["delta_sr60_hawk_minus_silent"] / e_cb["silent"]["sr60_vs_lo"]
    box_txt = (
        "6pp 反通胀 GE 净收益 (鹰派 vs 无声 DiD):\n"
        f"• Gemini: +{_r2(gm_cb['hawkish_minus_silent_diff']['cum_output_gain_60m_pp_yrs']):.2f} pp·yr (SR60 {gm_sr_drop:+.1f}%)\n"
        f"• DeepSeek: +{_r2(ds_cb['hawkish_minus_silent_diff']['cum_output_gain_60m_pp_yrs']):.2f} pp·yr (SR60 {ds_sr_drop:+.1f}%)\n"
        f"• 50/50 集成: +{_r2(e_did['cum_output_gain_60m_pp_yrs']):.2f} pp·yr (SR60 {e_sr_drop:+.1f}%)"
    )
    ax.text(
        6.15,
        9.55,
        box_txt,
        ha="right",
        va="top",
        fontsize=7.3,
        color=INK,
        bbox=dict(boxstyle="round,pad=0.30", facecolor="#F0FDF9", edgecolor=TEAL, lw=0.9),
    )

    ax.set_xticks(xm)
    ax.set_xticklabels(["宣布当月 (m0)", "第 4 月 (m3)", "第 7 月 (m6)"], fontsize=9.0)
    ax.set_xlim(-0.3, 6.35)
    ax.set_ylim(1.9, 9.9)
    ax.set_ylabel("企业 12 个月通胀预期 (%)", fontsize=9.2, color=INK)
    ax.set_title("C. 央行自然语言沟通：鹰派锚定 vs 模糊失效", fontsize=10.6, fontweight="bold", color=INK, pad=10)
    ax.legend(frameon=True, facecolor="#FFFFFF", edgecolor="#E2E8F0", framealpha=0.92, fontsize=6.9, loc="lower left", ncol=2, columnspacing=0.7)
    ax.grid(alpha=0.22)

    plt.tight_layout(w_pad=2.0)
    out = OUT_DIR / "fig5_track1_llm_kurtosis_cost_cb.png"
    fig.savefig(out, dpi=220)
    plt.close(fig)
    print(f"Saved {out}")


def main() -> None:
    data = json.loads(CLEAN_PATH.read_text(encoding="utf-8"))
    v4 = json.loads(V4_PATH.read_text(encoding="utf-8"))
    plot_fig4(data)
    plot_fig5(data, v4)


if __name__ == "__main__":
    main()
