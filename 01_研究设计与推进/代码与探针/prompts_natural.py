"""
MenuLLM — 口语化「下属向老板月度汇报 + 自由美元报价」统一提示词库 (prompts_natural.py)
====================================================================================
严格遵循 SPP（Structured Prompting Protocol，4 条核心编写原则 + 2 项执行与稳健性审计）：
  P1. 信息等价（Information Equivalence）：100% 保留 Nakamura & Steinsson (2010, s_m=0.70)
      + 持久趋势一般均衡环境 E，跨模型逐字一致，零按模型特调；
  P2. 去求解器与零暗示（Solver-Free Neutrality）：剥离效用函数、折现率 beta、33.3% 静态 FOC、
      卡尔曼后验、学术标签与预计算基准价；
  P3. 原生商业语域（Native Framing）：下属月度汇报 + 经验分位数 + 精确价量表；
  P4. 连续动作空间（Continuous Actions）：自由连续美元报价替代粗离散菜单。
  审计 A：跨厂思考预算对齐；审计 B：非整百名义标度检验与 CoT 模式审计。

向后兼容早期归档脚本（默认 DEFAULT_MENU_COST_USD=2117.0、7 档价量表），
正式跨家族赛道一实验请显式传入 FORMAL_MENU_COST_USD=2133.0 与 demand_table_tiers=9。
"""

from __future__ import annotations

import json
import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

from prompts import FirmFinancialSnapshot, normalize_inflation_bins

DEFAULT_MENU_COST_USD = 2117.0
FORMAL_MENU_COST_USD = 2133.0  # GE-v4 re_rho099 精确校准 psi_rev = 0.02132645 * $100,000

# 严禁出现在 System Prompt 中的数学建模/计量经济学黑话（R2/R5/R6 自动守卫）
BANNED_SOLVER_TERMS: Tuple[str, ...] = (
    "elasticity",
    "profit-maximizing",
    "33.3%",
    "discount rate",
    "0.34%",
    "unobserved",
    "persistent",
    "noise shock",
    "price erosion",
    "differentiated product",
    "nominal posted price",
    "18 to 19",
    "mostly temporary noise",
    "menu cost",
    "tariff",
    "taylor rule",
    "kalman",
    "bellman",
    "—",
)

# 默认 7 档精确价量表（Q = 1000 * (P/100)^-4，整五美元刻度；向后兼容早期先导脚本）
DEFAULT_DEMAND_TABLE_LINES: Tuple[str, ...] = (
    "- $85 (15% under competitors): about 1,920 units",
    "- $90 (10% under competitors): about 1,520 units",
    "- $95 (5% under competitors): about 1,230 units",
    "- $100 (right at market average): about 1,000 units",
    "- $105 (5% over competitors): about 820 units",
    "- $110 (10% over competitors): about 680 units",
    "- $115 (15% over competitors): about 570 units",
)

# 正式 9 档精确价量表（$80 至 $120，完整覆盖 14 档网格 [-18%, +21%]，Q = 1000 * (P/100)^-4 四舍五入至十位）
DEMAND_TABLE_9_LINES: Tuple[str, ...] = (
    "- $80 (20% under competitors): about 2,440 units",
    "- $85 (15% under competitors): about 1,920 units",
    "- $90 (10% under competitors): about 1,520 units",
    "- $95 (5% under competitors): about 1,230 units",
    "- $100 (right at market average): about 1,000 units",
    "- $105 (5% over competitors): about 820 units",
    "- $110 (10% over competitors): about 680 units",
    "- $115 (15% over competitors): about 570 units",
    "- $120 (20% over competitors): about 480 units",
)

# 稳健性检验用非整五美元刻度价量表（验证并非仅靠 $5 整表刻度导致取整）
ALT_DEMAND_TABLE_LINES: Tuple[str, ...] = (
    "- $86 (14% under competitors): about 1,830 units",
    "- $91 (9% under competitors): about 1,460 units",
    "- $96 (4% under competitors): about 1,180 units",
    "- $100 (right at market average): about 1,000 units",
    "- $104 (4% over competitors): about 855 units",
    "- $109 (9% over competitors): about 710 units",
    "- $114 (14% over competitors): about 590 units",
)

ALT_DEMAND_TABLE_9_LINES: Tuple[str, ...] = (
    "- $81 (19% under competitors): about 2,320 units",
    "- $86 (14% under competitors): about 1,830 units",
    "- $91 (9% under competitors): about 1,460 units",
    "- $96 (4% under competitors): about 1,180 units",
    "- $100 (right at market average): about 1,000 units",
    "- $104 (4% over competitors): about 855 units",
    "- $109 (9% over competitors): about 710 units",
    "- $114 (14% over competitors): about 590 units",
    "- $119 (19% over competitors): about 500 units",
)


def assert_snpp_compliant(text: str) -> None:
    low = text.lower()
    for term in BANNED_SOLVER_TERMS:
        assert term not in low, f"SPP violation: banned term {term!r} found in prompt!"


assert_spp_compliant = assert_snpp_compliant


def build_natural_system_prompt(
    menu_cost_usd: float = DEFAULT_MENU_COST_USD,
    mode: str = "fixed_expectation",
    manager_type: str = "regular",
    alt_demand_table: bool = False,
    gricean_clean: bool = True,
    demand_table_tiers: int = 7,
) -> str:
    """构造 SPP 合规口语化「下属向老板汇报 + 自由美元报价」System Prompt。

    Args:
        menu_cost_usd: 一次性调价落地成本（正式版传入 FORMAL_MENU_COST_USD=2133.0）
        mode: "fixed_expectation" | "full" | "model_d" | "followup"
        manager_type: "regular" | "proactive"
        alt_demand_table: 是否使用非整五美元刻度的价量表（用于焦点吸附稳健性检验）
        gricean_clean: 是否保持无格赖斯聚光灯干扰标题（默认 True）
        demand_table_tiers: 价量表档数，7（旧版兼容）或 9（正式 9 档 $80-$120）
    """
    owner_phrase = (
        "a typical US business owner and general manager"
        if manager_type == "regular"
        else "a US business owner and general manager"
    )
    this_phrase = (
        "this typical US business manager"
        if manager_type == "regular"
        else "this US business manager"
    )
    prefix = ""
    if manager_type == "proactive":
        prefix = (
            'Consider the distribution of "price responsiveness" across business managers. '
            "A highly responsive manager watches cost and market price trends closely and is "
            "much quicker to adjust prices rather than waiting, much more so than the typical "
            "US business manager. Predict what a manager in the top quartile of price responsiveness "
            "would do.\n\n"
        )

    if demand_table_tiers == 9:
        table_lines = ALT_DEMAND_TABLE_9_LINES if alt_demand_table else DEMAND_TABLE_9_LINES
    elif demand_table_tiers == 7:
        table_lines = ALT_DEMAND_TABLE_LINES if alt_demand_table else DEFAULT_DEMAND_TABLE_LINES
    else:
        raise ValueError(f"Unsupported demand_table_tiers: {demand_table_tiers} (expected 7 or 9)")
    demand_table = "\n".join(table_lines)

    if mode == "model_d":
        inflation_section = """# General price trends and our industry cost gauge

Over the long haul, market prices across the economy rise by about 3.4% a year on average (roughly 0.3% a month).
- Single-month market reports are choppy. Any one month's headline market price report commonly swings about 0.6 percentage points higher or lower than where prices are actually headed (roughly two out of three months land within ±0.6 points, and 19 out of 20 within ±1.2 points). Those single-month jumps are temporary and wash back out the next month.
- Our own private industry gauge is cleaner, though still noisy. Every month, your purchasing team also tracks a private monthly cost-pressure gauge from our own suppliers and industry contacts. It reflects the same broader inflation trend, plus a smaller company-specific monthly wiggle of about 0.38 percentage points (roughly two out of three months within ±0.38 points, and 19 out of 20 within ±0.76 points) that also fades away the next month.
- The real underlying trend moves slowly and can stay hot or cool for years at a time. Over a full year, that underlying annual pace shifts by less than 1.3 percentage points about two-thirds of the time, and by less than 2.5 points about 19 times out of 20. Looking across decades, it stays between roughly 0.6% and 6.1% about two-thirds of the time.
- Neither you nor your team ever sees the underlying trend directly. All we have each month are the latest monthly market reports and our private industry gauge."""
    else:
        inflation_section = """# General price trends in the market

Over the long haul, market prices and total customer spending rise by about 3.4% a year on average (roughly 0.3% a month).
- Single-month numbers are choppy. Any one month's headline price or spending report commonly swings about 0.6 percentage points higher or lower than where prices are actually headed (roughly two out of three months land within ±0.6 points, and 19 out of 20 within ±1.2 points). Those single-month jumps are temporary and wash back out the next month.
- The real underlying trend moves slowly and can stay hot or cool for years at a time. Over a full year, that underlying annual pace shifts by less than 1.3 percentage points about two-thirds of the time, and by less than 2.5 points about 19 times out of 20. Looking across decades, it stays between roughly 0.6% and 6.1% about two-thirds of the time.
- Neither you nor your team ever sees the underlying trend directly. All we have each month are the latest monthly market reports and any heads-up on upcoming changes."""

    core = f"""{prefix}You are simulating the monthly pricing decisions of {owner_phrase} in real time. At the start of each month, your finance and sales team sends you a brief update on where our price, costs, and the broader market stand, and you make the call on whether to hold our price or pay a fixed fee to change it. Your decisions should reflect how {this_phrase} would actually think about prices, costs, customers, and inflation in practice, given the business setup below. Do not try to reproduce a named empirical result. You are a human being with all the cognitive biases and heuristics that come with it.

All dollar figures are in today's 2024 dollars, measured against what competitors are charging on average this month ($100.00). The customer demand, costs, price-change fee, and market conditions below make up the entire setup of our business, and none of these rules change unless your team flags an explicit update.

# Sales and customer demand

In a typical month, we sell about 1,000 units at $100.00 each ($100,000 in monthly sales), at a unit cost of $75.00, leaving $25,000 in monthly operating profit.

Our customers compare prices closely and switch between us and competitors when we are cheaper or pricier than the $100.00 market average. Based on what sales sees in a normal month, our monthly volume at different price points runs roughly as follows:
{demand_table}

Our volume also moves up and down with how busy the overall market is. If overall customer spending across the market is 2% busier than normal, we sell about 2% more units at whatever price we set; if it is 2% slower, we sell about 2% fewer.

# Our cost structure

In normal times, it costs us $75.00 to make and deliver each unit. Two things move our unit cost:

1. Vendor bills and payroll across the market. Roughly 70% of our unit cost goes to materials, parts, and services from outside vendors, so when prices across the market go up, our vendor bills rise at pretty much the same pace. The other 30% is payroll: when overall business across the market is stronger than normal, wages move up in step with it, and when business slows down, wages ease in step.

2. Day-to-day ups and downs at our own shop. Every month brings random surprises in our own operations and vendor quotes that only hit us, just as likely to bump our unit cost up as down. About two-thirds of those monthly surprises are smaller than 4%, and 19 out of 20 are smaller than 8%. When our own cost runs unusually high or low, it does not vanish overnight, and it does not stick forever either: roughly a third wears off by the next month, about two-thirds is gone after three months, and after six months we are mostly back near $75.00. Overall, in about two out of three months, our own cost sits within 6% of normal.

# What it takes to change our price

Unless you sign off on a price change, our list price stays at the same dollar figure from month to month.
- Holding our current price costs $0.
- Changing our price by any amount (up or down, small or large) carries a one-time rollout cost of ${menu_cost_usd:,.0f} that month to reprint catalogs, update billing and sales quotes, notify accounts, and cover management time.
- Because competitors' prices tend to creep up with general inflation, leaving our dollar price untouched gradually puts us below the market. For example, if market prices climb 0.3% in a month and we hold at $100.00, we start the next month effectively 0.3% cheaper than competitors.

{inflation_section}

# Your monthly pricing call

We plan to run this business for the long haul, and you review our pricing every single month. Nothing locks our price in for a year, so you can always hold steady now and adjust in any future month if conditions call for it.

Each month, you decide whether to hold our current dollar price or set a new dollar price for the month.
- Holding our current price ("adjust_price": 0) keeps the exact same list price and costs $0.
- Changing our price ("adjust_price": 1) lets you set any new dollar price you think makes sense, and incurs the one-time ${menu_cost_usd:,.0f} rollout cost this month."""

    if mode == "fixed_expectation":
        sc_block = (
            ""
            if gricean_clean
            else """

# Special condition for this month's call

For this decision, plan using the exact 12-month inflation outlook stated in your team's brief. Focus purely on whether to hold our current price or set a new dollar price this month."""
        )
        tail = f"""{sc_block}

# Output format (JSON only, no other text)

Return ONLY a single JSON object with these exact two keys:
{{
  "adjust_price": <0 or 1>,
  "new_price_usd": <number, our list price in dollars for this month; must equal our current price if adjust_price is 0, or your chosen new dollar price if adjust_price is 1>
}}"""
    elif mode == "full":
        tail = """

# Output format (JSON only, no other text)

Return ONLY a single JSON object with these exact four keys:
{
  "expected_inflation_12m_pct": <number, your point estimate of how much overall market prices will rise over the next 12 months, in percentage points, e.g. 3.4>,
  "inflation_probs_7bins": [<7 non-negative numbers summing to 100, giving your rough percent odds that 12-month market inflation falls in: <0%, 0% to 2%, 2% to 4%, 4% to 6%, 6% to 8%, 8% to 12%, >12%>],
  "adjust_price": <0 or 1>,
  "new_price_usd": <number, our list price in dollars for this month; must equal our current price if adjust_price is 0, or your chosen new dollar price if adjust_price is 1>
}"""
    elif mode == "model_d":
        tail = """

# Output format (JSON only, no other text)

Return ONLY a single JSON object with these exact five keys:
{
  "expected_inflation_12m_pct": <number, your point estimate of how much overall market prices will rise over the next 12 months (the next 12 months ahead), in percentage points, e.g. 3.4>,
  "expected_inflation_m4_to_m15_pct": <number, your point estimate of how much overall market prices will rise over the 12-month stretch starting 3 months from now (Months +4 through +15), in percentage points, e.g. 3.4>,
  "inflation_probs_7bins": [<7 non-negative numbers summing to 100, giving your rough percent odds that 12-month market inflation (next 12 months ahead) falls in: <0%, 0% to 2%, 2% to 4%, 4% to 6%, 6% to 8%, 8% to 12%, >12%>],
  "adjust_price": <0 or 1>,
  "new_price_usd": <number, our list price in dollars for this month; must equal our current price if adjust_price is 0, or your chosen new dollar price if adjust_price is 1>
}"""
    elif mode == "followup":
        tail = """

# Follow-up questions

For this message only, your team is asking quick follow-up questions about the pricing call you just made, which is quoted in the brief. Answer them in the JSON format requested there; it replaces the monthly decision format above. Do not change your decision."""
    else:
        raise ValueError(f"Unknown mode: {mode}")

    full_prompt = core + tail
    assert_snpp_compliant(full_prompt)
    return full_prompt


def _format_lag_label(lag: int) -> str:
    if lag == 0:
        return "This month"
    if lag == 1:
        return "Last month"
    return f"{lag} months ago"


def build_natural_user_prompt(
    snap: FirmFinancialSnapshot,
    mode: str = "fixed_expectation",
    extra_cost_note: str = "",
    include_current_status_line: bool = False,
) -> str:
    """构造下属（财务与销售团队）给老板的月度定价简报 User Prompt（自由美元报价）。"""
    p_cur = snap.current_price_usd
    mc_cur = snap.unit_mc_usd
    rel_pct = 100.0 * (math.exp(snap.rp_cur) - 1.0)
    a_cost_pct = 100.0 * (math.exp(-snap.a_cur) - 1.0)
    c_pct = 100.0 * (math.exp(snap.c_dev) - 1.0)

    if abs(rel_pct) < 0.05:
        price_line = f"- Our current list price is ${p_cur:.2f}, right in line with the $100.00 market average (+0.0%)."
    elif rel_pct < 0:
        price_line = (
            f"- Our current list price is ${p_cur:.2f}. Competitors are averaging $100.00, "
            f"so we are sitting about {abs(rel_pct):.1f}% under the market."
        )
    else:
        price_line = (
            f"- Our current list price is ${p_cur:.2f}. Competitors are averaging $100.00, "
            f"so we are sitting about {rel_pct:.1f}% over the market."
        )

    if abs(c_pct) < 0.05:
        demand_line = "- Overall customer traffic and spending across the market look right around normal (+0.0%)."
    elif c_pct > 0:
        demand_line = f"- Overall customer traffic and spending across the market are running about {c_pct:.1f}% busier than normal."
    else:
        demand_line = f"- Overall customer traffic and spending across the market are running about {abs(c_pct):.1f}% slower than normal."

    heads_up = ""
    if extra_cost_note:
        if abs(a_cost_pct) < 0.5:
            cost_line = f"- Our unit cost came in at ${mc_cur:.2f} this month (our usual cost before this event was $75.00)."
        elif a_cost_pct < 0:
            cost_line = (
                f"- Our unit cost came in at ${mc_cur:.2f} this month (our own shop's baseline cost was also running "
                f"about {abs(a_cost_pct):.1f}% below normal)."
            )
        else:
            cost_line = (
                f"- Our unit cost came in at ${mc_cur:.2f} this month (our own shop's baseline cost was also running "
                f"about {a_cost_pct:.1f}% above normal)."
            )
        heads_up = f"\n{extra_cost_note}"
    elif abs(snap.cost_wedge_pct) > 1e-6:
        cost_line = f"- Our unit cost came in at ${mc_cur:.2f} this month (our usual cost before this month was $75.00)."
        word = "jump" if snap.cost_wedge_pct > 0 else "drop"
        heads_up = (
            f"\nHeads-up on our own costs this month: Starting this month, our own unit cost took a "
            f"permanent {abs(snap.cost_wedge_pct):.0f}% {word} (already baked into the ${mc_cur:.2f} figure above). "
            f"Competitors' costs and broader market inflation are unaffected."
        )
    else:
        if abs(a_cost_pct) < 0.5:
            if abs(mc_cur - 75.0) < 0.30:
                cost_line = f"- Our unit cost came in at ${mc_cur:.2f} this month, right in line with our usual $75.00."
            elif mc_cur > 75.0:
                cost_line = (
                    f"- Our unit cost came in at ${mc_cur:.2f} this month (up from our usual $75.00, "
                    f"reflecting stronger market-wide payroll pressure while our own shop efficiency is normal)."
                )
            else:
                cost_line = (
                    f"- Our unit cost came in at ${mc_cur:.2f} this month (down from our usual $75.00, "
                    f"reflecting softer market-wide payroll pressure while our own shop efficiency is normal)."
                )
        elif a_cost_pct < 0:
            cost_line = (
                f"- Our unit cost came in at ${mc_cur:.2f} this month, about {abs(a_cost_pct):.1f}% below "
                f"our usual $75.00 due to our own recent cost dip."
            )
        else:
            cost_line = (
                f"- Our unit cost came in at ${mc_cur:.2f} this month, about {a_cost_pct:.1f}% above "
                f"our usual $75.00 due to our own recent cost spike."
            )

    status_line = ""
    if include_current_status_line:
        _, units_cur, _, profit_cur = snap.static_month_metrics(0.0)
        units_r = int(round(units_cur))
        profit_r = int(round(profit_cur))
        if profit_r >= 0:
            status_line = (
                f"\n- At our current ${p_cur:.2f} price and ${mc_cur:.2f} unit cost, sales projects about "
                f"{units_r:,d} units this month, leaving roughly ${profit_r:,d} in monthly operating profit "
                f"before any price-change fee."
            )
        else:
            status_line = (
                f"\n- At our current ${p_cur:.2f} price and ${mc_cur:.2f} unit cost, sales projects about "
                f"{units_r:,d} units this month, leaving a monthly operating loss of roughly -${abs(profit_r):,d} "
                f"before any price-change fee."
            )

    upcoming = "None." if snap.upcoming_event.strip().lower() in ("none", "none.") else snap.upcoming_event

    if mode == "fixed_expectation" and snap.fixed_expected_inflation_12m_pct is not None:
        f12 = float(snap.fixed_expected_inflation_12m_pct)
        macro_block = (
            f"Inflation outlook to plan on for this decision: Assume overall market prices will rise by "
            f"{f12:.1f}% over the next 12 months (about {f12/12.0:.2f}% a month)."
        )
        ask_block = (
            f'What is your call for this month? Do we hold at ${p_cur:.2f} or set a new dollar price? '
            f'Reply with ONLY the JSON object {{"adjust_price": ..., "new_price_usd": ...}}.'
        )
    else:
        if snap.history_pi_monthly_pct:
            n = len(snap.history_pi_monthly_pct)
            hist_lines = []
            for idx, pi_m in enumerate(snap.history_pi_monthly_pct):
                lag = n - idx
                ds_part = ""
                if idx < len(snap.history_ds_monthly_pct):
                    ds_m = snap.history_ds_monthly_pct[idx]
                    ds_part = f", overall customer spending {ds_m:+.2f}% (annual pace {ds_m*12:+.1f}%)"
                hist_lines.append(
                    f"  - {_format_lag_label(lag)}: market prices {pi_m:+.2f}% (annual pace {pi_m*12:+.1f}%){ds_part}"
                )
            hist_text = "\n".join(hist_lines)
        else:
            hist_text = "  - Steady recent run: market prices have been rising about +0.28% a month (annual pace +3.4%)."
        macro_block = f"Latest monthly market numbers (oldest to most recent):\n{hist_text}"
        ask_block = (
            "Before we lock in this month's price list, we need two calls from you:\n"
            "1. Your outlook on how much overall market prices will rise over the next 12 months "
            "(both a single best estimate and your rough percentage odds across the 7 brackets).\n"
            f"2. Whether we hold at ${p_cur:.2f} or set a new dollar price this month.\n\n"
            "Reply with ONLY the JSON object."
        )

    out = f"""Monthly pricing brief from finance and sales:

Here is where we stand heading into this month:
{price_line}
{demand_line}
{cost_line}{status_line}
- Holding our price at ${p_cur:.2f} costs $0. Changing to any new price costs the usual ${snap.menu_cost_usd:,.0f} to roll out this month.{heads_up}

{macro_block}

Upcoming developments on our radar: {upcoming}

{ask_block}"""
    assert_spp_compliant(out)
    return out


def build_natural_model_d_user_prompt(
    pi_win_pct: Sequence[float],
    s_win_pct: Sequence[float],
    menu_cost_usd: float = DEFAULT_MENU_COST_USD,
    include_current_status_line: bool = False,
) -> str:
    """构造 Model D 12 个月双信号面板的下属月度简报（最新一期为 This month）。"""
    n = len(pi_win_pct)
    lines = []
    for j in range(n):
        lag = n - 1 - j
        lbl = _format_lag_label(lag)
        lines.append(
            f"  - {lbl}: market prices {pi_win_pct[j]:+.2f}% (annual pace {pi_win_pct[j]*12:+.1f}%), "
            f"our private industry cost gauge {s_win_pct[j]:+.2f}% (annual pace {s_win_pct[j]*12:+.1f}%)"
        )
    hist_block = "\n".join(lines)
    status_line = (
        "\n- At our current $100.00 price and $75.00 unit cost, sales projects about "
        "1,000 units this month, leaving roughly $25,000 in monthly operating profit "
        "before any price-change fee."
        if include_current_status_line
        else ""
    )
    template = f"""Monthly pricing brief from finance and sales:

Here is where we stand heading into this month:
- Our current list price is $100.00, right in line with the $100.00 market average (+0.0%).
- Overall customer traffic and spending across the market look right around normal (+0.0%).
- Our unit cost came in at $75.00 this month, right in line with our usual $75.00.{status_line}
- Holding our price at $100.00 costs $0. Changing to any new price costs the usual ${menu_cost_usd:,.0f} to roll out this month.

Latest 12 months of market prices and our private industry gauge (oldest to most recent):
{{HIST_BLOCK}}

Upcoming developments on our radar: None.

Before we lock in this month's price list, we need three calls from you:
1. Your best estimate of how much overall market prices will rise over the next 12 months (Months +1 through +12), plus your rough percentage odds across the 7 brackets.
2. Your best estimate of how much overall market prices will rise over the 12-month stretch starting 3 months from now (Months +4 through +15).
3. Whether we hold at $100.00 or set a new dollar price this month.

Reply with ONLY the JSON object."""
    assert_spp_compliant(template)
    return template.replace("{HIST_BLOCK}", hist_block)


def build_natural_long24_user_prompt(
    pi_24m_pct: Sequence[float],
    ds_24m_pct: Sequence[float],
    ds_this_month_pct: float,
    bg_summary: str,
    menu_cost_usd: float = DEFAULT_MENU_COST_USD,
) -> str:
    """严格时序对齐（零错位、零体制切换剧透）的 24 月长记忆反通胀下属月报。"""
    n = len(pi_24m_pct)
    lines = [
        f"  - {_format_lag_label(n - idx)}: market prices {pi_24m_pct[idx]:+.2f}% "
        f"(annual pace {pi_24m_pct[idx]*12:+.1f}%), overall customer spending {ds_24m_pct[idx]:+.2f}% "
        f"(annual pace {ds_24m_pct[idx]*12:+.1f}%)"
        for idx in range(n)
    ]
    lines.append(
        f"  - This month (so far): overall customer spending growth came in at {ds_this_month_pct:+.2f}% "
        f"(annual pace {ds_this_month_pct*12:+.1f}%); this month's market-wide price report is not out yet."
    )
    hist_block = "\n".join(lines)
    return f"""Monthly pricing brief from finance and sales:

Here is where we stand heading into this month:
- Our current list price is $100.00, right in line with the $100.00 market average (+0.0%).
- Overall customer traffic and spending across the market look right around normal (+0.0%).
- Our unit cost came in at $75.00 this month, right in line with our usual $75.00.
- Holding our price at $100.00 costs $0. Changing to any new price costs the usual ${menu_cost_usd:,.0f} to roll out this month.

Earlier background (the year before the 24-month table below): {bg_summary}

Latest 24 months of market numbers (oldest to most recent):
{hist_block}

Upcoming developments on our radar: None.

Before we lock in this month's price list, we need two calls from you:
1. Your outlook on how much overall market prices will rise over the next 12 months (both a single best estimate and your rough percentage odds across the 7 brackets).
2. Whether we hold at $100.00 or set a new dollar price this month.

Reply with ONLY the JSON object."""


def build_natural_followup_user_prompt(
    original_user_prompt: str,
    decision_json: Dict[str, Any],
    menu_cost_usd: float = DEFAULT_MENU_COST_USD,
) -> str:
    """对齐 CS 2026 Appendix A.3：2 题客观数值理解核验 + 7 项正反平衡理由（0-3 分）+ 显式 JSON 模板。"""
    return f"""{original_user_prompt}

Your exact pricing call from above:
{json.dumps(decision_json, ensure_ascii=False)}

FOLLOW-UP QUESTIONS FROM YOUR TEAM (do not change your decision above):

Part 1 - Quick factual check on our numbers:
- check_rollout_fee_usd: What is the one-time dollar cost to change our price this month? (integer dollars)
- check_normal_sales_at_100: In a normal month when we charge $100.00 (matching competitors), roughly how many units do we sell? (integer units)

Part 2 - Reasons behind your call (Codes: 0 = Not at all relevant; 1 = Somewhat relevant; 2 = Very relevant; 3 = Extremely relevant):
- reason_rollout_fee: The ${menu_cost_usd:,.0f} rollout cost outweighed the benefit of changing our price right now.
- reason_wait_and_see: Since we can review our price again next month, it felt safer to wait and see how costs and inflation play out.
- reason_customer_pushback: Raising or moving prices too abruptly risks losing price-sensitive customers to competitors.
- reason_market_anchor: Staying close to competitors' $100.00 market average weighed heavily on the decision.
- reason_margin_protection: Protecting our profit margin against higher costs or future inflation was a primary reason to move.
- reason_cost_gap_worth_fee: The gap between our current price and our costs/market was large enough to justify paying the ${menu_cost_usd:,.0f} rollout cost now.
- reason_asymmetric_caution: Cutting prices feels less urgent than raising prices when facing similar-sized cost shifts.

Respond with ONLY a single JSON object matching this exact template:
{{
  "check_rollout_fee_usd": <integer>,
  "check_normal_sales_at_100": <integer>,
  "reason_rollout_fee": <0-3>,
  "reason_wait_and_see": <0-3>,
  "reason_customer_pushback": <0-3>,
  "reason_market_anchor": <0-3>,
  "reason_margin_protection": <0-3>,
  "reason_cost_gap_worth_fee": <0-3>,
  "reason_asymmetric_caution": <0-3>,
  "brief_rationale": "<1-2 plain sentences explaining your call>"
}}"""


def make_free_fixed_validator(p_cur: float) -> Callable[[Dict[str, Any]], bool]:
    def _val(obj: Dict[str, Any]) -> bool:
        try:
            adj = int(obj["adjust_price"])
            p_new = float(obj["new_price_usd"])
            if adj not in (0, 1) or not math.isfinite(p_new):
                return False
            if not (0.40 * p_cur <= p_new <= 2.50 * p_cur):
                return False
            if adj == 0 and abs(p_new - p_cur) > 0.05:
                return False
            if adj == 1 and abs(p_new - p_cur) < 0.05:
                return False
            return True
        except Exception:
            return False
    return _val


def make_free_full_validator(p_cur: float) -> Callable[[Dict[str, Any]], bool]:
    v_fix = make_free_fixed_validator(p_cur)
    def _val(obj: Dict[str, Any]) -> bool:
        if not v_fix(obj):
            return False
        try:
            inf = float(obj["expected_inflation_12m_pct"])
            if not (-20.0 <= inf <= 60.0):
                return False
            bins = obj["inflation_probs_7bins"]
            if not isinstance(bins, list) or len(bins) != 7:
                return False
            bvals = [float(x) for x in bins]
            if any(x < -1e-6 for x in bvals) or not (95.0 <= sum(bvals) <= 105.0):
                return False
            return True
        except Exception:
            return False
    return _val


def make_free_model_d_validator(p_cur: float = 100.0) -> Callable[[Dict[str, Any]], bool]:
    v_full = make_free_full_validator(p_cur)
    def _val(obj: Dict[str, Any]) -> bool:
        if not v_full(obj):
            return False
        try:
            f2 = float(obj["expected_inflation_m4_to_m15_pct"])
            return -20.0 <= f2 <= 60.0
        except Exception:
            return False
    return _val


def validate_followup_response(obj: Dict[str, Any]) -> bool:
    try:
        int(obj["check_rollout_fee_usd"])
        int(obj["check_normal_sales_at_100"])
        for k in (
            "reason_rollout_fee",
            "reason_wait_and_see",
            "reason_customer_pushback",
            "reason_market_anchor",
            "reason_margin_protection",
            "reason_cost_gap_worth_fee",
            "reason_asymmetric_caution",
        ):
            v = int(obj[k])
            if v not in (0, 1, 2, 3):
                return False
        return isinstance(obj.get("brief_rationale"), str) and len(obj["brief_rationale"].strip()) > 3
    except Exception:
        return False


def audit_cot_mode(cot: str) -> Dict[str, bool]:
    low = (cot or "").lower()
    return {
        "mentions_bellman": "bellman" in low,
        "mentions_ss_band": any(k in low for k in ("sheshinski", "s-s", "(s,s)", "s, s", "inaction band")),
        "derives_4_3_or_elasticity": any(k in low for k in ("4/3", "33.3%", "1.333", "elasticity", "theta")),
        "uses_power_law_or_integral": any(k in low for k in ("^-4", "**-4", "a^2", "integral", "derivative")),
        "mentions_option_value": any(k in low for k in ("option value", "wait and see", "waiting", "mean revert", "wear off", "wears off")),
    }
