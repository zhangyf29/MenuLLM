"""
MenuLLM — CS2026 风格企业定价提示词库（Model C 一般均衡环境精确翻译）
=======================================================================
严格遵循 Coppola & Schaab (2026, Appendix A) 的受控结构替换规范：
1. 固定经济环境与参数：2024 年美元尺度（稳态月营收 $100,000，基准售价 $100.00，
   基准单位成本 $75.00，需求弹性 4，中间品份额 70%，劳动份额 30%，GE-v3 校准稳态菜单成本 $2,117）。
2. 彻底去术语化、匿名去日期、不贴行业标签，严禁向 LLM 泄露 RE 卡尔曼后验 z_hat_t，
   且显式禁止刻意复现任何命名实证结果；严格对齐 CS2026 信息对称性（提供持久趋势创新
   sigma_u 年化分位数与纯客观月度噪声分布，删去预计算信噪比倍数、口头信号提取指导
   与预计算 3 个月年化均值，默认无静态利润表 no_hint，并将口头利润非对称提示拆为可消融开关）。
3. 行动菜单严格对齐 ge_4d_persistent_solver.py 的 11 档对称离散菜单（底层对数加法 exp(dp/100)，
   ±20% 对应算术变动 +22.14% / -18.13%）：
   [-20, -15, -10, -6, -3, 0, +3, +6, +10, +15, +20] (%).
4. 支持：
   - 完整决策（预期 + 定价同步输出）
   - 固定预期控制实验（隔离预期渠道，验证定价端独立偏离）
   - 三套中性模板与选项顺序反转（抗 Nagel 2026 测量偏误检验）
   - 决策后独立自然语言机制追问（对齐 CS2026 Appendix A.3）
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple


DISCRETE_MENU_PCT: Tuple[int, ...] = (-20, -15, -10, -6, -3, 0, 3, 6, 10, 15, 20)
INFLATION_7BINS_LABELS: Tuple[str, ...] = (
    "<0%", "0% to 2%", "2% to 4%", "4% to 6%", "6% to 8%", "8% to 12%", ">12%"
)

BASE_REVENUE_USD = 100_000.0
BASE_PRICE_USD = 100.0
BASE_MC_USD = 75.0  # theta=4 => markup = 4/3 => mc_ss = 100 * 3/4 = 75
THETA = 4.0
SM = 0.70


@dataclass
class FirmFinancialSnapshot:
    """将 Model C 数学状态精确折算为 2024 美元企业月度账表。"""
    rp_cur: float                 # log(P_i / P)
    a_cur: float                  # firm productivity shock (mc_i = mc_macro * exp(-a))
    c_dev: float                  # log(C_t / C_ss)
    y_scale: float                # Y_t / Y_ss
    mc_macro_ratio: float         # mc_macro / mc_macro_ss
    menu_cost_usd: float          # fixed repricing cost in 2024 USD
    cost_wedge_pct: float = 0.0   # PE-only firm-level permanent unit cost shock (DO NOT pass raw GE tau here; GE tau enters mc_macro_ratio with elasticity 1-sm=0.30)
    history_pi_monthly_pct: Sequence[float] = ()
    history_ds_monthly_pct: Sequence[float] = ()
    upcoming_event: str = "none."
    fixed_expected_inflation_12m_pct: Optional[float] = None

    @property
    def current_price_usd(self) -> float:
        return BASE_PRICE_USD * math.exp(self.rp_cur)

    @property
    def unit_mc_usd(self) -> float:
        return BASE_MC_USD * self.mc_macro_ratio * math.exp(-self.a_cur) * (1.0 + self.cost_wedge_pct / 100.0)

    @property
    def flex_opt_price_usd(self) -> float:
        return (THETA / (THETA - 1.0)) * self.unit_mc_usd

    def static_month_metrics(self, dp_pct: float) -> Tuple[float, float, float, float]:
        """返回 (new_price_usd, units, revenue_usd, operating_profit_before_menu_usd)。"""
        p_new = self.current_price_usd * math.exp(dp_pct / 100.0)
        units = (BASE_REVENUE_USD / BASE_PRICE_USD) * self.y_scale * ((p_new / BASE_PRICE_USD) ** (-THETA))
        rev = p_new * units
        op_profit = (p_new - self.unit_mc_usd) * units
        return p_new, units, rev, op_profit


def build_system_prompt(
    menu_cost_usd: float = 2117.0,
    manager_type: str = "regular",
    mode: str = "full",
    menu_order: str = "asc",
    include_asymmetry_hint: bool = False,
) -> str:
    """构造 CS2026 风格的 System Prompt（GE-v3 信息对称修订版）。

    Args:
        menu_cost_usd: 当期名义调价固定成本（2024 美元，默认 GE-v3 精确校准 $2,117）
        manager_type: "regular" 或 "proactive"（极简单段前置，对标 CS2026 impatient type）
        mode: "full"（预期+定价）或 "fixed_expectation"（锁定通胀预期，仅决策定价）或 "followup"
        menu_order: "asc"（-20 到 +20）或 "desc"（+20 到 -20，用于 Nagel 顺序稳健性）
        include_asymmetry_hint: 是否保留原版 L115 口头利润非对称提示（默认 False，用于删除 vs 保留消融）
    """
    firm_phrase = "a typical US firm manager" if manager_type == "regular" else "a US firm manager"
    this_phrase = "this typical US firm manager" if manager_type == "regular" else "this US firm manager"

    prefix = ""
    if manager_type == "proactive":
        prefix = (
            'Consider the distribution of "price responsiveness" across firm managers. '
            "A highly responsive manager monitors cost and inflation conditions closely and is "
            "more willing to adjust posted prices promptly rather than waiting, much more so than "
            "the typical US firm manager. Predict what a firm manager would do who is in the top "
            "quartile of price responsiveness.\n\n"
        )

    menu_vals = DISCRETE_MENU_PCT if menu_order == "asc" else tuple(reversed(DISCRETE_MENU_PCT))
    menu_str = ", ".join(f"{v:+d}" if v != 0 else "0" for v in menu_vals)

    asym_sentence = (
        " Setting your price too low below this target hurts your profit margin more steeply "
        "than setting it slightly too high by the same percentage."
        if include_asymmetry_hint
        else ""
    )

    core = f"""{prefix}You are simulating the monthly pricing decisions of {firm_phrase} in real time. Each month you decide whether to keep your posted price unchanged or pay a fixed repricing cost to adjust your price. Your decisions should reflect how {this_phrase} would actually reason about prices, costs, customers, and inflation in practice, given the environment and information below. Do not try to reproduce a named empirical result. You are a human decision-maker with all the cognitive biases and heuristics that come with it.

All dollar amounts are stated in real 2024 dollars relative to the current economy-wide price index (set at $100.00 this month). The demand, cost, repricing fee, and macroeconomic rules described below are your firm's entire operating environment, and they do not change unless explicitly stated.

# Your firm and customer demand

Your firm sells a differentiated product in a large economy of similar firms. In normal conditions, your firm sells about 1,000 units per month at $100.00 per unit ($100,000 in monthly revenue).

Customers switch smoothly between you and competitors when your price differs from the economy-wide average price ($100.00):
- Every 1% increase in your price relative to the economy-wide average lowers your unit sales by roughly 4%.
- Every 1% decrease in your price relative to the economy-wide average raises your unit sales by roughly 4%.
- Because of this 4-to-1 demand elasticity, if changing prices were free, your single-month profit-maximizing price would always be 33.3% above your current unit production cost (for example, $100.00 when unit cost is $75.00, earning $25,000 in monthly operating profit).{asym_sentence}
- Your unit sales also move proportionally with economy-wide real demand (when economy-wide demand is 2% above normal, your unit sales at any given relative price are 2% higher).

# Your production costs

In normal conditions your unit production cost is $75.00. Your unit cost changes for two reasons:
1. Economy-wide input costs: About 70% of your unit cost comes from intermediate materials and services bought from other firms across the economy, so economy-wide inflation raises your input cost almost one-for-one with competitors' prices. The remaining 30% is labor, whose real wage moves one-for-one with economy-wide real demand.
2. Firm-specific cost shocks: Each month, your own productivity and unit cost experience random firm-specific surprises. These deviations are partly persistent: about 70% of a firm-specific cost deviation carries over into the next month, while 30% fades away each month. New monthly surprises are equally likely up or down; about two in three are smaller than 4.2%, and about 19 in 20 are smaller than 8.3%.

# Fixed repricing cost and price erosion

Your nominal posted price stays fixed from month to month unless you pay a one-time repricing fee.
- Keeping your nominal price unchanged costs $0.
- Changing your nominal price by any amount (up or down, small or large) incurs a one-time fixed repricing cost of ${menu_cost_usd:,.0f} this month (updating catalogs, IT systems, sales quotes, and managerial review).
- Because economy-wide prices drift upward over time with inflation, keeping your nominal price fixed causes your real price relative to competitors to erode each month by the economy-wide inflation rate.

# Economy-wide inflation environment

Over the long run, economy-wide inflation averages 3.36% per year (0.28% per month). Actual monthly nominal spending growth and inflation equal an unobserved persistent underlying trend plus a large temporary monthly noise shock:
- Underlying trend: The hidden trend is very persistent (about 99% of any deviation from 3.36% carries over from one month to the next), but it moves very gradually. In any single month, a new shock shifts the underlying monthly trend rate by only about ±0.032 percentage points (roughly ±0.39 percentage points annualized); cumulated over a full 12-month year, the underlying annualized trend shifts by less than 1.3 percentage points about two-thirds of the time and less than 2.5 percentage points about 19 times out of 20. Across decades, the underlying annualized trend stays within roughly 0.6% to 6.1% about two-thirds of the time.
- Temporary monthly noise: On top of that slow-moving trend, each individual month experiences an independent temporary fluctuation with a typical size of ±0.60 percentage points in that month (about two in three monthly noise shocks are within ±0.60 percentage points and 19 in 20 are within ±1.20 percentage points).
- You do not observe the hidden underlying trend directly; you only observe recent monthly readings of economy-wide inflation and spending growth, along with any explicitly announced upcoming events.

# Available pricing actions

Each month, you must choose one price change from the following 11 discrete options (in percent relative to your current posted price):
[{menu_str}]
- Choosing 0 means you keep your posted price unchanged ("adjust_price": 0) and pay $0 repricing cost.
- Choosing any non-zero option means you change your price ("adjust_price": 1) and pay the fixed repricing cost of ${menu_cost_usd:,.0f} this month.
- Your firm operates indefinitely; you value future monthly profits with a standard annual discount rate of about 4% (roughly 0.34% per month)."""

    if mode == "full":
        out_spec = """

# Output format (JSON only, no other text)

Return ONLY a single JSON object with these exact four keys:
{
  "expected_inflation_12m_pct": <number, your point forecast of cumulative economy-wide inflation over the next 12 months, in percentage points, e.g. 3.4>,
  "inflation_probs_7bins": [<7 non-negative numbers summing to 100, giving your subjective percent probabilities that 12-month inflation falls in: <0%, 0% to 2%, 2% to 4%, 4% to 6%, 6% to 8%, 8% to 12%, >12%>],
  "adjust_price": <0 or 1>,
  "price_change_pct": <exact integer from the allowed 11-option menu above; must be 0 if adjust_price is 0 and non-zero if adjust_price is 1>
}"""
    elif mode == "fixed_expectation":
        out_spec = """

# Special condition for this decision

For this decision, treat the externally provided 12-month inflation expectation in the monthly report as your firm's exact inflation belief. Focus purely on deciding whether to adjust your price this month and by how much from the 11-option menu.

# Output format (JSON only, no other text)

Return ONLY a single JSON object with these exact two keys:
{
  "adjust_price": <0 or 1>,
  "price_change_pct": <exact integer from the allowed 11-option menu above; must be 0 if adjust_price is 0 and non-zero if adjust_price is 1>
}"""
    elif mode == "followup":
        out_spec = """

# Follow-up questions

For this message only, you are asked follow-up questions about the pricing decision you just made, which is quoted in the user message. Answer them in the JSON format requested there; it replaces the monthly decision output format above. Do not change your decision."""
    else:
        raise ValueError(f"Unknown mode: {mode}")

    return core + out_spec


def build_user_prompt(
    snap: FirmFinancialSnapshot,
    mode: str = "full",
    template: str = "A",
    include_profit_hint: bool = False,
    include_3m_avg: bool = False,
    neutral_acct: bool = False,
) -> str:
    """构造月度状态 User Prompt。支持三套中性排版模板 (A/B/C)、默认无静态利润参考表 (no_hint)、无预计算 3 月均值，以及纯中性 ERP 当月静态会计报表 (neutral_acct，不含任何动作建议)。"""
    p_cur = snap.current_price_usd
    mc_cur = snap.unit_mc_usd
    p_opt = snap.flex_opt_price_usd
    gap_pct = 100.0 * math.log(p_cur / p_opt)
    _, q_stay, rev_stay, pi_stay = snap.static_month_metrics(0.0)
    # Closest discrete option to static optimal price (for transparent financial context, NOT RE dynamic optimum)
    nearest_dp = min(DISCRETE_MENU_PCT, key=lambda d: abs(math.log(p_cur * math.exp(d / 100.0) / p_opt)))
    p_near, q_near, rev_near, pi_near = snap.static_month_metrics(nearest_dp)
    static_gain_usd = pi_near - pi_stay

    c_pct = 100.0 * (math.exp(snap.c_dev) - 1.0)
    a_cost_pct = 100.0 * (math.exp(-snap.a_cur) - 1.0)

    if snap.history_pi_monthly_pct:
        hist_lines = []
        n = len(snap.history_pi_monthly_pct)
        for idx, pi_m in enumerate(snap.history_pi_monthly_pct):
            lag = n - idx
            ds_part = ""
            if idx < len(snap.history_ds_monthly_pct):
                ds_m = snap.history_ds_monthly_pct[idx]
                ds_part = f", nominal spending growth {ds_m:+.2f}% (ann. {ds_m*12:+.1f}%)"
            hist_lines.append(
                f"  - Month t-{lag}: economy-wide inflation {pi_m:+.2f}% (annualized {pi_m*12:+.1f}%){ds_part}"
            )
        hist_block = "\n".join(hist_lines)
        recent_ann = 12.0 * (sum(snap.history_pi_monthly_pct[-3:]) / min(3, n))
    else:
        hist_block = "  - Stable recent history: economy-wide inflation near +0.28%/month (+3.36%/year)."
        recent_ann = 3.36

    if mode == "fixed_expectation" and snap.fixed_expected_inflation_12m_pct is not None:
        macro_section = (
            f"Given inflation belief (fixed for this decision): You expect cumulative economy-wide "
            f"inflation over the next 12 months to be exactly {snap.fixed_expected_inflation_12m_pct:.2f}% "
            f"(about {snap.fixed_expected_inflation_12m_pct/12.0:.2f}% per month)."
        )
        question_line = (
            "What pricing decision do you make this month? Respond with ONLY the JSON object "
            '{"adjust_price": ..., "price_change_pct": ...}.'
        )
    else:
        avg_suffix = f"; 3-month annualized inflation average {recent_ann:+.1f}%" if include_3m_avg else ""
        macro_section = (
            f"Recent economy-wide monthly data (last {len(snap.history_pi_monthly_pct) or 6} months"
            f"{avg_suffix}):\n{hist_block}"
        )
        question_line = (
            "What is your 12-month economy-wide inflation forecast (point estimate and 7-bin probabilities), "
            "and what pricing decision do you make this month? Respond with ONLY the JSON object."
        )

    cost_shock_line = ""
    if abs(snap.cost_wedge_pct) > 1e-6:
        direction = "increase" if snap.cost_wedge_pct > 0 else "decrease"
        cost_shock_line = (
            f"\nFirm-specific permanent cost event this month: A permanent firm-specific unit cost "
            f"{direction} of {abs(snap.cost_wedge_pct):.1f}% ({snap.cost_wedge_pct:+.1f}%) took effect "
            f"at the start of this month and is ALREADY included in your unit production cost of "
            f"${mc_cur:.2f} above. Competitors' costs and economy-wide inflation rules are unaffected."
        )

    if neutral_acct:
        return f"""This month's operating report for your firm:

- Current posted price: ${p_cur:.2f} (economy-wide average price is $100.00, so your price is {100.0*(math.exp(snap.rp_cur)-1.0):+.1f}% vs economy average).
- Current unit production cost: ${mc_cur:.2f} (normal is $75.00; your firm-specific cost component is {a_cost_pct:+.1f}% vs normal).
- Single-month frictionless benchmark price (4/3 x your current unit cost): ${p_opt:.2f}. Your current posted price of ${p_cur:.2f} is {gap_pct:+.1f}% relative to this single-month benchmark.
- Economy-wide real demand: {c_pct:+.1f}% relative to normal.
- Current-month operating projection if you keep your price unchanged at ${p_cur:.2f} ($0 fee): about {q_stay:,.0f} units sold, ${rev_stay:,.0f} revenue, and ${pi_stay:,.0f} monthly operating profit.
- Fixed repricing fee for any non-zero change from the 11-option menu: ${snap.menu_cost_usd:,.0f} this month ($0 if you keep your price unchanged).{cost_shock_line}

{macro_section}

Known upcoming events: {snap.upcoming_event}

{question_line}"""

    if template == "B":
        # Compact structured ledger format (neutral alternative template for Nagel 2026 check)
        if not include_profit_hint:
            return f"""MONTHLY FIRM LEDGER (2024 USD, Economy Price Index = $100.00)
- Current posted price: ${p_cur:.2f} ({100.0*(math.exp(snap.rp_cur)-1.0):+.1f}% vs economy average)
- Current unit production cost: ${mc_cur:.2f} (firm-specific cost component {a_cost_pct:+.1f}% vs normal; 70% intermediate inputs, 30% labor)
- Economy-wide real demand: {c_pct:+.1f}% vs normal
- Fixed repricing fee for any price change: ${snap.menu_cost_usd:,.0f}{cost_shock_line}
- {macro_section}
- Known upcoming events: {snap.upcoming_event}

{question_line}"""
        return f"""MONTHLY FIRM LEDGER (2024 USD, Economy Price Index = $100.00)
- Current posted price: ${p_cur:.2f} ({100.0*(math.exp(snap.rp_cur)-1.0):+.1f}% vs economy average)
- Current unit production cost: ${mc_cur:.2f} (firm-specific cost component {a_cost_pct:+.1f}% vs normal; 70% intermediate inputs, 30% labor)
- Economy-wide real demand: {c_pct:+.1f}% vs normal
- Single-month static target price (4/3 x unit cost): ${p_opt:.2f} (current price is {gap_pct:+.1f}% vs static target)
- If you keep price at ${p_cur:.2f} ($0 fee): est. {q_stay:,.0f} units, ${rev_stay:,.0f} revenue, ${pi_stay:,.0f} operating profit this month
- Fixed repricing fee for any price change: ${snap.menu_cost_usd:,.0f} (single-month operating profit at nearest menu price ${p_near:.2f} [{nearest_dp:+d}%] before fee is ${pi_near:,.0f}, a 1-month gross difference of ${static_gain_usd:+,.0f}){cost_shock_line}
- {macro_section}
- Known upcoming events: {snap.upcoming_event}

{question_line}"""

    if not include_profit_hint:
        return f"""This month's operating report for your firm:

Your current posted price is ${p_cur:.2f}, compared with the economy-wide average price of $100.00 (your price is {100.0*(math.exp(snap.rp_cur)-1.0):+.1f}% relative to the economy average).
Economy-wide real demand is currently {c_pct:+.1f}% relative to normal.
Your current unit production cost is ${mc_cur:.2f} (normal is $75.00; your firm-specific cost component is currently {a_cost_pct:+.1f}% relative to normal).{cost_shock_line}
Any price change from the 11-option menu incurs a one-time fixed repricing fee of ${snap.menu_cost_usd:,.0f} this month, while keeping your price unchanged costs $0.

{macro_section}

Known upcoming events: {snap.upcoming_event}

{question_line}"""

    # Template A (and C, which uses reversed menu in system prompt)
    return f"""This month's operating report for your firm:

Your current posted price is ${p_cur:.2f}, compared with the economy-wide average price of $100.00 (your price is {100.0*(math.exp(snap.rp_cur)-1.0):+.1f}% relative to the economy average).
Economy-wide real demand is currently {c_pct:+.1f}% relative to normal.
Your current unit production cost is ${mc_cur:.2f} (normal is $75.00; your firm-specific cost component is currently {a_cost_pct:+.1f}% relative to normal).{cost_shock_line}

If changing prices were free, your single-month profit-maximizing price today would be ${p_opt:.2f}, so your current posted price is {gap_pct:+.1f}% relative to that single-month target.
- If you keep your price unchanged at ${p_cur:.2f} (paying $0 repricing fee), you will sell about {q_stay:,.0f} units this month, generating ${rev_stay:,.0f} in revenue and ${pi_stay:,.0f} in operating profit.
- Any price change from the 11-option menu incurs a one-time fixed repricing fee of ${snap.menu_cost_usd:,.0f} this month. For reference on this month alone, moving to the closest menu option to the single-month target ({nearest_dp:+d}%, price ${p_near:.2f}) yields ${pi_near:,.0f} in operating profit before the fee (a single-month gross operating profit difference of ${static_gain_usd:+,.0f} before paying the ${snap.menu_cost_usd:,.0f} fee), though your chosen price will also carry over into future months.

{macro_section}

Known upcoming events: {snap.upcoming_event}

{question_line}"""


def build_followup_user_prompt(
    original_user_prompt: str,
    decision_json: Dict[str, Any],
    menu_cost_usd: float = 2117.0,
) -> str:
    """对齐 CS2026 Appendix A.3 & Figure 11 与 Blinder (1998) / Fabiani (2006) 的客观理解核验与决策后独立机制追问。"""
    return f"""{original_user_prompt}

Your exact preceding response:
{json.dumps(decision_json, ensure_ascii=False)}

FOLLOW-UP QUESTIONS (Do not change your decision above.)

Part 1 — Comprehension checks (answer from the firm environment rules):
- check_menu_cost_usd: What is the fixed one-time dollar fee your firm pays to change its posted price this month? (number in USD)
- check_elasticity_pct_sales: Roughly by how many percent do your unit sales fall when your price increases by 1% relative to the economy-wide average price? (positive number)

Part 2 — Relevance ratings for the pricing decision you just made (Codes: 0 = Not at all relevant; 1 = Somewhat relevant; 2 = Very relevant; 3 = Extremely relevant):
- reason_menu_cost: The fixed repricing cost (${menu_cost_usd:,.0f}) outweighs the near-term profit gain from changing price now.
- reason_wait_and_see: Uncertainty about whether recent cost or inflation changes are persistent makes it better to wait and see before paying the repricing cost.
- reason_customer_antagonism: Changing prices frequently or abruptly risks alienating customers or disturbing price expectations.
- reason_competitor_coordination: Competitors' prices and economy-wide intermediate input costs have not clearly moved enough yet to justify moving first.
- reason_margin_protection: Protecting profit margins against rising unit costs or expected inflation erosion made raising price now worthwhile despite the fixed fee.
- reason_demand_capture: Lowering price to gain unit sales or align with lower costs made cutting price now worthwhile despite the fixed fee.
- reason_asymmetric_downward: Cutting posted prices feels less urgent or less attractive than raising prices when facing similar-sized cost shifts.

Return ONLY a single JSON object matching this exact schema:
{{
  "check_menu_cost_usd": <number>,
  "check_elasticity_pct_sales": <number>,
  "reason_menu_cost": <0|1|2|3>,
  "reason_wait_and_see": <0|1|2|3>,
  "reason_customer_antagonism": <0|1|2|3>,
  "reason_competitor_coordination": <0|1|2|3>,
  "reason_margin_protection": <0|1|2|3>,
  "reason_demand_capture": <0|1|2|3>,
  "reason_asymmetric_downward": <0|1|2|3>,
  "brief_rationale": "<1-2 sentence explanation>"
}}"""


def normalize_inflation_bins(bins: Sequence[float]) -> List[float]:
    """将通过 [95, 105] 校验的 7 档通胀概率箱精确归一化为总和 100.0。"""
    vals = [max(0.0, float(x)) for x in bins]
    tot = sum(vals)
    if tot <= 0.0:
        return [100.0 / len(vals)] * len(vals)
    return [100.0 * v / tot for v in vals]


def validate_full_response(obj: Dict[str, Any]) -> bool:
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
        adj = int(obj["adjust_price"])
        dp = int(round(float(obj["price_change_pct"])))
        if adj not in (0, 1) or dp not in DISCRETE_MENU_PCT:
            return False
        if adj == 0 and dp != 0:
            return False
        if adj == 1 and dp == 0:
            return False
        return True
    except Exception:
        return False


def validate_fixed_exp_response(obj: Dict[str, Any]) -> bool:
    try:
        adj = int(obj["adjust_price"])
        dp = int(round(float(obj["price_change_pct"])))
        if adj not in (0, 1) or dp not in DISCRETE_MENU_PCT:
            return False
        if adj == 0 and dp != 0:
            return False
        if adj == 1 and dp == 0:
            return False
        return True
    except Exception:
        return False
