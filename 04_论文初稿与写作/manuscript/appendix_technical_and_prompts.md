## Appendix A: Technical Derivations, Code Audit, and Numerical Convergence

### A.1 Flexible-Price Steady State and Exact Normalized Sequence-Space MIT Bellman Equation

In the flexible-price symmetric steady state ($\tilde{p}(i) = 0, A(i) = 1, \tau = 0$), constant-elasticity demand yields steady-state real marginal cost $mc^* = (\theta - 1)/\theta$. Cost minimization under roundabout Cobb-Douglas production (Equation 4) requires $M^* / Y^* = s_m \, mc^* = s_m (\theta - 1)/\theta$. Since gross output satisfies $Y^* = C^* + M^*$, dividing by $C^*$ yields

$$\frac{M^*}{C^*} = \frac{s_m (\theta - 1)}{\theta - s_m(\theta - 1)}, \qquad \frac{Y^*}{C^*} = \frac{\theta}{\theta - s_m(\theta - 1)}. \tag{A.1}$$

At $\theta = 4$ and $s_m = 0.70$, Equation (A.1) gives $M^* / C^* = 2.1 / 1.9 \approx 1.1053$ and $Y^* / C^* = 4 / 1.9 \approx 2.1053$. Under benchmark preferences $\gamma = 1, \psi = 0$, Equation (8) implies exact log-linear deviations $l_t - l^* = \frac{\alpha_3 + \alpha_4}{\alpha_5 - \alpha_4}(c_t - c^*)$ and $m_t - m^* = (l_t - l^*) + (c_t - c^*)$, where $\alpha_3 = C^*/Y^*$, $\alpha_4 = M^*/Y^* - s_m$, and $\alpha_5 = 1 - s_m$.

To derive the exact normalized sequence-space Bellman equation (20) for a deterministic aggregate primary-factor cost-wedge transition $\{\tau_t\}_{t=0}^{H-1}$ under $\gamma = 1, \psi = 0$, divide the firm's recursive value function $V_t(a_t, \tilde{p}_t^-)$ by aggregate real output $C_t$ and define $\tilde{V}_t \equiv V_t / C_t$:

$$\tilde{V}_t(a_t, \tilde{p}_t^-) = \max_{d_t \in \{0,1\}, \, \tilde{p}_t} \left\{ \frac{Y_t}{C_t} \left[e^{(1-\theta)\tilde{p}_t} - mc_t(a_t, c_t; \tau_t) e^{-\theta \tilde{p}_t}\right] - \frac{\Psi(c_t)}{C_t} d_t + \mathbb{E}_a\!\left[ D_{t,t+1}^R \frac{C_{t+1}}{C_t} \tilde{V}_{t+1}(a_{t+1}, \tilde{p}_t - \pi_{t+1}) \right] \right\}. \tag{A.2}$$

Four simplifications hold identically under $\gamma = 1$ and $\psi = 0$. First, $D_{t,t+1}^R (C_{t+1}/C_t) = \beta (C_t / C_{t+1})(C_{t+1}/C_t) = \beta$. Second, the normalized menu cost $\Psi(c_t)/C_t = \psi_{\text{rev}} Y^* (C_t / C^*) / C_t = \psi_{\text{rev}} (Y^* / C^*)$ is constant. Third, from Equation (5), $mc_t(a_t, c_t; \tau_t) = \kappa \omega^{1-s_m} \exp((1-s_m)(c_t + \tau_t) - a_t)$ depends solely on effective real output $c_t^{\text{eff}} = c_t + \tau_t$. Fourth, cost-minimization input ratios satisfy $M_t / C_t = (M^* / C^*) \exp(m_t - m^* - (c_t - c^*))$ as an exact function of $c_t^{\text{eff}}$. Equation (20) therefore eliminates all $Y_t / C_t$ and stochastic-discount-factor approximation errors along arbitrary large transitions.

### A.2 Ablation Audit of the Nakamura and Steinsson (2010, 2021 Erratum) Replication Code

Table A.1 records our step-by-step ablation of the three code artifacts identified in the official 2021 erratum MATLAB code for the single-sector median benchmark ($s_m = 0.70$).

**Table A.1: Step-by-Step Ablation of Official NS (2010, 2021) MATLAB Code Artifacts (Single-Sector Median, $s_m = 0.70$)**

| Ablation Step | Code Modification Applied | Monthly Freq. | Mean $|\Delta p|$ | $V_{\text{Sim}} \times 10^4$ | $V_Q \times 10^4$ | Shift vs. Verbatim |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Step 0 (Verbatim) | Official 2021 erratum MATLAB logic verbatim | 8.78% | 8.47% | 0.6649 | 0.5895 | 0.00% |
| Step 1 | Remove extra $\beta$ factor in `VFIterationGEBasic.m` L104–105 | 8.80% | 8.46% | 0.6598 | 0.5895 | $-0.77\%$ |
| Step 2 | Step 1 + fix `CalculateGradInd.m` L22 SDF index `G(i)` $\to$ `G(j)` | 8.80% | 8.46% | 0.6612 | 0.5933 | $-0.56\%$ |
| Step 3 (Exact Econ) | Step 2 + fix `exp(rad+m)` $\to$ `exp(rad)+exp(m)` ($Y_t = C_t + M_t$) | 8.75% | 8.46% | 0.6640 | 0.5896 | $-0.14\%$ |

*Notes:* In MATLAB R2024a, applying all three corrections simultaneously moves single-sector median $s_m = 0.70$ from `0.6532` to `0.6513` ($-0.29\%$) and leaves 14-sector $s_m = 0.70$ at `0.6854` (`+0.00%`), while restoring the true steady-state menu cost share of gross revenue from the apparent `0.00735` to `1.99%`.

### A.3 GE-v4 Grid-Refinement Convergence and Large-Panel Verification

Table A.2 reports our Round 3 super-fine grid convergence audit (increasing grid density 3.23$\times$, from `21×51×31×201` to `31×65×41×261`, or 21.56 million states) alongside our 20,000-firm panel cross-check over 600 months.

**Table A.2: GE-v4 Super-Fine Grid Convergence and 20,000-Firm Panel Verification**

| Metric | `re_rho099` Std (`21×51×31×201`) | `re_rho099` Fine (`31×65×41×261`) | Diff (Fine $-$ Std) | `cog_mq085` Std | `cog_mq085` Fine | Diff (Fine $-$ Std) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Young monthly frequency (%) | 8.700 | 8.620 | $-0.080$ | 8.698 | 8.617 | $-0.081$ |
| Actual $V(C) \times 10^4$ | 0.5828 | 0.5909 | $+0.0081$ ($+1.39\%$) | 0.7245 | 0.7227 | $-0.0018$ ($-0.25\%$) |
| Den Haan $R_\pi^2$ / $R_c^2$ | 0.9991 / 0.9982 | 0.9992 / 0.9984 | $+0.0001 / +0.0002$ | 0.9991 / 0.9984 | 0.9992 / 0.9985 | $+0.0001 / +0.0002$ |
| Monetary CIR 36m / 180m | 1.4535 / 0.9391 | 1.4468 / 0.9360 | $-0.0068 / -0.0030$ | 2.0832 / 1.6083 | 2.1288 / 1.6709 | $+0.0455 / +0.0626$ |
| MIT $+10\%$ $h_0$ pass-through (%) | 62.83 | 63.09 | $+0.27$ pp | 58.01 | 58.16 | $+0.14$ pp |
| 6pp disinflation `SR60` | 0.3146 | 0.3190 | $+0.0044$ | 0.2688 | 0.2688 | $+0.0000$ |
| Endogenous GE CG $k=3$ | $+0.0102$ | $-0.0174$ | $-0.0277$ | $+0.4665$ | $+0.4616$ | $-0.0049$ |

*Large-panel verification (`re_rho099`, $N = 20{,}000$ firms, $T = 600$ months):* Panel frequency `8.964%` versus Young `8.995%`; $V(C) \times 10^4$ `0.5900` versus `0.5796`; period-by-period correlation $r_c = 0.9977$ (output) and $r_\pi = 0.9968$ (inflation); monthly RMSE `0.0259%` (inflation) and `0.0526%` (output).

---

## Appendix B: Verbatim SNPP Prompt Templates

Below we reproduce the frozen verbatim English SNPP prompt templates (v4.1, reflecting the two minor clarity refinements noted in Section 6.4: "roughly 30%" for one-month cost fade and "do not carry over into future months" for transitory inflation swings).

### B.1 System Prompt (Regular Manager Baseline)

```text
You are simulating the monthly pricing decisions of a typical US business owner and general manager in real time. At the start of each month, your finance and sales team sends you a brief update on where our price, costs, and the broader market stand, and you make the call on whether to hold our price or pay a fixed fee to change it. Your decisions should reflect how this typical US business manager would actually think about prices, costs, customers, and inflation in practice, given the business setup below. Do not try to reproduce a named empirical result. You are a human being with all the cognitive biases and heuristics that come with it.

All dollar figures are in today's 2024 dollars, measured against what competitors are charging on average this month ($100.00). The customer demand, costs, price-change fee, and market conditions below make up the entire setup of our business, and none of these rules change unless your team flags an explicit update.

# Sales and customer demand

In a typical month, we sell about 1,000 units at $100.00 each ($100,000 in monthly sales), at a unit cost of $75.00, leaving $25,000 in monthly operating profit.

Our customers compare prices closely and switch between us and competitors when we are cheaper or pricier than the $100.00 market average. Based on what sales sees in a normal month, our monthly volume at different price points runs roughly as follows:
- $80 (20% under competitors): about 2,440 units
- $85 (15% under competitors): about 1,920 units
- $90 (10% under competitors): about 1,520 units
- $95 (5% under competitors): about 1,230 units
- $100 (right at market average): about 1,000 units
- $105 (5% over competitors): about 820 units
- $110 (10% over competitors): about 680 units
- $115 (15% over competitors): about 570 units
- $120 (20% over competitors): about 480 units

Our volume also moves up and down with how busy the overall market is. If overall customer spending across the market is 2% busier than normal, we sell about 2% more units at whatever price we set; if it is 2% slower, we sell about 2% fewer.

# Our cost structure

In normal times, it costs us $75.00 to make and deliver each unit. Two things move our unit cost:

1. Vendor bills and payroll across the market. Roughly 70% of our unit cost goes to materials, parts, and services from outside vendors, so when prices across the market go up, our vendor bills rise at pretty much the same pace. The other 30% is payroll: when overall business across the market is stronger than normal, wages move up in step with it, and when business slows down, wages ease in step.

2. Day-to-day ups and downs at our own shop. Every month brings random surprises in our own operations and vendor quotes that only hit us, just as likely to bump our unit cost up as down. About two-thirds of those monthly surprises are smaller than 4%, and 19 out of 20 are smaller than 8%. When our own cost runs unusually high or low, it does not vanish overnight, and it does not stick forever either: roughly 30% wears off by the next month, about two-thirds is gone after three months, and after six months we are mostly back near $75.00. Overall, in about two out of three months, our own cost sits within 6% of normal.

# What it takes to change our price

Unless you sign off on a price change, our list price stays at the same dollar figure from month to month.
- Holding our current price costs $0.
- Changing our price by any amount (up or down, small or large) carries a one-time rollout cost of $2,133 that month to reprint catalogs, update billing and sales quotes, notify accounts, and cover management time.
- Because competitors' prices tend to creep up with general inflation, leaving our dollar price untouched gradually puts us below the market. For example, if market prices climb 0.3% in a month and we hold at $100.00, we start the next month effectively 0.3% cheaper than competitors.

# General price trends in the market

Over the long haul, market prices and total customer spending rise by about 3.4% a year on average (roughly 0.3% a month).
- Single-month numbers are choppy. Any one month's headline price or spending report commonly swings about 0.6 percentage points higher or lower than where prices are actually headed (roughly two out of three months land within +/-0.6 points, and 19 out of 20 within +/-1.2 points). Those single-month jumps are temporary and do not carry over into future months.
- The real underlying trend moves slowly and can stay hot or cool for years at a time. Over a full year, that underlying annual pace shifts by less than 1.3 percentage points about two-thirds of the time, and by less than 2.5 points about 19 times out of 20. Looking across decades, it stays between roughly 0.6% and 6.1% about two-thirds of the time.
- Neither you nor your team ever sees the underlying trend directly. All we have each month are the latest monthly market reports and any heads-up on upcoming changes.

# Your monthly pricing call

We plan to run this business for the long haul, and you review our pricing every single month. Nothing locks our price in for a year, so you can always hold steady now and adjust in any future month if conditions call for it.

Each month, you decide whether to hold our current dollar price or set a new dollar price for the month.
- Holding our current price ("adjust_price": 0) keeps the exact same list price and costs $0.
- Changing our price ("adjust_price": 1) lets you set any new dollar price you think makes sense, and incurs the one-time $2,133 rollout cost this month.
```

### B.2 User Prompt Examples (Mode A Conditional Pricing and Mode B Joint Forecast-Pricing)

```text
[Mode A: Conditional Pricing Brief (SPP v4.1 Version B, Neutral Inline Outlook, Zero Spotlight Header)]

Monthly pricing brief from finance and sales:

Here is where we stand heading into this month:
- Our current list price is $95.12. Competitors are averaging $100.00, so we are sitting about 4.9% under the market.
- Overall customer traffic and spending across the market look right around normal (+0.0%).
- Our unit cost came in at $75.00 this month, right in line with our usual $75.00.
- At our current $95.12 list price, sales projects roughly 1,221 units this month, leaving about $24,567 in monthly gross operating profit before any rollout cost.
- Holding our price at $95.12 costs $0. Changing to any new price costs the usual $2,133 to roll out this month.

Inflation outlook to plan on for this decision: Assume overall market prices will rise by 10.0% over the next 12 months (about 0.83% a month).

Upcoming developments on our radar: None.

What is your call for this month? Do we hold at $95.12 or set a new dollar price? Reply with ONLY the JSON object {"adjust_price": ..., "new_price_usd": ...}.
```

```text
[Mode B: Joint Forecast and Monthly Pricing Brief]

Monthly pricing brief from finance and sales:

Here is where we stand heading into this month:
- Our current list price is $100.00, right in line with the $100.00 market average (+0.0%).
- Overall customer traffic and spending across the market look right around normal (+0.0%).
- Our unit cost came in at $75.00 this month, right in line with our usual $75.00.
- At our current $100.00 list price, sales projects roughly 1,000 units this month, leaving about $25,000 in monthly gross operating profit before any rollout cost.
- Holding our price at $100.00 costs $0. Changing to any new price costs the usual $2,133 to roll out this month.

Latest monthly market numbers (oldest to most recent):
  - 6 months ago: market prices +0.28% (annual pace +3.4%)
  - 5 months ago: market prices +0.28% (annual pace +3.4%)
  - 4 months ago: market prices +0.28% (annual pace +3.4%)
  - 3 months ago: market prices +0.28% (annual pace +3.4%)
  - 2 months ago: market prices +0.88% (annual pace +10.6%)
  - Last month: market prices +0.88% (annual pace +10.6%)

Upcoming developments on our radar: None.

Before we lock in this month's price list, we need two calls from you:
1. Your outlook on how much overall market prices will rise over the next 12 months (both a single best estimate and your rough percentage odds across the 7 brackets).
2. Whether we hold at $100.00 or set a new dollar price this month.

Reply with ONLY the JSON object.
```
