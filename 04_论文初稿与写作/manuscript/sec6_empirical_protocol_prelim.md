## 6 Empirical Evaluation Protocol, Preliminary Single-Family Evidence, and Cross-Family Roadmap

This section defines the standardized out-of-sample testing battery applied to AI price-setters inside our fixed general equilibrium economy (Section 6.1), presents four-factor methodological causal ablations validating the SNPP measurement protocol (Section 6.2), reports completed preliminary single-family evidence alongside transparent disclosure of three empirical boundaries (Section 6.3), and sets out the pre-specified multi-family evaluation template awaiting cross-vendor completion (Section 6.4).

### 6.1 Out-of-Sample Testing Battery

Every AI price-setter economy, whether an uncalibrated single-persona panel, a calibrated two-type CES mixture, or a cross-family multi-vendor ensemble, is evaluated strictly out of sample on the identical five domains solved for our pure-theory benchmarks in Section 5:

1. **Untargeted steady-state micro pricing distribution.** Conditioning on at most the single steady-state monthly adjustment frequency (8.70%), we evaluate untargeted mean absolute price changes $|\Delta p|$, the share of price increases, and the kurtosis of price changes against U.S. and European micro data (Nakamura and Steinsson, 2008; Cavallo, Lippi, and Miyahara, 2024).
2. **Macroeconomic monetary non-neutrality.** Under exact CES market clearing $\Phi_t(P_t) = 0$ with $s_m = 0.70$, we measure impact output responses, 12-, 36-, and 60-month cumulative real output multipliers (CIR), negative overshoot tails, and real output half-lives after a $+1\sigma_\eta$ nominal demand shock, validating grid-based Young clearing against live 12-month online multi-agent rollouts with memory. Each uncalibrated AI economy is benchmarked directly against a frequency-matched RE economy to strip out mechanical frequency differences.
3. **Inflation expectations and information interventions.** In Model D, we estimate pooled and firm-fixed-effects individual updating slopes ($\beta_{\text{ind,FE}}$), consensus slopes ($\beta_{\text{CG}}$), randomized public-signal updating weights (CGK RCT), and C1 sequential-shock sensitivity comparing a single $+0.6\text{ pp}$ inflation surprise against three consecutive surprises.
4. **Asymmetric cost pass-through and pre-announced cost shocks.** We measure general equilibrium upward-versus-downward impact pass-through ratios for $\pm 5\%$ and $\pm 10\%$ common cost wedges alongside pure partial-equilibrium firm-specific cost shocks (separating $\Omega$-type GE amplification from micro pricing curvature), plus C2 three-month cumulative pre-shock excess inflation ahead of a pre-announced permanent $+10\%$ cost increase.
5. **General equilibrium policy counterfactuals and robustness.** We evaluate unannounced 6 percentage-point cold-turkey versus 12-month gradual disinflations, phased versus lump-sum cost shocks, `$83.40` numeraire scale invariance, and paraphrasing/reordering invariance audits.

### 6.2 Methodological Causal Ablations Validating SNPP

Before running full general equilibrium grids, we conducted a systematic four-factor causal ablation suite (using DeepSeek-V4-Pro with 100% lossless chain-of-thought archiving) to verify that each SNPP principle prevents measurable econometric distortion rather than merely altering surface style. Table 7 summarizes the verified ablation results.

**Table 7: Causal Methodological Ablations Validating the SNPP Protocol**

| Ablation Factor | Control / Naive Design | SNPP-Compliant Design | Measured Impact |
| :--- | :--- | :--- | :--- |
| 1. Action-space discretization (Pure RE) | Coarse 5-pt / uneven 11-pt `%` menu | Continuous dollar quotes ($K \ge 15$ limit) | Coarse 5-pt inflates RE $\text{CIR}_{36\text{m}}$ by **`+67.9%`**; uneven 11-pt inflates by **`+41.7%`**. |
| 2. Action-space psychology (LLM) | Discrete `%` menu / discrete `$` menu | Free continuous dollar quote | Median thinking tokens drop from **`5,076`** (`%` menu) and **`2,500`** (`$` menu) to **`937–1,242`**, eliminating `%`-matching heuristics. |
| 3. Gricean spotlight header (LLM, paired $n=28$) | Two `# Special condition` header lines | Plain inline inflation outlook line | High-inflation adjustment rate drops **`71.4%` $\to$ `25.0%`**; 36m monetary CIR flips by **`+21.6` points** (**`-15.060` $\to$ `+6.554`**). |
| 4. Effective reasoning budget (LLM) | `HIGH` reasoning (16.9k–28.9k tok) | Effort-aligned `LOW` (937–1,242 tok) | `HIGH` induces deterministic Bellman hand-solving (`bellman = 1/12` even in `v2-clean`, 71$\times$ token variance); `LOW` matches Gemini `MEDIUM` (`842` tok) with **`bellman = 0/3,591`**. |
| 5. Numeraire scale audit ($n=24$) | Round \$100.00 competitor average | Proportional 0.834$\times$ (\$83.40 average) | Under normal costs, **52.9%** of resets hit exact \$83.40 (\$5-multiples fall **85.7% $\to$ 5.9%**), confirming real competitor anchoring; high-cost cells previously stuck below \$100 reset cleanly to \$94.00–\$94.03 once $p^* < \$100$. |

Two lessons from Table 7 apply broadly to structural macroeconomics with AI agents. First, prompt pragmatics are first-order macroeconomic determinants: adding two visually salient `# Special condition` headers acts as a Gricean experimenter-demand spotlight (echoing Gui and Toubia, 2025) that triples high-inflation repricing propensity and flips the sign of aggregate monetary impulse responses by over 21 percentage points. Second, excessive reasoning compute backfires in a dynamic menu-cost setting, in sharp contrast to financial return prediction where test-time reasoning improves Sharpe ratios (He et al., 2026). Chain-of-thought transcripts show `HIGH`-effort models writing down deterministic present-value equations while omitting the stochastic waiting-option value of idiosyncratic shocks ($\sigma_\varepsilon = 4.15\%$). Effort-aligned `LOW` reasoning under SNPP eliminates solver mentions completely (`0 / 3,591` calls) and aligns effective compute across model families.

### 6.3 Preliminary Single-Family Evidence and Honest Structural Boundaries

As a proof-of-concept before multi-vendor completion, we executed the full SNPP `v2-clean` general equilibrium stack on a single frontier model family, DeepSeek-V4-Pro (`LOW` reasoning, 3,603 lossless calls across 20 archived caches, 100% valid JSON and non-empty reasoning traces, total API cost \$18.71). Following Section 4.3, we elicited both the *regular* manager policy surface (802 grid draws, zero tail truncation, uncalibrated monthly frequency `4.40%`) and the *proactive* manager policy surface (641 grid draws, uncalibrated monthly frequency `17.23%`), and solved the exact two-type heterogeneous CES general equilibrium mixture. Matching Nakamura and Steinsson's (2010) 8.70% steady-state monthly frequency pins down a single proactive population share of $\lambda_{\text{proactive}} = 0.3662$ (with zero additional parameters fitted to any dynamic moment). Table 8 compares the uncalibrated regular manager, the calibrated two-type mixture ($\lambda = 0.3662$), a zero-calibration literal top-quartile split ($\lambda = 0.25$), and frequency-matched rational expectations benchmarks.

**Table 8: Preliminary Single-Family SNPP Evidence (DeepSeek-V4-Pro `LOW`) versus Frequency-Matched RE**

| Evaluation Metric | RE Freq-Matched (8.70% / 4.43%) | Regular AI (`lam=0`) | Calibrated 2-Type Mixture (`lam=0.3662`) | Literal 75/25 Mixture (`lam=0.25`) |
| :--- | :---: | :---: | :---: | :---: |
| **Untargeted Micro Steady State** | | | | |
| Monthly price-change frequency (%) | 8.70% / 4.43% | 4.40% | **8.70%** *(targeted)* | 7.32% |
| Mean absolute price change $|\Delta p|$ (%) | 8.78% / 9.29% | 7.06% | **7.18%** | 7.22% |
| Share of price increases (%) | 67.6% / 75.7% | 88.5% | **69.0%** | 72.0% |
| Price-change kurtosis | 1.32 / 1.29 | 1.40 | **1.78** | 1.70 |
| **Monetary Non-Neutrality ($+1\sigma_\eta$ Shock)** | | | | |
| Impact real output response $h_0$ (%) | 76.1% / 86.8% | 89.3% | **85.0%** | 86.4% |
| 12-month cumulative multiplier ($\text{CIR}_{12\text{m}}$) | +2.643 / +4.923 | +6.278 | **+5.222** | +5.559 |
| 36-month cumulative multiplier ($\text{CIR}_{36\text{m}}$) | +1.538 / +2.605 | **+6.554** *(online 12m: +5.312)* | **+4.619** (3.00$\times$ RE) | **+5.171** |
| 60-month cumulative multiplier ($\text{CIR}_{60\text{m}}$) | +1.071 / +1.644 | +6.530 | **+4.334** | +4.951 |
| Real output half-life (months) | 2.51m / 4.78m | 6.49m *(online: 6.05m)* | **5.16m** | 5.58m |
| **Cost Pass-Through and Micro Expectations** | | | | |
| Common cost GE $h_0$ asymmetry ($\pm 5\%$ / $\pm 10\%$) | 1.14$\times$ / 1.34$\times$ | 2.976$\times$ / 9.086$\times$ | **2.174$\times$ / 4.927$\times$** | N/A |
| Direct endogenous $\pm 10\%$ PE $\to$ GE asymmetry | 1.34$\times$ | **1.902$\times$ $\to$ 2.769$\times$** | N/A | N/A |
| Model D 64Q individual slope $\beta_{\text{ind,FE}}$ ($t$-stat) | $-0.008$ ($0$) | **$-0.593$** ($t = -5.36$, DK4 SE $0.111$) | N/A | N/A |
| Model D 64Q consensus slope $\beta_{\text{CG}}$ | +0.601 | **$-0.867$** *(homogeneous boundary)* | N/A | N/A |
| C1 sequential shock ratio (1m $\to$ up-run vs. RE) | 1.00$\times$ $\to$ 1.00$\times$ | **0.26$\times$ $\to$ 1.59$\times$** *(down-run 0.40$\times$)* | N/A | N/A |
| CGK public CPI information weight | 0.56–1.00 | **0.550** *(emp. range 0.35–0.77)* | N/A | N/A |
| C2 pre-announced $+10\%$ 3m excess inflation (pp) | +1.546 (+1.570 grid) | **+3.464 pp** *(front-running boundary)* | N/A | N/A |

*Notes:* The frequency-matched 8.70% RE 36-month monetary CIR (`+1.538`) uses the identical discrete-grid clearing simulator applied to the AI policy surface (closely tracking GE-v4 continuous `+1.454`, whose 12-month cumulative multiplier is `+2.643` and impact response is `76.1%`). For the uncalibrated regular AI (`4.40%`), frequency-matched RE (`4.43%`) yields $\text{CIR}_{36\text{m}} = +2.605$, so regular AI (`+6.554`) exceeds frequency-matched RE by 2.52$\times$. Online 12-month memory rollout for regular AI yields `+5.312` with half-life `6.05` months, closely validating the grid policy engine.

**Key positive findings in the preliminary single-family benchmark.** Four untargeted results break past the parametric trade-off frontier of Section 5.3. First, holding the 8.70% adjustment frequency fixed via $\lambda = 0.3662$, the two-type AI mixture yields an untargeted 36-month monetary multiplier of **`+4.619`** (3.00$\times$ frequency-matched RE, half-life `5.16` months, zero negative overshoot). It also lifts price-change kurtosis to `1.78` (versus RE `1.32`) while maintaining a realistic 69.0% share of price increases (versus RE `67.6%`). Two microeconomic channels drive this 3.00$\times$ amplification. Higher kurtosis reflects smoother adjustment hazards that weaken the Golosov-Lucas selection effect (Alvarez, Le Bihan, and Lippi, 2016). Muted expectation revisions on isolated single-month blips (`0.26×` RE) prevent the mistaken trend-inflation overshoot that produces the `-1.756` negative output tail in rational Model C.

Second, under exact $1 - s_m = 0.30$ roundabout cost linkages, grid-cleared general equilibrium common-cost asymmetry reaches **`2.174×`** at $\pm 5\%$ and **`4.927×`** at $\pm 10\%$. To confirm this gap is not an artifact of grid interpolation versus the sequence-space MIT solver in Table 4, we also run a direct endogenous Mode B clearing experiment with an explicit $\tau = 0$ control arm. On a permanent $\pm 10\%$ common cost shock, endogenous general equilibrium feedback still amplifies partial-equilibrium asymmetry from `1.902×` to **`2.769×`** (`25.97%` upward versus `9.38%` downward impact pass-through), more than double RE's `1.34×` exact MIT ceiling. Third, in Model D (64 pooled quarters), the same AI manager produces statistically significant individual overreaction ($\beta_{\text{ind,FE}} = -0.593, t = -5.36$) and an empirical CGK public-signal weight of `0.550`. Fourth, in our C1 sequential-shock test, AI managers respond conservatively to isolated single-month blips (`0.26×` RE) and become sharply vigilant on consecutive upward runs (`1.59×` RE; downward runs `0.40×`). This pattern matches the state-dependent attention shift in Coibion and Gorodnichenko (2015) and reverses the counterfactual decline of linear diagnostic extrapolation.

**Transparent disclosure of three single-family boundaries.** Rigorous auditing also reveals three clear divergences that must be reported honestly rather than smoothed away:
1. *Negative consensus updating under homogeneous attention ($\beta_{\text{CG}} = -0.867$).* Because all simulated firms inside a single-family, single-persona panel share identical attention rules and low cross-agent dispersion, idiosyncratic signal noise does not generate the cross-sectional information stickiness needed for positive consensus rigidity ($\beta_{\text{CG}} > 0$). This directly corroborates Nagel, Tseng, and Xiu's (2026) finding on within-group variance compression and motivates introducing genuine cross-family and heterogeneous-attention ensembles.
2. *Defensive front-running on pre-announced cost shocks (C2 `+3.464 pp`).* Rather than exhibiting Gabaix-style cognitive myopia (`+1.266 pp`), DeepSeek-V4-Pro managers react defensively to a pre-announced permanent `+10%` cost increase three months ahead, raising prices more aggressively than rational expectations (`+1.546 pp`).
3. *High-inflation mixture drift and narrow-band symmetry.* While the regular manager alone achieves near-superneutrality in 6 pp disinflations (`pre_gap = +0.28 pp`, gradual `SR60 = 0.299` versus cold turkey `0.265`), the aggressive high-inflation repricing of proactive managers introduces a `-2.95 pp` pre-disinflation output gap in the calibrated mixture (`SR60` ratio `1.422×`). Likewise, pure firm-specific $\pm 5\%$ partial-equilibrium shocks inside the wide inaction band remain nearly symmetric (`1.016×` to `1.212×`).

### 6.4 Multi-Family Empirical Evaluation Template (Pending Cross-Vendor Runs)

Relying on any single LLM vendor risks conflating general managerial heuristics with model-specific post-training artifacts. Our final empirical architecture therefore freezes the verbatim SNPP prompt (with two minor v4.1 wording clarifications from audit, namely "roughly 30%" and "do not carry over") and deploys it across at least three independent frontier model families (DeepSeek, Gemini, and GPT or Claude). Averaging across vendors yields an equal-weighted cross-family general equilibrium ensemble parallel to Coppola and Schaab (2026). Table 9 records the pre-specified multi-family results template, with all non-DeepSeek cells explicitly marked open pending execution.

**Table 9: Pre-Specified Cross-Model-Family General Equilibrium Evaluation Template**

| Core Dimension and Metric | Freq.-Matched RE | Model Family A (DeepSeek-V4-Pro) | Model Family B (Gemini 4 Carbon) | Model Family C (GPT / Claude) | Cross-Family GE Ensemble |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Steady-State Micro Distribution** | | | | | |
| Monthly price-change frequency (%) | 8.70% | 8.70% *(2-type $\lambda=0.3662$)* | *[Pending]* | *[Pending]* | *[Pending]* |
| Mean $|\Delta p|$ (%) / Share up (%) | 8.78% / 67.6% | 7.18% / 69.0% | *[Pending]* | *[Pending]* | *[Pending]* |
| Price-change kurtosis | 1.32 | 1.78 | *[Pending]* | *[Pending]* | *[Pending]* |
| **2. Monetary Non-Neutrality ($+1\sigma_\eta$)** | | | | | |
| 36-month cumulative CIR | +1.538 | +4.619 | *[Pending]* | *[Pending]* | *[Pending]* |
| 60-month cumulative CIR / Half-life | +1.071 / 2.51m | +4.334 / 5.16m | *[Pending]* | *[Pending]* | *[Pending]* |
| **3. Inflation Expectations (Model D & C1)** | | | | | |
| Consensus slope $\beta_{\text{CG}}$ / Individual $\beta_{\text{ind,FE}}$ | +0.601 / $-0.008$ | $-0.867$ / $-0.593$ | *[Pending]* | *[Pending]* | *[Pending]* |
| CGK RCT weight / C1 surge (1m $\to$ 3m) | 0.56–1.00 / 1.00$\times$ | 0.550 / 0.26$\times\to$1.59$\times$ | *[Pending]* | *[Pending]* | *[Pending]* |
| **4. Asymmetry, C2, and Policy** | | | | | |
| GE cost $h_0$ asymmetry ($\pm 5\%$ / $\pm 10\%$) | 1.14$\times$ / 1.34$\times$ | 2.17$\times$ / 4.93$\times$ | *[Pending]* | *[Pending]* | *[Pending]* |
| C2 pre-announced 3m excess inflation (pp) | +1.546 | +3.464 *(regular)* | *[Pending]* | *[Pending]* | *[Pending]* |
| 6pp disinflation gradual / cold `SR60` ratio | 0.880$\times$ | 1.422$\times$ *(mix)* / 1.13$\times$ *(reg)* | *[Pending]* | *[Pending]* | *[Pending]* |
| **5. Robustness Audits** | | | | | |
| `$83.40` numeraire & phrasing-permutation audit | Exact invariance | Completed (left-digit identified) | *[Pending]* | *[Pending]* | *[Pending]* |
