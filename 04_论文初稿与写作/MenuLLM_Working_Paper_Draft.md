# Menu Costs, Inflation Expectations, and AI Price-Setters

**Working Paper Draft (Preliminary Version)**  
**December 2026**

## Abstract

How firms distinguish persistent inflation trends from transitory noise while facing fixed costs of price adjustment shapes monetary transmission, asymmetric cost pass-through, and disinflation policy. We build strictly on the roundabout-production general equilibrium menu cost framework of Nakamura and Steinsson (2010, with the 2021 erratum). We first replicate their single-sector and 14-sector benchmarks to four decimal places, document and correct three replication-code artifacts, and extend their single-sector median model with a persistent-transitory nominal aggregate demand decomposition.

Within this fixed physical environment, we solve five calibrated general equilibrium benchmarks: rational expectations, diagnostic expectations at monthly and quarterly reference lags, cognitive discounting, and two hybrid combinations. Comparing these models reveals a sharp parametric trade-off frontier. Diagnostic expectations match individual forecast overreaction ($\beta_{\text{ind,FE}} = -0.198$ to $-0.318$, endogenous GE slope $-0.172$), yet they compress 36-month monetary non-neutrality below the rational benchmark (`1.371` versus `1.454`). Cognitive discounting amplifies 36-month monetary non-neutrality by 43.3% (`2.083`, with 34.0% coming from general equilibrium perceived-law feedback) and cuts pre-announced cost front-running by 18.1%. Yet it reverses individual forecast regressions into strong underreaction (`+0.343`, endogenous GE `+0.467`). Hybrid models either cancel individual overreaction or stay capped by constant-elasticity-of-substitution profit curvature on asymmetric cost pass-through (`1.16×` for $\pm 5\%$ and `1.40×` for $\pm 10\%$ exact sequence-space transitions). We also reconcile linear trend de-anchoring with Nakamura and Steinsson's (2010) high non-neutrality using a calibrated two-state Markov regime-switching benchmark. In that model, the 36-month multiplier falls by 49.1% (from `3.839` to `1.954`) as beliefs shift from anchored to uncertain states.

To avoid ad hoc behavioral parameter accumulation, we extend the structural replacement paradigm of Coppola and Schaab (2026) from partial-equilibrium household consumption to general-equilibrium firm price-setting. We replace only the Bellman-Kalman decision operator with frozen pre-trained large language models governed by our Structured Prompting Protocol (SPP v4.1, validated by causal ablations showing that removing Gricean framing cues reverses 36-month monetary impulse responses by `+21.6` points). Across two independent frontier families (DeepSeek-V4-Pro and Gemini-4-Carbon, 2,354 lossless Track 1 records with zero truncations on a symmetric 172-cell mid-density state grid plus 5-rep dynamic probes) and an equal-weighted 50/50 four-type cross-family CES ensemble calibrated solely to the 8.70% monthly frequency, four structural mechanisms converge. First, both families combine super-unitary Werning expectation pass-through (`2.33` and `1.72`, ensemble `2.03`, versus `0.65` to `0.80` in pure theory) with threshold C1 attention switching (`0.19` to `1.75` and `0.92` to `4.11`, reversing diagnostic expectations' counterfactual decline). A three-layer expectation decomposition shows that attention inertia shields small shocks (`+2.67` and `+1.27`, ensemble `+1.82`), whereas grafting linear Kalman updating (`-3.40` and `+0.69`) or hitting `+5%` shocks (`+0.20` and `-10.78`, ensemble `-4.97`) triggers rapid de-anchoring. Second, at 10% annual inflation, both families and the ensemble break pure-theory ceilings on frequency surges (`1.88×`, `1.57×`, and `1.74×` versus `1.34×`) and Phillips curve steepening (`1.29×`, `1.47×`, and `1.37×` versus `1.14×` to `1.21×`), while matching the 8.5% U.S. mean absolute price change (`8.58%`, `8.43%`, and `8.47%`). Third, pre-announced cost front-running inside the inaction band drops below rational expectations (`+1.16` and `0.00` percentage points, ensemble `+0.58`). Fourth, explicit hawkish central bank communication immediately cuts inflation expectations by `1.48` to `3.34` percentage points and yields `+0.50` to `+0.97` percentage-point-years of cumulative output gain (cutting the 60-month sacrifice ratio by `22.2%` to `37.5%`), whereas ambiguous prose fails. We also document genuine cross-family divergence in price-change kurtosis (`2.08` versus `1.36`, benchmarked against matched two-sector RE) and common-cost asymmetry (`2.00×` versus `1.37×`). Finally, a symmetric 656-call Track 2 micro private-signal appendix reproduces significant individual forecast overreaction ($\beta_{\text{ind,FE}} = -0.496, p < 0.001$) and empirical public-information updating weights (`0.49` to `0.52`), while documenting that synchronous full-attention panels alone do not generate strongly positive consensus rigidity ($\beta_{\text{CG}} = -0.104$).

**JEL Classification:** E31, E32, E52, E71, C63, C45  
**Keywords:** Menu costs; monetary non-neutrality; inflation expectations; behavioral macroeconomics; general equilibrium; large language models; AI agents

---

## 1 Introduction

A central question in macroeconomics is how nominal demand shifts and aggregate cost shocks transmit into real economic activity through firms' pricing decisions. Golosov and Lucas (2007) showed that large idiosyncratic productivity shocks create a powerful selection effect in simple single-sector menu cost models, making money nearly neutral. The benchmark general equilibrium response to this puzzle is Nakamura and Steinsson (2010, with the 2021 erratum). Combining cross-sector heterogeneity in price-change frequencies with a 70% roundabout intermediate-input share (Basu, 1995), they show that $\Omega$-type strategic complementarity triples monetary non-neutrality without reducing the large 8.5% median size of micro price changes. Together with sectoral heterogeneity, their 14-sector economy accounts for roughly one-quarter of U.S. business-cycle output variance. A tractable single-sector model calibrated to the median monthly adjustment frequency of 8.7% captures 95.3% of that 14-sector non-neutrality.

The Nakamura and Steinsson (2010) benchmark solves the selection puzzle under three idealized assumptions. Nominal aggregate demand growth is i.i.d. around a known constant drift, firms possess full-information rational expectations (FIRE), and managers solve infinite-horizon dynamic programs without cognitive frictions. Once nominal aggregate demand contains a slowly drifting persistent trend alongside transitory monthly noise (Stock and Watson, 2007; Nakamura and Steinsson, 2010, Section IV), firms face a joint problem. Each month, a manager must infer whether recent price movements reflect transitory noise or a persistent inflation shift. The manager must then decide whether paying a fixed adjustment cost is worth resetting a list price that may remain fixed for many months.

Evidence from firm surveys, professional forecasts, and high-frequency retail prices points to three empirical regularities at this intersection that rational menu cost economies struggle to match simultaneously. First, expectation formation departs from FIRE in opposing ways across horizons and aggregation levels. Consensus inflation forecasts underreact while individual forecasts overreact to recent news (Coibion and Gorodnichenko, 2015; Bordalo et al., 2020). Firm managers display wide inattention yet revise sharply upon receiving public inflation signals (Coibion, Gorodnichenko, and Kumar, 2018). Attention intensifies during large shocks, while responses to pre-announced future shocks are attenuated relative to frictionless backward induction (Gabaix, 2020). Second, micro price adjustment exhibits higher kurtosis than pure fixed menu costs generate and marked upward-versus-downward pass-through asymmetry ("rockets and feathers") during cost and tax shocks (Peltzman, 2000; Karadi and Reiff, 2019; Cavallo, Lippi, and Miyahara, 2024; Blanco et al., 2024). Third, monetary policy retains substantial, persistent real effects even when trend inflation is unobserved and firms actively revise inflation beliefs.

This paper examines how firm inflation expectations and state-dependent price setting interact in general equilibrium. We combine two integrated components: an audited theoretical benchmark suite built directly on Nakamura and Steinsson (2010), and a structural replacement framework that embeds frozen large language models (LLMs) as price-setting managers inside that identical general equilibrium economy.

Our first step is purely theoretical and numerical. We verify exact 1:1 consistency with Nakamura and Steinsson (2010, 2021) across single-sector (Model A) and 6- and 14-sector (Model B) economies, matching all eight entries of erratum Table VI to four decimal places in both MATLAB R2024a and Python. Auditing the official replication files reveals three implementation artifacts, including an `exp(rad + m)` product typo for gross output that masks the true steady-state menu cost of 1.99% of revenue per adjustment. Fixing all three bugs leaves the headline 14-sector and single-sector median output variances essentially unchanged. We then elevate the single-sector median economy ($s_m = 0.70$) to a four-dimensional general equilibrium model (**Model C**) with persistent-transitory nominal aggregate demand ($\rho_z = 0.99$, nesting Nakamura and Steinsson, 2010 when $\rho_z = \sigma_u = 0$). Model C is solved with a zero-diffusion non-stochastic Young (2010) Krusell-Smith engine (Den Haan $R_\pi^2 \ge 0.9983$) and exact normalized sequence-space MIT transitions for large cost wedges (Auclert et al., 2021). We pair it with a parameter-matched private-signal micro module (**Model D**) for panel expectation regressions and randomized information interventions.

Solving five calibrated general equilibrium decision rules within this fixed physical environment (each matching the 8.70% monthly adjustment frequency) reveals a sharp behavioral trade-off frontier. Single-parameter diagnostic expectations ($\theta_{\text{diag}} = 0.5$, monthly lag $J = 1$ or quarterly lag $J = 3$) reproduce individual overreaction ($\beta_{\text{ind,FE}} = -0.198$ to $-0.318$ in Model D; $\beta_{\text{CG}}^{\text{GE}} = -0.172, t = -16.07$ in endogenous general equilibrium). However, diagnostic extrapolation compresses 36-month cumulative monetary non-neutrality below rational expectations (`1.371` versus `1.454`) and leaves pre-announced cost front-running unattenuated (`+1.554 pp`). Single-parameter cognitive discounting ($m_q = 0.85$) moves every margin in the opposite direction. It raises 36-month monetary non-neutrality by 43.3% (`2.083`), with a three-layer decomposition attributing 68.3% to direct behavioral pricing and 34.0% to general equilibrium perceived-law feedback, and it cuts pre-announced front-running by 18.1% (`+1.266 pp`). Yet cognitive discounting pushes forecast regressions into strong underreaction (`+0.343` in Model D; `+0.467, t = +15.11` in endogenous GE). Combining both parameters at standard values cancels out individual overreaction (`+0.055`). Even doubling diagnostic overreaction leaves exact sequence-space cost asymmetry capped by CES profit curvature (`1.16×` at $\pm 5\%$ and `1.40×` at $\pm 10\%$), yields counterfactually declining revision ratios across consecutive shocks, and keeps price-change kurtosis near `1.32`.

Our theoretical suite also resolves a striking gap between Nakamura and Steinsson (2010) and persistent-trend rational learning. Adding linear near-random-walk trend learning ($\rho_z = 0.99$) reduces the 36-month rational monetary multiplier from `3.622` (the exact nested NS 2010 benchmark) to `1.454`. Rational Kalman filtering mistakes transitory nominal demand expansions for higher trend inflation, generating a `-1.756` lagged negative output overshoot. An 8.70%-calibrated two-state Markov regime-switching general equilibrium benchmark with exact Hamilton (1989) filtering clarifies this mechanism. Starting from a deeply anchored low-inflation state ($p \approx 0.018$), the 36-month multiplier reaches `3.839` with virtually no negative overshoot, matching Nakamura and Steinsson (2010). Once six months of rising inflation raise regime uncertainty to $p = 0.25$, the identical nominal shock loses 49.1% of its cumulative real effect (`1.954`).

Our second step confronts this parametric trade-off frontier by extending the structural replacement paradigm of Coppola and Schaab (2026) from partial-equilibrium household consumption into general-equilibrium firm price-setting. Moving from partial equilibrium to general equilibrium changes the economic mechanism qualitatively. In a partial-equilibrium consumption model with fixed prices, microeconomic behavioral deviations aggregate linearly across households. In a roundabout menu cost economy with $s_m = 0.70$, micro pricing departures compound nonlinearly through two equilibrium loops. Contemporaneous cost-input complementarity ties 70% of every firm's unit cost to peers' cleared prices $P_t$, amplifying pricing inertia and cost asymmetry. Dynamic inflation histories feed today's cleared aggregate inflation $\pi_t$ directly into every manager's information set tomorrow. Holding the physical economy $\mathcal{E}$ strictly fixed (CES demand, 70% roundabout inputs, idiosyncratic shocks, fixed rollout fees, and period-by-period CES market clearing $\Phi_t(P_t) = 0$), we replace only the firm's Bellman-Kalman operator with the zero-shot forward pass of frozen pre-trained LLMs.

Translating a dynamic program into natural language can easily trigger algebraic solver reversion or experimental framing artifacts. We therefore formalize the **Structured Prompting Protocol (SPP)** as a measurement methodology structured around four core design rules and two execution audits. SPP enforces information equivalence, strips solver-internal objects ($\beta$, utility, static markup formulas, and Kalman gains), replaces coarse percentage menus with continuous dollar list prices, tabularizes nonlinear CES demand, converts econometric jargon into empirical business quantiles, eliminates Gricean spotlight headers, aligns effective reasoning budgets, and pairs the \$100 numeraire with a proportional \$83.40 rescaling audit.

Our architecture directly engages recent econometric critiques of synthetic LLM agents. Every firm state and macroeconomic history in our economy comes from an anonymous, dateless synthetic stochastic process, so pretraining memorization and lookahead propensity (Lopez-Lira, Tang, and Zhu, 2025; Gao, Jiang, and Yan, 2026) equal zero by construction. Because our external solver enforces roundabout supply chains and CES market clearing, we never rely on an LLM to hold an internal macroeconomic world model (Anesti, Hill, and Joseph, 2026; Vafa et al., 2025). Dual-mode prompting (conditional pricing at fixed inflation expectations versus joint forecasting and pricing from monthly histories) separates belief-formation departures from pricing-rule departures.

We report both methodological causal ablations validating the Structured Prompting Protocol (SPP) and completed cross-family general equilibrium results across two independent frontier vendors (DeepSeek-V4-Pro at effort-aligned `LOW` reasoning and Gemini-4-Carbon at `MEDIUM` reasoning, both with `32,768` output-token ceilings, yielding 2,354/2,354 lossless Track 1 records with zero truncations on a symmetric 172-cell mid-density grid plus 5-rep dynamic probes, and 656/656 lossless Track 2 micro records; zero Bellman solver mentions in Gemini and 1 across all 3,010 records). Two methodological findings stand out from our causal ablations. Removing two Gricean `# Special condition` framing lines cuts high-inflation adjustment rates in strict paired cells from 71.4% to 25.0% and flips the 36-month monetary impulse response by `+21.6` points (from `-15.060` to `+6.554`). Scaling the numeraire to \$83.40 confirms genuine competitor-relative price anchoring (52.9% of resets land precisely on \$83.40) while isolating a distinct \$100 left-digit psychological barrier under elevated costs.

Calibrating Coppola and Schaab (2026) two-type CES mixtures solely to Nakamura and Steinsson's (2010) 8.70% steady-state monthly frequency ($\lambda = 0.3908$ for DeepSeek and $\lambda = 0.2842$ for Gemini, yielding `8.716%` without recalibration in a 50/50 four-type cross-family ensemble) reveals a unified mechanism of state-dependent non-neutrality. Both families match U.S. untargeted mean absolute price changes (`8.58%`, `8.43%`, and `8.47%` ensemble versus `8.5%` empirical) and break pure-theory ceilings at 10% trend inflation on both frequency surges (`1.88×`, `1.57×`, and `1.74×` versus `1.34×`) and impact Phillips curve steepening (`1.29×`, `1.47×`, and `1.37×` versus `1.14×` to `1.21×`). Underlying this nonlinearity is a cross-family combination of super-unitary Werning expectation pass-through (`2.33` and `1.72`, ensemble `2.03`, versus `0.65` to `0.80` in pure theory) and threshold C1 attention switching (`0.19` to `1.75` in DeepSeek and `0.92` to `4.11` in Gemini, reversing diagnostic expectations' decline). A three-layer expectation decomposition shows that static pricing bands are highly sticky under frozen expectations (`L1 CIR36 = +4.12`, `+7.85`, and `+5.99`), while grafting mechanical RE-Kalman updating (`L2`) induces sharp expectation overshooting (`-3.40`, `+0.69`, and `-1.41`). Coupling each family with its own noise-filtering C1 rule (`L3`) restores positive non-neutrality on `+0.6%` shocks (`+2.67`, `+1.27`, and `+1.82`) yet triggers immediate de-anchoring on `+5%` shocks (`+0.20`, `-10.78`, and `-4.97`). Pre-announced cost front-running inside the inaction band remains subdued (`+1.16`, `0.00`, and `+0.58` percentage points, below RE `+1.55` percentage points). In natural-language central bank communication, explicit hawkish commitment cuts `m0` expectations by `1.48` to `3.34` percentage points (ensemble `-2.41`) and delivers `+0.50` to `+0.97` percentage-point-years of cumulative output gain (`SR60` cut by `37.5%` and `22.2%`), whereas ambiguous prose yields virtually zero gain.

Equally important, cross-family auditing exposes genuine vendor-level morphological heterogeneity and clear micro-expectation boundaries (Nagel, Tseng, and Xiu, 2026). In Track 1, DeepSeek exhibits substantial within-type hazard smoothing and rocket-and-feather pricing (kurtosis `2.084`, of which `75.8%` lies beyond matched two-sector RE `1.377`, and `±10%` common-cost asymmetry `2.00×`), whereas Gemini behaves closer to a sharp forward-looking Ss price-setter (kurtosis `1.360`, of which `73.7%` reflects mechanical two-sector composition `1.305`, mild `±10%` asymmetry `1.37×`, and physical demand-cost slope `0.25` to `0.26` near $1-s_m=0.30$). Across both families, small-shock L3 multipliers exceed one-sector RE in DeepSeek and the ensemble (`+2.67` and `+1.82`) but remain below same-engine `b=0.30` matched two-sector RE (`4.13` and `3.51`), reinforcing that the robust AI contribution lies in state-dependent de-anchoring, high-inflation steepening, and natural-language policy transmission rather than unconditional linear amplification. In our symmetric 656-call Track 2 micro private-signal appendix, pooling both families (16 firms across 32 quarters) produces significant individual overreaction ($\beta_{\text{ind,FE}} = -0.496, p < 0.001$) and hits the empirical Coibion, Gorodnichenko, and Kumar (2018) public-signal updating range (`0.49` to `0.52`), while showing honestly that synchronous zero-cost full-attention panels do not generate positive consensus rigidity ($\beta_{\text{CG}} = -0.104$) without adding staggered information updating.

To summarize, our paper makes three specific contributions:
1. We build and numerically audit an exact general equilibrium extension of Nakamura and Steinsson (2010) with persistent-transitory nominal demand, sequence-space MIT cost transitions, and calibrated rational and behavioral decision rules, mapping the quantitative trade-off frontier across monetary non-neutrality, expectation regressions, asymmetric pass-through, and policy counterfactuals (Sections 3 and 5).
2. We extend Coppola and Schaab's (2026) structural replacement method into general equilibrium firm price-setting and formalize the Structured Prompting Protocol (SPP v4.1), showing via causal ablations how prompt framing, action-space discretization, reasoning budgets, and round-number barriers alter macroeconomic equilibrium dynamics (Sections 4 and 6.2).
3. We execute a symmetric cross-family general equilibrium evaluation across DeepSeek-V4-Pro, Gemini-4-Carbon, and a 50/50 four-type CES ensemble (3,010 lossless records across Track 1 and Track 2, benchmarked against matched two-sector RE and audited via three-layer expectation decomposition, `reset_slope` sensitivity, and leave-one-rep-out checks), identifying both convergent state-dependent transmission mechanisms and honest cross-family micro divergences and full-attention boundaries (Section 6).

The remainder of the paper proceeds as follows. Section 2 reviews the four strands of related literature. Section 3 lays out the general equilibrium model, behavioral benchmarks, micro private-signal module, and Markov regime-switching specification. Section 4 introduces AI price-setters, the SPP protocol, dual-mode identification, and methodological safeguards. Section 5 details calibration, code and numerical convergence audits, and the full GE-v4 theoretical benchmark and policy results. Section 6 presents the out-of-sample evaluation protocol, SPP causal ablations, symmetric cross-family Track 1 general equilibrium evidence (including the 50/50 ensemble and central bank communication counterfactuals), and symmetric Track 2 private-signal micro diagnostics. Section 7 concludes. Technical derivations, code-audit tables, convergence proofs, and verbatim SPP prompt templates appear in Appendices A and B.

---

## 2 Related Literature

Our study connects four bodies of research: state-dependent pricing in general equilibrium, empirical and theoretical work on firm inflation expectations, bounded rationality in macroeconomic models, and the emerging literature on large language models as simulated economic agents. We review each strand in turn and specify how our framework extends or departs from prior work.

### 2.1 State-Dependent Pricing, Strategic Complementarity, and Nonlinear Inflation Dynamics

Modern quantitative work on nominal rigidities builds on the distinction between time-dependent pricing rules (Taylor, 1980; Calvo, 1983) and state-dependent pricing under fixed adjustment costs (Barro, 1972; Sheshinski and Weiss, 1977; Mankiw, 1985; Caplin and Spulber, 1987; Dotsey, King, and Wolman, 1999). In a landmark calibration to micro consumer price data from Klenow and Kryvtsov (2008), Golosov and Lucas (2007) embed large idiosyncratic productivity shocks inside a single-sector menu cost model without intermediate inputs. Because firms pushed across the adjustment boundary are precisely those whose prices are most misaligned, this selection effect makes aggregate prices adjust rapidly after nominal shocks. In their calibrated economy, monetary shocks account for less than 10% of U.S. consumption fluctuations, and the half-life of real output responses is roughly one-fifth that of a frequency-matched Calvo model.

Nakamura and Steinsson (2010, with the 2021 erratum) establish the modern general equilibrium solution to the Golosov and Lucas (2007) selection puzzle. Building on micro evidence of cross-sector price-stickiness dispersion (Bils and Klenow, 2004; Carvalho, 2006), they use U.S. Consumer Price Index micro data for 1998 to 2005 (Nakamura and Steinsson, 2008) and the 2002 Bureau of Economic Analysis Input-Output Use table to introduce two empirically grounded mechanisms: cross-sector heterogeneity in price-change frequency and roundabout intermediate inputs following Basu (1995). Cross-sector heterogeneity triples monetary non-neutrality relative to a single-sector model calibrated to the mean adjustment frequency of 21.1% per month, while a 70% intermediate-input share triples non-neutrality by another factor of three. Following Ball and Romer (1990) and Kimball (1995), Nakamura and Steinsson (2010) show that intermediate inputs generate $\Omega$-type strategic complementarity, which dampens marginal-cost sensitivity to aggregate output without muting the 8.5% median size of idiosyncratic price changes. In their 2021 erratum recalibration, the 14-sector model with intermediate inputs yields a real output variance of $0.685 \times 10^{-4}$, accounting for roughly 25% of HP-filtered U.S. business-cycle fluctuations (23% in the 2010 published version). A single-sector economy calibrated to the median monthly adjustment frequency of 8.7% with a 70% intermediate-input share generates an output variance of $0.653 \times 10^{-4}$, capturing 95.3% of the 14-sector non-neutrality.

Subsequent research examines how state-dependent models perform under large aggregate shocks, fat-tailed price-change distributions, and asymmetric pass-through. Midrigan (2011) and Alvarez, Le Bihan, and Lippi (2016) show that multiproduct economies of scope and fat-tailed idiosyncratic shocks raise the kurtosis of price changes, mute the selection effect, and scale cumulative monetary non-neutrality proportionally to kurtosis divided by adjustment frequency. Using daily web-scraped regular retail prices across seven countries from 2019 to 2023, Cavallo, Lippi, and Miyahara (2024) document a pre-shock median frequency of 1.9 changes per year with a heterogeneity-corrected kurtosis of 2.3, followed by a surge to 4.3 changes per year during the 2022 cost shock. They also show that exact constant-elasticity-of-substitution (CES) profit curvature creates faster pass-through for positive cost shocks than for negative ones, reinforcing earlier empirical evidence on "rockets and feathers" price asymmetry from Peltzman (2000) and Hungarian value-added tax reforms in Karadi and Reiff (2019). Blanco, Boar, Jones, and Midrigan (2024) analyze 37.7 million U.K. consumer price quotes from 1996 to 2022 and show that the extensive margin accounts for over half of high-inflation dynamics, with the counterfactual constant-frequency inflation slope falling from 0.80 overall to 0.48 above the 75th percentile. They further prove that standard single-product menu cost models struggle to generate this extensive-margin surge without implying unrealistic menu costs of 8.3% of sales and misallocation losses of 19.9%, whereas multiproduct firms with imperfect within-firm substitution ($\gamma = 1 < \sigma = 6$) restore reasonable menu costs of 1.0% and generate steep Phillips curve nonlinearity above 5% inflation.

Our paper takes the Nakamura and Steinsson (2010) general equilibrium architecture as its fixed physical foundation, verifying both its 14-sector and single-sector median calibrations to four decimal places against the 2021 erratum code. Rather than engineering specialized multiproduct production technologies under full-information rational expectations, we keep the canonical single-product roundabout technology intact, augment nominal aggregate demand with a persistent-transitory trend decomposition, and study how departures from full-information rational pricing shape monetary non-neutrality, kurtosis, asymmetric cost pass-through, and disinflation costs.

### 2.2 Firm Inflation Expectations, Information Rigidities, and Behavioral Departures

A parallel literature demonstrates that neither macroeconomic forecasters nor actual firm managers satisfy full-information rational expectations (FIRE). Coibion and Gorodnichenko (2015) show that both sticky-information models (Mankiw and Reis, 2002) and noisy-information models (Woodford, 2003; Sims, 2003; Maćkowiak and Wiederholt, 2009) imply a positive slope $\beta_{\text{CG}} > 0$ when consensus forecast errors are regressed on consensus forecast revisions. In U.S. Survey of Professional Forecasters (SPF) inflation data, they estimate $\hat{\beta}_{\text{CG}} = 1.23$ (standard error 0.50), implying an average information-updating interval of six to seven months. They also find that information rigidity declines sharply during major macroeconomic disruptions such as recessions and the September 11 shock (interaction slopes between $-0.83$ and $-1.04$), indicating state-dependent attention that static updating probabilities cannot match.

Direct firm surveys reinforce and sharpen this evidence. Coibion, Gorodnichenko, and Kumar (2018) conduct six waves of quantitative surveys and randomized information treatments with New Zealand general managers between 2013 and 2016. Despite 25 years of inflation targeting and actual inflation of 1.4%, firms report mean 12-month inflation expectations of 5.3% with a cross-sectional standard deviation of 3.2%, and 52.9% of managers report not tracking inflation at all. In randomized information treatments, managers revise inflation expectations sharply toward public central-bank signals, placing weights between 0.66 and 0.77 on official inflation statistics and targets, though the revision dissipates within six months. Exogenous downward revisions in inflation expectations reduce firm investment by 2.1 percentage points and employment growth by 3.5 percentage points over six months while leaving own prices statistically unchanged ($-0.10$ percentage points), pointing to a disconnect between belief updating and nominal price adjustment. In related Italian firm experiments, Coibion, Gorodnichenko, and Ropele (2020) show that exogenous inflation-expectation shifts affect prices, credit demand, and employment differently across economic regimes. Survey evidence from Blinder et al. (1998) and Table 9 of Coibion, Gorodnichenko, and Kumar (2018) further documents coordination concerns and competitor-anchored pricing delays.

Linking information friction directly to menu costs, Alvarez, Lippi, and Paciello (2011) solve a partial-equilibrium pricing problem with both an observation cost $\theta$ and a menu cost $\psi$. They show that firms optimally review prices more frequently than they adjust them, with the review-to-adjustment ratio $n_r / n_a$ and the dispersion of price changes uniquely pinned down by the cost ratio $\psi / \theta$. Yet pure Bayesian information friction models still obey individual-level forecast rationality: an agent who filters noisy private signals optimally cannot exhibit predictable individual forecast errors ($\beta_{\text{ind}} = 0$). Bordalo, Gennaioli, Ma, and Shleifer (2020) refute this restriction across 22 macroeconomic and financial series in the SPF and Blue Chip surveys. While consensus forecasts underreact in 17 of 22 series (such as $+1.41$ for the GDP deflator and $+0.56$ for nominal GDP), individual forecasts simultaneously overreact in 14 of 22 series (including $-0.19$ for CPI inflation, $-0.22$ for nominal GDP, and $-0.24$ for consumption). They rationalize both facts jointly by combining dispersed noisy information with diagnostic expectations (Bordalo, Gennaioli, and Shleifer, 2018), calibrated to a single overreaction parameter $\theta_{\text{diag}} = 0.5$.

We bring these expectation facts directly inside the Nakamura and Steinsson (2010) pricing economy. To activate genuine trend extraction without introducing private-signal price-revelation paradoxes in general equilibrium, we upgrade nominal aggregate demand to a persistent-transitory state-space process following Stock and Watson (2007). We pair this general equilibrium core with a parameter-matched private-signal micro module (Model D) that evaluates exact fixed-horizon Coibion and Gorodnichenko (2015) consensus slopes, Bordalo et al. (2020) individual slopes, and Coibion, Gorodnichenko, and Kumar (2018) randomized information weights on a clean, uncontaminated basis.

### 2.3 Bounded Rationality and Structural Trade-Offs in General Equilibrium

To bridge expectation anomalies and forward-looking macroeconomic puzzles without abandoning recursive optimization, behavioral macroeconomists typically modify the Bellman equation with a single behavioral parameter. Gabaix (2020) introduces cognitive discounting into the New Keynesian framework, assuming agents observe current states accurately but shrink expected future deviations from steady state by a factor $m_{\text{cog}}^h$ at horizon $h$ (with a standard quarterly value of $m_q = 0.85$). Cognitive discounting resolves the forward guidance puzzle by attenuating responses to pre-announced future shocks and amplifies monetary non-neutrality by slowing forward-looking price adjustment. Conversely, L'Huillier, Singh, and Yoo (2024) embed diagnostic expectations with a finite reference lag $J$ into New Keynesian general equilibrium, capturing extrapolative boom-bust dynamics and individual overreaction to news.

A central theoretical contribution of our paper is to place these two flagship behavioral relaxations, along with their two-parameter combination, inside the same calibrated general equilibrium menu cost economy and evaluate them jointly across five empirical and policy domains. Our quantitative benchmarks in Section 5 document a sharp behavioral trade-off frontier. Single-parameter diagnostic expectations match individual overreaction in both our micro private-signal module and endogenous general equilibrium regressions, yet they accelerate price adjustment after nominal shocks, thereby reducing monetary non-neutrality below the rational benchmark and leaving pre-announced shock front-running untouched. Single-parameter cognitive discounting amplifies 36-month cumulative monetary non-neutrality by 43.3% and attenuates pre-announced cost shocks by 18%, yet it reverses the sign of individual forecast regressions into strong underreaction. Combining both parameters at standard literature values cancels out individual overreaction, while doubling the diagnostic weight still leaves moderate cost pass-through asymmetry capped by CES profit curvature and produces counterfactually declining revision sensitivity across consecutive shocks. Even with two tailored behavioral parameters, parametric modifications struggle to cover multiple margins simultaneously without accumulating ad hoc frictions, illustrating the discipline problem that Sargent (1993) termed the wilderness of bounded rationality.

### 2.4 Large Language Models as Economic Agents and Methodological Identification

A rapidly expanding literature investigates whether pre-trained large language models can act as simulated economic decision-makers, often termed *homo silicus* (Argyle et al., 2023; Horton, 2023). Early studies evaluate LLMs in static behavioral games, revealed-preference tests, and survey replications. Chen et al. (2023) show that GPT models satisfy revealed-preference axioms at higher rates than human subjects while remaining sensitive to verbal framing. Fedyk et al. (2026) find that demographically seeded GPT-4 agents correlate strongly with human investment perceptions ($r = 0.73$) and replicate human factor loadings in free-form textual rationales, though AI choices remain far more transitive than human choices (98.7% versus 84.4%). Park et al. (2026) ground generative agents in two-hour interviews of 1,052 U.S. adults and substantially reduce survey distortion, yet show that neither rich self-reports nor fine-tuning eliminates hyper-rationality in incentivized economic games. Binz et al. (2025) pursue an alternative fine-tuning path, training a foundation model on 10.6 million human laboratory choices to predict behavioral tasks out of sample, whereas Manning and Horton (2026) optimize mixtures of theory-grounded persona prompts over human seed data to generalize across novel strategic games.

Closer to macroeconomics and finance, several papers elicit macroeconomic and managerial beliefs directly from LLMs. Bybee (2025) feeds historical *Wall Street Journal* articles to GPT-3.5 and reproduces both consensus macro underreaction and extrapolative return expectations. Faria-e-Castro and Leibovici (2024) generate retrospective SPF inflation forecasts using PaLM, noting the contamination risk of pre-cutoff historical dates. Wu, Xi, and Xie (2025) construct an LLM inflation-expectations survey framework replicating randomized human treatments and extracting textual reasoning, while Anesti, Hill, and Joseph (2026) exploit GPT-3.5's September 2021 training cutoff around the 2022 U.K. inflation surge and show that although aggregate projections track short-term food-price sensitivity, micro-level inconsistencies reveal that the LLM lacks an internal structural world model of aggregate inflation. On the corporate and household sides, Graham, Harvey, and Jha (2026) simulate individual respondents in the Duke-Fed CFO Survey by conditioning on firm profiles and lagged CFO optimism, retaining roughly 75% of human within-quarter dispersion. Jha et al. (2026) take a complementary measurement approach, using LLMs to extract managerial macro expectations from over 120,000 earnings-call transcripts and showing that the resulting index raises next-quarter GDP forecasting $R^2$ by roughly 5 percentage points. Gorodnichenko and Heil (2026) run a randomized trial with 4,000 U.S. adults showing that 40% already consult AI weekly on economic matters and that AI advice reverses the pass-through of inflation expectations into planned durable spending from $+0.21$ to $-0.02$, highlighting that belief-to-action mappings are distinct from belief formation itself. Huang et al. (2026) assemble *HouseholdBench* across six U.S. longitudinal surveys (21.7 million observations) to benchmark 13 LLMs on household economic predictions and policy responses, while Karten et al. (2025) and Yang et al. (2025) explore multi-agent LLM simulations of fiscal taxation and financial markets without anchoring to a closed-form neoclassical benchmark. Hadfield and Koh (2025) analyze the conceptual economics of AI-agent economies and emphasize that small microeconomic behavioral wedges in AI decision rules can be sharply amplified in equilibrium.

The closest methodological predecessor to our study is Coppola and Schaab (2026), who embed frozen frontier LLMs inside a calibrated two-asset life-cycle household consumption model (Kaplan and Violante, 2014; Ganong and Noel, 2019). Holding the economic environment fixed and estimating only static balance-sheet moments (including a two-type regular-impatient prompt mixture), they show that AI households jointly reproduce four consumption puzzles that the rational benchmark misses and reverse the positive ranking of unemployment-insurance extensions versus benefit increases. Our paper advances the Coppola and Schaab (2026) structural-replacement paradigm along three substantive dimensions. First, we move from household consumption to firm-level state-dependent pricing and inflation expectation formation, where expectations directly interact with nominal rigidities. Second, we move from partial equilibrium with fixed prices and no aggregate uncertainty to general equilibrium with endogenous market clearing, aggregate nominal and cost shocks, and 70% intermediate-input strategic complementarity. Third, we benchmark AI price-setters not only against rational expectations, but against an entire frontier of solved behavioral general equilibrium models (diagnostic expectations, cognitive discounting, hybrids, and Markov regime switching).

Finally, our research design engages directly with rigorous recent critiques of LLM economic simulation. Lopez-Lira, Tang, and Zhu (2025) prove that forecasting skill is non-identified from training-set memorization on pre-cutoff historical dates, and Gao, Jiang, and Yan (2026) document pervasive lookahead bias even under entity masking; He et al. (2026) address this by training chronologically consistent reasoning models from scratch, showing that test-time reasoning boosts financial prediction accuracy. Nagel, Tseng, and Xiu (2026) audit LLM proxies against prediction markets, analyst earnings forecasts, and the Michigan Survey of Consumers, uncovering three acute failure modes: missing contemporaneous information creates large level gaps; non-classical measurement error collapses earnings-response coefficients (0.783 to 0.305) and flips the Coibion and Gorodnichenko (2015) forecast-revision slope from $+2.162$ to $-0.244$; and within-group demographic variance compresses to 2.4% to 58.0% of human variance, with severe bunching into middle response categories. Graeber and Roth (2026) synthesize over 100 behavioral AI studies, concluding that LLMs often miss quantitative magnitudes and out-of-setting transfer unless anchored inside formal behavioral theory. Gui and Toubia (2025) show that prompt ambiguity violates unconfoundedness while explicit cueing triggers focalism bias, and Vafa et al. (2025) demonstrate that accurate next-token prediction does not imply an internal physical world model. Charness, Jabarian, and List (2025) likewise urge transparent auditing and disclosure of synthetic-agent failure modes.

Our architecture directly addresses these critiques by construction. Because every firm state and macroeconomic path in our economy is generated from an anonymous, dateless synthetic stochastic process, pretraining memorization and lookahead propensity are zero by construction. Because our external general equilibrium engine enforces exact CES market clearing and roundabout cost pass-through, we never rely on an LLM to hold an internal macro world model. Because our Structured Natural-Language Prompt Protocol (SNPP) eliminates discrete percentage menus, textbook solver cues, and Gricean spotlight headers while auditing reasoning depth and numeraire scale invariance, we isolate genuine behavioral pricing responses from measurement artifacts. Rather than concealing variance compression, we explicitly document how homogeneous single-persona AI panels reproduce the exact negative consensus updating slope diagnosed by Nagel, Tseng, and Xiu (2026). We then show how structural type heterogeneity and cross-family ensembles address that boundary.

---

## 3 The General Equilibrium Model

Our theoretical architecture separates the economic environment from the firm-level decision rule that maps states and observables into inflation expectations and nominal prices. Section 3.1 specifies the common macroeconomic and production environment following Nakamura and Steinsson (2010), augmented with a primary-factor cost wedge for supply and tariff counterfactuals. Section 3.2 states the nested Nakamura and Steinsson (2010) single-sector and multisector benchmarks (Models A and B). Section 3.3 upgrades nominal aggregate demand to a persistent-transitory state-space process, yielding our four-dimensional general equilibrium core (Model C). Section 3.4 introduces five parametric decision rules solved within this identical environment: rational expectations, diagnostic expectations, cognitive discounting, and two hybrid combinations. Section 3.5 defines a parameter-matched private-signal expectations module (Model D) for panel forecast regressions and randomized information interventions. Section 3.6 specifies an alternative two-state Markov regime-switching benchmark that contrasts anchored low-inflation regimes with linear trend de-anchoring.

To maintain clear notation across macroeconomic variables and signal-extraction modules, we index the continuum of differentiated firms by $i \in [0, 1]$ rather than $z$, reserving $z_t$ for the unobserved persistent trend in nominal aggregate demand. Similarly, we denote prior and posterior trend-estimation variances by $\Sigma_{z,-}$ and $\Sigma_z$, reserving $P_t$ for the aggregate price level. We denote the demand elasticity by $\theta$ and the diagnostic overreaction weight by $\theta_{\text{diag}}$, and we denote the inverse Frisch labor supply elasticity by $\psi$ and the menu cost share of steady-state gross revenue by $\psi_{\text{rev}}$.

### 3.1 Economic Environment: Households, Roundabout Production, and Menu Costs

Time is discrete and monthly, indexed by $t = 0, 1, 2, \dots$. The economy consists of a representative household, a continuum of monopolistically competitive firms $i \in [0, 1]$ partitioned into $J$ sectors with expenditure weights $\omega_j$ ($\sum_{j=1}^J \omega_j = 1$), and a monetary authority that governs the path of nominal value-added aggregate demand $S_t \equiv P_t C_t$.

**Households.** The representative household maximizes expected discounted lifetime utility over composite consumption $C_t$ and labor supply $L_t$:

$$\mathbb{E}_t \sum_{\tau=0}^{\infty} \beta^{\tau} \left[ \frac{1}{1-\gamma} C_{t+\tau}^{1-\gamma} - \frac{\omega}{\psi+1} L_{t+\tau}^{\psi+1} \right], \tag{1}$$

where $\beta \in (0, 1)$ is the monthly discount factor, $\gamma > 0$ governs constant relative risk aversion, $\psi \ge 0$ is the inverse Frisch elasticity of labor supply, and $\omega > 0$ scales the disutility of labor. Composite consumption $C_t$ and the corresponding aggregate price level $P_t$ are Dixit-Stiglitz aggregators with constant elasticity of substitution $\theta > 1$:

$$C_t = \left[\int_0^1 c_t(i)^{\frac{\theta-1}{\theta}} \, di\right]^{\frac{\theta}{\theta-1}}, \qquad P_t = \left[\int_0^1 p_t(i)^{1-\theta} \, di\right]^{\frac{1}{1-\theta}}. \tag{2}$$

Complete Arrow-Debreu contingent claims yield the real stochastic discount factor between periods $t$ and $t+1$ and the intratemporal labor supply condition:

$$D_{t,t+1}^R = \beta \left(\frac{C_{t+1}}{C_t}\right)^{-\gamma}, \qquad \frac{W_t}{P_t} = \omega L_t^{\psi} C_t^{\gamma}, \tag{3}$$

where $W_t$ is the nominal wage. Under the Nakamura and Steinsson (2010) benchmark preferences $\gamma = 1$ (log consumption utility) and $\psi = 0$ (indivisible labor, Hansen, 1985; Rogerson, 1988), the real wage simplifies to $W_t / P_t = \omega C_t$, the nominal wage scales directly with nominal aggregate demand ($W_t = \omega S_t$), and the real stochastic discount factor becomes $D_{t,t+1}^R = \beta (C_t / C_{t+1})$.

**Roundabout production and marginal cost.** Following Basu (1995) and Nakamura and Steinsson (2010), each firm $i$ produces output $y_t(i)$ by combining primary labor $L_t(i)$ with a composite intermediate input $M_t(i)$ assembled from all goods using the same CES aggregator as final consumption:

$$y_t(i) = A_t(i) \left(e^{-\tau_t} L_t(i)\right)^{1-s_m} M_t(i)^{s_m}, \qquad M_t(i) = \left[\int_0^1 m_t(i, i')^{\frac{\theta-1}{\theta}} \, di'\right]^{\frac{\theta}{\theta-1}}, \tag{4}$$

where $s_m \in [0, 1)$ is the intermediate-input cost share, $A_t(i)$ is firm-specific productivity, and $\tau_t$ is an aggregate primary-factor cost wedge ($\tau_t = 0$ in the stochastic steady state, and $\tau_t \neq 0$ during common cost or tariff experiments). Because every good serves both as final consumption and as an intermediate input for all other firms, total demand for firm $i$'s variety is $y_t(i) = Y_t (p_t(i)/P_t)^{-\theta}$, where gross output is $Y_t = C_t + \int_0^1 M_t(i)\,di$. Real value-added output (GDP) equals $C_t$, whereas $Y_t$ exceeds $C_t$ by aggregate intermediate purchases.

Cost minimization implies that firm $i$'s real marginal cost is

$$mc_t(i) \equiv \frac{MC_t(i)}{P_t} = \kappa \frac{\left(e^{\tau_t} W_t / P_t\right)^{1-s_m}}{A_t(i)} = \kappa \, \omega^{1-s_m} \frac{L_t^{\psi(1-s_m)} \left(e^{\tau_t} C_t\right)^{\gamma(1-s_m)}}{A_t(i)}, \tag{5}$$

where $\kappa \equiv (1-s_m)^{-(1-s_m)} s_m^{-s_m}$ (with $\kappa = 1$ when $s_m = 0$). Under $\gamma = 1$ and $\psi = 0$, nominal marginal cost satisfies $MC_t(i) \propto S_t^{1-s_m} P_t^{s_m} e^{(1-s_m)\tau_t} / A_t(i)$. At the empirical benchmark $s_m = 0.70$, a 1% jump in nominal aggregate demand $S_t$ or in the primary-factor wedge $\tau_t$ raises a firm's nominal marginal cost directly by only $1 - s_m = 0.30\%$, while the remaining $70\%$ moves with the aggregate price level $P_t$. This roundabout structure creates strong $\Omega$-type strategic complementarity: firms that reprice early after an aggregate shock adjust conservatively because most suppliers remain inside their inaction bands, without dampening responses to firm-specific productivity shocks $A_t(i)$.

**Idiosyncratic productivity, real profits, and menu costs.** Let $\tilde{p}_t(i) \equiv \log(p_t(i)/P_t)$ denote firm $i$'s log real relative price, $c_t \equiv \log C_t = \log(S_t / P_t)$ denote log real value-added output, and $a_t(i) \equiv \log A_t(i)$ denote log idiosyncratic productivity. Firm productivity evolves according to an independent sector-specific AR(1) process:

$$a_t(i) = \rho_j a_{t-1}(i) + \varepsilon_t(i), \qquad \varepsilon_t(i) \sim \mathcal{N}\!\left(0, \sigma_{\varepsilon, j}^2\right). \tag{6}$$

Adjusting the nominal price requires hiring $\chi_j$ additional units of labor, corresponding to a real menu cost $\Psi_j(c_t) \equiv \chi_j (W_t / P_t) = \psi_{\text{rev}, j} Y^* (L_t / L^*)^\psi (C_t / C^*)^\gamma$, where $\psi_{\text{rev}, j}$ measures the *per-adjustment* menu cost as a fraction of one month's flexible-price steady-state gross revenue $Y^*$ (since $p^*/P^* = 1$ in symmetric steady state). Because a firm adjusts prices in only a fraction $f_{a, j}$ of months (8.70% in our single-sector median calibration), total unconditional resources devoted to price adjustment equal $\psi_{\text{rev}, j} f_{a, j}$ as a share of gross revenue (just 0.19% of gross revenue, or 0.39% of value-added GDP, well below the empirical upper bounds of Levy et al. and Zbaracki et al. cited in Nakamura and Steinsson, 2010). Let $d_t(i) \in \{0, 1\}$ indicate a nominal price change ($p_t(i) \neq p_{t-1}(i)$). Firm $i$'s real flow profit is

$$\Pi_j^R\!\left(a_t(i), \tilde{p}_t(i), c_t; \tau_t\right) = Y_t(c_t) \left[ e^{(1-\theta)\tilde{p}_t(i)} - mc_t\!\left(a_t(i), c_t; \tau_t\right) e^{-\theta \tilde{p}_t(i)} \right] - \Psi_j(c_t) \, d_t(i). \tag{7}$$

Following Nakamura and Steinsson (2010), aggregate log labor $l_t \equiv \log L_t$ and aggregate log intermediate inputs $m_t \equiv \log M_t$ relate to aggregate value-added output $c_t$ through log-linear approximations around the flexible-price steady state $(c^*, l^*, m^*)$:

$$l_t = l^* + \frac{\alpha_3 + \gamma \alpha_4}{\alpha_5 - (\psi+1)\alpha_4}(c_t - c^*), \qquad m_t = m^* + (\psi+1)(l_t - l^*) + \gamma (c_t - c^*), \tag{8}$$

where $\alpha_3 = C^*/Y^*$, $\alpha_4 = M^*/Y^* - s_m$, $\alpha_5 = 1 - s_m$, and steady-state input shares satisfy $M^*/C^* = \frac{s_m(\theta - 1)}{\theta - s_m(\theta - 1)}$ and $Y^* = C^* + M^*$. Our main model evaluates gross output strictly as the sum $Y_t(c_t) = \exp(c_t) + \exp(m_t)$ in accordance with Equation (12) of Nakamura and Steinsson (2010). As documented in Section 5.1 and Appendix A, the official MATLAB replication files of Nakamura and Steinsson (2010, 2021) accidentally evaluated gross output as the product $\exp(c_t + m_t) = C_t M_t$ when $s_m > 0$. Keeping the exact additive identity ensures that all dollar revenues, costs, and menu-cost shares presented to AI price-setters satisfy accounting identities exactly.

### 3.2 Nested Nakamura and Steinsson (2010) Benchmark (Models A and B)

In the baseline economy of Nakamura and Steinsson (2010), $\tau_t \equiv 0$ and nominal value-added aggregate demand follows a random walk with constant drift $\mu$:

$$\log S_t = \mu + \log S_{t-1} + \eta_t, \qquad \eta_t \sim \mathcal{N}(0, \sigma_\eta^2). \tag{9}$$

Because the true aggregate state includes the infinite-dimensional cross-sectional distribution of relative prices and productivities, firms forecast aggregate inflation $\pi_t \equiv \log(P_t / P_{t-1})$ using a one-dimensional Krusell and Smith (1998) perceived law of motion conditioned on pre-inflation nominal demand pressure $x_t \equiv \log(S_t / P_{t-1})$:

$$\pi_t = G(x_t). \tag{10}$$

Given $G$, a firm in sector $j$ enters period $t$ with idiosyncratic productivity $a_t$, pre-adjustment relative price $\tilde{p}_t^- \equiv \log(p_{t-1}/P_t)$, and aggregate real output $c_t = x_t - \pi_t$. Its Bellman equation is

$$V_j(a_t, \tilde{p}_t^-, c_t) = \max_{d_t \in \{0,1\}, \, \tilde{p}_t} \left\{ \Pi_j^R(a_t, \tilde{p}_t, c_t; 0) + \mathbb{E}_t \left[ D_{t,t+1}^R \, V_j\!\left(a_{t+1}, \, \tilde{p}_t - G(x_{t+1}), \, x_{t+1} - G(x_{t+1})\right) \right] \right\}, \tag{11}$$

subject to $\tilde{p}_t = \tilde{p}_t^-$ if $d_t = 0$, where $x_{t+1} = c_t + \mu + \eta_{t+1}$. Let $F_j(a, \tilde{p}^-, c)$ denote the optimal relative-price policy function and $\tilde{Q}_j(a, \tilde{p} \mid x)$ denote the pre-inflation stationary distribution of firms in sector $j$ conditional on $x$. A Krusell-Smith general equilibrium is a collection $\{V_j, F_j, \tilde{Q}_j\}_{j=1}^J$ and perceived law of motion $G$ such that $(V_j, F_j)$ solves (11) given $G$, $\tilde{Q}_j$ is induced by $F_j$ and the exogenous shock laws, and the Dixit-Stiglitz price index clears at every $x$:

$$\sum_{j=1}^J \omega_j \int \exp\!\Big((1-\theta) F_j\big(a, \, \tilde{p} - G(x), \, x - G(x)\big)\Big) \, d\tilde{Q}_j(a, \tilde{p} \mid x) = 1. \tag{12}$$

We solve both the single-sector specification (**Model A**, $J = 1$, mean and median calibrations with $s_m \in \{0, 0.70\}$) and the multisector specification (**Model B**, $J \in \{6, 14\}$, $s_m \in \{0, 0.70\}$). Retaining Models A and B serves two purposes. First, Model B provides a direct 1:1 replication anchor against Table VI of the Nakamura and Steinsson (2021) erratum. Second, verifying that the single-sector median calibration with $s_m = 0.70$ captures over 95% of 14-sector monetary non-neutrality justifies elevating the single-sector median model into our four-dimensional persistent-trend laboratory without sacrificing the macroeconomic amplification of roundabout production.

### 3.3 Persistent-Transitory Nominal Demand and the Four-Dimensional Core (Model C)

In Equation (9), nominal demand growth is i.i.d. around a known constant $\mu$. Firms therefore face no signal-extraction problem regarding underlying inflation regimes. As Nakamura and Steinsson (2010, Section IV) note, actual U.S. nominal GDP growth exhibits substantial persistence, and Stock and Watson (2007) show that inflation dynamics are well described by a slowly drifting persistent trend combined with transitory noise. To study how inflation expectation formation interacts with menu costs in general equilibrium, **Model C** keeps the single-sector median production environment ($J = 1, s_m = 0.70$) unchanged and replaces Equation (9) with a two-component state-space process for nominal aggregate demand growth:

$$\Delta \log S_t = z_t + \eta_t, \qquad z_t = (1-\rho_z)\mu + \rho_z z_{t-1} + u_t, \tag{13}$$

where $z_t$ is an unobserved persistent trend with persistence $\rho_z \in [0, 1)$ and Gaussian innovation $u_t \sim \mathcal{N}(0, \sigma_u^2)$, and $\eta_t \sim \mathcal{N}(0, \sigma_\eta^2)$ is an i.i.d. transitory nominal shock independent of $u_t$.

In general equilibrium, all firms commonly observe realized nominal demand growth $\Delta \log S_t$ (as well as the aggregate price level $P_t$ and real output $C_t$). Making the macroeconomic signal public within Model C avoids two well-known pitfalls of private-signal general equilibrium pricing models: Grossman-Stiglitz price revelation through the market-clearing price level $P_t$, and the infinite regress of higher-order beliefs across an infinite-dimensional distribution of firms. For the same tractability and nesting reasons, we do not add an explicit Alvarez, Lippi, and Paciello (2011) observation-cost state (review age plus a time-varying posterior covariance matrix) inside the four-dimensional general equilibrium Bellman equation: keeping the physical state space strictly nested in Nakamura and Steinsson (2010) preserves exact downward comparability while allowing bounded attention to emerge endogenously inside AI decision rules and isolating dispersed private-signal tests cleanly in Model D (Section 3.5).

**Steady-state Kalman filter.** Under objective Bayesian updating, the steady-state prior variance $\Sigma_{z,-}$, posterior variance $\Sigma_z$, and scalar Kalman gain $K_S$ solve the algebraic Riccati equations:

$$\Sigma_{z,-} = \rho_z^2 \Sigma_z + \sigma_u^2, \qquad \Sigma_z = \left(\Sigma_{z,-}^{-1} + \sigma_\eta^{-2}\right)^{-1}, \qquad K_S = \frac{\Sigma_{z,-}}{\Sigma_{z,-} + \sigma_\eta^2}. \tag{14}$$

Let $\hat{z}_t \equiv \mathbb{E}[z_t \mid \mathcal{I}_t^{\text{pub}}]$ denote the rational posterior mean of the persistent trend given public history $\mathcal{I}_t^{\text{pub}} = \{\Delta \log S_\tau\}_{\tau \le t}$. Beliefs evolve recursively as

$$\hat{z}_t = \hat{z}_t^{\text{pred}} + K_S \left(\Delta \log S_t - \hat{z}_t^{\text{pred}}\right), \qquad \hat{z}_t^{\text{pred}} \equiv (1-\rho_z)\mu + \rho_z \hat{z}_{t-1}. \tag{15}$$

From the perspective of period $t$, the one-step-ahead forecast innovation $e_{t+1} \equiv \Delta \log S_{t+1} - \hat{z}_{t+1}^{\text{pred}}$ is i.i.d. $\mathcal{N}(0, \sigma_e^2)$ with $\sigma_e^2 = \Sigma_{z,-} + \sigma_\eta^2$. This single scalar innovation drives the joint Markov transition of both aggregate state variables:

$$\Delta \log S_{t+1} = \hat{z}_{t+1}^{\text{pred}} + e_{t+1}, \qquad \hat{z}_{t+1} = \hat{z}_{t+1}^{\text{pred}} + K_S \, e_{t+1}. \tag{16}$$

**Two-dimensional perceived law of motion and four-dimensional Bellman equation.** Because forward-looking firms reset prices higher when they believe trend inflation is elevated, equilibrium aggregate inflation depends both on pre-inflation real demand pressure $x_t = \log(S_t / P_{t-1})$ and on the economy's trend belief $\hat{z}_t$. The Krusell-Smith perceived law of motion naturally generalizes from a curve to a smooth two-dimensional surface:

$$\pi_t \equiv \log\!\left(\frac{P_t}{P_{t-1}}\right) = G(x_t, \hat{z}_t). \tag{17}$$

A rational firm's dynamic pricing problem is defined on the four-dimensional state vector $(a_t, \tilde{p}_t^-, c_t, \hat{z}_t)$:

$$V(a_t, \tilde{p}_t^-, c_t, \hat{z}_t) = \max_{d_t \in \{0,1\}, \, \Delta p_t \in \mathcal{A}} \left\{ \Pi^R(a_t, \tilde{p}_t, c_t; 0) + \mathbb{E}_t \left[ D_{t,t+1}^R \, V\!\left(a_{t+1}, \, \tilde{p}_t - G(x_{t+1}, \hat{z}_{t+1}), \, x_{t+1} - G(x_{t+1}, \hat{z}_{t+1}), \, \hat{z}_{t+1}\right) \right] \right\}, \tag{18}$$

where $\tilde{p}_t = \tilde{p}_t^- + d_t \Delta p_t$, $x_{t+1} = c_t + \hat{z}_{t+1}^{\text{pred}} + e_{t+1}$, and the action space $\mathcal{A}$ is continuous ($\mathcal{A} = \mathbb{R}$) in our primary theoretical specification (with an auxiliary symmetric 11-point discrete grid retained to audit discretization accuracy).

**Exact downward nesting.** Setting $\rho_z = 0$ and $\sigma_u = 0$ in (13) to (18) forces $\Sigma_{z,-} = 0$, $K_S = 0$, and $\hat{z}_t \equiv \mu$ identically. The two-dimensional surface $G(x_t, \mu)$ collapses to the one-dimensional curve $G(x_t)$, and Model C reduces verbatim to the single-sector median benchmark of Nakamura and Steinsson (2010) (Model A with $s_m = 0.70$, verified numerically as our `re_ns2010_nested` variant).

**Period-by-period exact market clearing and sequence-space MIT transitions.** In stochastic simulations, impulse responses, and AI-agent closure, aggregate inflation $\pi_t$ in each period is never merely read from $G$; instead, it is solved explicitly to clear the CES price index across the cross-sectional firm distribution (or a finite panel of $N$ firms):

$$\Phi_t(P_t) \equiv \left[ \int \left(\frac{p_t(i; P_t)}{P_t}\right)^{1-\theta} di \right]^{\frac{1}{1-\theta}} - 1 = 0. \tag{19}$$

For large unanticipated or pre-announced permanent aggregate primary-cost wedges $\{\tau_t\}_{t=0}^{H-1}$ (such as $\pm 5\%$, $\pm 10\%$, or four quarterly $+2.5\%$ tariff steps), extrapolating a steady-state Krusell-Smith surface $G(x_t, \hat{z}_t)$ can introduce severe approximation errors because the wedge shifts the economy far off its ergodic support. Following Auclert et al. (2021), we solve these experiments using an exact perfect-foresight sequence-space MIT transition solver over horizon $H = 72$ months. Under benchmark preferences $\gamma = 1, \psi = 0$, dividing both sides of the Bellman equation by aggregate real output $C_t$ defines the normalized value function $\tilde{V}_t \equiv V_t / C_t$:

$$\tilde{V}_t(a_t, \tilde{p}_t^-) = \max_{d_t \in \{0,1\}, \, \tilde{p}_t} \left\{ \frac{Y_t(c_t^{\text{eff}})}{C_t} \left[e^{(1-\theta)\tilde{p}_t} - mc_t(a_t, c_t^{\text{eff}}) e^{-\theta \tilde{p}_t}\right] - \psi_{\text{rev}} \frac{Y^*}{C^*} d_t + \beta \, \mathbb{E}_a \!\left[ \tilde{V}_{t+1}\!\left(a_{t+1}, \, \tilde{p}_t - \pi_{t+1}\right) \right] \right\}, \tag{20}$$

where $c_t^{\text{eff}} \equiv c_t + \tau_t$ is effective real output net of the cost wedge. Because $D_{t,t+1}^R (C_{t+1}/C_t) = \beta (C_t/C_{t+1})(C_{t+1}/C_t) = \beta$ cancels identically, the real stochastic discount factor drops out completely without approximation, and every coefficient in (20) is an exact function of the deterministic transition path $\{\pi_t, c_t^{\text{eff}}\}_{t=0}^{H-1}$. Solving the $H$-dimensional nonlinear system $R(\boldsymbol{\pi}) = \mathbf{0}$ by exact backward induction and forward non-stochastic Young (2010) histogram iteration yields zero-approximation transition paths (residual $< 10^{-6}$) and reveals that relying on steady-state $G_{\text{surf}}$ understates impact pass-through on a $+10\%$ cost shock by roughly 10 percentage points.

### 3.4 Benchmark Decision Rules: Diagnostic, Cognitive, and Hybrid General Equilibria

To establish a rigorous theoretical frontier against which AI price-setters can be judged, we hold the physical environment $\mathcal{E}$ of Equations (1) to (8) and (13) strictly fixed and solve four parametric behavioral alternatives alongside rational expectations. Each behavioral model has its own equilibrium Krusell-Smith surface $G^{\text{Beh}}$ and its own steady-state menu cost $\psi_{\text{rev}}$ recalibrated solely to match the exact 8.70% monthly adjustment frequency.

**Diagnostic expectations (Model C-Diag).** Following Bordalo et al. (2020) and L'Huillier, Singh, and Yoo (2024), firms observe objective public data and form the objective Kalman posterior $\hat{z}_t$ in (15), but tilt their perceived trend by representativeness relative to a $J$-period reference prior $\mathbb{E}_{t-J}[\hat{z}_t] = (1 - \rho_z^J)\mu + \rho_z^J \hat{z}_{t-J}$:

$$\hat{z}_t^{\theta} = \hat{z}_t + \theta_{\text{diag}} \left(\hat{z}_t - \mathbb{E}_{t-J}[\hat{z}_t]\right), \qquad \theta_{\text{diag}} \ge 0. \tag{21}$$

Setting $\theta_{\text{diag}} = 0$ nests rational expectations identically. We evaluate two standard reference horizons at $\theta_{\text{diag}} = 0.5$: a monthly lag ($J = 1$), under which (21) simplifies to $\hat{z}_t^{\theta} = \hat{z}_t + \theta_{\text{diag}} K_S e_t$, and a quarterly lag ($J = 3$), matching the quarterly reference window of Bordalo et al. (2020) and L'Huillier, Singh, and Yoo (2024). Under standard naive diagnostic expectations, firms treat $\hat{z}_t^{\theta}$ as their current trend state when choosing optimal prices $F(a_t, \tilde{p}_t^-, c_t, \hat{z}_t^{\theta})$ from (18), while the aggregate economy clears under the induced two-dimensional surface $G^{\text{Diag}}(x_t, \hat{z}_t^{\theta})$.

**Cognitive discounting (Model C-Cog).** Following Gabaix (2020), firms accurately observe all current states $(a_t, \tilde{p}_t^-, c_t, \hat{z}_t)$, but when evaluating next-period continuation values they shrink expected deviations of all aggregate variables toward the true sticky-price deterministic steady state $(\mu, c_{\text{ss}}^{\text{det}})$ by a one-step monthly cognitive discounting factor $m_{\text{cog}} \in (0, 1]$ (with benchmark quarterly value $m_q = 0.85$, implying $m_{\text{cog}} = 0.85^{1/3} \approx 0.9473$, and $m_{\text{cog}} = 1$ nesting RE):

$$\tilde{z}_{t+1} = \mu + m_{\text{cog}}(\hat{z}_{t+1} - \mu), \qquad \tilde{c}_{t+1} = c_{\text{ss}}^{\text{det}} + m_{\text{cog}}(c_{t+1} - c_{\text{ss}}^{\text{det}}), \qquad \tilde{\pi}_{t+1} = \mu + m_{\text{cog}}(\pi_{t+1} - \mu). \tag{22}$$

Idiosyncratic productivity $a_{t+1}$ retains its objective transition kernel (6). Anchoring (22) at the exact sticky-price deterministic steady state $c_{\text{ss}}^{\text{det}}$ rather than the flexible-price log output $c^*$ ensures that $\tilde{c}_{t+1} = c_t$ in deterministic steady state and drives steady-state stochastic-discount-factor distortion to zero. Under (22), the perceived real stochastic discount factor becomes $\tilde{D}_{t,t+1}^R = \beta \exp(-\gamma(\tilde{c}_{t+1} - c_t))$, relative price erosion is anticipated as $\tilde{p}_t - \tilde{\pi}_{t+1}$, and the firm's endogenous 12-month general equilibrium inflation forecast $F_t^{\text{GE}}\pi_{t+12, t} = \mathbb{E}_t^{\text{Beh}}[\sum_{h=1}^{12} G^{\text{Beh}}(x_{t+h}, \hat{z}_{t+h})]$ is computed exactly by forward Gauss-Hermite recursion on the two-dimensional aggregate state $(c_t, \hat{z}_t)$ under the behavioral transition kernel.

**Hybrid models (Model C-Diag+Cog).** To test whether combining the two canonical behavioral frictions resolves their individual shortcomings, we combine (21) and (22) directly: firms apply diagnostic extrapolation $\hat{z}_t^{\theta}$ to current news and evaluate the four-dimensional policy function solved under cognitive discounting $m_{\text{cog}}$, closing general equilibrium with a re-equilibrated perceived surface and recalibrated $\psi_{\text{rev}}$. We solve both the standard literature pair $(\theta_{\text{diag}} = 0.5, m_q = 0.85)$ and a doubled diagnostic pair $(\theta_{\text{diag}} = 1.0, m_q = 0.85)$.

**Pre-announced permanent cost shocks (C2 backward-induction test).** To measure forward-looking responsiveness cleanly without conflating horizon myopia with permanent post-shock payoffs, consider a firm that learns at $t = 0$ that its own unit cost will increase permanently by $\tau = +10\%$ in $L = 3$ months (while current costs remain unchanged during $t = 0, 1, 2$ and monthly trend inflation is $\mu$). Once the permanent cost increase takes effect at $t = 3$, the firm inhabits the exact, undiscounted post-shock stationary value function $V_{\text{post}}$:

$$V_{\text{post}}(a, \tilde{p}^-) = \max_{d \in \{0,1\}, \, \tilde{p}} \left\{ \Pi_{\text{post}}^R(a, \tilde{p}) + \beta \, \mathbb{E}_a\!\left[ V_{\text{post}}(a', \tilde{p} - \mu) \right] \right\}. \tag{23a}$$

During the $k = 1, 2, 3$ pre-announcement months prior to implementation, cognitive discounting applies strictly to the anticipated horizon shift between the upcoming regime $V_{L_{k-1}}$ (with $V_{L_0} \equiv V_{\text{post}}$) and the baseline steady-state continuation value $V_{\text{base}}$:

$$V_{L_k}(a, \tilde{p}^-) = \max_{d \in \{0,1\}, \, \tilde{p}} \left\{ \Pi_{\text{base}}^R(a, \tilde{p}) + \beta \, \mathbb{E}_a\!\left[ V_{\text{base}}(a', \tilde{p} - \mu) + m_{\text{cog}}\!\left(V_{L_{k-1}}(a', \tilde{p} - \mu) - V_{\text{base}}(a', \tilde{p} - \mu)\right) \right] \right\}. \tag{23b}$$

Discounting only the horizon gap in (23b) rather than distorting $V_{\text{post}}$ avoids a spurious artifact in which shrinking post-shock values artificially collapses the option value of waiting at lead $L_1$ and perversely raises pre-shock inflation. Integrating the resulting decision rules over the stationary pre-announcement cross section yields cumulative three-month pre-shock excess inflation.

### 3.5 Microeconomic Private-Signal Expectations Module (Model D)

Empirical tests of consensus information rigidity (Coibion and Gorodnichenko, 2015), individual overreaction (Bordalo et al., 2020), and randomized information treatments (Coibion, Gorodnichenko, and Kumar, 2018) rely on dispersed private information across forecasters. To generate exact theoretical and AI benchmarks for these regressions without price-revelation contamination, **Model D** preserves the exact persistent-transitory trend parameters of Model C in a partial-equilibrium panel of $N$ firms observing a common headline inflation series $\pi_t$ and an idiosyncratic noisy signal $s_{it}$:

$$\pi_t = z_t + \eta_t, \qquad z_t = (1-\rho_z)\bar{\pi} + \rho_z z_{t-1} + u_t, \qquad s_{it} = z_t + \varepsilon_{it}, \tag{24}$$

with $\varepsilon_{it} \sim \mathcal{N}(0, \sigma_\varepsilon^2)$ independent across firms and time. Steady-state two-signal Kalman gains $(K_\pi, K_s) = (\Sigma_z / \sigma_\eta^2, \, \Sigma_z / \sigma_\varepsilon^2)$ govern rational belief updating, while behavioral agents apply diagnostic distortion $\theta_{\text{diag}}$ to recent forecast innovations and discount future horizons by $(m_{\text{cog}} \rho_z)^h$.

To avoid mechanical downward bias from overlapping rolling forecast targets, we run fixed-horizon Coibion-Gorodnichenko and Bordalo et al. regressions over the identical 12-month target window $\pi_{t+12, t} \equiv \sum_{j=1}^{12} \pi_{t+j}$ evaluated at forecast dates $t$ and $t-k$ ($k \in \{1, 3\}$ months):

$$\pi_{t+12, t} - F_{it}\pi_{t+12, t} = \alpha + \beta \left(F_{it}\pi_{t+12, t} - F_{i, t-k}\pi_{t+12, t}\right) + \epsilon_{it}, \tag{25}$$

where the consensus regression averages $F_{it}$ across firms before estimating $\beta_{\text{CG}}$, and the individual panel regression estimates $\beta_{\text{ind}}$ both pooled and with firm fixed effects. Under rational Bayesian filtering, $\beta_{\text{CG}} > 0$ (because idiosyncratic signal noise averages out in consensus) while $\beta_{\text{ind}} = 0$ asymptotically. Model D also computes exact Bayesian updating weights for randomized public-signal interventions following Coibion, Gorodnichenko, and Kumar (2018), spanning both noiseless trend disclosure ($\sigma_{\text{pub}} = 0$) and noisy public announcements ($\sigma_{\text{pub}} = \xi \sqrt{\Sigma_{z,-}}$, $\xi \in \{0.5, 1, 2\}$).

### 3.6 Anchoring versus De-Anchoring: Two-State Markov Regime-Switching Benchmark

A subtle macroeconomic implication of the linear near-random-walk process (13) with $\rho_z = 0.99$ is that it represents an environment of partially de-anchored inflation expectations. When a positive transitory nominal shock $\eta_t > 0$ arrives, rational Kalman filtering raises the trend belief $\hat{z}_t$ by $K_S \eta_t > 0$, inducing firms to raise prices ahead of anticipated trend inflation; once actual nominal demand fails to sustain that higher growth, real output overshoots negatively in subsequent quarters, compressing cumulative monetary non-neutrality relative to Nakamura and Steinsson (2010).

To isolate this de-anchoring channel from the underlying menu-cost mechanism, we solve an auxiliary two-state Markov regime-switching general equilibrium benchmark in which the underlying nominal growth trend switches between a low-inflation anchored regime $z_L$ (3.36% annualized) and a high-inflation regime $z_H$ (9.36% annualized) with transition probabilities $p_{LL} = 0.992$ and $p_{HH} = 0.976$ (ergodic high-regime probability $0.25$ and unconditional trend standard deviation 2.60% annualized, matching Model C's 2.75%). Observing $\Delta \log S_t = z_t + \eta_t$, rational firms update the posterior probability $p_t \equiv \Pr(z_t = z_H \mid \mathcal{I}_t^{\text{pub}})$ via the exact nonlinear Hamilton (1989) filter:

$$p_t = \frac{p_t^{\text{pred}} \, \phi\!\left(\frac{\Delta \log S_t - z_H}{\sigma_\eta}\right)}{p_t^{\text{pred}} \, \phi\!\left(\frac{\Delta \log S_t - z_H}{\sigma_\eta}\right) + (1 - p_t^{\text{pred}}) \, \phi\!\left(\frac{\Delta \log S_t - z_L}{\sigma_\eta}\right)}, \qquad p_t^{\text{pred}} = p_{t-1} p_{HH} + (1 - p_{t-1})(1 - p_{LL}), \tag{26}$$

where $\phi(\cdot)$ is the standard normal density. Replacing $\hat{z}_t$ with $p_t$ in (17) and (18) and recalibrating $\psi_{\text{rev}}$ to match the identical 8.70% monthly frequency lets us compare monetary transmission at a deeply anchored low-inflation state ($p \approx 0.018$) against an uncertain, partially de-anchored state ($p = 0.25$) reached along an endogenous six-month rising-inflation equilibrium path. As Section 5.3 demonstrates, this benchmark reconciles Nakamura and Steinsson's (2010) high non-neutrality with linear persistent-trend compression within one unified framework.

---

## 4 AI Price-Setters and the Structural Replacement Protocol

Section 3 established a fixed general equilibrium environment $\mathcal{E}$ together with five parametric decision benchmarks. We now describe how we replace the Bellman-Kalman optimization operator with frozen pre-trained large language models while keeping the macroeconomic environment, accounting identities, and market-clearing conditions strictly unchanged. Section 4.1 formalizes structural replacement in general equilibrium and introduces our dual-engine equilibrium closure. Section 4.2 presents the Structured Natural-Language Prompt Protocol (SNPP), a nine-principle methodology for translating dynamic structural models into natural-language business briefs without solver leakage or framing bias. Section 4.3 explains our dual-mode identification strategy and two-type heterogeneous CES mixture calibration. Section 4.4 details how this architecture addresses recent econometric and behavioral critiques of LLM economic simulation.

### 4.1 Structural Replacement in General Equilibrium

Following Coppola and Schaab (2026), our empirical design separates the physical economy from the decision rule. Across all rational, behavioral, and AI economies, households have the same CES preferences (Equations 1 to 3), firms face the same roundabout production technology with $s_m = 0.70$, the same idiosyncratic AR(1) productivity process (Equation 6), and the same fixed rollout cost of repricing (Equation 7), and aggregate nominal demand follows the same persistent-transitory law of motion (Equation 13). The sole object replaced is the mapping from observable firm and market conditions into subjective inflation forecasts and nominal pricing choices.

Formally, normalize steady-state monthly gross revenue $Y^*$ to \$100,000 in 2024 U.S. dollars, steady-state average competitor price $P^*$ to \$100.00, normal unit cost to \$75.00 (reflecting $\theta / (\theta - 1) = 4/3$ at $\theta = 4$), and normal monthly operating profit to \$25,000. In month $t$, firm $i$ receives an observable state vector $s_{it}^{\text{obs}} = (p_{i, t-1}/P_t, \, mc_{it}/P_t, \, C_t/C^*)$ expressed strictly in dollar and percentage terms, together with an observable public history of recent monthly headline inflation reports $\mathcal{H}_t^{\text{obs}}$ (and, in pre-announcement experiments, a plain-language notice of an upcoming cost change). The AI agent never observes the latent trend $z_t$, the rational Kalman posterior $\hat{z}_t$, or the Kalman gain $K_S$. Its decision rule is given by the zero-shot forward pass of a frozen pre-trained language model:

$$\left(F_{it}^{\text{AI}}\pi_{t+12, t}, \, q_{it}^{\text{AI}}, \, d_{it}^{\text{AI}}, \, p_{it}^{\text{AI}}\right) = \operatorname{LLM}\!\left(\operatorname{prompt}\!\left(s_{it}^{\text{obs}}, \, \mathcal{H}_t^{\text{obs}}; \, \mathcal{E}, \, \tau^{\text{type}}\right)\right), \tag{27}$$

where $F_{it}^{\text{AI}}\pi_{t+12, t}$ is the manager's 12-month inflation point forecast, $q_{it}^{\text{AI}}$ is a seven-bin subjective probability distribution over 12-month market inflation, $d_{it}^{\text{AI}} \in \{0, 1\}$ is the binary repricing indicator, $p_{it}^{\text{AI}} \in \mathbb{R}_{++}$ is the freely chosen new dollar list price (constrained to $p_{i, t-1}$ when $d_{it}^{\text{AI}} = 0$), and $\tau^{\text{type}}$ indexes the manager persona type. The model weights are strictly frozen: we apply no fine-tuning, no few-shot empirical examples, and no parameter updates across exercises.

**Dual-engine general equilibrium closure.** Embedding (27) into general equilibrium differs fundamentally from partial-equilibrium structural replacement (Coppola and Schaab, 2026) because individual pricing choices determine the aggregate price level $P_t$, which simultaneously governs competitors' average price, firms' 70% intermediate-input vendor costs, next month's relative-price erosion, and the realized headline inflation history entering every manager's future brief. Small microeconomic pricing departures can therefore compound nonlinearly through both contemporaneous roundabout cost linkages and dynamic expectation feedback (consistent with Hadfield and Koh, 2025). We close general equilibrium using two complementary engines:

1. *Grid-interpolated policy surfaces with non-stochastic Young (2010) clearing.* For stationary cross-sectional distributions, single-parameter frequency calibration, and long-horizon 36- to 180-month monetary impulse responses, we query the AI decision rule on a structured grid over initial relative price gaps, idiosyncratic cost states, and conditioning inflation outlooks (averaging multiple independent draws per cell to obtain smooth generalized adjustment hazards and reset targets). Given any aggregate nominal demand path $\{S_t\}$, our external equilibrium solver enforces Equation (19), $\Phi_t(P_t) = 0$, period by period over a fine non-stochastic cross-sectional histogram. This eliminates Monte Carlo sampling noise while preserving exact CES aggregation and roundabout cost feedback.
2. *Online multi-agent general equilibrium rollouts with memory.* To verify that Markov grid policies align with stateful multi-period decisions and to evaluate short- to medium-horizon dynamic episodes (12-month monetary IRFs, 24-month disinflations, common cost transitions, and randomized information treatments), we also run live period-by-period simulations in which synthetic firms read the actual endogenous aggregate inflation history generated by their peers' cleared prices in prior months.

### 4.2 The Structured Natural-Language Prompt Protocol (SNPP)

Translating a recursive dynamic program into natural language is not a casual copywriting exercise; the prompt functions as the measurement instrument mapping mathematical primitives into behavioral decisions. Poorly constructed prompts fail in two opposite directions. Including textbook parameters, first-order conditions, or academic terminology induces frontier reasoning models to abandon human managerial heuristics and hand-solve deterministic Bellman approximations. Conversely, coarse discrete percentage menus, ambiguous intertemporal rules, or highlighted experimental cues introduce systematic framing artifacts that confound genuine economic behavior.

To place strict methodological discipline on this translation, we formulate the **Structured Natural-Language Prompt Protocol (SNPP)**, consisting of nine general principles applicable to any structural dynamic model solved with AI agents:

1. **Information equivalence and cross-model invariance.** Every physical primitive of $\mathcal{E}$ (demand curvature, input cost shares, shock persistence and dispersion, repricing fees, and intertemporal price drift) is translated losslessly so the AI agent holds the exact same objective information set as the theoretical benchmark. The finalized prompt text is frozen verbatim across all evaluated model families, with zero vendor-specific wording adjustments.
2. **Strip the solver.** All mathematical objects internal to the rational expectations solver are deliberately excluded from the prompt: the subjective discount factor $\beta$, household utility functions, the static optimal markup formula $p^* = \frac{4}{3} mc$, the Kalman gain $K_S$, and the latent posterior $\hat{z}_t$. Intertemporal trade-offs and trend extraction must arise endogenously from the manager's long-run business perspective rather than from textbook formulas.
3. **Role-native framing and continuous action spaces.** The system prompt is structured as the owner-manager's permanent operating ledger, while the user prompt takes the form of a monthly pricing brief from the finance and sales team. Rather than forcing agents to choose from a coarse discrete percentage menu, agents output any continuous dollar list price. As we verify in Section 6.2, coarse percentage menus both inflate theoretical monetary non-neutrality through quantization error and induce psychological percentage-matching heuristics.
4. **Tabularization of nonlinear mappings.** Instead of presenting an isoelastic demand elasticity $\theta = 4$ in algebraic form, we tabulate the exact CES demand curve $y = 1{,}000 \cdot (p / 100)^{-4}$ across seven concrete price points from \$85 (about 1,920 units) through \$100 (1,000 units) to \$115 (about 570 units), alongside the exact proportional shift rule for aggregate market demand $Y_t(c_t)$. This preserves both local slope and global profit curvature without triggering algebraic power calculations.
5. **De-econometricization of stochastic processes.** Econometric jargon such as AR(1), white noise, state-space decomposition, and autocorrelation is replaced by multi-horizon empirical quantiles familiar to business practitioners. Idiosyncratic shocks ($\rho_a = 0.70, \sigma_\varepsilon = 0.0415$) are stated as two-thirds of monthly cost surprises falling within 4% and 19 out of 20 within 8%, with roughly 30% wearing off in one month, two-thirds in three months, and full reversion within six months. Persistent-transitory market inflation ($\mu = 0.0028, \rho_z = 0.99, \sigma_u = 0.000324, \sigma_\eta = 0.0060$) is expressed through its 3.4% long-run annual mean, $\pm 0.6$ and $\pm 1.2$ percentage-point temporary single-month swings (explicitly stating that single-month jumps do not carry over), 1.3 and 2.5 percentage-point annual drift bands, and 0.6% to 6.1% multi-decade range.
6. **Zero academic labels and zero pre-computed cues.** Terms that can activate memorized academic literature ("menu cost," "inaction band," "Kalman filter," "Phillips curve," or named historical episodes) are banned, as are derived summary statistics in the monthly brief such as "your current price is 5% below the static optimum." Each brief reports only four raw operating facts: current list price relative to the \$100.00 market average, aggregate market spending relative to normal, current unit cost relative to \$75.00, and the \$0 versus \$2,117 rollout fee.
7. **Elimination of Gricean experimenter-demand spotlights.** Under Gricean pragmatics, placing a conditioning variable under a salient header such as `# Special condition` signals to the agent that the experimenter expects immediate action in response to that condition (a mechanism closely related to focalism in Gui and Toubia, 2025). All conditioning inflation outlooks and upcoming cost notices are therefore integrated as plain, uniform inline entries inside the standard monthly brief.
8. **Effective reasoning-budget alignment and pre-deployment audit.** Vendor reasoning labels (such as "low" versus "medium") correspond to vastly different token budgets across model families, and excessive reasoning compute can push an agent back into hand-solving deterministic Bellman approximations. Cross-family comparisons must therefore align effective reasoning effort and pass a three-step pre-deployment audit: automated zero-leakage scanning, lossless archiving of full chain-of-thought traces confirming zero Bellman-solver reversion, and objective rule-comprehension checks.
9. **Numeraire scale-invariance and left-digit barrier audit.** Expressing a dimensionless model at a round \$100.00 competitor average can conflate genuine competitor-relative anchoring with left-digit psychological barriers (reluctance to cross \$100). Every protocol must therefore pair the baseline numeraire with a proportional non-round rescaling. We scale all nominal prices, unit costs, and rollout fees by $0.834$, shifting the market average to \$83.40, normal unit cost to \$62.55, and the rollout fee to \$1,766, cleanly distinguishing real economic anchoring from round-number psychology.

Table 1 summarizes the exact one-to-one mapping between the eight mathematical blocks of the Model C Bellman equation (18) and the corresponding paragraphs of the SNPP prompt, together with the solver elements deliberately stripped under Principle 2. Verbatim English prompt templates appear in Appendix B.

**Table 1: One-to-One Structural Mapping Between the Bellman Equation and the SNPP Business Brief**

| Block | Mathematical Object in Model C (Eq. 18) | SNPP Natural-Language Representation |
| :--- | :--- | :--- |
| 1. Horizon and option to wait | Infinite-horizon value $V(\cdot)$, monthly timing $t=0,1,\dots$ | Typical U.S. owner-manager running the business for the long haul; pricing reviewed every month with no annual lock-in (hold now, adjust later). |
| 2. Action space and menu cost | $d_t \in \{0,1\}$, continuous $p_t \in \mathbb{R}_{++}$, fixed cost $\Psi(c_t) d_t$ | Hold current dollar list price at \$0, or set any new dollar list price and pay a one-time \$2,117 rollout fee (catalogs, billing, quotes, account notices, management time). |
| 3. Revenue and CES demand | $Y_t(c_t) e^{(1-\theta)\tilde{p}_t}$ with $\theta = 4$ | Normal sales of 1,000 units at \$100.00 (\$100,000 revenue); exact 7-point price-volume table (\$85 for 1,920 units to \$115 for 570 units) plus proportional shifts with overall market spending. |
| 4. Roundabout input costs | $mc_t = \kappa \omega^{1-s_m} e^{(1-s_m)c_t - a_t}$, $s_m = 0.70$ | Normal unit cost \$75.00: roughly 70% outside vendor bills tracking general market prices, and 30% payroll moving proportionally with overall market business strength. |
| 5. Idiosyncratic productivity | $a_{t+1} = 0.70 a_t + \varepsilon_{t+1}$, $\sigma_\varepsilon = 0.0415$ | Own-shop monthly cost surprises (2/3 under 4%, 19/20 under 8%), equally likely up or down; ~30% fades in 1 month, ~2/3 in 3 months, back near \$75.00 after 6 months. |
| 6. Relative-price drift | $\tilde{p}_{t+1}^- = \tilde{p}_t - \pi_{t+1}$ | Holding a fixed dollar price while competitors raise prices with general inflation leaves the firm cheaper next month (e.g., 0.3% monthly inflation puts a \$100.00 price 0.3% under market). |
| 7. Persistent-transitory inflation | $\Delta \log S_t = z_t + \eta_t$, $\rho_z = 0.99$, $\sigma_\eta = 0.0060$ | Long-run market price pace ~3.4%/yr; choppy single-month swings ($\pm 0.6$ / $\pm 1.2$ pp) do not carry over; slow underlying trend shifts $<1.3$ / $<2.5$ pp per year and is never observed directly. |
| 8. Current state and output | Input $(a_t, \tilde{p}_t^-, c_t, \mathcal{H}_t^{\text{obs}})$; output $(F_t, q_t, d_t, p_t)$ | Monthly finance/sales brief listing four raw operating numbers plus either an inline inflation outlook (Mode A) or monthly inflation history (Mode B); structured JSON output only. |
| *Stripped solver elements* | $\beta = 0.96^{1/12}$, utility $U$, $p^* = \frac{4}{3}mc$, $K_S = 0.0441$, $\hat{z}_t$ | *Strictly omitted from all prompts; never disclosed to or computed for the AI agent.* |

### 4.3 Dual-Mode Identification and Two-Type CES Mixture Calibration

A central empirical question in macroeconomics is whether anomalies in aggregate price adjustment stem from distorted inflation expectations or from non-rational pricing rules conditional on expectations. Following the uncoupled elicitation strategy of He and Pástor (2026) and the belief-versus-action distinction highlighted experimentally by Gorodnichenko and Heil (2026), our protocol separates these two channels using two distinct query modes built on the identical system prompt:

- **Mode A (Conditional Pricing).** The user brief provides a neutral inline planning assumption for 12-month market inflation (for example, 3.4%, 6.0%, or 10.0%) and requests only `{"adjust_price", "new_price_usd"}`. Comparing Mode A decisions against the rational Bellman policy evaluated at the identical inflation expectation cleanly isolates pure pricing-rule departures (such as wider inaction bands, competitor price anchoring, or asymmetric margin protection).
- **Mode B (Joint Forecast and Pricing).** The user brief omits any planning assumption and instead reports the recent sequence of monthly realized headline market inflation rates. The manager jointly outputs `expected_inflation_12m_pct`, `inflation_probs_7bins`, `adjust_price`, and `new_price_usd`. Comparing Mode B against Mode A and against Model D rational Kalman forecasts decomposes aggregate macroeconomic differences into expectation-formation departures and pricing-rule departures.

**Two-type heterogeneous CES mixture calibration.** In our benchmark rational and behavioral models, matching Nakamura and Steinsson's (2010) median monthly adjustment frequency of 8.70% requires calibrating the single menu-cost parameter $\psi_{\text{rev}}$. Because we hold the physical rollout cost fixed across models at the calibrated economic benchmark (avoiding artificial menu-cost distortions), an individual uncalibrated AI persona may adjust either more or less frequently than 8.70% per month. We address this in two transparent ways. First, for every single-persona AI economy, we report uncalibrated outcomes directly alongside a **frequency-matched rational expectations benchmark** whose menu cost is solved specifically to match that AI economy's endogenous adjustment frequency, isolating behavioral effects from pure frequency effects. Second, mirroring the regular-versus-impatient mixture of Coppola and Schaab (2026) and the theory-grounded persona mixtures of Manning and Horton (2026), we construct a two-type CES general equilibrium economy mixing a fraction $1 - \lambda$ of *regular* managers ("typical US business owner and general manager") with a fraction $\lambda$ of *proactive* managers (identical physical environment and costs, differing only in a two-sentence opening framing the manager as proactive about protecting margins). Choosing the single population share $\lambda \in [0, 1]$ solely to match the 8.70% steady-state monthly price-change frequency pins down the entire economy with zero degrees of freedom for all untargeted micro statistics, monetary IRFs, expectation regressions, asymmetric cost pass-through, and policy counterfactuals.

### 4.4 Identification Safeguards Against Recent Methodological Critiques

Recent econometric and behavioral evaluations identify four serious threats to substituting LLM outputs for human economic behavior. Our structural design confronts each directly.

First, **memorization and lookahead contamination** (Lopez-Lira, Tang, and Zhu, 2025; Gao, Jiang, and Yan, 2026) render historical backtesting of LLM forecasts fundamentally non-identified whenever prompts contain real calendar dates, named companies, or recognizable historical inflation episodes. In our economy, every firm is anonymous, every time period is relative ("last month," "2 months ago"), and every aggregate series is newly simulated from the synthetic state-space process (13) or (24). Realized future outcomes do not exist in any pretraining corpus, reducing lookahead propensity identically to zero by construction.

Second, **non-classical measurement error and within-group variance compression** (Nagel, Tseng, and Xiu, 2026) represent the sharpest empirical challenge to synthetic expectation proxies. Nagel, Tseng, and Xiu (2026) document three distinct distortions: missing contemporaneous market signals create level gaps; non-classical error flips the Coibion and Gorodnichenko (2015) consensus slope from $+2.162$ to $-0.244$ in analyst EPS forecasts; and within-group survey variance collapses to 2.4% to 58.0% of human variance, accompanied by heavy piling into middle response categories. Our architecture addresses the first two sources directly. The AI manager receives the exact complete observable state of the synthetic economy, leaving zero missing market covariates, and continuous dollar pricing plus continuous percentage forecasts eliminate categorical middle-option traps. Our Model D results in Section 6.3 also independently confirm Nagel, Tseng, and Xiu's (2026) variance-compression mechanism: a homogeneous single-persona AI panel produces negative consensus updating ($\beta_{\text{CG}} < 0$) alongside individual overreaction because identical managers lack cross-sectional attention dispersion. Predict-then-debias regression adjustments require human validation data from the target policy regime and are therefore unavailable for novel macroeconomic counterfactuals. Instead, our framework explicitly discloses this homogeneous-panel boundary and addresses cross-firm dispersion through structural type mixtures and planned multi-family ensembles.

Third, **absence of an internal macroeconomic world model** (Anesti, Hill, and Joseph, 2026; Vafa et al., 2025) invalidates using LLMs to predict general equilibrium outcomes directly in reduced form. In our framework, the LLM never predicts aggregate output, industry pass-through, or market-clearing inflation; it makes only local firm-level pricing and forecast choices while our external general equilibrium engine enforces roundabout input linkages and CES market clearing exactly.

Fourth, **prompt focalism and hyper-rationality in incentivized tasks** (Gui and Toubia, 2025; Chen et al., 2023; Park et al., 2026) show that subtle cueing or excessive test-time optimization can distort synthetic behavior away from realistic human heuristics. While He et al. (2026) find that higher test-time reasoning compute improves financial return prediction, our menu-cost setting reveals the opposite failure mode: excessive reasoning effort (`17,000` to `29,000` thinking tokens) induces models to hand-solve deterministic Bellman approximations while omitting stochastic waiting-option value. SNPP Principles 7 and 8 directly neutralize both distortions through Gricean spotlight elimination, effective reasoning-budget alignment, and 100% lossless chain-of-thought auditing. Together with embedding the LLM inside explicit economic theory as urged by Graeber and Roth (2026) and adopting transparent failure-mode reporting as urged by Charness, Jabarian, and List (2025), these safeguards establish a reproducible, falsifiable protocol for structural macroeconomics with AI agents.

---

## 5 Calibration, Numerical Verification, and Theoretical Benchmarks

Before evaluating synthetic AI price-setters, we calibrate the physical environment $\mathcal{E}$, verify exact consistency with Nakamura and Steinsson (2010, 2021), audit our high-dimensional numerical solvers, and map out the quantitative trade-off frontier across all five pure-theory general equilibrium benchmarks. Every statistic reported in this section is verified under our audited GE-v4 numerical suite.

### 5.1 Calibration and Audit of the Nakamura and Steinsson (2010) Benchmark

Table 2 reports the complete parameter calibration for our monthly U.S. economy. All preference, demand, roundabout production, and idiosyncratic shock parameters are taken directly from the single-sector median calibration of Nakamura and Steinsson (2010, Table I and Section III): $\beta = 0.96^{1/12} \approx 0.9966$, $\gamma = 1$, $\psi = 0$, $\theta = 4$ (implying a 33.3% frictionless markup), steady-state labor supply $L^* = 1/3$, intermediate-input cost share $s_m = 0.70$, idiosyncratic productivity persistence $\rho_a = 0.70$, idiosyncratic innovation standard deviation $\sigma_\varepsilon = 0.0415$, and long-run monthly nominal demand drift $\mu = 0.0028$ (3.36% annualized).

**Table 2: Benchmark Model Parameters (Monthly Frequency)**

| Parameter | Description | Value | Source / Calibration Target |
| :--- | :--- | :---: | :--- |
| **Shared Macroeconomic and Production Primitives** | | | |
| $\beta$ | Monthly discount factor | $0.96^{1/12}$ | 4% annual real interest rate; NS (2010) |
| $\gamma, \psi$ | Risk aversion; inverse Frisch elasticity | $1.0, \; 0.0$ | Log utility, indivisible labor; NS (2010) |
| $\theta$ | Dixit-Stiglitz elasticity of substitution | $4.0$ | 33.3% static markup; NS (2010) |
| $L^*$ | Flexible-price steady-state labor supply | $1/3$ | Pins down labor disutility $\omega$; NS (2010) |
| $s_m$ | Roundabout intermediate-input share | $0.70$ | 2002 BEA Use table; NS (2010) |
| $\rho_a, \sigma_\varepsilon$ | Idiosyncratic productivity AR(1) and SD | $0.70, \; 0.0415$ | Matches ~8.5% median $|\Delta p|$; NS (2010) |
| $\mu$ | Long-run nominal demand growth | $0.0028$ | 3.36% annualized U.S. trend; NS (2010) |
| **Persistent-Transitory Nominal Demand (Model C)** | | | |
| $\rho_z$ | Trend persistence (baseline / alt.) | $0.99 \; (0.90)$ | Near-random-walk baseline (Stock-Watson) |
| $\sigma_u$ | Monthly trend innovation SD | $0.0003236 \; (0.0010)$ | Constant 2.75%/yr unconditional trend SD |
| $\sigma_\eta$ | Monthly transitory demand shock SD | $0.0060$ | Matches U.S. nominal GDP noise ($K_S = 0.0441$) |
| **Calibrated Menu Cost and Alternative Benchmarks** | | | |
| $\psi_{\text{rev}}$ | Menu cost / steady-state gross revenue | $0.021326$ | Matches 8.700% Young monthly freq. (`re_rho099`) |
| $\theta_{\text{diag}}, J$ | Diagnostic weight and reference lag | $0.5, \; J \in \{1, 3\}$ | BGMS (2020); L'Huillier, Singh, and Yoo (2024) |
| $m_q \; (m_{\text{cog}})$ | Cognitive discounting (quarterly / monthly) | $0.85 \; (0.9473)$ | Gabaix (2020) standard quarterly benchmark |
| $z_L, z_H; p_{LL}, p_{HH}$ | Two-state Markov regimes and persistence | $3.36\%, 9.36\%; 0.992, 0.976$ | Anchored vs. high-inflation check ($\psi_{\text{rev}} = 0.0222$) |

For our Model C persistent-transitory decomposition (Equation 13), we calibrate two persistence specifications holding the unconditional annualized standard deviation of the latent trend fixed at $\sigma_{z,\infty} = 2.75\%$ and transitory monthly noise fixed at $\sigma_\eta = 0.0060$: an auxiliary mean-reverting specification (`re_base_rho090`, $\rho_z = 0.90, \sigma_u = 0.0010, K_S = 0.0944$) and our primary near-random-walk specification (`re_rho099`, $\rho_z = 0.99, \sigma_u = 0.0003236, K_S = 0.0441$). We adopt $\rho_z = 0.99$ as the primary baseline for an explicit economic reason: under $\rho_z = 0.90$, strong mean reversion pulls rational trend beliefs back toward 3.36% even during a sustained 9.36% inflation episode, capping pre-disinflation beliefs at 6.42% and collapsing the unannounced 6 percentage-point disinflation sacrifice ratio to nearly zero (`0.0056`). Under $\rho_z = 0.99$, trend beliefs track up to 8.28% prior to disinflation, generating realistic post-disinflation recessions (peak-to-trough output drop of 1.21 percentage points and 60-month sacrifice ratio of `0.315`). Across every theoretical variant, $\psi_{\text{rev}}$ is the sole free parameter calibrated inside the model, solved to hit Nakamura and Steinsson's (2010) median U.S. monthly price-change frequency of $8.700\% \pm 0.002\text{ pp}$.

**Verification of Nakamura and Steinsson (2010, 2021) and replication code audit.** Table 3 reports our exact four-way replication of Models A and B against the 2021 erratum official MATLAB code executed in MATLAB R2024a alongside our Python solver. Executing the official MATLAB scripts verbatim reproduces all eight Table VI entries to four decimal places, confirming that cross-sector heterogeneity and intermediate inputs each roughly triple monetary non-neutrality and that the single-sector median economy ($s_m = 0.70$, $V(C_t) = 0.6532 \times 10^{-4}$) captures 95.3% of the 14-sector economy ($0.6854 \times 10^{-4}$).

**Table 3: Verification of Nakamura and Steinsson (2010, 2021 Erratum) Benchmarks and Code Audit ($V(C_t) \times 10^4$)**

| Specification | $s_m$ | Erratum Table VI | MATLAB R2024a Verbatim | Python Verbatim | MATLAB 3-Fix Exact | Monthly Freq. / Mean $|\Delta p|$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Single-sector mean (21.1%) | 0.00 | 0.0597 | 0.0597 | 0.0604 | 0.0593 | 20.18% / 8.40% |
| Single-sector mean (21.1%) | 0.70 | 0.1714 | 0.1714 | 0.1759 | 0.1763 | 21.10% / 8.46% |
| Single-sector median (8.7%) | 0.00 | 0.2648 | 0.2648 | 0.2690 | 0.2675 | 8.67% / 8.49% |
| **Single-sector median (8.7%)** | **0.70** | **0.6532** | **0.6532** | **0.6649** | **0.6513** | **8.75% / 8.46%** |
| 6-sector multisector GE | 0.00 | 0.1362 | 0.1362 | 0.1354 | 0.1391 | 21.30% / 9.91% |
| 6-sector multisector GE | 0.70 | 0.4571 | 0.4571 | 0.4483 | 0.4728 | 20.96% / 9.90% |
| 14-sector multisector GE | 0.00 | 0.1850 | 0.1850 | 0.1856 | 0.1856 | 21.17% / 9.85% |
| **14-sector multisector GE** | **0.70** | **0.6854** | **0.6854** | **0.6854** | **0.6854** | **21.04% / 9.88%** |

*Notes:* Following official NS (2010) reporting conventions, single-sector rows report simulated output variance (`SimboG1S`) and multisector rows report stationary-distribution variance (`VarFromQ`). In a separate refined-grid audit of the 14-sector $s_m = 0.70$ exact model doubling `rpgridsize` from 400 to 800, the discrepancy between $V_Q$ and $V_{\text{Sim}}$ shrinks by 78%, from $0.6854$ vs. $0.5548$ to $0.6177$ vs. $0.5885$ (exact convergence with zero grid moves).

Our line-by-line audit of the 2021 erratum MATLAB code uncovered three subtle implementation artifacts (detailed in Appendix A.2): (i) when $s_m > 0$, `ge1Basic.m` and `geNBasic.m` accidentally coded gross output $Y_t = C_t + M_t$ as `exp(rad + m)` (the product $C_t M_t$, scaling profits down by a factor of roughly 54 so that the official parameter $K = 0.00735$ actually corresponds to a true menu cost of 1.99% of steady-state gross revenue); (ii) `CalculateGradInd.m` subtracted contemporaneous `G(i)` rather than next-period inflation `G(j)` inside the matrix index of the stochastic discount factor; and (iii) policy extraction in `VFIterationGEBasic.m` multiplied an already-discounted continuation value by an extra $\beta$. Re-running MATLAB R2024a with all three corrected confirms that Nakamura and Steinsson's (2010) substantive macroeconomic findings are highly robust: the 14-sector variance stays at $0.6854 \times 10^{-4}$ and the single-sector median variance shifts by only $-0.29\%$ to $0.6513 \times 10^{-4}$. However, correcting the gross-output identity is vital for our AI experiments so that firms' dollar revenues, unit costs, and \$2,117 rollout fees (2.12% to 2.13% of monthly gross sales per price adjustment, or just 0.19% of total revenue unconditionally at an 8.70% monthly adjustment frequency) obey exact economic accounting.

### 5.2 Numerical Architecture and Convergence Audits

Solving four-dimensional heterogeneous-firm general equilibrium models with near-unit-root belief persistence ($\rho_z = 0.99$) poses demanding numerical accuracy challenges. Our GE-v4 solver operates on a standard grid of $(n_z, n_{\text{rad}}, n_a, n_{\tilde{p}}) = (21, 51, 31, 201)$ states (6.67 million grid points), discretizing idiosyncratic productivity $a_t$ via Tauchen (1986), using 9-point Gauss-Hermite quadrature for aggregate innovations, parabolic sub-grid optimization for continuous reset prices, and a 401-point non-stochastic Young (2010) histogram during outer Krusell-Smith iteration (refined to 641 points for impulse responses and transitions). Four verification checks confirm high numerical precision:

1. **Zero-diffusion simulated Young Krusell-Smith engine.** Projecting the joint macro state $(\hat{z}_t, c_t)$ onto a discrete 4D distribution grid via bilinear interpolation introduces severe numerical diffusion under $\rho_z = 0.99$, inflating the ergodic standard deviation of trend beliefs from its analytical value of 2.301%/year to 5.152%/year and piling 3.08% of probability mass onto truncated grid boundaries. Replacing grid projection with four moment-matched antithetic continuous macro trajectories (8 paths $\times$ 600 effective months) paired with exact period-by-period Young histogram clearing eliminates diffusion completely: all eight GE-v4 variants achieve $\text{SD}(\hat{z}) = 2.296\%/\text{year}$ with `0.0000` boundary mass, Den Haan (2010) unreset simulation accuracy $R_\pi^2 \in [0.9983, 0.9991]$ and $R_c^2 \in [0.9977, 0.9991]$, and variance ratio $\text{Var}^{\text{KS}}(C) / \text{Var}^{\text{Act}}(C) \in [0.997, 0.999]$.
2. **Super-fine grid convergence (3.23$\times$ density).** Re-solving `re_rho099` and `cog_mq085` on a `31 × 65 × 41 × 261` grid (21.56 million states) moves `re_rho099` output variance by $+1.39\%$ ($0.5828 \to 0.5909 \times 10^{-4}$), 36-month monetary CIR by $-0.0068$ ($-0.47\%$), and exact MIT $+10\%$ impact pass-through by $+0.27$ percentage points; for `cog_mq085`, output variance shifts by $-0.25\%$ and the 60-month disinflation sacrifice ratio changes by `0.0000`.
3. **Large-panel verification (20,000 firms).** Simulating 20,000 discrete firms over 600 months under identical aggregate shocks produces period-by-period correlations of $r_c = 0.9977$ (output) and $r_\pi = 0.9968$ (inflation) with our non-stochastic Young engine (monthly RMSE `0.026%` for inflation and `0.053%` for real output).
4. **Independent-path endogenous forecast orthogonality and exact MIT transitions.** Using 32 genuinely independent 1,500-month paths (48,000 effective months, avoiding the 1.53$\times$ standard-error downward bias introduced by antithetic pairing in second-moment regressions), exact endogenous GE rational expectations satisfy forecast orthogonality cleanly (`re_rho099` quarterly $\beta_{\text{CG}}^{\text{GE}} = +0.0102$, $t = +0.46$; forecast-error slope on real output gap $+0.0077$, $t = +0.11$). By contrast, naively substituting exogenous nominal demand growth $\Delta \log S$ for endogenous GE inflation produces a large spurious slope of $+1.177$ because it omits mean-reverting real output adjustments $c_t - \mathbb{E}_t c_{t+12}$. Likewise, our exact normalized sequence-space MIT solver (Equation 20, converging to Krylov residual $< 10^{-6}$ across all variants) corrects a $-9.1$ to $-10.1$ percentage-point downward bias in $+10\%$ cost pass-through that arises when extrapolating the steady-state Krusell-Smith surface outside its ergodic support.

### 5.3 The Behavioral Trade-Off Frontier Across Five Pure-Theory Benchmarks

Table 4 brings together all eight solved GE-v4 general equilibrium models across the full battery of macroeconomic, expectation, asymmetric pass-through, and pre-announcement metrics. All variants share the exact same physical environment and match the identical 8.700% steady-state monthly adjustment frequency.

**Table 4: Quantitative Theoretical Benchmarks Across Eight Solved GE-v4 Models (Calibrated to 8.70% Monthly Frequency)**

| Variant | $\psi_{\text{rev}}$ | $V(C)\times 10^4$ (Cont. / 11-pt) | Mon. CIR 36m / 180m (HL) | MIT $\pm 10\%$ $h_0$ PT (Ratio) | MIT $\pm 5\%$ $h_0$ Ratio | C2 Pre-Ann. 3m (Cont. / 11-pt) | Endog. GE CG $k=3$ ($t$-stat) | Model D $k=3$ $\beta_{\text{CG}}$ / $\beta_{\text{ind,FE}}$ | Werning Fixed-$S_t$ / Fixed-$C_t$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `re_ns2010_nested` ($\rho_z=0$) | 0.020604 | 0.640 / 0.685 | 3.622 / 3.616 (2.99m) | 63.6% / 47.5% (1.34$\times$) | 1.14$\times$ | +1.553 / +1.591 | +0.005 ($-0.05$) | N/A | N/A |
| `re_base_rho090` ($\rho_z=0.90$) | 0.021384 | 0.710 / 0.777 | 2.450 / 2.433 (2.40m) | 62.8% / 46.7% (1.35$\times$) | 1.15$\times$ | +1.554 / +1.624 | +0.001 ($-0.17$) | +0.601 / $-0.008$ | 0.945 / 1.128 |
| **`re_rho099` (Primary RE)** | **0.021326** | **0.594 / 0.648** | **1.454 / 0.939 (2.51m)** | **62.8% / 46.7% (1.34$\times$)** | **1.14$\times$** | **+1.546 / +1.623** | **+0.010 (+0.46)** | **+0.601 / $-0.008$** | **0.645 / 0.793** |
| `diag_theta05` ($\theta_{\text{diag}}=0.5, J=1$) | 0.021351 | 0.572 / 0.626 | 1.425 / 0.921 (2.50m) | 62.8% / 46.7% (1.35$\times$) | 1.14$\times$ | +1.551 / +1.624 | $-0.078$ ($-5.89$) | +0.326 / $-0.198$ | 0.645 / 0.793 |
| `diag_theta05_J3` ($\theta_{\text{diag}}=0.5, J=3$) | 0.021380 | 0.544 / 0.595 | 1.371 / 0.887 (2.31m) | 62.8% / 46.7% (1.35$\times$) | 1.15$\times$ | +1.554 / +1.624 | $-0.172$ ($-16.07$) | +0.059 / $-0.318$ | 0.646 / 0.793 |
| `cog_mq085` ($m_q=0.85$) | 0.021219 | 0.747 / 0.830 | 2.083 / 1.608 (2.76m) | 58.0% / 41.3% (1.40$\times$) | 1.16$\times$ | +1.266 / +1.312 | +0.467 (+15.11) | +1.172 / +0.343 | 0.801 / 0.969 |
| `diag_cog_05_085` (0.5, 0.85) | 0.021235 | 0.727 / 0.810 | 2.059 / 1.592 (2.76m) | 58.0% / 41.3% (1.40$\times$) | 1.16$\times$ | +1.268 / +1.310 | +0.342 (+12.22) | +0.816 / +0.055 | 0.801 / 0.970 |
| `diag_cog_10_085` (1.0, 0.85) | 0.021255 | 0.707 / 0.791 | 2.041 / 1.582 (2.76m) | 57.9% / 41.3% (1.40$\times$) | 1.16$\times$ | +1.269 / +1.314 | +0.217 (+8.53) | +0.484 / $-0.164$ | 0.801 / 0.969 |

*Notes:* All eight models have Den Haan $R_\pi^2 \ge 0.9983$, $R_c^2 \ge 0.9977$, and steady-state mean $|\Delta p| \in [8.66\%, 8.78\%]$ with fraction of increases $\in [67.6\%, 69.2\%]$ and price-change kurtosis near 1.32. Monetary CIR reports cumulative real output response (in shock-size multiples) to a $+1\sigma_\eta$ transitory nominal demand shock using the 641-point smooth Young engine. Model D columns report large-sample ($T=4{,}800$) fixed-horizon quarterly regression slopes under the default private-signal specification (finite-sample $T=240$ matched-$\rho_z$ values follow the exact same sign ranking).

Four central theoretical findings emerge from Table 4.

**1. Structural trade-offs among parametric behavioral relaxations.** Placing diagnostic expectations and cognitive discounting inside one calibrated general equilibrium menu cost economy reveals an acute trade-off across empirical targets. Single-parameter diagnostic expectations (`diag_theta05` and especially the quarterly lag `diag_theta05_J3`) succeed cleanly on individual forecast overreaction, generating $\beta_{\text{ind,FE}} = -0.198$ ($J=1$) and $-0.318$ ($J=3$) in Model D and $\beta_{\text{CG}}^{\text{GE}} = -0.172$ ($t = -16.07$) in endogenous general equilibrium. Yet overreacting to nominal news pushes firms across their adjustment thresholds faster, weakening 36-month monetary non-neutrality below RE (`1.371` vs. `1.454`, real output variance `0.544` vs. `0.594`) and leaving C2 pre-announced cost front-running completely unattenuated (`+1.554 pp`).

Single-parameter cognitive discounting (`cog_mq085`) flips every sign. By dampening expected continuation-value shifts, it raises 36-month monetary CIR by **43.3%** (`2.083` vs. `1.454`; 180-month CIR by **71.3%**, `1.608` vs. `0.939`), increases real output variance to `0.747 × 10^-4`, and reduces C2 pre-announced excess inflation by **18.1%** (`+1.266 pp` vs. `+1.546 pp`). However, cognitive discounting pushes forecast regressions sharply into the wrong direction, producing strong individual underreaction in Model D (`+0.343`) and strong positive autocorrelation in endogenous GE (`+0.467`, $t = +15.11$).

Combining both frictions at standard literature values (`diag_cog_05_085`) preserves monetary amplification (`2.059`) and C2 attenuation (`+1.268 pp`), but the opposing expectation biases cancel out in Model D (`beta_ind_FE = +0.055`, statistically failing to reproduce individual overreaction) while remaining strongly positive in endogenous GE (`+0.342`). Doubling the diagnostic weight (`diag_cog_10_085`) restores negative Model D individual slopes (`-0.164`) alongside monetary amplification (`2.041`), yet still hits three hard boundaries. First, endogenous GE forecast errors remain strongly positively predictable (`+0.217`, $t = +8.53$). Second, exact MIT upward-to-downward cost pass-through asymmetry stays strictly capped by CES profit curvature at `1.16×` for $\pm 5\%$ and `1.40×` for $\pm 10\%$ shocks. Third, in our C1 sequential-shock test (one-month versus three consecutive $+0.6\text{ pp}$ inflation surprises), linear diagnostic extrapolation produces a *declining* revision ratio relative to RE (`1.44×` on the first shock falling to `0.95×` by the third), opposite to the state-dependent attention surge documented by Coibion and Gorodnichenko (2015). None of the parametric models raises steady-state price-change kurtosis appreciably above `1.32`, and scalar state equations cannot process natural-language policy announcements.

**2. Three-layer general equilibrium mechanism decomposition.** To separate micro decision rules from general equilibrium feedback, Table 5 decomposes the total shift from `re_rho099` to `cog_mq085` (and `diag_theta05_J3`) into three sequential steps. Layer L1 switches to the behavioral policy function while holding the rational perceived law of motion $G^{\text{RE}}$ and menu cost $\psi^{\text{RE}}$ fixed (retaining contemporaneous $s_m = 0.70$ market clearing). Layer L2 re-equilibrates the perceived law of motion from $G^{\text{RE}}$ to $G^{\text{Beh}}$ at fixed $\psi^{\text{RE}}$. Layer L3 recalibrates $\psi_{\text{rev}}$ to hold the 8.70% steady-state frequency constant.

**Table 5: Three-Layer Mechanism Decomposition of Behavioral General Equilibrium Effects**

| Decomposition Layer | `cog_mq085` $\Delta \text{CIR}_{36\text{m}}$ (Share) | `cog_mq085` $\Delta \text{SR}_{60\text{m}}$ (Share) | `diag_theta05_J3` $\Delta \text{CIR}_{36\text{m}}$ (Share) |
| :--- | :---: | :---: | :---: |
| L0: Rational baseline (`re_rho099`) | $1.454$ | $0.315$ | $1.454$ |
| L1: Direct behavioral rule (fixed $G^{\text{RE}}, \psi^{\text{RE}}$) | $+0.430 \; (68.3\%)$ | $-0.022 \; (47.0\%)$ | $-0.090 \; (108.5\%)$ |
| L2: GE perceived-law feedback ($G^{\text{RE}} \to G^{\text{Beh}}$) | $+0.214 \; (34.0\%)$ | $-0.022 \; (47.6\%)$ | $+0.003 \; (-3.4\%)$ |
| L3: Steady-state frequency recalibration ($\psi^{\text{RE}} \to \psi^{\text{Beh}}$) | $-0.015 \; (-2.3\%)$ | $-0.002 \; (5.3\%)$ | $+0.004 \; (-5.1\%)$ |
| **Total Equilibrium Shift (L3 minus L0)** | **$+0.630 \; (+43.3\%)$** | **$-0.046 \; (-14.6\%)$** | **$-0.083 \; (-5.7\%)$** |

General equilibrium feedback matters substantially. For cognitive discounting, **68.3%** of the 36-month monetary multiplier expansion comes directly from the behavioral pricing rule under contemporaneous clearing, while **34.0%** arises purely from general equilibrium re-equilibration of the inflation perception surface $G$ (and **47.6%** of the drop in the 60-month disinflation sacrifice ratio comes from surface re-equilibration). Menu-cost recalibration is negligible ($-2.3\%$). Because these general equilibrium channels would be invisible in partial equilibrium, evaluating AI price-setters inside a closed market-clearing economy is essential.

**3. Expectation pass-through into current inflation (Werning, 2022).** Perturbing the perceived trend by $+1.0\text{ pp}$ annualized, Table 4 reports two pass-through ratios from 12-month expectations to contemporaneous annualized inflation. Holding nominal expenditure $S_t$ fixed yields `0.645` under RE and `0.801` under Cog. Holding real output $C_t$ fixed as in Werning's (2022) benchmark yields `0.793` under RE and `0.969` under Cog. The higher ratio under cognitive discounting does *not* mean inflation reacts more strongly to trend shocks. Total impact pass-through $\partial \pi^{\text{GE}} / \partial z$ actually falls by **16.8%** under cognitive discounting (from `0.568` to `0.473` at fixed $S_t$, and from `0.734` to `0.601` at fixed $C_t$). The ratio rises only because cognitive discounting compresses subjective 12-month expectation revisions (`0.591 pp` versus `0.881 pp` under RE) even more sharply than contemporaneous price setting.

**4. Anchoring versus de-anchoring: reconciling NS (2010) and Model C.** Table 4 shows a sharp contrast between `re_ns2010_nested` ($\rho_z = 0$) and `re_rho099`. The nested NS (2010) model generates a 36-month monetary CIR of `3.622` with virtually zero negative overshoot (`-0.035`). By contrast, `re_rho099` generates `1.454`, because a positive initial boom (`+2.695`) is offset by a `-1.756` lagged negative tail as mistaken trend optimism unwinds. Our 8.70%-calibrated two-state Markov regime-switching benchmark (Section 3.6, $\psi_{\text{rev}} = 0.0222$, Den Haan $R_\pi^2 = 0.9974, R_c^2 = 0.9975$) reconciles the two numbers. When the economy starts deeply anchored in the low-inflation regime ($p \approx 0.018$), a $+1\sigma_\eta$ nominal shock barely moves high-regime probability ($\Delta p = 0.023$) and yields a 36-month monetary CIR of **`3.839`** (half-life `3.07` months, negative tail `-0.040`), closely matching Nakamura and Steinsson (2010). Once an endogenous six-month rising-inflation equilibrium ramp lifts posterior uncertainty to $p = 0.25$, the identical $+1\sigma_\eta$ shock triggers a sevenfold larger belief revision ($\Delta p = 0.161$). As a result, the 36-month real output multiplier plunges by **49.1%** to **`1.954`** (half-life `1.91` months). Linear near-random-walk learning ($\rho_z = 0.99$) therefore represents a partially de-anchored environment where monetary policy loses potency once firms suspect trend shifts.

### 5.4 Policy Counterfactuals in the Theoretical Benchmarks

Finally, Table 6 summarizes two model-endogenous policy counterfactuals across our calibrated pure-theory economies, establishing exact quantitative baselines before introducing AI price-setters.

**Table 6: Pure-Theory Policy Counterfactuals (GE-v4 Audited Suite)**

| Policy Metric | `re_rho099` | `diag_theta05` ($J=1$) | `diag_theta05_J3` ($J=3$) | `cog_mq085` | `diag_cog_05_085` | `diag_cog_10_085` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Policy A: Unannounced 6 pp Disinflation** | | | | | | |
| Cold-turkey 60m sacrifice ratio (`SR60`) | 0.315 | 0.309 | 0.298 | 0.269 | 0.263 | 0.257 |
| Cold-turkey peak-to-trough drop (pp) | 1.208 | 1.187 | 1.146 | 1.340 | 1.322 | 1.305 |
| Gradual 12m / Cold-turkey `SR60` ratio | 0.880$\times$ | 0.879$\times$ | 0.879$\times$ | 0.784$\times$ | 0.781$\times$ | 0.776$\times$ |
| **Policy B: Exact MIT 10% Permanent Cost Wedge** | | | | | | |
| Lump-sum 24m output drop (`%·yr`) / cushion | 19.30 / 0.704 | 19.30 / 0.703 | 19.30 / 0.703 | 19.02 / 0.976 | 19.02 / 0.977 | 19.02 / 0.978 |
| Unanticipated $4\times 2.5\%$ drop / cushion | 13.88 / 2.372 | 13.88 / 2.373 | 13.88 / 2.374 | 13.58 / 2.667 | 13.58 / 2.669 | 13.58 / 2.671 |
| Pre-announced $4\times 2.5\%$ drop / cushion | 15.37 / 0.882 | 15.37 / 0.882 | 15.37 / 0.882 | 14.95 / 1.296 | 14.95 / 1.297 | 14.95 / 1.298 |
| Ratio vs. lump-sum: Unant. / Pre-ann. (Flex = 0.813$\times$) | 0.719 / 0.796 | 0.719 / 0.796 | 0.719 / 0.796 | 0.714 / 0.786 | 0.714 / 0.786 | 0.714 / 0.786 |

**Policy A (Disinflation speed).** Starting after 120 months of sustained high trend nominal growth ($\mu + 6\text{ pp}$ annualized, with beliefs converged to 8.28%), we compare an abrupt cold-turkey return to $\mu$ against a linear 12-month gradual deceleration without advance announcement. Across all models, gradual disinflation allows beliefs to adjust downward while minimizing overshoot, cutting the 60-month sacrifice ratio by 12.0% under RE (`0.880×`) and by **21.6%** under cognitive discounting (`0.784×`).

**Policy B (Phased versus lump-sum cost or tariff wedges).** Using our exact sequence-space MIT solver (Equation 20), we compare a one-time $+10\%$ permanent primary-cost wedge against four quarterly $+2.5\%$ steps (months 0, 3, 6, and 9). We solve the quarterly phasing path both when steps arrive unexpectedly and when the full schedule is pre-announced at $t = 0$. A permanent $+10\%$ primary-cost wedge lowers flexible-price natural real output permanently by 10%. Over 24 months, this creates a purely mechanical natural output drop of `20.00%·yr` for a lump-sum hike versus `16.25%·yr` for quarterly phasing (mechanical ratio `0.8125`). The economically meaningful quantity is the **nominal rigidity cushion**, defined as how much actual output stays above the lower natural level while prices adjust gradually. Under RE, unanticipated quarterly phasing expands the 24-month cushion more than threefold relative to a lump-sum hike (`2.372` versus `0.704%·yr`), because small $+2.5\%$ steps keep most firms inside their inaction bands. Pre-announcing the entire schedule at $t = 0$, however, induces forward-looking rational firms to front-run prices and erases **62.8%** of that cushion (`2.372 → 0.882%·yr`). Under cognitive discounting, horizon myopia curtails front-running and preserves **46.9%** more nominal rigidity cushion (`1.296` versus `0.882%·yr`). Whether real or AI managers attenuate pre-announced cost shocks like `Cog` or defensively front-run them even faster than `RE` therefore directly determines the macroeconomic cost of pre-announced supply and tariff policies.

---

## 6 Empirical Evaluation Protocol, Causal Ablations, and Cross-Family General Equilibrium Evidence

This section defines the standardized out-of-sample testing battery applied to AI price-setters inside our fixed general equilibrium economy (Section 6.1), presents methodological causal ablations validating the Structured Prompting Protocol (SPP, Section 6.2), reports completed symmetric cross-family Track 1 general equilibrium results across DeepSeek-V4-Pro, Gemini-4-Carbon, and an equal-weighted 50/50 four-type CES ensemble alongside transparent cross-family divergences and robustness audits (Section 6.3), and evaluates symmetric cross-family Track 2 private-signal micro diagnostics and RCT updating weights (Section 6.4).

### 6.1 Out-of-Sample Testing Battery

Following Coppola and Schaab (2026), our primary empirical evaluation focuses on Track 1 (the four-dimensional macro general equilibrium pricing economy without private information), reserving Track 2 (micro private-signal panels) as an auxiliary robustness module. Every AI price-setter economy, whether a single-vendor two-type CES mixture or a four-type cross-family ensemble, is evaluated strictly out of sample on the identical macro and policy domains solved for our four canonical pure-theory benchmarks (`RE`, `CD`, `DE`, and `DE+CD`) and matched two-sector RE benchmarks:

1. **Untargeted steady-state micro pricing distribution and physical cost slope.** Conditioning on at most the single steady-state monthly adjustment frequency (8.70%), we evaluate untargeted mean absolute price changes $|\Delta p|$, the share of price increases, price-change kurtosis (decomposed into mechanical two-sector heterogeneity versus within-type behavioral smoothing following Alvarez, Le Bihan, and Lippi, 2016), and the continuous reset-price slope with respect to aggregate demand (`reset_beta_c`, benchmarked against $1 - s_m = 0.30$).
2. **Three-layer expectation decomposition of monetary non-neutrality.** Under exact CES market clearing $\Phi_t(P_t) = 0$ with $s_m = 0.70$, we evaluate $+0.6\%$ and $+5.0\%$ nominal demand shocks across three expectation layers: **Layer 1 (Frozen $f_{12} = 3.36\%$)** isolating pure static Ss inaction geometry, **Layer 2 (RE-Kalman)** isolating mechanical linear expectation feedback, and **Layer 3 (Coupled C1)** pairing each model's pricing surface with its own threshold attention-switching expectation rule.
3. **High-inflation nonlinearity, Werning expectation pass-through, and common-cost asymmetry.** We test 10% versus 3.36% trend inflation frequency surges and impact Phillips curve steepening (Cavallo, Lippi, and Miyahara, 2024), measure exogenous Werning (2022) expectation pass-through into current inflation under both fixed nominal expenditure ($S$) and fixed output ($C$), and evaluate $\pm 5\%$ and $\pm 10\%$ permanent common-cost shocks (`h0` impact asymmetry and `h239` asymptotic neutrality).
4. **Threshold attention switching, pre-announced cost shocks, and natural-language central bank communication.** We measure C1 sequential inflation-surprise revisions (isolated 1-month blips versus 3-month upward runs), C2 3-month pre-announced $+10\%$ cost shocks inside the inaction band, and a 6 percentage-point general equilibrium disinflation comparing silent tightening, ambiguous gradualist prose, and explicit hawkish central bank commitment.

### 6.2 Methodological Causal Ablations Validating SPP

Before running cross-family general equilibrium grids, we conducted a systematic causal ablation suite (using DeepSeek-V4-Pro with 100% lossless chain-of-thought archiving, supplemented by a 96-call paired DeepSeek-and-Gemini A/B gate validating SPP v4.1 Version B) to verify that each protocol rule prevents measurable econometric distortion. Table 7 summarizes the verified ablation results.

**Table 7: Causal Methodological Ablations Validating the SPP Protocol**

| Ablation Factor | Control / Naive Design | SPP-Compliant Design | Measured Impact |
| :--- | :--- | :--- | :--- |
| 1. Action-space discretization (Pure RE) | Coarse 5-pt / uneven 11-pt `%` menu | Continuous dollar quotes ($K \ge 15$ limit) | Coarse 5-pt inflates RE $\text{CIR}_{36\text{m}}$ by **`+67.9%`**; uneven 11-pt inflates by **`+41.7%`**. |
| 2. Action-space psychology (LLM) | Discrete `%` menu / discrete `$` menu | Free continuous dollar quote | Median thinking tokens drop from **`5,076`** (`%` menu) and **`2,500`** (`$` menu) to **`937–1,242`**, eliminating `%`-matching heuristics. |
| 3. Gricean spotlight header (LLM, paired $n=28$) | Two `# Special condition` header lines | Plain inline inflation outlook line | High-inflation adjustment rate drops **`71.4%` $\to$ `25.0%`**; 36m monetary CIR flips by **`+21.6` points** (**`-15.060` $\to$ `+6.554`**). |
| 4. Effective reasoning budget (LLM) | `HIGH` reasoning (16.9k–28.9k tok) | Effort-aligned `LOW` (DS) / `MEDIUM` (GM) | `HIGH` induces deterministic Bellman hand-solving (`bellman = 1/12` even in clean prose, 71$\times$ token variance); aligned budgets cut Bellman leakage to `1/3,010` total records (`0/656` in Track 2). |
| 5. Numeraire scale audit ($n=24$ & 5-arm $n=50$) | Round \$100.00 competitor average | Proportional 0.834$\times$ (\$83.40 average) | Under normal costs, **52.9%–80.0%** of resets hit exact \$83.40 (\$5-multiples fall **85.7% $\to$ 5.9%**), confirming real competitor anchoring; high-cost cells reset cleanly once $p^* < \$100$. |
| 6. SPP v4.1 Version B gate (DS + GM, $n=96$) | No current-price profit projection line | Exact \$2,133 menu cost + 9-tier table + objective current-status line | Cross-rep price SD drops `\$0.82` $\to$ `\$0.29` (DS) and `\$0.22` (GM), thinking tokens drop `21%–22%`, and Gemini recession (`-6%`) sensitivity unlocks cleanly (`0/96` Bellman mentions). |

Two lessons from Table 7 apply broadly to structural macroeconomics with AI agents. First, prompt pragmatics are first-order macroeconomic determinants. Adding two visually salient `# Special condition` headers acts as a Gricean experimenter-demand spotlight (echoing Gui and Toubia, 2025) that triples high-inflation repricing propensity and flips the sign of aggregate monetary impulse responses by over 21 percentage points. Second, excessive reasoning compute backfires in a dynamic menu-cost setting, in sharp contrast to financial return prediction where test-time reasoning improves Sharpe ratios (He et al., 2026). Chain-of-thought transcripts show `HIGH`-effort models solving deterministic present-value equations while omitting the stochastic waiting-option value of idiosyncratic shocks ($\sigma_\varepsilon = 4.15\%$). Effort-aligned reasoning under SPP v4.1 virtually eliminates solver mentions (`0/1,505` in Gemini and `1/1,505` in DeepSeek across all Track 1 and Track 2 formal records).

### 6.3 Symmetric Cross-Family General Equilibrium Evidence (DeepSeek, Gemini, and 50/50 Ensemble)

Freezing the verbatim SPP v4.1 Version B prompt (\$2,133 exact GE-v4 menu cost, 9-tier CES demand table from \$80/2,440 units to \$120/480 units, $\pm 6\%$ aggregate demand payroll wording, objective current-status gross profit line), we map the symmetric mid-density formal state grid (`172` unique states per persona: `4` inflation expectations `[0%, 3%, 6%, 10%]` $\times$ `3` productivity levels `[-12%, 0%, +12%]` $\times$ `11` price gaps `[-15%, +15%]` at `3%` steps, plus `40` `2×2 ±6%` business-cycle states including `±12%` boundary gaps, uniform `reps = 3`) for both *regular* and *proactive* managers, alongside `145` Module 3 calls (`29` dynamic probes $\times$ `5` repetitions) covering C1 sequential surprises, C2 pre-announced cost shocks, and central bank communication. Total Track 1 collection comprises **2,354 valid lossless records out of 2,354** (`1,177/1,177` for DeepSeek-V4-Pro `LOW` and `1,177/1,177` for Gemini-4-Carbon `MEDIUM`, both with `32,768` output-token ceilings yielding zero missing cells and zero truncations; reconstructed cache cost \$26.00 across all 6 caches, with Gemini 100% pure official 50% Batch API and SHA-256 prompt-cache alignment verified at `2,354/2,354`).

Calibrating a single static proactive share $\lambda_{\text{pro}}$ to match Nakamura and Steinsson's (2010) 8.70% steady-state monthly frequency pins down $\lambda_{\text{pro}} = 0.3908$ for DeepSeek (`3.89%` regular / `16.26%` proactive) and $\lambda_{\text{pro}} = 0.2842$ for Gemini (`5.19%` regular / `17.62%` proactive). Combining both families in an equal-weighted **50/50 four-type cross-family CES general equilibrium ensemble** (`30.46%` DS regular, `19.54%` DS proactive, `35.79%` GM regular, `14.21%` GM proactive) achieves `8.716%` monthly frequency without recalibration (clearing error `1.87e-8`). Table 8 presents the complete out-of-sample Track 1 comparison against our four canonical pure-theory benchmarks and matched two-sector RE controls.

**Table 8: Symmetric Cross-Family Track 1 General Equilibrium Comparison (SPP v4.1 Version B, 172-Cell Grid + 5-Rep Module 3)**

| Core Dimension and Metric (Zero Dynamic Re-Tuning) | RE Benchmark | CD ($m_q=0.85$) | DE ($\theta=0.5$) | DE+CD | DeepSeek-V4-Pro (172-Cell) | Gemini-4-Carbon (172-Cell) | 50/50 Cross-Family Ensemble |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Steady-State Micro Distribution & Cost Slope** | | | | | | | |
| Monthly price-change frequency (%) *(sole target 8.70%)* | 8.68% | 8.68% | 8.67% | 8.67% | **8.70%** ($\lambda=0.391$) | **8.70%** ($\lambda=0.284$) | **8.72%** *(unrecalibrated)* |
| Mean $|\Delta p|$ (%) / Share up (%) *(U.S. ~8.5% / 65–70%)* | 8.78% / 67.6% | 8.74% / 67.9% | 8.78% / 67.6% | 8.74% / 67.9% | **8.58%** / 65.0% | **8.43%** / 66.2% | **8.47%** / 65.8% |
| Price-change kurtosis *(matched 2-Sec RE; % behavioral)* | 1.198 *(1.151)* | 1.200 | 1.197 | 1.201 | **2.084** *(1.377; 75.8%)* | **1.360** *(1.305; 26.3%)* | **1.802** |
| Reset-price demand slope `reset_beta_c` (reg / pro) | 0.300 | 0.300 | 0.300 | 0.300 | 0.168 / 0.216 *(3/14 pairs)* | **0.263 / 0.252** *(8/14 pairs)* | 0.216 / 0.234 |
| **2. Three-Layer Monetary Non-Neutrality (`+0.6%` Shock)** | | | | | | | |
| L1 Frozen $f_{12}$ $\text{CIR}_{36\text{m}}$ *(pure static Ss; 2-Sec RE b30)* | 1.454 | 2.083 | 1.425 | 2.059 | **+4.124** *(4.127)* | **+7.848** *(3.507)* | **+5.993** |
| L2 RE-Kalman $\text{CIR}_{36\text{m}}$ *(Var(C)$\times 10^4$)* | 1.454 *(0.583)* | 2.083 *(0.725)* | 1.425 *(0.561)* | 2.059 *(0.704)* | **-3.396** *(2.192)* | **+0.693** *(1.430)* | **-1.408** *(1.105)* |
| L3 Coupled C1 $\text{CIR}_{36\text{m}}$ *(+0.6% / +5.0% large shock)* | 1.454 | 2.083 | 1.425 | 2.059 | **+2.665** / +0.196 | **+1.266** / -10.784 | **+1.820** / -4.965 |
| Small-to-large impact pass-through (`+0.5%` $\to$ `+5%`, L2) | 23.9% $\to$ 31.6% | 22.1% $\to$ 29.0% | 25.1% $\to$ 33.4% | 23.1% $\to$ 30.7% | **25.6% $\to$ 37.7%** | **20.7% $\to$ 33.8%** | **23.1% $\to$ 35.8%** |
| **3. High Inflation, Expectation Pass-Through & Costs** | | | | | | | |
| 10% trend-inflation frequency surge *(2022 data 2.26$\times$)* | 1.34$\times$ | 1.34$\times$ | 1.34$\times$ | 1.34$\times$ | **1.88$\times$** *(frz 2.07$\times$)* | **1.57$\times$** *(frz 1.58$\times$)* | **1.74$\times$** *(frz 1.84$\times$)* |
| 10% impact Phillips curve steepening (`+1%` shock) | 1.16$\times$ | 1.21$\times$ | 1.14$\times$ | 1.20$\times$ | **1.29$\times$** *(frz 1.36$\times$)* | **1.47$\times$** *(frz 1.57$\times$)* | **1.37$\times$** *(frz 1.45$\times$)* |
| Werning expectation pass-through ($S_{m0}$ / 12m / $C_{m0}$) | 0.645 / N/A / 0.793 | 0.801 / N/A / 0.969 | 0.645 / N/A / 0.793 | 0.801 / N/A / 0.970 | **2.332 / 0.891 / 2.823** | **1.717 / 0.798 / 2.034** | **2.027 / 0.843 / 2.426** |
| Common-cost $h_0$ asymmetry ($\pm 5\%$ / $\pm 10\%$, non-MIT) | 1.13$\times$ / 1.27$\times$ | 1.15$\times$ / 1.28$\times$ | 1.13$\times$ / 1.26$\times$ | 1.15$\times$ / 1.28$\times$ | **1.45$\times$ / 2.00$\times$** | **1.20$\times$ / 1.37$\times$** | **1.33$\times$ / 1.67$\times$** |
| **4. Attention Switching, Pre-Announcements & CB Prose (`reps=5`)** | | | | | | | |
| C1 sequential-shock slope (1m $\to$ 3m up-run vs. RE) | 1.00 $\to$ 1.00 | 0.72 $\to$ 0.72 | 1.50 $\to$ 1.16 | 1.08 $\to$ 0.84 | **0.19 $\to$ 1.75** (9.2$\times$) | **0.92 $\to$ 4.11** (4.5$\times$) | **0.56 $\to$ 2.93** (5.3$\times$) |
| C2 3m pre-announced $+10\%$ interior front-running | 0.0% *(CS +1.55pp)* | 0.0% *(CS +1.27pp)* | 0.0% *(CS +1.55pp)* | 0.0% *(CS +1.27pp)* | **+1.161 pp** | **0.000 pp** | **+0.581 pp** |
| CB hawkish prose `m0` shift *(ambiguous shift)* | Undefined | Undefined | Undefined | Undefined | **-1.48 pp** *(+0.36)* | **-3.34 pp** *(-0.10)* | **-2.41 pp** *(+0.13)* |
| CB 6pp disinflation 60m DiD output gain (`SR60` change) | Undefined | Undefined | Undefined | Undefined | **+0.497 pp-yr** (-37.5%) | **+0.968 pp-yr** (-22.2%) | **+0.686 pp-yr** (-25.5%) |

*Notes:* All LLM and matched two-sector RE figures are solved on the identical `v4.5-plan2-final` Young 2D clearing engine with physical demand-cost slope `beta_c = 0.30` (1-sector RE same-engine kurtosis is `1.151`, versus sealed GE-v4 continuous `1.198`). For pure-theory benchmarks, Table 8 reports realized clearing output variance `act_var_c_x1e4` (`0.583/0.725/0.561/0.704`) and continuous ergodic kurtosis (`1.197–1.201`), whereas Table 4 in Section 5 reports Krusell-Smith perceived-law variance `var_c_x1e4` (`0.594/0.747/0.572/0.727`). Pure-theory common-cost rows report apples-to-apples non-MIT ratios (exact sequence-space MIT ratios are `1.14×/1.34×` for RE and `1.16×/1.40×` for CD). Long-run cost pass-through converges asymptotically to `99.79%–100.05%` across all series by `h = 239` (at `h = 71`, Gemini sits in `99.67%–100.99%` while DeepSeek `-10%` retains a damped wide-band echo at `94.96%`). All three-layer L3 steady states exhibit `0.0%` upper-grid clamping and `w = 1.00` activation on 3- and 6-month persistent trend shocks.

**Four convergent cross-family mechanisms.** Across both model families and the 50/50 ensemble, four structural findings survive symmetric 172-cell evaluation, 5-rep dynamic refinement, and dual independent subagent audits. First, AI price-setters generate **state-dependent non-neutrality through super-unitary expectation sensitivity interacting with threshold attention switching**. Both families respond strongly to expected inflation shifts (Werning fixed-$S$ pass-through `2.33` in DeepSeek, `1.72` in Gemini, `2.03` ensemble, versus `0.65` to `0.80` in pure theory) yet filter isolated one-month inflation blips before shifting sharply on consecutive three-month runs (`0.19` $\to$ `1.75` and `0.92` $\to$ `4.11`, reversing the counterfactual decline of linear diagnostic expectations `1.50` $\to$ `1.16`). The three-layer decomposition exposes why this matters macroeconomically. Under frozen expectations (`L1`), static inaction bands produce substantial real rigidity (`+4.12`, `+7.85`, `+5.99`). Grafting mechanical RE-Kalman updating (`L2`) lets high Werning pass-through trigger sharp expectation overshooting that crushes `CIR36` (`-3.40`, `+0.69`, `-1.41`). Coupling each model with its own noise-filtering C1 rule (`L3`) shields routine `+0.6%` shocks (`+2.67`, `+1.27`, `+1.82`) while allowing `+5%` shocks (`+0.20`, `-10.78`, `-4.97`) and multi-month trend shifts to break the attention threshold and rapidly de-anchor inflation.

Second, **high-inflation nonlinearity breaks both pure-theory ceilings**. At 10% trend inflation, every pure-theory model stalls at a `1.34×` frequency surge and `1.14×` to `1.21×` impact Phillips steepening. DeepSeek, Gemini, and the 50/50 ensemble reach `1.88×`, `1.57×`, and `1.74×` on frequency and `1.29×`, `1.47×`, and `1.37×` on Phillips curve steepening (rising to `1.36×`, `1.57×`, and `1.45×` under fixed expectations), while simultaneously matching the empirical 8.5% U.S. mean absolute price change (`8.58%`, `8.43%`, and `8.47%`). Third, **pre-announced cost front-running remains subdued under SPP v4.1 Version B**. Three-month cumulative interior front-running stands at `+1.161 pp` in DeepSeek and `0.000 pp` across all 45 interior trials in Gemini (`+0.581 pp` ensemble), well below rational expectations' `+1.546 pp` cross-sectional response. Fourth, **central bank natural-language communication delivers large, asymmetric disinflation dividends**. Facing identical 9.36% inflation histories, explicit hawkish commitment cuts `m0` expectations by `-1.48 pp` (DeepSeek) and `-3.34 pp` (Gemini), generating invariant 60-month DiD output gains of `+0.497` and `+0.968` percentage-point-years (`+0.686` avg-path ensemble; `+0.699` heterogeneous-path ensemble) and cutting `SR60` by `37.5%` and `22.2%`. Ambiguous gradualist prose leaves `m0` expectations (`+0.36` and `-0.10 pp`) and sacrifice ratios virtually unchanged from silent tightening.

**Honest cross-family divergences and zero-API robustness audits.** Cross-vendor auditing also documents three important boundaries that would be obscured in any single-model study. First, **microscopic pricing morphology diverges sharply across vendors**. DeepSeek displays strong within-type hazard smoothing (kurtosis `2.084`, with `75.8%` beyond matched two-sector RE `1.377`) and pronounced common-cost rocket-and-feather asymmetry (`2.00×` at $\pm 10\%$). Gemini resembles a sharper forward-looking Ss firm (kurtosis `1.360`, of which `73.7%` arises mechanically from two-sector composition `1.305`, and mild `1.37×` cost asymmetry close to CES curvature), paired with a cleaner demand-cost slope (`reset_beta_c = 0.263 / 0.252` across `8/14` matched pairs, close to $1-s_m = 0.30$). Second, **matched two-sector RE remains a formidable linear-shock benchmark**. While DeepSeek (`+2.67`) and the 50/50 ensemble (`+1.82`) beat one-sector RE (`1.45`) under L3, both sit below same-engine `b = 0.30` matched two-sector RE (`4.13` and `3.51`; DeepSeek exceeds `b = 0.45` matched two-sector RE `2.57`). Third, **all cross-family rankings survive zero-API sensitivity checks**. Replacing `beta_c = 0.30` with each model's empirical `reset_price_slope` preserves 100% of cross-family orderings (`L3 CIR36` rises to `+4.46` for DeepSeek and `+1.61` for Gemini; CB DiD gains rise to `+0.72` and `+1.13` percentage-point-years). Leave-one-rep-out (LOO) checks across all 172 cells on Gemini confirm `91.9%` (`158/172`) unanimous cell agreement for regular managers and `95.9%` (`165/172`) for proactive managers, with `reset_beta_c` varying by at most `0.018` (`0.006` for proactive).

### 6.4 Symmetric Cross-Family Private-Signal Micro Diagnostics (Track 2 Appendix)

To complement our main Track 1 general equilibrium economy and probe the cross-family dispersion critique of Nagel, Tseng, and Xiu (2026) under the exact same frozen SPP v4.1 Version B protocol, we run a symmetric **Track 2 micro private-signal appendix** across both DeepSeek-V4-Pro (`LOW`, `cap = 32,768`, \$1.51) and Gemini-4-Carbon (`MEDIUM`, `cap = 32,768`, 100% pure 50% Batch API, \$4.31). Each vendor faces the identical 32-quarter by 8-firm Model D noisy-signal panel (`256` calls, fixed-target 12-month and Months `+4..+15` forecasts) plus the 12-prior by 3-arm by 2-rep Coibion, Gorodnichenko, and Kumar (2018) randomized public-information experiment (`72` calls), yielding **656/656 lossless records** (zero truncations, zero Bellman mentions, and exact `0.0%` spurious repricing across all 512 Model D firm-quarters). Pooling both families yields a **50/50 16-firm cross-family panel** (`496` evaluated firm-quarter observations), supplemented by two strictly disjoint 8-firm cross-family splits (`DS f0..3 + GM f4..7` and `DS f4..7 + GM f0..3`) with zero duplicated idiosyncratic signal paths. Table 9 compares these micro panels against exact paired pure-theory benchmarks (including finite-window 12-month Bayesian filtering `RE_12m_window`).

**Table 9: Symmetric Cross-Family Track 2 Micro Private-Signal and CGK (2018) RCT Diagnostics (SPP v4.1 Version B)**

| Micro Expectation & RCT Metric (Fixed-Target Primary) | RE Full | RE 12m Window | DE ($\theta=0.5$) | DE+CD | DeepSeek (8 Firms) | Gemini (8 Firms) | 50/50 Cross-Family (16 Firms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Model D Panel Regressions (31 Eval Quarters)** | | | | | | | |
| Individual FE slope $\beta_{\text{ind,FE}}$ *(BGMS 2020)* | +0.009 | -0.121 | -0.193 | -0.297 | **-0.412** | **-0.536*** | **-0.496*** |
| *(Quarter-Clustered `SE_clQ` / Driscoll-Kraay `SE_DK4`)* | *(0.468 / 0.382)* | *(0.360 / 0.316)* | *(0.323 / 0.275)* | *(0.488 / 0.465)* | *(0.288 / 0.193)* | *(0.185 / 0.124)* | *(0.167 / 0.114)* |
| Consensus slope $\beta_{\text{CG}}$ *(CG 2015; emp. +0.40 to +0.80)* | +0.745 | +0.410 | +0.274 | +0.272 | +0.038 | -0.342 | **-0.104** *(roll +0.070)* |
| *(Newey-West L=4 `SE_NW4`)* | *(0.896)* | *(0.735)* | *(0.673)* | *(1.101)* | *(0.875)* | *(0.562)* | *(0.715)* |
| Cross-firm dispersion SD (pp) / Consensus RMSE (pp) | 0.655 / 2.531 | 0.754 / 2.491 | 0.698 / 2.494 | 0.502 / 2.538 | 0.496 / 2.604 | **0.903 / 2.403** | **0.792 / 2.481** |
| **2. CGK (2018, AER) Public-Info RCT (Emp. 0.35–0.55)** | | | | | | | |
| CB target & forecast weight $w_{\text{CB}}$ *(OLS SE)* | N/A | N/A | N/A | N/A | 0.646 *(0.064)* | **0.401** *(0.016)* | **0.489** *(0.038)* |
| Recent 12m CPI report weight $w_{\text{CPI}}$ *(OLS SE)* | N/A | N/A | N/A | N/A | 0.645 *(0.049)* | **0.453** *(0.032)* | **0.517** *(0.037)* |

*Notes:* Fixed-target revisions equal $F_t\pi_{t+1,t+12} - F_{t-3}\pi_{t+1,t+12}$ across 31 evaluated quarters (`248` firm-quarters per 8-firm panel; `496` for the 16-firm 50/50 panel). `SE_clQ` and `SE_DK4` apply the $T/(T-1)$ small-sample correction (`* p < 0.05` under DK4; `*** p < 0.01` under both `SE_clQ` and `SE_DK4`). Disjoint 8-firm cross-family splits with zero duplicated private-signal paths average $\beta_{\text{ind,FE}} = -0.492$ (`-0.440` and `-0.544`) and $\beta_{\text{CG}} = -0.181$. In the 16-firm panel, between-family disagreement accounts for `20.2%` of total cross-firm forecast variance (`family_consensus_corr = 0.735`). For CGK (2018), Gemini passes two one-sided equivalence tests (TOST) strictly inside `[0.35, 0.55]` (`p < 0.006`), and the 24-observation pooled 50/50 panel lands at `0.489` and `0.517` (`0.497` and `0.535` on 12-profile family means). Because DeepSeek's 2-rep control arm exhibits higher sampling variance (`reliability = 0.869`), shared-control errors-in-variables (EIV) correction lowers DeepSeek's weights from `0.646/0.645` to `0.592/0.591` (exogenous 6-month history IV: `0.589/0.639`), while Gemini's EIV-corrected weights remain `0.401/0.453`.

Table 9 draws a clean theoretical boundary for single-shot AI expectation panels. On two of the three micro benchmarks, frozen LLMs succeed endogenously without parameter tuning. Both families exhibit strong individual overreaction ($\beta_{\text{ind,FE}} = -0.412$ in DeepSeek, $-0.536$ in Gemini, and $-0.496$ in the 50/50 cross-family panel, $p_{\text{clQ}} = 0.006$ and significantly more negative than finite-window Bayesian `RE_12m_window` at $p = 0.032$), and both produce partial public-information updating centered inside the Coibion, Gorodnichenko, and Kumar (2018) empirical band (`0.489` to `0.517` pooled). On the third benchmark, however, neither vendor nor the 50/50 cross-family panel reproduces strongly positive consensus underreaction ($\beta_{\text{CG}} = +0.038$ in DeepSeek, $-0.342$ in Gemini, and $-0.104$ pooled, all statistically indistinguishable from zero on `T = 31` overlapping quarters, while preserving a positive consensus-minus-individual gap of `+0.39`). Although cross-family pooling supplies `20.2%` between-family dispersion and lowers consensus forecast RMSE (`2.481 pp`) below both finite-window RE (`2.491 pp`) and full-history RE (`2.531 pp`), handing every simulated firm the identical latest 12-month macro release synchronously at zero attention cost causes common recency overreaction to survive cross-sectional averaging. Reproducing strongly positive consensus stickiness alongside individual overreaction in AI panels therefore requires introducing explicit staggered or costly information updating (Mankiw and Reis, 2002; Coibion and Gorodnichenko, 2015), confirming our primary research architecture that places Track 1 general equilibrium pricing at the center of the paper and treats Track 2 as a diagnostic boundary appendix.

---

## 7 Conclusion

Understanding how firms form inflation expectations and adjust prices under nominal rigidities remains central to monetary economics and policy design. Anchored strictly in Nakamura and Steinsson's (2010, 2021) roundabout-production general equilibrium menu cost framework, this paper makes two linked contributions.

On the theoretical and numerical side, we replicate Nakamura and Steinsson's (2010) single-sector and 14-sector benchmarks and correct three replication-code artifacts. We then extend their single-sector median economy into an audited four-dimensional general equilibrium laboratory with persistent-transitory nominal aggregate demand, zero-diffusion Young (2010) Krusell-Smith clearing, and exact normalized sequence-space MIT transitions. Solving five calibrated rational and behavioral decision rules within this fixed environment reveals a sharp parametric trade-off frontier. Diagnostic expectations reproduce individual forecast overreaction, yet they reduce monetary non-neutrality and leave pre-announced cost front-running unchanged. Cognitive discounting amplifies monetary non-neutrality by 43.3% (with one-third arising from general equilibrium perceived-law feedback) and attenuates pre-announced shocks, but reverses individual forecast regressions into strong underreaction. Two-parameter hybrids either cancel out or remain capped by pure CES profit curvature on asymmetric pass-through and low price-change kurtosis. A calibrated two-state Markov regime-switching benchmark reconciles Nakamura and Steinsson's (2010) high non-neutrality with linear persistent-trend compression, showing that partial de-anchoring cuts monetary multipliers nearly in half (`3.839` to `1.954`).

On the methodological and empirical side, we extend Coppola and Schaab's (2026) structural replacement paradigm from partial-equilibrium household consumption to general-equilibrium firm price-setting, replacing only the Bellman-Kalman operator with frozen pre-trained large language models. We formalize the Structured Prompting Protocol (SPP v4.1) to discipline prompt construction as a measurement instrument. Causal ablations show that removing Gricean framing spotlights and aligning reasoning budgets are first-order macroeconomic requirements, while our dateless synthetic general equilibrium design addresses lookahead, memorization, and measurement-error critiques by construction. Deploying SPP v4.1 symmetrically across DeepSeek-V4-Pro, Gemini-4-Carbon, and an equal-weighted 50/50 four-type CES ensemble (2,354/2,354 lossless Track 1 records across a 172-cell grid and 5-rep dynamic probes, calibrated solely to the 8.70% steady-state frequency) establishes four cross-family structural regularities. Both families match the 8.5% U.S. mean absolute price change (`8.58%`, `8.43%`, and `8.47%` ensemble), combine super-unitary Werning expectation pass-through (`2.33`, `1.72`, `2.03`) with threshold C1 attention switching (`0.19` to `1.75` and `0.92` to `4.11`), break pure-theory high-inflation ceilings on frequency surges (`1.88×`, `1.57×`, `1.74×` versus `1.34×`) and Phillips steepening (`1.29×`, `1.47×`, `1.37×` versus `1.21×`), keep pre-announced cost front-running below rational expectations (`+1.16`, `0.00`, `+0.58 pp`), and deliver large disinflation output gains under explicit hawkish central bank prose (`+0.50` to `+0.97` percentage-point-years, `SR60` reduced by `22.2%` to `37.5%`) while ambiguous prose fails. At the same time, cross-family auditing documents genuine vendor divergence in micro kurtosis (`2.08` versus `1.36`, decomposed against matched two-sector RE) and common-cost asymmetry (`2.00×` versus `1.37×`), and our symmetric 656-call Track 2 micro private-signal appendix reproduces individual overreaction ($\beta_{\text{ind,FE}} = -0.496, p < 0.001$) and empirical CGK updating weights (`0.49` to `0.52`) while clarifying that synchronous full-attention panels alone do not yield positive consensus rigidity ($\beta_{\text{CG}} = -0.104$).

Three directions remain for future work. First, expanding the frozen SPP v4.1 protocol to additional frontier model families (such as GPT and Claude) and embedding explicit staggered or costly information updating (Mankiw and Reis, 2002) inside multi-family Track 2 panels will test how attention frictions interact with vendor heterogeneity to generate joint consensus underreaction and individual overreaction. Second, because frozen AI agents process unstructured prose directly inside our closed general equilibrium economy, the same framework naturally extends to richer textual policy interventions, including tariff communication, fiscal-monetary coordination narratives, and state-contingent forward guidance. Third, as Coppola and Schaab (2026) note, replacing explicit preferences with pre-trained neural rules limits counterfactuals to positive macroeconomic predictions rather than normative welfare analysis. Pairing structural AI-agent economies with pre-registered field and survey experiments on real price-setting managers remains an essential long-run bridge for validating out-of-sample transfer.

---

## References

Alvarez, Fernando E., Lippi, Francesco, and Paciello, Luigi (2011). "Optimal Price Setting with Observation and Menu Costs." *Quarterly Journal of Economics*, 126(4), 1909–1960.

Alvarez, Fernando, Le Bihan, Hervé, and Lippi, Francesco (2016). "The Real Effects of Monetary Shocks in Sticky Price Models: A Sufficient Statistic Approach." *American Economic Review*, 106(10), 2817–2851.

Anesti, Nikoleta, Hill, Edward, and Joseph, Andreas (2026). "Inflation Attitudes of Large Language Models." Bank of England, Staff Working Paper 1190 (Also circulated as arXiv:2512.14306, December 2025).

Argyle, Lisa P., Busby, Ethan C., Fulda, Nancy, Gubler, Joshua R., Rytting, Christopher, and Wingate, David (2023). "Out of One, Many: Using Language Models to Simulate Human Samples." *Political Analysis*, 31(3), 337–351.

Auclert, Adrien, Bardóczy, Bence, Rognlie, Matthew, and Straub, Ludwig (2021). "Using the Sequence-Space Jacobian to Solve and Estimate Heterogeneous-Agent Models." *Econometrica*, 89(5), 2375–2408.

Ball, Laurence, and Romer, David (1990). "Real Rigidities and the Non-Neutrality of Money." *Review of Economic Studies*, 57(2), 183–203.

Barro, Robert J. (1972). "A Theory of Monopolistic Price Adjustment." *Review of Economic Studies*, 39(1), 17–26.

Basu, Susanto (1995). "Intermediate Goods and Business Cycles: Implications for Productivity and Welfare." *American Economic Review*, 85(3), 512–531.

Bils, Mark, and Klenow, Peter J. (2004). "Some Evidence on the Importance of Sticky Prices." *Journal of Political Economy*, 112(5), 947–985.

Binz, Marcel, Akata, Elif, Bethge, Matthias, et al. (2025). "A Foundation Model to Predict and Capture Human Cognition." *Nature* (arXiv:2410.20268).

Blanco, Andres, Boar, Corina, Jones, Callum, and Midrigan, Virgiliu (2024). "Nonlinear Inflation Dynamics in Menu Cost Economies." Board of Governors of the Federal Reserve System, Finance and Economics Discussion Series 2024-005.

Blinder, Alan S., Canetti, Elie R. D., Lebow, David E., and Rudd, Jeremy B. (1998). *Asking About Prices: A New Approach to Understanding Price Stickiness*. New York: Russell Sage Foundation.

Bordalo, Pedro, Gennaioli, Nicola, and Shleifer, Andrei (2018). "Diagnostic Expectations and Credit Cycles." *Journal of Finance*, 73(1), 199–227.

Bordalo, Pedro, Gennaioli, Nicola, Ma, Yueran, and Shleifer, Andrei (2020). "Overreaction in Macroeconomic Expectations." *American Economic Review*, 110(9), 2748–2782.

Bybee, J. Leland (2025). "The Ghost in the Machine: Generating Beliefs with Large Language Models." Earlier version circulated as Surveying Generative AI's Economic Expectations, arXiv:2305.02823, 2023.

Calvo, Guillermo A. (1983). "Staggered Prices in a Utility-Maximizing Framework." *Journal of Monetary Economics*, 12(3), 383–398.

Caplin, Andrew S., and Spulber, Daniel F. (1987). "Menu Costs and the Neutrality of Money." *Quarterly Journal of Economics*, 102(4), 703–725.

Carvalho, Carlos (2006). "Heterogeneity in Price Stickiness and the Real Effects of Monetary Shocks." *Frontiers of Macroeconomics*, 2(1), 1–56.

Cavallo, Alberto, Lippi, Francesco, and Miyahara, Ken (2024). "Large Shocks Travel Fast." *American Economic Review: Insights*, 6(4), 524–538.

Charness, Gary, Jabarian, Brian, and List, John A. (2025). "The Next Generation of Experimental Research with LLMs." *Nature Human Behaviour*, 9, 833–835.

Chen, Yiting, Liu, Tracy Xiao, Shan, You, and Zhong, Songfa (2023). "The Emergence of Economic Rationality of GPT." *Proceedings of the National Academy of Sciences*, 120(51), e2316205120.

Coibion, Olivier, and Gorodnichenko, Yuriy (2015). "Information Rigidity and the Expectations Formation Process: A Simple Framework and New Facts." *American Economic Review*, 105(8), 2644–2678.

Coibion, Olivier, Gorodnichenko, Yuriy, and Kumar, Saten (2018). "How Do Firms Form Their Expectations? New Survey Evidence." *American Economic Review*, 108(9), 2671–2713.

Coibion, Olivier, Gorodnichenko, Yuriy, and Ropele, Tiziano (2020). "Inflation Expectations and Firm Decisions: New Causal Evidence." *Quarterly Journal of Economics*, 135(1), 165–219.

Coppola, Antonio, and Schaab, Andreas (2026). "Structural Macroeconomics with AI Agents." Working Paper, University of Chicago Booth School of Business and UC Berkeley.

Den Haan, Wouter J. (2010). "Assessing the Accuracy of the Aggregate Law of Motion in Models with Heterogeneous Agents." *Journal of Economic Dynamics and Control*, 34(1), 79–99.

Dotsey, Michael, King, Robert G., and Wolman, Alexander L. (1999). "State-Dependent Pricing and the General Equilibrium Dynamics of Money and Output." *Quarterly Journal of Economics*, 114(2), 655–690.

Faria-e-Castro, Miguel, and Leibovici, Fernando (2024). "Artificial Intelligence and Inflation Forecasts." Federal Reserve Bank of St. Louis, Working Paper 2023-015D.

Fedyk, Anastassia, Kakhbod, Ali, Li, Peiyao, and Malmendier, Ulrike (2026). "AI and Perception Biases in Investments: An Experimental Study." *Journal of Financial Economics*, 185, 104350.

Gabaix, Xavier (2020). "A Behavioral New Keynesian Model." *American Economic Review*, 110(8), 2271–2327.

Ganong, Peter, and Noel, Pascal (2019). "Consumer Spending during Unemployment: Positive and Normative Implications." *American Economic Review*, 109(7), 2383–2424.

Gao, Zhenyu, Jiang, Wenxi, and Yan, Yutong (2026). "Detecting Lookahead Bias in LLM Forecasts." arXiv:2512.23847v2.

Golosov, Mikhail, and Lucas, Robert E. (2007). "Menu Costs and Phillips Curves." *Journal of Political Economy*, 115(2), 171–199.

Gorodnichenko, Yuriy, and Heil, Philipp (2026). "What Would Jeeves Do? Inflation Expectations, AI Advice, and Household Spending." Working Paper, UC Berkeley and HEC Paris, AEARCTR-0019094.

Graeber, Thomas, and Roth, Christopher (2026). "The Limits of Behavioral Simulation with AI." CESifo, Working Paper 13147.

Graham, John R., Harvey, Campbell R., and Jha, Manish (2026). "CFOs Meet LLMs." SSRN Working Paper 6920881.

Gui, George, and Toubia, Olivier (2025). "The Challenge of Using LLMs to Simulate Human Behavior: A Causal Inference Perspective." arXiv:2312.15524v3.

Hadfield, Gillian K., and Koh, Andrew (2025). "An Economy of AI Agents." arXiv:2509.01063, prepared for NBER Handbook on the Economics of Transformative AI.

Hamilton, James D. (1989). "A New Approach to the Economic Analysis of Nonstationary Time Series and the Business Cycle." *Econometrica*, 57(2), 357–384.

Hansen, Gary D. (1985). "Indivisible Labor and the Business Cycle." *Journal of Monetary Economics*, 16(3), 309–327.

He, Songrun, Lv, Linying, Manela, Asaf, and Wu, Jimmy (2026). "Chronologically Consistent Reasoning Models." arXiv:2510.11677v3.

He, Xindi, and Pástor, \vL (2026). "Green Tastes, Beliefs, and Portfolios: Evidence from Synthetic Investors." Becker Friedman Institute, University of Chicago, Working Paper 2026-145.

Horton, John J. (2023). "Large Language Models as Simulated Economic Agents: What Can We Learn from Homo Silicus?." National Bureau of Economic Research, Working Paper 31122.

Huang, Jin, Ferreras Garrucho, Diego, Xie, Yutong, et al. (2026). "HouseholdBench: Evaluating Large Language Models as Predictors of Household Economic Behavior." arXiv:2610.07563v1.

Jha, Manish, Qian, Jialin, Weber, Michael, and Yang, Baozhong (2026). "Generative AI, Managerial Expectations, and Economic Activity." Working Paper, Georgia State University and Purdue University.

Kaplan, Greg, and Violante, Giovanni L. (2014). "A Model of the Consumption Response to Fiscal Stimulus Payments." *Econometrica*, 82(4), 1199–1239.

Karadi, Peter, and Reiff, Adam (2019). "Menu Costs, Aggregate Fluctuations, and Large Shocks." *American Economic Journal: Macroeconomics*, 11(3), 111–146.

Karten, Seth, Li, Wenzhe, Ding, Zihan, Kleiner, Samuel, Bai, Yu, and Jin, Chi (2025). "LLM Economist: Large Population Models and Mechanism Design in Multi-Agent Generative Simulacra." arXiv:2507.15815.

Kimball, Miles S. (1995). "The Quantitative Analytics of the Basic Neomonetarist Model." *Journal of Money, Credit and Banking*, 27(4), 1241–1277.

Klenow, Peter J., and Kryvtsov, Oleksiy (2008). "State-Dependent or Time-Dependent Pricing: Does It Matter for Recent U.S. Inflation?." *Quarterly Journal of Economics*, 123(3), 863–904.

Krusell, Per, and Smith, Anthony A. (1998). "Income and Wealth Heterogeneity in the Macroeconomy." *Journal of Political Economy*, 106(5), 867–896.

L'Huillier, Jean-Paul, Singh, Sanjay R., and Yoo, Donghoon (2024). "Incorporating Diagnostic Expectations into the New Keynesian Framework." *Review of Economic Studies*, 91(5), 3013–3046.

Lopez-Lira, Alejandro, Tang, Yuehua, and Zhu, Mingyin (2025). "The Memorization Problem: Can We Trust LLMs' Economic Forecasts?." arXiv:2504.14765v2.

Maćkowiak, Bartosz, and Wiederholt, Mirko (2009). "Optimal Sticky Prices under Rational Inattention." *American Economic Review*, 99(3), 769–803.

Mankiw, N. Gregory (1985). "Small Menu Costs and Large Business Cycles: A Macroeconomic Model of Monopoly." *Quarterly Journal of Economics*, 100(2), 529–537.

Mankiw, N. Gregory, and Reis, Ricardo (2002). "Sticky Information versus Sticky Prices: A Proposal to Replace the New Keynesian Phillips Curve." *Quarterly Journal of Economics*, 117(4), 1295–1328.

Manning, Benjamin S., and Horton, John J. (2026). "General Social Agents." arXiv:2508.17407v5.

Midrigan, Virgiliu (2011). "Menu Costs, Multiproduct Firms, and Aggregate Fluctuations." *Econometrica*, 79(4), 1139–1180.

Nagel, Stefan, Tseng, Claire, and Xiu, Dacheng (2026). "Completions, Not Convictions: Can LLM Outputs Proxy for Human Expectations?." Working Paper, University of Chicago.

Nakamura, Emi, and Steinsson, Jón (2008). "Five Facts about Prices: A Reevaluation of Menu Cost Models." *Quarterly Journal of Economics*, 123(4), 1415–1464.

Nakamura, Emi, and Steinsson, Jón (2010). "Monetary Non-Neutrality in a Multisector Menu Cost Model." *Quarterly Journal of Economics*, 125(3), 961–1013.

Nakamura, Emi, and Steinsson, Jón (2021). "Erratum for: Monetary Non-Neutrality in a Multi-Sector Menu Cost Model." University of California, Berkeley.

Park, Joon Sung, Zou, Carolyn Q., Kamphorst, Jonne, et al. (2026). "AI Simulations Grounded in Rich Self-Reports Increase Accuracy and Reduce Distortion." Revised version of Generative Agent Simulations of 1,000 People (2024).

Peltzman, Sam (2000). "Prices Rise Faster than They Fall." *Journal of Political Economy*, 108(3), 466–502.

Rogerson, Richard (1988). "Indivisible Labor, Lotteries and Equilibrium." *Journal of Monetary Economics*, 21(1), 3–16.

Sargent, Thomas J. (1993). *Bounded Rationality in Macroeconomics*. Oxford: Oxford University Press.

Sheshinski, Eytan, and Weiss, Yoram (1977). "Inflation and Costs of Price Adjustment." *Review of Economic Studies*, 44(2), 287–303.

Sims, Christopher A. (2003). "Implications of Rational Inattention." *Journal of Monetary Economics*, 50(3), 665–690.

Stock, James H., and Watson, Mark W. (2007). "Why Has U.S. Inflation Become Harder to Forecast?." *Journal of Money, Credit and Banking*, 39(s1), 3–33.

Tauchen, George (1986). "Finite State Markov-Chain Approximations to Univariate and Vector Autoregressions." *Economics Letters*, 20(2), 177–181.

Taylor, John B. (1980). "Aggregate Dynamics and Staggered Contracts." *Journal of Political Economy*, 88(1), 1–23.

Vafa, Keyon, Chang, Peter G., Rambachan, Ashesh, and Mullainathan, Sendhil (2025). "What Has a Foundation Model Found? Using Inductive Bias to Probe for World Models." In *Proceedings of the 42nd International Conference on Machine Learning (ICML 2025)*, Vol. 267.

Werning, Iván (2022). "Expectations and the Rate of Inflation." National Bureau of Economic Research, Working Paper 30260.

Woodford, Michael (2003). "Imperfect Common Knowledge and the Effects of Monetary Policy." In *Knowledge, Information, and Expectations in Modern Macroeconomics: In Honor of Edmund S. Phelps*, pp. 25–58, Princeton University Press.

Wu, Jing Cynthia, Xi, Jin, and Xie, Shihan (2025). "LLM Survey Framework: Coverage, Reasoning, Dynamics, Identification." National Bureau of Economic Research, Working Paper 34308.

Yang, Yuzhe, Zhang, Yifei, Wu, Minghao, et al. (2025). "TwinMarket: A Scalable Behavioral and Social Simulation for Financial Markets." arXiv:2502.01506v5.

Young, Eric R. (2010). "Solving the Incomplete Markets Model with Aggregate Uncertainty Using the Krusell–Smith Algorithm and Non-Stochastic Simulations." *Journal of Economic Dynamics and Control*, 34(1), 36–41.

---

---

---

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
