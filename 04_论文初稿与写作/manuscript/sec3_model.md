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
