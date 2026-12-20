"""
MenuLLM — Model D: 微观私人信号预期与信息干预对照求解器 (CG 2015 / BGMS 2020 / CGK 2018)
=========================================================================================
与 Model C 共享偏好、稳态通胀与持久性参数锚点，但保持外生通胀路径并引入企业私人信号：
    pi_t = z_t + eta_t
    z_t  = (1 - rho_z) * pi_bar + rho_z * z_{t-1} + u_t
    s_it = z_t + eps_it
用于提供严格无高阶预期/价格揭示污染的理性预期（RE）微观信息对照基线：
1. Coibion & Gorodnichenko (2015) 群体共识回归 beta_CG (> 0)
2. Bordalo et al. (2020) 个体面板回归 beta_ind (Pooled + FE，数学铁律恒为 0)
3. Coibion, Gorodnichenko & Kumar (2018) 随机对照信息干预 (RCT) 权重与无遗忘基线
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict

import numpy as np


@dataclass
class InfoMicroParams:
    pi_bar: float = 0.0028
    rho_z: float = 0.90
    sigma_u: float = 0.00060
    sigma_eta: float = 0.0035
    sigma_eps: float = 0.0022


@dataclass
class DualKalmanResult:
    P: float
    Sigma: float
    K_pi: float
    K_s: float
    total_gain: float


def solve_dual_kalman(p: InfoMicroParams) -> DualKalmanResult:
    """精确求解双信号 (公共通胀 pi_t + 私人信号 s_it) 稳态标量 Riccati 方程。"""
    inv_eta2 = 1.0 / (p.sigma_eta ** 2)
    inv_eps2 = 1.0 / (p.sigma_eps ** 2)
    Sigma = p.sigma_u ** 2
    P = Sigma
    for _ in range(5000):
        P = (p.rho_z ** 2) * Sigma + (p.sigma_u ** 2)
        Sigma_new = 1.0 / (1.0 / P + inv_eta2 + inv_eps2)
        if abs(Sigma_new - Sigma) < 1e-16:
            Sigma = Sigma_new
            break
        Sigma = Sigma_new
    P = (p.rho_z ** 2) * Sigma + (p.sigma_u ** 2)
    K_pi = Sigma * inv_eta2
    K_s = Sigma * inv_eps2
    return DualKalmanResult(P=P, Sigma=Sigma, K_pi=K_pi, K_s=K_s, total_gain=K_pi + K_s)


def forecast_12m_micro(z_hat: np.ndarray, p: InfoMicroParams) -> np.ndarray:
    mult = p.rho_z * (1.0 - p.rho_z ** 12) / (1.0 - p.rho_z)
    return 12.0 * p.pi_bar + mult * (z_hat - p.pi_bar)


def _ols_slope(x: np.ndarray, y: np.ndarray) -> float:
    xm = x - np.mean(x)
    ym = y - np.mean(y)
    denom = float(np.dot(xm, xm))
    return float(np.dot(xm, ym) / denom) if denom > 1e-18 else 0.0


def run_cg_bgms_experiment(
    p: InfoMicroParams = InfoMicroParams(),
    n_histories: int = 40,
    n_firms: int = 200,
    T: int = 240,
    burn: int = 60,
    seed: int = 2026,
) -> Dict[str, dict]:
    """在 M 条独立宏观历史下分别运行月度 (k=1) 与季度 (k=3) CG 群体与 BGMS 个体回归。"""
    kal = solve_dual_kalman(p)
    rng = np.random.default_rng(seed)
    n_tot = T + burn + 16

    out: Dict[str, dict] = {}
    for label, k in (("k1_monthly", 1), ("k3_quarterly", 3)):
        cg_list = []
        ind_pool_list = []
        ind_fe_list = []
        for _ in range(n_histories):
            z = np.empty(n_tot, dtype=np.float64)
            pi = np.empty(n_tot, dtype=np.float64)
            z_cur = p.pi_bar
            for t in range(n_tot):
                z_cur = (1.0 - p.rho_z) * p.pi_bar + p.rho_z * z_cur + p.sigma_u * rng.standard_normal()
                z[t] = z_cur
                pi[t] = z_cur + p.sigma_eta * rng.standard_normal()

            z_hat = np.full((n_tot, n_firms), p.pi_bar, dtype=np.float64)
            for t in range(1, n_tot):
                s_it = z[t] + p.sigma_eps * rng.standard_normal(n_firms)
                z_pred = (1.0 - p.rho_z) * p.pi_bar + p.rho_z * z_hat[t - 1]
                z_hat[t] = z_pred + kal.K_pi * (pi[t] - z_pred) + kal.K_s * (s_it - z_pred)

            f12 = forecast_12m_micro(z_hat, p)  # (n_tot, n_firms)
            # Realized 12-month forward inflation: sum_{j=1}^{12} pi_{t+j}
            realized = np.zeros(n_tot, dtype=np.float64)
            for t in range(n_tot - 12):
                realized[t] = float(np.sum(pi[t + 1 : t + 13]))

            ts = np.arange(burn + k, burn + T, k)
            # 固定目标修正（CG 2015 / BGMS 2020）：t-k 期对同一目标窗口 pi_{t+1..t+12} 的预测
            # F_{t-k} = 12*pi_bar + rho^k * M12 * (z_hat_{t-k} - pi_bar)
            mult12 = p.rho_z * (1.0 - p.rho_z ** 12) / (1.0 - p.rho_z)
            f12_lag_fixed = 12.0 * p.pi_bar + (p.rho_z ** k) * mult12 * (z_hat[ts - k] - p.pi_bar)
            # Consensus CG regression
            f_bar = np.mean(f12, axis=1)
            err_cg = realized[ts] - f_bar[ts]
            rev_cg = f_bar[ts] - np.mean(f12_lag_fixed, axis=1)
            cg_list.append(_ols_slope(rev_cg, err_cg))

            # Individual BGMS regressions (Pooled & Firm Fixed Effects)
            err_ind = realized[ts, None] - f12[ts]
            rev_ind = f12[ts] - f12_lag_fixed
            ind_pool_list.append(_ols_slope(rev_ind.ravel(), err_ind.ravel()))
            err_dm = err_ind - np.mean(err_ind, axis=0, keepdims=True)
            rev_dm = rev_ind - np.mean(rev_ind, axis=0, keepdims=True)
            ind_fe_list.append(_ols_slope(rev_dm.ravel(), err_dm.ravel()))

        def _stats(vals: list) -> dict:
            arr = np.asarray(vals, dtype=np.float64)
            m = float(np.mean(arr))
            sd = float(np.std(arr, ddof=1))
            se = sd / math.sqrt(arr.size)
            return {"mean": m, "sd": sd, "se": se, "ci95": [m - 1.96 * se, m + 1.96 * se]}

        out[label] = {
            "beta_cg": _stats(cg_list),
            "beta_ind_pooled": _stats(ind_pool_list),
            "beta_ind_fe": _stats(ind_fe_list),
        }
    return out


def run_cgk_rct_experiment(
    p: InfoMicroParams = InfoMicroParams(),
    n_firms: int = 60000,
    seed: int = 2026,
    sigma_xi_mult: float = 0.0,
) -> dict:
    """CGK (2018) 随机对照信息干预实验。

    sigma_xi_mult = 0：t0 向处理组精确揭示 z_{t0}（理论权重恒为 1）。
    sigma_xi_mult > 0：处理组收到含噪公开信号 y = z_{t0} + xi，sd(xi) = sigma_xi_mult * sqrt(P)（P 为稳态先验方差），
    企业按贝叶斯规则把 y 与常规公私信号一起吸收，对应央行目标/官方预测本身并非未来通胀真值的情形。
    """
    kal = solve_dual_kalman(p)
    rng = np.random.default_rng(seed)

    # Pre-treatment burn-in to create realistic cross-sectional prior dispersion around shifted z_t0
    burn = 60
    horizons = (0, 1, 2, 3, 6, 12)
    t_after = max(horizons) + 1
    z_hist = np.empty(burn + t_after, dtype=np.float64)
    pi_hist = np.empty(burn + t_after, dtype=np.float64)

    z_cur = p.pi_bar
    for t in range(burn):
        z_cur = (1.0 - p.rho_z) * p.pi_bar + p.rho_z * z_cur + p.sigma_u * rng.standard_normal()
        z_hist[t] = z_cur
        pi_hist[t] = z_cur + p.sigma_eta * rng.standard_normal()

    # Impose a clean +0.0032 monthly (+3.84% ann) persistent shock right at t0 = burn
    z_t0 = p.pi_bar + 0.0032
    z_hist[burn] = z_t0
    pi_hist[burn] = z_t0 + p.sigma_eta * rng.standard_normal()
    for h in range(1, t_after):
        z_hist[burn + h] = (1.0 - p.rho_z) * p.pi_bar + p.rho_z * z_hist[burn + h - 1] + p.sigma_u * rng.standard_normal()
        pi_hist[burn + h] = z_hist[burn + h] + p.sigma_eta * rng.standard_normal()

    # Run pre-treatment Kalman filter for all firms
    z_hat = np.full(n_firms, p.pi_bar, dtype=np.float64)
    for t in range(1, burn):
        s_it = z_hist[t] + p.sigma_eps * rng.standard_normal(n_firms)
        z_pred = (1.0 - p.rho_z) * p.pi_bar + p.rho_z * z_hat
        z_hat = z_pred + kal.K_pi * (pi_hist[t] - z_pred) + kal.K_s * (s_it - z_pred)

    # Prior right before treatment at t0
    z_prior = (1.0 - p.rho_z) * p.pi_bar + p.rho_z * z_hat
    f_prior = forecast_12m_micro(z_prior, p)
    f_signal = float(forecast_12m_micro(np.array([z_t0]), p)[0])

    half = n_firms // 2
    inv_eta2 = 1.0 / (p.sigma_eta ** 2)
    inv_eps2 = 1.0 / (p.sigma_eps ** 2)

    # Control updates normally at t0
    z_ctrl = z_prior[half:].copy()
    s_ctrl_0 = z_t0 + p.sigma_eps * rng.standard_normal(n_firms - half)
    z_ctrl = z_ctrl + kal.K_pi * (pi_hist[burn] - z_ctrl) + kal.K_s * (s_ctrl_0 - z_ctrl)

    if sigma_xi_mult <= 0.0:
        # Exact revelation of z_t0 (posterior variance 0)
        z_treat = np.full(half, z_t0, dtype=np.float64)
        sigma_treat = 0.0
    else:
        # Regular update with pi_t0 and own private signal, then Bayesian absorption of noisy public signal y
        s_tr_0 = z_t0 + p.sigma_eps * rng.standard_normal(half)
        z_treat = z_prior[:half] + kal.K_pi * (pi_hist[burn] - z_prior[:half]) + kal.K_s * (s_tr_0 - z_prior[:half])
        sigma_xi = sigma_xi_mult * math.sqrt(kal.P)
        y_sig = z_t0 + sigma_xi * rng.standard_normal()
        k_y = kal.Sigma / (kal.Sigma + sigma_xi ** 2)
        z_treat = z_treat + k_y * (y_sig - z_treat)
        sigma_treat = 1.0 / (1.0 / kal.Sigma + 1.0 / (sigma_xi ** 2))

    gap_treat = f_signal - f_prior[:half]
    gap_ctrl = f_signal - f_prior[half:]

    res_horizons = {}
    for h in range(t_after):
        if h > 0:
            # Treatment optimal time-varying Kalman update after exact revelation
            P_tr = (p.rho_z ** 2) * sigma_treat + (p.sigma_u ** 2)
            sigma_treat = 1.0 / (1.0 / P_tr + inv_eta2 + inv_eps2)
            k_pi_tr = sigma_treat * inv_eta2
            k_s_tr = sigma_treat * inv_eps2
            s_tr = z_hist[burn + h] + p.sigma_eps * rng.standard_normal(half)
            zp_tr = (1.0 - p.rho_z) * p.pi_bar + p.rho_z * z_treat
            z_treat = zp_tr + k_pi_tr * (pi_hist[burn + h] - zp_tr) + k_s_tr * (s_tr - zp_tr)

            s_ct = z_hist[burn + h] + p.sigma_eps * rng.standard_normal(n_firms - half)
            zp_ct = (1.0 - p.rho_z) * p.pi_bar + p.rho_z * z_ctrl
            z_ctrl = zp_ct + kal.K_pi * (pi_hist[burn + h] - zp_ct) + kal.K_s * (s_ct - zp_ct)

        if h in horizons:
            # Weight placed on initial signal z_t0 (adjusted for expected mean reversion rho_z^h)
            scale_h = p.rho_z ** h
            f_tr_h = forecast_12m_micro(z_treat, p)
            f_ct_h = forecast_12m_micro(z_ctrl, p)
            w_tr = _ols_slope(gap_treat * scale_h, f_tr_h - (12.0 * p.pi_bar + scale_h * (f_prior[:half] - 12.0 * p.pi_bar)))
            w_ct = _ols_slope(gap_ctrl * scale_h, f_ct_h - (12.0 * p.pi_bar + scale_h * (f_prior[half:] - 12.0 * p.pi_bar)))
            res_horizons[f"h{h}"] = {
                "treat_weight": float(w_tr),
                "ctrl_weight": float(w_ct),
                "diff_weight": float(w_tr - w_ct),
            }

    return {
        "kalman": {
            "K_pi": kal.K_pi,
            "K_s": kal.K_s,
            "total_gain": kal.total_gain,
            "post_sd_ann_pct": math.sqrt(kal.Sigma) * 1200.0,
        },
        "z_t0_ann_pct": z_t0 * 1200.0,
        "sigma_xi_mult": sigma_xi_mult,
        "n_firms": n_firms,
        "ctrl_weight_theory": {f"h{h}": 1.0 - (1.0 - kal.total_gain) ** (h + 1) for h in horizons},
        "horizons": res_horizons,
    }


def run_dry_unit_tests() -> dict:
    p = InfoMicroParams()
    kal = solve_dual_kalman(p)
    res = abs(kal.Sigma - 1.0 / (1.0 / kal.P + 1.0 / (p.sigma_eta ** 2) + 1.0 / (p.sigma_eps ** 2)))
    assert res < 1e-15, f"Dual Kalman Riccati residual too large: {res}"
    return {"K_pi": kal.K_pi, "K_s": kal.K_s, "total_gain": kal.total_gain, "riccati_res": res}


if __name__ == "__main__":
    print("Running Model D (Info Micro) lightweight unit test...")
    print(" ", run_dry_unit_tests())
    print("Model D unit test PASSED.")
