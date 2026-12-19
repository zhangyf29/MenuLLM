"""
MenuLLM — NS (2010, QJE; 2021 勘误) 官方 MATLAB R2023a 原版实跑 vs 三处隐患修正版实跑 + 四方对账器
====================================================================================================
设计原则：
1. 严禁修改 02_参考文献/ 下的原始官方 .m 文件；全部复制到独立作业目录 work_dir 下分两份运行：
   - matlab_orig/  : 100% 原始底层算法 .m 文件一字不改，仅以无副作用驱动脚本依次跑完 8 组官方校准
   - matlab_fixed/ : 精确施加 3 处最小手术修复（保存补丁说明），重跑相同 8 组设定：
       (a) CalculateGradInd.m L22: repmat(G, [1 radgridsize]) -> repmat(G', [radgridsize 1])
       (b) VFIterationGEBasic.m L104-105: 去除提取策略时多乘的一次 beta
       (c) 利润函数 (sm > 0): exp(rad3d + m3d) -> (exp(rad3d) + exp(m3d))，并按稳态营收比等价换算菜单成本
2. 跑完后自动与 Python 版 run_ns2010_audit_comparison.py 的 Track A / Track B 合并，
   生成最终五列权威对账报告：ns2010_code_vs_corrected_audit.md 与 .json。
"""

from __future__ import annotations

import argparse
import json
import pathlib
import shutil
import subprocess
import sys
import time
from typing import Dict, Tuple

from run_ns2010_audit_comparison import OFFICIAL_MATLAB_RECORDS, SPEC_ORDER


DEFAULT_NS_CODE_DIR = pathlib.Path(
    r"C:\Users\zhangyf\Desktop\LLM与理论模型\02_参考文献\02_菜单成本与通胀预期"
    r"\2010_Monetary_Non-neutrality_in_a_Multisector_Menu_Cost_Model\官方代码与勘误\MenuCostModelCode"
)
DEFAULT_MATLAB_EXE = pathlib.Path(r"C:\Program Files\MATLAB\R2023a\bin\matlab.exe")


MATLAB_DRIVER_1S = r"""
function run_driver_1s(mode_flag, out_json_path)
% mode_flag: 0 = original NS2010 MATLAB code verbatim, 1 = corrected (3 fixes)
cases = {
    struct('key','one_sector_mean_sm0',    'sm',0.0, 'K',0.0122,  'sigma_eps',0.045,  'rad_shift',0.008, 'slope',2, 'levelshift',3, 'ag',40, 'rg',400, 'dg',50),
    struct('key','one_sector_mean_sm07',   'sm',0.7, 'K',0.0033,  'sigma_eps',0.046,  'rad_shift',0.008, 'slope',2, 'levelshift',3, 'ag',40, 'rg',400, 'dg',50),
    struct('key','one_sector_median_sm0',  'sm',0.0, 'K',0.027,   'sigma_eps',0.041,  'rad_shift',0.008, 'slope',2, 'levelshift',3, 'ag',40, 'rg',400, 'dg',50),
    struct('key','one_sector_median_sm07', 'sm',0.7, 'K',0.00735, 'sigma_eps',0.0415, 'rad_shift',0.008, 'slope',2, 'levelshift',3, 'ag',40, 'rg',400, 'dg',50)
};

results = struct();
for c_idx = 1:numel(cases)
    c = cases{c_idx};
    t_start = tic;
    rng('default');

    theta = 4; psi = 0; gamma = 1; FlexSSL = 1/3; beta = 0.96^(1/12);
    mu = 0.0028; sigma_eta = 0.0065; rho = 0.7;
    sm = c.sm; K_in = c.K; sigma_eps = c.sigma_eps;
    rad_shift = c.rad_shift; slope = c.slope; levelshift = c.levelshift;
    agridsize = c.ag; rpgridsize = c.rg; radgridsize = c.dg;
    MaxItOnG = 100;
    Ssize = agridsize * rpgridsize * radgridsize;

    par1 = sm*(theta-1)/(theta - sm*(theta-1));
    if sm > 0
        FlexSSC = FlexSSL * par1^(sm/(1-sm)) * (1+par1)^(-1/(1-sm));
        FlexSSM = par1 * FlexSSC;
    else
        FlexSSC = FlexSSL;
        FlexSSM = 0;
    end
    FlexSSY = FlexSSC + FlexSSM;
    omega = (theta-1)/theta * (1-sm) * (1+par1) * FlexSSL^(-psi-1) * FlexSSC^(1-gamma);
    omega2 = omega * (FlexSSL)^psi;

    FlexSSC_lin = FlexSSC; FlexSSM_lin = FlexSSM; FlexSSY_lin = FlexSSY;
    K = K_in * FlexSSY;
    psi_rev_equiv = omega2 * K * (FlexSSC_lin^gamma) / ( (sm > 0)*(FlexSSC_lin*FlexSSM_lin) + (sm == 0)*FlexSSC_lin );

    FlexSSL = log(FlexSSL); FlexSSC = log(FlexSSC);
    if sm > 0, FlexSSM = log(FlexSSM); end
    FlexSSY = log(FlexSSY);

    trunc_eps = 2.5;
    amax = trunc_eps*(sigma_eps^2/(1-rho^2))^(1/2);
    amin = -trunc_eps*(sigma_eps^2/(1-rho^2))^(1/2);
    ainc = (amax-amin)/(agridsize-1) - mod((amax-amin)/(agridsize-1),10^(-5));
    amin = amin - mod(amin,10^(-5));
    amax = amin + (agridsize-1)*ainc;

    pimult = 200;
    rpmax = -amin*(1+pimult*abs(mu));
    rpmin = -amax*(1+pimult*abs(mu));
    if rpmax < 0.15, rpmax = 0.15; rpmin = -0.15; end
    rpinc = (rpmax-rpmin)/(rpgridsize-1) - mod((rpmax-rpmin)/(rpgridsize-1),10^(-5));
    rpmin = rpmin - mod(rpmin,10^(-5));
    radmin = FlexSSC - radgridsize/2*rpinc + rad_shift;

    a = (amin:ainc:amax)';
    rp = zeros(rpgridsize,1); rp(1) = rpmin;
    for ii = 2:rpgridsize, rp(ii) = rp(ii-1) + rpinc; end
    rad = zeros(radgridsize,1); rad(1) = radmin;
    for ii = 2:radgridsize, rad(ii) = rad(ii-1) + rpinc; end

    Proba = CreateProba(rho, sigma_eps, a);
    ProbNgr = CreateProbNgr(mu, sigma_eta, rad);

    G = zeros(radgridsize,1);
    G(1,1) = -(radgridsize/(2*slope)-mod(radgridsize/(2*slope),1))*(rp(2)-rp(1)) + levelshift*(rp(2)-rp(1));
    for ii = 2:radgridsize
        if mod(ii,slope) == 0, G(ii,1) = G(ii-1,1) + rp(2) - rp(1);
        else, G(ii,1) = G(ii-1,1); end
    end

    par1 = psi+1; par2 = gamma;
    par3 = exp(FlexSSC)/exp(FlexSSY);
    par4 = exp(FlexSSM)/exp(FlexSSY) - sm;
    par5 = 1-sm;

    a3d = repmat(a,[1 rpgridsize radgridsize]);
    rp3d = permute(repmat(rp,[1 agridsize radgridsize]), [2 1 3]);
    rad3d = permute(repmat(rad,[1 agridsize rpgridsize]), [2 3 1]);

    if sm > 0
        l3d = FlexSSL + (par3+par2*par4)/(par5-par1*par4)*(rad3d-FlexSSC);
        m3d = FlexSSM + par1*(l3d - FlexSSL) + par2*(rad3d-FlexSSC);
    else
        l3d = FlexSSL + (rad3d-FlexSSC);
        m3d = 0*rad3d;
    end

    if mode_flag == 0
        Y3d = exp(rad3d + m3d);
        menucost3d = omega2 * K * exp(rad3d).^gamma;
    else
        if sm > 0
            Y3d = exp(rad3d) + exp(m3d);
        else
            Y3d = exp(rad3d);
        end
        menucost3d = psi_rev_equiv * FlexSSY_lin * (exp(rad3d) / FlexSSC_lin).^gamma;
    end

    if sm > 0
        mc_factor = (1-sm)^(sm-1) * sm^(-sm);
    else
        mc_factor = 1.0;
    end
    rPi3d = Y3d .* exp(rp3d).^(1-theta) ...
        - mc_factor * omega^(1-sm) * exp(l3d).^(psi*(1-sm)) .* exp(rad3d).^(gamma*(1-sm)) .* exp(-a3d) .* Y3d .* exp(rp3d).^(-theta);
    rPi = reshape(rPi3d, [Ssize 1]);
    menucost = reshape(menucost3d, [Ssize 1]);
    RMU = ((1./exp(rad))*(exp(rad)')).^(-gamma);

    ErV = 1.5*ones(Ssize,1)*max(0,mean(rPi)/(1-beta));
    tolV = 0.001*rPi3d(floor(agridsize/2),floor(rpgridsize/2),floor(radgridsize/2))/(1-beta);
    Qinit = ones(Ssize,1)/Ssize;
    tolQ = Qinit(1)/15;

    [G,rV,F,Q] = EqSolverGE1Basic(rPi,menucost,RMU,beta,theta,a,rp,rad,Proba,ProbNgr,ErV,Qinit,G,tolV,tolQ,MaxItOnG,0);
    GError = CalcGError(G,F,Q,a,rp,rad,theta,Proba,ProbNgr);
    PCStats = RigidityStats(Q,F,a,rp,rad);

    % Stationary distribution variance VarQ
    Qrad = sum(reshape(Q, [agridsize*rpgridsize radgridsize]))';
    Erad = rad' * Qrad;
    var_q_x1e4 = (Qrad' * ((rad - Erad).^2)) * 10000;

    % Official SimboG1S kernel smoothed simulation (25,000 periods)
    NSim = 25000; burnin = 20; NPeriods = NSim + burnin;
    nhh = 2.2; radincsmooth = 10^(-6);
    radinc = rad(2)-rad(1); hh = nhh*radinc;
    AddN = hh/radinc - mod(hh/radinc,1);
    radLong = rad; GplusError = G + GError; GLong = GplusError;
    for ii = 1:AddN
        radLong = [rad(1)-ii*radinc; radLong; rad(end)+ii*radinc];
        GLong = [GplusError(1) - GplusError(1+ii) + GplusError(1); GLong; GplusError(end) - GplusError(end-ii) + GplusError(end)];
    end
    radSmooth = (rad(1):radincsmooth:rad(end))';
    Nsmooth = numel(radSmooth);
    GSmooth = KernelSmoother(hh, radLong, GLong, radSmooth);
    radSmoothinc = radSmooth(2) - radSmooth(1);
    GSmooth_mod = mod(GSmooth, radSmoothinc);
    GSmooth_mod_up = (GSmooth_mod > radSmoothinc/2);
    GSmooth = GSmooth + GSmooth_mod_up.*(radSmoothinc-GSmooth_mod) - (1-GSmooth_mod_up).*GSmooth_mod;

    dS = mu + sigma_eta*randn(NPeriods,1);
    dS_mod = mod(dS, radSmoothinc);
    dS_mod_up = (dS_mod > radSmoothinc/2);
    dS = dS + dS_mod_up.*(radSmoothinc-dS_mod) - (1-dS_mod_up).*dS_mod;
    S = cumsum(dS) + radSmooth(floor(Nsmooth/2),1);
    SP = zeros(NPeriods,1); Pcur = 0;
    for ii = 1:NPeriods
        spm = min(max(S(ii) - Pcur, radSmooth(1)), radSmooth(end));
        idx_s = round((spm - radSmooth(1)) / radSmoothinc) + 1;
        idx_s = min(max(idx_s, 1), Nsmooth);
        Pcur = Pcur + GSmooth(idx_s);
        SP(ii) = S(ii) - Pcur;
    end
    SP = SP((burnin+1):end);
    var_sim_x1e4 = var(SP) * 10000;
    elapsed = toc(t_start);

    fprintf('[MATLAB mode=%d] %s: freq=%.4f, size=%.4f, fracup=%.4f, VarSim=%.4fe-4, VarQ=%.4fe-4 (%.1fs)\n', ...
        mode_flag, c.key, PCStats.freq, PCStats.sizepc, PCStats.fracup, var_sim_x1e4, var_q_x1e4, elapsed);

    results.(c.key) = struct( ...
        'av_freq', PCStats.freq, ...
        'av_size_pc', PCStats.sizepc, ...
        'av_frac_up', PCStats.fracup, ...
        'var_c_sim_x1e4', var_sim_x1e4, ...
        'var_c_q_x1e4', var_q_x1e4, ...
        'psi_rev_equiv', psi_rev_equiv, ...
        'solve_seconds', elapsed ...
    );
    fid = fopen(out_json_path, 'w'); fprintf(fid, '%s', jsonencode(results, 'PrettyPrint', true)); fclose(fid);
end
end
"""

MATLAB_DRIVER_NS = r"""
function run_driver_ns(mode_flag, out_json_path)
% mode_flag: 0 = original NS2010 MATLAB code verbatim, 1 = corrected (3 fixes)
w6_07 = [0.0766 0.1909 0.0592 0.1368 0.3853 0.153]';
w6_00 = [0.0766 0.1909 0.0592 0.1368 0.3853 0.1512]';
w14   = [0.0766198 0.0531759 0.0546954 0.0592052 0.0830783 0.0768462 0.1367988 0.0750842 0.0500672 0.0782608 0.0363348 0.0763454 0.0647705 0.0787175]';

cases = {
    struct('key','six_sector_sm0', 'NS',6, 'sm',0.0, ...
           'K',[0.000070 0.01157 0.0353 0.036 0.0247 0.066]', ...
           'se',[0.0519 0.0689 0.0935 0.0565 0.0395 0.053]', ...
           'w',w6_00, 'rad_shift',0.5*0.0028+0.003, 'slope',2, 'levelshift',3, 'ag',60, 'rg',1200, 'dg',60),
    struct('key','six_sector_sm07', 'NS',6, 'sm',0.7, ...
           'K',[0.0000202 0.00327 0.0101 0.01025 0.00705 0.01869]', ...
           'se',[0.0519 0.0689 0.0937 0.0568 0.0399 0.0532]', ...
           'w',w6_07, 'rad_shift',0.021, 'slope',4, 'levelshift',2, 'ag',60, 'rg',1200, 'dg',60),
    struct('key','fourteen_sector_sm0', 'NS',14, 'sm',0.0, ...
           'K',[0.000070 0.00254 0.0252 0.0355 0.0128 0.0025 0.0355 0.017 0.047 0.0375 0.049 0.04 0.115 0.17]', ...
           'se',[0.0519 0.0458 0.1299 0.091 0.0477 0.02 0.056 0.0304 0.048 0.0410 0.048 0.0365 0.0605 0.0675]', ...
           'w',w14, 'rad_shift',0.5*0.0028+0.003, 'slope',3, 'levelshift',2, 'ag',150, 'rg',600, 'dg',60),
    struct('key','fourteen_sector_sm07', 'NS',14, 'sm',0.7, ...
           'K',[0.00002 0.000715 0.00712 0.01009 0.00368 0.000707 0.01005 0.0048 0.0132 0.0104 0.01395 0.0111 0.0315 0.0462]', ...
           'se',[0.0519 0.0458 0.1292 0.091 0.0483 0.0208 0.0566 0.0315 0.0485 0.0415 0.0488 0.0375 0.0606 0.0679]', ...
           'w',w14, 'rad_shift',0.01875, 'slope',5, 'levelshift',2, 'ag',150, 'rg',400, 'dg',60)
};

results = struct();
for c_idx = 1:numel(cases)
    c = cases{c_idx};
    t_start = tic;
    rng('default');

    theta = 4; psi = 0; gamma = 1; FlexSSL = 1/3; beta = 0.96^(1/12);
    mu = 0.0028; sigma_eta = 0.0065;
    NSectors = c.NS; sm = c.sm;
    K_in = c.K; sigma_eps = c.se; rho = 0.7 * ones(NSectors, 1);
    SectorWeights = c.w / sum(c.w);
    rad_shift = c.rad_shift; slope = c.slope; levelshift = c.levelshift;
    agridsize = c.ag; rpgridsize = c.rg; radgridsize = c.dg;
    MaxItOnG = 60;
    Ssize = agridsize * rpgridsize * radgridsize;

    par1 = sm*(theta-1)/(theta - sm*(theta-1));
    if sm > 0
        FlexSSC = FlexSSL * par1^(sm/(1-sm)) * (1+par1)^(-1/(1-sm));
        FlexSSM = par1 * FlexSSC;
    else
        FlexSSC = FlexSSL;
        FlexSSM = 0;
    end
    FlexSSY = FlexSSC + FlexSSM;
    omega = (theta-1)/theta * (1-sm) * (1+par1) * FlexSSL^(-psi-1) * FlexSSC^(1-gamma);
    omega2 = omega * (FlexSSL)^psi;

    FlexSSC_lin = FlexSSC; FlexSSM_lin = FlexSSM; FlexSSY_lin = FlexSSY;
    K = K_in * FlexSSY;
    rev_matlab = (sm > 0)*(FlexSSC_lin*FlexSSM_lin) + (sm == 0)*FlexSSC_lin;
    psi_rev_equiv = omega2 * K * (FlexSSC_lin^gamma) / rev_matlab;

    FlexSSL = log(FlexSSL); FlexSSC = log(FlexSSC);
    if sm > 0, FlexSSM = log(FlexSSM); end
    FlexSSY = log(FlexSSY);

    MaxUncondVar = max(((sigma_eps.^2)./(1-rho.^2)).^(1/2));
    trunc_eps = 2.5;
    amax = trunc_eps*MaxUncondVar; amin = -trunc_eps*MaxUncondVar;
    ainc = (amax-amin)/(agridsize-1) - mod((amax-amin)/(agridsize-1),10^(-5));
    amin = amin - mod(amin,10^(-5));
    amax = amin + (agridsize-1)*ainc;

    pimult = 200;
    rpmax = -amin*(1+pimult*abs(mu));
    rpmin = -amax*(1+pimult*abs(mu));
    if rpmax < 0.15, rpmax = 0.15; rpmin = -0.15; end
    rpinc = (rpmax-rpmin)/(rpgridsize-1) - mod((rpmax-rpmin)/(rpgridsize-1),10^(-5));
    rpmin = rpmin - mod(rpmin,10^(-5));
    radmin = FlexSSC - radgridsize/2*rpinc + rad_shift;

    a = (amin:ainc:amax)';
    rp = zeros(rpgridsize,1); rp(1) = rpmin;
    for ii = 2:rpgridsize, rp(ii) = rp(ii-1) + rpinc; end
    rad = zeros(radgridsize,1); rad(1) = radmin;
    for ii = 2:radgridsize, rad(ii) = rad(ii-1) + rpinc; end

    Proba = struct();
    for ii = 1:NSectors
        Proba(ii).Proba = CreateProba(rho(ii), sigma_eps(ii), a);
    end
    ProbNgr = CreateProbNgr(mu, sigma_eta, rad);

    G = zeros(radgridsize,1);
    G(1,1) = -(radgridsize/(2*slope)-mod(radgridsize/(2*slope),1))*(rp(2)-rp(1)) + levelshift*(rp(2)-rp(1));
    for ii = 2:radgridsize
        if mod(ii,slope) == 0, G(ii,1) = G(ii-1,1) + rp(2) - rp(1);
        else, G(ii,1) = G(ii-1,1); end
    end

    par1 = psi+1; par2 = gamma;
    par3 = exp(FlexSSC)/exp(FlexSSY);
    par4 = exp(FlexSSM)/exp(FlexSSY) - sm;
    par5 = 1-sm;

    a3d = repmat(a,[1 rpgridsize radgridsize]);
    rp3d = permute(repmat(rp,[1 agridsize radgridsize]), [2 1 3]);
    rad3d = permute(repmat(rad,[1 agridsize rpgridsize]), [2 3 1]);

    if sm > 0
        l3d = FlexSSL + (par3+par2*par4)/(par5-par1*par4)*(rad3d-FlexSSC);
        m3d = FlexSSM + par1*(l3d - FlexSSL) + par2*(rad3d-FlexSSC);
    else
        l3d = FlexSSL + (rad3d-FlexSSC);
        m3d = 0*rad3d;
    end

    if mode_flag == 0
        Y3d = exp(rad3d + m3d);
    else
        if sm > 0, Y3d = exp(rad3d) + exp(m3d); else, Y3d = exp(rad3d); end
    end
    if sm > 0, mc_factor = (1-sm)^(sm-1) * sm^(-sm); else, mc_factor = 1.0; end

    rPi3d = Y3d .* exp(rp3d).^(1-theta) ...
        - mc_factor * omega^(1-sm) * exp(l3d).^(psi*(1-sm)) .* exp(rad3d).^(gamma*(1-sm)) .* exp(-a3d) .* Y3d .* exp(rp3d).^(-theta);
    rPi = reshape(rPi3d, [Ssize 1]);

    menucost = struct();
    for ii = 1:NSectors
        if mode_flag == 0
            menucost(ii).menucost = reshape(omega2 * K(ii) * exp(rad3d).^gamma, [Ssize 1]);
        else
            menucost(ii).menucost = reshape(psi_rev_equiv(ii) * FlexSSY_lin * (exp(rad3d) / FlexSSC_lin).^gamma, [Ssize 1]);
        end
    end

    RMU = ((1./exp(rad))*(exp(rad)')).^(-gamma);
    rV = struct(); Q = struct();
    for ii = 1:NSectors
        rV(ii).rV = 1.5*ones(Ssize,1)*max(0,mean(rPi)/(1-beta));
        Q(ii).Q = ones(Ssize,1)/Ssize;
    end
    tolV = 0.005*rPi3d(floor(agridsize/2),floor(rpgridsize/2),floor(radgridsize/2))/(1-beta);
    tolQ = Q(1).Q(1)/10;

    [G,rV,F,Q] = EqSolverGeNBasic(rPi,menucost,RMU,beta,theta,a,rp,rad,Proba,ProbNgr,rV,Q,G,SectorWeights,tolV,tolQ,MaxItOnG,0);
    PCStats = RigidityStatsMultiSector(Q,F,SectorWeights,a,rp,rad);

    Qrad = zeros(radgridsize,1);
    for ii = 1:NSectors
        Qrad = Qrad + SectorWeights(ii) * sum(reshape(Q(ii).Q, [agridsize*rpgridsize radgridsize]))';
    end
    Erad = rad' * Qrad;
    var_q_x1e4 = (Qrad' * ((rad - Erad).^2)) * 10000;
    elapsed = toc(t_start);

    fprintf('[MATLAB mode=%d] %s: freq=%.4f, size=%.4f, fracup=%.4f, VarQ=%.4fe-4 (%.1fs)\n', ...
        mode_flag, c.key, PCStats.avfreq, PCStats.avsizepc, PCStats.avfracup, var_q_x1e4, elapsed);

    results.(c.key) = struct( ...
        'av_freq', PCStats.avfreq, ...
        'av_size_pc', PCStats.avsizepc, ...
        'av_frac_up', PCStats.avfracup, ...
        'var_c_q_x1e4', var_q_x1e4, ...
        'solve_seconds', elapsed ...
    );
    fid = fopen(out_json_path, 'w'); fprintf(fid, '%s', jsonencode(results, 'PrettyPrint', true)); fclose(fid);
end
end
"""


def _prepare_matlab_copies(ns_code_dir: pathlib.Path, work_dir: pathlib.Path) -> Tuple[pathlib.Path, pathlib.Path]:
    orig_dir = work_dir / "matlab_orig"
    fixed_dir = work_dir / "matlab_fixed"
    for d in (orig_dir, fixed_dir):
        if d.exists():
            shutil.rmtree(d)
        shutil.copytree(ns_code_dir / "One Sector GE", d / "One Sector GE")
        shutil.copytree(ns_code_dir / "Multisector GE", d / "Multisector GE")
        (d / "One Sector GE" / "run_driver_1s.m").write_text(MATLAB_DRIVER_1S, encoding="utf-8")
        (d / "Multisector GE" / "run_driver_ns.m").write_text(MATLAB_DRIVER_NS, encoding="utf-8")

    # Apply the 2 underlying .m fixes ONLY inside matlab_fixed/ (3rd fix is mode_flag=1 inside drivers)
    for sub in ("One Sector GE", "Multisector GE"):
        # Fix 1: CalculateGradInd.m L22 -> rad2Value(i,j) = rad(j) - G(j)
        grad_f = fixed_dir / sub / "CalculateGradInd.m"
        txt = grad_f.read_text(encoding="latin-1")
        assert "G = repmat(G, [1 radgridsize]);" in txt, f"Expected line missing in {grad_f}"
        txt = txt.replace("G = repmat(G, [1 radgridsize]);", "G = repmat(G', [radgridsize 1]);", 1)
        grad_f.write_text(txt, encoding="latin-1")

        # Fix 2: VFIterationGEBasic.m L104-105 -> remove extra beta multiplication
        vfi_f = fixed_dir / sub / "VFIterationGEBasic.m"
        vtxt = vfi_f.read_text(encoding="latin-1")
        assert "rV_notchange = rPi + beta*ErV;" in vtxt, f"Expected line missing in {vfi_f}"
        vtxt = vtxt.replace("rV_notchange = rPi + beta*ErV;", "rV_notchange = rPi + ErV;", 1)
        vtxt = vtxt.replace("rV_change = rPi - menucost + beta*ErV;", "rV_change = rPi - menucost + ErV;", 1)
        vfi_f.write_text(vtxt, encoding="latin-1")

    return orig_dir, fixed_dir


def _run_matlab_batch(matlab_exe: pathlib.Path, cwd: pathlib.Path, cmd: str) -> None:
    print(f"  [MATLAB] cwd={cwd.name} :: {cmd}", flush=True)
    subprocess.run([str(matlab_exe), "-batch", cmd], cwd=str(cwd), check=True)


def write_full_fourway_report(
    py_audit: dict,
    ml_orig: dict,
    ml_fixed: dict,
    md_path: pathlib.Path,
) -> None:
    lines = [
        "# NS (2010, QJE; 2021 勘误) 原文 MATLAB 实跑 vs 修正三处隐患四方核验总报告",
        "",
        f"> 更新时间：{time.strftime('%Y-%m-%d %H:%M:%S')}  ",
        "> 核验范围：全部 8 组基准（单部门均值/中位、6 部门、14 部门 × $s_m \\in \\{0, 0.70\\}$），在广州 PC 上以 **MATLAB R2023a 原版实跑**、**Python 逐字复现**、**MATLAB R2023a 三处修正实跑** 与 **Python 三处修正实跑** 四方对账，为后续 Model C 与 LLM 基准组确立无偏差基准锚点。",
        "",
        "## 一、修正的三处 NS (2010) 2021 勘误官方代码隐患",
        "",
        r"1. **总产出尺度笔误（`ge1Basic.m` L300 / `geNBasic.m` L343）**：$s_m>0$ 时官方代码误写为 `exp(rad3d + m3d)`（$C_t \cdot M_t$），修正为正文方程 (12) 精确总产出 `exp(rad3d) + exp(m3d)`（$Y_t = C_t + M_t$），并按稳态菜单成本占营收占比精确等价换算各行业 $\psi_{\text{rev},j}$。",
        r"2. **随机贴现因子索引方向（`CalculateGradInd.m` L22）**：将 `repmat(G, [1 radgridsize])`（减去当期 `G(i)`）修正为 `repmat(G', [radgridsize 1])`（严格扣除下期通胀 `G(j)`）。",
        r"3. **策略提取多乘一次贴现因子（`VFIterationGEBasic.m` L104–105）**：VFI 循环内 `ErV` 已含 $\beta$，修正提取式 `rPi + beta*ErV` 为严格贝尔曼最优 `rPi + ErV`。",
        "",
        "## 二、四方对账总表（$V(C_t)\\times 10^4$，按官方口径：单部门取 SimboG1S，多部门取 VarFromQ）",
        "",
        "| 模型规格 | $s_m$ | 官方注释记录 | MATLAB R2023a 原版实跑 | Python 逐字复现 | MATLAB R2023a 三处修正 | Python 三处修正 | 修正后相对原版变动 | 修正版月频 / 幅度 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k in SPEC_ORDER:
        rec = OFFICIAL_MATLAB_RECORDS[k]
        mkey = "var_c_sim_x1e4" if rec["metric"] == "sim" else "var_c_q_x1e4"
        v_off = rec["var_c_x1e4"]
        v_ml0 = ml_orig.get(k, {}).get(mkey)
        v_py0 = py_audit.get("track_a_verbatim", {}).get(k, {}).get(mkey)
        v_ml1 = ml_fixed.get(k, {}).get(mkey)
        v_py1 = py_audit.get("track_b_corrected", {}).get(k, {}).get(mkey)
        py1_entry = py_audit.get("track_b_corrected", {}).get(k, {})
        fmt = lambda x: f"{x:.4f}" if isinstance(x, (int, float)) else "—"
        if isinstance(v_ml0, (int, float)) and isinstance(v_ml1, (int, float)) and v_ml0 > 0:
            dv = f"{100.0 * (v_ml1 - v_ml0) / v_ml0:+.2f}%"
        elif isinstance(v_py0, (int, float)) and isinstance(v_py1, (int, float)) and v_py0 > 0:
            dv = f"{100.0 * (v_py1 - v_py0) / v_py0:+.2f}%"
        else:
            dv = "—"
        fa_str = f"{py1_entry['av_freq']*100:.2f}% / {py1_entry['av_size_pc']*100:.2f}%" if "av_freq" in py1_entry else "—"
        lines.append(
            f"| {rec['label']} | {rec['sm']:.1f} | {v_off:.4f} | **{fmt(v_ml0)}** | {fmt(v_py0)} | "
            f"**{fmt(v_ml1)}** | {fmt(v_py1)} | {dv} | {fa_str} |"
        )

    if "ablation_median_sm07" in py_audit and py_audit["ablation_median_sm07"]:
        lines += [
            "",
            "## 三、单部门中位数（$s_m=0.70$）三处隐患逐项消融归因",
            "",
            "| 消融台阶 | 修正内容 | 月频 | 平均幅度 | $V_{\\text{Sim}}\\times 10^4$ | $V_Q\\times 10^4$ | 相对原版变动 |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
        ]
        abl = py_audit["ablation_median_sm07"]
        base_v = abl["step0_verbatim"]["var_c_sim_x1e4"]
        for sk, desc in (
            ("step0_verbatim", "Step 0 · 原文代码逐字复现（三处隐患全保留）"),
            ("step1_fix_extra_beta", "Step 1 · 仅修正策略提取多余 beta"),
            ("step2_fix_beta_and_sdf", "Step 2 · 叠加修正 CalculateGradInd 贴现因子索引"),
            ("step3_fix_all_econ_exact", "Step 3 · 全面修正（叠加总产出精确化 Y_t = C_t + M_t）"),
        ):
            r = abl[sk]
            dv = 100.0 * (r["var_c_sim_x1e4"] - base_v) / max(base_v, 1e-12)
            lines.append(
                f"| {sk} | {desc} | {r['av_freq']*100:.2f}% | {r['av_size_pc']*100:.2f}% | "
                f"**{r['var_c_sim_x1e4']:.4f}** | {r['var_c_q_x1e4']:.4f} | {dv:+.2f}% |"
            )

    md_path.write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run NS2010 Official MATLAB (Verbatim + 3-Fix) and merge with Python audit")
    parser.add_argument("--ns-code-dir", default=str(DEFAULT_NS_CODE_DIR))
    parser.add_argument("--matlab-exe", default=str(DEFAULT_MATLAB_EXE))
    parser.add_argument("--work-dir", default=r"E:\_offload_jobs\MenuLLM_audit")
    parser.add_argument("--out-dir", default=r"E:\_offload_jobs\MenuLLM_audit\out")
    parser.add_argument("--max-threads", type=int, default=0, help="限制 MATLAB 最大计算线程数（共享服务器建议设 12）")
    parser.add_argument("--skip-matlab", action="store_true")
    args = parser.parse_args()

    work_dir = pathlib.Path(args.work_dir).resolve()
    out_dir = pathlib.Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    matlab_exe = pathlib.Path(args.matlab_exe)
    ns_code_dir = pathlib.Path(args.ns_code_dir)

    py_json = out_dir / "ns2010_code_vs_corrected_audit.json"
    py_audit = json.loads(py_json.read_text(encoding="utf-8")) if py_json.exists() else {}

    ml_orig: Dict[str, dict] = {}
    ml_fixed: Dict[str, dict] = {}

    if not args.skip_matlab:
        assert matlab_exe.exists(), f"MATLAB not found: {matlab_exe}"
        assert ns_code_dir.exists(), f"NS2010 code dir not found: {ns_code_dir}"
        orig_dir, fixed_dir = _prepare_matlab_copies(ns_code_dir, work_dir)

        j_o1 = out_dir / "matlab_orig_1s.json"
        j_on = out_dir / "matlab_orig_ns.json"
        j_f1 = out_dir / "matlab_fixed_1s.json"
        j_fn = out_dir / "matlab_fixed_ns.json"

        mt_prefix = f"maxNumCompThreads({args.max_threads}); " if args.max_threads > 0 else ""
        print("=== MATLAB Track A: Original NS (2010) 2021-Erratum Code (Verbatim) ===", flush=True)
        _run_matlab_batch(matlab_exe, orig_dir / "One Sector GE", f"{mt_prefix}run_driver_1s(0, '{j_o1.as_posix()}')")
        _run_matlab_batch(matlab_exe, orig_dir / "Multisector GE", f"{mt_prefix}run_driver_ns(0, '{j_on.as_posix()}')")

        print("=== MATLAB Track B: Corrected Code (All 3 Audit Fixes Applied) ===", flush=True)
        _run_matlab_batch(matlab_exe, fixed_dir / "One Sector GE", f"{mt_prefix}run_driver_1s(1, '{j_f1.as_posix()}')")
        _run_matlab_batch(matlab_exe, fixed_dir / "Multisector GE", f"{mt_prefix}run_driver_ns(1, '{j_fn.as_posix()}')")

        for jf in (j_o1, j_on):
            if jf.exists():
                ml_orig.update(json.loads(jf.read_text(encoding="utf-8")))
        for jf in (j_f1, j_fn):
            if jf.exists():
                ml_fixed.update(json.loads(jf.read_text(encoding="utf-8")))

    py_audit["matlab_r2023a_orig"] = ml_orig
    py_audit["matlab_r2023a_fixed"] = ml_fixed
    py_audit.setdefault("meta", {})["fourway_updated_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    py_json.write_text(json.dumps(py_audit, ensure_ascii=False, indent=2), encoding="utf-8")
    write_full_fourway_report(py_audit, ml_orig, ml_fixed, out_dir / "ns2010_code_vs_corrected_audit.md")
    print(f"Four-way MATLAB + Python audit report written to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
