# MenuLLM

**Menu Costs, Inflation Expectations, and AI Price-Setters**  
企业通胀预期与状态依赖定价（大模型一般均衡结构模拟）

本项目在严格锁定的离散月度一般均衡菜单成本环境中，复现 Nakamura & Steinsson (2010, *QJE*；含 2021 勘误) 全部单部门与多部门一般均衡基准，并叠加 Stock & Watson (2007) / Coibion & Gorodnichenko (2015) / Bordalo et al. (2020) 持久性/暂时性名义总需求趋势分解构建 4 维一般均衡主模型（中间品份额 $s_m=0.70$）。在不改变数学经济环境的前提下，将理性预期动态规划算子替换为冻结前沿大语言模型，在低通胀稳态静态校准后于样本外检验多重微观与宏观异象并开展政策反事实分析。

## 快速入口

- **项目总导航页**：[index.html](index.html)（浏览器打开，一键跳转全部主文档、初稿与文献精读）
- **唯一核心学习与总控单页**：[01_研究设计与推进/1.论文框架与结果.html](01_研究设计与推进/1.论文框架与结果.html)（合并原看板与论文框架讲义，纯离线 MathML 渲染）
- **英文工作论文初稿**：[04_论文初稿与写作/MenuLLM_Working_Paper_Draft.md](04_论文初稿与写作/MenuLLM_Working_Paper_Draft.md)（22,374 词，10 轮迭代完成，77 条闭合参考文献）

## 当前进度（2026-12-25）

- **步骤 1 · 原版 NS (2010) 复现（已封版 PASS）**：完成单部门与 6/14 部门 8 组基准的 `MATLAB R2024a` vs Python 四位小数零误差对齐（14 部门 $s_m=0.70$ 为 `0.6854`），完成官方代码三处隐患消融与 800 点细网格收拢审计。
- **步骤 2 · GE-v4 八方纯理论底座（已封版 PASS）**：在广州 PC 完成四轮苛刻审查、独立盲审、`31×65×41×261` 超细网格收敛与 20,000 企业面板核验，确立 RE / Diag($J\in\{1,3\}$) / Cog / Diag+Cog 与精确序列空间 MIT 政策反事实基准。
- **步骤 3–4 · SNPP 九条提示词协议与 DeepSeek 先导闭环（已完成）**：完成六组因果消融并定稿口语化自由美元报价协议 `prompts_natural.py`（SNPP v4.1）；在 DeepSeek-V4-Pro (`LOW`) 上以 `$18.71` 完成 3,603 条 100% 无损思维链全栈实测（`bellman=0/3,591`），两群体 CES 混合（$\lambda=0.3662$）精确对齐 `8.70%` 稳态月频，零自由度给出 `IRF36=+4.619`（3.00× 同频 RE、零负尾）与峰度 `1.78`，同时透明标定三项单家族边界。
- **步骤 5 · 英文工作论文主体初稿（已完成）**：完成 Sec 0–7、附录 A–B 与 77 条核验 `references.bib`，Table 9 预留给下一阶段跨模型家族正式模拟。
- **步骤 6 · 跨模型家族正式扩展（待逐步确认后启动）**：按逐字一致 SNPP v4.1 迁移至 Gemini / GPT / Claude，检验跨家族异质混合稳健性并补齐主页面表 7.3 与英文稿 Table 9。

## 仓库目录

- `index.html`：项目根目录浏览器总导航页。
- `01_研究设计与推进/`：研究主线核心资产。
  - [1.论文框架与结果.html](01_研究设计与推进/1.论文框架与结果.html)：**唯一长期更新主页面**（含 NS 2010 逐行推导、GE-v4 理论框架、SNPP 同色对照与消融、已有先导结果汇总、待录跨家族表与六步流程清单）。
  - `02_一般均衡数学模型与校准规范.md`、`03_任务清单与推进路线.md`、`MenuLLM_口语化汇报体提示词_中英文对照.txt`：底层数学底稿、阶段清单与中英文提示词逐字定稿。
  - `代码与探针/`：Python/Numba 一般均衡求解器（`ns2010_ge_solver.py`、`ge_4d_persistent_solver.py`、`behavioral_ge_solver.py`、`info_micro_solver.py`、`run_ge_v4_audit.py`）、LLM 客户端与 SNPP 提示词（`llm_client.py`、`prompts_natural.py`）及仿真评估脚本。
  - `实验输出/`：GE-v4 纯理论封版产物（`ge_v4_master_summary.json`、`pure_theory_policy_counterfactuals_v4.json`、`round1/3/4_*.json`、三张高清图）与 DeepSeek 历史主线对照 JSON。
  - `99_探索性实验与归档/`：独立封存的 `$8,200` 重校准探索、央行沟通与关税叙事拓展、SNPP 全栈缓存与 48 条 CoT 消融（`natfree_explore/`）、历史报告与 GE-v3 备份、Gemini 旧版小测存证。
- `04_论文初稿与写作/`：工作论文英文初稿、分节原稿 `manuscript/`、`references.bib`、文献综述矩阵、NS (2010) 衔接大纲与 10 轮迭代日志。
- `03_前期选题探索归档/`：早期暂缓的备选方向备忘。
- `AGENTS.md` 与 `项目记忆.md`：工作区维护规范与长期决策记忆。

> 注：`02_参考文献/`（版权论文 PDF、MinerU 转码与单篇文献精读 HTML）、`.env` 及本地 `llm_cache/` 均已通过 `.gitignore` 排除在版本库之外。

## 快速运行

```bash
# 1. 原版 NS (2010) 与 Model C/D 秒级自检
python 01_研究设计与推进/代码与探针/run_all_ge_benchmarks.py --mode dry-run

# 2. GE-v4 行为一般均衡秒级嵌套检验
python 01_研究设计与推进/代码与探针/behavioral_ge_solver.py --mode dry-run

# 3. 复核 SNPP v2-clean 两群体 CES 混合与主审计汇总（零 API）
python 01_研究设计与推进/代码与探针/eval_natfree_cs2026_mixture.py
python 01_研究设计与推进/代码与探针/build_natfree_master_audit.py
```
