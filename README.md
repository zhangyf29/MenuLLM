# MenuLLM

**Menu Costs, Inflation Expectations, and AI Price-Setters**  
企业通胀预期与状态依赖定价（大模型一般均衡结构模拟）

本项目在严格锁定的离散月度一般均衡菜单成本环境中，复现 Nakamura & Steinsson (2010, *QJE*；含 2021 勘误) 全部单部门与多部门一般均衡基准，并叠加 Stock & Watson (2007) / Coibion & Gorodnichenko (2015) / Bordalo et al. (2020) 持久性/暂时性名义总需求趋势分解构建 4 维一般均衡主模型（中间品份额 $s_m=0.70$）。在不改变数学经济环境的前提下，将理性预期动态规划算子替换为冻结前沿大语言模型，在低通胀稳态静态校准后于样本外检验多重微观与宏观异象并开展自然语言政策反事实分析。

## 快速入口

- **项目总导航页**：[index.html](index.html)（浏览器打开，一键跳转全部主文档、全稿与统一历史归档索引）
- **唯一核心学习与总控单页**：[01_研究设计与推进/1.论文框架与结果.html](01_研究设计与推进/1.论文框架与结果.html)（纯离线 MathML 渲染，含高清三联图 `fig4–fig6`）
- **英文工作论文全稿**：[04_论文初稿与写作/MenuLLM_Working_Paper_Draft.md](04_论文初稿与写作/MenuLLM_Working_Paper_Draft.md)（完整 Table 1–9，77 条闭合参考文献，零 `[Pending]` 与零 em-dash）
- **统一历史归档总索引**：[01_研究设计与推进/99_探索性实验与归档/README.md](01_研究设计与推进/99_探索性实验与归档/README.md)（8 大历史槽位完整编目，零删除）

## 当前进度（2026-12-28 赛道一与赛道二双线封版）

- **步骤 1 · 原版 NS (2010) 复现（已封版 PASS）**：完成单部门与 6/14 部门 8 组基准的 `MATLAB R2024a` vs Python 四位小数零误差对齐（14 部门 $s_m=0.70$ 为 `0.6854`），完成官方代码三处隐患消融与 800 点细网格收拢审计。
- **步骤 2 · GE-v4 四套纯理论一般均衡基准（已封版 PASS）**：在广州 PC 完成四轮苛刻审查、独立盲审、`31×65×41×261` 超细网格收敛与 20,000 企业面板核验，确立四套文献标准基准（`RE / CD / DE / DE+CD`）及精确序列空间 MIT 政策反事实与赛道一扩展检验。
- **步骤 3 · SPP v4.1 结构化提示协议与因果消融（已定稿 PASS）**：定稿 4 原则 + 2 审计协议并通过 96 次双家族 A/B 验收锁定版本 B（精确改价成本 `$2,133` + 9 档 `$80–$120` 价量表 + 纯现状销量毛利行）。
- **步骤 4–6B · 赛道一双家族对称 172 格 + `mod3 reps=5` 与 50/50 跨家族集成（已封版 PASS）**：在对称 172 格（含 `±12%` 景气缺口）与模块三 `reps=5` 上完成 DeepSeek-V4-Pro（`LOW`，`1,177/1,177`）与 Gemini-4-Carbon（`MEDIUM`，`1,177/1,177` 纯 Batch 5 折）共 `2,354/2,354` 零截断测绘与 50/50 四群体 CES 跨家族集成，产出正文双图 `fig4/fig5` 并同步英文稿 Table 8。
- **步骤 6C · 赛道二跨家族微观私人信号附录（已封版 PASS）**：沿用同一 SPP v4.1 版本 B 对称完成 DeepSeek（`328/328`）与 Gemini（`328/328`）Model D 32Q + CGK RCT，确认显著个体过度反应（`-0.496, p<0.001`）与 CGK 权重命中实证（`0.489/0.517`）并如实标定全注意力共识粘性边界；全量 8 缓存 `3,010/3,010` 经双独立子代理交叉复核签核 `GO`，产出 `fig6` 并同步英文稿 Table 9。

## 仓库目录

- `index.html`：项目根目录浏览器总导航页。
- `01_研究设计与推进/`：研究主线核心资产。
  - [1.论文框架与结果.html](01_研究设计与推进/1.论文框架与结果.html)：**唯一长期更新主页面**。
  - `02_一般均衡数学模型与校准规范.md`、`03_任务清单与推进路线.md`、`MenuLLM_口语化汇报体提示词_中英文对照.txt`：底层数学底稿、阶段清单与中英文提示词逐字定稿。
  - `代码与探针/`：精简保留 21 个活跃核心脚本（NS 2010 与 GE-v4 求解器、SPP v4.1 提示词与统一客户端 `llm_client.py`、赛道一运行/评估器 `run_track1_pilot_v41.py` / `eval_track1_v41_comparison.py`、赛道二执行器 `run_track2_micro_v41.py` 与 `fig1–fig6` 绘图脚本）。
  - `实验输出/`：仅保留 18 项正式封版产物（6 张高清图 `fig1–fig6`、4 份纯理论封版 JSON、4 份赛道一正式对比与台账、2 份赛道二对比与台账）及 8 份本地无损正式缓存（`3,010` 条）。
  - `99_探索性实验与归档/`：项目唯一统一历史归档库（8 大槽位完整索引见 [99_探索性实验与归档/README.md](01_研究设计与推进/99_探索性实验与归档/README.md)，集中收纳旧探针脚本、废弃 Arm A 缓存与截断错误日志、前期探索与过程性中间产物）。
- `04_论文初稿与写作/`：工作论文英文全稿（`MenuLLM_Working_Paper_Draft.md`）、9 份分节原稿 `manuscript/`、`references.bib`、文献综述矩阵与 10 轮迭代日志。
- `03_前期选题探索归档/`：早期暂缓的宏观备选方案备忘。
- `AGENTS.md` 与 `项目记忆.md`：工作区维护规范与长期决策记忆。

> 注：`02_参考文献/`（版权论文 PDF、MinerU 转码与单篇文献精读 HTML）、`.env`、`*.npz` 策略张量及本地 `llm_cache/` 均已通过 `.gitignore` 排除在版本库之外。

## 快速运行（全零 API）

```bash
# 1. 原版 NS (2010) 与 GE-v4 秒级自检
python 01_研究设计与推进/代码与探针/run_all_ge_benchmarks.py --mode dry-run
python 01_研究设计与推进/代码与探针/behavioral_ge_solver.py --mode dry-run

# 2. 复核赛道一（172 格 + mod3 reps=5）与赛道二（328/模型）缓存完整度（零 API）
python 01_研究设计与推进/代码与探针/run_track1_pilot_v41.py --mode dry-run-6b --tier mid
python 01_研究设计与推进/代码与探针/run_track1_pilot_v41.py --mode dry-run-mod3
python 01_研究设计与推进/代码与探针/run_track2_micro_v41.py --mode dry-run

# 3. 零 API 评估主表并重绘高清三联图 fig4–fig6
python 01_研究设计与推进/代码与探针/eval_track1_v41_comparison.py --models deepseek-v4-pro gemini-4-carbon --beta-c-mode fixed_030 --out-name track1_v41_clean_comparison.json
python 01_研究设计与推进/代码与探针/run_track2_micro_v41.py --mode eval
python 01_研究设计与推进/代码与探针/plot_track1_llm_results.py
python 01_研究设计与推进/代码与探针/plot_track2_micro_results.py
```
