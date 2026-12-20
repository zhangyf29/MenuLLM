# MenuLLM

**Menu Costs, Inflation Expectations, and AI Price-Setters**  
企业通胀预期与状态依赖定价（大模型一般均衡结构模拟）

本项目在严格锁定的离散月度一般均衡菜单成本环境中，复现 Nakamura & Steinsson (2010, *QJE*；含 2021 勘误) 全部单部门与多部门一般均衡基准，并叠加 Stock & Watson (2007) / Coibion & Gorodnichenko (2015) / Bordalo et al. (2020) 持久性/暂时性名义总需求趋势分解构建 4 维一般均衡主模型（含中间品份额 $s_m=0.70$）。后续在不改变数学经济环境的前提下，将理性预期动态规划算子替换为冻结前沿大语言模型，在低通胀稳态静态校准后于样本外检验多组微观与宏观定价异象并开展政策反事实分析。

## 当前进度

- **阶段 0A（已封板，2026-12-20）**：完成 Model A（原版 3 维单部门 GE）、Model B（原版 6/14 部门 GE）、Model C 初版与 Model D（私人信号微观信息对照）全部理性预期求解及双机四方核验（`MATLAB R2024a` 与 Python 在 14 部门 $s_m=0.70$ 精准对齐 `0.6854`）。
- **阶段 0B（GE-v3 封板，两轮独立审计 PASS）**：在 Model C 主设定（`rho099`, $\rho_z=0.99, s_m=0.70$）下建成统一高精度引擎，完成三方纯理论与行为一般均衡基准——标准 RE、单参数诊断预期（$\theta_{\text{diag}}=0.5$）与单参数认知贴现（$m_q=0.85$），完整证实 `Diag` 与 `Cog` 的跨靶点方向性互斥。
- **阶段 1（探索跑通，待补齐最后两项消融）**：建成 CS2026 风格匿名 2024 年美元企业财务提示词与 36 点微型探针，完成 `gemini-4-hydrogen`（LOW / MEDIUM）与 `gemini-4-carbon`（LOW）三组共 972 次推理探索（100% JSON 合法率）；下一步补测 C2 临界状态点与无利润表消融，随后搭建 `sim_harness.py` 进入第 4 方（LLM）动态一般均衡四方赛马。

## 仓库目录

- `01_研究设计与推进/`：现行研究设计、数学模型规范、推进路线、任务与里程碑同步报告、离线交互看板、Python 求解器、阶段 1 探针代码与实验输出。
  - [01_核心问题与研究设计.md](01_研究设计与推进/01_核心问题与研究设计.md)
  - [02_一般均衡数学模型与校准规范.md](01_研究设计与推进/02_一般均衡数学模型与校准规范.md)
  - [03_任务清单与推进路线.md](01_研究设计与推进/03_任务清单与推进路线.md)
  - [04_MenuLLM_模型公式与进度交互看板.html](01_研究设计与推进/04_MenuLLM_模型公式与进度交互看板.html)
  - [05_阶段0基准结果与任务同步报告.md](01_研究设计与推进/05_阶段0基准结果与任务同步报告.md)
  - [06_GE-v3三方纯理论封版与阶段1探针进度报告.md](01_研究设计与推进/06_GE-v3三方纯理论封版与阶段1探针进度报告.md)
  - `代码与探针/`：全部 Python/Numba 求解器（含 `behavioral_ge_solver.py`）、核验脚本、绘图脚本与阶段 1 LLM 探针（`llm_client.py`、`prompts.py`、`probe_36_runner.py`）。
  - `实验输出/`：阶段 0 与 GE-v3 三方纯理论封版汇总（`behavioral_ge_3way_report.md`、`behavioral_ge_3way_summary.json`）、阶段 1 Gemini 三组探针诊断报告与高清诊断图。
- `03_前期选题探索归档/`：早期备选研究方向备忘归档。
- `AGENTS.md` 与 `项目记忆.md`：工作区维护规则与项目决策记忆。

> 注：`02_参考文献/`（版权论文 PDF 与转码文件）、`.env`、双机原始分片目录 `out_*/` 及本地 `llm_cache/` 均已通过 `.gitignore` 排除在版本库之外。

## 快速运行

```bash
# 1. 阶段 0 原版 NS (2010) 与 Model C/D 秒级自检 / 全量运行
python 01_研究设计与推进/代码与探针/run_all_ge_benchmarks.py --mode dry-run
python 01_研究设计与推进/代码与探针/run_all_ge_benchmarks.py --mode all

# 2. GE-v3 三方纯理论与行为一般均衡（RE / Diag / Cog）秒级嵌套检验 / 单变体全分辨率求解
python 01_研究设计与推进/代码与探针/behavioral_ge_solver.py --mode dry-run
python 01_研究设计与推进/代码与探针/behavioral_ge_solver.py --mode run --variant diag

# 3. 阶段 1 LLM 36 点微型探针（需在根目录 .env 配置 GEMINI_API_KEY）
python 01_研究设计与推进/代码与探针/probe_36_runner.py --model gemini-4-hydrogen --thinking-level MEDIUM
```
