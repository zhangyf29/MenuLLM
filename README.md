# MenuLLM

**Menu Costs, Inflation Expectations, and AI Price-Setters**  
企业通胀预期与状态依赖定价（大模型一般均衡结构模拟）

本项目在严格锁定的离散月度一般均衡菜单成本环境中，复现 Nakamura & Steinsson (2010, *QJE*；含 2021 勘误) 全部单部门与多部门一般均衡基准，并叠加 Stock & Watson (2007) / Coibion & Gorodnichenko (2015) / Bordalo et al. (2020) 持久性/暂时性名义总需求趋势分解构建 4 维一般均衡主模型（含中间品份额 $s_m=0.70$）。后续在不改变数学经济环境的前提下，将理性预期动态规划算子替换为冻结前沿大语言模型，在低通胀稳态静态校准后于样本外检验多组微观与宏观定价异象并开展政策反事实分析。

## 当前进度

- **阶段 0A（已封板，2026-12-20）**：完成 Model A（原版 3 维单部门 GE）、Model B（原版 6/14 部门 GE）、Model C 初版与 Model D（私人信号微观信息对照）全部理性预期求解及双机四方核验（`MATLAB R2024a` 与 Python 在 14 部门 $s_m=0.70$ 精准对齐 `0.6854`）。
- **阶段 0B（GE-v3 五方封板，审计 PASS）**：在 Model C 主设定（`rho099`, $\rho_z=0.99, s_m=0.70$）下建成统一高精度引擎，封板五方纯理论与行为一般均衡基准——RE、Diag(0.5)、Cog(0.85) 及双参数 D+C(0.5/1.0, 0.85)，并完成两套模型内生政策反事实。
- **阶段 1–2（DeepSeek Round 2 真 `HIGH` 封板，审计 PASS）**：清空 `prompts.py` L147 泄题、新增纯中性当月会计账表 `neutral_acct=True`、升级 `llm_client.py` 真 `HIGH`（`65536 tok / 480s`）与全量无损思维链落盘；在统一 `$2,117` 下跑齐 DeepSeek 1,561 次全套主表与零 API 同频 RE（`14.57%`），三大异象（Model D `-0.409`、GE 非对称 `1.73x/2.91x`、C2 `+1.169 pp`）与政策 A/B（`0.558x` / `0.737x`）全通；X-ray 40 次思维链诊断锁定货币冲击负尾（离线 `-6.65` / 线上 `-19.37`）物理规则歧义，下一步按 09 号计划补齐 Gemini 4 Carbon 清洗主线与多模型家族横向对照。

## 仓库目录

- `01_研究设计与推进/`：研究主入口交互总览、底层数学规范、活跃执行计划、Python 求解器与实验输出。
  - [00_MenuLLM_研究总览与模型交互看板.html](01_研究设计与推进/00_MenuLLM_研究总览与模型交互看板.html)（**唯一长期更新主入口**，100% 离线可用）与配套教程 [01_MenuLLM_零基础五讲精读教程.html](01_研究设计与推进/01_MenuLLM_零基础五讲精读教程.html)
  - 底层规范与活跃计划：`02_一般均衡数学模型与校准规范.md`、`03_任务清单与推进路线.md`、`08_DeepSeek_2117清洗版主表与同频对照执行计划.md`、`09_Gemini_2117清洗版主线与CS2026对齐执行计划.md`
  - `代码与探针/`：全部 Python/Numba 求解器（`ns2010_ge_solver.py`、`ge_4d_persistent_solver.py`、`behavioral_ge_solver.py`、`info_micro_solver.py`）、LLM 客户端与提示词（`llm_client.py`、`prompts.py`）及主控仿真脚本（`sim_harness.py`、`run_deepseek_master_table.py` 等）。
  - `实验输出/`：正式主线产物（GE-v3 五方纯理论封版、纯理论政策反事实、DeepSeek `$2,117` Round 1/Round 2 全套主表与同频 RE 对照及高清诊断图）。
  - `99_探索性实验与归档/`：独立封存不进入主报告的 `$8,200` 探索、央行沟通与关税叙事研究拓展、方法论/X-ray 诊断消融以及早期历史阶段报告快照。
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
