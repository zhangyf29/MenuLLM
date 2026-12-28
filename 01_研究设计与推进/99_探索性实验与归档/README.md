# MenuLLM 统一历史归档库总索引（`99_探索性实验与归档/`）

> 最后更新：2026-12-28（完成赛道一对标 `mid/mid` 164 格封版后全库收纳与统一编目；零删除，所有历史脚本、错误/截断记录与过程性中间产物均按槽位完整保留在此）

本目录是整个项目**唯一统一的历史档案库**，与正式生产主线（`01_研究设计与推进/代码与探针/` 19 个活跃核心脚本、`01_研究设计与推进/实验输出/` 15 项封版产物与 6 份无损缓存、唯一主页面 [1.论文框架与结果.html](../1.论文框架与结果.html) 及英文工作论文 [MenuLLM_Working_Paper_Draft.md](../../04_论文初稿与写作/MenuLLM_Working_Paper_Draft.md)）严格隔离，既避免日常工作被中间文档与废弃提示词干扰，又确保每一条探索线索与截断现场可 100% 追溯。

---

## 一、八大历史槽位总索引

| 槽位目录 | 存放内容 | 封存原因与可复用说明 |
| :--- | :--- | :--- |
| **`01_deepseek_mc8200_频率重校准探索/`** | DeepSeek-V4-Pro (`MEDIUM`) 单参数将菜单成本抬高至 `$8,200`（3.87× RE）压低频率的 5 份 JSON、10 份缓存与旧 07 号计划（1,414 次调用 + 22 次诊断） | **否定路线封存**。证实靠拉高菜单成本硬压频率会诱发 `-5.83%` 高通胀扭曲与 `-2.691` 负过冲；正式主线改用统一现实成本 + 双群体异质 CES 混合校准 |
| **`02_研究拓展_央行沟通与关税叙事/`** | 早期阶段 3 央行口头沟通（`hawkish/ambiguous`）、显式关税标签与 50/50 池化拓展的 5 份 `stage3_*.json` 及说明 | **早期拓展档案**。相关自然语言央行沟通机制已按 SPP v4.1 版本 B 规范化纳入正式赛道一跨家族主表 |
| **`03_诊断消融_思考深度与历史记忆/`** | 早期 Exp 1–3、`diag_deepseek_high_opt.json`、`xray_prompt_ab_summary_high.json`、48 次 `LOW/HIGH/MAX × v3/v3b` 无损思维链漏斗，以及 **早期 DeepSeek 单家族 `$2,117` `v2-clean` 全栈先导（`natfree_explore/`，3,603 条无损记录，实付 `$18.71`，含 64Q 精确 16-FE Model D、CGK、`$83.40` 标度探针与四因子因果消融）** | **方法论消融与先导证据库**。四因子因果消融与 Model D 诊断见主页面第 6.3 / 7.2 节与英文稿 Table 7 / Section 6.4，与正式 `v4.1` 主表严格版本隔离 |
| **`04_历史阶段报告归档/`** | 早期阶段总结报告（`00_MenuLLM_研究进展与理论贡献总报告.md`、`01_核心问题与研究设计.md`、`05_阶段0基准结果与任务同步报告.md`、`06_GE-v3三方纯理论封版与阶段1探针进度报告.md`）及旧版 `ge_v3_backup/` | **早期阶段快照**。核心内容已全部吸收进唯一主页面 `1.论文框架与结果.html`，迁离顶层防止新会话误读旧进度 |
| **`05_gemini_旧版提示词小测与思考存证/`** | Gemini-4-Carbon 在旧版数学化提示词（写入 4% 贴现率与 33.3% FOC）下的 36 条端到端小测（实付 `$0.5238`，含完整 `reasoning_text`、`llm_cache/` 与 `batch_raw/`） | **错误数学提示词反面存证**。直接揭示数学化措辞激活 `S,s / CES / Kalman` 做题家思维的机理，促成 SPP 去求解器化商业语域重构 |
| **`06_研究拓展_理性疏忽探索备忘/`** | `理性疏忽探索方向备忘.md`（信息获取成本与内生注意力的理论延伸笔记） | **后续衍生选题备忘**，不纳入当前论文主线 |
| **`07_旧版提示词与截断错误记录归档/`** | ① `llm_cache/`（受 `.gitignore` 排除，仅留本地磁盘）：模块一被淘汰的 Arm A 缓存（2 份 `armA_*.jsonl`）、全部截断错误记录（3 份 `.errors.jsonl`，含 Gemini 旧 `16384` 上限 5 条截断与 DeepSeek 2 条 `16384` 截断）与 4 份已清空的 `.batch_jobs.json`；② `legacy_probe_scripts/`：20 个已被正式主线替代的旧版提示词探针、早期消融与 `$2,117` 单家族先导脚本 | **废弃提示词、截断日志与旧探针总库**。经 AST 依赖检查确认零被当前主线脚本导入；Gemini 旧 5 条 `16384` 截断已在 `maxOutputTokens=32768` 下 100% 救活并落盘于主缓存 |
| **`08_过程性中间结果与审计归档/`** | ① `track1_intermediate/`：已被对称 `mid/mid` 权威主表取代的 2 份过渡对比（`track1_v41_step6a_ge_comparison.json`、`track1_v41_step6b_mid_deepseek_comparison.json`）；② `theory_and_matlab_audit/`：已被 `ge_v4_master_summary.json` 与主网页吸收的 13 份早期纯理论/轮次审计/MATLAB 中间档（`behavioral_ge_3way_*`、`ge_benchmark_report.md`、`pure_theory_policy_counterfactuals.json`、`round1/3/4_*.json`、`matlab_*.json`、`ns2010_code_vs_corrected_audit.*`） | **过程性中间产出归档**。核心最终结果已全部收敛于 `实验输出/` 权威文件与唯一主页面，保留原件便于审计复核 |

> **跨目录关联归档**：工作区根目录下的 [03_前期选题探索归档/](../../03_前期选题探索归档/) 单独存放开题初期已暂缓的 3 份宏观备选方案（Jones–Tonetti 2020、Morris–Shin 选美博弈等），不与本课题实验档案混放。

---

## 二、当前留在活跃生产目录（`代码与探针/` 与 `实验输出/`）的唯一权威资产

- **`01_研究设计与推进/实验输出/`（15 项封版文件 + `llm_cache/`）**：
  - 5 张高清正文图：`fig1_ns2010_ge_replication.png`、`fig2_ge4d_persistent_dynamics.png`、`fig3_re_puzzles_baseline.png`、`fig4_track1_llm_mechanism_and_macro.png`、`fig5_track1_llm_kurtosis_cost_cb.png`；
  - 4 份封版纯理论基准：`ge_benchmark_summary.json`、`ge_v4_master_summary.json`、`pure_theory_policy_counterfactuals_v4.json`、`pure_theory_track1_extensions_v4.json`（及 2 份 `.npz` 策略张量）；
  - 4 份赛道一 SPP v4.1 正式主线产出：`track1_v41_clean_comparison.json`（含对称 `mid/mid`、50/50 跨家族集成、`reset_slope` 稳健性与 LOO/`h239` 审计摘要）、`track1_v41_module1_ab_summary.json`、`track1_v41_step6a_run_log.json`、`track1_v41_step6b_mid_run_log.json`；
  - `llm_cache/` 仅保留 6 份无损正式 Version B 缓存（共 2,140 条有效记录）与 `batch_raw/` 原始批响应。
- **`01_研究设计与推进/代码与探针/`（19 个活跃脚本）**：涵盖 NS (2010) 求解与代码审计、GE-v4 四套纯理论求解与扩展、SPP v4.1 提示词与统一客户端、Track 1 运行与评估器及 `fig1–fig5` 绘图脚本，全部通过语法与传递导入验证。
