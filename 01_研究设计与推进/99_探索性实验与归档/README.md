# 探索性实验与封存结果归档（`99_探索性实验与归档/`）

本目录专门存放项目推进过程中已完成的探索性尝试、敏感性实验与非主报告拓展材料，与正式报告主线（`01_研究设计与推进/实验输出/` 及唯一主页面 `1.论文框架与结果.html` 第 7.3 节跨家族正式表）严格隔离。凡封存于此的结果均保留完整原始 JSON、API 缓存与方法复盘，先导核心摘要已同步汇总至 `1.论文框架与结果.html` 第 6.3 与 7.2 节。

## 目录结构

| 子目录 | 存放内容 | 当前状态与封存原因 |
|---|---|---|
| `01_deepseek_mc8200_频率重校准探索/` | DeepSeek-V4-Pro (`MEDIUM`) 单参数菜单成本重校准至 `$8,200`（3.87× RE）的全部 5 份 JSON、10 份 JSONL 缓存与旧执行计划（共 1,414 次独立 `$8,200`/定界调用 + 22 次根因诊断） | **已完整封存**。该探索证实在无静态利润提示下强行通过提高菜单成本把 DeepSeek 压回 8.7% 需要不现实的月营收 8.2% 调价费，并诱发强预期前置加价、`-5.83%` 高通胀稳态扭曲与 `-2.691` 货币负过冲；正式主线已回归现实统一的 `$2,117` 菜单成本 + 如实报告调频 + 同频 RE 对照 |
| `02_研究拓展_央行沟通与关税叙事/` | 阶段 3 央行口头沟通（`hawkish / ambiguous`）、显式关税标签叙事与 50/50 池化拓展的 5 份 `stage3_*.json` 及说明（已由 `实验输出/` 正式迁入） | **归类为研究拓展（Extension）**，不作为纯 CS 2026 主体核心 |
| `03_诊断消融_思考深度与历史记忆/` | 早期 Exp 1–3、`diag_deepseek_high_opt.json`、`xray_prompt_ab_summary_high.json`、48 次 `LOW/HIGH/MAX × v3/v3b` 全量思维链结案记录，以及全新 **SNPP 九条协议 `v2-clean` 口语化自由美元报价全栈与 CS 2026 双类型异质 CES 混合产物（`natfree_explore/`，含 14 点无截断常规型、`proactive`、混合校准、64Q 精确 16-FE Model D、含 `tau=0` 对照共同成本 GE、四因子消融、`$83.40` 标度探针与 `natfree_master_audit_summary.json`，累计 3,603 条无损思维链、实付 `$18.71`）** | **DeepSeek 机理结案 + SNPP `v2-clean` 全栈两轮审稿闭环归档**（核心结果已同步写入主 HTML 看板） |
| `04_历史阶段报告归档/` | 早期阶段总结与研究设计快照（`00_MenuLLM_研究进展与理论贡献总报告.md`、`01_核心问题与研究设计.md`、`05_阶段0基准结果与任务同步报告.md`、`06_GE-v3三方纯理论封版与阶段1探针进度报告.md`）及 `ge_v3_backup/` | **历史快照归档**。核心内容已整合进唯一主页面 `1.论文框架与结果.html`，迁离顶层避免新会话误读旧进度 |
| `05_gemini_旧版提示词小测与思考存证/` | Gemini 4 Carbon (`MEDIUM`, 官方默认温度, `includeThoughts=True`, `neutral_acct=False`) 在旧版数学化提示词下的 36 条端到端小测（2 直连 + 34 Batch 5 折，实付 `$0.5238`，含全量 `full_records.jsonl`、`summary.json`、`llm_cache/` 与 `batch_raw/` 原始包） | **旧版提示词对比封存**。打通了 Batch 5 折与全量思考留存链路，但思考原文暴露出旧版提示词写入 4% 贴现率、33.3% FOC 最优加成与教科书术语会激活 `S,s / CES / Kalman` 做题人格；封存备查，待按 CS 2026 Appendix A 重写去数学化商业版提示词后重跑 |

## 保留在主输出目录（`实验输出/`）的可直接复用成果

以下成果完全符合 `$2,117` 统一物理环境与清洗版 `prompts.py`（已删 L147 信噪比与口头指导），留在 `01_研究设计与推进/实验输出/` 供 `$2,117` 新主线零成本直接复用：
- `pure_theory_policy_counterfactuals_v4.json` / `pure_theory_policy_counterfactuals.json`：GE-v4 八方纯理论精确序列空间 MIT 政策反事实汇总；
- `deepseek_model_d_rho099_cgk.json` 及 `llm_cache/master_model_d_cgk_deepseek-v4-pro_medium.jsonl`：DeepSeek (`$2,117`) 在 `rho099` 严格固定目标 Model D（`beta_CG = +0.117`, `beta_ind_FE = -0.285`）与干净版 CGK 2018（`w = 0.881 / 0.754`）的 328/328 零报错实测。
