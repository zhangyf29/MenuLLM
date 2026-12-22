# 槽位 05：Gemini 4 Carbon 旧版数学化提示词 36 条小测与全量思考存证

本槽位归档 2026-12-22 凌晨在旧版数学化 `prompts.py`（`$2,117`、`neutral_acct=False`、官方默认温度、`includeThoughts=True`）下完成的 Gemini 4 Carbon (`MEDIUM`) 36 条端到端小测全部产物，与后续按 Coppola & Schaab (2026) Appendix A 去数学化重写提示词后的新主线严格隔离。

## 一、归档文件清单

- `gemini_carbon_2117_mini_test_summary.json`：36 条小测账单审计、4 个模块（C1 / Mod B / Model D 2Q / C2 4 格点）指标汇总与 6 条代表性完整 `thinking_message` 摘录。
- `gemini_carbon_2117_mini_test_full_records.jsonl`（`571 KB`）：36/36 全量无损记录，逐条保存 `system_prompt`、`user_prompt`、`request_params`、`finish_reason`、完整 `reasoning_text`（thinking message）、`raw_text`、`parsed`、完整 API `raw_response`、token 用量与精确单条费用。
- `llm_cache/`（已被 `.gitignore` 忽略，本地完整保留）：
  - `clean2117_mini_test_gemini-4-carbon_medium.jsonl`（36 条去重主缓存）与 `.batch_jobs.json`；
  - `clean2117_probe_gemini-4-carbon_medium.jsonl`（16 条：8 条 C1 + 8 条纯个体 Mod B）；
  - `clean2117_model_d_cgk_gemini-4-carbon_medium.jsonl`（16 条：Model D Draw 1 前 2 季度 × 8 企业）；
  - `clean2117_c2_gemini-4-carbon_medium.jsonl`（4 条：C2 `L=3,1 × a=0 × gap∈{-0.05, 0.00}`）；
  - `batch_raw/batches_o1ph4s95inrgnnymnhgj3p9pcq9i69nx3re7.json`（`411 KB`，Google Batch API 原始完整返回体）。

## 二、技术验证价值（全部保留复用）

1. **全量思考留存与 Batch 5 折链路完全跑通**：`llm_client.py` 升级开启 `includeThoughts: True`、`maxOutputTokens=16384`、省略 `temperature` 走官方默认，并修复 Batch 响应解析 `NameError`、丢字段问题与 `urllib` 复用 `Request` 对象重试触发 Proxy 403 的深坑。实测 36/36 全部 `STOP` 零截断、36/36 返回完整思考正文与 `raw_response`，2 条直连（`$0.0829`）+ 34 条 Batch 5 折（`$0.4408`，均价 `$0.0130/条`）总计实付仅 **`$0.5238`**。
2. **思考风格与 DeepSeek 截然不同**：Gemini `thoughts_tokens` 均值仅 `841.6`（中位数 `807.5`、最大 `1,999`），为 DeepSeek `HIGH` 的 1/20；4 个模块初测信号均健康（C1 `0.78x→1.64x` 切换比 `2.09x`；纯个体 Mod B `+10%/-10% = 100%/60% (1.67x)`、`+5%/-5% = 60%/0%`；Model D 16/16 合法且跨企业分歧为同期 `re_12m_window` 的 1.5–2.0 倍；C2 中心 4 点全 `0%` 无恐慌抢跑）。

## 三、封存原因（核心方法论转折）

审读这 36 条首次完整捕获的 Gemini `thinking_message` 后发现，尽管 Gemini 没有陷入 DeepSeek 式的两万字贝尔曼循环，思考原文中依然直接出现 `Applying formal S,s pricing theory... curvature cost of $135,000... monthly variance 0.001764`、`under CES demand` 与 `strict Bayesian Kalman filter`。对照 Coppola & Schaab (2026) 正文 Section 2.3 与 Appendix A 确认，根源在于旧版 `prompts.py` 过度数学化、直接写入了贴现率（`4% / 0.34%`）、静态一阶条件最优加成（`33.3%`）以及 `demand elasticity` / `unobserved persistent underlying trend` / 状态空间参数等教科书术语。

因此立即暂停一切高档位 Gemini 调用，将本批旧版数学化提示词小测结果完整封存于此作为对照档案，待按 CS (2026) Appendix A 彻底重构为去数学化、无 FOC/贴现率、保留 100% 数量等价的商业自然语言提示词后，再重新开展极小样本对照与正式主线实验。
