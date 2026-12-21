# 槽位 03：方法论诊断消融（思考深度、Flash 模型、记忆长度与 X-ray 思维链）

本槽位完整归档 DeepSeek 全部方法论、思考强度与提示词诊断产物（均已独立隔离，不混入正式主表，完整保留供论文机制剖析与审稿回应引用）：

## 一、早期方法论消融（2026-12-20）
- `diag_exp1_long24_memory_deepseek-v4-pro_medium.json`：24 个月长记忆修复 6m 短期失忆效应。
- `diag_exp2_thinking_ablation_deepseek.json`：证实 `v4-pro NONE` 与 `flash NONE` 在降成本时反向涨价、`flash MEDIUM` 月频飙升至 `17.45%`，锁定主线严禁关闭深度思考并禁用 `flash`。
- `diag_exp3_cgk_modeld_deepseek-v4-pro.json`：旧版 `rho090` 滚动窗口 Model D + 含旧 L147 提示 CGK 诊断，已被新版 `deepseek_model_d_rho099_cgk.json` 正式替代。

## 二、Round 2 `HIGH` 微创诊断与 X-ray 四版本 A/B（2026-12-21）
- `diag_deepseek_high_opt.json`：88 次 `HIGH + neutral_acct + C2 文案修复` 微创探针。
- `xray_prompt_ab_summary_high.json`：40 次原始思维链 A/B 对比（`v1` / `v2` / `v2b` / `v3`，实付 `$2.10`，原始思维链留存于 `实验输出/llm_cache/xray_*.jsonl`），按 CS 2026 Appendix A.1 否决改写为利润最大化的 `v2/v2b`，定位未写明逐月非锁价与预计算 `-5.0%` 缺口两处物理歧义。

## 三、DeepSeek 三档思考强度 × CS 2026 纯净提示词结案消融（2026-12-21 深夜至 12-22 凌晨，48 次全量无损存证）
运行脚本：`01_研究设计与推进/代码与探针/probe_deepseek_v3_effort_funnel.py`（累计实付 `$1.9401`，**48/48 条完整保存 `system_prompt`、`user_prompt`、完整 `thinking_message`（`reasoning_content`）、`raw_text`、`finish_reason`、`request_params` 与完整 API `raw_response`**）：
- `deepseek_v3_effort_funnel_summary.json` 与 `deepseek_v3_effort_funnel_full_records.jsonl`（`4.7 MB`，36 条：`LOW` / `HIGH` / `MAX` × 6 生死格点 × `reps=2`，严格 CS 2026 合规 `v3` + 修正纯个体 Mod B，`$1.3852`）。
- `deepseek_v3b_no_benchmark_summary.json` 与 `deepseek_v3b_no_benchmark_full_records.jsonl`（`1.8 MB`，12 条：`HIGH` × `v3b` 进一步删去 `Single-month frictionless benchmark price` 单行消除出题人 cue，`$0.5549`）。

### 核心结案发现（正式止损 DeepSeek 单模型调优，转入 09 号计划多模型扩展）
1. **档位结论**：`LOW` 在 `16,384` 上限触发截断且洗没异象 2（`Mod B` 变 `0 vs 0`）；`MAX` 虽零截断（`131,072`）却令高通胀 `f10, g=-5%` 均值由 `+5.5%` 恶化至 `+9.0%` 且稳态 `g=-5%` 破防跳 `+6%`；`HIGH`（官方中/默认档，`llm_client.py` 已将 `MEDIUM` 统一映射至 `high`）为唯一合理档位。
2. **过度推理“做题家失效”机制铁证**：即便在 `v3b` 彻底清空所有账表暗示后，`f10, g=-5%` 四次均值仍钉死在 `+5.5%`（RE 与 Gemini Carbon 均为 `0.0%`）。原始 `thinking_message` 证实 DeepSeek-V4-Pro（平均思考 `16.9k–28.9k` tokens，为 Gemini 4 Carbon `1,060` tokens 的 16–27 倍）会自发手算近似贝尔曼方程，却遗漏了随机特质成本冲击（$\sigma_\varepsilon=4.15\%$）的 Dixit–Pindyck 等待期权，误用确定性 Sheshinski–Weiss 窄触发界（`$95.5`）并提前打包高通胀。
3. **方法论价值**：这 48 条完整思维链直接回应 Nagel (2026) 质疑，证实强数学推理模型在一般均衡经济主体模拟中存在“过度做题化反噬”边界，为效仿 Coppola & Schaab (2026) 构建跨厂商异质多群体一般均衡（Gemini / GPT / Claude / DeepSeek）提供决定性微观证据。
