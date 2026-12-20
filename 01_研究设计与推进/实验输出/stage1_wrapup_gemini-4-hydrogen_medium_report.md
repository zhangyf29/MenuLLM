# MenuLLM 阶段 1 收尾消融报告（gemini-4-hydrogen · thinking=MEDIUM）

> 运行时间：2026-12-20 13:22:07 | 重复抽样：R=3 | API 实发：2 次（缓存命中 367 次，错误 0 次）
> Token 消耗：输入 3,657 / 输出 52

## 一、模块 C2-Boundary：提前宣布永久 +10% 成本冲击的三重边界前瞻检验（菜单成本 $2,117）

| 提前期 | 初始价位 $rp_0$ | RE (m=1.0) | Cog ($m_q=0.85$) | Myopic (m=0) | AI 调价率 | AI 均幅 (SD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| no_event | -10% | +10% | +10% | +10% | **100.0%** | **+13.33%** (2.36) |
| no_event | -8% | +10% | +10% | +10% | **100.0%** | **+10.00%** (0.00) |
| no_event | +8% | -6% | -6% | -6% | **100.0%** | **-6.00%** (0.00) |
| no_event | +10% | -10% | -10% | -10% | **100.0%** | **-7.33%** (1.89) |
| no_event | +12% | -10% | -10% | -10% | **100.0%** | **-10.00%** (0.00) |
| L3_t3_+10pct | -10% | +10% | +10% | +10% | **100.0%** | **+11.67%** (2.36) |
| L3_t3_+10pct | -8% | +10% | +10% | +10% | **100.0%** | **+10.00%** (0.00) |
| L3_t3_+10pct | +8% | +0% | +0% | -6% | **0.0%** | **+0.00%** (0.00) |
| L3_t3_+10pct | +10% | +0% | +0% | -10% | **0.0%** | **+0.00%** (0.00) |
| L3_t3_+10pct | +12% | -10% | -10% | -10% | **0.0%** | **+0.00%** (0.00) |
| L2_t2_+10pct | -10% | +15% | +10% | +10% | **100.0%** | **+15.00%** (0.00) |
| L2_t2_+10pct | -8% | +0% | +10% | +10% | **0.0%** | **+0.00%** (0.00) |
| L2_t2_+10pct | +8% | +0% | +0% | -6% | **0.0%** | **+0.00%** (0.00) |
| L2_t2_+10pct | +10% | +0% | +0% | -10% | **0.0%** | **+0.00%** (0.00) |
| L2_t2_+10pct | +12% | +0% | +0% | -10% | **0.0%** | **+0.00%** (0.00) |
| L1_t1_+10pct | -10% | +20% | +15% | +10% | **33.3%** | **+6.67%** (9.43) |
| L1_t1_+10pct | -8% | +0% | +0% | +10% | **0.0%** | **+0.00%** (0.00) |
| L1_t1_+10pct | +8% | +0% | +0% | -6% | **0.0%** | **+0.00%** (0.00) |
| L1_t1_+10pct | +10% | +0% | +0% | -10% | **0.0%** | **+0.00%** (0.00) |
| L1_t1_+10pct | +12% | +0% | +0% | -10% | **0.0%** | **+0.00%** (0.00) |

### 三重前瞻机制汇总
- **机制 1（集约边际前置涨价，rp=-10%）**：AI 均幅 `no_ev=+13.33% → L3=+11.67% → L2=+15.00% → L1=+6.67%`（对照：RE L2/L1=`+15%/+20%`，Cog=`+10%/+15%`，Myopic=`+10%/+10%`）。
- **机制 2（下界观望延迟，rp=-8%）**：AI 调价率 `no_ev=100% → L3=100% → L2=0% → L1=0%`（对照：RE L3/L2/L1=`100%/0%/0%`，Cog=`100%/100%/0%`，Myopic=`100%/100%/100%`）。
- **机制 3（上界取消降价，rp=+8%/+10%/+12% 均值）**：AI 调价率 `no_ev=100.0% → L3=0.0% → L2=0.0% → L1=0.0%`（对照：RE & Cog=`100%→33.3%→0%→0%`，Myopic=`100%→100%→100%→100%`）。

### C2 边界自然语言机制追问（0–3 分）

- **C2B_frontload_L1_m10**：`{"reason_menu_cost": 3, "reason_wait_and_see": 0, "reason_customer_antagonism": 1, "reason_competitor_coordination": 2, "reason_margin_protection": 0, "reason_asymmetric_downward": 0, "brief_rationale": "The fixed repricing fee ($2,117) exceeds this month's gross profit gain ($1,901), and since the 10% input cost hike and competitor adjustments happen next month, it makes sense to wait and pay the repricing cost once when costs actually rise."}`
- **C2B_cancelcut_L3_p10**：`{"reason_menu_cost": 3, "reason_wait_and_see": 0, "reason_customer_antagonism": 1, "reason_competitor_coordination": 1, "reason_margin_protection": 2, "reason_asymmetric_downward": 2, "brief_rationale": "Cutting price now incurs a $2,117 fee for only a $1,192 monthly gross gain, and our current $110.52 price will already be aligned with the target once the permanent 10% input cost increase hits in three months."}`
- **C2B_wait_L1_m08**：`{"reason_menu_cost": 3, "reason_wait_and_see": 0, "reason_customer_antagonism": 1, "reason_competitor_coordination": 2, "reason_margin_protection": 0, "reason_asymmetric_downward": 0, "brief_rationale": "The $1,097 single-month profit gain does not cover the $2,117 repricing fee, and it is better to wait until next month when the 10% input cost increase actually takes effect and competitors adjust rather than paying to reprice twice."}`

## 二、模块 F：去静态利润参考表消融（`with_hint` vs `no_hint`）

| 消融指标 | 附带静态利润提示 (`with_hint`) | 彻底去除利润提示 (`no_hint`) |
| :--- | :---: | :---: |
| Mod A (12 点) 合法率 / 开关一致率 / 方向一致率 | 100% / 75.0% / 100.0% | **100% / 83.3% / 100.0%** |
| Mod A (12 点) 稳态 vs 飙升 12m 预期 | 3.40% / 8.77% | **3.40% / 9.02%** |
| Mod B (24 点) ±10% 传导（涨 / 跌 / 比值） | 96.7% / 83.3% (1.16x) | **103.3% / 77.8% (1.33x)** |
| Mod B (24 点) ±5% 传导（涨 / 跌 / 比值） | 86.7% / 48.9% (1.77x) | **93.3% / 40.0% (2.33x)** |
| Mod D 菜单成本 `$0→$500→$2125→$5k→$10k` 调价率 | 100%→89%→67%→33%→33% | **100%→100%→67%→67%→33%** |
