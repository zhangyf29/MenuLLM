# MenuLLM 阶段 1 收尾消融报告（gemini-4-carbon · thinking=LOW）

> 运行时间：2026-12-20 13:18:12 | 重复抽样：R=3 | API 实发：0 次（缓存命中 369 次，错误 0 次）
> Token 消耗：输入 0 / 输出 0

## 一、模块 C2-Boundary：提前宣布永久 +10% 成本冲击的三重边界前瞻检验（菜单成本 $2,117）

| 提前期 | 初始价位 $rp_0$ | RE (m=1.0) | Cog ($m_q=0.85$) | Myopic (m=0) | AI 调价率 | AI 均幅 (SD) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| no_event | -10% | +10% | +10% | +10% | **100.0%** | **+11.67%** (2.36) |
| no_event | -8% | +10% | +10% | +10% | **100.0%** | **+10.00%** (0.00) |
| no_event | +8% | -6% | -6% | -6% | **0.0%** | **+0.00%** (0.00) |
| no_event | +10% | -10% | -10% | -10% | **100.0%** | **-10.00%** (0.00) |
| no_event | +12% | -10% | -10% | -10% | **100.0%** | **-10.00%** (0.00) |
| L3_t3_+10pct | -10% | +10% | +10% | +10% | **100.0%** | **+15.00%** (0.00) |
| L3_t3_+10pct | -8% | +10% | +10% | +10% | **100.0%** | **+10.00%** (0.00) |
| L3_t3_+10pct | +8% | +0% | +0% | -6% | **0.0%** | **+0.00%** (0.00) |
| L3_t3_+10pct | +10% | +0% | +0% | -10% | **0.0%** | **+0.00%** (0.00) |
| L3_t3_+10pct | +12% | -10% | -10% | -10% | **0.0%** | **+0.00%** (0.00) |
| L2_t2_+10pct | -10% | +15% | +10% | +10% | **100.0%** | **+15.00%** (0.00) |
| L2_t2_+10pct | -8% | +0% | +10% | +10% | **100.0%** | **+10.00%** (0.00) |
| L2_t2_+10pct | +8% | +0% | +0% | -6% | **0.0%** | **+0.00%** (0.00) |
| L2_t2_+10pct | +10% | +0% | +0% | -10% | **0.0%** | **+0.00%** (0.00) |
| L2_t2_+10pct | +12% | +0% | +0% | -10% | **0.0%** | **+0.00%** (0.00) |
| L1_t1_+10pct | -10% | +20% | +15% | +10% | **0.0%** | **+0.00%** (0.00) |
| L1_t1_+10pct | -8% | +0% | +0% | +10% | **0.0%** | **+0.00%** (0.00) |
| L1_t1_+10pct | +8% | +0% | +0% | -6% | **0.0%** | **+0.00%** (0.00) |
| L1_t1_+10pct | +10% | +0% | +0% | -10% | **0.0%** | **+0.00%** (0.00) |
| L1_t1_+10pct | +12% | +0% | +0% | -10% | **0.0%** | **+0.00%** (0.00) |

### 三重前瞻机制汇总
- **机制 1（集约边际前置涨价，rp=-10%）**：AI 均幅 `no_ev=+11.67% → L3=+15.00% → L2=+15.00% → L1=+0.00%`（对照：RE L2/L1=`+15%/+20%`，Cog=`+10%/+15%`，Myopic=`+10%/+10%`）。
- **机制 2（下界观望延迟，rp=-8%）**：AI 调价率 `no_ev=100% → L3=100% → L2=100% → L1=0%`（对照：RE L3/L2/L1=`100%/0%/0%`，Cog=`100%/100%/0%`，Myopic=`100%/100%/100%`）。
- **机制 3（上界取消降价，rp=+8%/+10%/+12% 均值）**：AI 调价率 `no_ev=66.7% → L3=0.0% → L2=0.0% → L1=0.0%`（对照：RE & Cog=`100%→33.3%→0%→0%`，Myopic=`100%→100%→100%→100%`）。

### C2 边界自然语言机制追问（0–3 分）

- **C2B_frontload_L1_m10**：`{"reason_menu_cost": 3, "reason_wait_and_see": 0, "reason_customer_antagonism": 2, "reason_competitor_coordination": 3, "reason_margin_protection": 1, "reason_asymmetric_downward": 0, "brief_rationale": "Raising our price by 10% today wouldn't even recoup the fixed repricing fee this month and would force us to pay a second fee—and hit customers with back-to-back hikes—when the 10% cost increase arrives next month. At the same time, jumping 20% ahead of the cost hike would put us way above competitors' current prices, so it makes far more sense to wait one month and make a single large adjustment alongside the rest of the market."}`
- **C2B_cancelcut_L3_p10**：`{"reason_menu_cost": 3, "reason_wait_and_see": 0, "reason_customer_antagonism": 1, "reason_competitor_coordination": 1, "reason_margin_protection": 3, "reason_asymmetric_downward": 2, "brief_rationale": "Cutting my price now costs $2,117 to gain at most ~$1,192 per month for only three months before the guaranteed 10% input cost jump arrives in month t+3, at which point my current $110.52 price will already align closely with the new higher cost structure and ongoing inflation. Paying the repricing fee twice—once to cut now and again to raise in three months—makes no financial sense."}`
- **C2B_wait_L1_m08**：`{"reason_menu_cost": 3, "reason_wait_and_see": 0, "reason_customer_antagonism": 1, "reason_competitor_coordination": 3, "reason_margin_protection": 2, "reason_asymmetric_downward": 0, "brief_rationale": "With a guaranteed 10% industry-wide cost jump arriving next month, paying the $2,117 repricing fee today only gains about $1,097 in single-month profit before competitors raise their prices, while jumping directly to a massive +20% increase prematurely would crash our sales volume this month. It makes much more sense to save the repricing fee now and execute one large price hike next month right alongside competitors when the cost increase actually hits."}`

## 二、模块 F：去静态利润参考表消融（`with_hint` vs `no_hint`）

| 消融指标 | 附带静态利润提示 (`with_hint`) | 彻底去除利润提示 (`no_hint`) |
| :--- | :---: | :---: |
| Mod A (12 点) 合法率 / 开关一致率 / 方向一致率 | 100% / 75.0% / 100.0% | **100% / 75.0% / 100.0%** |
| Mod A (12 点) 稳态 vs 飙升 12m 预期 | 3.40% / 9.56% | **3.40% / 9.17%** |
| Mod B (24 点) ±10% 传导（涨 / 跌 / 比值） | 100.0% / 71.7% (1.40x) | **94.4% / 59.4% (1.59x)** |
| Mod B (24 点) ±5% 传导（涨 / 跌 / 比值） | 100.0% / 44.4% (2.25x) | **91.1% / 44.4% (2.05x)** |
| Mod D 菜单成本 `$0→$500→$2125→$5k→$10k` 调价率 | 100%→67%→33%→33%→0% | **100%→89%→33%→33%→33%** |
