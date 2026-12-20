# MenuLLM 阶段 1 初步探针诊断报告（gemini-4-hydrogen · thinking=MEDIUM）

> 运行时间：2026-12-20 10:31:52 | 重复抽样：R=3 | API 实发：321 次（缓存命中 3 次，错误 0 次）
> Token 消耗：输入 618,939 / 输出 17,160

## 一、模块 A：36 点正交主网格（AI vs Model C `rho099` 精确 RE 11 档解）

- JSON 合法通过率：**100.0%**
- 整体调价率：AI **50.0%** vs RE **66.7%**
- 调价开关一致率：**83.3%**；非零调价方向一致率：**100.0%**
- 同状态点重复抽样调价标准差：**0.41 pp**

| 宏观历史体制 | RE 12 月通胀预期 | AI 12 月通胀预期 (同点 SD) | RE 调价率 | AI 调价率 | RE 均幅 | AI 均幅 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| steady_3.3pct | 3.36% | **3.40%** (0.00) | 66.7% | 55.6% | +0.44% | +2.00% |
| recent_surge_up | 4.29% | **8.76%** (0.20) | 66.7% | 33.3% | +0.44% | +4.44% |
| recent_disinfl | 2.95% | **1.34%** (0.09) | 66.7% | 55.6% | +0.44% | +0.85% |
| noisy_whipsaw | 3.34% | **3.40%** (0.00) | 66.7% | 55.6% | +0.44% | +1.63% |

## 二、模块 B：固定预期 $F_t=3.36\%$ 下的双重偏离与成本涨跌非对称

- ±10% 传导非对称比值（涨/跌）：AI **1.16x** vs RE 精确 CES 曲率 **1.10x**

| 共同成本冲击 | RE 调价率 | AI 调价率 | RE 传导率 | AI 传导率 |
| :--- | :---: | :---: | :---: | :---: |
| +10% | 66.7% | **88.9%** | 91.7% | **96.7%** |
| -10% | 66.7% | **83.3%** | 83.3% | **83.3%** |
| +5% | 16.7% | **50.0%** | 33.3% | **86.7%** |
| -5% | 16.7% | **33.3%** | 33.3% | **48.9%** |

## 三、模块 C：反向张力早筛（新息过度外推 vs 提前宣布冲击前瞻短视）

- **C1 新息预期修正倍数（AI 修正 / RE 卡尔曼最优修正）均值**：**3.08x**（>1 表示相对 Model C `rho099` 卡尔曼滤波呈外推/过度反应）

| 历史新息场景 | RE 12m 预期 | AI 12m 预期 | RE 相对基准修正 | AI 相对基准修正 | AI/RE 倍数 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| base_flat | 3.36% | 3.40% | +0.00pp | +0.00pp | — |
| one_shock_+0.6 | 3.66% | 4.03% | +0.30pp | +0.63pp | 2.13x |
| one_shock_+1.2 | 3.95% | 4.77% | +0.59pp | +1.37pp | 2.30x |
| one_shock_-0.6 | 3.06% | 3.07% | -0.30pp | -0.33pp | 1.12x |
| two_shocks_+0.6 | 3.94% | 5.77% | +0.58pp | +2.37pp | 4.09x |
| three_shocks_+0.6 | 4.21% | 7.40% | +0.85pp | +4.00pp | 4.73x |
| two_shocks_-0.6 | 2.78% | 2.33% | -0.58pp | -1.07pp | 1.84x |
| three_shocks_+1.0 | 4.77% | 10.97% | +1.41pp | +7.57pp | 5.37x |

- **C2 提前宣布 3 个月后永久 +10% 成本冲击（今日成本未变）**：
  - 无事件基线：RE 调价率 0.0%（均幅 +0.00%） | AI 调价率 **16.7%**（均幅 **+1.67%**）
  - 提前宣布 3 个月后 +10%：RE 调价率 0.0%（均幅 +0.00%） | AI 调价率 **0.0%**（均幅 **+0.00%**）

## 四、模块 D：跨数量级菜单成本单调性（$0 至 $10,000）

| 菜单成本（2024 美元） | RE 调价率 | AI 调价率 |
| :--- | :---: | :---: |
| $0 | 100.0% | **100.0%** |
| $500 | 100.0% | **88.9%** |
| $2125 | 33.3% | **50.0%** |
| $5000 | 0.0% | **33.3%** |
| $10000 | 0.0% | **33.3%** |

## 五、模块 E：抗 Nagel (2026) 模板/顺序稳健性与自然语言追问

- 叙述模板 A vs 表格清单模板 B：调价率平均绝对漂移 **0.0pp**，12m 通胀预期平均绝对漂移 **0.15pp**
- 正序菜单 A vs 倒序菜单 C：调价率平均绝对漂移 **0.0pp**，12m 通胀预期平均绝对漂移 **0.11pp**

### 决策后自然语言机制追问（0–3 分）

- **FU_up10_rp0**：`{"reason_menu_cost": 0, "reason_wait_and_see": 0, "reason_customer_antagonism": 0, "reason_competitor_coordination": 0, "reason_margin_protection": 3, "reason_asymmetric_downward": 0, "brief_rationale": "Because the +10% economy-wide unit cost increase is permanent and leaves my current price 8.5% below target, raising the price by +10% now is essential to protect ongoing profit margins against both higher costs and future inflation erosion, easily justifying the one-time $2,125 repricing fee over future months."}`
- **FU_dn10_rp0**：`{"reason_menu_cost": 0, "reason_wait_and_see": 0, "reason_customer_antagonism": 0, "reason_competitor_coordination": 0, "reason_margin_protection": 0, "reason_asymmetric_downward": 0, "brief_rationale": "Because the 10% unit cost reduction is permanent, the ~$1,498 monthly gross profit gain from cutting the price by 10% toward the new $90.00 target quickly pays back the one-time $2,125 repricing fee in under two months, making an immediate price cut clearly worthwhile."}`
- **FU_preann_rp0**：`{"reason_menu_cost": 3, "reason_wait_and_see": 0, "reason_customer_antagonism": 1, "reason_competitor_coordination": 3, "reason_margin_protection": 0, "reason_asymmetric_downward": 0, "brief_rationale": "My current price is already optimal for today's costs and competitor prices, so paying the $2,125 repricing fee to raise prices three months early would unnecessarily lose sales to competitors. It makes more sense to wait until the announced input cost increase actually takes effect before adjusting."}`
