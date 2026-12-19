# 01_研究设计与推进（MenuLLM 一般均衡主线）

本目录集中存放 `MenuLLM`（企业通胀预期与状态依赖定价：大模型结构一般均衡模拟）的全部现行研究设计、数学规范、RE 求解代码、实验输出与交互式展示看板。旧版纯局部均衡探索文件已全部清理，确保目录内所有文档与代码严格统一于一般均衡主线。

## 目录结构

- [01_核心问题与研究设计.md](file:///C:/Users/zhangyf/Desktop/LLM%E4%B8%8E%E7%90%86%E8%AE%BA%E6%A8%A1%E5%9E%8B/01_%E7%A0%94%E7%A9%B6%E8%AE%BE%E8%AE%A1%E4%B8%8E%E6%8E%A8%E8%BF%9B/01_%E6%A0%B8%E5%BF%83%E9%97%AE%E9%A2%98%E4%B8%8E%E7%A0%94%E7%A9%B6%E8%AE%BE%E8%AE%A1.md)：核心经济学问题、两层一般均衡架构（Model A/B/C/D）、四大经验谜题与 LLM 双引擎替换策略。
- [02_一般均衡数学模型与校准规范.md](file:///C:/Users/zhangyf/Desktop/LLM%E4%B8%8E%E7%90%86%E8%AE%BA%E6%A8%A1%E5%9E%8B/01_%E7%A0%94%E7%A9%B6%E8%AE%BE%E8%AE%A1%E4%B8%8E%E6%8E%A8%E8%BF%9B/02_%E4%B8%80%E8%88%AC%E5%9D%87%E8%A1%A1%E6%95%B0%E5%AD%A6%E6%A8%A1%E5%9E%8B%E4%B8%8E%E6%A0%A1%E5%87%86%E8%A7%84%E8%8C%83.md)：全部数学方程（家庭、迂回生产、贝尔曼方程、1D/2D Krusell–Smith、市场出清）、官方代码技术审计记录与校准参数表。
- [03_任务清单与推进路线.md](file:///C:/Users/zhangyf/Desktop/LLM%E4%B8%8E%E7%90%86%E8%AE%BA%E6%A8%A1%E5%9E%8B/01_%E7%A0%94%E7%A9%B6%E8%AE%BE%E8%AE%A1%E4%B8%8E%E6%8E%A8%E8%BF%9B/03_%E4%BB%BB%E5%8A%A1%E6%B8%85%E5%8D%95%E4%B8%8E%E6%8E%A8%E8%BF%9B%E8%B7%AF%E7%BA%BF.md)：阶段 0 至阶段 4 的详细推进计划与验收里程碑。
- [04_MenuLLM_模型公式与进度交互看板.html](file:///C:/Users/zhangyf/Desktop/LLM%E4%B8%8E%E7%90%86%E8%AE%BA%E6%A8%A1%E5%9E%8B/01_%E7%A0%94%E7%A9%B6%E8%AE%BE%E8%AE%A1%E4%B8%8E%E6%8E%A8%E8%BF%9B/04_MenuLLM_%E6%A8%A1%E5%9E%8B%E5%85%AC%E5%BC%8F%E4%B8%8E%E8%BF%9B%E5%BA%A6%E4%BA%A4%E4%BA%92%E7%9C%8B%E6%9D%BF.html)：本地打开即可浏览的交互式网页，包含四个模型全部公式推导、NS (2010) 复现对照、4D 一般均衡动态图表与阶段进度看板。
- [05_阶段0基准结果与任务同步报告.md](file:///C:/Users/zhangyf/Desktop/LLM%E4%B8%8E%E7%90%86%E8%AE%BA%E6%A8%A1%E5%9E%8B/01_%E7%A0%94%E7%A9%B6%E8%AE%BE%E8%AE%A1%E4%B8%8E%E6%8E%A8%E8%BF%9B/05_%E9%98%B6%E6%AE%B50%E5%9F%BA%E5%87%86%E7%BB%93%E6%9E%9C%E4%B8%8E%E4%BB%BB%E5%8A%A1%E5%90%8C%E6%AD%A5%E6%8A%A5%E5%91%8A.md)：阶段 0 完整基准结果汇总，逐项梳理 NS (2010) 复刻进展与 RE 基准下未出现的四大经验异象。
- `代码与探针/`：
  - `ns2010_ge_solver.py`：1:1 复刻 NS (2010, *QJE*) 2021 勘误官方单部门与多部门（6/14 部门）一般均衡 RE 求解器。
  - `ge_4d_persistent_solver.py`：4 维持久趋势单部门一般均衡 RE 求解器（含 2 维 Krusell–Smith 与逐期一维市场出清仿真）。
  - `info_micro_solver.py`：私人信号微观预期与信息干预对照求解器（CG / BGMS / CGK）。
  - `run_all_ge_benchmarks.py`：一键运行全部 RE 一般均衡与信息实验并导出结果。
  - `run_ns2010_audit_comparison.py`：Python 原版代码逐字复现（Track A）vs 修正三处隐患（Track B）及逐项消融核验脚本。
  - `run_ns2010_matlab_audit.py`：在独立副本上调用 MATLAB R2024a 实跑 NS (2010) 原版 8 组与三处修正版 8 组，并与 Python 双轨合并输出四方核验报告。
  - `plot_ge_benchmarks.py`：生成三张高清诊断与对照图。
- `实验输出/`：存放结构化结果 `ge_benchmark_summary.json`、四方核验记录 `ns2010_code_vs_corrected_audit.md/.json`、策略导出 `re_ge_policies.npz`、定量基线报告 `ge_benchmark_report.md` 及三张诊断图。
