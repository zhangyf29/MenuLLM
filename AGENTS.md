# 工作区说明（LLM 与理论模型）

## 项目名称与定位
- **项目短名 / 仓库代号**：`MenuLLM`
- **中文项目名**：企业通胀预期与状态依赖定价（大模型结构模拟）
- **英文暂定名**：*Menu Costs, Inflation Expectations, and AI Price-Setters*
- **GitHub 仓库**：`https://github.com/zhangyf29/MenuLLM.git`（已初始化本地 Git，`main` 分支同步，`.gitignore` 已排除 `02_参考文献/`）

本项目聚焦**企业通胀预期（暂时性 vs 持久性）与状态依赖定价（基于大语言模型一般均衡结构模拟）**。在方法论上借鉴 Coppola & Schaab (2026) 的双经典正交组合替换范式，采用「两层错峰一般均衡」主线：以 Nakamura & Steinsson (2010, *QJE*；含 2021 勘误，中间品份额 $s_m=0.70$) 的原版 3 维单部门（Model A）与 6/14 部门（Model B）一般均衡锁定原文一致性锚点，并在单部门中位数上叠加 Stock & Watson (2007) / CG (2015) / BGMS (2020) 持久性/暂时性名义总需求趋势分解构成 4 维一般均衡主模型（Model C），辅以同源私人信号微观信息对照（Model D）。命名与问题界定严格以核心经济学问题为准，不使用“企业版 CS2026”这类代称。

## 目录结构
- `index.html`：工作区根目录纯离线总导航页，一键直达唯一主页面、英文初稿、文献精读与核心目录。
- `01_研究设计与推进/`：当前一般均衡主线的**唯一长期主页面**为 [1.论文框架与结果.html](file:///C:/Users/zhangyf/Desktop/LLM%E4%B8%8E%E7%90%86%E8%AE%BA%E6%A8%A1%E5%9E%8B/01_%E7%A0%94%E7%A9%B6%E8%AE%BE%E8%AE%A1%E4%B8%8E%E6%8E%A8%E8%BF%9B/1.%E8%AE%BA%E6%96%87%E6%A1%86%E6%9E%B6%E4%B8%8E%E7%BB%93%E6%9E%9C.html)（2026-12-25 合并原看板精华并清理中间文档），另保留底层数学规范 `02_一般均衡数学模型与校准规范.md`、阶段清单 `03_任务清单与推进路线.md` 与逐字提示词定稿 `MenuLLM_口语化汇报体提示词_中英文对照.txt`；子目录包括：
  - `代码与探针/`：一般均衡求解器（`ns2010_ge_solver.py`、`ge_4d_persistent_solver.py`、`behavioral_ge_solver.py`、`run_ge_v4_audit.py`）、SNPP 九条协议口语化自由美元报价库（`prompts_natural.py`）与实验执行脚本；
  - `实验输出/`：GE-v4 八方纯理论封版产物（`ge_v4_master_summary.json`、`pure_theory_policy_counterfactuals_v4.json`、`round1/3/4_*.json`、三张高清图）及历史 `$2,117` 主线对照 JSON 与 `llm_cache/`；
  - `99_探索性实验与归档/`：独立封存不进入跨家族正式主表的探索性尝试、SNPP 全栈先导缓存与审稿产物（`03_诊断消融_思考深度与历史记忆/natfree_explore/`）、研究拓展与历史阶段快照（含 `01_deepseek_mc8200_频率重校准探索/`、`02_研究拓展_央行沟通与关税叙事/`、`03_诊断消融_思考深度与历史记忆/`、`04_历史阶段报告归档/`、`05_gemini_旧版提示词小测与思考存证/`）。
- `02_参考文献/`：全部学术文献与转码文件，严禁与研究设计文档混放。
  - `01_方法论与核心参考/`：Coppola & Schaab (2026) 正文与附录及其精读报告，以及识别批评文献 Nagel (2026)。
  - `02_菜单成本与通胀预期/`：主研究课题的 8 篇核心顶刊与工作论文（PDF、MinerU Markdown 子目录与梳理报告）。
  - `03_前期备选文献/`：早期评估过的备选文献（Jones & Tonetti 2020、Cornand & Heinemann 2014）。
  - `04_LLM经济主体文献/`：「经济模型 + LLM Agent」范式文献（含宏观/金融模拟、博弈合谋、合成预期与方法论批判）。
- `03_前期选题探索归档/`：已评估或暂缓的前期选题方案备忘，仅作历史参考。
- `04_论文初稿与写作/`：工作论文初稿、文献综述矩阵、NS (2010) 衔接大纲、核验版 `references.bib` 与 10 轮迭代日志（含分节原稿 `manuscript/` 与编译终稿 [MenuLLM_Working_Paper_Draft.md](file:///C:/Users/zhangyf/Desktop/LLM%E4%B8%8E%E7%90%86%E8%AE%BA%E6%A8%A1%E5%9E%8B/04_%E8%AE%BA%E6%96%87%E5%88%9D%E7%A8%BF%E4%B8%8E%E5%86%99%E4%BD%9C/MenuLLM_Working_Paper_Draft.md)）。

## 新会话启动必读顺序
1. 先读根目录 [项目记忆.md](file:///C:/Users/zhangyf/Desktop/LLM%E4%B8%8E%E7%90%86%E8%AE%BA%E6%A8%A1%E5%9E%8B/%E9%A1%B9%E7%9B%AE%E8%AE%B0%E5%BF%86.md)，掌握当前选题结论、核心待解谜题与工程共识。
2. 再读 [03_任务清单与推进路线.md](file:///C:/Users/zhangyf/Desktop/LLM%E4%B8%8E%E7%90%86%E8%AE%BA%E6%A8%A1%E5%9E%8B/01_%E7%A0%94%E7%A9%B6%E8%AE%BE%E8%AE%A1%E4%B8%8E%E6%8E%A8%E8%BF%9B/03_%E4%BB%BB%E5%8A%A1%E6%B8%85%E5%8D%95%E4%B8%8E%E6%8E%A8%E8%BF%9B%E8%B7%AF%E7%BA%BF.md)，确认当前所处阶段与下一步动作。

## 关联文献库与维护规则
- 本项目在 Zotero 中对应专题分类「菜单成本与通胀预期」（Cloud Key `K5EIRMH8`，共 8 篇核心文献且均已挂载 PDF），以及方法论外延专题分类「LLM经济主体与结构模型」（Cloud Key `AJUXT38J`）。
- **文档更新约定（长期偏好）**：今后不再新建 `.md` 阶段总结、进展报告或说明文档，所有新增进展、模型公式、实验结果与流程更新统一直接写入唯一主页面 [1.论文框架与结果.html](file:///C:/Users/zhangyf/Desktop/LLM%E4%B8%8E%E7%90%86%E8%AE%BA%E6%A8%A1%E5%9E%8B/01_%E7%A0%94%E7%A9%B6%E8%AE%BE%E8%AE%A1%E4%B8%8E%E6%8E%A8%E8%BF%9B/1.%E8%AE%BA%E6%96%87%E6%A1%86%E6%9E%B6%E4%B8%8E%E7%BB%93%E6%9E%9C.html)，同步维护根目录导航 [index.html](file:///C:/Users/zhangyf/Desktop/LLM%E4%B8%8E%E7%90%86%E8%AE%BA%E6%A8%A1%E5%9E%8B/index.html)。
- 未经用户明确同意，严禁删除任何文件或目录（包括早期探索与归档文档）。
- 凡目录结构调整或研究设计发生重大修订，须同步更新本文件与 `项目记忆.md`。
