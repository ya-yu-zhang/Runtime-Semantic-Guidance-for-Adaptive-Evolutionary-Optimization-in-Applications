# S9 实验设计与执行规范

> 版本：v1.0（2026-09-14）
> 目标：把主论文 Section VI 与补充材料 Section S9 中"已设计但未执行"的对照实验，落地为**可直接运行的配置与代码**。
> 对应代码：`core/rule_based_orchestrator.py`、`baselines/rldde.py`、`baselines/pgde.py`、`experiments/run_s9_experiments.py`
> 对应配置：`experiments/s9_experiments.yaml`（基线参数继承 `configs/default.yaml`）

---

## 0. ⚠️ 事实更正（执行前必读）

**论文当前的 L4 表述与代码实现不符，必须先更正。**

论文 Limitations (L4) 与 S9.4 假设"知识图谱在 30 次独立运行之间累积经验"。但代码核查结果表明**报告结果所用的协议恰恰是相反的那个**：

| 环节 | 代码事实 |
|------|---------|
| `experiments/run_planB_experiments.py:103/106/110/112/177/194` | 调用 `run_benchmark_suite(suite, config)`，**未传** `knowledge_graph` |
| `experiments/unified_runner.py:177-205` | `knowledge_graph` 默认 `None`，原样传给 `LLMRLCCCAOptimizer` |
| `core/integration.py:309-316` | `knowledge_graph is None` 且 `enable_kg=True` → **每次构造优化器都新建一个空 KG** |
| `experiments/unified_runner.py:355-357` | 每次 run 都调用 `run_single_trial` → 每次新建优化器 → **每次新建 KG** |
| `core/knowledge_graph_memory.py` | 无类级/全局缓存，`save/load` 为显式方法、不自动触发 |

**结论**：CEC2020 / CEC2022 / UAV / WSN 的全部报告结果，都是在**每 run 独立重置知识图谱**的严格无先验协议下产生的。这实际上是**更保守、更干净**的协议，是论文的加分项而非缺陷。

**因此需要同步修改论文两处**：
1. **L4 重写**：从"知识图谱跨运行累积、可能抬高基准"改为"报告结果采用每 run 重置的严格协议；跨运行/跨问题经验复用的收益作为独立实验报告（S9.4）"。
2. **S9.4 改标题与目标**：从 "Per-run Knowledge-Graph Reset Ablation"（前提是当前协议共享 KG）改为 **"Knowledge-Graph Protocol Comparison: reset vs. shared"**（把跨运行收益作为待测量）。

> 注：README 中 "transfer speedup 2.47×" 来自 `run_transfer_learning_suite`（该函数**显式注入** KG），与主表协议不同，属独立结论 —— 这一点已在 Batch A 中标注。

---

## 1. 实验总览

| 编号 | 实验 | 对照臂 | 问题集 | 运行数 | 预算 | 预估成本 |
|------|------|--------|--------|--------|------|---------|
| **E1** | LLM 语义增量（S9.1） | LLM (ours) / Rule-Based / LLM-Off | CEC2020 F1,F2,F4,F5,F8 + WSN-Large | 30 | 50,000 FEs | 25–40 GPU·h |
| **E2** | KG 协议对比（S9.4） | reset-KG（报告协议）/ shared-KG | CEC2020 F1,F2,F4,F5,F8 + WSN-Large | 30 | 50,000 FEs | 6–10 GPU·h |
| **E3** | RL-only DE 对照（S9.3） | SLIM-SACCCA / RLDDE / PGDE / LSHADE-RSP(参照) | 全部 22 个 CEC 函数 + 6 个应用规模 | 30 | 50,000 FEs | 30–50 GPU·h |

**统一协议**：与主论文完全一致（`N=100`、`max_iter=500`、`max_fes=50,000`、seed 基线 42、`LLM=gpt-4o-mini-2024-07-18`、`τ=0.3`）。

**注**：本机 torch 为 CPU 版（`2.11.0+cpu`），GPU·h 换算仅用于对外报备；实际耗时按 CPU 核数折算。

---

## 2. E1 — LLM 语义增量（规则替代对照）

### 2.1 假设

- **H1a**（核心）：在 hybrid/multimodal 函数与 WSN-Large 上，`LLM (ours) > Rule-Based > LLM-Off`（Friedman 秩）。
- **H1b**：在 unimodal/basic 函数（F1、F2）上三者无显著差异 —— 光滑地形上语义推理无用武之地。
- **H1c**（否证条件）：若 `Rule-Based ≥ LLM (ours)`，则 LLM 的边际价值不成立，规则控制器已足够。

### 2.2 三个对照臂的精确定义

| 臂 | `llm.enabled` | 策略来源 | 说明 |
|----|--------------|---------|------|
| **LLM (ours)** | `true` | GPT-4o-mini（OpenRouter） | 论文完整框架 |
| **Rule-Based** | `true` | 确定性规则表（`use_api=False`） | 占用同一个 LLM 槽位、**同一输入（12 维状态 + KG 上下文）、同一输出契约**，仅策略来源不同 |
| **LLM-Off** | `false` | 无 | RL + KG + CLSD + SACCCA（对应主表 "w/o LLM Orchestrator"，40.9%） |

**为什么这个设计是干净的**：`RuleBasedOrchestrator` 是 `LLMOrchestrator` 的子类，只强制 `use_api=False`；父类的 `diagnose_state` / `generate_strategy` 在 `use_api=False` 时走的就是既有的规则分支。也就是说**下游管线（触发逻辑、策略映射、RL 消费、KG 写入）三个臂完全相同**，唯一差异是策略来源 —— 这是 apples-to-apples 的关键。

### 2.3 规则表（与代码实现严格一致，论文 S9.1 文本须照此改写）

**状态诊断 → urgency**

```
expected_min_diversity = max(0.05, 0.3 * (1 - r_iter))
if  diversity < expected_min_diversity:
        improving            -> attention
        r_iter > 0.7         -> normal
        otherwise            -> critical
elif diversity < 0.2 and not improving -> attention
if      n_stag > 20:  improving -> attention   |  otherwise -> critical
elif    n_stag > 10:            -> attention
if  f_std < 1e-10:    距已知最优 < 5% -> normal  |  otherwise -> critical
```

**状态诊断 → phase / 5 个宏观策略**

```
phase:  r_iter < 0.3 -> exploration | < 0.7 -> balanced | else -> exploitation
macro-strategy:
    urgency == critical and n_stag > 15   -> Restart
    diversity < 0.15 and not improving    -> Diversification
    r_iter > 0.7 and improving            -> Intensification
    r_iter < 0.3                          -> Exploration
    otherwise                             -> Exploitation
```

**策略级参数（4 个权重）**

| 触发条件 | cooperation | competition | elimination | help_freq | confidence |
|---------|------------|-------------|-------------|-----------|-----------|
| critical + diversity 类问题 | 0.3 | 0.7 | 1.5 | 1.0 | 0.90 |
| critical + stagnation 类问题 | 0.2 | 0.8 | 2.0 | 1.0 | 0.85 |
| phase == exploration | 0.4 | 0.6 | 1.2 | 0.8 | 0.80 |
| phase == exploitation | 0.6 | 0.4 | 0.8 | 1.2 | 0.80 |
| 其他（balanced） | 0.5 | 0.5 | 1.0 | 1.0 | 0.70 |

> ⚠️ 现有 S9.1 文本写的规则是 "n_stag≥15 → Restart；σ_div<0.1 → Diversification；r_iter∈{0.25,0.50,0.75,0.90} → Intensification；Δf_rate>0.1 → Exploration"，并称规则"从 JADE/SHADE/LSHADE-RSP/MadDE 手工抽取"。**这与实现不符**：实现基于**种群动态诊断**（多样性阈值随进度衰减、停滞分级、改进趋势），不是从这几个算法抽取的参数规则。执行前必须把 S9.1 文本改为上表，否则仍属"文本—代码不一致"。

### 2.4 强保护：无 API key 时必须拒绝运行

若缺少 `OPENROUTER_API_KEY`，`LLM (ours)` 臂会**静默退化为规则策略**，与 `Rule-Based` 臂完全等价，实验失去意义。运行器已内置守卫：检测到无 key 时直接报错退出（除非显式 `--allow-no-api`，此时跳过该臂并标注）。

---

## 3. E2 — 知识图谱协议对比（reset vs. shared）

### 3.1 假设

- **H2**：`shared-KG` 相对 `reset-KG` 的均值改善 **小但非负**，且随"序列中已解决问题数"增加而增大。
- **H2-null**：两者统计不可分 → 跨运行记忆效应对报告表格无影响，泄漏顾虑可经验性关闭。

### 3.2 两个臂

| 臂 | 实现 | 语义 |
|----|------|------|
| **reset-KG** | `run_benchmark_suite(suite, config)`（`knowledge_graph=None`） | 每 run 新建空 KG（= **论文主表协议**） |
| **shared-KG** | 先建一个 `EvolutionaryKnowledgeGraph`，再 `run_benchmark_suite(suite, config, knowledge_graph=kg)` | 30 次运行共享同一 KG，跨运行累积 |

**控制变量**：除 KG 持久性外全部相同，包括随机种子（`seed = 42 + run_id*100`）、LLM、RL、CLSD、SACCCA 参数。

### 3.3 指标

主指标：`Δ = mean(reset-KG) − mean(shared-KG)`（最小化问题，正值表示 shared 更好），配 Wilcoxon 配对检验（同 seed 配对）。
辅助指标：`Δ` 随 run index 的斜率（检验"越到后面收益越大"），以及 KG 节点数/有效检索率（若可获取）。

---

## 4. E3 — RL-only 差分进化直接对照

### 4.1 假设

- **H3**：SLIM-SACCCA 在全部 28 个评测实例上 Friedman 秩第一；RLDDE / PGDE 争第二、三名。
- **H3-gap**：LLM 的增量在 hybrid/composition 函数与 WSN-Large 上最大（预期 4%–10% / 8%–15%），与消融中 LLM 贡献 59.1% 一致。
- **H3-否证**：若 RLDDE 或 PGDE 追平或超过 SLIM-SACCCA，则 LLM 编排器的增量价值在该函数上不成立。

### 4.2 两个新基线

| 基线 | 出处 | 机制 | 实现说明 |
|------|------|------|---------|
| **RLDDE** | Sharma et al. (2019) | 表格型 Q-learning 在线选择 DE 的 $(F, CR)$ 组合 | 状态 = (多样性等级 × 进度等级) 3×3 = 9；动作 = 9 个 $(F,CR)$ 组合（$F\in\{0.5,0.7,0.9\}$，$CR\in\{0.1,0.5,0.9\}$）；奖励 = 本代相对最优改善；ε-greedy 衰减；Q 更新为单步 TD |
| **PGDE** | Guo et al. (2025) | 策略梯度（PPO-clip）在线输出连续 $(F, CR)$ | 小型 actor-critic（state→32→32→{μ_F,μ_CR, V}），高斯策略 + sigmoid 压缩到合法区间；奖励同上；每代一次 PPO 更新；含熵正则 |

**诚实性声明**：两者均为**依据原文规格的独立复现**（不是作者官方代码）。RLDDE 的动作集按原文报告的 $(F,CR)$ 网格实现；PGDE 采用原文的 PPO + 连续动作空间设定，网络规模按本框架统一（小型 MLP）。若后续拿到官方实现应替换并重跑。此声明须写入论文 S9.3。

**公平性**：两个基线使用与所有算法相同的 `N=100`、`max_iter=500`、50,000 FEs、相同 seed 序列，以及**相同的 RL 在线从头训练协议**（不预训练、不跨运行迁移）。

### 4.3 评测集

22 个 CEC 函数（CEC2020 10 × 30D + CEC2022 12 × 20D）+ 6 个应用规模（MUCTA 小/中/大 + WSN 小/中/大），共 28 个实例，每实例 30 runs。参照臂加入 LSHADE-RSP（当前第二强）以便定位。

---

## 5. 统计方法与判定标准

| 项目 | 方法 | 判定 |
|------|------|------|
| 多算法整体差异 | Friedman test（k = 臂数，N = 问题数） | p < 0.05 认为存在显著差异 |
| 两两比较 | Wilcoxon signed-rank（配对，同 seed） | α = 0.05，作 Holm 校正 |
| 后验 | Nemenyi CD（复用 `experiments/statistical_tests.py::nemenyi_cd`） | 秩差 > CD 视为显著 |
| 效应量 | Cohen's $d$（pooled std） | 0.2/0.5/0.8 为小/中/大 |
| 胜平负 | W/T/L 计数（按均值） | —— |

**论文表述纪律**：无论结果如何，**结论条目必须与 p 值一致**。若 E1 显示 `Rule-Based ≈ LLM (ours)`，须如实报告并相应下调 C1 的宣称强度；不得只报告有利子集。

---

## 6. 运行方式与产物

### 6.1 解释器（本机已验证）

```
E:\python\python.exe          # Python 3.13.2
numpy 2.2.6 · scipy 1.15.3 · torch 2.11.0+cpu · scikit-learn 1.9.0
opfunu 1.0.1 · networkx 3.6.1 · pandas 3.0.2 · matplotlib 3.10.3 · pyyaml 6.0.2
```

### 6.2 命令

```powershell
# 冒烟验证（小预算，验证三条链路可跑通；先跑这个）
E:\python\python.exe experiments\run_s9_experiments.py --experiment smoke

# E1 规则替代对照（需 OPENROUTER_API_KEY）
E:\python\python.exe experiments\run_s9_experiments.py --experiment e1_rule_based

# E2 KG 协议对比（无需 API key）
E:\python\python.exe experiments\run_s9_experiments.py --experiment e2_kg_protocol

# E3 RL-DE 直接对照（无需 API key）
E:\python\python.exe experiments\run_s9_experiments.py --experiment e3_rl_de

# 全部
E:\python\python.exe experiments\run_s9_experiments.py --experiment all
```

常用覆盖参数：`--runs N`、`--max-fes N`、`--seed S`、`--out DIR`、`--dry-run`。

### 6.3 产物

```
results/s9/<experiment>_<timestamp>/
├── raw_runs.csv           # 每 (arm, problem, run) 一行：best_fitness, seed, wall_time, fes
├── summary.csv            # 每 (arm, problem)：mean/std/median/best/worst
├── statistics.json        # Friedman / Wilcoxon(配对) / Cohen's d / Nemenyi CD
├── report.md              # 人类可读结论（含自动生成的判定：假设是否支持）
├── config_resolved.yaml   # 实际生效配置（可复现性）
└── manifest.json          # 环境、时间、代码版本、命令行
```

### 6.4 ⚠️ 可复现性硬要求：必须同时 seed numpy / random / torch

**只调用 `np.random.seed()` 会让实验完全不可复现** —— 本轮开发中已实测踩到该坑，务必避免。

原因：MA-DQN 控制器使用 Python 标准库 `random`（`models/ma_dqn.py:175-176` 的 ε-greedy 动作选择、`:210` 的 replay 采样），RL 网络使用 `torch`；三者互相独立。

**要求**：一律复用 `experiments/unified_runner.py::set_seed(seed)`（它同时 seed `numpy` / `random` / `torch`，与产出论文结果的 Plan B 流水线一致）。运行器 `run_s9_experiments.py` 的 `run_trial()` 已内置调用。

实测对比（`cec2020:F1`，30D，2,000 FEs，seed=42，同进程重复 3 次）：

| 臂 | 只 seed numpy | 使用 `set_seed` |
|----|--------------|----------------|
| Full（LLM 关闭） | 2.2094e10 / 1.6895e10 / 2.4564e10 ❌ | 1.772385e10 ×3 ✅ |
| Rule-Based | — | 2.095862e10 ×3 ✅ |
| RLDDE | — | 5.725069e10 ×3 ✅ |
| PGDE | — | 4.837652e10 ×3 ✅ |

---

## 7. 执行后需同步的论文改动清单

| # | 位置 | 改动 |
|---|------|------|
| 1 | 主论文 Limitations **(L4)** | 按 §0 重写：报告协议为每 run 重置；跨运行收益为独立实验 |
| 2 | 补充材料 **S9.4 标题与目标** | 改为 "Knowledge-Graph Protocol Comparison: reset vs. shared" |
| 3 | 补充材料 **S9.1 规则表** | 替换为 §2.3 的实际规则表；删除"从 JADE/SHADE/LSHADE-RSP/MadDE 抽取"的不实描述 |
| 4 | 补充材料 **S9.3** | 加入"独立复现、非官方代码"声明与网络规模说明 |
| 5 | 主论文 **Section V-G / Section VI** | 若 E1–E3 结果与预期不符，按实际结果调整 C1 与结论强度 |
| 6 | 主论文 **摘要 / C4** | 补入新对照实验的结论（若被审稿人要求，可作为 revision 材料提交） |
