# S9 实验：运行手册

> 这是 S9 对照实验的**操作入口**。设计细节、假设与判定标准见 `experiments/S9_EXPERIMENT_DESIGN.md`。
> 配置见 `experiments/s9_experiments.yaml`。

---

## 1. 新增与修改的文件清单

| 文件 | 类型 | 作用 |
|------|------|------|
| `experiments/S9_EXPERIMENT_DESIGN.md` | 新增 | 实验设计、假设、指标、判定标准、与论文文本的同步清单 |
| `experiments/s9_experiments.yaml` | 新增 | 主配置：三个实验的臂、问题集、预算、统计设置 |
| `experiments/run_s9_experiments.py` | 新增 | 统一运行器（e1/e2/e3/smoke/all + dry-run） |
| `core/rule_based_orchestrator.py` | 新增 | `RuleBasedOrchestrator`（强制 `use_api=False`）与 `RuleBasedSLIMSACCCA` |
| `baselines/rldde.py` | 新增 | RLDDE：Q-learning 控制 DE 的 (F, CR) |
| `baselines/pgde.py` | 新增 | PGDE：PPO 策略梯度控制 DE 的 (F, CR) |
| `experiments/algorithm_registry.py` | 修改 | 注册 `RLDDE`、`PGDE` 两个新基线 |
| `core/llm_orchestrator.py` | 修改 | OpenRouter `HTTP-Referer` 默认值改为真实仓库地址 |
| `results/s9/smoke_*/` | 产物 | 冒烟测试的完整产物（6 文件） |

---

## 2. 运行环境

```
解释器 : Python 3.10+
numpy 2.2.6 · scipy 1.15.3 · torch 2.11.0+cpu · scikit-learn 1.9.0
opfunu 1.0.1 · networkx 3.6.1 · pandas 3.0.2 · pyyaml 6.0.2 · matplotlib 3.10.3
```

> torch 可以使用 CPU 运行；RL 网络规模较小。请按照仓库的锁定依赖安装环境，不要把本机解释器路径写入运行档案。

---

## 3. 快速开始

```powershell
# ① 先跑冒烟（不需要 API key，约 1-3 分钟，验证全部代码路径）
python experiments/run_s9_experiments.py --experiment smoke

# ② 干跑，确认臂 / 问题集 / 预算无误
python experiments/run_s9_experiments.py --experiment e3_rl_de --dry-run

# ③ E1 规则替代对照（需要 OPENROUTER_API_KEY）
$env:OPENROUTER_API_KEY="sk-or-..."
python experiments/run_s9_experiments.py --experiment e1_rule_based

# ④ E2 KG 协议对比（无 key 时用 --no-llm 跑，两臂同时降级、仍可比较）
python experiments/run_s9_experiments.py --experiment e2_kg_protocol --no-llm

# ⑤ E3 RL-DE 直接对照（22 个 CEC 函数 + 6 个应用规模）
python experiments/run_s9_experiments.py --experiment e3_rl_de --no-llm

# 全部依次执行
python experiments/run_s9_experiments.py --experiment all
```

**参数**

| 参数 | 说明 |
|------|------|
| `--experiment` | `smoke` \| `e1_rule_based` \| `e2_kg_protocol` \| `e3_rl_de` \| `all` |
| `--runs N` | 覆盖每个 (臂, 问题) 的运行数（默认 30） |
| `--max-fes N` | 覆盖 FE 预算（同时把 `max_iter` 设为 `N/100`） |
| `--seed S` | 覆盖基线种子（默认 42；第 r 次运行的种子 = `S + r*100`） |
| `--out DIR` | 覆盖输出根目录（默认 `results/s9`） |
| `--no-llm` | 强制所有臂关闭 LLM（无需 API key） |
| `--allow-no-api` | E1 无 key 时跳过 `LLM (ours)` 臂而非报错退出 |
| `--verbose` | 不静默优化器输出（排错时用） |
| `--dry-run` | 只打印执行计划，不运行 |

---

## 4. 安全保护（已内置）

1. **无 API key 守卫**：E1/E2/E3 的 LLM 臂需要 `OPENROUTER_API_KEY`。缺 key 时**直接以退出码 2 终止**并给出提示——这是为了避免最危险的隐性错误：无 key 时 `LLM (ours)` 会静默退化为规则策略，与 `Rule-Based` 臂完全等价，使整个对照失效。
2. **单次运行失败不中断**：异常被记录到 `raw_runs.csv` 的 `error` 列，实验继续；末尾汇总失败数并以退出码 1 结束。
3. **统计量守卫**：配对问题数 < 5 时拒绝输出 Wilcoxon 结果（标注 `insufficient paired problems`）；问题数 < 3 或臂数 < 3 时不计算 Friedman。
4. **产物自描述**：`config_resolved.yaml` + `manifest.json` 记录实际生效的每个臂的完整配置、命令行、解释器与依赖版本。

---

## 5. 产物

输出到 `results/s9/<experiment>_<YYYYmmdd_HHMMSS>/`：

| 文件 | 内容 |
|------|------|
| `raw_runs.csv` | 每 (臂, 问题, run) 一行：`best_fitness`（已减 `f*`）、`seed`、`fes`、`wall_time`、`error` |
| `summary.csv` | 每 (臂, 问题)：n / mean / std / median / best / worst / mean_fes |
| `statistics.json` | Friedman、Nemenyi CD、配对 Wilcoxon（含 Holm 校正）、Cohen's d、W/T/L、平均秩 |
| `report.md` | 人类可读报告：平均秩表、逐问题均值表、配对检验表、W/T/L、**对预注册假设的自动判定** |
| `config_resolved.yaml` | 每个臂实际生效的完整配置 |
| `manifest.json` | 时间、命令行、解释器、依赖版本、预算、API key 是否存在 |

---

## 6. ⚠️ 可复现性要求（务必遵守）

**只调用 `np.random.seed()` 是不够的** —— 这会让实验不可复现。

原因：MA-DQN 控制器用 Python 标准库 `random`（`models/ma_dqn.py:175-176` 的 ε-greedy、`:210` 的 replay 采样），RL 网络用 `torch`。全流程必须同时 seed 三个 RNG。

运行器已使用 `experiments/unified_runner.py::set_seed()`（它同时 seed `numpy` / `random` / `torch`，与产出论文结果的 Plan B 流水线完全一致）。**若自行改写运行器，必须复用 `set_seed`。**

实测证据（`cec2020:F1`，30D，2,000 FEs，seed=42，同进程重复 3 次）：

| 臂 | 只 seed numpy | 使用 `set_seed` |
|----|--------------|----------------|
| Full（LLM 关闭） | 2.2094e10 / 1.6895e10 / 2.4564e10 ❌ | 1.772385e10 ×3 ✅ |
| Rule-Based | — | 2.095862e10 ×3 ✅ |
| RLDDE | — | 5.725069e10 ×3 ✅ |
| PGDE | — | 4.837652e10 ×3 ✅ |

---

## 7. 冒烟测试结果（2026-09-16，产物 `results/s9/smoke_20260916_091750/`）

预算 2,000 FEs、`max_iter=20`、`N=100`、1 run、问题 `cec2020:F1` + `cec2020:F4`。**6 条链路全部跑通，0 失败。**

| 臂 | cec2020:F1 (f − f*) | cec2020:F4 (f − f*) |
|----|--------------------|--------------------|
| Full（LLM 关闭） | 1.7724e+10 | 2.2171e+04 |
| Rule-Based | 2.0959e+10 | 2.8168e+04 |
| reset-KG | 1.7724e+10 | 2.2171e+04 |
| shared-KG | 1.7724e+10 | 2.2171e+04 |
| RLDDE | 5.7251e+10 | 9.2019e+05 |
| PGDE | 4.8377e+10 | 1.9701e+05 |

**三处一致性检查通过**：
1. `Full` ≡ `reset-KG`（二者配置相同）→ 逐位相同，确认确定性。
2. `shared-KG` ≡ `reset-KG`（1 run 时 KG 均为空）→ 逐位相同，确认 `shared-KG` 注入路径不改变首次运行行为，符合设计。
3. `shared-KG nodes after block: 5` → 知识图谱确实在被写入，`shared-KG` 的累积机制生效。

> 绝对值很差是**预期**的：2,000 FEs 远低于 50,000 FEs，且 30 维 CEC2020 F1 条件数 $10^6$。冒烟只验证链路，不验证性能。

---

## 8. 运行前检查清单

- [ ] 用 `E:\python\python.exe`（**不是**托管解释器）
- [ ] `--experiment smoke` 通过，0 失败
- [ ] 跑 E1 前设置 `OPENROUTER_API_KEY`，并确认账户有余额（E1 ≈ 180 次 LLM 运行 ≈ 1,710 次调用 ≈ **\$0.4**；全部实验合计 **≈ \$6**，API 成本不是瓶颈——瓶颈是墙钟时间，详见本手册和 `S9_EXPERIMENT_DESIGN.md`）
- [ ] `--dry-run` 确认臂与问题集符合预期
- [ ] 磁盘余量：E3 全量约 22+6 实例 × 4 臂 × 30 runs，`raw_runs.csv` 很小（< 5 MB），但 `--verbose` 日志会很大
- [ ] 长跑建议后台执行并把 stdout 重定向到文件（单实例 30 runs × 50,000 FEs 约数十分钟）

---

## 9. 已知限制（须写入论文 S9.3）

- **RLDDE / PGDE 是依据原文规格的独立复现**，不是作者官方代码。RLDDE 的动作集按原文报告的 $(F, CR)$ 网格实现；PGDE 采用原文的 PPO + 连续动作空间设定，网络规模按本框架统一为小型 MLP。若后续获得官方实现，应替换并重跑。
- 本环境为 CPU 版 torch，实际耗时与论文中 GPU 环境不可直接比较。
- `e2_kg_protocol` 在 `--no-llm` 下的 KG 功能弱于完整配置（KG 的 LLM 关系抽取被关闭），报告会在标题中标注为 "KG-only (LLM disabled)"，不可直接与主表数值横比。
- **FE 预算约定**：运行器把初始种群计入预算，并按 `N + N×max_iter <= max_fes` 设置代数；因此默认 50,000 FEs 使用 499 代，2,000-FE 冒烟使用 19 代。SLIM-SACCCA 还会在代内预算检查处提前停止，实际 FEs 可能略低于上限，属于保守比较。
