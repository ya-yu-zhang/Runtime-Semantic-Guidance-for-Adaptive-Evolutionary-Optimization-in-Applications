# S9 结果文件示例（结构参考，**非论文结果**）

> ⚠️ **本目录的数值来自 `--experiment smoke`（2,000 FEs、`max_iter=20`、每臂每问题 1 run）的真实输出副本。**
> 它们只用于说明**文件结构与字段含义**，**没有任何科学意义**，不得被引用为实验结果。
> 真实冒烟产物位置：`results/s9/smoke_20260916_091750/`

生成命令：

```powershell
E:\python\python.exe experiments\run_s9_experiments.py --experiment smoke
```

---

## 1. 六个产物文件与阅读顺序

| 顺序 | 文件 | 用途 | 看什么 |
|------|------|------|--------|
| 1 | `raw_runs.csv` | 最底层明细，一行 = 一次运行 | `error` 是否为空、`fes` 是否符合预算、`seed` 是否如预期 |
| 2 | `summary.csv` | 聚合结果 | `mean`/`std` 量级、`n` 是否等于 runs |
| 3 | `statistics.json` | 机器可读统计 | `friedman`、`average_rank`、`pairwise_vs_reference`、`wtl_vs_reference` |
| 4 | `report.md` | 人类可读报告（**给审稿人/自己看的**） | 平均秩表、逐问题均值表、配对检验表、**假设判定** |
| 5 | `config_resolved.yaml` | 每个臂实际生效的完整配置 | 复现与审计 |
| 6 | `manifest.json` | 环境与运行元数据 | 解释器、依赖版本、命令行、预算、是否有 API key |

---

## 2. 字段字典

### `raw_runs.csv`（12 列）

| 字段 | 含义 |
|------|------|
| `arm` | 对照臂名称（与 `s9_experiments.yaml` 中的 `name` 一致） |
| `problem` | `suite:scale`，如 `cec2020:F4`、`wsn:large` |
| `run` | 第几次独立运行（0 起） |
| `seed` | 该次运行使用的种子 = `基线种子 + run × 100` |
| `type` | `slim_saccca` \| `baseline` |
| `policy` | `rule_based`（规则策略）或空（其他） |
| `kg_mode` | `reset` \| `shared` \| 空 |
| `llm_enabled` | 该次运行是否真的启用了 LLM（基线恒为 `False`） |
| `best_fitness` | **已减全局最优**，与论文表格同口径 |
| `fes` | 实际消耗的函数评估次数 |
| `wall_time` | 该次运行墙钟秒数 |
| `error` | 异常信息；正常为空 |

### `summary.csv`（9 列）
`arm, problem, n, mean, std, median, best, worst, mean_fes`

### `statistics.json` 顶层键

| 键 | 含义 |
|----|------|
| `arms` / `problems` / `n_runs` | 本次实验的规模 |
| `per_arm_problem_mean` | 键为 `"<arm>|<problem>"` 的均值字典 |
| `average_rank` | Friedman 平均秩（1 = 最好） |
| `reference_arm` | 配对比较的参照臂（E1=`LLM (ours)`，E2=`reset-KG`，E3=`SLIM-SACCCA`） |
| `friedman` | `{chi2, p_value, significant, n_problems}`；问题数 < 3 或臂数 < 3 时为空对象 |
| `nemenyi_cd` | Nemenyi 临界差（α=0.05） |
| `pairwise_vs_reference` | 每个臂：`n_pairs, mean_delta, wilcoxon_stat, p_value, significant, cohens_d, p_holm, significant_holm`；配对数 < 5 时给出 `note` 而非 p 值 |
| `wtl_vs_reference` | 相对于参照臂的胜/平/负计数 |

### `manifest.json` 关键键
`experiment, generated_at, argv, python, executable, platform, numpy, torch, spec, base_config, budget{...}, arms, problems, api_key_present, force_no_llm`

---

## 3. 全量实验的产物规模（用于判断文件该多大）

| 实验 | 臂数 | 问题数 | runs | `raw_runs.csv` 行数 | 说明 |
|------|------|--------|------|---------------------|------|
| E1 规则替代 | 3 | 6 | 30 | **540** | CEC2020 F1,F2,F4,F5,F8 + WSN-Large |
| E2 KG 协议 | 2 | 6 | 30 | **360** | 同 E1 问题集 |
| E3 RL-DE 对照 | 4 | 28 | 30 | **3,360** | 22 CEC + 6 应用规模 |
| E4 SLM 替代 | 4 | 6 | 30 | **720** | 含 2 个本地模型臂 |
| E5 预算补全 | 3 | 12 | 30×3 预算 | **3,240** | CEC2022 × {100K,200K,300K} |
| E6 维度扩展 | 3 | 12×3 维度 | 30 | **3,240** | D ∈ {200,500,1000} |

> 判定"跑完了"的检查：`raw_runs.csv` 行数 = 臂 × 问题 × runs + 1（表头）；`error` 列全空；`summary.csv` 中每个 (arm, problem) 的 `n` 等于 runs。

---

## 4. smoke 与全量产物的差异（示例里看不到的东西）

示例目录里**看不到**以下内容，因为 smoke 的问题数与 runs 都不够：

| 字段 | smoke | 全量 |
|------|-------|------|
| `friedman` | 空对象（问题数 2 < 3） | `{chi2, p_value<0.05, significant:true}` |
| `pairwise_vs_reference[*].p_value` | 无（配对数 2 < 5，给 `note`） | 有实数 p 值 + `p_holm` |
| `report.md` 的"Verdict against the pre-registered hypotheses" | 仅 1 行运行数不足警告 | 完整的 H1a/H1b/H1c 或 H2/H3 判定 |
| `std` | 恒为 0（只有 1 run） | 反映真实离散度 |
