# When Is Large Language Model Advice Worth Asking For?

Code and manuscript sources for *When Is Large Language Model Advice Worth Asking For?
Counterfactually Learned Gating of Runtime Advice for Evolutionary Optimization in Engineering
Applications*, prepared for *Expert Systems with Applications*.

The paper measures the value of runtime LLM advice **counterfactually**: optimizer states reached
by a learned macro-strategy controller are cloned and continued with and without the advice under
common random numbers. The resulting per-state labels train a gate that decides (i) whether an LLM
call is worth its price and (ii) how much the advice is trusted. On black-box functions the advice is
harmful and the gate stops asking; on the two application domains it is useful and the gate follows it.

## Where things are

| Item | Location |
|---|---|
| Method (gate, evidence card, verifier, advisors, domain operators) | `core/tca/` |
| Experiments (runner, counterfactual labelling, gate fitting, analysis, figures) | `experiments/tca/` |
| Results used by the manuscript (per-run records, `v2_analysis/*.json`, frozen policy and gate) | `results/tca/` |
| Manuscript sources (v3) and its builders | `paper/eswa_v2/` |
| Upload package (anonymized manuscript, supplement, figures, highlights) | `LINSHI_paper/ESWA_v3_submission/` |
| Frozen gate | `results/tca/gate_v2/gate.pkl`, SHA-256 `e9000327...e478313` |

The v3 test set is CEC 2022 $F_2,F_4,F_6,F_8,F_{11},F_{12}$ at $D=20$ plus three medium and three
large instances each of UAV task assignment and WSN deployment, fixed before any test run. Main
matrix: 9,240 runs of 50,000 FEs (E1 3,240; E2 2,160; E3 240; E4 900; E5 1,620; E6 540; online check
540), plus 960 counterfactual checkpoints.

## Reproducing the manuscript without API calls

Unpack the data archive into `results/tca/` (see below), then

```bash
python -m experiments.tca.analyze_gate_validation results/tca/v2_e1_main --arms gated,rl_only,always_follow,fixed_mix,tca_exp4,jso,cmaes,lshade_rsp,madde --out results/tca/v2_analysis/e1.json
python -m experiments.tca.make_figures          # paper/eswa_v2/figs/*.pdf
python paper/eswa_v2/build_v3.py                # anonymized manuscript .tex
python paper/eswa_v2/build_sm_v3.py             # supplementary material .tex
python paper/eswa_v2/make_submission.py --out <dir>
```

Re-running an experiment replays the recorded responses:
`python -m experiments.tca.run --config experiments/tca/configs/v2_e1_main.yaml --llm-mode replay`.
Full pipeline, order of work and implementation notes: `experiments/tca/README.md`.

**Data archive.** `tca_eswa_v3_data.zip` (108.5 MB, 51,294 files) is attached to the GitHub release
[`eswa-v3`](https://github.com/ya-yu-zhang/Runtime-Semantic-Guidance-for-Adaptive-Evolutionary-Optimization-in-Applications/releases/tag/eswa-v3)
with a SHA-256 manifest; it contains the per-run and per-call records of every experiment, the
counterfactual labels and the recorded LLM responses.

**Environment.** A 3.13 interpreter with numpy, scipy, torch (CPU), opfunu, scikit-learn, python-docx
and PyMuPDF was used for the released runs; `requirements_locked.txt` pins the versions.
`OPENROUTER_API_KEY` is only needed for new LLM-dependent runs.

## Tests

```bash
python -m pytest tests/test_tca_core.py -q     # method-level checks
python -m pytest -q                            # full regression
```

## Earlier version (kept for provenance)

`paper/eswa/` holds the earlier SLIM-SACCCA manuscript and its recovery-only revision. Its historical
experiment records were lost with a hard disk; the surviving snapshots are preserved as Git bundle
parts under `recovery/`, and the manuscript states that no historical replay is claimed. That
material is **not** the source of any number in the current paper.

## License

MIT (see `LICENSE`).
