# ReCAP-ACT

**Adaptive Critic Transfer for Stable Continual Reinforcement Learning**

How much of a critic should a PPO agent reuse after a regime change? ReCAP-ACT fits a carried critic and a fresh critic, calibrates their mixture on held-out paths, and uses the mixed values to compute advantages. A soft KL penalty discourages large actor updates.

This repository contains the [PPO implementation](training/act_ppo.py), [KL objective](training/act_kl_agent.py), [experiment logs](data/), [reference estimates](reference/) and [CPU reproduction script](reproduce.py). The analysis runs offline with the included logs. [Train from scratch](#train-from-scratch) using the included market tensors, or [recompute the paper tables](#recompute-the-paper-tables) from the archived evaluations.

## How ReCAP-ACT works

[![ReCAP-ACT workflow from pretraining through PPO updates to evaluation in the next market regime](figures/overview.png)](figures/overview.pdf)

**Figure 2.** Adaptive Critic Transfer (A) supplies the advantages used in the PPO actor update. The soft KL penalty (B) discourages large deviations from the rollout policy. The updated actor determines portfolio weights in the next regime.

[Figure 1 · Critic transfer](figures/intro_transfer.pdf) · [Figure 2 · ReCAP-ACT architecture](figures/overview.pdf) · [Figure 3 · Replay budgets](figures/budget_effects.pdf)

## Findings

![Critic prediction error, policy drift, and reward changes across five replay budgets](figures/budget_effects.png)

| Comparison | Estimate | Paired 95% interval |
|---|---:|---:|
| Critic MSE ratio, ReCAP-ACT at 5k vs. ReCAP at 10k | 0.780 | 0.746 to 0.816 |
| Mean post-update KL ratio, ACT with vs. without the penalty | 0.736 | 0.732 to 0.739 |
| 95th percentile KL ratio, same comparison | 0.671 | 0.666 to 0.676 |
| Continuous backtest cumulative return, ACT with KL minus ReCAP | +0.26 pp | −1.46 to +2.01 pp |

The 22.0% reduction in critic MSE at half the training budget is a four-market average. The NIKKEI30 ratio was 1.079. Only the 10k checkpoint carried forward. At 10k, the penalty reduced replay reward by 0.074 basis points per day relative to ACT without KL. The continuous backtests use a separate return measure. Their interval includes zero and does not establish return equivalence or improvement.

## Recompute the paper tables

Use Python 3.11 in a clean environment. Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python reproduce.py
python figure3.py
```

The first script rebuilds the tables in `reproduced/`, checks 12 tables against the archived estimates, and verifies the matched 5k/10k comparisons. Start with `reproduced/overview.csv` for all 11 methods. The second script checks the plot data and creates PDF, SVG and PNG versions of Figure 3. The paper uses Times New Roman. Other systems can fall back to DejaVu Sans.

## Study design

* Four fixed universes plus cash, with 7 commodity ETFs, 29 DOW30 stocks, 29 NIKKEI30 stocks and 73 NAS100 stocks. There are 53, 53, 48 and 54 post-initialization segments respectively.
* Ten matched seeds per market give 2,080 stage–seed pairs. The first common reset is excluded. Training budgets are 1k, 2k, 5k, 10k and 20k transitions, including repeated dates. The 1k and 5k fits branch from 0 and 4k.
* At each budget, 16 fresh action paths on the same dates give Monte Carlo targets under each policy. Hit@5 counts matches to the paired ReCAP 10k MSE at any of 1k, 2k or 5k. The separate common-target experiment holds the actor fixed.
* Stages receive equal weight within each seed and market. Markets receive equal weight. Intervals resample the ten paired seed blocks 20,000 times with RNG seed 351840. They concern training randomness on these historical panels.
* The 120 continuous backtests span May 2020 through April 2025. The account comparison uses 3 policies × 4 markets × 10 seeds. The 2,040 next-regime comparisons exclude each market's last segment.

## Evidence map

| Input under [data/](data/) | Purpose |
|---|---|
| `all_steps.csv` | Six historical arms. The primary comparison replaces the original adaptive rows with their paired rerun. |
| `paired_steps.csv` | Matched ACT without KL (`adaptive`) and with KL (`adaptive_kl`), 20,800 rows. |
| `supplement.csv`, `prior.csv` | Four additional controls with KL, concatenated from stage files. |
| `probes.csv`, `native_all.csv` | Unseen holdings at 57 matched starts and independent checks of the paired policies. |
| `same_target.csv` | Fixed-actor comparisons of five critic mixtures on common targets. |
| `accounts.csv` | Per-seed backtest summaries used to recompute paired return and risk differences. |

The reset baseline is our local reproduction of [Pan et al., Regime-Adaptive Continual Learning for Portfolio Management](https://doi.org/10.1145/3770855.3817620). The [upstream repository](https://github.com/Dumail/ReCAP) provides background. Historical arms lack some analytical KL measurements, so the corresponding cells are blank. In the estimates, `M7` denotes ReCAP-ACT with KL and `adaptive` denotes its no-KL ablation.

## Train from scratch

Use Python 3.11 and run all commands from a fresh clone. Training starts with random parameters and the [four frozen input panels](inputs/). No pretrained model, local ReCAP checkout, API key or download of market quotes is required. The training command never reads the archived evaluation logs in `data/`.

```bash
git clone https://github.com/yw4626/ReCAP-ACT.git
cd ReCAP-ACT
python -m venv .venv
```

Activate the environment with `.venv\Scripts\Activate.ps1` in Windows PowerShell or `source .venv/bin/activate` on macOS and Linux. For GPU training, first install a [CUDA-enabled PyTorch build](https://pytorch.org/get-started/locally/) compatible with the machine. The plain requirements install also supports CPU execution.

```bash
python -m pip install -r requirements-train.txt
python -m pip check
python training/test_agent.py
python training/train.py --smoke --device cpu
```

The smoke test trains a 2k base actor on COMMODITY_ETF, builds two offline deltas, and runs two online segments with one seed. It exercises all 11 methods, three continuous accounts, a common-target comparison and one matched probe start. It retains the online 1k/2k/5k/10k/20k budget branches. Outputs go to `results/smoke/`. These short runs are only pipeline checks.

To run the full study, use the following commands. The training script automatically uses CUDA for batched replay if available. Base training, offline fitting and native Stable-Baselines3 probes use CPU. Expect a long run across all 40 market–seed combinations. A CPU-only run can be substantially slower.

```bash
python training/train.py --run full
python reproduce.py --run full
python figure3.py --run full
```

* `results/full/offline/` contains newly initialized and trained base actors, policy banks and checksums. The base budgets are 100k transitions for COMMODITY_ETF, DOW30 and NIKKEI30, and 2M for NAS100. Each historical segment receives another 10k transitions.
* Each market directory contains fresh logs and continuous trajectories in `pair.npz` and `reset.npz`. The [account evaluator](training/accounts.py) reconstructs trades, holding drift, fees and net returns from the recorded weights. The [probe runner](training/controls.py) rebuilds historical starting states from control rollouts.
* `results/full/data/` contains eight analysis inputs. `results/full/tables/` contains the new estimates, Figure 3 and `comparison_to_archive.csv`. The comparison reports absolute deviations from the paper. The archived results remain unchanged.
* Use the full four-market, ten-seed run for inference. Inspect the CSVs directly for partial or smoke runs. `--market` accepts one or more panel names. `--seeds N` runs seeds 0 through N−1.

### Scheduling and recovery

Run the same command again after an interruption. Completed market/arm files and native starts are reused. Offline fitting checkpoints every ten stages. An interrupted online arm restarts from its initial bank. Use a different `--run` name for a changed configuration or code revision. Keep the same device and environment for a given run. Avoid concurrent writers in the same run directory.

The commands below are an alternative way to run the full experiment in stages. Each line defaults to all four markets and all ten seeds.

```bash
python training/train.py --run staged --part prepare
python training/train.py --run staged --part all_steps paired_steps supplement prior
python training/train.py --run staged --part accounts probes
python training/train.py --run staged --part collect
python reproduce.py --run staged
python figure3.py --run staged
```

### Implementation and reproducibility

[Market preprocessing](training/prepare_inputs.py) · [ReCAP and PPO](training/baseline.py) · [Offline banks](training/panels.py) · [Critic protocol](training/act_protocol.md) · [KL protocol](training/act_kl_protocol.md) · [Paired runner](training/act_kl_run.py) · [Continuous evaluation](training/act_review.py)

The original simulations used PyTorch `2.12.0.dev20260408+cu128`, Stable-Baselines3 2.9.2, Gymnasium 1.4.0, NumPy 1.26.4 and pandas 2.2.3. The training requirements allow installable PyTorch releases. The original six-arm NAS100 replay used two batches of five seeds. Other main replays use ten seeds at once. The SB3 rollout contains 2,000 transitions and uses 256-sample minibatches, including a final batch of 208. Its minibatch-size warning is expected. The batched replay uses 250-sample minibatches.

The [agent test](training/test_agent.py) checks the critic weights, KL, gradients, 92 rollout layouts and a PPO minibatch. It uses synthetic tensors. The smoke test uses real historical inputs. Seeded runs can diverge across CPU and CUDA, library versions, and batch sizes. For a numerical check of the reported statistics independent of training hardware, use the archived-log workflow above.
