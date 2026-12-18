# ReCAP-ACT

**Adaptive Critic Transfer for Stable Continual Reinforcement Learning**

How much of a critic should a PPO agent reuse after a regime change? ReCAP-ACT fits a carried critic and a fresh critic, calibrates their mixture on held-out paths, and uses the mixed values to compute advantages. A soft KL penalty discourages large actor updates.

This repository contains the [PPO implementation](training/act_ppo.py), [KL objective](training/act_kl_agent.py), [experiment logs](data/), [reference estimates](reference/) and [CPU reproduction script](reproduce.py). The analysis runs offline with the included logs. Full market retraining requires additional inputs described [below](#training-scope).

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

## Reproduce the analysis

Use Python 3.11 in a clean environment. Run these commands from the repository root.

```bash
python -m pip install -r requirements.txt
python reproduce.py
python figure3.py
```

The first script rebuilds the tables in `reproduced/`, checks 12 tables against the archived estimates, and verifies the matched 5k/10k comparisons. Start with `reproduced/overview.csv` for all 11 methods. The second script checks the plot data and creates PDF, SVG and PNG versions of Figure 3. The paper uses Times New Roman. Other systems can fall back to DejaVu Sans.

For an optional implementation test, install a compatible PyTorch build and run `python training/test_agent.py`. It checks critic mixture weights, analytical KL and gradients, 92 rollout layouts and a paired PPO minibatch update on CPU and, when available, CUDA. It uses synthetic tensors.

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

## Training scope

[Critic protocol](training/act_protocol.md) · [KL protocol](training/act_kl_protocol.md) · [Paired runner](training/act_kl_run.py) · [Continuous evaluation](training/act_review.py)

The core agent and synthetic tests run separately from the market pipeline. The original experiment runners in `training/` are integration source files. They depend on local market adapters (`six_baseline`, `six_run`, `six_methods`, `six_accounts`), prepared price panels, initial actors, policy banks and cached snapshots. Those inputs, daily holdings and third-party market feeds are excluded. The standalone analysis recomputes estimates from logged evaluations and per-account summaries. It does not replay the original trades or retrain the market models.
