# Round-two benchmark

All methods played the same 500 fresh center-safe boards. Win counts are per 500 in training-seed order (1, 2, 3). SD is the sample standard deviation of win rates across training seeds. Baselines have one fixed action stream per board.

| Method | Wins | Mean win % | SD (pp) | Difference (pp) | Comparator |
|---|---:|---:|---:|---:|---|
| random | 0 | 0.00 | — | +0.00 | random |
| deduction | 333 | 66.60 | — | +66.60 | random |
| original-ppo | 0, 0, 0 | 0.00 | 0.00 | +0.00 | random |
| spatial-ppo | 1, 2, 1 | 0.27 | 0.12 | +0.27 | original-ppo |
| original-sparse | 30, 18, 17 | 4.33 | 1.45 | +4.33 | random |
| long-sparse | 55, 75, 69 | 13.27 | 2.05 | +8.93 | original-sparse |
| original-shaped | 14, 20, 9 | 2.87 | 1.10 | +2.87 | random |
| long-shaped | 51, 59, 60 | 11.33 | 0.99 | +8.47 | original-shaped |
| long-augmented | 140, 116, 119 | 25.00 | 2.62 | +11.73 | long-sparse |
| symmetry-augmented | 175, 132, 146 | 30.20 | 4.39 | +5.20 | long-augmented |
| basic-dqn | 395, 362, 366 | 74.87 | 3.60 | +8.27 | deduction |
| risk-random | 399 | 79.80 | — | +13.20 | deduction |
| risk-corner | 433 | 86.60 | — | +6.80 | risk-random |
| risk-dqn | 434, 399, 437 | 84.67 | 4.23 | +4.87 | risk-random |
| risk-corner-dqn | 440, 439, 448 | 88.47 | 0.99 | +1.87 | risk-corner |

The selected pure RL policy was **symmetry-augmented**. The basic hybrid uses the same safe moves as deduction. The risk hybrid uses the same minimum-risk candidate set as risk-random. Every difference in these hybrid comparisons comes from the choice at a stall and its subsequent trajectory.

At exactly 65,536 training decisions, shaped minus sparse win-rate differences (percentage points, seeds 1 through 3) were -0.80, -3.20, -1.80. Mean difference: -1.93 pp.

For risk-corner-dqn versus risk-corner, the mean paired difference was +1.87 pp. A 95% paired board-bootstrap interval was [-0.67, +4.47] pp (10,000 resamples, fixed training seeds).

## Why add deduction?

- Original sparse DQN took a provably safe move on 2105/5174 decisions where one existed. On 606/738 lost episodes a provably safe alternative was available on the fatal click.
- Original shaped DQN took a provably safe move on 1608/4651 decisions where one existed. On 582/740 lost episodes a provably safe alternative was available on the fatal click.

## Budget and selection

Vanilla checkpoint steps selected on validation: sparse 65,536, shaped 65,536. Symmetry averages Q values over eight board orientations at inference. The risk tie strategy selected on validation was risk-corner. See validation-curves.csv and validation-rules.csv for every candidate.

All follow-up training runs used 15.1 summed minutes; throughput ranged from 648 to 857 decisions/s. Times include checkpoint writes, exclude validation and scoring.

Final scoring recorded 0 timeouts and 71 budget fallbacks across all policy runs. Per-run totals and wall times are in heldout-summary.csv.
