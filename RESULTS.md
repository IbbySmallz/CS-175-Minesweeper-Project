# Held-out results

Means across the same boards, then across training seeds. ± is one sample standard deviation across seeds. Baselines use one reproducible decision stream per board.

| Policy | Win (%) | Safe uncovered (%) | Clicks | Training decisions/s |
|---|---:|---:|---:|---:|
| random | 0.00 | 56.44 | 5.16 | — |
| deduction | 67.40 | 78.48 | 14.94 | — |
| dqn-sparse | 4.60 ± 1.93 | 69.48 ± 2.55 | 9.78 ± 0.39 | 852.30 ± 51.27 |
| dqn-shaped | 2.60 ± 0.80 | 67.62 ± 1.43 | 8.63 ± 0.41 | 929.29 ± 34.80 |
| ppo-sparse | 0.00 ± 0.00 | 57.37 ± 1.76 | 5.14 ± 0.03 | 777.35 ± 26.35 |

## Paired DQN reward comparison

- seed1: shaped minus sparse was -2.00 percentage points for wins and -1.90 points for safe cells.
- seed2: shaped minus sparse was -3.40 percentage points for wins and -3.85 points for safe cells.
- seed3: shaped minus sparse was -0.60 percentage points for wins and +0.17 points for safe cells.

The same held-out boards recur across training seeds. Treating all episodes as independent boards would understate uncertainty.
