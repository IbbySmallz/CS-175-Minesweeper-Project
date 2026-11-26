# Reproduce the follow-up benchmark

Base: IbbySmallz/CS-175-Minesweeper-Project, commit `307c195c92cbffddb9e03f1f23cbfba25286589d`. The original files in `results/` are the reference checkpoints and first experiment. New measured results live in [round2/REPORT.md](round2/REPORT.md). The benchmark is CPU-only and works offline after installation.

## Run from the repository root

Follow the Python 3.12 / CPU PyTorch installation commands in README.md. Each training process uses one Torch thread. The recorded runs used the project's pinned libraries. Running sequentially is supported. Use a separate working copy for reproduction if you want to retain the included round2 outputs.

```bash
python experiment.py round-two setup
OMP_NUM_THREADS=1 python -m unittest -v
python experiment.py round-two diagnose
for seed in 1 2 3; do
  for kind in sparse shaped augmented ppo; do
    python experiment.py round-two fit --kind "$kind" --seed "$seed"
  done
done
python experiment.py round-two validate
python experiment.py round-two final
python experiment.py round-two report
```

To reproduce the held-out score from supplied weights, only the last two commands are necessary. To reproduce checkpoint selection, run `validate` first. Every fit starts from the stated seed. The saved weights support inference; DQN snapshots do not store optimizer or replay state for resuming.

## Experimental controls

- Same 9×9 board, 10 mines, center opening, flood fill, 71-cell win, reward and time limit as the original. Board generation excludes exact layouts in the original split manifests, uses the original layout-hash partitions separating training/validation/test, and generates 256 fixed validation layouts starting at seed 3,000,000 and 500 holdout layouts starting at 4,000,000. Opening layout IDs and private mine lists belong to the environment and benchmark loader. The action APIs receive only visible observations, legal choices and a reproducible tie-break stream.
- All methods play every final board. Random and deduction use the original per-board tie seed. Learned methods use training seeds 1, 2 and 3. New variants use the same board stream per episode index. Actions can change episode length, so equal budgets need not visit equal numbers of episodes.
- The matched DQN conditions differ only in bonus per newly revealed safe cell (0 vs 0.01). Train each for 65,536 decisions with the original 6,144-decision exploration ramp. Save at 8,192, 16,384, 32,768 and 65,536. Validation chooses **one shared checkpoint step per condition across seeds** by summed wins, then coverage, then earliest step. The curves show equal-budget comparisons even when chosen steps differ.
- Spatial replay augmentation is a standalone sparse DQN extension. Draw a random rotation/reflection per minibatch using a separate RNG, and transform both observations and the executed action together. We also benchmark averaging the eight orientation-corrected Q maps at evaluation for each training condition's chosen checkpoint. Choose the DQN used in hybrids by aggregate validation wins and then coverage.
- The standalone spatial PPO trial shares a two-layer 3×3 convolutional trunk. Its actor scores each square with a 1×1 convolution, its critic pools spatial features, and SB3-Contrib handles masked rollouts, updates and prediction. Sparse reward and PPO optimizer/rollout settings match the original PPO baseline. Evaluate checkpoints at 8,192, 16,384 and 32,768 decisions. Both architecture and maximum budget change relative to the original PPO. The 8,192-step validation row gives a budget-matched comparison when evaluated alongside the original weights.
- Development uses validation data exclusively. The choice manifest `round2/selection.json` is written by `validate`. The separate `final` command reads that manifest, applies the retained configurations, and produces per-board test data. Seed ranges and layout hashes are never action inputs to a learned model.

## Rule-based and hybrid extensions

The diagnostic follows each original DQN trajectory and uses the visible-only deduction baseline as an observer. The observer records a missed safe alternative on a mine hit only when its rule closure had found a safe reveal before the action. A loss without such a proof does not establish that a guess was unavoidable.

At a basic-deduction stall, the basic hybrid chooses a DQN-maximizing move among exactly the same covered, unflagged cells from which the original baseline draws uniformly. All basic safe reveals use the same tie-breaking rule. The risk policy adds visible clue equations and the known total of ten mines. It splits the frontier into connected components, enumerates satisfying assignments, and weights component mine counts by compatible assignments elsewhere, including binomial counts for free squares. With uniform underlying layouts these give posterior marginal risk; the solver does not condition on the artificial benchmark split hash. Minimum risk optimizes immediate survival and can have ties.

After 20,000 search nodes per decision the solver discards partial counts and uses the basic candidate set. We compare random minimum-risk ties, a preference for more covered neighbors, and a preference for fewer geometrical neighbors (corners before edges before interior). The preferred tie strategy is chosen on validation. The risk hybrids replace random choice on the same candidate set with the selected DQN. A forced single candidate uses the same action in either case. Rule-based gains and hybrid gains are reported separately.

## Read the outputs

- `diagnostic.csv` contains per-board safe opportunities, safe choices and fatal misses for the original learned DQNs.
- `training.*.csv` and `checkpoints/` contain timing, steps/s, losses, timeouts and snapshots. Timings vary with concurrency and hardware.
- `validation-curves.csv`, `validation-ppo.csv`, `validation-rules.csv` and `selection.json` document model selection. `validation.png` shows means and min–max ranges of the three standalone DQN seeds.
- `heldout/*.csv` records board ID, win, safe fraction, clicks including opening, timeouts, rule stalls and enumeration fallbacks. `heldout-summary.csv` includes wall time for each policy run. `paired.csv` counts gained and lost wins on the same boards relative to each comparator. `heldout.png` shows individual runs and policy means. The 500 boards are reused across model seeds, so the 1,500 episodes do not represent 1,500 independent layouts.
- `round_two.py` manages generation, training and diagnostics; `comparison.py` owns policy composition, validation and held-out scoring; `risk.py` is the bounded solver; `spatial_ppo.py` contains the MaskablePPO adapter. `test_round_two.py` checks global mine weighting, exhaustive agreement on a small state, cutoff behavior, symmetry/action alignment, split isolation and baseline reproducibility.
