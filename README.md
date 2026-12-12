## Final project submission

[Run the notebook](project/project.ipynb) · [Saved HTML output](project/project.html) · [Submission guide and file index](project/README.md) · [Individual contributions](project/CONTRIBUTIONS.md)

# Learning to Play Minesweeper with Deep Reinforcement Learning

Standalone reference implementation for the revised UC Irvine CS 175 proposal. The workspace contained no team checkout. Integrate the modules with the team's repository after review. The experiment is CPU-only, with final checkpoints, actual board layouts and per-board outcomes in `results/`. See [RESULTS.md](RESULTS.md) for the measured comparison.

## Reproduce

Tested on Linux x86-64 with Python 3.12.14 and one PyTorch CPU thread. From this directory:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m unittest -v
python run_suite.py reproduced --steps 8192 --seeds 1 2 3 --boards 500
python report.py reproduced
```

The suite draws 32 validation layouts and 500 held-out layouts, trains nine models, scores each saved model and both baselines, and writes CSVs and PNGs. Use an empty directory. Set `--boards 1000` for the larger evaluation. To test the pipeline cheaply, use `--steps 256 --seeds 1 --boards 8`. The included 256-step benchmark in `smoke/` is separate from the reported experiment.

Individual entry points:

```bash
python experiment.py boards validation 32 validation.json
python experiment.py boards test 500 test.json
python experiment.py train dqn work/sparse --seed 1 --steps 8192 --validation validation.json
python experiment.py train dqn work/shaped --seed 1 --steps 8192 --bonus 0.01 --validation validation.json
python experiment.py train ppo work/ppo --seed 1 --steps 8192 --validation validation.json
python experiment.py eval dqn test.json work/sparse.csv --checkpoint work/sparse.pt
python experiment.py eval ppo test.json work/ppo.csv --checkpoint work/ppo.zip
python experiment.py eval random test.json work/random.csv
python experiment.py eval deduction test.json work/deduction.csv
python experiment.py demo dqn results/test.json --checkpoint results/dqn-sparse.seed1.pt
python experiment.py demo deduction results/test.json
python experiment.py demo deduction results/test.json --video demo.gif
python experiment.py videos round2/test.json --out-dir policy-videos
python experiment.py plot results
```

`demo --video path.gif` saves the single-board demo as an animated GIF. It shows
the board after each move and reveals mine locations in the final frame.
`videos` saves individually labeled GIFs for the benchmark's baselines, learned
policies, and hybrids. By default it uses board 193 (index 192) from the shared
round-two test set so policy clips are directly comparable.

## Code walkthrough

- **Environment and deduction.** `environment.py` maps action `9*row+column` to a reveal. Reset starts with 81 covered cells. The first click samples ten distinct mines outside that cell. An iterative queue expands zeros and their numbered borders. H×W×10 observations encode covered, then clues 0–8. The mask includes every covered square, including hidden mines. A mine ends play at −1 and revealing the 71st safe cell earns +1. Shaping adds 0.01 per new safe cell in the reported run. Calling a repeated action directly spends one click and costs 0.05. A nonterminal episode truncates at 100 clicks. `policies.py` repeatedly applies the visible-clue safe-neighbor and all-remaining-mines rules with internal flags. Its fallback samples a covered, unflagged cell.
- **DQN and reward experiment.** In `dqn.py`, two 3×3 convolutions and a 1×1 head produce one Q value per cell. Exploration samples legal actions. Greedy play and Bellman maximization mask revealed cells. Replay holds 10,000 transitions. After 128 transitions, every fourth decision trains on 32 sampled transitions with Huber loss, Adam at 0.0005 and discount 0.99. The frozen target copies weights every 250 decisions. Terminal transitions have zero continuation. Time limits allow bootstrapping. Epsilon decays from 1 to 0.05 over 75% of the budget. The sparse and shaped conditions share model initialization, seed streams, exploration schedule, hyperparameters and budgets. Their trajectories can diverge as they learn.
- **PPO and evaluation.** `experiment.py` connects SB3-Contrib MaskablePPO to the same mask for rollouts and deterministic evaluation. Its separate policy/value MLPs each have two 64-unit hidden layers. Rollouts have 64 decisions, minibatches 32 and four optimization epochs. `evaluate.py` passes only the observation and mask to the policy. `plots.py` plots validation performance against training decisions and held-out results with one dot per seed. Curve shading spans the training-seed range.

## Measurement protocol

`boards.py` assigns each sorted layout to exactly one split using a SHA-256 partition; seed namespaces also differ. Training draws boards online. Validation and test JSON files contain the actual distinct mine layouts plus their seed IDs for audit and playback. All policies receive the same safe center opening (index 40). The opening can reveal a number or a flood region. Count its revealed cells in safe fraction and its click in episode length. Training steps count subsequent policy decisions. The fixed opening yields no training reward. In the rare case that it wins on its own, evaluation counts that win and training samples a new board.

Each *.boards.csv row records board seed, win, safe cells / 71, clicks, decisions, timeout and elapsed seconds. Preserve the run filename with the rows. Each *.curve.csv records validation means, step, algorithm, seed, bonus, training seconds and decisions/second (excluding validation), cumulative training timeouts, and loss. DQN loss is the interval mean; PPO loss is the library's latest training loss. Loss scales differ. Compare wins, coverage and length across rewards. A longer episode can reflect either progress or less efficient play. The four validation checkpoints describe learning; held-out evaluation uses the final checkpoint without selecting by test performance.

## Credits

Game, encoding, rule baseline, DQN integration and experiment code were prepared as a reference for team review. DQN follows Mnih et al., *Human-level control through deep reinforcement learning* (2015). PPO follows Schulman et al., *Proximal Policy Optimization Algorithms* (2017). PPO optimization and categorical masking come from [SB3-Contrib MaskablePPO](https://sb3-contrib.readthedocs.io/en/master/modules/ppo_mask.html) and [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3), both MIT licensed. The dependencies include Gymnasium, NumPy, PyTorch and Matplotlib under their respective licenses.

## Follow-up experiment

See [ROUND_TWO.md](ROUND_TWO.md) for the longer matched run, spatial agents, visible-constraint solver, hybrid comparisons and reproduction commands.
