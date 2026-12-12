# CS 175 Minesweeper submission

Open [project.ipynb](project.ipynb) and run all cells, or download [project.html](project.html) and open it in a browser to read the saved outputs. This folder is self-contained for the notebook. The repository root retains the full checkpoints, datasets and original experiment commands.

## Run locally

From this directory in a Python 3.12 virtual environment:

```sh
python -m pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt
python -m notebook project.ipynb
```

Select the environment's Python kernel. To execute and export from the command line, run these in the same environment:

```sh
jupyter nbconvert --execute --to notebook --inplace project.ipynb
jupyter nbconvert --to html --template basic project.ipynb
```

## File index

- README.md — setup instructions and file index.
- project.ipynb — executable demo with saved outputs.
- project.html — HTML export containing the executed cells and outputs.
- requirements.txt — project and notebook dependencies.
- CONTRIBUTIONS.md — the three team members’ contribution statements.
- data/boards.json — first twelve fixed validation layouts from the follow-up benchmark.
- data/augmented.1.65536.pt — pretrained augmented DQN weights for seed 1 at 65,536 decisions.
- data/heldout-summary.csv — recorded per-policy and per-seed results on the 500 held-out layouts.
- src/boards.py — Generate deterministic training, validation and test layouts.
- src/comparison.py — Run policies and select checkpoints on validation boards.
- src/dqn.py — Train the masked convolutional deep Q-network.
- src/environment.py — Implement the Gymnasium Minesweeper rules and observations.
- src/evaluate.py — Load policies, play boards and record outcomes.
- src/experiment.py — Dispatch command-line training, evaluation and demo commands.
- src/orientation_budget.py — Measure the effect of inference orientation count.
- src/plots.py — Plot training curves and evaluation results.
- src/policies.py — Define random, deduction and learned policy adapters.
- src/policy_videos.py — Render comparison videos for the presentation.
- src/report.py — Summarize original benchmark runs.
- src/risk.py — Compute minimum-risk reveals from visible constraints.
- src/rotation_study.py — Measure model consistency under board rotations and reflections.
- src/round_report.py — Generate follow-up benchmark tables and plots.
- src/round_two.py — Train and diagnose models in the second benchmark.
- src/run_suite.py — Run the original matched experiment suite.
- src/safe_move_study.py — Replay decisions to count missed provably safe actions.
- src/spatial_ppo.py — Implement the spatial MaskablePPO actor and critic.
- src/test_project.py — Test environment, policy and playback behavior.
- src/test_round_two.py — Test symmetry, split isolation and risk calculations.
- src/tied_guess_study.py — Compare alternatives at tied guesses.
- src/video.py — Render visible board playback.
