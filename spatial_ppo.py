"""MaskablePPO with shared spatial actor and global-average value features."""

import time
from torch import nn
from sb3_contrib import MaskablePPO
from sb3_contrib.common.maskable.policies import MaskableActorCriticPolicy
from stable_baselines3.common.callbacks import BaseCallback
from boards import TrainingEnv
from evaluate import write_csv


class SpatialHeads(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk = nn.Sequential(
            nn.Conv2d(10, 16, 3, padding=1),
            nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1),
            nn.ReLU(),
        )
        self.logits = nn.Conv2d(16, 1, 1)

    def features(self, flat):
        return self.trunk(flat.reshape(-1, 9, 9, 10).permute(0, 3, 1, 2))

    def forward(self, flat):
        features = self.features(flat)
        return self.logits(features).flatten(1), features.mean((2, 3))

    def forward_actor(self, flat):
        return self.logits(self.features(flat)).flatten(1)

    def forward_critic(self, flat):
        return self.features(flat).mean((2, 3))


class SpatialPolicy(MaskableActorCriticPolicy):
    def _build(self, lr_schedule):
        self.mlp_extractor = SpatialHeads()
        self.action_net = nn.Identity()
        self.value_net = nn.Linear(16, 1)
        self.optimizer = self.optimizer_class(
            self.parameters(), lr=lr_schedule(1), **self.optimizer_kwargs
        )


def fit(seed):
    from round_two import MODELS, OUT

    rows = []
    start = time.perf_counter()

    class Save(BaseCallback):
        timeouts = 0

        def _on_step(self):
            self.timeouts += sum(
                i.get("TimeLimit.truncated", False) for i in self.locals["infos"]
            )
            return True

        def save_if_due(self):
            if self.num_timesteps in (8192, 16384, 32768):
                self.model.save(MODELS / f"ppo.{seed}.{self.num_timesteps}.zip")
                seconds = time.perf_counter() - start
                rows.append(
                    dict(
                        step=self.num_timesteps,
                        seed=seed,
                        kind="ppo",
                        seconds=seconds,
                        loss=self.model.logger.name_to_value.get("train/loss", ""),
                        timeouts=self.timeouts,
                        steps_per_second=self.num_timesteps / seconds,
                    )
                )
                write_csv(OUT / f"training.ppo.{seed}.csv", rows)

        def _on_rollout_start(self):
            self.save_if_due()

        def _on_training_end(self):
            self.save_if_due()

    model = MaskablePPO(
        SpatialPolicy,
        TrainingEnv(),
        seed=seed,
        device="cpu",
        n_steps=64,
        batch_size=32,
        n_epochs=4,
    )
    model.learn(32768, callback=Save())
