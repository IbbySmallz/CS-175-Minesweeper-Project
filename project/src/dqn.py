from collections import deque
import copy
import random

import numpy as np
import torch
from torch import nn


class QNet(nn.Module):
    """Shared local features score each of the 81 reveal actions."""
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Conv2d(10, 16, 3, padding=1), nn.ReLU(),
                                    nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
                                    nn.Conv2d(16, 1, 1))

    def forward(self, x):
        return self.layers(x.float().permute(0, 3, 1, 2)).flatten(1)

    @torch.no_grad()
    def act(self, obs, mask):
        values = self(torch.from_numpy(obs[None]))
        return int(masked_values(values, torch.from_numpy(mask)).argmax())


def masked_values(q, legal):
    return q.masked_fill(~legal, -torch.inf)


def transform_replay(states, actions, successors, turn, flip):
    """One rigid transformation for states, actions and next states together."""
    index = np.arange(81).reshape(9, 9)
    def transform(batch):
        result = np.rot90(batch, turn, axes=(1, 2))
        return np.ascontiguousarray(np.flip(result, axis=2) if flip else result)
    mapping = transform(index[None]).ravel()
    return transform(states), np.argsort(mapping)[actions], transform(successors)


def train(env, steps, seed, callback, ramp=None, augment=False):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    sampler = random.Random(seed)
    symmetry_rng = np.random.default_rng(seed)
    net = QNet()
    target = copy.deepcopy(net)
    optimizer = torch.optim.Adam(net.parameters(), lr=.0005)
    replay = deque(maxlen=10000)
    obs, info = env.reset(seed=seed)
    losses = []
    timeouts = 0
    for step in range(1, steps+1):
        mask = info["action_mask"]
        epsilon = max(.05, 1 - .95*step/(ramp or steps*.75))
        if rng.random() < epsilon:
            action = int(rng.choice(np.flatnonzero(mask)))
        else:
            action = net.act(obs, mask)
        nxt, reward, terminated, truncated, info = env.step(action)
        replay.append((obs, action, reward, nxt, terminated))
        obs = nxt
        if terminated or truncated:
            timeouts += int(truncated)
            obs, info = env.reset()
        if len(replay) >= 128 and step % 4 == 0:
            states, actions, rewards, successors, terminals = map(
                np.asarray, zip(*sampler.sample(replay, 32)))
            if augment:
                transform = int(symmetry_rng.integers(8))
                states, actions, successors = transform_replay(
                    states, actions, successors, transform % 4, transform >= 4)
            states, successors = map(torch.from_numpy, (states, successors))
            with torch.no_grad():
                legal = successors[..., 0].reshape(-1, 81).bool()
                best = masked_values(target(successors), legal).amax(1)
                future = best.masked_fill(torch.from_numpy(terminals), 0)
                expected = torch.tensor(rewards, dtype=torch.float32) + .99*future
            actual = net(states)[torch.arange(32), torch.from_numpy(actions)]
            loss = nn.functional.smooth_l1_loss(actual, expected)
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(net.parameters(), 10.)
            optimizer.step()
            losses.append(loss.item())
        if step % 250 == 0:
            target.load_state_dict(net.state_dict())
        if callback(step, net, losses, timeouts):
            losses.clear()
    return net
