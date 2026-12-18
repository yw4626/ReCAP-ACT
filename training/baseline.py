"""Time-ordered ReCAP reproduction using PPO for both offline and regime updates."""
from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F
import numpy as np
import pandas as pd
from gymnasium import spaces
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import VecEnv


import random
import math

# The first layer sees six regime signals in the same order as the feature builder.
MARKET_FEATURE_COLUMNS = ("vix", "turbulence", "boll_ub", "boll_lb", "zd_5", "rsi_30")


class RegimeGateModule(nn.Module):
    def __init__(self, inputs, outputs):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(inputs, 64), nn.ReLU(),
                                     nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, outputs))

    def forward(self, x):
        return self.network(x)

    @torch.no_grad()
    def resize(self, n):
        old = self.network[-1]
        new = nn.Linear(old.in_features, n).to(old.weight.device)
        new.weight.zero_()
        new.bias.zero_()
        keep = min(n, old.out_features)
        new.weight[:keep].copy_(old.weight[:keep])
        new.bias[:keep].copy_(old.bias[:keep])
        self.network[-1] = new

    def expand_output(self, n):
        if n > self.network[-1].out_features:
            self.resize(n)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


@dataclass
class Market:
    dates: np.ndarray
    names: list
    features: torch.Tensor
    signals: torch.Tensor
    changes: list
    relatives: np.ndarray

    def period(self, start, stop):
        assert 0 <= start < stop <= len(self.dates)
        return Market(self.dates[start:stop], self.names, self.features[start:stop],
                      self.signals[start:stop], [], self.relatives[start:stop-1])


def expanding_zscore(frame):
    history = frame.expanding(min_periods=1)
    scale = history.std(ddof=0)
    return ((frame - history.mean()) / scale.where(scale > 1e-8)).fillna(0.0)


def change_points(signals, reference_days=20):
    """Eq. 4: estimate a new reference from observations after each alarm."""
    points = []
    start = 0
    score = np.zeros(signals.shape[1])
    for i, row in enumerate(signals):
        if i - start < reference_days:
            continue
        if i - start == reference_days:
            hist = signals[start:i]
            mean, std = hist.mean(axis=0), hist.std(axis=0)
            score.fill(0)
        score = np.maximum(0, score + row - mean - 0.5 * std)
        if np.any((std > 1e-8) & (score > 2.5 * std)):
            points.append(i)
            start = i + 1
    return points


def settle(holdings, target, relatives):
    # Charge risky-asset purchases and sales. The cash leg is the settlement.
    turnover = np.abs(target[..., 1:] - holdings[..., 1:]).sum(axis=-1)
    gross_positions = target * relatives
    gross = gross_positions.sum(axis=-1)
    return gross * (1 - 0.001 * turnover), gross_positions / gross[..., None]


class MarketRollouts(VecEnv):
    """Parallel copies of one historical regime. Date IDs only index observed features."""
    render_mode = None

    def __init__(self, market, copies):
        self.market = market
        self.assets = len(market.names) + 1
        self.relatives = np.column_stack([np.ones(len(market.dates)-1), market.relatives])
        super().__init__(copies, spaces.Box(-np.inf, np.inf, (self.assets+1,), np.float32),
                         spaces.Box(-10., 10., (self.assets,), np.float32))

    def _observation(self):
        return np.column_stack([self.holdings, self.day]).astype(np.float32)

    def reset(self):
        self.day = np.arange(self.num_envs) * (len(self.market.dates)-1) // self.num_envs
        self.holdings = np.zeros((self.num_envs, self.assets))
        self.holdings[:, 0] = 1.0
        return self._observation()

    def step_async(self, actions):
        self.actions = actions

    def step_wait(self):
        exp = np.exp(self.actions - self.actions.max(axis=1, keepdims=True))
        targets = exp / exp.sum(axis=1, keepdims=True)
        growth, self.holdings = settle(self.holdings, targets, self.relatives[self.day])
        self.day += 1
        done = self.day == len(self.market.dates) - 1
        infos = [{} for _ in self.day]
        if done.any():
            terminal = self._observation()
            for i in np.flatnonzero(done):
                infos[i]["terminal_observation"] = terminal[i]
            self.day[done] = 0
            self.holdings[done] = 0
            self.holdings[done, 0] = 1
        return self._observation(), np.log(growth).astype(np.float32), done, infos

    def get_attr(self, name, indices=None):
        return [getattr(self, name)] * len(self._get_indices(indices))

    def set_attr(self, name, value, indices=None):
        setattr(self, name, value)

    def env_method(self, name, *args, indices=None, **kwargs):
        return [getattr(self, name)(*args, **kwargs) for _ in self._get_indices(indices)]

    def env_is_wrapped(self, wrapper_class, indices=None):
        return [False] * len(self._get_indices(indices))

    def close(self):
        pass


def network(inputs, outputs):
    layers = nn.Sequential(nn.Linear(inputs, 64), nn.Tanh(), nn.Linear(64, 64),
                           nn.Tanh(), nn.Linear(64, outputs))
    for i in (0, 2, 4):
        nn.init.orthogonal_(layers[i].weight, 0.01 if i == 4 else np.sqrt(2))
        nn.init.zeros_(layers[i].bias)
    return layers


class IndexedNet(nn.Module):
    def __init__(self, market, net):
        super().__init__()
        self.register_buffer("features", market.features, persistent=False)
        self.net = net

    def forward(self, obs):
        x = torch.cat([obs[:, :-1], self.features[obs[:, -1].long()]], dim=1)
        return self.net(x)


class MixedActor(nn.Module):
    """Eq. 2/10, mixing parameters before each nonlinearity. Old weights are buffers."""
    def __init__(self, market, base, library, gate, learn_new):
        super().__init__()
        self.register_buffer("features", market.features, persistent=False)
        self.register_buffer("signals", market.signals, persistent=False)
        self.assets = len(market.names) + 1
        self.gate = gate
        self.learn_new = learn_new
        self.delta = nn.ParameterDict()
        for i in (0, 2, 4):
            weight = f"{i}.weight"
            bias = f"{i}.bias"
            weights = torch.stack([base[weight]] + [d[weight] for d in library])
            biases = torch.stack([base[bias]] + [d[bias] for d in library])
            if i == 0:
                projection = F.linear(market.features, weights[:, :, self.assets:].flatten(0, 1),
                                      biases.flatten()).reshape(len(market.dates), -1, 64)
                self.register_buffer("projection", projection, persistent=False)
                weights = weights[:, :, :self.assets].contiguous()
            self.register_buffer(f"bank_w{i}", weights.flatten(0, 1), persistent=False)
            self.register_buffer(f"bank_b{i}", biases.flatten(), persistent=False)
            if learn_new:
                self.delta[f"w{i}"] = nn.Parameter(torch.zeros_like(base[weight]))
                self.delta[f"b{i}"] = nn.Parameter(torch.zeros_like(base[bias]))

    def forward(self, obs):
        day = obs[:, -1].long()
        x = obs[:, :-1]
        alpha = self.gate(self.signals[day]).softmax(-1) if self.gate is not None else x[:, :0]
        old = alpha[:, :-1] if self.learn_new else alpha
        coeff = torch.cat([torch.ones_like(obs[:, :1]), old], 1)
        for i in (0, 2, 4):
            w = getattr(self, f"bank_w{i}")
            b = getattr(self, f"bank_b{i}") if i else None
            projected = F.linear(x, w, b).reshape(len(x), coeff.shape[1], -1)
            if i == 0:
                projected = projected + self.projection[day]
            y = torch.bmm(coeff.unsqueeze(1), projected).squeeze(1)
            if self.learn_new:
                inputs = x if i else torch.cat([x, self.features[day]], dim=1)
                y = y + alpha[:, -1:] * F.linear(inputs, self.delta[f"w{i}"], self.delta[f"b{i}"])
            x = y if i == 4 else torch.tanh(y)
        return x

    def learned_delta(self):
        return {f"{i}.{name}": self.delta[f"{short}{i}"].detach().cpu().clone()
                for i in (0, 2, 4) for name, short in (("weight", "w"), ("bias", "b"))}


def ppo_fit(market, actor, steps, seed, log_std=None, device="cpu", unit=False, sigma=1.):
    env = MarketRollouts(market, 25)
    if unit:
        env.action_space = spaces.Box(0., 1., (env.assets,), np.float32)
    model = PPO("MlpPolicy", env, policy_kwargs=dict(log_std_init=math.log(sigma)), n_steps=80, batch_size=256, n_epochs=10, learning_rate=1e-4,
                ent_coef=.01, vf_coef=.3695, seed=seed, device=device, verbose=0)
    policy = model.policy
    inputs = market.features.shape[1] + env.assets
    critic = network(inputs, 1)
    nn.init.orthogonal_(critic[-1].weight, 1.0)
    policy.mlp_extractor.value_net = IndexedNet(market, critic)
    policy.value_net = nn.Identity()
    policy.mlp_extractor.policy_net = actor
    policy.action_net = nn.Identity()
    if log_std is not None:
        with torch.no_grad():
            policy.log_std.copy_(log_std)
    policy.to(device)
    policy.optimizer = torch.optim.Adam(policy.parameters(), lr=1e-4, eps=1e-5)
    model.learn(steps)
    return model.num_timesteps, policy.log_std.detach().cpu().clone()


def insert(library, vector, min_ratio, base_norm, new_weight=1.0):
    flat = torch.cat([v.flatten() for v in vector.values()])
    if flat.norm() < min_ratio * base_norm or new_weight < 0.02:
        return "discard"
    similarities = [F.cosine_similarity(flat, torch.cat([d[key].flatten() for key in vector]), dim=0).item()
                    for d in library]
    if similarities and max(similarities) > 0.5:
        idx = int(np.argmax(similarities))
        library[idx] = {k: (library[idx][k] + v) * 0.5 for k, v in vector.items()}
        return "merge"
    library.append(vector)
    return "append"


def initial_gate(size):
    if size == 0:
        return None
    gate = RegimeGateModule(len(MARKET_FEATURE_COLUMNS), size)
    nn.init.zeros_(gate.network[-1].weight)
    nn.init.zeros_(gate.network[-1].bias)
    return gate


def fit_base(train, seed, steps, name):
    set_seed(seed)
    assets = len(train.names) + 1
    actor = network(train.features.shape[1] + assets, assets)
    actual_steps, std = ppo_fit(train, IndexedNet(train, actor), steps, seed, unit=name=="DOW30", sigma=1. if name=="NAS100" else .1)
    return actor.cpu(), std, actual_steps


def training_stages(alarms, split):
    cuts = [0] + [t for t in alarms if 1 < t < split-1] + [split-1]
    return list(zip(cuts[:-1], cuts[1:]))
